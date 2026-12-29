# SPDX-License-Identifier: Apache-2.0
"""Offline inference with vLLM: the coordinate check, teacher auto-labels, and predictions for evaluation.

    python -m integrations.policy_api.label coords --model teacher --tp 4 --out RUN/coords_teacher.json
    python -m integrations.policy_api.label predict --model teacher --tp 4 --split all --out RUN/teacher.jsonl
    python -m integrations.policy_api.label predict --model student --adapter RUN/lora/seed0 --split test \
        --size 640 360 --out RUN/pred_student_lora0.jsonl

`coords` answers one question before any label counts: does the model give boxes in 0..1000 units or in
pixels? It draws red rectangles at known places on a gray 1280 x 720 image and compares the answers with both.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

from integrations.policy_api import engine, frames, pins, schema

COORD_BOXES = [(100, 80, 400, 300), (700, 400, 1180, 650), (520, 120, 760, 260), (60, 450, 300, 700),
               (900, 60, 1220, 360), (400, 330, 640, 520)]     # pixels in a 1280 x 720 image


def coord_images(size=(1280, 720)):
    from PIL import Image, ImageDraw

    out = []
    for b in COORD_BOXES:
        im = Image.new("RGB", size, (128, 128, 128))
        ImageDraw.Draw(im).rectangle(b, fill=(220, 30, 30))
        out.append(im)
    return out


def make_llm(key: str, tp: int, gpu_mem: float, adapter: str | None, max_num_seqs: int = 256):
    from vllm import LLM

    kw = engine.engine_kwargs(key, tensor_parallel=tp, gpu_memory_utilization=gpu_mem, max_num_seqs=max_num_seqs,
                              lora_rank=16 if adapter else 0)
    return LLM(**kw)


def coords(llm, key: str) -> dict:
    """Ask for the red rectangle in each test image; score the answers as 0..1000 units and as pixels."""
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    proc = engine.processor(str(engine.model_path(key)))
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text":
            "Give the bounding box of the red rectangle as JSON {\"box\": [x1, y1, x2, y2]}."}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    schema_box = {"type": "object", "properties": {"box": {"type": "array", "items": {"type": "integer"},
                  "minItems": 4, "maxItems": 4}}, "required": ["box"], "additionalProperties": False}
    sp = SamplingParams(temperature=0.0, max_tokens=64,
                        structured_outputs=StructuredOutputsParams(json=schema_box, disable_any_whitespace=True))
    outs = llm.generate([{"prompt": prompt, "multi_modal_data": {"image": im}} for im in coord_images()], sp)
    rows, err_rel, err_px = [], [], []
    for b, o in zip(COORD_BOXES, outs):
        got = json.loads(o.outputs[0].text)["box"]
        rel = [b[0] * 1000 / 1280, b[1] * 1000 / 720, b[2] * 1000 / 1280, b[3] * 1000 / 720]
        e_rel = sum(abs(g - r) for g, r in zip(got, rel)) / 4
        e_px = sum(abs(g - p) for g, p in zip(got, b)) / 4
        err_rel.append(e_rel)
        err_px.append(e_px)
        rows.append({"truth_px": list(b), "truth_rel1000": [round(v, 1) for v in rel], "answer": got,
                     "mean_abs_err_if_rel1000": round(e_rel, 1), "mean_abs_err_if_pixels": round(e_px, 1)})
    verdict = "relative_0_1000" if sum(err_rel) < sum(err_px) else "pixels"
    return {"model": pins.MODELS[key]["repo"], "image_size": [1280, 720], "rows": rows, "verdict": verdict,
            "mean_err_rel1000": sum(err_rel) / len(err_rel), "mean_err_pixels": sum(err_px) / len(err_px)}


def predict(llm, key: str, rows: list[dict], size, adapter: str | None, batch: int = 512) -> tuple[list, dict]:
    """One answer for each clip. Returns the records and a timing summary."""
    from vllm.lora.request import LoRARequest

    md = str(engine.model_path(key))
    lora = LoRARequest("site", 1, adapter) if adapter else None
    recs = []
    t0 = time.time()
    n_tok_in = n_tok_out = 0
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        reqs = [engine.request(md, r["machine"], [engine.load_image(pins.FRAME_DIR / r["prev_image"], size),
                                                  engine.load_image(pins.FRAME_DIR / r["image"], size)])
                for r in part]
        outs = llm.generate(reqs, [engine.sampling(r["machine"]) for r in part], lora_request=lora)
        for r, o in zip(part, outs):
            text = o.outputs[0].text
            rec = {"id": r["id"], "text": text, "prompt_tokens": len(o.prompt_token_ids),
                   "output_tokens": len(o.outputs[0].token_ids)}
            n_tok_in += rec["prompt_tokens"]
            n_tok_out += rec["output_tokens"]
            try:
                rec["answer"] = schema.parse(text, r["machine"])
            except schema.ParseError as e:
                rec["error"] = str(e)
            recs.append(rec)
    dt = time.time() - t0
    return recs, {"clips": len(rows), "seconds": dt, "clips_per_s": len(rows) / dt if dt else None,
                  "prompt_tokens": n_tok_in, "output_tokens": n_tok_out,
                  "parse_errors": sum("error" in r for r in recs)}


def select(rows: list[dict], split: str, every: int = 1, limit: int | None = None) -> list[dict]:
    keep = [r for r in rows if split == "all" or r["split"] == split]
    keep = keep[::every]
    return keep[:limit] if limit else keep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("coords", "predict"))
    ap.add_argument("--model", default="student", choices=("student", "teacher"))
    ap.add_argument("--adapter")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    ap.add_argument("--split", default="test", choices=("train", "test", "gap", "all"))
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--size", type=int, nargs=2)
    ap.add_argument("--rows", type=pathlib.Path, default=pins.FRAME_DIR / "frames.jsonl")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--coords-out", type=pathlib.Path, help="predict: run the coordinate check first, same engine")
    args = ap.parse_args()
    t0 = time.time()
    llm = make_llm(args.model, args.tp, args.gpu_memory_utilization, args.adapter)
    load_s = time.time() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.what == "coords":
        res = coords(llm, args.model)
        res["load_s"] = load_s
        args.out.write_text(json.dumps(res, indent=1))
        print(json.dumps({k: res[k] for k in ("model", "verdict", "mean_err_rel1000", "mean_err_pixels")}))
        return
    if args.coords_out:
        res = coords(llm, args.model)
        res["load_s"] = load_s
        args.coords_out.write_text(json.dumps(res, indent=1))
        print(json.dumps({k: res[k] for k in ("model", "verdict", "mean_err_rel1000", "mean_err_pixels")}))
    size = tuple(args.size) if args.size else (pins.TEACHER_SIZE if args.model == "teacher" else pins.STUDENT_SIZE)
    rows = select(frames.load_rows(args.rows), args.split, args.every, args.limit)
    recs, timing = predict(llm, args.model, rows, size, args.adapter)
    with open(args.out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    timing.update({"model": pins.MODELS[args.model]["repo"], "adapter": args.adapter, "size": list(size),
                   "tensor_parallel": args.tp, "load_s": load_s})
    pathlib.Path(str(args.out) + ".timing.json").write_text(json.dumps(timing, indent=1))
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
