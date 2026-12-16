# SPDX-License-Identifier: Apache-2.0
"""Baseline: the Florence-2 detector of the earlier prototype, with its errors fixed.

    python -m integrations.policy_api.florence predict --split test --out RUN/pred_florence.jsonl
    python -m integrations.policy_api.florence train --labels RUN/teacher.jsonl --out RUN/florence_lora
    python -m integrations.policy_api.florence predict --adapter RUN/florence_lora --out RUN/pred_florence_lora.jsonl
    python -m integrations.policy_api.florence train --encoding prototype ...   # the prototype's targets, measured

Fixes against the prototype:
1. Florence-2 answers a fixed set of task prompts. It has no task for an action plan, so this baseline asks it
   only for boxes; the phase and the target come from no model here.
2. A box target for training is four tokens <loc_k>, k = floor(coordinate / (size / 1000)) in 0..999, the same
   rule as the processor's own quantizer. The prototype wrote pixel integers of a 1460 x 659 image.
3. Florence-2 is an encoder-decoder. The task prompt goes to the encoder; the labels are the tokens of the
   answer only. The prototype put prompt and answer into the encoder input and used that input as labels.
4. Each detection names its object: <OPEN_VOCABULARY_DETECTION> with one phrase per object.

`train --encoding` reproduces the training targets of the prototype for a measured comparison:
fixed (default): bins and answer-only labels; pixels: pixel integers in <loc_k>, answer-only labels (error 2);
prototype: pixel integers, and prompt plus answer as encoder input and as labels (errors 2 and 3).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import time

import numpy as np

from integrations.policy_api import engine, frames, pins, schema, tb

TASK = "<OPEN_VOCABULARY_DETECTION>"
PHRASES = {
    "wheel_loader": {"pile": "pile of gravel", "dump": "dump truck", "bucket": "loader bucket",
                     "machine": "wheel loader"},
    "excavator": {"pile": "pile of soil", "dump": "second pile of soil", "bucket": "excavator bucket",
                  "machine": "excavator"},
    "bulldozer": {"pile": "pile of soil", "dump": "dump truck", "bucket": "bulldozer blade",
                  "machine": "bulldozer"},
}
BINS = 1000
SIZE = pins.TEACHER_SIZE


def quantize(box_px, size) -> list[int]:
    """Pixel box -> four bin indices, as Florence2PostProcessor.quantize: floor(v / (size / 1000)), clamp 0..999.

    The processor divides float32 tensors, so this does too: in float64, 360 / 0.72 is 500, in float32 499.99997.
    """
    w, h = size
    out = []
    for v, s in zip(box_px, (w, h, w, h)):
        q = math.floor(float(np.float32(v) / np.float32(s / BINS)))
        out.append(int(min(BINS - 1, max(0, q))))
    return out


def dequantize(bins, size) -> list[float]:
    """Bin indices -> pixel box at the bin centers. Florence2PostProcessor.dequantize also cuts them to integers."""
    w, h = size
    return [(b + 0.5) * s / BINS for b, s in zip(bins, (w, h, w, h))]


def target_text(phrase: str, box_px, size) -> str:
    return phrase + "".join(f"<loc_{k}>" for k in quantize(box_px, size))


ENCODINGS = ("fixed", "pixels", "prototype")


def pixel_target_text(phrase: str, box_px) -> str:
    """The prototype's target: the pixel integers themselves in <loc_k>. Florence-2 has the tokens <loc_0> to
    <loc_999> only; a larger integer becomes plain text, and the processor reads every k as a bin of 1/1000."""
    return phrase + "".join(f"<loc_{int(v)}>" for v in box_px)


def load(adapter: str | None):
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    engine.cap_gpu_memory()
    md = str(engine.model_path("florence"))
    proc = AutoProcessor.from_pretrained(md)
    # use_kernels=False: transformers 5 would fetch layer kernels from the Hub; the jobs run offline.
    model = Florence2ForConditionalGeneration.from_pretrained(md, dtype=torch.float16,
                                                              use_kernels=False).to("cuda").eval()
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).eval()
    return proc, model


def predict(rows, adapter: str | None, batch: int = 64) -> tuple[list[dict], dict]:
    import torch

    proc, model = load(adapter)
    jobs = [(r, k) for r in rows for k in pins.OBJECTS]
    boxes: dict = {}
    raw: dict = {}
    t0 = time.time()
    for i in range(0, len(jobs), batch):
        part = jobs[i:i + batch]
        ims = [engine.load_image(pins.FRAME_DIR / r["image"], SIZE) for r, _ in part]
        texts = [TASK + PHRASES[r["machine"]][k] for r, k in part]
        enc = proc(text=texts, images=ims, return_tensors="pt", padding=True).to("cuda", torch.float16)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=64, num_beams=3, do_sample=False)
        dec = proc.batch_decode(gen, skip_special_tokens=False)
        for (r, k), text in zip(part, dec):
            res = proc.post_process_generation(text, task=TASK, image_size=SIZE)[TASK]
            b = res.get("bboxes") or []
            boxes.setdefault(r["id"], {})[k] = schema.from_pixels(b[0], *SIZE) if b else None
            raw.setdefault(r["id"], {})[k] = text
    dt = time.time() - t0
    recs = [{"id": r["id"], "answer": {"phase": None, **boxes[r["id"]]}, "raw": raw[r["id"]]} for r in rows]
    return recs, {"clips": len(rows), "calls": len(jobs), "seconds": dt, "clips_per_s": len(rows) / dt}


def train(labels: pathlib.Path, out: pathlib.Path, seed: int = 0, epochs: int = 5, batch: int = 64,
          lr: float = 1e-4, rank: int = 8, encoding: str = "fixed", micro_batch: int | None = None) -> dict:
    """LoRA (r 8, alpha 16, q/k/v as in the prototype) on teacher boxes of the train split, with loc tokens."""
    import torch
    from peft import LoraConfig, get_peft_model

    random.seed(seed)
    torch.manual_seed(seed)
    proc, model = load(None)
    model = model.float()
    mb = micro_batch or (16 if encoding == "prototype" else batch)
    rows = {r["id"]: r for r in frames.load_rows()}
    exs = []
    for line in labels.read_text().splitlines():
        rec = json.loads(line)
        r = rows.get(rec["id"])
        if r is None or r["split"] != "train" or "answer" not in rec:
            continue
        for k in pins.OBJECTS:
            b = schema.normalize_box(rec["answer"][k])
            if b is None:
                continue
            px = schema.to_pixels(b, *SIZE)
            phrase = PHRASES[r["machine"]][k]
            tgt = target_text(phrase, px, SIZE) if encoding == "fixed" else pixel_target_text(phrase, px)
            exs.append((r, TASK + phrase, tgt))
    n_vals = 4 * len(exs)
    n_over = sum(int(v) > BINS - 1 for _, _, t in exs if encoding != "fixed"
                 for v in t.replace(">", "").split("<loc_")[1:])
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, bias="none",
                                             target_modules=["q_proj", "k_proj", "v_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    run = "florence_lora" if encoding == "fixed" else f"florence_lora_{encoding}"
    w = tb.writer(run, out, {"model": pins.MODELS["florence"]["repo"], "seed": seed, "epochs": epochs, "encoding": encoding,
                                         "batch": batch, "micro_batch": mb, "lr": lr, "rank": rank, "alpha": 2 * rank,
                                         "target_modules": "q_proj, k_proj, v_proj", "examples": len(exs),
                                         "image_size": list(SIZE)})
    model.train()
    torch.cuda.reset_peak_memory_stats()
    log = []
    t0 = time.time()
    step = 0
    for ep in range(epochs):
        random.Random(seed * 1000 + ep).shuffle(exs)
        for i in range(0, len(exs), batch):
            ts = time.time()
            part = exs[i:i + batch]
            chunks = []
            tot_tok = 0
            for j in range(0, len(part), mb):
                sub = part[j:j + mb]
                ims = [engine.load_image(pins.FRAME_DIR / r["image"], SIZE) for r, _, _ in sub]
                if encoding == "prototype":       # prompt + answer go to the encoder and serve as labels
                    texts = [p + t for _, p, t in sub]
                    enc = proc(text=texts, images=ims, return_tensors="pt", padding=True)
                    lab = enc["input_ids"].clone()
                else:
                    enc = proc(text=[p for _, p, _ in sub], images=ims, return_tensors="pt", padding=True)
                    lab = proc.tokenizer([t for _, _, t in sub], return_tensors="pt", padding=True,
                                         add_special_tokens=True)["input_ids"]
                lab[lab == proc.tokenizer.pad_token_id] = -100
                nt = int((lab != -100).sum())
                tot_tok += nt
                chunks.append((enc, lab, nt))
            loss_val = 0.0
            for enc, lab, nt in chunks:
                enc_gpu = enc.to("cuda")
                lab_gpu = lab.to("cuda")
                weight = nt / max(1, tot_tok)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ml = model(**enc_gpu, labels=lab_gpu).loss * weight
                ml.backward()
                loss_val += float(ml.detach())
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            dt = time.time() - ts
            rec = {"step": step, "epoch": ep, "loss": loss_val, "lr": lr, "grad_norm": gnorm,
                   "samples_per_s": len(part) / dt, "label_tokens_per_s": tot_tok / dt}
            log.append(rec)
            for k in ("loss", "lr", "grad_norm", "samples_per_s", "label_tokens_per_s"):
                w.add_scalar(f"train/{k}", rec[k], step)
            w.add_scalar("train/gpu_mem_peak_gib", tb.gpu_memory_gib(), step)
            step += 1
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    res = {"encoding": encoding, "coordinates_over_999": n_over, "coordinates": n_vals,
           "target_tokens_mean": sum(len(proc.tokenizer(t, add_special_tokens=False)["input_ids"])
                                     for _, _, t in exs) / len(exs),
           "examples": len(exs), "epochs": epochs, "batch": batch, "lr": lr, "rank": rank,
           "train_s": time.time() - t0, "loss_first": log[0]["loss"], "loss_last": log[-1]["loss"],
           "peak_mem_gib": tb.gpu_memory_gib(), "tensorboard": str(tb.log_dir(run, out)), "log": log}
    (out / "train.json").write_text(json.dumps(res, indent=1))
    w.close()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("predict", "train"))
    ap.add_argument("--adapter")
    ap.add_argument("--labels", type=pathlib.Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--encoding", choices=ENCODINGS, default="fixed")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, help="clips per forward pass. Default: predict 64, train 64")
    args = ap.parse_args()
    if args.what == "train":
        res = train(args.labels, args.out, epochs=args.epochs, encoding=args.encoding, batch=args.batch or 64)
        print(json.dumps({k: v for k, v in res.items() if k != "log"}))
        return
    rows = [r for r in frames.load_rows() if args.split == "all" or r["split"] == args.split]
    rows = rows[:args.limit] if args.limit else rows
    recs, timing = predict(rows, args.adapter, batch=args.batch or 64)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    timing["adapter"] = args.adapter
    pathlib.Path(str(args.out) + ".timing.json").write_text(json.dumps(timing, indent=1))
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
