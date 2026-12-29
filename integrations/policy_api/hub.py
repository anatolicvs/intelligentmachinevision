# SPDX-License-Identifier: Apache-2.0
"""The trained LoRA adapters for the Hugging Face Hub: clean copies of a run, and a check on the test clips.

    python -m integrations.policy_api.hub export --run RUN --out DIR     # DIR/student/seed*, DIR/florence
    python -m integrations.policy_api.hub check --adapters DIR --out hub_check.json
    python -m integrations.policy_api.hub check --out hub_check.json     # the same check with the files of the Hub

`export` copies the weights unchanged. It writes the Hub name and the commit of the base model into the adapter
settings, because PEFT stores the folder of the training machine there. `check` needs one GPU. It answers every test
clip with transformers and PEFT and compares the answers with reference/labels.json, as evaluate.py does for
results/quality.json. Those numbers come from vLLM with guided decoding, so small differences are normal.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil

from integrations.policy_api import engine, evaluate, florence, frames, pins, schema

REPOS = {"student": "anatolicvs/qwen3-vl-2b-construction-policy-lora",
         "florence": "anatolicvs/florence-2-construction-boxes-lora"}
SEEDS = (0, 1, 2)


def clean_config(config: dict, key: str) -> dict:
    model = pins.MODELS[key]
    return {**config, "base_model_name_or_path": model["repo"], "revision": model["revision"]}


def export(run: pathlib.Path, out: pathlib.Path) -> None:
    pairs = [(run / "lora" / f"seed{s}", out / "student" / f"seed{s}", "student") for s in SEEDS]
    for src, dst, key in [*pairs, (run / "florence_lora", out / "florence", "florence")]:
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / "adapter_model.safetensors", dst / "adapter_model.safetensors")
        config = clean_config(json.loads((src / "adapter_config.json").read_text()), key)
        (dst / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
        log = json.loads((src / "train.json").read_text())
        log.pop("tensorboard", None)                 # a folder of the training machine
        (dst / "train.json").write_text(json.dumps(pins.public_path(log), indent=1) + "\n")


def adapter_dir(root: pathlib.Path | None, key: str) -> pathlib.Path:
    if root:
        return root / key
    from huggingface_hub import snapshot_download

    return pathlib.Path(snapshot_download(REPOS[key]))


def student_answers(adapter: pathlib.Path, clips: list[dict], batch: int) -> tuple[dict, int]:
    """Greedy answers of one adapter: id -> answer, and the number of answers that are not valid."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    from integrations.policy_api import finetune

    base = str(engine.model_path("student"))
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, use_kernels=False).to("cuda")
    model = PeftModel.from_pretrained(model, str(adapter)).eval()
    texts = finetune.generate(model, engine.processor(base), clips, batch)
    out, bad = {}, 0
    for clip in clips:
        try:
            out[clip["id"]] = schema.parse(texts[clip["id"]], clip["machine"])
        except schema.ParseError:
            bad += 1
            out[clip["id"]] = {"phase": None, **{k: None for k in pins.OBJECTS}}
    del model
    torch.cuda.empty_cache()
    return out, bad


def check(root: pathlib.Path | None, batch: int) -> dict:
    rows = {r["id"]: r for r in frames.load_rows()}
    ref = {f["id"]: f for f in json.loads(evaluate.REFERENCE.read_text())["frames"]}
    clips = [r for r in rows.values() if r["split"] == "test"]
    out = {}
    folder = adapter_dir(root, "student")
    for seed in SEEDS:
        pred, bad = student_answers(folder / f"seed{seed}", clips, batch)
        c = evaluate.compare(pred, ref, rows)
        out[f"student_seed{seed}"] = {"phase": c["phase"]["rate"], "box_iou": c["mean_iou_all_objects"]["mean"],
                                      "invalid_answers": bad}
        print(seed, out[f"student_seed{seed}"], flush=True)
    recs, _ = florence.predict(clips, str(adapter_dir(root, "florence")), batch=batch)
    c = evaluate.compare({r["id"]: r["answer"] for r in recs}, ref, rows, has_phase=False)
    out["florence"] = {"box_iou": c["mean_iou_all_objects"]["mean"]}
    return {"test_clips": len(clips), **out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--run", type=pathlib.Path, required=True)
    e.add_argument("--out", type=pathlib.Path, required=True)
    c = sub.add_parser("check")
    c.add_argument("--adapters", type=pathlib.Path, help="folder of `export`; default: download from the Hub")
    c.add_argument("--batch", type=int, default=16)
    c.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    if args.cmd == "export":
        export(args.run, args.out)
        return
    res = check(args.adapters, args.batch)
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
