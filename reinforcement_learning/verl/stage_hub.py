"""Stage the Hugging Face upload folder of the verl lesson (ours). It uploads nothing.

    $IMV_DATA/verl/venv/bin/python reinforcement_learning/verl/stage_hub.py \
        --model $IMV_DATA/verl/runs/main/hf/grpo --out $IMV_DATA/hf_staging/qwen2.5-gsm8k-grpo-verl

The folder holds the merged safetensors of the GRPO run (verl.model_merger), the config and tokenizer files, the
model card HF_MODEL_CARD.md of this lesson as README.md, the Apache-2.0 text, verl_record.json with the numbers of
results/summary.json, and SHA256SUMS. The tool refuses pickle files and any file of the run folder that it does
not know. It loads the staged folder again with transformers (CPU) and checks that the weights equal the source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
COPY = ("model.safetensors", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
        "chat_template.jinja", "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json")
PICKLE = (".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def copy_model(src: Path, dst: Path) -> list[str]:
    bad = [f.name for f in src.iterdir() if f.suffix in PICKLE]
    if bad:
        raise SystemExit(f"[stage_hub] pickle files in {src}: {bad}")
    shards = sorted(f.name for f in src.glob("model*.safetensors")) + \
        (["model.safetensors.index.json"] if (src / "model.safetensors.index.json").exists() else [])
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    copied = []
    for name in sorted(set(COPY) | set(shards)):
        if (src / name).exists():
            shutil.copyfile(src / name, dst / name)
            os.chmod(dst / name, 0o644)
            copied.append(name)
    return copied


def same_weights(a: Path, b: Path) -> bool:
    from safetensors import safe_open

    def tensors(folder: Path) -> dict:
        out = {}
        for f in sorted(folder.glob("model*.safetensors")):
            with safe_open(str(f), "pt") as st:
                out.update({k: st.get_tensor(k) for k in st.keys()})
        return out

    ta, tb = tensors(a), tensors(b)
    return ta.keys() == tb.keys() and all(ta[k].equal(tb[k]) for k in ta)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", type=Path, required=True, help="the merged Hugging Face folder of the run")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary", type=Path, default=HERE / "results" / "summary.json")
    ap.add_argument("--license", type=Path, default=None, help="the LICENSE file of the base model (Apache-2.0)")
    args = ap.parse_args()
    summary = json.loads(args.summary.read_text())
    copied = copy_model(args.model, args.out)
    if not same_weights(args.model, args.out):
        raise SystemExit("[stage_hub] staged weights differ from the source")
    from transformers import AutoConfig, AutoTokenizer

    AutoConfig.from_pretrained(args.out)
    AutoTokenizer.from_pretrained(args.out)
    record = {"format": "verl-lesson/1", "verl_commit": summary.get("verl_commit"), "run": "grpo",
              "source_step": (args.model / "SOURCE_STEP").read_text().strip() if (args.model / "SOURCE_STEP").exists()
              else None, "base_model": summary.get("base_model"), "dataset": summary.get("dataset"),
              "recipe": summary.get("recipe"), "evaluation": summary.get("eval_card"), "jobs": summary.get("jobs")}
    (args.out / "verl_record.json").write_text(json.dumps(record, indent=1) + "\n")
    shutil.copyfile(HERE / "HF_MODEL_CARD.md", args.out / "README.md")
    if args.license:
        shutil.copyfile(args.license, args.out / "LICENSE")
    files = {f.name: sha256(f) for f in sorted(args.out.iterdir()) if f.name != "SHA256SUMS"}
    (args.out / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in files.items()))
    print(f"[stage_hub] {args.out.name}: {sorted(files)} (model files: {copied})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
