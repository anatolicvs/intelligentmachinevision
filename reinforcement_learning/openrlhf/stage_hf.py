"""Stage the Hugging Face upload folders of the lesson (ours). It uploads nothing.

    $OPENRLHF_ROOT/venv/bin/python reinforcement_learning/openrlhf/stage_hf.py \
        --run $OPENRLHF_ROOT/runs/main --out $IMV_DATA/hf_staging

It writes two folders:
  qwen2.5-0.5b-rlhf-openrlhf/  the policy that results/summary.json names as `best_policy` (judge 1 win rate)
  qwen2.5-0.5b-rm-openrlhf/    the trained reward model, as a plain transformers Qwen2ForSequenceClassification

Each folder holds safetensors, the config, the tokenizer, the model card (HF_MODEL_CARD.md or HF_RM_CARD.md of this
lesson) and openrlhf_record.json with the numbers of the run. The tool refuses pickle files. It loads the staged
reward model again with plain transformers and checks its scores against OpenRLHF's own reward model class on
held-out pairs (CPU, float32).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLICY_DIRS = {"dpo": "dpo", "reinforce": "rl_reinforce", "ppo": "rl_ppo", "reinforce_async": "rl_async",
               "reinforce_b256": "rl_reinforce_b256"}
COPY = ("model.safetensors", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
        "chat_template.jinja")
PICKLE = (".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt")
POLICY_NAME = "qwen2.5-0.5b-rlhf-openrlhf"
RM_NAME = "qwen2.5-0.5b-rm-openrlhf"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def copy_model(src: Path, dst: Path) -> None:
    bad = [f.name for f in src.iterdir() if f.suffix in PICKLE]
    if bad:
        raise SystemExit(f"[stage_hf] pickle files in {src}: {bad}")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for name in COPY:
        if (src / name).exists():
            shutil.copyfile(src / name, dst / name)
            os.chmod(dst / name, 0o644)


def rm_config_for_transformers(config: dict) -> dict:
    """OpenRLHF saves the reward model with `architectures: ["RewardModel"]`. Its weights are `model.*` plus a
    bias-free linear head `score.weight` (openrlhf/models/model.py:180-185), the layout of
    Qwen2ForSequenceClassification with one label. That class pools the last token that is not the pad token;
    OpenRLHF pools the last token of the attention mask (model.py:214). The two agree for right padding."""
    out = dict(config)
    out["architectures"] = ["Qwen2ForSequenceClassification"]
    out["id2label"] = {"0": "LABEL_0"}
    out["label2id"] = {"LABEL_0": 0}
    return out


def check_rm(staged: Path, original: Path, pairs: Path, n: int = 8) -> dict:
    """Scores of the staged folder (plain transformers) against OpenRLHF's class on the original folder."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from openrlhf.models import get_llm_for_sequence_regression

    tok = AutoTokenizer.from_pretrained(staged)
    rows = [json.loads(line) for line in pairs.read_text().splitlines()[:n]]
    from chat import rm_pair_text
    texts = [rm_pair_text(tok, r[side]) for r in rows for side in ("chosen", "rejected")]
    plain = AutoModelForSequenceClassification.from_pretrained(staged, dtype=torch.float32).eval()
    theirs = get_llm_for_sequence_regression(str(original), "reward", param_dtype="bf16", attn_implementation="sdpa",
                                             init_value_head=False, value_head_prefix="score").float().eval()
    a, b = [], []
    with torch.no_grad():
        for t in texts:
            ids = tok(t, add_special_tokens=False, return_tensors="pt")
            a.append(plain(**ids).logits[0, 0].item())
            b.append(theirs(ids["input_ids"], attention_mask=ids["attention_mask"]).item())
    diff = max(abs(x - y) for x, y in zip(a, b))
    acc = sum(a[2 * i] > a[2 * i + 1] for i in range(len(rows))) / len(rows)
    return {"sequences": len(texts), "max_abs_diff": diff, "pairwise_accuracy_on_these": acc}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary", type=Path, default=HERE / "results" / "summary.json")
    ap.add_argument("--policy", default=None, help="override the best_policy of the summary")
    ap.add_argument("--data", type=Path, default=None, help="folder with pairs_test.jsonl (default RUN/../../data)")
    args = ap.parse_args()
    summary = json.loads(args.summary.read_text())
    policy = args.policy or summary.get("best_policy")
    if policy not in POLICY_DIRS:
        raise SystemExit(f"[stage_hf] no policy to stage: {policy!r}")
    src_policy = args.run / POLICY_DIRS[policy] / "model"
    src_rm = args.run / "rm" / "model"
    out_policy, out_rm = args.out / POLICY_NAME, args.out / RM_NAME

    copy_model(src_policy, out_policy)
    copy_model(src_rm, out_rm)
    cfg = json.loads((out_rm / "config.json").read_text())
    (out_rm / "config.json").write_text(json.dumps(rm_config_for_transformers(cfg), indent=2) + "\n")

    data = args.data or args.run.parent.parent / "data"
    check = check_rm(out_rm, src_rm, data / "pairs_test.jsonl")
    if check["max_abs_diff"] > 1e-3:
        raise SystemExit(f"[stage_hf] staged reward model differs from OpenRLHF's class: {check}")

    ev = summary.get("eval", {})
    record = {"format": "openrlhf-lesson/1", "upstream_commit": "83b31eca3a5cf17afb46263cb33d518f519cffb9",
              "policy": policy, "source_run": args.run.name, "jobs": summary.get("jobs"),
              "evaluation": ev.get("policies", {}).get(policy), "base": ev.get("policies", {}).get("base"),
              "heldout_pairwise_accuracy": ev.get("heldout_pairwise_accuracy"),
              "rm_eval": {k: v for k, v in summary.get("reward_model", {}).items() if k.startswith("eval/")},
              "rm_staging_check": check}
    for folder, card in ((out_policy, "HF_MODEL_CARD.md"), (out_rm, "HF_RM_CARD.md")):
        (folder / "openrlhf_record.json").write_text(json.dumps(record, indent=1) + "\n")
        shutil.copyfile(HERE / card, folder / "README.md")
        files = {f.name: sha256(f) for f in sorted(folder.iterdir()) if f.name != "SHA256SUMS"}
        (folder / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in files.items()))
        print(f"[stage_hf] {folder.name}: {sorted(files)}")
    print(f"[stage_hf] policy = {policy}; reward model check: {check}")
    return 0


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(HERE))
    raise SystemExit(main())
