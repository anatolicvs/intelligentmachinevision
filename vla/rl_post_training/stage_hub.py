"""Stage the Hugging Face upload folder of the post-trained head (ours). It uploads nothing.

    python -m vla.rl_post_training.stage_hub --run $RL/runs/main --out $IMV_DATA/hf_staging/so101-nemotron-vla-grpo

The folder holds no pickle: model.safetensors and config.json in the Hub format of vla/nemotron_vla/hub.py, the
RL record rl_post_training.json, the model card README.md (from HF_MODEL_CARD.md) and LICENSE.md (from
HF_LICENSE.md). The tool loads the folder again and checks that each weight equals the weight of policy.pt.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

import torch

from vla.nemotron_vla import hub

from . import pins

HERE = pathlib.Path(__file__).resolve().parent


def record(run: pathlib.Path, ck: dict, summary: dict | None) -> dict:
    rl = dict(ck.get("rl", {}))
    s = json.loads((run / pins.HUB_RUN / "run.json").read_text())
    out = {"format": "rl-post-training/1", "run": pins.HUB_RUN, "algo": s["config"]["algo"],
           "updates": s["iterations"], "env_steps": s["env_steps"], "base_checkpoint": pins.START_CHECKPOINT,
           "base_checkpoint_digest": rl.get("base_checkpoint_digest"), "weights_digest": ck["weights_digest"],
           "sigma_min": s["config"]["sigma_min"], "settings": s["config"]["rl"], "run_digest": s["run_digest"],
           "trainable_parameters": s["trainable_parameters"]}
    if summary:
        out["evaluation"] = {name: summary["evaluation"][name] for name in (pins.HUB_RUN, "start_so101_state")
                             if name in summary["evaluation"]}
        out["references"] = summary.get("references", {})
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--summary", type=pathlib.Path, default=HERE / "results" / "summary.json")
    args = p.parse_args()
    ck = hub.load(args.run / pins.HUB_RUN / "policy.pt")
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    hub.export(ck, args.out)
    summary = json.loads(args.summary.read_text()) if args.summary.is_file() else None
    (args.out / "rl_post_training.json").write_text(json.dumps(record(args.run, ck, summary), indent=1) + "\n")
    shutil.copy(HERE / "HF_MODEL_CARD.md", args.out / "README.md")
    shutil.copy(HERE / "HF_LICENSE.md", args.out / "LICENSE.md")
    back = hub.load(args.out)
    same = all(torch.equal(back["state_dict"][k], v) for k, v in ck["state_dict"].items())
    if not same or sorted(back["state_dict"]) != sorted(ck["state_dict"]):
        raise SystemExit("[stage_hub] the staged weights differ from policy.pt")
    files = sorted(f.name for f in args.out.iterdir())
    print(f"[stage_hub] {pins.HUB_RUN} -> {args.out}: {files}; weights equal to policy.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
