"""Stage the fine-tuned SageVLA-A2 SO-101 checkpoint for Hugging Face and Kaggle (ours). No upload.

    $SVLA/venv/bin/python -m vla.sagevla_a2.stage --run $SVLA/runs/main --summary vla/sagevla_a2/results/summary.json

Writes, in the data folder ($IMV_DATA):
  hf_staging/sagevla-a2-so101-mujoco/       model.safetensors, config.json, stats.json, README.md (model card),
                                            SHA256SUMS, results/summary.json, compare_base.json
  kaggle_staging/models/sagevla-a2-so101-mujoco/
                                            model-metadata.json and pytorch/so101-mujoco/ with
                                            model-instance-metadata.json and the same files (hard links)
Check both folders before you upload them. The weights are a derivative of SageVLA-A2-base:
CC BY-NC-SA 4.0, with attribution to Shanghai AI Laboratory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import sys

from . import pins

NAME = "sagevla-a2-so101-mujoco"
HF_USER = "anatolicvs"
KAGGLE_USER = "aytacozkan"
LICENSE = "cc-by-nc-sa-4.0"
KAGGLE_LICENSE = "CC BY-NC-SA 4.0"
FILES = ("model.safetensors", "config.json", "stats.json")


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def place(src: pathlib.Path, dst: pathlib.Path) -> None:
    """Hard link when the file system allows it (no second copy of 10 GB), else copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def compare_base(ft: pathlib.Path, base: pathlib.Path) -> dict:
    """How many tensors of the fine-tuned file differ from the base file (bitwise), and their share of parameters."""
    import torch
    from safetensors import safe_open

    out = {"tensors": 0, "changed": 0, "params": 0, "params_changed": 0, "only_in_ft": [], "only_in_base": [],
           "dtypes": {}, "groups": {}}
    with safe_open(str(ft), "pt") as a, safe_open(str(base), "pt") as b:
        ka, kb = set(a.keys()), set(b.keys())
        out["only_in_ft"], out["only_in_base"] = sorted(ka - kb)[:20], sorted(kb - ka)[:20]
        for key in sorted(ka & kb):
            x, y = a.get_tensor(key), b.get_tensor(key)
            n = x.numel()
            changed = x.shape != y.shape or x.dtype != y.dtype or not torch.equal(x, y)
            group = ".".join(key.split(".")[:3])
            g = out["groups"].setdefault(group, {"tensors": 0, "changed": 0, "params": 0})
            g["tensors"] += 1
            g["changed"] += int(changed)
            g["params"] += n
            out["tensors"] += 1
            out["changed"] += int(changed)
            out["params"] += n
            out["params_changed"] += n * int(changed)
            out["dtypes"][str(x.dtype)] = out["dtypes"].get(str(x.dtype), 0) + n
    return out


def card(summary: dict, sums: dict, cmp: dict) -> str:
    """The model card. Every number comes from results/summary.json of the run or from this staging."""
    ev = summary.get("eval_so101", {})
    base = summary.get("base_zero_shot", {}).get("eval_so101", {})
    lat = summary.get("latency", {})
    rows = []
    for name, block, latency in (("fine-tuned", ev, lat), ("base, zero-shot", base,
                                                           summary.get("base_zero_shot", {}).get("latency", {}))):
        for mode, sets in block.items():
            for set_name, g in sets.items():
                a = g["all"]
                ms = latency.get(mode, {}).get(set_name, {}).get("median_ms", "-")
                rows.append(f"| {name} | {mode} | {set_name} | {g['left']['success']}/{g['left']['episodes']} | "
                            f"{g['right']['success']}/{g['right']['episodes']} | **{a['success']}/{a['episodes']}** | "
                            f"{a['wilson95'][0]:.2f} to {a['wilson95'][1]:.2f} | {ms} |")
    nemo_rows = []
    for variant, sets in summary.get("nemotron_vla", {}).get("eval_so101", {}).items():
        cells = " | ".join(f"{sets[s]['all']['success']}/{sets[s]['all']['episodes']}" for s in ("train", "paraphrase") if s in sets)
        nemo_rows.append(f"| Nemotron-VLA `{variant}` | {cells} |")
    tr = summary.get("train") or {}
    t_cfg = dict(summary.get("pins", {}).get("train", {}))
    t_cfg.update(summary.get("train_plan") or {})      # batch size of the probe stage, steps, warmup of the run
    t_cfg["batch_size"] = t_cfg.get("batch_per_gpu", t_cfg.get("batch_size"))
    probe_line = ""
    if summary.get("train_throughput"):
        tt = summary["train_throughput"]
        probe_line = f" Throughput {tt['samples_per_s']} samples/s ({tt['step_s_median']} s per step)."
    c = {k: v for k, v in summary.get("convert", {}).items() if "smoke" not in k}
    oc = [o for sets in summary.get("outcomes", {}).values() for o in sets.values()]
    outcome_line = ""
    if oc:
        n, named, other = (sum(o[k] for o in oc) for k in ("episodes", "named_goal", "other_goal"))
        lifted = sum(o["lifted"] for o in oc)
        outcome_line = (f"Over the {n} episodes of the fine-tuned model: the cube ends at the named goal in {named}, "
                        f"at the other goal in {other}. At the end, the cube centre is higher than 5 cm in {lifted} "
                        "episodes. In the other episodes, it ends lower than 5 cm.")
    data_line = ", ".join(f"{k}: {v.get('episodes')} episodes, {v.get('frames')} frames" for k, v in c.items())
    hf = summary.get("pins", {}).get("hf", {})
    sha_rows = "\n".join(f"| `{k}` | `{v}` |" for k, v in sums.items())
    bench = {k: v for k, v in summary.get("bench", {}).items() if k != "fp16_vs_bf16"}
    bench_gpu = next((v.get("info", {}).get("device") for v in bench.values()), "-")
    bench_rows = [f"| {name} | {r['dtype']} | {mode} | {m['median_ms']} | {m['p90_ms']} |"
                  for name, r in bench.items() for mode, m in r["modes"].items()]
    return f"""---
license: {LICENSE}
base_model: {hf.get('base', {}).get('repo', 'InternRobotics/SageVLA-A2-base')}
base_model_relation: finetune
library_name: lerobot
pipeline_tag: robotics
tags:
  - robotics
  - vision-language-action
  - vla
  - flow-matching
  - mujoco
  - so-101
  - simulation
---

# SageVLA-A2, fine-tuned on a simulated SO-101 pick-and-place task

This checkpoint is [InternRobotics/SageVLA-A2-base](https://huggingface.co/InternRobotics/SageVLA-A2-base)
(revision `{hf.get('base', {}).get('revision', '')[:8]}`), fine-tuned on expert demonstrations of the SO-101 arm in MuJoCo.
The task: lift a cube and hold it on the left or on the right. Only the instruction names the side.

**Simulation only.** No result here comes from a physical robot.

## Attribution and license

- SageVLA-A2 and SageVLA-A2-base: Copyright (c) 2026 Shanghai AI Laboratory, license CC BY-NC-SA 4.0.
  Code: [Sage-PhysicalAI/SageVLA-A-series](https://github.com/Sage-PhysicalAI/SageVLA-A-series/tree/{pins.UPSTREAM_COMMIT}).
  Paper: [arXiv 2612.06090](https://arxiv.org/abs/2612.06090).
- This fine-tuned checkpoint is a derivative work. It has the same license:
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). No commercial use.
  Changes: full fine-tuning of all weights on our SO-101 data (see Training).
- The backbone starts from [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0).
  The model code also loads [physical-intelligence/fast](https://huggingface.co/physical-intelligence/fast) (Apache-2.0)
  and [TencentARC/IBQ-Tokenizer-16384-Pretrain](https://huggingface.co/TencentARC/IBQ-Tokenizer-16384-Pretrain) (Apache-2.0).
- The SO-101 scene: MuJoCo Playground `SO101PickCube` and the MuJoCo Menagerie SO-101 model (Apache-2.0).

## Results (closed loop, CPU MuJoCo, 6 s episodes)

Success: the cube centre ends within 5 cm of the named goal. 20 episodes for each goal and each instruction set.
"train": the 2 training instructions. "paraphrase": 2 new wordings. Same seeds for every row.

| model | reasoning | instructions | left | right | all | 95 % Wilson | median ms per chunk (shared GPU) |
|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

{outcome_line}

Latency of one chunk with the model alone on one GPU ({bench_gpu}), after 2 warm-up chunks:

| run | float type | reasoning | median ms | p90 ms |
|---|---|---|---|---|
{chr(10).join(bench_rows)}

The same protocol with Nemotron-VLA (a DDPM head on frozen encoders; train / paraphrase):

| model | train | paraphrase |
|---|---|---|
{chr(10).join(nemo_rows)}

## Training

- Data: SO-101 expert demonstrations (a PPO expert in MuJoCo Playground), {data_line or 'see summary.json'}.
- Upstream fine-tuning script, DeepSpeed ZeRO-2, Muon optimizer, {t_cfg.get('gpus')} GPUs x batch {t_cfg.get('batch_size')}
  (the largest-throughput batch size at or under {t_cfg.get('memory_cap')} of the GPU memory in a short probe).{probe_line}
- {t_cfg.get('steps')} steps, learning rate {t_cfg.get('lr')}, warmup {t_cfg.get('warmup')}, decay to {t_cfg.get('decay_lr')}.
- Action mode `delta` on the 5 arm joints, gripper absolute. Statistics: `stats.json` (key `{pins.ROBOT_TYPE}`).
- Mean loss terms of the last 10 % of the logged steps: {json.dumps({k: round(v, 4) for k, v in (tr.get('last_10pct_mean') or {}).items() if k.startswith('loss')})}.
- Compared with the base file, {cmp.get('changed')} of {cmp.get('tensors')} tensors changed
  ({100 * cmp.get('params_changed', 0) / max(1, cmp.get('params', 1)):.1f} % of the parameters).

## Use

Install the upstream code at commit `{pins.UPSTREAM_COMMIT[:7]}` (its `tutorials/installation.md`), add the robot schema
`so101_mujoco.yaml`, and load the folder with `SageVLAA2Policy.from_pretrained`. The schema maps 5 arm joints to
slots 0-4 and the gripper to slot 7 of the 32-dim layout. State and action: joint angles in radians, relative to the
hover pose of the task.

## Files (SHA-256)

| file | SHA-256 |
|---|---|
{sha_rows}
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=pathlib.Path, required=True)
    parser.add_argument("--summary", type=pathlib.Path, required=True)
    parser.add_argument("--checkpoint", type=pathlib.Path, default=None)
    parser.add_argument("--data", type=pathlib.Path, default=pins.ROOT.parent)
    args = parser.parse_args()
    ckpt = args.checkpoint or args.run / "train" / "checkpoints" / "last" / "pretrained_model"
    base = pins.HF_HOME / "hub" / "models--InternRobotics--SageVLA-A2-base" / "snapshots" / pins.HF["base"]["revision"]
    summary = json.loads(args.summary.read_text())
    hf_dir = args.data / "hf_staging" / NAME
    kg_dir = args.data / "kaggle_staging" / "models" / NAME
    inst = kg_dir / "pytorch" / "so101-mujoco"
    for d in (hf_dir, inst):
        d.mkdir(parents=True, exist_ok=True)
    for name in ("model.safetensors", "stats.json"):
        place(ckpt / name, hf_dir / name)
    # The trainer writes the local path of the base snapshot into config.json; only lerobot's make_policy (training)
    # reads it. The staged copy names the Hugging Face repository of the base model instead.
    config = json.loads((ckpt / "config.json").read_text())
    config["pretrained_path"] = pins.HF["base"]["repo"]
    (hf_dir / "config.json").unlink(missing_ok=True)
    (hf_dir / "config.json").write_text(json.dumps(config, indent=4) + "\n")
    sums = {name: sha256(hf_dir / name) for name in FILES}
    cmp_path = hf_dir / "compare_base.json"
    if cmp_path.is_file() and json.loads(cmp_path.read_text()).get("sha256") == sums["model.safetensors"]:
        cmp = json.loads(cmp_path.read_text())
    else:
        cmp = compare_base(hf_dir / "model.safetensors", base / "model.safetensors")
        cmp["sha256"] = sums["model.safetensors"]
        cmp_path.write_text(json.dumps(cmp, indent=1) + "\n")
    (hf_dir / "results").mkdir(exist_ok=True)
    shutil.copy2(args.summary, hf_dir / "results" / "summary.json")
    (hf_dir / "README.md").write_text(card(summary, sums, cmp))
    (hf_dir / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in sums.items()))

    for name in (*FILES, "README.md", "SHA256SUMS"):
        place(hf_dir / name, inst / name)
    (kg_dir / "model-metadata.json").write_text(json.dumps({
        "ownerSlug": KAGGLE_USER, "title": "SageVLA-A2 SO-101 MuJoCo", "slug": NAME,
        "subtitle": "SageVLA-A2-base fine-tuned on a simulated SO-101 pick-and-place task",
        "isPrivate": True, "description": (hf_dir / "README.md").read_text().split("---\n", 2)[-1],
        "publishTime": "", "provenanceSources": f"https://huggingface.co/{HF_USER}/{NAME}"}, indent=1) + "\n")
    (inst / "model-instance-metadata.json").write_text(json.dumps({
        "ownerSlug": KAGGLE_USER, "modelSlug": NAME, "instanceSlug": "so101-mujoco", "framework": "pyTorch",
        "overview": "Full fine-tune of SageVLA-A2-base (Qwen3.5-4B + flow-matching action expert) on SO-101 in MuJoCo.",
        "usage": "Load with SageVLAA2Policy.from_pretrained of github.com/Sage-PhysicalAI/SageVLA-A-series at "
                 f"commit {pins.UPSTREAM_COMMIT[:7]}; see README.md.",
        "licenseName": KAGGLE_LICENSE, "fineTunable": True, "trainingData": [],
        "modelInstanceType": "BaseModel", "baseModelInstanceId": 0,
        "externalBaseModelUrl": "https://huggingface.co/InternRobotics/SageVLA-A2-base"}, indent=1) + "\n")
    print(json.dumps({"hf": str(hf_dir), "kaggle": str(kg_dir), "sha256": sums,
                      "changed_tensors": f"{cmp['changed']}/{cmp['tensors']}"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
