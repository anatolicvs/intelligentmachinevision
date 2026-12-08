"""Stage the SO-101 RLlib policy for the Hugging Face Hub: files and model card, no upload (ours).

  python -m reinforcement_learning.rllib.stage_hub --run RUN --out $IMV_DATA/hf_staging/so101-wordgoal-rllib-ALGO
ALGO is the algorithm of the exported policy in lower case (RUN/export/ALGO): appo or ppo.
RUN is the folder of a slurms/rllib_so101.sh job. The folder gets the export files (policy.onnx, policy.safetensors,
policy_config.json, export.json), the evaluation summaries and README.md (the model card). The card takes every
number from these files. A scan for host names and paths runs at the end (tools/public_export.py).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

from .report import scrub

REPO = pathlib.Path(__file__).resolve().parents[2]
FILES = ("policy.onnx", "policy.safetensors", "policy_config.json", "export.json")


def line(s: dict) -> str:
    a = s["all"]
    return (f"{a['success']}/{a['episodes']} (Wilson 95 % [{a['wilson95'][0]:.2f}, {a['wilson95'][1]:.2f}]); "
            f"left {s['left']['success']}/{s['left']['episodes']}, right {s['right']['success']}/{s['right']['episodes']}")


def card(run: pathlib.Path, algo: str, evals: dict, export: dict, train: dict, cfg: dict, fresh: dict) -> str:
    err = export["errors"]
    lat = export["latency_batch1"]
    rows = "\n".join(f"| {name} | {line(e['summary'])} |" for name, e in evals.items())
    fresh_rows = "\n".join(f"| {name} | {line(e['summary'])} |" for name, e in fresh.items())
    fresh_part = f"""
### New episodes after the choice

The choice of the published policy used the episodes above (see Limits). So we evaluated the chosen policy again
on new episodes: evaluation seed 20000, 50 episodes for each goal, the same rules.

| Policy | Success |
|---|---|
{fresh_rows}
""" if fresh else ""
    return f"""---
license: apache-2.0
library_name: onnx
tags: [reinforcement-learning, robotics, mujoco, rllib, so-101, onnx]
pipeline_tag: reinforcement-learning
---

# SO-101 word-goal pick and place: RLlib {algo} policy (ONNX)

A state policy for the SO-101 arm in the MuJoCo Playground task `SO101PickCube`.
The policy picks the cube and puts it at the goal that a word names: `left` or `right`.
Ray RLlib 2.61.0 trained it with {algo} on CPU MuJoCo. It is a simulation result only: no real arm ran it.

| Item | Value |
|---|---|
| Repository of the lesson | `intelligentmachinevision`, folder `reinforcement_learning/rllib/` |
| Algorithm | {algo}, RLlib 2.61.0 new API stack, {train.get('env_runners')} env runners, {train.get('learners')} learners (1 GPU each) |
| Training | Seed {train.get('seed')}: {train.get('env_steps', 0) / 1e6:.0f} M env steps in {train.get('wall_s', 0) / 60:.0f} min{train.get('stop_note', '')} |
| Weights | {train.get('origin')} |
| Simulator | MuJoCo Playground `SO101PickCube` (CPU MuJoCo via the Playground torch step), Menagerie `robotstudio_so101` |
| Observation | 26 float32: joint positions (6), joint velocities (6), gripper-to-cube (3), cube-to-goal (3), last action (6), goal one-hot (2: left, right) |
| Action | 6 float32: joint position offsets as in the Playground task, clipped to +-{cfg['action_limit']} |
| Network | MLP {cfg['hidden']} ELU, the mean of the Gaussian policy (no sampling) |
| Normalization | Inside the ONNX graph: `clip((obs - mean) / (std + 1e-8), -{cfg['observation_filter']['clip']}, {cfg['observation_filter']['clip']})`, RLlib MeanStdFilter state after {cfg['observation_filter']['count']} observations |
| License | Apache-2.0 (weights and code). The simulator and the robot model are Apache-2.0 |

## Files

| File | Content |
|---|---|
| `policy.onnx` | Input `obs` [B, 26], output `action` [B, 6], opset 17 |
| `policy.safetensors` | The same weights and the filter `mean` and `std` |
| `policy_config.json` | Layout, sizes, clip values |
| `export.json` | ONNX Runtime against PyTorch and the CPU latency |
| `eval_*.json` | The evaluation summaries below |

## Evaluation

Protocol of the lesson: the episode plan with evaluation seed 10000, 20 episodes for each goal, 300 control steps
(6 s), success if the cube centre ends within 5 cm of the named goal.

| Policy | Success |
|---|---|
{rows}

The rsl_rl expert is the PPO policy that the MuJoCo Playground trains for this task (not in this repository).
{fresh_part}
## Export check

| Check | Value |
|---|---|
| Largest absolute error, ONNX Runtime against PyTorch, {err['random_around_filter_stats']['n']} random observations | {err['random_around_filter_stats']['max_abs_error']:.2e} |
| Same, {err.get('rollout_observations', {}).get('n', 0)} observations of 2 SO-101 episodes | {err.get('rollout_observations', {}).get('max_abs_error', float('nan')):.2e} |
| Latency at batch 1, ONNX Runtime 1.32.0, 1 thread of {export.get('cpu')} (median, p99) | {lat['onnxruntime']['median_ms']:.3f} ms, {lat['onnxruntime']['p99_ms']:.3f} ms |
| Latency at batch 1, PyTorch 2.15.0, same thread (median, p99) | {lat['torch']['median_ms']:.3f} ms, {lat['torch']['p99_ms']:.3f} ms |

## Use

```python
import numpy as np, onnxruntime as ort
sess = ort.InferenceSession("policy.onnx", providers=["CPUExecutionProvider"])
obs = np.zeros((1, 26), np.float32)          # 24 task values, then [1, 0] for "left" or [0, 1] for "right"
action = sess.run(None, {{"obs": obs}})[0]     # [1, 6]
```

## Limits

- {train.get('seeds_note')}
- The published policy is the best of several evaluated candidates on the episodes of the first table: the final
  and the picked checkpoint of APPO and PPO, in each seed. So the first table is optimistic for this policy. The
  table of new episodes has no such choice in it.
- The success interval covers the evaluation episodes, not the training seeds.
- The observation needs the cube position from the simulator. A real arm needs a cube detector for it.
- Not tested on a real SO-101 arm.
"""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds-note", default="One training seed.",
                   help="one sentence on the training seeds for the Limits section of the card")
    args = p.parse_args()
    run, out = pathlib.Path(args.run), pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    algo = (run / "export" / "ALGO").read_text().strip()
    eval_dir = (run / "export" / "EVAL_DIR").read_text().strip() if (run / "export" / "EVAL_DIR").is_file() else algo
    origin = "the final checkpoint of the run"
    if eval_dir.endswith("_picked"):
        chosen = json.loads((run / "eval" / eval_dir / "pick.json").read_text())["chosen"]
        origin = (f"the kept checkpoint after iteration {chosen['iter']}, chosen by the highest training success "
                  f"({100 * chosen['so101_success']:.0f} % of the last 200 training episodes)")
    for name in FILES:
        if name.endswith(".json"):
            (out / name).write_text(scrub((run / "export" / name).read_text()))
        else:
            shutil.copy(run / "export" / name, out / name)
    evals = {}
    for name, f in ((f"RLlib {algo}, ONNX Runtime (this file)", run / "export" / "so101_eval_onnx.json"),
                    (f"RLlib {algo}, PyTorch checkpoint", run / "eval" / eval_dir / "so101_eval_checkpoint.json"),
                    ("rsl_rl PPO expert of the Playground", run / "eval" / "expert" / "so101_eval_expert.json")):
        if f.is_file():
            d = json.loads(f.read_text())
            evals[name] = d
            short = {"export": "onnx", eval_dir: "checkpoint"}.get(f.parent.name, f.parent.name)
            (out / f"eval_{short.lower()}.json").write_text(scrub(json.dumps(
                {k: d[k] for k in ("policy", "protocol", "summary", "seconds", "workers")}, indent=1)) + "\n")
    seed_dir = sorted(run.glob(f"{algo}_s*"))[0]
    cfg_run = json.loads((seed_dir / "config.json").read_text())["args"]
    last = json.loads((seed_dir / "metrics.jsonl").read_text().splitlines()[-1])
    summary = json.loads((seed_dir / "summary.json").read_text()) if (seed_dir / "summary.json").is_file() else None
    train = {"env_runners": cfg_run["env_runners"], "learners": cfg_run["learners"], "seed": cfg_run["seed"],
             "wall_s": summary["wall_s"] if summary else last["wall_s"],
             "env_steps": (summary["last"] if summary else last).get("env_steps_sampled", 0),
             "stop_note": "" if summary else " (we stopped the job before its time limit)",
             "seeds_note": args.seeds_note}
    fresh = {}
    for name, f in ((f"RLlib {algo}, ONNX Runtime (this file)", run / "export" / "so101_eval_onnx_fresh.json"),
                    ("rsl_rl PPO expert of the Playground", run / "eval" / "expert" / "so101_eval_expert_fresh.json")):
        if f.is_file():
            d = json.loads(f.read_text())
            fresh[name] = d
            short = "onnx" if f.parent.name == "export" else "expert"
            (out / f"eval_{short}_fresh.json").write_text(scrub(json.dumps(
                {k: d[k] for k in ("policy", "protocol", "summary", "seconds", "workers")}, indent=1)) + "\n")
    cfg = json.loads((out / "policy_config.json").read_text())
    export = json.loads((out / "export.json").read_text())
    train["origin"] = origin
    (out / "README.md").write_text(card(run, algo, evals, export, train, cfg, fresh))
    sys.path.insert(0, str(REPO / "tools"))
    import public_export
    rules, findings = public_export.load_rules(), []
    for f in sorted(out.iterdir()):
        if f.suffix in (".md", ".json"):
            findings += public_export.scan(f.name, f.read_bytes(), rules)
    print(f"[stage] {out.name}: {sorted(x.name for x in out.iterdir())}; leak findings: {len(findings)}")
    for item in findings:
        print("  ", item)
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
