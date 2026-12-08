"""Stage the drone-trained EpiFlow policies as a Hugging Face model folder (no upload).

    python -m integrations.drone_mujoco.safe_offline.stage_hf --run RUN_DIR --out $IMV_DATA/hf_staging/x2-gates-epiflow

RUN_DIR is a finished run of slurms/epiflow_drone.sh (it holds summary.json and epiflow_s*/). The folder
gets the EpiFlow seeds only (not BC, IQL or the sweep), each with its checkpoint, ONNX files, JSON
descriptions and held-out evaluation, plus a model card with the numbers of summary.json.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt(rate: float, ci) -> str:
    return f"{100 * rate:.1f} % [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


REPO = "https://github.com/anatolicvs/intelligentmachinevision"
SCRIPTED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "scripted_summary.json")


def _data_line(name: str) -> str:
    if "x2_gates_mixed" in name:
        return ("The training data comes from the drone RL lesson (`integrations/drone_mujoco/rl/dataset.py`): "
                "60 % from a PPO policy with action noise from 0 to 0.4, 20 % from a cascade PID pilot and 20 % "
                "random actions. Only 13 % of its episodes reach the finish.")
    return "The training data comes from our scripted gate pilot with action noise and random actions (`scripted.py`)."


def _pct(v: dict, name: str) -> str:
    return f"{100 * v[name]['success']['rate']:.1f} %"


def _scripted_line() -> str:
    """One sentence on the run with scripted data, from the results file of the repository (empty if absent)."""
    if not os.path.exists(SCRIPTED):
        return ""
    with open(SCRIPTED) as f:
        v = json.load(f)["variants"]
    if not all(k in v for k in ("epiflow", "epiflow+teacher", "bc")):
        return ""
    return (f" With cleaner scripted data the gap is wider: the teacher finishes {_pct(v, 'epiflow+teacher')} of the "
            f"courses, behavior cloning {_pct(v, 'bc')}, and the one-step actor {_pct(v, 'epiflow')} "
            f"([`results/scripted_summary.json`]({REPO}/blob/main/integrations/drone_mujoco/safe_offline/results/scripted_summary.json)).")


def card(summary: dict, meta: dict, seeds: list) -> str:
    v = summary["variants"]
    rows = []
    for name in ("epiflow", "epiflow+qs_filter", "epiflow+teacher", "epiflow_paper", "bc", "iql"):
        if name in v:
            a = v[name]
            nominal = f"{sum(map(bool, a['nominal_success']))} of {len(a['nominal_success'])}"
            rows.append(f"| {name} | {len(a['seeds'])} | {a['episodes']} | {_fmt(a['success']['rate'], a['success']['wilson95'])} "
                        f"| {_fmt(a['crash']['rate'], a['crash']['wilson95'])} | {_fmt(a['contact']['rate'], a['contact']['wilson95'])} "
                        f"| {a['gates_mean']:.2f} | {nominal} |")
    data = meta["data_stats"]
    cfg = meta["config"]
    compare = " and ".join(f"{label} ({_pct(v, k)})" for k, label in (("bc", "behavior cloning"), ("iql", "IQL")) if k in v)
    teacher = (f"The flow teacher inside these same checkpoints finishes {_pct(v, 'epiflow+teacher')} of the held-out courses; "
               f"the one-step actor distilled from it finishes {_pct(v, 'epiflow')}." if "epiflow+teacher" in v else "")
    qs = (f"The run-time safety filter on `Q_s` moves the success rate from {_pct(v, 'epiflow')} to "
          f"{_pct(v, 'epiflow+qs_filter')}, inside the noise of the evaluation. A filter can veto actions; "
          f"it cannot add skill that the actor lacks." if "epiflow+qs_filter" in v else "")
    return f"""---
license: apache-2.0
library_name: pytorch
pipeline_tag: reinforcement-learning
tags:
- reinforcement-learning
- offline-rl
- safe-rl
- flow-matching
- drone
- mujoco
- onnx
---

# EpiFlow policies for the X2 drone gate course

These are {len(seeds)} policies for a simulated Skydio X2 quadrotor, one for each training seed.
They fly a course of three gates and a finish plane in MuJoCo.
Each one was trained offline with EpiFlow (Tayal, Tayal and Prakash, [arXiv 2602.08054](https://arxiv.org/abs/2602.08054)):
the policy learned from a fixed data set and never flew in the simulator during training.
We wrote the method in PyTorch from the equations of the paper.
The code, the experiments and a longer write-up are in the [intelligentmachinevision repository]({REPO})
([`reinforcement_learning/epiflow/`]({REPO}/tree/main/reinforcement_learning/epiflow),
[`integrations/drone_mujoco/safe_offline/`]({REPO}/tree/main/integrations/drone_mujoco/safe_offline)).

These policies do not fly well.
On held-out tracks they finish the course in {_pct(v, 'epiflow')} of the episodes. {compare[0].upper() + compare[1:]} do better on the same data.
We publish them anyway, because the reasons are instructive and because the numbers should be checkable.
Use them to study the method, not as a controller. All results come from simulation; no policy flew a real drone.

## What limits them

- **The data.** {_data_line(meta['data'])} An offline method rarely does much better than the behavior in its data.
- **The distillation step.** EpiFlow trains a flow-matching teacher and then distills it into a one-step actor (Eq. 17 of the paper).
  {teacher}{_scripted_line()}
- **The safety filter.** {qs}

## Quick start

The ONNX graph takes the raw observation and normalizes it inside. Pass `eta = 0` for the deterministic action.

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

path = hf_hub_download("anatolicvs/x2-gates-epiflow", "seed_0/onnx/policy_b1.onnx")
policy = ort.InferenceSession(path)
obs = np.zeros((1, 46), np.float32)  # 46 numbers; layout: OBS_LAYOUT in integrations/drone_mujoco/rl/export.py
eta = np.zeros((1, 4), np.float32)   # flow noise; zero gives the deterministic action
action = policy.run(["action"], {{"obs": obs, "eta": eta}})[0]  # thrust and three body rates, 50 Hz
```

| File | Content |
|---|---|
| `seed_K/agent.pt` | PyTorch checkpoint: all networks, the configuration and the observation statistics |
| `seed_K/onnx/policy_b1.onnx`, `policy_dyn.onnx` | The one-step actor, batch 1 and dynamic batch. Inputs `obs` (46) and `eta` (4), output `action` (4) |
| `seed_K/onnx/safety_value_*.onnx` | The learned safety value `V_s(obs)`. A negative value means the data predicts a crash |
| `seed_K/onnx/epigraph_value_*.onnx` | The learned epigraph value `V_hat(obs, z)` |
| `seed_K/onnx/*.json` | Input and output names, shapes, normalization and the ONNX parity check |
| `seed_K/eval_heldout.json` | Every held-out episode of the evaluation below |
| `seed_K/train_meta.json` | Configuration, training time, data statistics and value diagnostics |
| `summary.json` | All methods of the run, with 95 % intervals |

## Training

| Item | Value |
|---|---|
| Data | `{meta['data']}`: {data['transitions']} transitions, {data['episodes']} episodes, {data['cost_steps']} crash steps |
| Constraint `l(x)` | Signed distance in meters between the X2 collision shapes and the nearest floor or gate shape, clipped to [-0.5, 1.0]; -0.5 after a crash |
| Settings | tau {cfg['expectile']}, lambda {cfg['lam']}, alpha {cfg['alpha']}, gamma {cfg['gamma']}, {meta['steps']} steps, critics {cfg['critic_hidden']}, actor {cfg['actor_hidden']} |
| Safety backup | `{cfg.get('safety_target', 'paper')}`. `discounted_hj` is `(1 - gamma) l + gamma min(l, V')`, as in the upstream code; `paper` is `min(l, gamma V')`, Eq. 8 of the paper |
| Hardware | {meta['device']}, {meta['train_s']:.0f} s for seed {meta['seed']} |

## Evaluation

We fixed the protocol `{summary['protocol']}` (`integrations/drone_mujoco/rl/evaluate.py`) before training.
Every episode gets its own randomly rotated track, randomized dynamics, wind and sensor noise, and none of these tracks appears in the training data.
Rates pool all seeds; the brackets are 95 % Wilson intervals.

| Method | Seeds | Episodes | Course success | Crash (any) | Contact | Gates passed (mean of 3) | Nominal track flown |
|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

- `epiflow` is the published policy.
- `epiflow+qs_filter` runs the same networks with a filter: when `Q_s(obs, action) < 0`, it takes the action with the highest `Q_s` among 17 actor samples (`eta = 0` and 16 fixed noise vectors).
- `epiflow+teacher` is the flow teacher inside the same checkpoints (10 Euler steps). It is a diagnostic, not a published policy.
- `epiflow_paper` is the same method with the safety backup written in the paper.
- BC is flow-matching behavior cloning. IQL is implicit Q-learning with the crash penalty in the reward. Both use the same data and evaluation.
- "Crash (any)" counts contact, a missed gate and leaving the flight area. "Nominal track" is one episode without randomization.

## Limits

- Simulation only. The drone model has linear drag, motor lag and the wind of the environment, and no other aerodynamics.
- A negative `V_s` says what the data predicts. It is not a proof of safety.

## License

Apache-2.0 for the weights and the code. The X2 model comes from MuJoCo Menagerie (Apache-2.0, assets by Skydio).
The upstream EpiFlow code and data were not used to train these policies.
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    with open(os.path.join(args.run, "summary.json")) as f:
        summary = json.load(f)
    seeds = sorted(glob.glob(os.path.join(args.run, "epiflow_s*")))
    os.makedirs(args.out, exist_ok=True)
    manifest = []
    for sd in seeds:
        k = sd.rsplit("_s", 1)[1]
        dst = os.path.join(args.out, f"seed_{k}")
        os.makedirs(dst, exist_ok=True)
        for name in ("agent.pt", "eval_heldout.json", "eval_nominal.json", "train_meta.json"):
            shutil.copy2(os.path.join(sd, name), dst)
        shutil.copytree(os.path.join(sd, "onnx"), os.path.join(dst, "onnx"), dirs_exist_ok=True)
    shutil.copy2(os.path.join(args.run, "summary.json"), args.out)
    with open(os.path.join(seeds[0], "train_meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write(card(summary, meta, seeds))
    for root, _, files in os.walk(args.out):
        for fn in sorted(files):
            if fn == "MANIFEST.tsv" and root == args.out:
                continue  # an earlier staging run left it
            p = os.path.join(root, fn)
            manifest.append(f"{os.path.relpath(p, args.out)}\t{os.path.getsize(p)}\t{_sha(p)}")
    with open(os.path.join(args.out, "MANIFEST.tsv"), "w") as f:
        f.write("\n".join(sorted(manifest)) + "\n")
    print(f"staged {len(seeds)} seeds, {len(manifest)} files into {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
