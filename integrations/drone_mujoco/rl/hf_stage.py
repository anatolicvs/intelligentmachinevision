"""Stage the Hugging Face model folder of the gate-course policy (no upload).

The folder gets the export (export.py), the held-out results of the policy and its arm, and a model card.

    python -m integrations.drone_mujoco.rl.hf_stage --ckpt RUN/AB_s0/final.pt --summary results/summary.json \
        --eval RUN/eval/heldout_AB_s0_final.json --out $IMV_DATA/hf_staging/x2-gate-ppo
"""

from __future__ import annotations

import argparse
import json
import os

CARD = """---
license: apache-2.0
library_name: onnx
tags:
- reinforcement-learning
- robotics
- quadrotor
- mujoco
- ppo
- simulation
pipeline_tag: reinforcement-learning
---

# X2 Gate PPO

A PPO policy flies the Skydio X2 quadrotor of MuJoCo Menagerie through three gates in simulation.
It sends collective thrust and body rates (CTBR) at 50 Hz.
A rate controller and the X2 mixer turn them into four rotor thrusts at 250 Hz.
All results are simulation results. This policy never flew a real drone.

| Item | Value |
|---|---|
| Training | {what} |
| Steps | {steps:,} policy steps at 50 Hz in total (both stages) |
| Network | MLP 2 x 128, LeakyReLU 0.2; this file holds the actor (the mean of the Gaussian) |
| Code | `integrations/drone_mujoco/rl/` of [anatolicvs/intelligentmachinevision](https://github.com/anatolicvs/intelligentmachinevision) |
| Simulator | MuJoCo 4.1.0, Skydio X2 of MuJoCo Menagerie `526cc49` (Apache-2.0) |

## Files

| File | Content |
|---|---|
| `policy.onnx` | opset 17, input `obs` (batch, 46) float32, output `action` (batch, 4) float32; normalization inside |
| `policy_b1.onnx` | the same graph with batch 1 |
| `model.safetensors` | actor weights, `obs_mean`, `obs_var`, `log_std` |
| `config.json` | observation layout, action meaning, loop rates, training settings |
| `io_spec.json` | names, shapes and SHA-256 of the ONNX files |
| `parity.json` | max abs action difference: PyTorch vs onnxruntime vs NumPy |
| `heldout.json` | the 256 episodes of the held-out test of this policy |

## Held-out test

The test `heldout_v1` has 256 random rotated tracks.
Each episode draws its own mass, inertia, thrust, motor lag, rotor drag, latency, wind and sensor noise.
The seeds of the test are not training seeds. The policy acts with the mean of its Gaussian.

| Policy | Success | Crash | Gates passed (of 3) | Lap time (s) |
|---|---|---|---|---|
{rows}

Success and crash: rate with the 95 % Wilson interval. Gates and lap time: mean with the 95 % bootstrap interval.
Arm rows: the mean over 3 seeds with a 95 % t interval; n = 3 x 256 episodes. S_A = S_B = 50M policy steps.

{findings}

## Use

```python
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("policy.onnx", providers=["CPUExecutionProvider"])
obs = np.zeros((1, 46), dtype=np.float32)  # the observation of x2_gate_env (see config.json)
action = sess.run(None, {{"obs": obs}})[0]  # (1, 4) in [-1, 1]
```

The action needs the rate controller and the mixer of `physics.py` and the frames of `x2_gate_env.py`.

## Limits

- Simulation only. The model of the X2 has no battery sag, no propeller aerodynamics beyond linear drag and no sensor bias.
- The observation holds the true gate corners with noise. A real drone needs a perception stack for them.
- The training conditions cover the ranges of the test. Wind above 3 m/s and latency above 40 ms are out of range.
"""


def _fmt_rate(r, ci):
    return f"{100 * r:.1f} % [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


def rows(summary: dict, policy_eval: dict) -> str:
    out = []
    s = policy_eval["summary"]
    lap = f"{s['lap_time_mean_s']:.2f} [{s['lap_time_ci95'][0]:.2f}, {s['lap_time_ci95'][1]:.2f}]" if s["lap_time_mean_s"] else "-"
    out.append(
        f"| this policy | {_fmt_rate(s['success_rate'], s['success_ci95'])} | {_fmt_rate(s['crash_rate'], s['crash_ci95'])} | "
        f"{s['gates_mean']:.2f} [{s['gates_ci95'][0]:.2f}, {s['gates_ci95'][1]:.2f}] | {lap} |"
    )
    for arm, row in summary["heldout"].items():
        sc, cr, ga = row["success"], row["crash"], row["gates"]
        lap = f"{row['lap_time_s']['mean']:.2f}" if row["lap_time_s"]["mean"] else "-"
        seeds = f" ({row['seeds']} seeds)" if row["seeds"] > 1 else ""
        out.append(
            f"| {arm}{seeds} | {100 * sc['mean']:.1f} % [{100 * sc['t95'][0]:.1f}, {100 * sc['t95'][1]:.1f}] |"
            f" {100 * cr['mean']:.1f} % | {ga['mean']:.2f} | {lap} |"
            if row["seeds"] > 1
            else f"| {arm} | {_fmt_rate(sc['mean'], sc['pooled_wilson95'])} | {_fmt_rate(cr['mean'], cr['pooled_wilson95'])} |"
            f" {ga['mean']:.2f} | {lap} |"
        )
    return "\n".join(out)


def findings(summary: dict, policy_key: str) -> str:
    """Two facts for the card: the fixed-track outcome and the paired comparison with training from scratch."""
    nom = summary["nominal"]
    own = nom.get(policy_key, {})
    own_text = "finishes it" if own.get("success_rate") == 1.0 else f"crashes after {own.get('gates_mean', 0):.0f} gates"
    a_laps = [v["lap_time_mean_s"] for k, v in nom.items() if k.startswith("A_s") and v["lap_time_mean_s"]]
    lines = [
        f"On the fixed rotated track without disturbances (`nominal_fixed_v1`, one deterministic episode), this policy {own_text}.",
        f"The stage-A policies finish that track in {min(a_laps):.2f} to {max(a_laps):.2f} s." if a_laps else "",
    ]
    for d in summary["paired_success_difference"]:
        if d["difference"] is not None and d["a"].startswith("B from scratch"):
            lo, hi = d["bootstrap95"]
            lines.append(
                f"'{d['b']}' minus '{d['a']}': {100 * d['difference']:+.1f} success points "
                f"[{100 * lo:+.1f}, {100 * hi:+.1f}], paired bootstrap."
            )
    return "\n".join(line for line in lines if line)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--eval", required=True, help="evaluate.py result of this checkpoint (heldout)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--what", default="PPO stage A (nominal, fixed track), then stage B (random tracks and conditions); seed 0")
    args = ap.parse_args(argv)
    from integrations.drone_mujoco.rl.export import export

    parity = export(args.ckpt, args.out)
    if not parity["pass"]:
        raise SystemExit(f"parity failed: {parity}")
    with open(args.summary) as f:
        summary = json.load(f)
    with open(args.eval) as f:
        ev = json.load(f)
    ev["policy"] = os.path.basename(ev["policy"])
    with open(os.path.join(args.out, "heldout.json"), "w") as f:
        json.dump(ev, f, indent=1)
    with open(os.path.join(args.out, "config.json")) as f:
        training = json.load(f)["training"]
    steps = training["steps"] + training.get("init_steps", 0)
    with open(os.path.join(args.out, "README.md"), "w") as f:
        key = f"{os.path.basename(os.path.dirname(args.ckpt))}_{os.path.splitext(os.path.basename(args.ckpt))[0]}"
        f.write(CARD.format(what=args.what, steps=steps, rows=rows(summary, ev), findings=findings(summary, key)))
    for name in os.listdir(args.out):
        os.chmod(os.path.join(args.out, name), 0o644)
    print(f"staged {args.out}: {sorted(os.listdir(args.out))}")


if __name__ == "__main__":
    main()
