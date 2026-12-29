# SPDX-License-Identifier: Apache-2.0
"""Feasibility without learning: the best chunk that each action space can play toward a box-aware expert.

At each decision, a noise-free expert that knows the true box height plans its chunk a* in a copy of the scene.
    residual oracle:  y = clip((a* - a_base) / beta, -1, 1)          a = clip(a_base + beta y)
    noise oracle:     w = argmin over [-b, b]^D of rms(clip(Phi(s, w)) - a*)   (inverse, then Adam in the box)
If the noise oracle fails where the residual oracle succeeds, the chunks of this expert lie outside the image of
the box. The oracle tests one plan (one clearance, one speed); a learner can still find another path in the image.

    python -m vla.flow_rl_steering.oracle --base OUT/base.pt --out OUT/oracle.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

from . import env as E
from . import flow_policy
from .expert import expert_command
from .stats import wilson
from .steering import EVAL_SEED, SteeredBatch

PLAN_MARGIN, PLAN_SPEED = 0.05, 0.8   # the expert of the oracle: clearance beyond the radius, cruise speed


def expert_chunks(sb: SteeredBatch, side: np.ndarray) -> np.ndarray:
    """The noise-free expert chunk (B, D) of each copy, planned with MuJoCo from the current states."""
    env, B = sb.env, sb.env.batch
    state = env.state.copy()
    out = np.zeros((B, sb.H, 2))
    for k in range(sb.H):
        cmd = expert_command(state[:, 1:3], env.goal, side, np.full(B, PLAN_MARGIN), np.full(B, PLAN_SPEED),
                             env.half_y)
        out[:, k] = cmd
        state = env.simulate(state, np.repeat(cmd[:, None], E.SUBSTEPS, axis=1))[:, -1]
    return out.reshape(B, -1)


def run(base, variant: str, kind: str, bound: float, episodes: int, device: str, iters: int, seed: int = 0) -> dict:
    sb = SteeredBatch(base, variant, episodes, "residual" if kind in ("residual", "expert") else "noise", bound,
                      seed, device)
    o = sb.reset(EVAL_SEED + np.arange(episodes))
    side = np.where(sb.env.positions()[:, 1] + sb.env.goal[:, 1] >= 0, 1.0, -1.0)
    succ = np.zeros(episodes, bool)
    rms = []
    while not sb.env.done.all():
        target = torch.as_tensor(expert_chunks(sb, side), dtype=torch.float32, device=device)
        if kind == "expert":
            y = torch.zeros_like(target)
            sb.a_base = target                          # play the expert chunk itself
        elif kind == "residual":
            y = ((target - sb.a_base) / bound).clamp(-1.0, 1.0)
        else:
            s = o[:, :6]
            w, _ = base.refine(s, target, base.invert(s, target), bound, iters, clip=True)
            y = w / bound
        live = ~sb.env.done
        played = sb.chunk(y).clamp(-1.0, 1.0)
        rms.append(((played - target) ** 2).mean(1).sqrt()[torch.as_tensor(live, device=device)].cpu().numpy())
        o, _, _, res = sb.step(y, auto_reset=False)
        succ |= res.success
    k = int(succ.sum())
    return {"variant": variant, "kind": kind, "bound": bound, "episodes": episodes, "successes": k,
            "success": k / episodes, "wilson95": wilson(k, episodes),
            "rms_to_expert_median": float(np.median(np.concatenate(rms)))}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--heights", type=float, nargs="+", default=[0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60],
                    help="box half heights; 0.25 is the nominal box")
    ap.add_argument("--betas", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--noise-bounds", type=float, nargs="+", default=[1.5, 3.0])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    start = time.time()
    base = flow_policy.load(args.base, args.device)
    rows = []
    for h in args.heights:
        E.HALF_Y[f"h{h}"] = h
        cases = [("expert", 0.0)] + [("residual", b) for b in args.betas] + [("noise", b) for b in args.noise_bounds]
        for kind, bound in cases:
            r = run(base, f"h{h}", kind, bound, args.episodes, args.device, args.iters)
            r["half_y"] = h
            rows.append(r)
            print(f"[oracle] h={h} {kind} {bound}: {r['success']:.3f} (rms {r['rms_to_expert_median']:.3f})", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rows": rows, "plan_margin": PLAN_MARGIN, "plan_speed": PLAN_SPEED,
                                    "seconds": round(time.time() - start, 1)}, indent=1))


if __name__ == "__main__":
    main()
