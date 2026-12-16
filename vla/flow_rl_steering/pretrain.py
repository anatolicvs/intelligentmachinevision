# SPDX-License-Identifier: Apache-2.0
"""Stage 1: noisy expert demonstrations, behavior cloning of the flow policy, evaluation of the frozen base.

    python -m vla.flow_rl_steering.pretrain --out $IMV_DATA/flow_rl_steering/run --device cuda

Writes OUT/base.pt (weights), OUT/pretrain.json (demonstration statistics, loss log, base evaluation).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

from . import expert, flow_policy, tb
from .stats import wilson
from .steering import evaluate


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--demos", type=int, default=2000, help="expert episodes, failures included")
    ap.add_argument("--style", choices=list(expert.STYLES), default="narrow", help="kind of imperfect data")
    ap.add_argument("--steps", type=int, default=30000, help="gradient steps of behavior cloning")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--eval-episodes", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    demos = expert.collect(args.demos, seed=args.seed, style=args.style)
    obs, act = expert.chunks(demos, args.horizon)
    cfg = flow_policy.FlowConfig(horizon=args.horizon, hidden=args.hidden)
    writer = tb.writer(args.out, f"pretrain_{args.style}_seed{args.seed}", vars(args))
    base, log = flow_policy.train_base(obs, act, cfg, args.steps, args.batch, args.lr, args.seed, args.device,
                                       writer=writer)
    flow_policy.save(base, args.out / "base.pt")

    evals = {}
    for variant in ("nominal", "blocked"):
        r = evaluate(base, variant, None, "base", 0.0, args.eval_episodes, args.device, seed=args.seed + 1)
        r["wilson95"] = wilson(r["successes"], r["episodes"])
        evals[variant] = r
        print(f"[pretrain] base {variant}: success {r['success']:.3f} {r['wilson95']}", flush=True)
        writer.add_scalar(f"eval/base_success_{variant}", r["success"], args.steps)
    writer.close()
    result = {
        "demos": {"episodes": args.demos, "steps": int(len(demos["obs"])), "success": float(demos["success"].mean()),
                  "collision": float(demos["collision"].mean()), "mean_length": float(demos["length"].mean()),
                  "style": args.style, **expert.STYLES[args.style]},
        "flow": {**cfg.__dict__, "dim": cfg.dim, "steps": args.steps, "batch": args.batch, "lr": args.lr,
                 "parameters": int(sum(p.numel() for p in base.parameters())), "loss_log": log},
        "base_eval": evals, "seed": args.seed, "device": torch.cuda.get_device_name() if "cuda" in args.device else "cpu",
        "seconds": round(time.time() - start, 1),
    }
    (args.out / "pretrain.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("demos", "seconds")}, indent=1))


if __name__ == "__main__":
    main()
