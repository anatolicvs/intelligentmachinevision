# SPDX-License-Identifier: Apache-2.0
"""Stage 3: the support probe. Can some noise in the DSRL box reproduce the chunks that a trained policy executes?

For each executed chunk a at state s the probe solves
    e_b(s, a) = min over w in [-b, b]^D of rms( clip(Phi(s, w), -1, 1) - a )
Start: the backward Euler inverse of a (flow_policy.invert), then Adam inside the box (flow_policy.refine).
e_b = 0 means that noise steering with bound b could have played this chunk. A large e_b means the chunk lies
outside the image of the box. DSRL chunks are in the image by construction: their e_b checks the solver.

    python -m vla.flow_rl_steering.probe --run-dir OUT --out OUT/probe.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

from . import flow_policy
from .run import load_policy
from .steering import EVAL_SEED, SteeredBatch, evaluate

THRESHOLDS = (0.05, 0.10)   # m/s, rms command error


@torch.no_grad()
def record(base, variant, act_fn, kind, bound, episodes, device, seed):
    """Deterministic rollouts on the evaluation seeds. Returns states, executed chunks, episode ids, success."""
    sb = SteeredBatch(base, variant, episodes, "residual" if kind == "base" else kind, bound, seed, device)
    o = sb.reset(EVAL_SEED + np.arange(episodes))
    S, A, E = [], [], []
    success = np.zeros(episodes, bool)
    while not sb.env.done.all():
        live = np.flatnonzero(~sb.env.done)
        y = torch.zeros(episodes, sb.D, device=device) if kind == "base" else act_fn(o)
        a = sb.chunk(y).clamp(-1.0, 1.0)
        S.append(o[live, :6]), A.append(a[live]), E.append(live)
        o, _, _, res = sb.step(y, auto_reset=False)
        success |= res.success
    return torch.cat(S), torch.cat(A), np.concatenate(E), success


def box_error(base, s, a, bounds, iters, batch=4096):
    """e_b for each bound, and the infinity norm of the unconstrained solution. Rows in blocks of `batch`."""
    out = {b: [] for b in bounds}
    free_norm, free_err = [], []
    for i in range(0, len(s), batch):
        si, ai = s[i:i + batch], a[i:i + batch]
        w0 = base.invert(si, ai)
        w_free, e_free = base.refine(si, ai, w0, None, iters, clip=True)
        free_norm.append(w_free.abs().amax(dim=1)), free_err.append(e_free)
        for b in bounds:
            out[b].append(base.refine(si, ai, w_free, b, iters, clip=True)[1])
    return ({b: torch.cat(v).cpu().numpy() for b, v in out.items()},
            torch.cat(free_norm).cpu().numpy(), torch.cat(free_err).cpu().numpy())


def summarize(err: np.ndarray, episode: np.ndarray, success: np.ndarray) -> dict:
    """Shares of chunks and of successful episodes whose worst chunk is above each threshold."""
    worst = np.zeros(len(success))
    np.maximum.at(worst, episode, err)
    out = {"chunks": int(len(err)), "median": float(np.median(err)), "p90": float(np.percentile(err, 90)),
           "max": float(err.max()), "successful_episodes": int(success.sum())}
    for t in THRESHOLDS:
        out[f"chunks_above_{t}"] = float((err > t).mean())
        out[f"successful_episodes_with_a_chunk_above_{t}"] = (
            float((worst[success] > t).mean()) if success.any() else None)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--methods", nargs="+", default=["base", "dsrl_sac", "dsrl_sac_b3", "res_sac", "res_ppo", "noise_ppo"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--episodes", type=int, default=100, help="evaluation episodes for each policy")
    ap.add_argument("--bounds", type=float, nargs="+", default=[1.5, 3.0])
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--paths", type=int, default=40, help="xy paths of seed 0 kept for the figure")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    start = time.time()
    base = flow_policy.load(args.run_dir / "base.pt", args.device)
    result = {"bounds": args.bounds, "thresholds": THRESHOLDS, "episodes": args.episodes, "iters": args.iters,
              "variants": {}}
    for variant in ("nominal", "blocked"):
        rows = {}
        for method in args.methods:
            seeds = [0] if method == "base" else args.seeds
            S, A, E, succ, src = [], [], [], [], []
            for k, seed in enumerate(seeds):
                if method == "base":
                    act, kind, bound = None, "base", 0.0
                else:
                    path = args.run_dir / "runs" / variant / method / f"seed{seed}.pt"
                    if not path.exists():
                        continue
                    act, kind, bound = load_policy(path, args.device)
                s, a, e, ok = record(base, variant, act, kind, bound, args.episodes, args.device, seed)
                S.append(s), A.append(a), E.append(e + k * args.episodes), succ.append(ok)
            if not S:
                continue
            s, a, e, ok = torch.cat(S), torch.cat(A), np.concatenate(E), np.concatenate(succ)
            if method == "base":
                act, kind, bound = None, "base", 0.0
            else:
                act, kind, bound = load_policy(args.run_dir / "runs" / variant / method / f"seed{seeds[0]}.pt",
                                               args.device)
            paths = evaluate(base, variant, act, kind, bound, args.paths, args.device, seed=seeds[0],
                             keep_paths=args.paths)
            errs, free_norm, free_err = box_error(base, s, a, args.bounds, args.iters)
            rows[method] = {"policies": len(S), "success": float(ok.mean()),
                            "free_inverse_error_median": float(np.median(free_err)),
                            "free_inverse_norm_inf_median": float(np.median(free_norm)),
                            "free_inverse_norm_inf_p90": float(np.percentile(free_norm, 90)),
                            "box": {str(b): summarize(errs[b], e, ok) for b in args.bounds},
                            "errors_first_bound": np.round(errs[args.bounds[0]], 5).tolist(),
                            "paths": np.round(np.asarray(paths["paths"]), 4).tolist(),
                            "paths_success": paths["success"]}
            print(f"[probe] {variant} {method}: success {ok.mean():.3f}, chunks above 0.05 at b={args.bounds[0]}: "
                  f"{rows[method]['box'][str(args.bounds[0])]['chunks_above_0.05']:.3f}", flush=True)
        result["variants"][variant] = rows
    result["seconds"] = round(time.time() - start, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
