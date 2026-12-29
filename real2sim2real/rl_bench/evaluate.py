"""The same test for every learner: new places of the target, MuJoCo C, contacts only, five frictions of the hand.

    $R2S_ROOT/envs/dexrl/bin/python -m real2sim2real.rl_bench.evaluate --robot-dir SCENE/robot --runs RUNS/*_seed* --out results.json

The episode comes from real2sim2real/rl/evaluate.py, the success rule and the scripted pick from plugins/robot_openarm.py. Intervals: Wilson for one
policy. For an algorithm the file holds every seed, because the seeds differ more than the episodes.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

FRICTIONS = (None, 0.2, 0.1, 0.05, 0.02)
_PLAYERS: dict = {}


class Player:
    def __init__(self, run: Path):
        import torch
        self.torch, self.net = torch, torch.load(run / "policy.pt", weights_only=False)["policy"].eval()

    def step(self, obs: dict):
        with self.torch.inference_mode():
            return self.net(obs["obs"])


def _job(args) -> dict:
    robot_dir, run, seed, jitter, friction = args
    import torch
    torch.set_num_threads(1)
    if run is None:
        from ..plugins.robot_openarm import run_episode
        row = run_episode(Path(robot_dir), seed, jitter, friction)
        return {"algo": "script", "run": "script", **{k: row.get(k) for k in ("seed", "finger_friction", "success", "failure_mode", "lift_m")}}
    from ..rl.evaluate import load_player, policy_episode
    path = Path(run)
    dexrl = not (path / "policy.pt").exists()
    if run not in _PLAYERS:
        _PLAYERS[run] = load_player(path) if dexrl else Player(path)
    row = policy_episode(Path(robot_dir), _PLAYERS[run], seed, jitter, friction)
    return {"algo": "ppo_dexrl" if dexrl else path.name.rsplit("_seed", 1)[0], "run": path.name, **row}


def table(rows: list[dict]) -> list[dict]:
    from ..policy.rollout import wilson
    out = []
    for fr in FRICTIONS:
        for algo in sorted({r["algo"] for r in rows}):
            sel = [r for r in rows if r["algo"] == algo and r["finger_friction"] == fr]
            if not sel:
                continue
            runs = {n: [r for r in sel if r["run"] == n] for n in sorted({r["run"] for r in sel})}
            out.append({"finger_friction": 1.0 if fr is None else fr, "algo": algo, "episodes": len(sel), "successes": sum(bool(r["success"]) for r in sel),
                        "seeds": [{"run": n, "successes": (k := sum(bool(r["success"]) for r in v)), "episodes": len(v),
                                   "wilson95": [round(x, 3) for x in wilson(k, len(v))]} for n, v in runs.items()]})
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot-dir", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--first-seed", type=int, default=1000)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--jitter", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    jobs = [(str(a.robot_dir), None if r is None else str(r), s, a.jitter, fr) for fr in FRICTIONS
            for s in range(a.first_seed, a.first_seed + a.episodes) for r in (None, *a.runs)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(_job, jobs, chunksize=4)
    training = [json.loads((r / "run.json").read_text()) | {"curve": json.loads((r / "curve.json").read_text())} for r in a.runs if (r / "run.json").exists()]
    result = {"engine": "MuJoCo C, 1 ms, options of the scene file, GuardedSim", "jitter_m": a.jitter, "seeds": [a.first_seed, a.first_seed + a.episodes - 1],
              "seconds": round(time.time() - t0, 1), "table": table(rows), "training": training}
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    for t in result["table"]:
        print(f"friction {t['finger_friction']:<5} {t['algo']:<12} {t['successes']:>4} of {t['episodes']}  seeds {[s['successes'] for s in t['seeds']]}")


if __name__ == "__main__":
    main()
