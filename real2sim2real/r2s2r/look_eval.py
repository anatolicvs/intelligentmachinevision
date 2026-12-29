"""Roll out a policy server while the scene wears another look: does a policy trained on many looks grasp better?

    python -m real2sim2real.r2s2r.look_eval --robot-dir DIR --port 8000 --looks clean train ood --out FILE

Same episodes, limits and success test as policy/rollout.py. Only the pictures differ. The look depends on the split and the
episode seed alone, so every policy sees the same pictures at the same start: results of two policies are paired.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..policy.rollout import episode, wilson
from ..robots import tidybot as T
from .relook import Looks, sample_look

LOOK_SEED = 1000  # not the look seed of the demonstrations (0)


def eval_look(split: str, seed: int) -> dict:
    """The look of one episode. "train" never gives a clean one here: the clean look has its own row."""
    rng = np.random.default_rng([LOOK_SEED, seed])
    while True:
        look = sample_look(rng, split)
        if look["split"] == split:
            return look


class LookEnv(T.TidyBotEnv):
    """The TidyBot environment whose cameras see the look of the current episode. The physics does not change."""

    split = "clean"

    def reset(self, seed, randomize=True) -> None:
        super().reset(seed, randomize)
        if not hasattr(self, "looks"):
            self.looks = Looks(self.m, [self.task.support], ("exterior", T.PREFIX + "wrist"))
        self.looks.set(eval_look(self.split, seed))
        self.frame = 0

    def render(self):
        self.frame += 1
        return tuple(self.looks.draw(self.d.qpos, self.frame))


def _worker(job) -> list[dict]:
    robot_dir, host, port, todo, replan, max_ticks = job
    from openpi_client import websocket_client_policy
    client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)
    task = T.Task.from_json(json.loads((Path(robot_dir) / "task.json").read_text()))
    env = LookEnv(Path(robot_dir) / task.raw["scene_xml"], task)
    rows = []
    for split, seed in todo:
        env.split = split
        r = episode(env, client, seed, "r2s", replan, max_ticks)
        lift = float(env.object_center(task.target)[2] - env.start[task.target][2])
        rows.append({"look": split, **r, "final_lift_m": lift})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--robot-dir", type=Path, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--looks", nargs="+", default=["clean", "train", "ood"], choices=["clean", "train", "ood"])
    ap.add_argument("--seeds", type=int, nargs=2, default=[1000, 1100], help="first and last + 1")
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--max-ticks", type=int, default=300)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    todo = [(k, s) for s in range(*a.seeds) for k in a.looks]
    jobs = [(a.robot_dir, a.host, a.port, todo[i::a.workers], a.replan, a.max_ticks) for i in range(a.workers)]
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = sorted((r for part in pool.map(_worker, jobs) for r in part), key=lambda r: (r["look"], r["seed"]))
    out = {"label": a.label, "episodes_per_look": len(rows) // len(a.looks), "replan": a.replan, "max_ticks": a.max_ticks,
           "seconds": round(time.time() - t0, 1), "looks": {}}
    for k in a.looks:
        n, hits = sum(r["look"] == k for r in rows), sum(r["success"] for r in rows if r["look"] == k)
        out["looks"][k] = {"successes": hits, "episodes": n, "wilson95": wilson(hits, n)}
    print(json.dumps(out))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({**out, "episodes_detail": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
