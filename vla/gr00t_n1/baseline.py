"""A policy without learning, scored with the protocol of section 6 of the README (common.chunked_rollout).

hold: each of the 16 actions of a chunk is the joint state of step t, so the robot would stay where it is.
The arm and hand groups of gr1_arms_only have the same joints in the state and in the action (7 + 7 + 6 + 6).
The MSE of this policy is the scale for the MSE of the models: a model that does not beat it has not learned
how the joints move.

    python -m vla.gr00t_n1.baseline --dataset cansort_heldout [--episodes N] --out FILE
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from vla.gr00t_n1 import common, pins
from vla.gr00t_n1.openloop import dataset_path


class HoldState:
    """get_action of a policy that repeats the current joint state for the whole chunk."""

    def get_action(self, obs: dict) -> dict:
        return {f"action.{g}": np.repeat(np.asarray(obs[f"state.{g}"], dtype=np.float64)[-1:], pins.ACTION_HORIZON,
                                         axis=0) for g in pins.ACTION_GROUPS}


def run(dataset: str, out: str, episodes: int | None = None) -> dict:
    ds = common.load_dataset(dataset_path(dataset))
    t0 = time.time()
    rows = []
    for ep in common.episode_ids(ds)[:episodes]:
        r = common.chunked_rollout(HoldState(), ds, ep)
        rows.append({"episode": ep, "n_steps": r["steps"], "mse": common.group_mse(r)})
    res = {"policy": "hold", "dataset": dataset, "episodes": [r["episode"] for r in rows], "rows": rows,
           "wall_s": round(time.time() - t0, 1)}
    common.write_json(out, res)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="cansort_heldout")
    ap.add_argument("--episodes", type=int, default=None, help="only the first N episodes")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = run(a.dataset, a.out, a.episodes)
    print(f"[baseline] hold, {a.dataset}: MSE all {np.mean([r['mse']['all'] for r in res['rows']]):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
