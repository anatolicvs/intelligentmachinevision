"""Lesson E: is the LIBERO simulator deterministic? Run one trial with a fixed action list and print hashes.

Plain words. Two evaluation runs with the same seed give different step counts (vla/libero_eval/README.md).
The cause is in the policy server or in the simulator. This tool takes the policy away: it sends a fixed list of
actions to the simulator and hashes all states and all images. Run it in two processes. Equal hashes: the simulator
and the renderer are deterministic, so the cause is in the policy server. Different hashes: the simulator is one cause.

The actions come from numpy with a fixed seed: 10 wait steps, then small random moves. They solve no task.

Python 3.8, in the LIBERO environment, on a GPU node with EGL (slurms/vla_libero_eval.sh shows the variables):
  $OPENPI_ROOT/libero_venv/bin/python vla/tools/libero_sim_determinism.py --suite libero_goal --task-id 0 --steps 150
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--suite", default="libero_goal")
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--trial", type=int, default=0)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--images-out", default="", help="write the two camera images of the first and of the last step to this .npz file")
    args = ap.parse_args()

    from pathlib import Path

    import numpy as np
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    np.random.seed(args.seed)
    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task_id)
    env = OffScreenRenderEnv(bddl_file_name=Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file,
                             camera_heights=256, camera_widths=256)
    env.seed(args.seed)
    env.reset()
    obs = env.set_init_state(suite.get_task_init_states(args.task_id)[args.trial])
    actions = np.random.RandomState(0).uniform(-0.3, 0.3, size=(args.steps, 7))
    states, images, checkpoints, kept = hashlib.sha256(), hashlib.sha256(), {}, {}
    for step in range(args.steps):
        action = [0.0] * 6 + [-1.0] if step < 10 else actions[step].tolist()
        obs, _, _, _ = env.step(action)
        states.update(np.ascontiguousarray(env.sim.get_state().flatten()).tobytes())
        images.update(np.ascontiguousarray(obs["agentview_image"]).tobytes())
        images.update(np.ascontiguousarray(obs["robot0_eye_in_hand_image"]).tobytes())
        if step + 1 in (1, 10, 11, 50, args.steps):
            checkpoints[step + 1] = {"states": states.hexdigest()[:16], "images": images.hexdigest()[:16]}
        if step + 1 in (1, args.steps):
            kept[f"agentview_step{step + 1}"] = obs["agentview_image"].copy()
            kept[f"wrist_step{step + 1}"] = obs["robot0_eye_in_hand_image"].copy()
    env.close()
    if args.images_out:
        np.savez_compressed(args.images_out, **kept)
    print(json.dumps({"host": socket.gethostname(), "suite": args.suite, "task_id": args.task_id, "trial": args.trial,
                      "seed": args.seed, "steps": args.steps, "hash_after_step": checkpoints}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
