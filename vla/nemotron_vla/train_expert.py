"""Train the SO-101 PPO expert with MuJoCo Playground, with the compatibility shim applied (ours).

  python -m vla.nemotron_vla.train_expert --env=SO101PickCube --seed=0 --logdir=DIR --wp_kernel_cache_dir=DIR

The flags go unchanged to mujoco_playground.rl.rsl_rl.train (MuJoCo Playground, pinned commit). Before the
training module loads, shared/playground_compat.py removes the quaternion mappings that the pinned mujoco_warp
does not have. Without it the first reset fails with "site_xmat is not a supported field accessor".
"""

from __future__ import annotations

import runpy
import sys

from . import pins

sys.path.insert(0, str(pins.REPO / "shared"))
import playground_compat  # noqa: E402


def main() -> None:
    dropped = playground_compat.apply()
    print(f"[train_expert] compat: dropped mappings {dropped}", flush=True)
    sys.argv[0] = "mujoco_playground.rl.rsl_rl.train"
    runpy.run_module("mujoco_playground.rl.rsl_rl.train", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
