"""Check that the RP1 MJCF model runs in MuJoCo Warp on one GPU (ours).

This is the evidence for integration option (b): RP1 in a MuJoCo Warp task that we write.
The robot starts 1 mm above the floor in the pose of the model file. All motors get zero torque.
The script steps N worlds, compares world 0 with CPU MuJoCo, and measures the rate.

Usage (from the repository root, on a GPU node):
  pixi run --frozen -e gpusim python integrations/rp1/mjwarp_check.py --variant 24dof --nworld 4096

Output: one JSON line on stdout, and integrations/rp1/results/mjwarp_check.json with --out.
Needs: mujoco, mujoco-warp, warp-lang, numpy. No pyyaml and no policy file.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import platform
import time

import mujoco
import numpy as np

import rp1_common as rc


def run(variant_key: str, nworld: int, steps: int, parity_steps: int) -> dict:
    import mujoco_warp as mjw
    import warp as wp

    variant = rc.VARIANTS[variant_key]
    model = rc.load_mjcf(variant, floor=True)
    joints = rc.joint_map(model)
    data = mujoco.MjData(model)
    rc.set_pose(model, data, joints, np.zeros(joints.actuator.size), clearance=0.001)
    start_qpos = data.qpos.copy()

    m = mjw.put_model(model)
    d = mjw.put_data(model, data, nworld=nworld, nconmax=64, njmax=256)
    mjw.step(m, d)                                           # the first step compiles the kernels
    wp.synchronize()

    # parity: the same start, zero torque, world 0 against CPU MuJoCo
    cpu = mujoco.MjData(model)
    cpu.qpos[:] = start_qpos
    mujoco.mj_forward(model, cpu)
    d = mjw.put_data(model, cpu, nworld=nworld, nconmax=64, njmax=256)
    for _ in range(parity_steps):
        mujoco.mj_step(model, cpu)
        mjw.step(m, d)
    wp.synchronize()
    gpu_qpos = d.qpos.numpy()
    difference = float(np.abs(gpu_qpos[0] - cpu.qpos).max())
    spread = float(np.abs(gpu_qpos - gpu_qpos[0]).max())

    start = time.perf_counter()
    for _ in range(steps):
        mjw.step(m, d)
    wp.synchronize()
    seconds = time.perf_counter() - start
    finite = bool(np.all(np.isfinite(d.qpos.numpy())))
    device = wp.get_device()
    return {
        "generated_by": "integrations/rp1/mjwarp_check.py",
        "variant": variant.key, "model_file": variant.mjcf,
        "mujoco_version": mujoco.__version__, "mujoco_warp_version": _version("mujoco-warp"),
        "warp_version": wp.__version__, "device": str(device), "device_name": getattr(device, "name", ""),
        "host": platform.node(),
        "nworld": nworld, "steps_timed": steps, "timestep_s": float(model.opt.timestep),
        "world_steps_per_second": nworld * steps / seconds,
        "parity_steps": parity_steps,
        "qpos_max_difference_to_cpu_mujoco": difference,
        "qpos_max_difference_between_worlds": spread,
        "all_states_finite": finite,
    }


def _version(name: str) -> str:
    import importlib.metadata
    return importlib.metadata.version(name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--variant", default="24dof", choices=list(rc.VARIANTS))
    parser.add_argument("--nworld", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--parity-steps", type=int, default=20)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()
    result = run(args.variant, args.nworld, args.steps, args.parity_steps)
    print("[rp1_mjwarp] " + json.dumps(result))
    if args.out is not None:
        rc.dump_json(args.out, result)
    ok = result["all_states_finite"] and result["qpos_max_difference_to_cpu_mujoco"] < 1e-2
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
