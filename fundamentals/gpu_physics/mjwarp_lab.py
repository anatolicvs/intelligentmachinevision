"""Labs 2 and 3: the SO-101 arm in MuJoCo (C, one world) and in MuJoCo Warp (many worlds).

Plain words. MuJoCo simulates one robot on one CPU core. MuJoCo Warp simulates thousands of
copies of the robot on one GPU, each copy with its own state and its own motor commands.
A copy is a "world". Reinforcement learning needs many worlds: each one collects experience.

The four calls of MuJoCo Warp (source: third_party/mujoco_warp/mujoco_warp/_src/io.py and forward.py):

    m = mjw.put_model(mjm)                 # the model goes to the device, one copy for all worlds
    d = mjw.put_data(mjm, mjd, nworld=N)   # the state goes to the device, N copies
    mjw.step(m, d)                         # one physics step for all N worlds
    d.qpos.numpy()                         # read the result back: shape (N, nq)

Run (from the repository root):

    pixi run -e gpusim python -m fundamentals.gpu_physics.mjwarp_lab
"""

from __future__ import annotations

import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from fundamentals.gpu_physics import so101

SCENARIOS = ("free", "grasp")


def default_device() -> str:
    return "cuda:0" if wp.is_cuda_available() else "cpu"


def start_data(model: mujoco.MjModel, scenario: str = "free") -> mujoco.MjData:
    """The start state. "free": arm at zero, box on the floor. "grasp": the keyframe, the gripper holds the box."""
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    data = mujoco.MjData(model)
    if scenario == "grasp":
        mujoco.mj_resetDataKeyframe(model, data, model.key("pickup").id)
    mujoco.mj_forward(model, data)
    return data


def default_targets(model: mujoco.MjModel, scenario: str) -> np.ndarray:
    """Servo targets that move the arm. "free": a reach pose. "grasp": hold the box and lift the shoulder."""
    _, ctrl = so101.home(model)
    target = ctrl.copy()
    if scenario == "grasp":
        target[1] -= 0.3
    else:
        target[5] = 0.0
    return target


# --------------------------------------------------------------------------- lab 2: one world, two engines


def rollout_mujoco(model: mujoco.MjModel, targets: np.ndarray, steps: int, scenario: str = "free") -> np.ndarray:
    """MuJoCo C. Hold the servo targets for `steps` steps. Return the joint positions, shape (steps + 1, nq)."""
    data = start_data(model, scenario)
    data.ctrl[:] = targets
    history = np.zeros((steps + 1, model.nq))
    history[0] = data.qpos
    for t in range(steps):
        mujoco.mj_step(model, data)
        history[t + 1] = data.qpos
    return history


def make_worlds(model: mujoco.MjModel, nworld: int, scenario: str = "free", device: str | None = None,
                nconmax: int | None = None, njmax: int | None = None):
    """Put the model and `nworld` copies of the start state on the device."""
    device = device or default_device()
    with wp.ScopedDevice(device):
        m = mjw.put_model(model)
        d = mjw.put_data(model, start_data(model, scenario), nworld=nworld, nconmax=nconmax, njmax=njmax)
    return m, d


def rollout_mjwarp(model: mujoco.MjModel, targets: np.ndarray, steps: int, scenario: str = "free",
                   device: str | None = None, nconmax: int | None = None, njmax: int | None = None,
                   with_rows: bool = False):
    """MuJoCo Warp. `targets` has one row for each world. Return the joint positions, shape (steps + 1, nworld, nq).

    With `with_rows` the return value is (positions, rows): `rows[i]` is the largest number of
    constraint rows that world i needed in one step.
    """
    targets = np.atleast_2d(np.asarray(targets, dtype=np.float32))
    nworld = targets.shape[0]
    device = device or default_device()
    m, d = make_worlds(model, nworld, scenario, device, nconmax, njmax)
    history = np.zeros((steps + 1, nworld, model.nq), dtype=np.float32)
    rows = np.zeros(nworld, dtype=int)
    with wp.ScopedDevice(device):
        d.ctrl.assign(targets)  # each world gets its own motor command
        history[0] = d.qpos.numpy()
        for t in range(steps):
            mjw.step(m, d)
            history[t + 1] = d.qpos.numpy()
            if with_rows:
                rows = np.maximum(rows, d.nefc.numpy())
    return (history, rows) if with_rows else history


def agreement(model: mujoco.MjModel, steps: int = 200, scenario: str = "free", device: str | None = None) -> dict:
    """The same arm, the same commands, two engines. How far apart are the joint angles?"""
    targets = default_targets(model, scenario)
    reference = rollout_mujoco(model, targets, steps, scenario)
    warp_run = rollout_mjwarp(model, targets, steps, scenario, device)[:, 0, :]
    arm = np.abs(reference[:, :6] - warp_run[:, :6])
    box = np.abs(reference[:, 6:9] - warp_run[:, 6:9])
    return {
        "scenario": scenario,
        "steps": steps,
        "arm_error_rad": arm.max(axis=1),  # largest joint difference at each step
        "box_error_m": box.max(axis=1),
        "max_arm_error_rad": float(arm.max()),
        "max_box_error_m": float(box.max()),
        "mujoco": reference,
        "mjwarp": warp_run,
    }


# --------------------------------------------------------------------------- lab 3: many worlds


PLAYGROUND_NJMAX = 256  # mujoco_playground/tasks/manipulation/pick_cube/task.py:281


def world_independence(model: mujoco.MjModel, nworld: int = 4, steps: int = 100, device: str | None = None,
                       njmax: int | None = PLAYGROUND_NJMAX) -> dict:
    """Each world gets a different command. Check: world i equals a MuJoCo C run with command i."""
    targets = so101.random_targets(model, nworld, spread=0.4, seed=1)
    batch, rows = rollout_mjwarp(model, targets, steps, "free", device, njmax=njmax, with_rows=True)
    errors = []
    for i in range(nworld):
        single = rollout_mujoco(model, targets[i], steps, "free")
        errors.append(float(np.abs(single[:, :6] - batch[:, i, :6]).max()))
    spread = float(np.abs(batch[-1, :, :6] - batch[-1, :1, :6]).max())
    return {"targets": targets, "max_error_per_world_rad": errors, "spread_between_worlds_rad": spread,
            "rows_needed": rows.tolist(), "qpos": batch}


def buffer_experiment(model: mujoco.MjModel, nworld: int = 4, steps: int = 100, device: str | None = None) -> dict:
    """Break it on purpose. The same four worlds, two sizes of the constraint buffer.

    A GPU array cannot grow during a step. MuJoCo Warp allocates `njmax` constraint rows for
    each world before the run. The default for this model is 64 rows. A world that needs more
    rows gets a wrong step. MuJoCo Warp prints "nefc overflow"; it does not stop.
    """
    small = world_independence(model, nworld, steps, device, njmax=None)
    large = world_independence(model, nworld, steps, device, njmax=PLAYGROUND_NJMAX)
    default_rows = int(make_worlds(model, 1, "free", "cpu")[1].njmax)
    return {
        "default_njmax": default_rows,
        "large_njmax": PLAYGROUND_NJMAX,
        "rows_needed": large["rows_needed"],
        "error_with_default_rad": small["max_error_per_world_rad"],
        "error_with_large_rad": large["max_error_per_world_rad"],
    }


def throughput(model: mujoco.MjModel, nworld: int, steps: int = 100, device: str | None = None,
               graph: bool = True, scenario: str = "free") -> dict:
    """World steps for each second. With `graph` the GPU replays one recorded step (a CUDA graph)."""
    device = device or default_device()
    m, d = make_worlds(model, nworld, scenario, device)
    use_graph = graph and device.startswith("cuda")
    with wp.ScopedDevice(device):
        d.ctrl.assign(np.tile(default_targets(model, scenario), (nworld, 1)).astype(np.float32))
        mjw.step(m, d)  # the first step compiles and loads the kernels
        if use_graph:
            with wp.ScopedCapture() as capture:
                mjw.step(m, d)
        wp.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            if use_graph:
                wp.capture_launch(capture.graph)
            else:
                mjw.step(m, d)
        wp.synchronize()  # wait for the GPU before the clock stops
        seconds = time.perf_counter() - t0
    return {"nworld": nworld, "device": device, "graph": use_graph, "seconds": seconds,
            "steps_per_second": nworld * steps / seconds,
            "realtime_factor": nworld * steps * model.opt.timestep / seconds}


def throughput_mujoco(model: mujoco.MjModel, steps: int = 2000, scenario: str = "free") -> dict:
    """The reference: MuJoCo C on one CPU core."""
    data = start_data(model, scenario)
    data.ctrl[:] = default_targets(model, scenario)
    t0 = time.perf_counter()
    for _ in range(steps):
        mujoco.mj_step(model, data)
    seconds = time.perf_counter() - t0
    return {"nworld": 1, "device": "MuJoCo C, 1 core", "graph": False, "seconds": seconds,
            "steps_per_second": steps / seconds, "realtime_factor": steps * model.opt.timestep / seconds}


# --------------------------------------------------------------------------- run the labs


def main() -> None:
    model = so101.load()
    device = default_device()
    print(f"SO-101 scene: nq={model.nq} nv={model.nv} nu={model.nu}, time step {model.opt.timestep} s, device {device}")

    print("\nLab 2. One world, two engines: largest joint difference in 200 steps (1 s)")
    for scenario in SCENARIOS:
        result = agreement(model, 200, scenario, device)
        print(f"   {scenario:5s}: arm {result['max_arm_error_rad']:.2e} rad, box {result['max_box_error_m']:.2e} m")

    print("\nLab 3a. Four worlds, four different commands")
    result = world_independence(model, 4, 100, device)
    print("   error of each world against its own MuJoCo C run [rad]:", [f"{e:.1e}" for e in result["max_error_per_world_rad"]])
    print(f"   difference between the worlds at the end: {result['spread_between_worlds_rad']:.3f} rad")

    print("\nLab 3b. Throughput")
    rows = [throughput_mujoco(model)]
    for nworld in (1, 16, 256, 4096) if device.startswith("cuda") else (1, 16):
        rows.append(throughput(model, nworld, 100, device))
    print(f"   {'engine':>18s} {'worlds':>7s} {'world steps/s':>15s} {'x real time':>12s}")
    for row in rows:
        print(f"   {row['device']:>18s} {row['nworld']:>7d} {row['steps_per_second']:>15,.0f} {row['realtime_factor']:>12,.0f}")

    print("\nLab 3c. Break it: the constraint buffer is too small (expect \"nefc overflow\" messages)")
    result = buffer_experiment(model, 4, 100, device)
    print(f"   rows that each world needs:            {result['rows_needed']}")
    print(f"   error with njmax = {result['default_njmax']:3d} (the default): ", [f"{e:.1e}" for e in result["error_with_default_rad"]])
    print(f"   error with njmax = {result['large_njmax']:3d} (playground):  ", [f"{e:.1e}" for e in result["error_with_large_rad"]])


if __name__ == "__main__":
    main()
