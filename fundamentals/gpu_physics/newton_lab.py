"""Lab 5: the same arm in Newton. One model file, four solvers. Which ones agree, and why?

Plain words. Newton separates the robot description from the method that moves it forward
in time. You build one `Model`. Then you choose a solver. Each solver uses a different
subset of the model properties. A property that a solver ignores is a gap between two
simulations of the same robot. The same kind of gap exists between a simulation and the real arm.

The loop of every Newton program (source: third_party/newton/docs/solvers/index.rst):

    builder = newton.ModelBuilder()         # 1. describe: bodies, joints, shapes
    builder.add_mjcf("scene_box.xml")
    model = builder.finalize()              # 2. freeze into device arrays
    state_0, state_1 = model.state(), model.state()
    control = model.control()               # 3. commands
    solver = newton.solvers.SolverMuJoCo(model)
    solver.step(state_0, state_1, control, contacts, dt)   # 4. advance
    state_0, state_1 = state_1, state_0     # 5. swap the two buffers

This lab runs in the pixi environment `newton`: Newton 1.8.0 pins MuJoCo 3.17.

    pixi run -e newton newton-lab
"""

from __future__ import annotations

import json
import pathlib
import time

import mujoco
import newton
import numpy as np
import warp as wp

from fundamentals.gpu_physics import so101

FIGURES = pathlib.Path(__file__).parent / "figures"
TIME_STEP = 0.005  # the time step of the MJCF file, in seconds
SOLVERS = ("mujoco_c", "mujoco_warp", "xpbd", "featherstone")
# Smaller internal steps for the two solvers that integrate explicitly. Our choice, not from a source.
SUBSTEPS = {"mujoco_c": 1, "mujoco_warp": 1, "xpbd": 8, "featherstone": 4}

# Which model properties does each solver use? Source: the table "Joint properties" in
# third_party/newton/docs/solvers/index.rst (lines 346, 362, 386), Newton 1.8.0.
PROPERTY_SUPPORT = {
    "joint_effort_limit (servo torque limit)": {"mujoco": True, "xpbd": False, "featherstone": False},
    "joint_armature (rotor inertia)": {"mujoco": True, "xpbd": False, "featherstone": True},
    "joint_friction (dry friction)": {"mujoco": True, "xpbd": False, "featherstone": False},
}


def default_device() -> str:
    return "cuda:0" if wp.is_cuda_available() else "cpu"


def reach_target() -> np.ndarray:
    """Servo targets of the reach pose, the same as in labs 2 to 4 (scenario "free")."""
    _, ctrl = so101.home(so101.load(overview_camera=False))
    target = ctrl.copy()
    target[5] = 0.0
    return target


def build_model(device: str | None = None, worlds: int = 1) -> newton.Model:
    """The SO-101 scene as a Newton model. `worlds` copies of it share one model."""
    arm = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(arm)  # keeps the MuJoCo-only data of the MJCF
    arm.add_mjcf(str(so101.SCENE))
    if worlds == 1:
        return arm.finalize(device=device or default_device())
    scene = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(scene)
    scene.replicate(arm, worlds)
    return scene.finalize(device=device or default_device())


def make_solver(name: str, model: newton.Model):
    if name == "mujoco_warp":
        return newton.solvers.SolverMuJoCo(model, nconmax=1000, njmax=256)
    if name == "mujoco_c":
        return newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True)
    if name == "xpbd":
        return newton.solvers.SolverXPBD(model, iterations=8)
    if name == "featherstone":
        return newton.solvers.SolverFeatherstone(model)
    raise ValueError(f"solver must be one of {SOLVERS}")


def reference_rollout(target: np.ndarray, steps: int) -> dict:
    """MuJoCo C, called directly, without Newton. It is the reference of this lab."""
    model = so101.load(overview_camera=False)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    data.ctrl[:] = target
    joints = np.zeros((steps + 1, 6))
    saturated = 0
    for t in range(steps):
        mujoco.mj_step(model, data)
        joints[t + 1] = data.qpos[:6]
        saturated += bool((np.abs(data.actuator_force) > 0.99 * 2.94).any())  # 2.94 N m: forcerange in so101.xml:38
    return {"joints": joints, "steps_at_torque_limit": saturated, "mujoco_version": mujoco.__version__}


def rollout(name: str, target: np.ndarray, steps: int, device: str | None = None) -> np.ndarray:
    """Hold the servo targets for `steps` control steps with one Newton solver. Return the 6 arm joint angles."""
    device = device or default_device()
    if name == "mujoco_c":
        device = "cpu"
    model = build_model(device)
    solver = make_solver(name, model)
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)  # body poses from the joint angles

    targets = control.joint_target_q.numpy()
    targets[:6] = target  # the first 6 degrees of freedom are the arm joints
    control.joint_target_q.assign(targets)

    newton_contacts = not name.startswith("mujoco")  # the MuJoCo solver finds its own contacts
    if newton_contacts:
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
    else:
        contacts = None

    substeps = SUBSTEPS[name]
    joints = np.zeros((steps + 1, 6))
    joints[0] = state_0.joint_q.numpy()[:6]
    for t in range(steps):
        for _ in range(substeps):
            state_0.clear_forces()
            if newton_contacts:
                pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, TIME_STEP / substeps)
            state_0, state_1 = state_1, state_0
        if name == "xpbd":  # XPBD moves bodies; compute the joint angles from the body poses
            newton.eval_ik(model, state_0, state_0.joint_q, state_0.joint_qd)
        joints[t + 1] = state_0.joint_q.numpy()[:6]
    return joints


def time_to_reach(joints: np.ndarray, joint: int = 3, fraction: float = 0.95) -> float:
    """Seconds until one joint has covered `fraction` of its way to its final value."""
    start, end = joints[0, joint], joints[-1, joint]
    done = np.abs(joints[:, joint] - end) <= (1.0 - fraction) * abs(end - start)
    return float(np.argmax(done) * TIME_STEP)


def compare(steps: int = 200, device: str | None = None, solvers: tuple[str, ...] = SOLVERS) -> dict:
    """The same model and the same commands with each solver. Compare with MuJoCo C."""
    target = reach_target()
    reference = reference_rollout(target, steps)
    result = {"target": target.tolist(), "steps": steps, "time_step": TIME_STEP,
              "reference": {"time_to_reach_s": time_to_reach(reference["joints"]),
                            "steps_at_torque_limit": reference["steps_at_torque_limit"],
                            "mujoco": reference["mujoco_version"]},
              "solvers": {}, "joints": {"reference": reference["joints"]}}
    for name in solvers:
        t0 = time.perf_counter()
        joints = rollout(name, target, steps, device)
        error = np.abs(joints - reference["joints"])
        result["solvers"][name] = {
            "max_error_rad": float(error.max()),
            "final_error_rad": float(error[-1].max()),
            "time_to_reach_s": time_to_reach(joints),
            "wall_seconds": time.perf_counter() - t0,
            "substeps": SUBSTEPS[name],
        }
        result["joints"][name] = joints
    return result


def world_independence(worlds: int = 4, steps: int = 60, device: str | None = None) -> dict:
    """Many worlds in Newton: `replicate` copies the arm. Each world gets its own targets."""
    device = device or default_device()
    model = build_model(device, worlds)
    solver = make_solver("mujoco_warp", model)
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    # `joint_target_q` has one entry for each joint COORDINATE: 13 for each world here
    # (6 arm angles, and 7 numbers for the free box: position and quaternion).
    # Gains and forces have one entry for each DEGREE OF FREEDOM: 12 for each world.
    # Do not mix the two layouts: `model.joint_coord_world_start` gives the first coordinate of each world.
    coords = model.joint_coord_count // worlds
    coord_start = model.joint_coord_world_start.numpy()
    base = reach_target()
    rng = np.random.default_rng(1)
    targets = np.clip(base[None, :] + rng.uniform(-0.3, 0.3, size=(worlds, 6)), -1.6, 1.6)
    all_targets = control.joint_target_q.numpy()
    for w in range(worlds):
        all_targets[coord_start[w]:coord_start[w] + 6] = targets[w]
    control.joint_target_q.assign(all_targets)
    for _ in range(steps):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, TIME_STEP)
        state_0, state_1 = state_1, state_0
    final = state_0.joint_q.numpy().reshape(worlds, coords)[:, :6]
    errors = []
    for w in range(worlds):
        single = reference_rollout(targets[w], steps)["joints"][-1]
        errors.append(float(np.abs(single - final[w]).max()))
    return {"worlds": worlds, "max_error_per_world_rad": errors,
            "spread_between_worlds_rad": float(np.abs(final - final[:1]).max())}


def main() -> None:
    device = default_device()
    print(f"newton {newton.__version__}, mujoco {mujoco.__version__}, warp {wp.__version__}, device {device}")
    result = compare(200, device)
    ref = result["reference"]
    print(f"\nReference (MuJoCo C alone): reaches the target in {ref['time_to_reach_s']:.3f} s; "
          f"a servo is at its torque limit in {ref['steps_at_torque_limit']} of {result['steps']} steps")
    print(f"\n{'solver':>13s} {'largest error [rad]':>20s} {'final error [rad]':>18s} {'time to reach [s]':>18s}")
    for name, row in result["solvers"].items():
        print(f"{name:>13s} {row['max_error_rad']:>20.2e} {row['final_error_rad']:>18.2e} {row['time_to_reach_s']:>18.3f}")
    print("\nWhich property does each solver use? (Newton docs, table 'Joint properties')")
    for prop, row in PROPERTY_SUPPORT.items():
        print(f"   {prop:42s} " + "  ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in row.items()))

    worlds = world_independence(4, 60, device)
    print(f"\nFour worlds with `replicate`: error of each world against its own MuJoCo C run "
          f"{[f'{e:.1e}' for e in worlds['max_error_per_world_rad']]}; worlds differ by {worlds['spread_between_worlds_rad']:.2f} rad")

    FIGURES.mkdir(exist_ok=True)
    np.savez(FIGURES / "newton_trajectories.npz", **{k: v for k, v in result["joints"].items()})
    summary = {k: v for k, v in result.items() if k != "joints"}
    summary["worlds"] = worlds
    summary["environment"] = {"newton": newton.__version__, "mujoco": mujoco.__version__, "warp": wp.__version__,
                              "device": device, "date": time.strftime("%Y-%m-%d")}
    (FIGURES / "newton_results.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("wrote", FIGURES / "newton_results.json", "and newton_trajectories.npz")


if __name__ == "__main__":
    main()
