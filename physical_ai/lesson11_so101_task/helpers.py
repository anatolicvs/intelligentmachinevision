"""Lesson 11 helpers (ours): the SO-101 in MuJoCo at the control rate of the vial task, the layouts, the counts.

Nothing here is a task. The tests and run.py pass the functions of exercise.py or solution.py into these helpers.

Sources:
  MuJoCo Menagerie robotstudio_so101/so101.xml (Apache-2.0): the arm, its sts3215 actuator class (kp 998.22,
    kv 2.731, joint damping 0.60, friction loss 0.052) and the scene with a floor (scene.xml).
  LAB train-a-robot-arm/04: dt 1/120 s, decimation 4, relative joint targets, action scales.
  LAB train-a-robot-arm/04, /05, /06: the observation terms and their sizes (restated as names and sizes only).
  vla/vla_lab/benchmark_stats.py (this repository): the Wilson interval and the trials needed.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any, Callable

import numpy as np

from physical_ai import course
from physical_ai.common import plots

HERE = pathlib.Path(__file__).resolve().parent
MENAGERIE = course.REPO / "third_party" / "mujoco_menagerie" / "robotstudio_so101"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
PHYSICS_DT = 1.0 / 120.0       # LAB train-a-robot-arm/04: sim.dt
DECIMATION = 4                 # same page: physics steps per agent step
ARM_SCALE = 0.033              # same page: the default scale of the arm action
GRIPPER_SCALE = 0.02           # same page: the scale of the gripper action
SCALES = np.array([ARM_SCALE] * 5 + [GRIPPER_SCALE])
CONTACT_THRESHOLD = 0.05       # N, LAB train-a-robot-arm/03: the default threshold of a jaw contact flag

# The observation groups of the vial task as (term, size), in the order of the pages. Names and sizes only.
ARM04_POLICY = [("joint_pos", 6), ("joint_vel", 6), ("previous_action", 6)]
ARM05_POLICY = [("joint_pos", 6), ("joint_vel", 6), ("joint_target", 6), ("previous_action", 6),
                ("end_effector", 13), ("vial", 13), ("vial_in_rack", 3), ("placement", 4), ("progress", 3)]
ARM05_CRITIC = ARM05_POLICY + [("contact", 3)]
ARM06_PROPRIO = [("joint_pos", 6), ("joint_vel", 6), ("joint_target", 6), ("previous_action", 6)]
ARM06_IMAGE = (2 * 3, 48, 64)  # two RGB frames of 64 x 48, stacked along the channels
# What the real SO-101 can supply: encoders, the targets it sent, the last action. The end effector state is a
# function of the joint state (forward kinematics), so a deployed policy can compute it.
DEPLOYABLE = {"joint_pos", "joint_vel", "joint_target", "previous_action", "end_effector"}


# ----------------------------------------------------------------------------------------------- the arm


def load_model(scene: bool = False):
    """The Menagerie SO-101 (scene.xml adds a floor) with the time step of the vial task."""
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(MENAGERIE / ("scene.xml" if scene else "so101.xml")))
    model.opt.timestep = PHYSICS_DT
    return model


def actuator_table(model) -> dict[str, np.ndarray]:
    """kp, kv, joint damping and friction loss of the six joints, read from the model."""
    dof = [model.joint(j).dofadr[0] for j in JOINTS]
    act = [model.actuator(j).id for j in JOINTS]
    return {"kp": model.actuator_gainprm[act, 0].copy(), "kv": -model.actuator_biasprm[act, 2].copy(),
            "damping": model.dof_damping[dof].copy(), "frictionloss": model.dof_frictionloss[dof].copy()}


def gravity_bias(model, q: np.ndarray) -> np.ndarray:
    """MuJoCo's bias force at rest (qfrc_bias with zero speed): the torque each joint must give to stay still."""
    import mujoco
    data = mujoco.MjData(model)
    data.qpos[:] = q
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    return data.qfrc_bias[[model.joint(j).dofadr[0] for j in JOINTS]].copy()


def rollout(model, targets: Callable, policy: Callable | None = None, seconds: float = 1.0,
            q0: np.ndarray | None = None, relative: bool = True, scales: np.ndarray = SCALES,
            record_bodies: tuple[str, ...] = ()) -> dict[str, np.ndarray]:
    """Run the arm under an action term. `targets(q_meas, q_default, action, scale, relative)` gives the joint
    targets before each physics step; the action changes every DECIMATION physics steps (policy(obs_dict) or zero).

    Returns times t (s), joint positions q (one row per physics step, the start included) and the positions of
    the bodies in record_bodies (world frame).
    """
    import mujoco
    data = mujoco.MjData(model)
    q_default = np.zeros(6) if q0 is None else np.asarray(q0, dtype=np.float64)
    data.qpos[:] = q_default
    mujoco.mj_forward(model, data)
    adr = [model.joint(j).qposadr[0] for j in JOINTS]
    dof = [model.joint(j).dofadr[0] for j in JOINTS]
    act = [model.actuator(j).id for j in JOINTS]
    bodies = [model.body(b).id for b in record_bodies]
    qs, ts, xs = [data.qpos[adr].copy()], [0.0], [data.xpos[bodies].copy()]
    action = np.zeros(6)
    last_action = np.zeros(6)
    steps = int(round(seconds / model.opt.timestep))
    for k in range(steps):
        if k % DECIMATION == 0:
            if policy is not None:
                action = np.asarray(policy({"q": data.qpos[adr].copy(), "qd": data.qvel[dof].copy(),
                                            "target": data.ctrl[act].copy(), "previous_action": last_action}),
                                    dtype=np.float64)
            last_action = action.copy()
        data.ctrl[act] = targets(data.qpos[adr].copy(), q_default, action, scales, relative)
        mujoco.mj_step(model, data)
        qs.append(data.qpos[adr].copy())
        ts.append(data.time)
        xs.append(data.xpos[bodies].copy())
    return {"t": np.array(ts), "q": np.array(qs), "x": np.array(xs)}


def measured_speed(run: dict, at_s: float) -> np.ndarray:
    """Joint speeds at time at_s from a central difference of the recorded positions."""
    t, q = run["t"], run["q"]
    i = int(np.argmin(np.abs(t - at_s)))
    return (q[i + 1] - q[i - 1]) / (t[i + 1] - t[i - 1])


# ----------------------------------------------------------------------------------------------- contacts


def jaw_forces(model, data, other_geoms: set[int] | None = None) -> dict[str, float]:
    """Normal contact forces [N] on the two jaws, as the two sensors of LAB train-a-robot-arm/03 read them.

    fixed_unfiltered  every contact of the body "gripper" (the fixed jaw), whatever it touches
    moving_filtered   only contacts of the body "moving_jaw_so101_v1" with a geom in other_geoms (the vial)
    """
    import mujoco
    fixed, moving = model.body("gripper").id, model.body("moving_jaw_so101_v1").id
    wrench = np.zeros(6)
    out = {"fixed_unfiltered": 0.0, "moving_filtered": 0.0}
    for i in range(data.ncon):
        c = data.contact[i]
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        mujoco.mj_contactForce(model, data, i, wrench)
        if fixed in (b1, b2):
            out["fixed_unfiltered"] += abs(wrench[0])
        if moving in (b1, b2) and other_geoms is not None:
            other = c.geom2 if b1 == moving else c.geom1
            if other in other_geoms:
                out["moving_filtered"] += abs(wrench[0])
    return out


def floor_touch_run(targets: Callable, seconds: float = 6.0) -> dict[str, Any]:
    """Zero action with relative targets on the arm above a floor, with a vial far away from the gripper.

    The arm sinks under gravity (Ex 1) until the gripper rests on the floor. Returns the jaw forces at the end.
    """
    import mujoco
    spec = mujoco.MjSpec.from_file(str(MENAGERIE / "scene.xml"))
    vial = spec.worldbody.add_body(name="vial", pos=[0.0, 0.3, 0.03])
    vial.add_freejoint()
    vial.add_geom(name="vial", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.008, 0.03], mass=0.02)
    model = spec.compile()
    model.opt.timestep = PHYSICS_DT
    data = mujoco.MjData(model)
    adr = [model.joint(j).qposadr[0] for j in JOINTS]
    act = [model.actuator(j).id for j in JOINTS]
    mujoco.mj_forward(model, data)
    for _ in range(int(round(seconds / PHYSICS_DT))):
        data.ctrl[act] = targets(data.qpos[adr].copy(), np.zeros(6), np.zeros(6), SCALES, True)
        mujoco.mj_step(model, data)
    forces = jaw_forces(model, data, {model.geom("vial").id})
    gripper_z = float(data.xpos[model.body("gripper").id][2])
    fixed = model.body("gripper").id
    touching = sorted({model.body(model.geom_bodyid[c.geom2 if model.geom_bodyid[c.geom1] == fixed else c.geom1]).name
                       or "world" for c in data.contact[:data.ncon]
                       if fixed in (model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2])})
    return {"forces": forces, "gripper_z": gripper_z, "fixed_jaw_touches": touching, "q": data.qpos[adr].copy()}


# ----------------------------------------------------------------------------------------------- policies


def reach_policy(slice_back: Callable, train_layout: dict, goal: np.ndarray, gain: float = 0.05) -> Callable:
    """A scripted policy trained on `train_layout`: it reads joint_pos from its slice of the observation vector and
    sends a relative action that moves each joint towards `goal`."""
    def act(obs_vec: np.ndarray) -> np.ndarray:
        q = np.asarray(slice_back(obs_vec, train_layout)["joint_pos"])
        return np.clip(gain * (goal - q) / SCALES, -1.0, 1.0)
    return act


def deploy(m, policy_from_vec: Callable, deploy_layout: dict) -> Callable:
    """The robot side: it builds the observation vector with ITS layout and calls the policy."""
    def policy(state: dict) -> np.ndarray:
        values = {"joint_pos": state["q"], "joint_vel": state["qd"], "previous_action": state["previous_action"]}
        return policy_from_vec(m.concat(values, deploy_layout))
    return policy


# ----------------------------------------------------------------------------------------------- counts


def benchmark_stats():
    """vla/vla_lab/benchmark_stats.py of this repository (Wilson interval, trials needed)."""
    root = str(course.REPO / "vla")
    if root not in sys.path:
        sys.path.insert(0, root)
    from vla_lab import benchmark_stats as bs
    return bs


EVALUATIONS = {        # LAB train-a-robot-arm/05 and /06, sections "Analyzing the ... Results"
    "teacher": (1020, 1024),
    "student": (1014, 1024),
}
SIM_EVAL_RANGE = (0.5, 0.7)    # S2R 11: the expected success rate of the sim-only policy
SIM_EVAL_EXAMPLE = 7           # S2R 11: the example log reports episode 7 at 66.7 %


VIAL_MASS_TRAINING = (0.015, 0.025)   # kg, LAB train-a-robot-arm/05: the vial mass of teacher training
VIAL_MASS_NOMINAL = (0.020, 0.020)    # kg, the same page: play_mode pins the nominal mass


# ----------------------------------------------------------------------------------------------- plots


def plot_zero_action(runs: dict[str, dict], joint: int, path: pathlib.Path, prediction: dict[str, np.ndarray]
                     ) -> pathlib.Path:
    fig, axes = plots.figure(9.6, 3.4, ncols=2)
    colors = {"relative": plots.COLORS["uncertainty"], "absolute": plots.COLORS["state"]}
    for name, run in runs.items():
        axes[0].plot(run["t"], np.degrees(run["q"][:, joint]), color=colors[name], lw=2, label=f"{name} targets")
    axes[0].plot(runs["relative"]["t"], np.degrees(prediction["relative"]), color="black", ls=":", lw=1.2,
                 label="closed form, relative")
    axes[0].set_xlabel("time [s]")
    axes[0].set_ylabel(f"{JOINTS[joint]} [deg]")
    axes[0].legend(fontsize=8)
    run = runs["absolute"]
    axes[1].plot(run["t"], 1e3 * (run["q"][:, joint] - run["q"][0, joint]), color=colors["absolute"], lw=2,
                 label="absolute targets")
    axes[1].axhline(1e3 * prediction["sag"][joint], color="black", ls=":", lw=1.2, label="-bias / kp")
    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel(f"{JOINTS[joint]} offset [mrad]")
    axes[1].legend(fontsize=8)
    return plots.save(fig, path)


def plot_swap(runs: dict[str, dict], goal: np.ndarray, path: pathlib.Path) -> pathlib.Path:
    fig, ax = plots.figure(6.8, 3.4)
    colors = {"same layout": plots.COLORS["state"], "swapped blocks": plots.COLORS["uncertainty"]}
    for name, run in runs.items():
        err = np.degrees(np.abs(run["q"][:, :5] - goal[:5]).max(axis=1))
        ax.plot(run["t"], err, color=colors.get(name, "#444444"), lw=2, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("largest arm joint error [deg]")
    ax.legend(fontsize=8)
    return plots.save(fig, path)


def plot_intervals(rows: list[dict], path: pathlib.Path) -> pathlib.Path:
    """Success rates with 95 % Wilson intervals: short runs on the full scale, the 1,024-episode runs zoomed."""
    small = [r for r in rows if r["episodes"] < 100]
    large = [r for r in rows if r["episodes"] >= 100]
    fig, axes = plots.figure(10.0, 2.8, ncols=2)
    for ax, group, lim in ((axes[0], small, (0.0, 1.0)), (axes[1], large, (0.975, 1.0))):
        for i, r in enumerate(group):
            ax.plot([r["low"], r["high"]], [i, i], color=plots.COLORS["uncertainty"], lw=6, solid_capstyle="butt")
            ax.plot([r["rate"]], [i], "o", color=plots.COLORS["state"])
            ax.text(r["high"] + 0.01 * (lim[1] - lim[0]), i, r["label"], va="center", fontsize=8)
        ax.set_yticks([])
        ax.set_ylim(-0.6, len(group) - 0.4)
        ax.set_xlim(*lim)
        ax.set_xlabel("success rate, 95 % Wilson interval")
    return plots.save(fig, path)


def plot_draws(draws: dict[str, np.ndarray], path: pathlib.Path, n_show: int = 6) -> pathlib.Path:
    fig, axes = plots.figure(9.6, 3.2, ncols=2, sharey=True)
    colors = ["#3078db", "#168874", "#7d6cc4", "#c05192", "#bd601c", "#555555"]
    for ax, (name, d) in zip(axes, draws.items()):
        for j in range(min(n_show, d.shape[1])):
            ax.plot(np.arange(d.shape[0]), 1e3 * d[:, j], "o-", ms=3, lw=1, color=colors[j % len(colors)])
        ax.set_title(f'mode "{name}": {n_show} environments', fontsize=9)
        ax.set_xlabel("episode")
    axes[0].set_ylabel("vial mass [g]")
    return plots.save(fig, path)
