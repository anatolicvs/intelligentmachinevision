"""Lesson 06 helpers (ours): drive stages, Newton runs and plots. Nothing here is a task.

Rig         rig_stage() loads the SimpleRobot of lesson 05 (our URDF of the Isaac Sim course), fixes its chassis 1 m
            above the ground and puts one USD drive (UsdPhysics.DriveAPI "angular") on one wheel joint. A wheel turns
            about its axle through its center of mass, so gravity adds no torque: the rig tests the drive alone.
            run_rig() steps the rig in Newton with one named solver and returns the angle and the rate of the joint.
Robot       drive_robot() puts the SimpleRobot on the ground with the drive of the course on both rear wheels.
Imports     newton_drive() reads a stage with Newton's USD importer and returns the drive values of one joint.
Plots       plot_units(), plot_steps(), plot_velocity(), plot_stability().

CPU runs pin the device "cpu". Lesson 05 provides the robot through course.load() and course.sibling().
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from physical_ai import course
from physical_ai.common import plots

DEG = math.pi / 180.0
L05 = course.sibling("05", "helpers")
SOLUTION_05 = course.load("05", "solution")


def wheel_inertia() -> float:
    """The moment of inertia of a SimpleRobot wheel about its axle (kg m^2), from the URDF of lesson 05."""
    robot = L05.parse_urdf(L05.simple_robot_urdf())
    return float(robot["links"]["Front_Left_Wheel"]["inertial"]["inertia"][1, 1])


def simple_robot_stage(*, floating: bool, height: float = 1.0, scene: bool = True) -> Usd.Stage:
    """The SimpleRobot of lesson 05 as an in-memory USD stage. A fixed base holds the chassis at `height`."""
    robot = L05.parse_urdf(L05.simple_robot_urdf())
    stage = L05.convert(robot, None, SOLUTION_05.usd_joint, SOLUTION_05.mass_spec, floating=floating,
                        base=(np.array([0.0, 0.0, height]), np.array([1.0, 0.0, 0.0, 0.0])))
    if scene:
        UsdPhysics.Scene.Define(stage, "/physics")
    return stage


def add_drive(stage: Usd.Stage, joint: str, *, stiffness: float = 0.0, damping: float = 0.0,
              target_pos: float = 0.0, target_vel: float = 0.0, max_force: float | None = None,
              kind: str = "angular") -> Usd.Prim:
    """Author one UsdPhysics.DriveAPI on a joint of the SimpleRobot. Values in USD units (per degree for angular)."""
    prim = stage.GetPrimAtPath(f"/SimpleRobot/joints/{joint}") if not joint.startswith("/") else \
        stage.GetPrimAtPath(joint)
    drive = UsdPhysics.DriveAPI.Apply(prim, kind)
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(float(stiffness))
    drive.CreateDampingAttr(float(damping))
    drive.CreateTargetPositionAttr(float(target_pos))
    drive.CreateTargetVelocityAttr(float(target_vel))
    if max_force is not None:
        drive.CreateMaxForceAttr(float(max_force))
    return prim


def rig_stage(joint: str, **drive) -> Usd.Stage:
    """The SimpleRobot with its chassis fixed 1 m above the ground and one drive on `joint`."""
    stage = simple_robot_stage(floating=False)
    add_drive(stage, joint, **drive)
    return stage


def newton_model(stage: Usd.Stage, device: str = "cpu"):
    import newton
    import warp as wp
    wp.config.quiet = True
    builder = newton.ModelBuilder()
    mujoco_solver = newton.solvers.SolverMuJoCo
    mujoco_solver.register_custom_attributes(builder)       # the mjc: attributes of the USD importer
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        builder.add_usd(stage)
    return builder.finalize(device=device)


def joint_index(model, joint: str) -> int:
    return [lbl.split("/")[-1] for lbl in model.joint_label].index(joint)


def newton_drive(stage: Usd.Stage, joint: str) -> dict[str, float]:
    """The drive values that Newton's USD importer reads for one joint (SI: per radian or per metre)."""
    model = newton_model(stage)
    j = joint_index(model, joint)
    d = int(model.joint_qd_start.numpy()[j])
    return {"stiffness": float(model.joint_target_ke.numpy()[d]), "damping": float(model.joint_target_kd.numpy()[d]),
            "target_pos": float(model.joint_target_q.numpy()[int(model.joint_q_start.numpy()[j])]),
            "target_vel": float(model.joint_target_qd.numpy()[d]),
            "max_force": float(model.joint_effort_limit.numpy()[d])}


def make_solver(model, name: str):
    """One Newton solver by name: featherstone (explicit drive), xpbd, mujoco (MuJoCo C, implicitfast) and
    mujoco_euler (MuJoCo C, Euler)."""
    import newton
    if name == "featherstone":
        return newton.solvers.SolverFeatherstone(model)
    if name == "xpbd":
        return newton.solvers.SolverXPBD(model, iterations=10)
    if name in ("mujoco", "mujoco_euler"):
        return newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True,
                                           integrator="implicitfast" if name == "mujoco" else "euler")
    raise ValueError(name)


def run_rig(stage: Usd.Stage, joint: str, solver: str, seconds: float, dt: float) -> dict[str, Any]:
    """Step a stage in Newton on the CPU; return t, the angle q and the rate qd of one joint after each step."""
    import newton
    model = newton_model(stage)
    j = joint_index(model, joint)
    qi, di = int(model.joint_q_start.numpy()[j]), int(model.joint_qd_start.numpy()[j])
    state_0, state_1, control = model.state(), model.state(), model.control()
    engine = make_solver(model, solver)
    start_q, start_qd = model.joint_q, model.joint_qd
    newton.eval_fk(model, start_q, start_qd, state_0)            # body poses from the joint coordinates
    steps = int(round(seconds / dt))
    q, qd = np.empty(steps), np.empty(steps)
    with np.errstate(all="ignore"):
        for k in range(steps):
            state_0.clear_forces()
            engine.step(state_0, state_1, control, None, dt)
            state_0, state_1 = state_1, state_0
            if solver == "xpbd":                      # XPBD works on body poses: recover the joint coordinates
                newton.eval_ik(model, state_0, state_0.joint_q, state_0.joint_qd)
            q[k] = state_0.joint_q.numpy()[qi]
            qd[k] = state_0.joint_qd.numpy()[di]
    return {"t": dt * np.arange(1, steps + 1), "q": q, "qd": qd, "dt": dt, "solver": solver}


def drive_robot(seconds: float = 3.0, dt: float = 1.0 / 480.0, damping_deg: float = 10000.0,
                vel_deg: float = 50.0) -> dict[str, Any]:
    """The SimpleRobot on a ground plane, both rear wheels with the velocity drive of the course (MuJoCo C solver).

    Returns t, the x position and speed of the chassis, and the rate of the rear left wheel.
    """
    import newton
    stage = simple_robot_stage(floating=True, height=L05.WHEEL_RADIUS + 0.002)
    ground = UsdGeom.Plane.Define(stage, "/ground")
    ground.CreateAxisAttr("Z")
    ground.CreateWidthAttr(100.0)
    ground.CreateLengthAttr(100.0)
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    for joint in ("Rear_Left_Joint", "Rear_Right_Joint"):
        add_drive(stage, joint, damping=damping_deg, target_vel=vel_deg)
    model = newton_model(stage)
    names = [lbl.split("/")[-1] for lbl in model.body_label]
    chassis = names.index("Cube")
    j = joint_index(model, "Rear_Left_Joint")
    di = int(model.joint_qd_start.numpy()[j])
    state_0, state_1, control = model.state(), model.state(), model.control()
    engine = make_solver(model, "mujoco")
    start_q, start_qd = model.joint_q, model.joint_qd
    newton.eval_fk(model, start_q, start_qd, state_0)            # body poses from the joint coordinates
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    steps = int(round(seconds / dt))
    x, w = np.empty(steps), np.empty(steps)
    for k in range(steps):
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        engine.step(state_0, state_1, control, contacts, dt)
        state_0, state_1 = state_1, state_0
        x[k] = state_0.body_q.numpy()[chassis, 0]
        w[k] = state_0.joint_qd.numpy()[di]
    t = dt * np.arange(1, steps + 1)
    return {"t": t, "x": x, "speed": np.gradient(x, dt), "wheel_rate": w, "dt": dt,
            "wheel_radius": L05.WHEEL_RADIUS}


def drive_on_joint(stage: Usd.Stage, path: str, kind: str, values: dict[str, float]) -> Usd.Prim:
    """Author a drive of `kind` with `values` (USD units) on the joint at `path` (for the import tests)."""
    return add_drive(stage, path, kind=kind, **values)


# ----------------------------------------------------------------------------------------------- plots
def plot_units(rows: list[dict[str, Any]], path) -> None:
    """Ex 1: the drive values of the course pages in USD units and in SI, as Newton reads them."""
    fig, ax = plots.figure(12.5, 0.55 * (len(rows) + 2))
    ax.axis("off")
    cols = list(rows[0].keys())
    table = ax.table(cellText=[[str(r[c]) for c in cols] for r in rows], colLabels=cols, loc="center",
                     cellLoc="center", cellColours=[[plots.OK] * len(cols) for _ in rows],
                     colWidths=[0.22, 0.42, 0.36])
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1, 1.4)
    ax.set_title("Ex 1: a per-degree gain, as Newton's USD importer reads it (per radian)", fontsize=10)
    plots.save(fig, path)


def plot_steps(steps: dict[str, dict[str, Any]], path) -> None:
    """Ex 2: position steps of a wheel for three damping ratios: Newton (Featherstone) and the closed form."""
    fig, ax = plots.figure(7.4, 4.0)
    colors = [plots.COLORS["state"], plots.COLORS["data"], plots.COLORS["weight"]]
    for (name, s), color in zip(steps.items(), colors):
        ax.plot(s["t"], np.degrees(s["q"]), color=color, lw=2.0, label=f"{name}: Newton Featherstone")
        ax.plot(s["t"], np.degrees(s["closed"]), "k:", lw=1.0)
        if "xpbd_q" in s:
            ax.plot(s["t"], np.degrees(s["xpbd_q"]), "--", color=plots.COLORS["uncertainty"], lw=1.4,
                    label=f"{name}: Newton XPBD, same gains")
    ax.plot([], [], "k:", lw=1.0, label="closed form")
    ax.axhline(30.0, color="0.5", lw=0.8)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("wheel angle [deg]")
    ax.set_title("A position drive is a spring: step to 30 degrees, wn = 10 rad/s")
    ax.legend(fontsize=7)
    plots.save(fig, path)


def plot_velocity(vel: dict[str, Any], path) -> None:
    """Ex 3: the rate of a wheel after a velocity step: saturated and free, Newton and the closed form."""
    fig, (a, b) = plots.figure(10.0, 3.8, ncols=2)
    for key, color, label in (("mujoco", plots.COLORS["state"], "MuJoCo C (effort limit)"),
                              ("featherstone", plots.COLORS["data"], "Featherstone (no effort limit)")):
        r = vel["runs"][key]
        a.plot(r["t"], r["qd"], color=color, lw=2.0, label=label)
        a.plot(r["t"], r["closed"], "k:", lw=1.0)
    a.plot([], [], "k:", lw=1.0, label="closed form")
    a.axhline(vel["w_target"], color="0.5", lw=0.8)
    a.set_xlabel("time [s]")
    a.set_ylabel("wheel rate [rad/s]")
    a.set_title("A velocity drive is a damper")
    a.legend(fontsize=7)
    c = vel["course"]
    for key, color in (("featherstone", plots.COLORS["uncertainty"]), ("mujoco_euler", plots.COLORS["weight"]),
                       ("mujoco", plots.COLORS["state"]), ("xpbd", plots.COLORS["data"])):
        y = np.abs(np.asarray(c[key]["qd"][:6], dtype=float))
        b.semilogy(np.arange(1, len(y) + 1), np.maximum(y, 1e-3), "o-", color=color, lw=1.4, label=key)
    b.axhline(c["w_target"], color="0.5", lw=0.8)
    b.set_xlabel("step (dt = 1/480 s)")
    b.set_ylabel("|wheel rate| [rad/s]")
    b.set_title("Course damping 10000 per degree")
    b.legend(fontsize=7)
    plots.save(fig, path)


def plot_stability(grid: dict[str, Any], path) -> None:
    """Extension: spectral radius of one explicit drive step over wn h, and where the course values sit."""
    fig, ax = plots.figure(7.0, 3.8)
    x = np.asarray(grid["x"])
    for (zeta, rho), color in zip(grid["radius"].items(), [plots.COLORS[k] for k in ("state", "data", "weight",
                                                                                         "uncertainty")]):
        ax.semilogy(x, rho, color=color, lw=1.8, label=f"zeta = {zeta}")
    ax.axhline(1.0, color="0.3", lw=1.0, ls="--")
    for name, (px, py) in grid["points"].items():
        ax.plot([px], [py], "k^", ms=7)
        ax.annotate(name, (px, py), textcoords="offset points", xytext=(-150, 4), fontsize=7)
    ax.set_xlabel("wn h")
    ax.set_ylabel("spectral radius of one explicit step")
    ax.set_ylim(0.3, 100.0)
    ax.set_title("A stiff drive at a coarse step: above 1 the error grows")
    ax.legend(fontsize=7)
    plots.save(fig, path)
