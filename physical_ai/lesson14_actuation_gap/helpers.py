"""Lesson 14 helpers (ours): readers of the SAGE logs and of the workshop calibration files, the MuJoCo models, the
motion sets and the figures. No task lives here.

Environment: pixi environment "pora" (MuJoCo 4.0.1, NumPy, SciPy). CPU only.
Data: `check.py fetch --lesson 14` (SAGE, Apache-2.0; Sim-to-Real SO-101 Workshop, Apache-2.0) into
$IMV_DATA/physical_ai/lesson14/.
"""

from __future__ import annotations

import csv
import json
import pathlib

import numpy as np

from physical_ai import course

DT = 0.02                     # SAGE controls the SO-101 at 50 Hz (S2R 15, "default_control_freq": 50.0)
TICKS = 4096                  # STS3215: 4096 ticks for one turn
# SAGE joint names (configs/so101_valid_joints.txt) -> joints of the MuJoCo Menagerie model and of LeRobot
NAMES = {"Rotation": "shoulder_pan", "Pitch": "shoulder_lift", "Elbow": "elbow_flex", "Wrist_Pitch": "wrist_flex",
         "Wrist_Roll": "wrist_roll", "Jaw": "gripper"}
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]   # the gripper (Jaw) is 0 to 1
MENAGERIE = course.REPO / "third_party" / "mujoco_menagerie" / "robotstudio_so101" / "so101.xml"
# Motions with broad excitation: the fits use them. Every other motion of the 50 checks the fit (held out).
TRAIN = ["chirp_sweep", "frequency_sweep", "multisine", "prbs_excitation"]


def sage_dir() -> pathlib.Path:
    return course.data_dir(14) / "sage" / "output" / "real" / "so101" / "custom"


def workshop_dir() -> pathlib.Path:
    return course.data_dir(14) / "workshop" / "docker" / "real" / "scripts"


def motions() -> list[str]:
    d = sage_dir()
    return sorted(p.name for p in d.iterdir() if (p / "control.csv").is_file()) if d.is_dir() else []


def held_out() -> list[str]:
    return [m for m in motions() if m not in TRAIN]


def load_sage(motion: str) -> dict:
    """One real motion: t (s, from the first command), commanded and measured joint positions in rad (gripper 0-1),
    velocities (rad/s), the logged torque estimates, the joint names (SAGE and MuJoCo) and the events."""
    d = sage_dir() / motion
    with open(d / "control.csv", newline="") as fh:
        control = list(csv.reader(fh))[1:]
    with open(d / "state_motor.csv", newline="") as fh:
        state = list(csv.reader(fh))[1:]
    with open(d / "event.csv", newline="") as fh:
        events = [(row[2], float(row[1])) for row in list(csv.reader(fh))[1:]]
    names = (d / "joint_list.txt").read_text().split()
    t_us = np.array([float(r[1]) for r in control])
    return {"t": (t_us - t_us[0]) * 1e-6, "t_us": t_us,
            "q_cmd": np.array([json.loads(r[2]) for r in control]),
            "q": np.array([json.loads(r[2]) for r in state]), "qd": np.array([json.loads(r[3]) for r in state]),
            "tau": np.array([json.loads(r[4]) for r in state]), "t_state_us": np.array([float(r[1]) for r in state]),
            "sage_names": names, "names": [NAMES[n] for n in names], "events": events}


def calibrations() -> dict[str, dict]:
    """The 16 sample calibration files of the workshop: {file stem: {joint: {"range_min", "range_max", ...}}}."""
    d = workshop_dir() / "sample_callibrations"
    return {f.stem: json.loads(f.read_text()) for f in sorted(d.glob("*.json"))}


def calibration_stats() -> dict:
    return json.loads((workshop_dir() / "calibration_stats.json").read_text())


# ----------------------------------------------------------------------------------------------- models
def so101_model():
    """The MuJoCo Menagerie SO-101 (Apache-2.0): servo class sts3215 with kp 998.22, kv 2.731, timestep 0.005 s."""
    import mujoco
    return mujoco.MjModel.from_xml_path(str(MENAGERIE))


def one_joint_model(kp: float, kv: float, inertia: float, timestep: float = 0.0005, integrator: str = "RK4"):
    """A hinge with only rotor inertia, a MuJoCo position servo (kp, kv), no gravity, no damping, no friction."""
    import mujoco
    xml = f"""<mujoco><option timestep="{timestep}" integrator="{integrator}" gravity="0 0 0"/>
      <worldbody><body name="link"><joint name="j" type="hinge" axis="0 0 1" armature="{inertia}"/>
      <geom type="sphere" size="0.01" mass="1e-9" contype="0" conaffinity="0"/></body></worldbody>
      <actuator><position joint="j" kp="{kp}" kv="{kv}"/></actuator></mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def step_ode(kp: float, kv: float, inertia: float, u: float, t: np.ndarray) -> np.ndarray:
    """The exact step response of J q'' = kp (u - q) - kv q' from rest (SciPy solve_ivp, tight tolerances)."""
    from scipy.integrate import solve_ivp
    sol = solve_ivp(lambda _t, y: [y[1], (kp * (u - y[0]) - kv * y[1]) / inertia], (0.0, float(t[-1])),
                    [0.0, 0.0], t_eval=t, rtol=1e-10, atol=1e-12)
    return sol.y[0]


def fopdt_target_replay(mod, model, motion: dict, params: list[dict]) -> np.ndarray:
    """The Menagerie arm in MuJoCo, driven by the output of the fitted actuator model (one model for each joint)."""
    targets = np.column_stack([
        mod.simulate_fopdt(motion["q_cmd"][:, j], motion["q"][0, j], p["alpha"], p["offset"], p["delay"])
        for j, p in enumerate(params)])
    if any(p.get("width", 0.0) > 0 for p in params):
        targets = np.column_stack([mod.backlash(targets[:, j], p.get("width", 0.0), motion["q"][0, j])
                                   for j, p in enumerate(params)])
    return mod.replay(model, targets, motion["q"][0, :5])


# ----------------------------------------------------------------------------------------------- figures
def plot_motion(t, real, sims: dict, path, title: str, joint: str) -> None:
    from physical_ai.common import plots
    fig, ax = plots.figure(7.0, 3.4)
    ax.plot(t, np.degrees(real), lw=2.4, color=plots.COLORS["data"], label="real arm")
    styles = ["--", "-.", ":"]
    for i, (label, q) in enumerate(sims.items()):
        ax.plot(t, np.degrees(q), styles[i % 3], lw=1.5, label=label)
    ax.set_xlabel("time (s)")
    ax.set_ylabel(f"{joint} (deg)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(title, fontsize=10)
    plots.save(fig, path)


def plot_ledger(stages: dict[str, list[float]], path, title: str) -> None:
    from physical_ai.common import plots
    fig, ax = plots.figure(7.0, 3.6)
    width = 0.8 / len(stages)
    colors = [plots.COLORS["uncertainty"], plots.COLORS["weight"], plots.COLORS["state"], plots.COLORS["model"]]
    for i, (label, values) in enumerate(stages.items()):
        x = np.arange(len(ARM)) + (i - (len(stages) - 1) / 2) * width
        ax.bar(x, values, width, label=label, color=colors[i % len(colors)])
    ax.set_xticks(range(len(ARM)), ARM, fontsize=8)
    ax.set_ylabel("RMSE to the real arm (deg)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    ax.set_title(title, fontsize=10)
    plots.save(fig, path)
