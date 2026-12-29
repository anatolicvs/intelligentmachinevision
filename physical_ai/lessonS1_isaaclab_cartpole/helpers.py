"""Stretch lesson S1: helpers that are no task (ours). Standard library at import time; NumPy, MuJoCo and
Matplotlib load inside the functions.

The frame of physical_ai/ (course.py) finds lessons by the folder pattern lessonNN_topic. This stretch lesson
has the folder lessonS1_isaaclab_cartpole, so it brings its own small loader and results writer. Both follow the
frame: the target switch PAI_TARGET, figures/ and figures/quick/, the results schema {"meta", "sources", ...}
and course.scrub() for public paths.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os
import pathlib
import platform
import sys
from types import ModuleType
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
REPO = next(d for d in HERE.parents if (d / "physical_ai" / "course.py").is_file())   # works at any folder depth
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from physical_ai import course  # noqa: E402

LESSON = HERE.name
DATA = course.data_root() / "lessonS1"            # $IMV_DATA/physical_ai/lessonS1: runs, rollouts, the asset layer
TERMS = ("alive", "terminating", "pole_pos", "cart_vel", "pole_vel")
STATE = ("x", "theta", "x_dot", "theta_dot")
# Role colors of physical_ai/common/plots.py: the trained policies are a state, the baselines a model and an error.
COLORS_RUN = {"full": "#3078db", "short": "#c05192", "zero": "#7d6cc4", "random": "#bd601c"}

# The model of Isaac-Cartpole. Each value names its source. Box inertia: m (b^2 + c^2) / 12 about the hinge axis.
PARAMS: dict[str, Any] = {
    "cart_mass": 1.0,          # cartpole_single_pendulum.usda, prim cart: physics:mass
    "pole_mass": 1.0,          # same file, prim pole: physics:mass
    "com": 0.47,               # same file, prim pole: physics:centerOfMass z
    "pole_inertia": 1.0 * (0.06 ** 2 + 1.0 ** 2) / 12.0,   # pole box 0.04 x 0.06 x 1.0 m, axis x: 0.0836333 kg m^2
    "g": 9.81,                 # Newton's default gravity along -z
    "cart_damping": 10.0,      # isaaclab_assets/robots/cartpole.py: cart_actuator damping
    "effort_limit": 400.0,     # same file: joint_effort_limit
    "action_scale": 100.0,     # cartpole_manager_env_cfg.py: JointEffortActionCfg scale
    "dt": 1.0 / 120.0,         # cartpole_manager_env_cfg.py: sim.dt
    "decimation": 2,           # same file
    "episode_length_s": 5.0,   # same file
    "cart_bound": 3.0,         # same file: cart_out_of_bounds bounds
    "weights": {"alive": 1.0, "terminating": -2.0, "pole_pos": -1.0, "cart_vel": -0.01, "pole_vel": -0.005},
}
PARAM_SOURCES = {
    "cart_mass": "newton wheel, newton/examples/assets/cartpole_single_pendulum.usda, prim /cartpole/cart",
    "pole_mass": "same file, prim /cartpole/pole, physics:mass",
    "com": "same file, prim /cartpole/pole, physics:centerOfMass",
    "pole_inertia": "box of the pole collider (0.04 x 0.06 x 1.0 m, 1 kg); Newton computes the same value",
    "cart_damping": "Isaac Lab 3.0.0 isaaclab_assets/robots/cartpole.py, cart_actuator",
    "action_scale": "Isaac Lab 3.0.0 isaaclab_tasks/core/cartpole/cartpole_manager_env_cfg.py, ActionsCfg",
    "dt": "same file, __post_init__",
}
# The reset ranges of the task (cartpole_manager_env_cfg.py, EventCfg): uniform offsets from the default state.
RESET = {"x": 1.0, "x_dot": 0.5, "theta": 0.25 * 3.141592653589793, "theta_dot": 0.25 * 3.141592653589793}


def params(**changes: Any) -> dict[str, Any]:
    """A copy of PARAMS with some values changed."""
    p = json.loads(json.dumps(PARAMS))
    p.update(changes)
    return p


# ----------------------------------------------------------------------------------------------- modules


def load(target: str | None = None) -> ModuleType:
    """exercise.py or solution.py of this lesson (PAI_TARGET selects, default solution)."""
    return _import(course.target_name(target))


def _import(name: str) -> ModuleType:
    full = f"physical_ai.{LESSON}.{name}"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, HERE / f"{name}.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {HERE / f'{name}.py'}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[full]
        raise
    return module


# ----------------------------------------------------------------------------------------------- outputs


def figures_dir(quick: bool = False, target: str | None = None) -> pathlib.Path:
    d = HERE / "figures"
    if quick:
        d = d / "quick"
    if course.target_name(target) == "exercise":
        d = d / "exercise"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_results(results: dict[str, Any], sources: dict[str, str], *, target: str | None = None,
                  quick: bool = False, gpu: bool = False, device: str = "cpu",
                  versions: dict[str, Any] | None = None, extra_meta: dict[str, Any] | None = None) -> pathlib.Path:
    """results.json or results_gpu.json with the schema of course.write_results()."""
    for key in ("meta", "sources"):
        if key in results:
            raise ValueError(f"results must not hold the reserved key {key!r}")
    for key in sources:
        course.lookup(results, key)
    meta = {
        "lesson": LESSON, "target": course.target_name(target), "date": dt.date.today().isoformat(),
        "git": course.git_revision(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "env": os.environ.get("PIXI_ENVIRONMENT_NAME"), "python": platform.python_version(), "device": device,
        "cpu": course.cpu_model(), "quick": quick, "versions": versions or {}, **(extra_meta or {}),
    }
    payload = course.scrub({"meta": meta, "sources": dict(sources), **results})
    out = figures_dir(quick, target) / ("results_gpu.json" if gpu else "results.json")
    out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return out


def read_json(path: str | os.PathLike) -> dict[str, Any]:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------------------------- data of the GPU job


def run_files(name: str) -> dict[str, pathlib.Path]:
    """The files that slurms/physical_ai_cartpole.sh writes for one run, for example name="full_s42"."""
    return {"meta": DATA / "runs" / f"{name}.json", "report": DATA / "runs" / f"{name}.report.json",
            "log": DATA / "runs" / f"{name}.log", "eval": DATA / "eval" / f"{name}.json",
            "npz": DATA / "eval" / f"{name}.npz"}


def runs_present() -> list[str]:
    """Names of the runs with a training record, short runs first."""
    names = [p.name[:-5] for p in sorted((DATA / "runs").glob("*.json")) if not p.name.endswith(".report.json")]
    return sorted(names, key=lambda n: (not n.startswith("short"), n))


def training_time_s(log: pathlib.Path) -> float | None:
    """The "Training time: X seconds" line of the upstream train script."""
    for line in reversed(log.read_text(encoding="utf-8", errors="replace").splitlines()):
        if line.startswith("Training time:"):
            return float(line.split(":", 1)[1].split()[0])
    return None


# ----------------------------------------------------------------------------------------------- oracles and replay


def cartpole_mjcf(p: dict[str, Any], *, drive: bool = False, integrator: str = "Euler") -> str:
    """A MuJoCo model with the masses, centre of mass and inertia of the Isaac Lab cart-pole.

    The cart slides along +y and the pole turns about +x, as in the asset. No geoms: nothing collides.
    The cart inertia does not matter (the cart does not turn); the values are those of its box.
    drive=True adds the cart drive as Newton 1.6.1 builds it for MuJoCo: a velocity actuator (force
    -cart_damping * x_dot) and the joint range actuatorfrcrange = +-effort_limit on the sum of the actuator forces.
    The action force goes to qfrc_applied, outside the actuators.
    """
    pole_i = (p["pole_inertia"], p["pole_mass"] * (0.04 ** 2 + 1.0 ** 2) / 12.0,
              p["pole_mass"] * (0.04 ** 2 + 0.06 ** 2) / 12.0)
    lim = p["effort_limit"]
    joint_extra = f' actuatorfrclimited="true" actuatorfrcrange="{-lim!r} {lim!r}"' if drive else ""
    actuator = (f'\n  <actuator>\n    <general joint="slider_to_cart" gainprm="0" biastype="affine" '
                f'biasprm="0 0 {-p["cart_damping"]!r}"/>\n  </actuator>') if drive else ""
    return f"""<mujoco model="cartpole_s1">
  <option timestep="{p['dt']!r}" gravity="0 0 {-p['g']!r}" integrator="{integrator}"/>
  <worldbody>
    <body name="cart">
      <joint name="slider_to_cart" type="slide" axis="0 1 0"{joint_extra}/>
      <inertial pos="0 0 0" mass="{p['cart_mass']!r}" diaginertia="0.0085417 0.0066667 0.0085417"/>
      <body name="pole" pos="0.12 0 0">
        <joint name="cart_to_pole" type="hinge" axis="1 0 0"/>
        <inertial pos="0 0 {p['com']!r}" mass="{p['pole_mass']!r}" diaginertia="{pole_i[0]!r} {pole_i[1]!r} {pole_i[2]!r}"/>
      </body>
    </body>
  </worldbody>{actuator}
</mujoco>
"""


def mujoco_control_steps(p: dict[str, Any], states, actions):
    """Isaac-Cartpole control steps in CPU MuJoCo: the drive model of cartpole_mjcf(drive=True), implicitfast,
    `decimation` steps of `dt`, the action force in qfrc_applied. Needs the module mujoco."""
    import mujoco
    import numpy as np
    model = mujoco.MjModel.from_xml_string(cartpole_mjcf(p, drive=True, integrator="implicitfast"))
    data = mujoco.MjData(model)
    states = np.asarray(states, dtype=np.float64)
    out = np.zeros_like(states)
    for i, (s, a) in enumerate(zip(states, np.asarray(actions, dtype=np.float64))):
        mujoco.mj_resetData(model, data)
        data.qpos[:] = s[:2]
        data.qvel[:] = s[2:]
        data.qfrc_applied[:] = (p["action_scale"] * a, 0.0)
        for _ in range(int(p["decimation"])):
            mujoco.mj_step(model, data)
        out[i] = np.concatenate([data.qpos, data.qvel])
    return out


def drive_saturates(p: dict[str, Any], states) -> Any:
    """True where the drive force |cart_damping * x_dot| exceeds the effort limit at the start of a step."""
    import numpy as np
    return np.abs(p["cart_damping"] * np.asarray(states, dtype=np.float64)[..., 2]) > p["effort_limit"]


def mlp_forward(weights: dict[str, Any], obs):
    """The deterministic actor of the run in NumPy: Linear, ELU, Linear, ELU, Linear.

    Keys W<i> and b<i>: i is the index of the linear layer in the torch Sequential (0, 2, 4 for this actor).
    """
    import numpy as np
    h = np.asarray(obs, dtype=np.float64)
    index = sorted(int(k[1:]) for k in weights if k.startswith("W") and k[1:].isdigit())
    for j, i in enumerate(index):
        h = h @ np.asarray(weights[f"W{i}"]).T + np.asarray(weights[f"b{i}"])
        if j < len(index) - 1:
            h = np.where(h > 0.0, h, np.expm1(np.minimum(h, 0.0)))     # ELU with alpha 1
    return h


def actor_weights(npz) -> dict[str, Any]:
    return {k[len("actor_"):]: npz[k] for k in npz.files if k.startswith("actor_")}


def replay(m: ModuleType, weights: dict[str, Any], start, p: dict[str, Any], steps: int | None = None):
    """Run the trained policy in the closed-form model of `m` (Ex 2 and Ex 3) from given start states.

    start (N, 4). Returns {"pre": (T, N, 4), "action": (T, N), "post": (T, N, 4), "terminated": (T, N),
    "time_out": (T, N)}. Each episode stops at its first failure (|x| > cart_bound) or at the time limit;
    later rows of a stopped episode repeat its last state, and both flags stay False there.
    """
    import numpy as np
    steps = steps or int(round(p["episode_length_s"] / (p["dt"] * p["decimation"])))
    s = np.array(start, dtype=np.float64)
    n = s.shape[0]
    live = np.ones(n, dtype=bool)
    out = {"pre": np.zeros((steps, n, 4)), "action": np.zeros((steps, n)), "post": np.zeros((steps, n, 4)),
           "terminated": np.zeros((steps, n), dtype=bool), "time_out": np.zeros((steps, n), dtype=bool)}
    for k in range(steps):
        a = mlp_forward(weights, s)[:, 0]
        nxt = m.control_step(s, a, p)
        failed = np.abs(nxt[:, 0]) > p["cart_bound"]
        out["pre"][k], out["action"][k], out["post"][k] = s, a, nxt
        out["terminated"][k] = live & failed
        out["time_out"][k] = live & (k == steps - 1)       # Isaac Lab sets both flags if a failure meets the limit
        s = np.where(live[:, None], nxt, s)
        live &= ~failed
    return out


def first_episode(pre, terminated, time_out, step_dt: float, settle_s: float = 1.0):
    """Outcome of the first episode of each world, from arrays (T, N) of a rollout.

    An episode ends at its first step with a flag. It "completed" if that step has no failure flag, and it
    "failed" if the cart left the rail there. Returns (summary dict, completed mask (N,), first-done step (N,)).
    """
    import numpy as np
    steps, n = terminated.shape
    done = terminated | time_out
    first = np.where(done.any(0), done.argmax(0), steps)
    cols = np.arange(n)
    ended = first < steps
    failed = ended & terminated[np.minimum(first, steps - 1), cols]
    completed = ended & ~failed
    k = np.arange(steps)[:, None]
    inside = k <= first[None, :]
    theta = np.abs(pre[:, :, 1])
    settled = inside & (k >= int(round(settle_s / step_dt)))
    last = k >= steps - int(round(1.0 / step_dt))          # the last second of a completed episode
    summary = {"episodes": int(n), "completed": int(completed.sum()), "failed": int(failed.sum()),
               "max_abs_theta_rad": float(theta[inside].max()),
               "max_abs_theta_after_1s_rad": float(theta[settled].max()) if settled.any() else None,
               "max_abs_theta_after_1s_completed_rad": (float(theta[settled & completed[None, :]].max())
                                                       if (settled & completed[None, :]).any() else None),
               "max_abs_theta_last_1s_completed_rad": (float(theta[last & completed[None, :]].max())
                                                      if completed.any() else None),
               "max_abs_x_m": float(np.abs(pre[:, :, 0])[inside].max())}
    return summary, completed, first


# ----------------------------------------------------------------------------------------------- figures


def plot_accelerations(curve: dict[str, Any], path: pathlib.Path) -> pathlib.Path:
    """Ex 1: the pole acceleration at rest against the angle: closed form (line), MuJoCo and Newton (markers)."""
    from physical_ai.common import plots
    fig, ax = plots.figure(6.4, 3.4)
    ax.plot(curve["theta"], curve["closed_form"], color=plots.COLORS["state"], lw=2, label="closed form (Ex 1)")
    ax.plot(curve["theta"][::6], curve["mujoco"][::6], "o", ms=5, mfc="none", color=plots.COLORS["data"],
            label="MuJoCo 4.0.1 (CPU)")
    if curve.get("newton_theta"):
        ax.plot(curve["newton_theta"], curve["newton"], "s", ms=6, mfc="none", color=plots.COLORS["model"],
                label="Newton 1.6.1, Isaac Lab asset (CPU)")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xlabel("pole angle theta [rad] (cart and pole at rest, no force)")
    ax.set_ylabel("pole acceleration [rad/s$^2$]")
    ax.legend(frameon=False, fontsize=8)
    return plots.save(fig, path)


def plot_step_error(errors: dict[str, Any], path: pathlib.Path) -> pathlib.Path:
    """Ex 2: one-step prediction error of the closed form on the recorded Isaac Lab transitions."""
    import numpy as np
    from physical_ai.common import plots
    fig, axes = plots.figure(7.2, 3.2, ncols=2)
    bins = np.logspace(-9, 0, 46)
    for ax, comp, label in ((axes[0], "x_dot", "cart speed error [m/s]"), (axes[1], "theta_dot", "pole speed error [rad/s]")):
        for key, color, name in (("implicit", plots.COLORS["state"], "implicit damping"),
                                 ("explicit", plots.COLORS["uncertainty"], "explicit damping")):
            ax.hist(np.maximum(errors[key][comp], 1e-9), bins=bins, histtype="step", lw=1.6, color=color, label=name)
        ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.set_ylabel("transitions")
    axes[0].legend(frameon=False, fontsize=8)
    return plots.save(fig, path)


def plot_training(curves: list[dict[str, Any]], reference: dict[str, Any], path: pathlib.Path) -> pathlib.Path:
    """Ex 3: mean return and mean episode length against environment transitions. One color for each seed;
    the short runs (64 worlds) end near 5e4 transitions, the full runs (4096 worlds) start near 6.6e4."""
    from physical_ai.common import plots
    fig, axes = plots.figure(7.6, 3.5, ncols=2)
    palette = [plots.COLORS["state"], plots.COLORS["weight"], plots.COLORS["data"], plots.COLORS["model"],
               plots.COLORS["uncertainty"]]
    seeds = sorted({c["name"].split("_s")[-1] for c in curves}, key=lambda s: (s != "42", int(s)))
    color = {s: palette[i % len(palette)] for i, s in enumerate(seeds)}
    for c in curves:
        seed = c["name"].split("_s")[-1]
        label = f"seed {seed}" if c["name"].startswith("full") else None
        axes[0].plot(c["transitions"], c["mean_reward"], color=color[seed], lw=1.5, label=label)
        axes[1].plot(c["transitions"], c["mean_episode_length"], color=color[seed], lw=1.5)
    axes[0].axhline(reference["mean_reward"], color="0.45", ls="--", lw=1, label="reference log: 4.94")
    axes[1].axhline(reference["max_episode_steps"], color="0.45", ls=":", lw=1, label="time limit: 300 steps")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("environment transitions")
        ax.axvline(6e4, color="0.8", lw=0.8)
    axes[0].text(1.2e3, 4.2, "short runs", fontsize=8, color="0.35")
    axes[0].text(8e4, 4.2, "full runs", fontsize=8, color="0.35")
    axes[0].set_ylabel("mean episode return")
    axes[1].set_ylabel("mean episode length [steps]")
    handles = axes[0].get_legend_handles_labels()
    extra = axes[1].get_legend_handles_labels()
    fig.legend(handles[0] + extra[0], handles[1] + extra[1], loc="lower center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.08))
    return plots.save(fig, path)


def plot_verdict(panels: list[dict[str, Any]], step_dt: float, path: pathlib.Path) -> pathlib.Path:
    """The second check: the largest pole angle over all episodes at each time, in Isaac Lab and in the replay."""
    import numpy as np
    from physical_ai.common import plots
    fig, ax = plots.figure(6.8, 3.4)
    for panel in panels:
        theta = np.abs(np.asarray(panel["theta"]))
        alive = np.asarray(panel["alive"], dtype=bool)
        env = np.where(alive, theta, np.nan)
        t = np.arange(env.shape[0]) * step_dt
        top = np.nanmax(env, axis=1)
        if panel.get("ls") == "--":          # the replay lies on the Isaac Lab line: draw it as hollow markers
            ax.plot(t[::12], top[::12], "o", ms=4.5, mfc="none", color=panel["color"], label=panel["label"])
        else:
            ax.plot(t, top, color=panel["color"], ls=panel.get("ls", "-"), lw=1.6, label=panel["label"])
    ax.set_yscale("log")
    ax.set_xlabel("time in the episode [s]")
    ax.set_ylabel("largest |theta| of all live episodes [rad]")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    return plots.save(fig, path)
