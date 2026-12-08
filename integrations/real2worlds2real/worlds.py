"""The two worlds of the lesson: a puck that slides on a table, and a pendulum.

Each world exists twice. The "real" world plays the role of the camera recording: it has hidden parameters, a fine
time step and effects that the twin does not model (air drag, hinge damping). The twin is the model that the lesson
calibrates. Both run in MuJoCo, so this is a simulation-to-simulation test and not a test with real video.

Paper: Gu et al., "Real2Worlds2Real", arXiv 2611.31098, section "Physical Parameter Inference".
The paper calibrates rigid bodies in PhysX. PhysX has a static and a dynamic friction coefficient.
MuJoCo has one sliding friction coefficient for each contact, so the lesson has one friction parameter.
"""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np

G = 9.81          # m/s^2
FPS = 50          # frames per second of the simulated camera
PUCK_HALF = (0.04, 0.04, 0.02)   # m, half sizes of the puck


@dataclasses.dataclass(frozen=True)
class SlideSpec:
    """A puck on a table. `tilt` turns gravity, so the table stays the x axis of the track."""

    friction: float               # sliding friction coefficient of the pair puck and table
    tilt: float = 0.0             # rad
    mass: float = 0.2             # kg; it has no effect on a slide (the lesson tests this)
    timestep: float = 0.002       # s
    air_density: float = 0.0      # kg/m^3; 1.2 gives the air drag of the real world


@dataclasses.dataclass(frozen=True)
class PendulumSpec:
    """A rod with mass and a ball at its end. It is not a point mass on a string."""

    length: float                 # m, hinge to ball center
    rod_mass: float = 0.10        # kg
    bob_mass: float = 0.20        # kg
    bob_radius: float = 0.03      # m
    damping: float = 0.0          # N m s/rad at the hinge
    timestep: float = 0.004       # s; the model uses the RK4 integrator


def real_slide(friction, tilt=0.0, mass=0.2):
    """The real version of a slide world: fine time step and air drag."""
    return SlideSpec(friction=friction, tilt=tilt, mass=mass, timestep=0.0005, air_density=1.2)


def real_pendulum(length):
    """The real version of a pendulum: fine time step and a little hinge damping."""
    return PendulumSpec(length=length, damping=0.001, timestep=0.0005)


def slide_model(spec: SlideSpec) -> mujoco.MjModel:
    gx, gz = G * np.sin(spec.tilt), -G * np.cos(spec.tilt)
    hx, hy, hz = PUCK_HALF
    xml = f"""
<mujoco>
  <option timestep="{spec.timestep}" gravity="{gx} 0 {gz}" cone="elliptic" impratio="10"
          density="{spec.air_density}" viscosity="{1.8e-5 if spec.air_density else 0.0}"/>
  <worldbody>
    <geom name="table" type="plane" size="5 5 0.1" friction="{spec.friction} 0.005 0.0001"/>
    <body name="puck" pos="0 0 {hz}">
      <freejoint name="puck"/>
      <geom name="puck" type="box" size="{hx} {hy} {hz}" mass="{spec.mass}"
            friction="{spec.friction} 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def pendulum_model(spec: PendulumSpec) -> mujoco.MjModel:
    xml = f"""
<mujoco>
  <option timestep="{spec.timestep}" integrator="RK4"/>
  <worldbody>
    <body name="arm" pos="0 0 1.5">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="{spec.damping}"/>
      <geom name="rod" type="capsule" fromto="0 0 0 0 0 {-spec.length}" size="0.004" mass="{spec.rod_mass}"/>
      <geom name="bob" type="sphere" pos="0 0 {-spec.length}" size="{spec.bob_radius}" mass="{spec.bob_mass}"/>
    </body>
  </worldbody>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def build(spec) -> mujoco.MjModel:
    """The MuJoCo model of a slide world or of a pendulum."""
    return slide_model(spec) if isinstance(spec, SlideSpec) else pendulum_model(spec)


def apply_friction(model: mujoco.MjModel, friction: float, geoms=("table", "puck")) -> None:
    """Write a friction coefficient into the model. MuJoCo uses the larger value of the two geoms of a contact."""
    for name in geoms:
        model.geom_friction[model.geom(name).id, 0] = friction


def effective_friction(model: mujoco.MjModel) -> float:
    """Read back the friction coefficient that the solver uses for the contact of puck and table."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    if data.ncon == 0:
        raise RuntimeError("The puck does not touch the table")
    return float(data.contact[0].friction[0])


def _steps_per_frame(model, fps):
    steps = 1.0 / (fps * model.opt.timestep)
    if abs(steps - round(steps)) > 1e-9:
        raise ValueError("The frame time must be a whole number of time steps")
    return int(round(steps))


def rollout_slide(model, speed, duration, fps=FPS, stop_early=False):
    """Release the puck with `speed` along the table. Returns the frame times and the positions in metres."""
    data = mujoco.MjData(model)
    data.qvel[0] = speed
    per_frame = _steps_per_frame(model, fps)
    frames = int(round(duration * fps))
    x = np.zeros(frames + 1)
    for k in range(1, frames + 1):
        mujoco.mj_step(model, data, per_frame)
        x[k] = data.qpos[0]
        if stop_early and abs(data.qvel[0]) < 1e-4 and k > 1:
            x[k:] = data.qpos[0]
            break
    return np.arange(frames + 1) / fps, x


def stop_distance(model, speed, max_time=6.0):
    """The distance that the puck slides before it stops."""
    return float(rollout_slide(model, speed, max_time, stop_early=True)[1][-1])


def rollout_pendulum(model, angle0, duration, fps=FPS):
    """Release the pendulum at `angle0` with no speed. Returns the frame times and the angles in rad."""
    data = mujoco.MjData(model)
    data.qpos[0] = angle0
    per_frame = _steps_per_frame(model, fps)
    frames = int(round(duration * fps))
    angle = np.zeros(frames + 1)
    angle[0] = angle0
    for k in range(1, frames + 1):
        mujoco.mj_step(model, data, per_frame)
        angle[k] = data.qpos[0]
    return np.arange(frames + 1) / fps, angle


def observe(values, noise_std, rng, scale=1.0):
    """What the tracker gives: the true values times a scale error, plus Gaussian noise."""
    values = np.asarray(values, float)
    return scale * values + rng.normal(0.0, noise_std, values.shape)


def structure(model: mujoco.MjModel) -> dict:
    """The parts of a world that a cousin must keep: the bodies, their parents, the joint and geom types."""
    return {
        "bodies": [model.body(i).name for i in range(model.nbody)],
        "parents": model.body_parentid.tolist(),
        "joint_types": model.jnt_type.tolist(),
        "geom_types": model.geom_type.tolist(),
    }
