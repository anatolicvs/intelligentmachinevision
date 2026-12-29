"""From a pose sequence to a robot: play the reference on the Go1 in MuJoCo and measure what happens.

Animation plays a pose sequence as it is: the root follows the planned path and each joint takes its
angle. Nothing checks forces. A robot must make the same joint motion with motors, and then gravity and
ground contact decide where the trunk goes. `playback` is the animation side, `track` is the robot side.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import robot


@dataclass
class Log:
    """One simulated run, one row for each control step."""

    dt: float
    t: np.ndarray  # (K,) s
    q_ref: np.ndarray  # (K, 12) rad
    q: np.ndarray  # (K, 12) rad
    torque: np.ndarray  # (K, 12) N m, what the actuators gave
    trunk: np.ndarray  # (K, 3) m, position of the trunk
    tilt: np.ndarray  # (K,) rad, angle between the trunk z axis and the vertical
    yaw: np.ndarray  # (K,) rad
    feet: np.ndarray  # (K, 4, 3) m, foot centers in the world
    contact: np.ndarray  # (K, 4) True while the foot touches the floor
    fell_at: float | None  # s, first time the trunk was too low or too tilted
    extra: dict = field(default_factory=dict)


def _yaw(quat):
    w, x, y, z = quat
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _tilt(quat):
    w, x, y, z = quat
    return np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0))


def track(q_ref, fps, settle=0.5, payload=0.0, friction=None, torque_scale=1.0, model=None):
    """Tracks the joint reference q_ref (T, 12), sampled at fps, with the position actuators of the model.

    The actuator law of the model is torque = kp * (target - angle), with joint damping, cut at the torque limit.
    settle     s of standing before the reference starts.
    payload    kg added to the trunk.
    friction   sliding friction of the floor and the feet; None keeps the model values.
    Returns a Log at the rate of the reference.
    """
    import mujoco

    model = robot.load_model() if model is None else model
    data = mujoco.MjData(model)
    trunk = model.body("trunk").id
    mass0 = model.body_mass[trunk]
    friction0 = model.geom_friction.copy()
    force0 = model.actuator_forcerange.copy()
    try:
        model.body_mass[trunk] = mass0 + payload
        if friction is not None:
            model.geom_friction[:, 0] = friction
        model.actuator_forcerange[:] = force0 * torque_scale
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        q_ref = np.asarray(q_ref, dtype=float)
        qadr = np.array([model.joint(name).qposadr[0] for name in robot.JOINTS])
        act = np.array([model.actuator(name).id for name in robot.ACTUATORS])
        sites = np.array([model.site(leg).id for leg in robot.LEGS])
        floor = model.geom("floor").id
        foot_geoms = {}
        for g in range(model.ngeom):
            body = model.body(model.geom_bodyid[g]).name
            if model.geom_contype[g] and body.endswith("_calf") and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
                foot_geoms[g] = robot.LEGS.index(body[:2])
        substeps = int(round(1.0 / (fps * model.opt.timestep)))
        data.qpos[qadr] = q_ref[0]
        data.qpos[2] = 0.30
        for _ in range(int(round(settle / model.opt.timestep))):
            data.ctrl[act] = q_ref[0]
            mujoco.mj_step(model, data)
        origin = data.qpos[:3].copy()
        yaw0 = _yaw(data.qpos[3:7])
        rows = {k: [] for k in ("q", "torque", "trunk", "tilt", "yaw", "feet", "contact", "qpos")}
        fell_at = None
        for k in range(len(q_ref)):
            nxt = q_ref[min(k + 1, len(q_ref) - 1)]
            torque = np.zeros(12)
            touching = np.zeros(4, dtype=bool)
            for s in range(substeps):
                data.ctrl[act] = q_ref[k] + (nxt - q_ref[k]) * (s / substeps)
                mujoco.mj_step(model, data)
                torque += data.actuator_force[act] / substeps
            for c in data.contact[: data.ncon]:
                pair = (c.geom1, c.geom2)
                if floor in pair:
                    other = pair[0] if pair[1] == floor else pair[1]
                    if other in foot_geoms:
                        touching[foot_geoms[other]] = True
            rows["q"].append(data.qpos[qadr].copy())
            rows["qpos"].append(data.qpos.copy())
            rows["torque"].append(torque)
            rows["trunk"].append(data.qpos[:3] - origin * np.array([1.0, 1.0, 0.0]))
            rows["tilt"].append(_tilt(data.qpos[3:7]))
            rows["yaw"].append(_yaw(data.qpos[3:7]) - yaw0)
            rows["feet"].append(data.site_xpos[sites].copy())
            rows["contact"].append(touching)
            if fell_at is None and (data.qpos[2] < 0.13 or rows["tilt"][-1] > 1.0):
                fell_at = k / fps
        return Log(dt=1.0 / fps, t=np.arange(len(q_ref)) / fps, q_ref=q_ref, q=np.array(rows["q"]),
                   torque=np.array(rows["torque"]), trunk=np.array(rows["trunk"]), tilt=np.array(rows["tilt"]),
                   yaw=np.unwrap(np.array(rows["yaw"])), feet=np.array(rows["feet"]),
                   contact=np.array(rows["contact"]), fell_at=fell_at,
                   extra={"payload": payload, "friction": friction, "torque_scale": torque_scale,
                          "qpos": np.array(rows["qpos"])})
    finally:
        model.body_mass[trunk] = mass0
        model.geom_friction[:] = friction0
        model.actuator_forcerange[:] = force0


def playback(q_ref, root_velocity, fps):
    """The animation side: the root moves as planned, the joints take the reference, no forces.

    root_velocity (T, 3) = vx, vy (m/s) in the trunk frame and wz (rad/s).
    Returns trunk (T, 3) with x, y, yaw, and feet (T, 4, 3) in the world. The trunk height is constant.
    """
    q_ref = np.asarray(q_ref, dtype=float)
    root_velocity = np.asarray(root_velocity, dtype=float)
    n = len(q_ref)
    pose = np.zeros((n, 3))
    for k in range(1, n):
        vx, vy, wz = root_velocity[k - 1]
        yaw = pose[k - 1, 2]
        pose[k, 0] = pose[k - 1, 0] + (vx * np.cos(yaw) - vy * np.sin(yaw)) / fps
        pose[k, 1] = pose[k - 1, 1] + (vx * np.sin(yaw) + vy * np.cos(yaw)) / fps
        pose[k, 2] = yaw + wz / fps
    local = robot.feet_in_trunk(q_ref)
    c, s = np.cos(pose[:, 2])[:, None], np.sin(pose[:, 2])[:, None]
    feet = np.stack([pose[:, None, 0] + c * local[..., 0] - s * local[..., 1],
                     pose[:, None, 1] + s * local[..., 0] + c * local[..., 1],
                     local[..., 2]], axis=-1)
    return pose, feet


def foot_skate(feet, contact, fps):
    """Mean horizontal speed of the feet that are on the ground, m/s. 0 means no foot slides."""
    speed = np.linalg.norm(np.diff(feet[..., :2], axis=0), axis=-1) * fps
    on = np.asarray(contact[1:], dtype=bool) & np.asarray(contact[:-1], dtype=bool)
    return float(speed[on].mean()) if on.any() else 0.0


def metrics(log, command):
    """The numbers of one tracked run. command = (vx, vy, wz) that the reference was made for."""
    vx, _, wz = command
    upto = len(log.t) if log.fell_at is None else max(int(log.fell_at / log.dt), 2)
    time = upto * log.dt
    c, s = np.cos(log.yaw[:upto]), np.sin(log.yaw[:upto])
    step = np.diff(log.trunk[:upto, :2], axis=0)
    forward = float(np.sum(step[:, 0] * c[:-1] + step[:, 1] * s[:-1]))  # path length along the heading
    limit = robot.TORQUE_LIMIT * log.extra.get("torque_scale", 1.0)
    return {
        "fell": log.fell_at is not None,
        "fell_at_s": log.fell_at,
        "time_s": float(time),
        "forward_m": forward,
        "forward_speed_mps": forward / time,
        "speed_ratio": forward / (vx * time) if abs(vx) > 1e-9 else None,
        "yaw_rate_rps": float(log.yaw[upto - 1] / time),
        "yaw_ratio": float(log.yaw[upto - 1] / (wz * time)) if abs(wz) > 1e-9 else None,
        "side_drift_m": float(abs(log.trunk[upto - 1, 1])) if abs(wz) < 1e-9 else None,
        "foot_skate_mps": foot_skate(log.feet[:upto], log.contact[:upto], 1.0 / log.dt),
        "tilt_max_deg": float(np.degrees(log.tilt[:upto].max())),
        "height_mean_m": float(log.trunk[:upto, 2].mean()),
        "tracking_rms_rad": float(np.sqrt(np.mean((log.q[:upto] - log.q_ref[:upto]) ** 2))),
        "torque_at_limit_share": float(np.mean(np.abs(log.torque[:upto]) > 0.98 * limit)),
        "torque_rms_nm": float(np.sqrt(np.mean(log.torque[:upto] ** 2))),
    }
