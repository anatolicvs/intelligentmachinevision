"""Stage 5: grounding. Play the retargeted motion on the robot in physics and see if the box does the same thing.

A retargeted motion puts the robot points where the human points were. It does not say if the robot holds the
box. Physics decides. Upstream trains a policy with reinforcement learning. The policy adds a small correction,
a residual, to the retargeted motion. Three tools of that training are here in small:

    the virtual object controller (VOC)   an invisible helper that pulls the box along its reference path
    the contact wrench reward             compares what the robot contacts can do with what the human contacts did
    the curriculum                        takes the helper away step by step

No policy is trained here. The correction is one number or one small vector, and a sweep shows what each reward
says about each correction.
"""

from __future__ import annotations

import numpy as np

from . import scene, wrench
from .demo import CONTROL_DT, SUBSTEPS, box_contacts
from .geometry import keypoint_error, quat_to_mat, rotation_angle, rotation_vector

# Gains of the helper. The linear gains and the limits are the defaults of upstream for a rigid object
# (mdp/actions/actions_cfg.py:97-112). Upstream has 10 and 0.1 for the angular gains. The box of the lesson has
# 150 g and a simulation step of 2 ms: with those two numbers the damper term overshoots (0.1 * 0.002 s / inertia
# is above 2) and the box starts to shake. So the angular gains are 10 and 5 times smaller here.
VOC_GAINS = {"k_lin": 50.0, "d_lin": 10.0, "k_ang": 1.0, "d_ang": 0.02, "max_force": 60.0, "max_torque": 60.0}
# Steps of the helper strength in the released curriculum (configs/curriculum/tracking_250m_mixed_reset.yaml).
VOC_SCHEDULE = (1.0, 0.75, 0.5, 0.25, 0.1, 0.05, 0.025, 0.01, 0.0)
# Weights of the reward terms in that curriculum file and in configs/objective/tracking.yaml.
WEIGHTS = {"object": 20.0, "cws": 10.0, "missed": -1.0, "unintended": -10.0, "action": -0.002}
OBJECT_VAR = 0.1  # configs/objective/tracking.yaml: object_keypoints.var
# The rule of the report for one rollout (section 4.1): it fails when the object is more than 15 cm or 40 degrees
# away from the reference. A task counts as solved when more than 70 % of the clip passes before that.
FAIL_POSITION, FAIL_ROTATION_DEG, SOLVED_RATIO = 0.15, 40.0, 0.7
PAD_SLOTS = 8  # contact slots for each pad


class RobotSim:
    def __init__(self):
        import mujoco

        self._mj = mujoco
        self.model, self.data = scene.load(scene.robot_xml())
        name2id = lambda kind, name: mujoco.mj_name2id(self.model, kind, name)  # noqa: E731
        self.box_body = name2id(mujoco.mjtObj.mjOBJ_BODY, "box")
        self.box_geom = name2id(mujoco.mjtObj.mjOBJ_GEOM, "box")
        self.pad_geoms = {name2id(mujoco.mjtObj.mjOBJ_GEOM, n): i for i, n in enumerate(("pad_l", "pad_r"))}
        joint_ids = [name2id(mujoco.mjtObj.mjOBJ_JOINT, j) for j in scene.GRIPPER_JOINTS]
        self.qpos_index = self.model.jnt_qposadr[joint_ids]
        self.box_mass = float(self.model.body_mass[self.box_body])

    def _voc_wrench(self, pos_ref, rot_ref, scale: float) -> np.ndarray:
        """Force and torque of the helper on the box, in the world frame: a spring and a damper to the reference,
        plus the weight of the box, all times the scale, then clipped (virtual_rigid_object_control.py:56-72)."""
        d, g = self.data, VOC_GAINS
        rot = quat_to_mat(d.qpos[3:7])  # the state after the last step, not the pose of the last kinematics call
        velocity, spin = d.qvel[:3], rot @ d.qvel[3:6]  # a free joint stores the spin in the frame of the body
        force = g["k_lin"] * (pos_ref - d.qpos[:3]) - g["d_lin"] * velocity
        force[2] += 9.81 * self.box_mass
        torque = g["k_ang"] * rotation_vector(rot_ref @ rot.T) - g["d_ang"] * spin
        return np.concatenate((np.clip(scale * force, -g["max_force"], g["max_force"]),
                               np.clip(scale * torque, -g["max_torque"], g["max_torque"])))

    def rollout(self, q_ref, box_pos_ref, box_rot_ref, demo_prints=None, directions=None, residual=None,
                voc_scale: float = 0.0, friction: float = wrench.FRICTION) -> dict:
        """Play one clip. q_ref: (T, 6) joint targets. residual: (6,) or (T, 6), added to the targets.

        demo_prints: (T, K) fingerprints of the demonstration for the contact rewards. Returns the path of the
        box, the errors against the reference and the reward terms of each step.
        """
        mj, m, d = self._mj, self.model, self.data
        steps = len(q_ref)
        residual = np.zeros(6) if residual is None else np.asarray(residual, dtype=float)
        command = np.clip(q_ref + residual, scene.GRIPPER_LOWER, scene.GRIPPER_UPPER)
        mj.mj_resetData(m, d)
        d.qpos[:3] = box_pos_ref[0]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[self.qpos_index] = command[0]
        d.ctrl[:] = command[0]
        mj.mj_forward(m, d)
        out = {k: [] for k in ("box_pos", "box_rot", "pos_error", "rot_error_deg", "keypoint_error", "cws", "missed",
                               "unintended", "force_closure", "contacts", "normal_force", "helper_force", "contact_points",
                               "contact_normals", "gripper_q", "box_quat")}
        for k in range(steps):
            if k > 0:
                d.ctrl[:] = command[k]
                for _ in range(SUBSTEPS):
                    d.xfrc_applied[self.box_body] = self._voc_wrench(box_pos_ref[k], box_rot_ref[k], voc_scale)
                    mj.mj_step(m, d)
            pos, rot = d.xpos[self.box_body].copy(), d.xmat[self.box_body].reshape(3, 3).copy()
            points, normals, forces = box_contacts(m, d, self.pad_geoms, self.box_geom, pos, rot, PAD_SLOTS)
            out["box_pos"].append(pos)
            out["contact_points"].append(points)
            out["contact_normals"].append(normals)
            out["gripper_q"].append(d.qpos[self.qpos_index].copy())
            out["box_quat"].append(d.xquat[self.box_body].copy())
            out["box_rot"].append(rot)
            out["pos_error"].append(np.linalg.norm(pos - box_pos_ref[k]))
            out["rot_error_deg"].append(np.degrees(rotation_angle(rot, box_rot_ref[k])))
            out["keypoint_error"].append(keypoint_error(pos, rot, box_pos_ref[k], box_rot_ref[k]))
            out["contacts"].append(int((forces > 0).sum()))
            out["normal_force"].append(float(forces.sum()))
            out["helper_force"].append(float(np.linalg.norm(d.xfrc_applied[self.box_body][:3])))
            if demo_prints is not None:
                robot_print = wrench.support(directions, points, normals, scene.BOX_RADIUS, friction)
                out["cws"].append(wrench.cws_reward(demo_prints[k], robot_print))
                out["missed"].append(wrench.missed_contact(demo_prints[k], robot_print))
                out["unintended"].append(wrench.unintended_contact(demo_prints[k], robot_print))
                out["force_closure"].append(wrench.force_closure(demo_prints[k], robot_print))
        out = {k: np.array(v) for k, v in out.items() if len(v)}
        if demo_prints is not None:
            out["demo_contact"] = np.asarray(demo_prints).max(axis=1) > wrench.ACTIVE
        out["command"] = command
        out["residual"] = residual
        out["voc_scale"] = voc_scale
        return out


def summarize(rollout: dict) -> dict:
    """One line of numbers for a rollout: the success rule of the report, the errors and the mean reward terms."""
    steps = len(rollout["pos_error"])
    failed = (rollout["pos_error"] > FAIL_POSITION) | (rollout["rot_error_deg"] > FAIL_ROTATION_DEG)
    completion = float(np.argmax(failed) / steps) if failed.any() else 1.0
    object_reward = np.exp(-rollout["keypoint_error"] / OBJECT_VAR)  # the Laplacian kernel of upstream
    action_cost = float(np.sum(np.atleast_2d(rollout["residual"]) ** 2, axis=1).mean())
    summary = {
        "completion": completion,
        "solved": bool(completion > SOLVED_RATIO),
        "keypoint_error_cm": float(rollout["keypoint_error"].mean() * 100.0),
        "final_position_error_cm": float(rollout["pos_error"][-1] * 100.0),
        "max_rotation_error_deg": float(rollout["rot_error_deg"].max()),
        "object_reward": float(object_reward.mean()),
        "max_normal_force_n": float(rollout["normal_force"].max()),
        "mean_helper_force_n": float(rollout["helper_force"].mean()),
        "action_cost": action_cost,
        "voc_scale": float(rollout["voc_scale"]),
    }
    for key in ("cws", "missed", "unintended", "force_closure"):
        if key in rollout:
            summary[key] = float(rollout[key].mean())
    if "cws" in rollout and "demo_contact" in rollout and rollout["demo_contact"].any():
        summary["cws_in_contact"] = float(rollout["cws"][rollout["demo_contact"]].mean())
    summary["reward_object_only"] = WEIGHTS["object"] * summary["object_reward"] + WEIGHTS["action"] * action_cost
    if "cws" in rollout:
        summary["reward_with_contact"] = (summary["reward_object_only"] + WEIGHTS["cws"] * summary["cws"]
                                          + WEIGHTS["missed"] * summary["missed"]
                                          + WEIGHTS["unintended"] * summary["unintended"])
    return summary


def squeeze(amount: float) -> np.ndarray:
    """A residual that moves both pads toward the box by `amount` meters."""
    return np.array([0.0, 0.0, 0.0, 0.0, amount, amount])


def best_residual(candidates: list[dict], key: str) -> dict:
    """The candidate with the highest reward `key`. A tie goes to the candidate that comes first in the list."""
    best = max(c[key] for c in candidates)
    return next(c for c in candidates if c[key] >= best - 1e-9)
