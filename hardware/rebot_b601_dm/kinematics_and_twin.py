"""Kinematics, holding torque and workspace samples of the reBot-Arm B601-DM in MuJoCo."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
REBOT_ROOT = REPO_ROOT / "third_party" / "reBot-DevArm" / "Rebot_Arm_description" / "DM"
REBOT_B601_URDF = REBOT_ROOT / "urdf" / "ReBot_Arm_DM.urdf"
REBOT_B601_MJCF = REBOT_ROOT / "mjcf" / "rebotarm_b601_colored.xml"
SO101_MJCF = REPO_ROOT / "third_party" / "mujoco_menagerie" / "robotstudio_so101" / "so101.xml"


@dataclass(frozen=True)
class DamiaoActuatorSpec:
    joint_name: str
    role: str
    motor_model: str
    can_cmd_id: int
    can_fbk_id: int
    lower_rad: float
    upper_rad: float
    peak_torque_nm: float
    default_kp: float
    default_kd: float


B601_ACTUATOR_SPECS: tuple[DamiaoActuatorSpec, ...] = (
    DamiaoActuatorSpec("joint1", "shoulder_pan", "DM-J4340P-2EC", 0x01, 0x11, -2.80, 2.80, 27.0, 120.0, 4.0),
    DamiaoActuatorSpec("joint2", "shoulder_lift", "DM-J4340P-2EC", 0x02, 0x12, -3.14, 0.00, 27.0, 160.0, 5.5),
    DamiaoActuatorSpec("joint3", "elbow_flex", "DM-J4340P-2EC", 0x03, 0x13, -3.14, 0.00, 27.0, 140.0, 4.5),
    DamiaoActuatorSpec("joint4", "wrist_flex", "DM-J4310-2EC", 0x04, 0x14, -1.87, 1.57, 7.0, 45.0, 1.5),
    DamiaoActuatorSpec("joint5", "wrist_yaw", "DM-J4310-2EC", 0x05, 0x15, -1.57, 1.57, 7.0, 45.0, 1.5),
    DamiaoActuatorSpec("joint6", "wrist_roll", "DM-J4310-2EC", 0x06, 0x16, -3.14, 3.14, 7.0, 35.0, 1.0),
    DamiaoActuatorSpec("finger_left", "gripper", "DM-J4310-2EC", 0x07, 0x17, 0.00, 0.05, 8.0, 30.0, 1.0),
)

B601_HOME_Q = np.array([0.0, -1.55, -1.25, 1.15, 0.0, 0.0], dtype=np.float64)


def inspect_b601_urdf(urdf_path: Path = REBOT_B601_URDF) -> dict[str, Any]:
    """Read masses, joints, limits and mimic joints from ReBot_Arm_DM.urdf."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    links = []
    total_mass = 0.0
    for lk in root.findall("link"):
        mass_el = lk.find("./inertial/mass")
        m = float(mass_el.attrib["value"]) if mass_el is not None else 0.0
        total_mass += m
        links.append({"name": lk.attrib["name"], "mass_kg": round(m, 4)})

    joints = []
    for jt in root.findall("joint"):
        jtype = jt.attrib["type"]
        lim = jt.find("limit")
        mimic = jt.find("mimic")
        joints.append(
            {
                "name": jt.attrib["name"],
                "type": jtype,
                "lower": float(lim.attrib["lower"]) if lim is not None else None,
                "upper": float(lim.attrib["upper"]) if lim is not None else None,
                "effort": float(lim.attrib["effort"]) if lim is not None else None,
                "mimic": mimic.attrib["joint"] if mimic is not None else None,
            }
        )
    return {
        "robot_name": root.attrib.get("name", "ReBot_Arm_DM"),
        "total_mass_kg": round(total_mass, 4),
        "num_links": len(links),
        "arm_dof": sum(1 for j in joints if j["type"] == "revolute"),
        "gripper_joints": [j["name"] for j in joints if j["type"] == "prismatic"],
        "links": links,
        "joints": joints,
    }


class ReBotB601Twin:
    """MuJoCo model of the arm from the MJCF of the vendor. The scene also holds a floor, a table and objects."""

    ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
    MOVING_BODIES = ("link1", "link2", "link3", "link4", "link5", "link6", "end_link")

    def __init__(self, mjcf_path: Path = REBOT_B601_MJCF) -> None:
        self.mjcf_path = Path(mjcf_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.mjcf_path))
        self.data = mujoco.MjData(self.model)
        self.tcp_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.end_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "end_link")

        self.arm_qpos_idx = np.array(
            [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in self.ARM_JOINTS],
            dtype=np.int64,
        )
        self.arm_dof_idx = np.array(
            [self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in self.ARM_JOINTS],
            dtype=np.int64,
        )
        self.finger_left_qpos = int(
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_left")]
        )
        self.finger_right_qpos = int(
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_right")]
        )
        self.lower = np.array([s.lower_rad for s in B601_ACTUATOR_SPECS[:6]], dtype=np.float64)
        self.upper = np.array([s.upper_rad for s in B601_ACTUATOR_SPECS[:6]], dtype=np.float64)
        self.peak_torques = np.array([s.peak_torque_nm for s in B601_ACTUATOR_SPECS[:6]], dtype=np.float64)
        self.set_arm_configuration(B601_HOME_Q, gripper_open_m=0.04)

    def set_arm_configuration(self, q_arm: np.ndarray, gripper_open_m: float = 0.04) -> None:
        q = np.clip(np.asarray(q_arm, dtype=np.float64), self.lower, self.upper)
        g = float(np.clip(gripper_open_m, 0.0, 0.05))
        self.data.qpos[self.arm_qpos_idx] = q
        self.data.qpos[self.finger_left_qpos] = g
        self.data.qpos[self.finger_right_qpos] = -g
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def fk_tcp(self, q_arm: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return position (3,) and rotation (3, 3) of the `tcp` site in the world frame.

        The site lies 105 mm behind the fingertips, on the wrist side.
        """
        if q_arm is not None:
            self.set_arm_configuration(q_arm)
        pos = self.data.site_xpos[self.tcp_site_id].copy()
        rot = self.data.site_xmat[self.tcp_site_id].reshape(3, 3).copy()
        return pos, rot

    def link_chain_positions(self, q_arm: np.ndarray | None = None) -> np.ndarray:
        """Return 3D positions of base -> link1..6 -> end_link -> tcp, shape (9, 3)."""
        if q_arm is not None:
            self.set_arm_configuration(q_arm)
        pts = [self.data.xpos[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")].copy()]
        for bname in self.MOVING_BODIES:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
            pts.append(self.data.xpos[bid].copy())
        pts.append(self.data.site_xpos[self.tcp_site_id].copy())
        return np.stack(pts, axis=0)

    def collision_spheres_world(self, q_arm: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return sphere centers (16, 3) and radii (16,) in m for ESDF clearance queries.

        The spheres end at the `tcp` site, so they do not cover the fingers.
        """
        chain = self.link_chain_positions(q_arm)
        segments = [
            (chain[2], chain[3], 5, 0.045),  # upper arm
            (chain[3], chain[4], 5, 0.040),  # forearm
            (chain[4], chain[6], 3, 0.038),  # wrist
            (chain[6], chain[8], 3, 0.042),  # gripper body up to the tcp site
        ]
        centers, radii = [], []
        for p0, p1, n_pts, rad in segments:
            for alpha in np.linspace(0.15, 1.0, n_pts):
                centers.append((1.0 - alpha) * p0 + alpha * p1)
                radii.append(rad)
        return np.stack(centers, axis=0), np.asarray(radii, dtype=np.float64)

    def jacobian_6d(self, q_arm: np.ndarray | None = None) -> np.ndarray:
        """Return the 6x6 geometric Jacobian [J_pos; J_rot] of the `tcp` site for the 6 arm joints."""
        if q_arm is not None:
            self.set_arm_configuration(q_arm)
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.tcp_site_id)
        return np.vstack([jacp[:, self.arm_dof_idx], jacr[:, self.arm_dof_idx]])

    def manipulability(self, q_arm: np.ndarray | None = None) -> float:
        """Yoshikawa translational manipulability sqrt(det(J_v J_v^T))."""
        J = self.jacobian_6d(q_arm)[:3, :]
        det = float(np.linalg.det(J @ J.T))
        return float(np.sqrt(max(det, 0.0)))

    def gravity_and_payload_torque(self, q_arm: np.ndarray, payload_kg: float = 0.0) -> np.ndarray:
        """Return the static joint torque (6,) in N m against gravity and a payload weight at the `tcp` site.

        Contact forces, for example from the table, are not part of the result.
        """
        self.set_arm_configuration(q_arm)
        tau_grav = self.data.qfrc_bias[self.arm_dof_idx].copy()  # only gravity, because the joints are at rest
        if payload_kg > 0.0:
            J_pos = self.jacobian_6d()[:3, :]
            wrench_grav = np.array([0.0, 0.0, 9.81 * float(payload_kg)], dtype=np.float64)
            tau_grav = tau_grav + J_pos.T @ wrench_grav
        return tau_grav

    def solve_ik_6d(
        self,
        target_pos: np.ndarray,
        target_approach_dir: np.ndarray | None = None,
        q_init: np.ndarray | None = None,
        damping: float = 0.04,
        max_iters: int = 120,
        pos_tol: float = 2e-3,
    ) -> tuple[np.ndarray, float, bool]:
        """Damped least-squares IK for the `tcp` position and an optional approach direction.

        Returns joint angles, position error in m and a success flag. The flag is also true for an error of up to
        5 mm; the direction is not checked then.
        """
        q = (B601_HOME_Q if q_init is None else np.asarray(q_init, dtype=np.float64)).copy()
        q = np.clip(q, self.lower, self.upper)
        target_pos = np.asarray(target_pos, dtype=np.float64)
        des_dir = None
        if target_approach_dir is not None:
            des_dir = np.asarray(target_approach_dir, dtype=np.float64)
            des_dir = des_dir / (np.linalg.norm(des_dir) + 1e-12)

        seeds = [q]
        if q_init is None:
            seeds.append(np.array([np.arctan2(target_pos[1], max(target_pos[0], 0.05)), -1.65, -1.15, 1.20, 0.0, 0.0]))
        else:
            seeds.append(np.array([np.arctan2(target_pos[1], max(target_pos[0], 0.05)), -1.60, -1.20, 1.15, 0.0, 0.0]))

        best_q = q.copy()
        best_err = float("inf")
        for seed_q in seeds:
            q_curr = np.clip(seed_q.copy(), self.lower, self.upper)
            for _ in range(max_iters):
                pos, rot = self.fk_tcp(q_curr)
                err_p = target_pos - pos
                pos_err = float(np.linalg.norm(err_p))
                J_full = self.jacobian_6d()
                if des_dir is None:
                    if pos_err <= pos_tol:
                        return q_curr, pos_err, True
                    J = J_full[:3, :]
                    err = err_p
                else:
                    # The x axis of the `tcp` frame points from the wrist to the fingertips.
                    cur_dir = rot[:, 0]
                    err_r = np.cross(cur_dir, des_dir)
                    ang_err = float(np.linalg.norm(err_r))
                    if pos_err <= pos_tol and ang_err <= 0.06:
                        return q_curr, pos_err, True
                    J = np.vstack([J_full[:3, :], 0.28 * J_full[3:, :]])
                    err = np.concatenate([err_p, 0.28 * err_r])

                JJt = J @ J.T + (damping**2) * np.eye(J.shape[0])
                dq = J.T @ np.linalg.solve(JJt, err)
                dq = np.clip(dq, -0.18, 0.18)
                q_curr = np.clip(q_curr + dq, self.lower, self.upper)

            pos, _ = self.fk_tcp(q_curr)
            final_err = float(np.linalg.norm(target_pos - pos))
            if final_err < best_err:
                best_err = final_err
                best_q = q_curr.copy()
            if best_err <= pos_tol:
                break

        return best_q, best_err, best_err <= 5e-3

    def sample_workspace(self, n_samples: int = 1200, seed: int = 42) -> dict[str, np.ndarray | float]:
        """Sample joint angles uniformly; return `tcp` positions, manipulability and reach in m."""
        rng = np.random.default_rng(seed)
        qs = rng.uniform(self.lower, self.upper, size=(n_samples, 6))
        positions = np.zeros((n_samples, 3), dtype=np.float64)
        manips = np.zeros(n_samples, dtype=np.float64)
        for i in range(n_samples):
            pos, _ = self.fk_tcp(qs[i])
            positions[i] = pos
            manips[i] = self.manipulability()
        shoulder_origin = np.array([0.0, 0.0, 0.14], dtype=np.float64)
        radii_from_base = np.linalg.norm(positions, axis=1)
        radii_from_shoulder = np.linalg.norm(positions - shoulder_origin, axis=1)
        return {
            "positions": positions,
            "manipulability": manips,
            "max_reach_from_base_m": float(np.max(radii_from_base)),
            "max_reach_from_shoulder_m": float(np.max(radii_from_shoulder)),
            "mean_manipulability": float(np.mean(manips)),
        }


def sample_so101_workspace(n_samples: int = 800, seed: int = 42) -> np.ndarray:
    """Return positions (n_samples, 3) of the SO-101 `gripper` body for random joint angles.

    Without the model file, the points are random in a fixed region and describe no robot.
    """
    if not SO101_MJCF.exists():
        rng = np.random.default_rng(seed)
        r = rng.uniform(0.10, 0.34, size=n_samples)
        th = rng.uniform(-1.5, 1.5, size=n_samples)
        z = rng.uniform(0.02, 0.32, size=n_samples)
        return np.stack([r * np.cos(th), r * np.sin(th), z], axis=1)

    m = mujoco.MjModel.from_xml_path(str(SO101_MJCF))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    low = m.jnt_range[:5, 0]
    high = m.jnt_range[:5, 1]
    pts = np.zeros((n_samples, 3), dtype=np.float64)
    grip_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    for i in range(n_samples):
        d.qpos[:5] = rng.uniform(low, high)
        mujoco.mj_forward(m, d)
        pts[i] = d.xpos[grip_id].copy()
    return pts
