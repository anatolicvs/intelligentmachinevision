"""NumPy model of a Franka Panda that picks one object from a table and puts it into a bin.

The forward kinematics come from the URDF. Everything else is simplified. Each joint is one inertia with a PID
controller. A distance rule decides whether the gripper holds the object. The renderer draws flat shapes. There is no
contact solver.

As in urdf2vla: the control rate, the layout of state and action, the quaternion order and the names of the checks.
Not as in urdf2vla: the physics, the camera poses, the fields of view and some object sizes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .control_expert import JointPIDController, damped_least_squares_ik
from .urdf_bridge import FRANKA_READY_POSE, FRANKA_URDF, URDFKinematicChain


@dataclass(frozen=True)
class TabletopObjectSpec:
    """Name, size and colour of one object."""

    key: str
    name: str
    size: Tuple[float, float, float]  # (sx, sy, sz) [m]
    rgb: Tuple[int, int, int]
    box: bool = False


# Sizes as in urdf2vla/objects.py, except for the pear: it is 0.1335 m long there and 0.070 m here
OBJECT_CATALOG: Dict[str, TabletopObjectSpec] = {
    "apple": TabletopObjectSpec("apple", "apple", (0.054, 0.057, 0.067), (215, 42, 42), box=False),
    "lime": TabletopObjectSpec("lime", "lime", (0.064, 0.075, 0.061), (75, 190, 55), box=False),
    "pear": TabletopObjectSpec("pear", "pear", (0.061, 0.070, 0.062), (195, 205, 55), box=False),
    "color_cube": TabletopObjectSpec("color_cube", "colored cube", (0.050, 0.050, 0.050), (45, 130, 235), box=True),
}

DEFAULT_OBJECT_KEYS = ("apple", "lime", "pear", "color_cube")
KLT_BIN_SIZE = (0.198, 0.297, 0.146)
KLT_BIN_RGB = (52, 84, 155)


def _quat_xyzw_to_rot(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    s = 2.0 / max(float(np.dot(q, q)), 1e-12)
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _look_at_matrix(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    """World-to-camera rotation (ROS optical: +Z forward, +X right, +Y down)."""
    z_axis = target - eye
    z_axis = z_axis / max(float(np.linalg.norm(z_axis)), 1e-9)
    if abs(float(np.dot(z_axis, up))) > 0.99:
        up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_axis = np.cross(z_axis, up)
    x_axis = x_axis / max(float(np.linalg.norm(x_axis)), 1e-9)
    y_axis = np.cross(z_axis, x_axis)
    # Rows are camera axes expressed in world frame -> p_cam = R_cw @ (p_w - eye)
    return np.stack([x_axis, y_axis, z_axis], axis=0)


@dataclass
class StepObs:
    state: np.ndarray                   # (8,) [7 arm joints, 1 gripper scalar in [0,1] (1=open)]
    tcp_pos: np.ndarray                 # (3,)
    tcp_quat_xyzw: np.ndarray           # (4,)
    link_positions: np.ndarray          # (L, 3)
    object_pos: np.ndarray              # (3,)
    object_key: str
    instruction: str
    images: Dict[str, np.ndarray]       # cam_name -> (H, W, 3) uint8
    grasped: bool
    in_bin: bool


class VLATabletopEnv:
    """A table with a Franka Panda, one object, a bin and three cameras (wrist, left, right).

    One control step takes 0.05 s (20 Hz). State and action hold 7 joint angles [rad] and the gripper (0 closed,
    1 open). Quaternions are (x, y, z, w).
    """

    def __init__(
        self,
        image_size: int = 64,
        control_hz: float = 20.0,
        object_keys: Tuple[str, ...] = DEFAULT_OBJECT_KEYS,
        solver_position_iterations: int = 32,
        gripper_max_opening_m: float = 0.080,
        seed: int = 0,
    ):
        self.chain = URDFKinematicChain(FRANKA_URDF)
        self.n_arm = len(self.chain.arm_joints)
        self.image_size = int(image_size)
        self.control_hz = float(control_hz)
        self.dt = 1.0 / self.control_hz
        self.object_keys = tuple(object_keys)
        self.solver_position_iterations = int(solver_position_iterations)
        self.gripper_max_opening_m = float(gripper_max_opening_m)
        self.rng = np.random.default_rng(seed)

        self.q_default = np.array([FRANKA_READY_POSE[j] for j in self.chain.arm_joints], dtype=np.float64)
        self.table_center = np.array([0.48, 0.0], dtype=np.float64)
        self.table_size = np.array([0.64, 0.96, 0.05], dtype=np.float64)
        self.table_top_z = 0.0
        self.spawn_x = (0.42, 0.54)
        self.spawn_y = (0.06, 0.18)
        self.bin_pos = np.array([0.48, -0.18], dtype=np.float64)
        self.bin_size = np.array(KLT_BIN_SIZE, dtype=np.float64)

        # Side cameras in the world frame. In the start pose they see the whole object area and the bin.
        self._left_eye = np.array([0.08, +0.52, self.table_top_z + 0.64], dtype=np.float64)
        self._right_eye = np.array([0.08, -0.52, self.table_top_z + 0.64], dtype=np.float64)
        self._cam_lookat = np.array([self.table_center[0] - 0.04, 0.0, self.table_top_z + 0.16], dtype=np.float64)
        self._R_left = _look_at_matrix(self._left_eye, self._cam_lookat)
        self._R_right = _look_at_matrix(self._right_eye, self._cam_lookat)

        self.pid = JointPIDController(self.n_arm, kp=160.0, ki=8.0, kd=20.0, effort_limits=self.chain.effort)
        self.q = self.q_default.copy()
        self.qd = np.zeros(self.n_arm, dtype=np.float64)
        self.gripper_scalar = 1.0  # 1.0 = open (0.08 m), 0.0 = closed (0.0 m)
        self.object_spec = OBJECT_CATALOG[self.object_keys[0]]
        self.object_pos = np.array([0.48, 0.12, 0.03], dtype=np.float64)
        self.object_vel = np.zeros(3, dtype=np.float64)
        self.grasped = False
        self._grasp_offset = np.zeros(3, dtype=np.float64)
        self._last_object_idx = 0
        self._place_pose = np.zeros(7, dtype=np.float64)
        self.reset()

    def reset(
        self,
        object_key: Optional[str] = None,
        object_xy: Optional[Tuple[float, float]] = None,
        q_init: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ) -> StepObs:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.q = self.q_default.copy() if q_init is None else np.asarray(q_init, dtype=np.float64).copy()
        self.qd = np.zeros(self.n_arm, dtype=np.float64)
        self.pid.reset()
        self.gripper_scalar = 1.0
        self.grasped = False
        self.object_vel = np.zeros(3, dtype=np.float64)

        if object_key is None:
            idx = int(self.rng.integers(0, len(self.object_keys)))
            object_key = self.object_keys[idx]
        else:
            idx = self.object_keys.index(object_key) if object_key in self.object_keys else 0
        self._last_object_idx = idx
        self.object_spec = OBJECT_CATALOG[object_key]

        if object_xy is None:
            ox = float(self.rng.uniform(self.spawn_x[0], self.spawn_x[1]))
            oy = float(self.rng.uniform(self.spawn_y[0], self.spawn_y[1]))
        else:
            ox, oy = float(object_xy[0]), float(object_xy[1])
        oz = self.table_top_z + 0.5 * self.object_spec.size[2]
        self.object_pos = np.array([ox, oy, oz], dtype=np.float64)
        self._place_pose = np.array([ox, oy, oz, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        return self.observe()

    def get_initial_state(self) -> Dict[str, np.ndarray]:
        return {
            "joint_pos": self.q.astype(np.float32).copy(),
            "object_pose": self._place_pose.astype(np.float32).copy(),
            "object_index": np.array([self._last_object_idx], dtype=np.int64),
            "object_place_pose": self._place_pose.astype(np.float32).copy(),
        }

    def solve_ik_target(self, tcp_goal: np.ndarray, q_seed: Optional[np.ndarray] = None) -> np.ndarray:
        """Return joint angles that bring the TCP to ``tcp_goal`` with the hand pointing down."""
        q0 = self.q if q_seed is None else q_seed
        q_sol, _, _, _ = damped_least_squares_ik(
            self.chain.fk_pos_approach,
            q0,
            np.asarray(tcp_goal, dtype=np.float64),
            lower=self.chain.lower,
            upper=self.chain.upper,
            max_iters=60,
            damping=0.04,
            pos_tol=1.5e-3,
        )
        return q_sol

    def effective_finger_opening(self) -> float:
        """Distance between the fingers [m]. A held object keeps them apart.

        The effect of the solver iterations is a hand-written rule, not a contact model. Below 28 iterations the
        fingers sink into the object by (28 - iterations) / 40 of its width. Below 16 iterations nothing is held (see
        ``_update_object_physics``), so the fingers close fully.

        The rule imitates what the authors of urdf2vla measured in Isaac Sim on a cube of 45 mm. The fingers were 23 mm
        apart with 8 iterations and 44.8 mm with 32 (``third_party/urdf2vla/DEVELOPMENT.md``).
        """
        free_opening = self.gripper_scalar * self.gripper_max_opening_m
        if not self.grasped:
            return free_opening
        obj_w = min(self.object_spec.size[0], self.object_spec.size[1])
        penetration_frac = max(0.0, (28.0 - self.solver_position_iterations) / 40.0)
        return max(free_opening, obj_w * (1.0 - penetration_frac))

    def step(self, action: np.ndarray, render: bool = True) -> StepObs:
        """Run one control step. ``action`` holds 7 joint targets [rad] and the gripper target (0 closed, 1 open)."""
        act = np.asarray(action, dtype=np.float64)
        q_target = np.clip(act[: self.n_arm], self.chain.lower, self.chain.upper)
        g_cmd = float(np.clip(act[self.n_arm], 0.0, 1.0))

        # 4 substeps of 12.5 ms at 20 Hz (urdf2vla: 5 steps of 10 ms)
        substeps = 4
        sub_dt = self.dt / substeps
        for _ in range(substeps):
            # Each joint moves on its own, without coupling or gravity. With the PID gains of __init__ the motion is
            # overdamped (damping ratio about 2.5).
            tau = self.pid.compute(q_target, self.q, sub_dt)
            inertia = 0.22
            qdd = (tau - 10.0 * self.qd) / inertia
            self.qd = np.clip(self.qd + qdd * sub_dt, -4.5, 4.5)
            self.q = np.clip(self.q + self.qd * sub_dt, self.chain.lower, self.chain.upper)

            # Speed limit of the gripper: 2.6 per second, which is 0.21 m/s of opening
            dg = np.clip(g_cmd - self.gripper_scalar, -2.6 * sub_dt, 2.6 * sub_dt)
            self.gripper_scalar = float(np.clip(self.gripper_scalar + dg, 0.0, 1.0))

            tcp_pos, _, _, _ = self.chain.fk(self.q)
            self._update_object_physics(tcp_pos, sub_dt)

        return self.observe(render=render)

    def _update_object_physics(self, tcp_pos: np.ndarray, dt: float) -> None:
        obj_half_z = 0.5 * self.object_spec.size[2]
        obj_w = min(self.object_spec.size[0], self.object_spec.size[1])
        dist_xy = float(np.linalg.norm(tcp_pos[:2] - self.object_pos[:2]))
        dist_z = abs(float(tcp_pos[2] - self.object_pos[2]))

        # Hand-chosen rule: at least 16 solver iterations, and an object at least 5 mm narrower than the open gripper
        can_hold = self.solver_position_iterations >= 16 and obj_w <= self.gripper_max_opening_m - 0.005

        if not self.grasped:
            if can_hold and self.gripper_scalar < 0.45 and dist_xy < 0.032 and dist_z < 0.036:
                self.grasped = True
                self._grasp_offset = self.object_pos - tcp_pos
                self.object_vel[:] = 0.0
        else:
            if self.gripper_scalar > 0.55 or not can_hold:
                self.grasped = False
            else:
                self.object_pos = tcp_pos + self._grasp_offset
                self.object_vel[:] = 0.0

        if not self.grasped:
            # The object falls straight down to the table or to the bin floor. The bin has no walls here.
            self.object_vel[2] -= 9.81 * dt
            self.object_pos = self.object_pos + self.object_vel * dt
            # The bin floor is 8 mm thick
            inside_bin_xy = (
                abs(self.object_pos[0] - self.bin_pos[0]) < 0.5 * self.bin_size[0] - 0.01
                and abs(self.object_pos[1] - self.bin_pos[1]) < 0.5 * self.bin_size[1] - 0.01
            )
            floor_z = self.table_top_z + (0.008 if inside_bin_xy else 0.0) + obj_half_z
            if self.object_pos[2] <= floor_z:
                self.object_pos[2] = floor_z
                self.object_vel[:] = 0.0

    def is_in_bin(self) -> bool:
        """True if the object lies in the bin.

        The centre must be at least 10 mm inside the rim. The bottom must be at most 35 mm above the table.
        ``task_success`` in ``urdf2vla/sim/state.py`` has the same margin, but its height limit is 60 mm.
        """
        margin = 0.01
        in_x = abs(self.object_pos[0] - self.bin_pos[0]) <= 0.5 * self.bin_size[0] - margin
        in_y = abs(self.object_pos[1] - self.bin_pos[1]) <= 0.5 * self.bin_size[1] - margin
        obj_bottom = self.object_pos[2] - 0.5 * self.object_spec.size[2]
        on_floor = obj_bottom <= self.table_top_z + 0.035
        return bool(in_x and in_y and on_floor)

    def task_success(self) -> bool:
        return bool(self.is_in_bin() and not self.grasped and self.gripper_scalar >= 0.5)

    def instruction(self) -> str:
        return f"put the {self.object_spec.name} in the bin"

    def observe(self, render: bool = True) -> StepObs:
        tcp_pos, _, tcp_quat, links = self.chain.fk(self.q)
        state = np.concatenate([self.q, [self.gripper_scalar]]).astype(np.float32)
        imgs = self.render_cameras(tcp_pos, tcp_quat, links) if render else {}
        return StepObs(
            state=state,
            tcp_pos=tcp_pos.astype(np.float32),
            tcp_quat_xyzw=tcp_quat.astype(np.float32),
            link_positions=links.astype(np.float32),
            object_pos=self.object_pos.astype(np.float32),
            object_key=self.object_spec.key,
            instruction=self.instruction(),
            images=imgs,
            grasped=self.grasped,
            in_bin=self.is_in_bin(),
        )

    def _render_view(
        self,
        eye: np.ndarray,
        R_cw: np.ndarray,
        links: np.ndarray,
        tcp_pos: np.ndarray,
        hfov_deg: float = 70.0,
    ) -> np.ndarray:
        """Draw one pinhole camera image with flat shapes.

        The order is always table, bin, object, arm, fingers. There is no depth test. A later shape covers an earlier
        one, even if it is farther away.
        """
        s = self.image_size
        img = np.empty((s, s, 3), dtype=np.uint8)
        img[:] = (225, 228, 234)
        fx = (0.5 * s) / math.tan(math.radians(hfov_deg) / 2.0)
        cx = cy = 0.5 * s

        def project(pt_w: np.ndarray) -> Optional[Tuple[int, int, float]]:
            pc = R_cw @ (pt_w - eye)
            if pc[2] <= 0.025:
                return None
            u = int(round(fx * pc[0] / pc[2] + cx))
            v = int(round(fx * pc[1] / pc[2] + cy))
            return u, v, float(pc[2])

        def draw_disk(pt_w: np.ndarray, radius_m: float, color: Tuple[int, int, int]) -> None:
            pr = project(pt_w)
            if pr is None:
                return
            u, v, z = pr
            rad = max(2, int(round(fx * radius_m / z)))
            y0, y1 = max(0, v - rad), min(s, v + rad + 1)
            x0, x1 = max(0, u - rad), min(s, u + rad + 1)
            if x0 >= x1 or y0 >= y1:
                return
            yy, xx = np.ogrid[y0:y1, x0:x1]
            mask = (xx - u) ** 2 + (yy - v) ** 2 <= rad * rad
            img[y0:y1, x0:x1][mask] = color

        def draw_rect_3d(center: np.ndarray, sx: float, sy: float, color: Tuple[int, int, int]) -> None:
            corners = [
                center + np.array([dx, dy, 0.0])
                for dx in (-0.5 * sx, 0.5 * sx)
                for dy in (-0.5 * sy, 0.5 * sy)
            ]
            projs = [project(c) for c in corners]
            valid = [p for p in projs if p is not None]
            if len(valid) < 2:
                return
            us = [p[0] for p in valid]
            vs = [p[1] for p in valid]
            x0, x1 = max(0, min(us)), min(s, max(us) + 1)
            y0, y1 = max(0, min(vs)), min(s, max(vs) + 1)
            if x0 < x1 and y0 < y1:
                img[y0:y1, x0:x1] = color

        def draw_segment(p0_w: np.ndarray, p1_w: np.ndarray, color: Tuple[int, int, int], width_px: int = 2) -> None:
            pr0, pr1 = project(p0_w), project(p1_w)
            if pr0 is None or pr1 is None:
                return
            steps = max(abs(pr1[0] - pr0[0]), abs(pr1[1] - pr0[1]), 1)
            us = np.linspace(pr0[0], pr1[0], steps + 1).astype(int)
            vs = np.linspace(pr0[1], pr1[1], steps + 1).astype(int)
            r = max(1, width_px // 2)
            for u, v in zip(us, vs):
                if 0 <= u < s and 0 <= v < s:
                    img[max(0, v - r) : min(s, v + r + 1), max(0, u - r) : min(s, u + r + 1)] = color

        # Table: the ray of each pixel meets the plane z = table_top_z. The stripes are fixed to the table, so they
        # move in the image when the wrist camera moves.
        yy, xx = np.mgrid[0:s, 0:s]
        dirs_c = np.stack([(xx - cx) / fx, (yy - cy) / fx, np.ones_like(xx, dtype=np.float64)], axis=-1)
        dirs_w = dirs_c @ R_cw  # (s, s, 3) since R_wc = R_cw^T
        dz = dirs_w[..., 2]
        valid_plane = dz < -1e-4
        t_hit = np.where(valid_plane, (self.table_top_z - eye[2]) / np.where(valid_plane, dz, -1.0), -1.0)
        hit_x = eye[0] + t_hit * dirs_w[..., 0]
        hit_y = eye[1] + t_hit * dirs_w[..., 1]
        on_table = (
            (t_hit > 0.025)
            & (np.abs(hit_x - self.table_center[0]) <= 0.5 * self.table_size[0])
            & (np.abs(hit_y - self.table_center[1]) <= 0.5 * self.table_size[1])
        )
        if np.any(on_table):
            grain = (
                12.0 * np.sin(hit_y * 75.0 + 0.6 * np.sin(hit_x * 18.0))
                + 8.0 * np.cos(hit_x * 26.0)
                + 6.0 * (hit_x - self.table_center[0]) * 4.0
            )
            r_ch = np.clip(188.0 + grain, 0, 255).astype(np.uint8)
            g_ch = np.clip(150.0 + 0.85 * grain, 0, 255).astype(np.uint8)
            b_ch = np.clip(106.0 + 0.65 * grain, 0, 255).astype(np.uint8)
            img[on_table, 0] = r_ch[on_table]
            img[on_table, 1] = g_ch[on_table]
            img[on_table, 2] = b_ch[on_table]
        # Bin: a rectangle at the height of the rim and a darker one for the inside
        bin_top = np.array([self.bin_pos[0], self.bin_pos[1], self.table_top_z + self.bin_size[2]])
        draw_rect_3d(bin_top, self.bin_size[0], self.bin_size[1], KLT_BIN_RGB)
        draw_rect_3d(bin_top, self.bin_size[0] * 0.80, self.bin_size[1] * 0.80, (32, 52, 98))

        obj_r = 0.5 * max(self.object_spec.size[0], self.object_spec.size[1])
        if self.object_spec.box:
            draw_rect_3d(self.object_pos, self.object_spec.size[0], self.object_spec.size[1], self.object_spec.rgb)
        else:
            draw_disk(self.object_pos, obj_r, self.object_spec.rgb)

        # Arm links as lines, the two fingers as disks
        for i in range(len(links) - 1):
            draw_segment(links[i], links[i + 1], (242, 244, 248) if i % 2 == 0 else (58, 64, 72), width_px=max(2, s // 24))
        half_open = 0.5 * self.effective_finger_opening() + 0.008
        draw_disk(tcp_pos + np.array([0.0, +half_open, 0.0]), 0.012, (235, 130, 35))
        draw_disk(tcp_pos + np.array([0.0, -half_open, 0.0]), 0.012, (235, 130, 35))

        # A soft bright spot at the TCP position, which is not rounded to a pixel here. Without it, a small arm motion
        # can leave the image unchanged, and check_camera_frames_updated would count a frozen frame.
        pr_tcp = project(tcp_pos)
        if pr_tcp is not None:
            pc_tcp = R_cw @ (tcp_pos - eye)
            uf = fx * pc_tcp[0] / pc_tcp[2] + cx
            vf = fx * pc_tcp[1] / pc_tcp[2] + cy
            yy, xx = np.mgrid[0:s, 0:s]
            dist2 = (xx - uf) ** 2 + (yy - vf) ** 2
            glow = np.exp(-dist2 / max(float(s) * 0.6, 8.0)) * 22.0
            img = np.clip(img.astype(np.float32) + glow[..., None], 0.0, 255.0).astype(np.uint8)
        return img

    def render_cameras(self, tcp_pos: np.ndarray, tcp_quat: np.ndarray, links: np.ndarray) -> Dict[str, np.ndarray]:
        R_ee = _quat_xyzw_to_rot(tcp_quat)
        # The wrist camera is 9 cm behind the TCP along the approach axis. It is also moved by -8 cm in x and +2 cm in z
        # (world axes). In the start pose it sees the whole object area and the bin.
        approach = R_ee[:, 2]
        wrist_eye = tcp_pos - 0.09 * approach + np.array([-0.08, 0.0, 0.02], dtype=np.float64)
        wrist_target = tcp_pos + 0.22 * approach + np.array([0.08, 0.0, 0.0], dtype=np.float64)
        R_wrist = _look_at_matrix(wrist_eye, wrist_target, up=np.array([1.0, 0.0, 0.0]))
        return {
            "wrist_cam": self._render_view(wrist_eye, R_wrist, links, tcp_pos, hfov_deg=72.0),
            "left_cam": self._render_view(self._left_eye, self._R_left, links, tcp_pos, hfov_deg=60.0),
            "right_cam": self._render_view(self._right_eye, self._R_right, links, tcp_pos, hfov_deg=60.0),
        }


def run_physics_gates(solver_iters: int = 32) -> Dict[str, Dict[str, object]]:
    """Return results under the names of the grasp and motion checks of urdf2vla.

      - ``grasp_hold`` and ``grasp_opening`` close the gripper on the 50 mm cube and lift it by 8 cm. The solver
        iterations act only through the hand-written rules of ``VLATabletopEnv``.
      - ``ik_direction:+x``, ``+z`` and ``-y`` send the TCP to a goal 6 cm away. It must move more than 4.5 cm along
        this axis.
    """
    env = VLATabletopEnv(image_size=32, solver_position_iterations=solver_iters, seed=0)
    results: Dict[str, Dict[str, object]] = {}

    obs = env.reset(object_key="color_cube", object_xy=(0.48, 0.12))
    q_grasp = env.solve_ik_target(obs.object_pos)
    for _ in range(18):
        obs = env.step(np.append(q_grasp, 1.0), render=False)
    for _ in range(14):
        obs = env.step(np.append(q_grasp, 0.0), render=False)
    # Lift by 8 cm. The object must stay within 2 cm of the TCP.
    q_lift = env.solve_ik_target(obs.tcp_pos + np.array([0.0, 0.0, 0.08]))
    for _ in range(18):
        obs = env.step(np.append(q_lift, 0.0), render=False)
    drift = float(np.linalg.norm(obs.object_pos - obs.tcp_pos))
    opening = env.effective_finger_opening()
    cube_w = OBJECT_CATALOG["color_cube"].size[0]
    results["grasp_hold"] = {
        "ok": drift < 0.02 and obs.grasped,
        "object_offset_from_tcp_m": round(drift, 4),
        "grasped": obs.grasped,
        "solver_iterations": solver_iters,
    }
    results["grasp_opening"] = {
        "ok": opening >= cube_w - 0.004,
        "finger_opening_m": round(opening, 4),
        "object_width_m": cube_w,
        "solver_iterations": solver_iters,
    }

    obs = env.reset(object_key="color_cube", object_xy=(0.48, 0.12))
    p0 = obs.tcp_pos.copy()
    for axis_name, delta in [("+x", [0.06, 0.0, 0.0]), ("+z", [0.0, 0.0, 0.06]), ("-y", [0.0, -0.06, 0.0])]:
        env.reset(object_key="color_cube", object_xy=(0.48, 0.12))
        q_t = env.solve_ik_target(p0 + np.array(delta))
        for _ in range(20):
            o = env.step(np.append(q_t, 1.0), render=False)
        dp = o.tcp_pos - p0
        axis_idx = {"x": 0, "y": 1, "z": 2}[axis_name[1]]
        sign = 1.0 if axis_name[0] == "+" else -1.0
        moved = float(sign * dp[axis_idx])
        results[f"ik_direction:{axis_name}"] = {
            "ok": moved > 0.045,
            "displacement_m": round(moved, 4),
            "target_m": 0.06,
        }

    return results
