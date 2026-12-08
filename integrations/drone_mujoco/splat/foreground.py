"""Foreground of the hybrid renderer: the gates (and the X2) of the course, batched over worlds on the GPU.

The MuJoCo Warp raycaster (mujoco_warp 3.9.0.1) renders RGB and planar depth for N worlds in one call
(_src/render.py:770-775: depth = ray length times the cosine to the optical axis; a miss leaves 0).
The floor plane goes to geom group 3: the raycaster renders groups 0-2 (create_render_context default) and
mujofil skips groups >= 3 (native/vendor/core/scene_bridge.cpp:180-181). So only the gates and the drone
remain, and depth > 0 marks foreground pixels. mujofil can shade the same worlds with PBR (pbr=True);
its frames carry no depth or alpha (alpha is 255 everywhere), so the raycaster depth is the mask for both.
"""

from __future__ import annotations

import numpy as np
import torch

from integrations.drone_mujoco.scene.course import (FRONT_CAMERA, FRONT_CAMERA_POS, FRONT_CAMERA_XYAXES, GATE_NAMES,
                                                    GATE_SPEC, build_course_spec, gate_ids)
from integrations.drone_mujoco.splat import cameras as camlib


def foreground_model(hide_floor: bool = True, headlight: bool = True):
    """The course; the floor in geom group 3 (hidden) and, for the raycaster, a light that follows the camera.

    mujoco.Renderer lights every view with the headlight of the model (visual/headlight, diffuse 0.6); the
    MuJoCo Warp raycaster has no headlight, so the gate faces that look at the camera stay dark. A directional
    light on the X2 body that shines along the front-camera axis takes its place.
    """
    import mujoco

    spec = build_course_spec(track="fixed", rotated=True)
    if headlight:
        x2 = next(b for b in spec.bodies if b.name == "x2")
        x_ax, y_ax = np.array(FRONT_CAMERA_XYAXES[:3], float), np.array(FRONT_CAMERA_XYAXES[3:], float)
        light = x2.add_light()
        light.name = "camera_headlight"
        light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        light.pos = list(FRONT_CAMERA_POS)
        light.dir = list(-np.cross(x_ax, y_ax) / np.linalg.norm(np.cross(x_ax, y_ax)))
        light.diffuse = list(spec.visual.headlight.diffuse)
        light.castshadow = False
    m = spec.compile()
    if hide_floor:
        m.geom_group[m.geom("floor").id] = 3
    return m


def quat_from_mat(R: np.ndarray) -> np.ndarray:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).reshape(-1))
    return q


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def gate_corners(pos: np.ndarray, yaw: float, inner: bool = True) -> np.ndarray:
    """4 corners (world) of a gate: inner opening (y +-0.55, z +-0.6) or outer frame (y +-0.65, z +-0.7).

    Order in the gate frame: (+y, +z), (-y, +z), (-y, -z), (+y, -z).
    """
    g = GATE_SPEC
    hy = g["post_y"] - g["half_thickness"] if inner else g["post_y"] + g["half_thickness"]
    hz = g["bar_z"] - g["half_thickness"] if inner else g["bar_z"] + g["half_thickness"]
    local = np.array([[0, hy, hz], [0, -hy, hz], [0, -hy, -hz], [0, hy, -hz]], dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return local @ R.T + pos


def gate_check_points(pos: np.ndarray, yaw: float) -> np.ndarray:
    """9 points of the outer frame (4 corners, 4 edge midpoints) plus the gate centre, world frame."""
    c = gate_corners(pos, yaw, inner=False)
    mids = 0.5 * (c + np.roll(c, -1, axis=0))
    return np.vstack([c, mids, pos[None]])


def sample_gate(rng, cam_pos, cam_mat, K, width, height, dist=(1.2, 5.0), yaw_rel_deg=60.0, z=(0.75, 1.6),
                margin_px=4, tries=60, bg_depth=None, clearance=0.3):
    """Pose (pos (3,), yaw) of a gate fully in view and, with bg_depth (H, W) given, in free space of the scene.

    K: OpenCV intrinsics (integer pixel centres). The distance is log-uniform in `dist` (as in the perception
    data); the gate faces the camera within +-yaw_rel_deg. Free space: at the 4 corners, the 4 edge midpoints
    and the centre of the outer frame, the background depth exceeds the gate depth by `clearance` m
    (give np.inf where the splat is empty). Returns None when no pose passes in `tries` draws.
    """
    V = camlib.viewmat_from_mj(cam_pos, cam_mat)
    fwd = -cam_mat[:, 2]
    fwd_h = fwd[:2] / max(np.linalg.norm(fwd[:2]), 1e-9)
    for _ in range(tries):
        d = np.exp(rng.uniform(np.log(dist[0]), np.log(dist[1])))
        ang = np.radians(rng.uniform(-35.0, 35.0))
        c, s = np.cos(ang), np.sin(ang)
        dirh = np.array([c * fwd_h[0] - s * fwd_h[1], s * fwd_h[0] + c * fwd_h[1]])
        pos = np.array([cam_pos[0] + d * dirh[0], cam_pos[1] + d * dirh[1], rng.uniform(*z)])
        to_cam = cam_pos[:2] - pos[:2]
        yaw = np.arctan2(to_cam[1], to_cam[0]) + np.radians(rng.uniform(-yaw_rel_deg, yaw_rel_deg))
        pts = gate_check_points(pos, yaw)
        uv, zc = camlib.project(K, V, pts)
        if (zc < 0.3).any():
            continue
        if (uv[:4] < margin_px).any() or (uv[:4, 0] > width - 1 - margin_px).any() \
                or (uv[:4, 1] > height - 1 - margin_px).any():
            continue
        if bg_depth is not None:
            px = np.clip(np.rint(uv).astype(int), 0, [width - 1, height - 1])
            if (bg_depth[px[:, 1], px[:, 0]] < zc + clearance).any():
                continue
        return pos, float(yaw)
    return None


class Foreground:
    """N worlds of the course in MuJoCo Warp; per world a front-camera pose and three gate poses."""

    def __init__(self, n: int, width: int, height: int, pbr: bool = False, hide_floor: bool = True,
                 headlight: bool = True):
        import mujoco_warp as mjw

        self.mjw = mjw
        self.m = foreground_model(hide_floor, headlight and not pbr)
        self.n, self.w, self.h = n, width, height
        self.M = mjw.put_model(self.m)
        self.d = mjw.make_data(self.m, nworld=n)
        self.cam = self.m.camera(FRONT_CAMERA).id
        active = [i == self.cam for i in range(self.m.ncam)]
        self.rc = mjw.create_render_context(self.m, nworld=n, cam_res=(width, height), render_rgb=True,
                                            render_depth=True, cam_active=active)
        import warp as wp

        self.wp = wp
        self.rgb = wp.zeros((n, height, width), dtype=wp.vec3)
        self.dep = wp.zeros((n, height, width), dtype=float)
        self.mocap = [int(gate_ids(self.m)[g]["mocap"]) for g in GATE_NAMES]
        bid = self.m.cam_bodyid[self.cam]
        self.T_bc_R = np.zeros(9)
        import mujoco

        mujoco.mju_quat2Mat(self.T_bc_R, self.m.cam_quat[self.cam])
        self.T_bc_R = self.T_bc_R.reshape(3, 3)
        self.T_bc_p = self.m.cam_pos[self.cam].copy()
        assert self.m.body_jntadr[bid] >= 0, "the camera body must carry the free joint"
        self.pbr = None
        if pbr:
            import mujofil

            self.pbr = mujofil.WarpRenderer(width=width, height=height, batch_size=n, preset="train")
            self.pbr.load_model(self.m)
            self.host = [mujoco.MjData(self.m) for _ in range(n)]

    def set_poses(self, cam_pos: np.ndarray, cam_mat: np.ndarray, gate_pos: np.ndarray, gate_yaw: np.ndarray):
        """cam_pos (n, 3), cam_mat (n, 3, 3) MuJoCo camera axes; gate_pos (n, 3, 3), gate_yaw (n, 3) per world."""
        wp = self.wp
        R_wb = cam_mat @ self.T_bc_R.T
        p_wb = cam_pos - np.einsum("nij,j->ni", R_wb, self.T_bc_p)
        q = self.d.qpos.numpy()
        q[:, :3] = p_wb
        q[:, 3:7] = np.stack([quat_from_mat(R) for R in R_wb])
        wp.copy(self.d.qpos, wp.array(q, dtype=float))
        mp = self.d.mocap_pos.numpy()
        mq = self.d.mocap_quat.numpy()
        for k, mid in enumerate(self.mocap):
            mp[:, mid] = gate_pos[:, k]
            mq[:, mid] = np.stack([yaw_quat(y) for y in gate_yaw[:, k]])
        wp.copy(self.d.mocap_pos, wp.array(mp, dtype=wp.vec3))
        wp.copy(self.d.mocap_quat, wp.array(mq, dtype=wp.quat))
        self.mjw.kinematics(self.M, self.d)
        self.mjw.camlight(self.M, self.d)

    def _raycast(self):
        mjw = self.mjw
        mjw.refit_bvh(self.M, self.d, self.rc)
        mjw.render(self.M, self.d, self.rc)
        mjw.get_rgb(self.rc, 0, self.rgb)
        mjw.get_depth(self.rc, 0, 1.0e4, self.dep)  # get_depth divides by the scale and clamps to [0, 1]

    def capture(self):
        """CUDA graphs of one physics step and of the raycast (MuJoCo Warp runs fastest so)."""
        wp, mjw = self.wp, self.mjw
        mjw.step(self.M, self.d)
        self._raycast()
        with wp.ScopedCapture() as a:
            mjw.step(self.M, self.d)
        with wp.ScopedCapture() as b:
            self._raycast()
        self.g_step, self.g_ray = a.graph, b.graph

    def step(self):
        self.wp.capture_launch(self.g_step)

    def render(self, graph: bool = False):
        """rgb (n, H, W, 3) float in [0, 1] and depth (n, H, W) in m (0 = no foreground), torch.cuda."""
        wp = self.wp
        if graph:
            wp.capture_launch(self.g_ray)
        else:
            self._raycast()
        rgb = wp.to_torch(self.rgb).clone()
        dep = wp.to_torch(self.dep).clone() * 1.0e4
        if self.pbr is not None:
            gx = self.d.geom_xpos.numpy()
            gm = self.d.geom_xmat.numpy().reshape(self.n, self.m.ngeom, 9)
            cx = self.d.cam_xpos.numpy()
            cm = self.d.cam_xmat.numpy().reshape(self.n, self.m.ncam, 9)
            self.wp.synchronize()
            for i, h in enumerate(self.host):
                h.geom_xpos[:] = gx[i]
                h.geom_xmat[:] = gm[i]
                h.cam_xpos[:] = cx[i]
                h.cam_xmat[:] = cm[i]
            img = self.pbr.render_batch(self.m, self.host, cam_id=self.cam)
            rgb = img[..., :3].float() / 255.0
        return rgb, dep

    def cam_pose_torch(self):
        """Front-camera positions (n, 3) and axes (n, 3, 3) of all worlds, on the GPU."""
        return (self.wp.to_torch(self.d.cam_xpos)[:, self.cam].float(),
                self.wp.to_torch(self.d.cam_xmat)[:, self.cam].float())

    def hover(self):
        from integrations.mujofil.course_scene import HOVER_THRUST_N

        c = np.full((self.n, self.m.nu), HOVER_THRUST_N)
        self.wp.copy(self.d.ctrl, self.wp.array(c, dtype=float))


def composite(fg_rgb, fg_depth, bg_rgb, bg_depth, bg_alpha, alpha_min: float = 0.5):
    """Per-pixel depth test: the foreground wins where it exists and lies in front of the splat.

    Where the splat is thin (alpha < alpha_min, an empty region of the capture) any foreground wins.
    Returns the image (n, H, W, 3) and the mask of foreground pixels.
    """
    fg = fg_depth > 0
    use_fg = fg & ((bg_alpha < alpha_min) | (fg_depth < bg_depth))
    return torch.where(use_fg[..., None], fg_rgb, bg_rgb), use_fg
