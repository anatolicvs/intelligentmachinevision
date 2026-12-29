"""The "real world" of the lesson: SO101PickCube of MuJoCo Playground in CPU MuJoCo (ours).

Runs in the Playground environment of vla/nemotron_vla, from the repository root, with MUJOCO_GL=egl. The world
is the task as the Playground builds it (sim2sim_eval.build), with three changes:
- the goal is fixed (pins.GOAL) and never resampled; the cameras do not show the goal marker;
- the cube start pose (x, y, yaw) can be set for each episode;
- images come from look-at cameras (MuJoCo free cameras), so a camera can move without a new model.
It also applies the evaluation changes: camera pose, lighting, floor texture and object shape.
"""

from __future__ import annotations

import math
import os
import random
import sys

# Same CPU code path on every CPU type (see vla/nemotron_vla/so101_sim.py): set before torch loads.
os.environ.setdefault("MKL_CBWR", "COMPATIBLE")
os.environ.setdefault("ATEN_CPU_CAPABILITY", "default")

import mujoco
import numpy as np
import torch

from . import pins
from .cameras import intrinsics, jitter_camera, lookat_frame  # noqa: F401

sys.path.insert(0, str(pins.REPO / "shared"))
import sim2sim_eval

ROBOT_BODIES = ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "camera_mount",
                "moving_jaw_so101_v1")


def yaw_quat(yaw: float) -> np.ndarray:
    """MuJoCo quaternion (w, x, y, z) of a rotation about +z."""
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


class World:
    """One SO101PickCube world with a fixed goal, settable cube pose and look-at cameras."""

    def __init__(self, build_seed: int = pins.BUILD_SEED, image: int = pins.IMAGE):
        # The startup domain randomization (masses, gains, damping, cube size) draws from the global generators.
        random.seed(build_seed)
        np.random.seed(build_seed)
        torch.manual_seed(build_seed)
        self.wrapped, self.runner_cfg = sim2sim_eval.build(pins.ENV, "cpp", "cpu")
        env = self.wrapped.env
        self.resetter = next(r for r in env._environment_reset._resetters if type(r).__name__ == "PickCubeResetter")
        self.resetter._resampling_time_range = (1e9, 1e9)
        self.resetter._target_pos_range = tuple((v, v) for v in pins.GOAL)
        sim = env._device_layer._simulator
        self.m, self.d = sim._model, sim._data
        self.dt = float(env.device_layer.control_timestep)
        assert abs(self.dt - pins.CONTROL_DT) < 1e-9, self.dt
        m = self.m
        self.cube_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube/cube")
        self.cube_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "cube/cube")
        self.cube_qadr = int(m.jnt_qposadr[m.body_jntadr[self.cube_body]])
        self.floor_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        m.vis.headlight.active = int(pins.HEADLIGHT)
        target = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "target/target")
        m.geom_rgba[target, 3] = 0.0
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "robot/gripperframe")
        self.joint_qadr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{j}")]
                                    for j in pins.JOINTS])
        self.joint_dadr = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{j}")]
                                    for j in pins.JOINTS])
        self.bodies = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"robot/{b}") for b in ROBOT_BODIES])
        self.cube_half = float(m.geom_size[self.cube_geom, 0])
        self.image = image
        self.renderer = mujoco.Renderer(m, image, image)
        self.cams = dict(pins.CAMERAS)
        self._defaults = {"light_diffuse": m.light_diffuse.copy(), "light_ambient": m.light_ambient.copy(),
                          "light_specular": m.light_specular.copy(),
                          "head_diffuse": m.vis.headlight.diffuse.copy(),
                          "head_ambient": m.vis.headlight.ambient.copy(),
                          "geom_rgba": m.geom_rgba.copy(), "geom_matid": m.geom_matid.copy(),
                          "geom_type": m.geom_type.copy(), "geom_size": m.geom_size.copy(),
                          "geom_rbound": m.geom_rbound.copy(), "geom_aabb": m.geom_aabb.copy()}
        self.flash = False
        self.t = 0

    # ---- episode -------------------------------------------------------------------------------------------
    def reset(self, seed: int, cube: tuple[float, float, float] | None = None):
        """Reset with torch seed `seed`; place the cube at (x, y, yaw) if given. Returns the observation."""
        if cube is not None:
            z = self.resetter._object_pos_range[2]
            self.resetter._object_pos_range = ((cube[0], cube[0]), (cube[1], cube[1]), z)
        torch.manual_seed(seed)
        obs, _ = self.wrapped.reset()
        if cube is not None:
            self.d.qpos[self.cube_qadr + 3:self.cube_qadr + 7] = yaw_quat(cube[2])
            self.d.qvel[self.m.body_dofadr[self.cube_body]:self.m.body_dofadr[self.cube_body] + 6] = 0.0
            mujoco.mj_forward(self.m, self.d)
        self.t = 0
        return obs

    def step(self, action: np.ndarray):
        """One control step (pins.CONTROL_DT). Returns (obs, done)."""
        obs, _, dones, _ = self.wrapped.step(torch.as_tensor(np.asarray(action, np.float32)).reshape(1, -1))
        self.t += 1
        if self.flash:
            self._flash_light()
        return obs, bool(dones.any())

    def q(self) -> np.ndarray:
        """Joint positions of the six robot joints (pins.JOINTS)."""
        return self.d.qpos[self.joint_qadr].copy()

    def cube_pose(self) -> np.ndarray:
        """4x4 world pose of the cube body."""
        T = np.eye(4)
        T[:3, :3] = self.d.xmat[self.cube_body].reshape(3, 3)
        T[:3, 3] = self.d.xpos[self.cube_body]
        return T

    def body_poses(self) -> np.ndarray:
        """(len(ROBOT_BODIES), 4, 4) world poses of the robot bodies."""
        T = np.tile(np.eye(4), (len(self.bodies), 1, 1))
        T[:, :3, :3] = self.d.xmat[self.bodies].reshape(-1, 3, 3)
        T[:, :3, 3] = self.d.xpos[self.bodies]
        return T

    def site_pose(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.d.site_xmat[self.site].reshape(3, 3)
        T[:3, 3] = self.d.site_xpos[self.site]
        return T

    def success(self) -> tuple[bool, float]:
        dist = float(np.linalg.norm(self.d.xpos[self.cube_body] - np.asarray(pins.GOAL)))
        return dist < pins.SUCCESS_RADIUS, dist

    # ---- images ----------------------------------------------------------------------------------------------
    def camera(self, spec: dict) -> mujoco.MjvCamera:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = spec["lookat"]
        cam.distance, cam.azimuth, cam.elevation = spec["distance"], spec["azimuth"], spec["elevation"]
        return cam

    def render(self, cams: dict | None = None, renderer: mujoco.Renderer | None = None) -> dict[str, np.ndarray]:
        """RGB images (uint8) of the look-at cameras, field of view pins.FOVY."""
        r = renderer or self.renderer
        self.m.vis.global_.fovy = pins.FOVY
        out = {}
        for name, spec in (cams or self.cams).items():
            r.update_scene(self.d, camera=self.camera(spec))
            out[name] = r.render().copy()
        return out

    # ---- evaluation changes ----------------------------------------------------------------------------------
    def restore(self) -> None:
        """Undo every evaluation change."""
        m, dft = self.m, self._defaults
        m.light_diffuse[:], m.light_ambient[:], m.light_specular[:] = (dft["light_diffuse"], dft["light_ambient"],
                                                                         dft["light_specular"])
        m.vis.headlight.diffuse[:], m.vis.headlight.ambient[:] = dft["head_diffuse"], dft["head_ambient"]
        for k in ("geom_rgba", "geom_matid", "geom_type", "geom_size", "geom_rbound", "geom_aabb"):
            getattr(m, k)[:] = dft[k]
        self.cams = dict(pins.CAMERAS)
        self.flash = False

    def set_lighting(self, cond: str) -> None:
        """One of pins.LIGHTING: dark, bright, green, yellow, flashing (red and blue in turn)."""
        m, dft = self.m, self._defaults
        tint = {"dark": (0.35, 0.35, 0.35), "bright": (1.8, 1.8, 1.8), "green": (0.5, 1.4, 0.5),
                "yellow": (1.5, 1.3, 0.4), "flashing": (1.0, 1.0, 1.0)}[cond]
        m.light_diffuse[:] = dft["light_diffuse"] * np.asarray(tint)
        m.light_ambient[:] = dft["light_ambient"] * np.asarray(tint)
        m.vis.headlight.diffuse[:] = dft["head_diffuse"] * np.asarray(tint)
        m.vis.headlight.ambient[:] = dft["head_ambient"] * np.asarray(tint)
        self.flash = cond == "flashing"
        if self.flash:
            self._flash_light()

    def _flash_light(self) -> None:
        m, dft = self.m, self._defaults
        red = (self.t // pins.FLASH_STEPS) % 2 == 0
        tint = np.array((1.6, 0.35, 0.35) if red else (0.35, 0.35, 1.6))
        m.light_diffuse[:] = dft["light_diffuse"] * tint
        m.light_ambient[:] = dft["light_ambient"] * tint
        m.vis.headlight.diffuse[:] = dft["head_diffuse"] * tint
        m.vis.headlight.ambient[:] = dft["head_ambient"] * tint

    def set_floor_texture(self, rgb: np.ndarray, repeat: float = 1.0) -> None:
        """Paint the floor with an image (H, W, 3 uint8) through the 'groundplane' texture of the scene."""
        m = self.m
        mat = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "groundplane")
        tex = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXTURE, "groundplane")
        h, w, c = int(m.tex_height[tex]), int(m.tex_width[tex]), int(m.tex_nchannel[tex])
        img = _resize_nearest(rgb, h, w)
        adr = int(m.tex_adr[tex])
        data = m.tex_data[adr:adr + h * w * c].reshape(h, w, c)
        data[..., :3] = img
        if c == 4:
            data[..., 3] = 255
        m.mat_texid[mat, mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex
        m.mat_rgba[mat] = (1.0, 1.0, 1.0, 1.0)
        m.mat_texrepeat[mat] = (repeat, repeat)
        m.mat_texuniform[mat] = 1
        m.geom_matid[self.floor_geom] = mat
        m.geom_rgba[self.floor_geom] = (0.5, 0.5, 0.5, 1.0)  # the default rgba lets the material colour through
        for r in self._renderers():
            mujoco.mjr_uploadTexture(m, r._mjr_context, tex)

    def set_shape(self, shape: str) -> None:
        """Replace the cube geom by another primitive of the same size scale (collision and image)."""
        m, g, h = self.m, self.cube_geom, self.cube_half
        if shape == "cube":
            return
        if shape != "cylinder":
            raise ValueError(shape)
        m.geom_type[g] = mujoco.mjtGeom.mjGEOM_CYLINDER
        m.geom_size[g] = (h, h, 0.0)
        m.geom_rbound[g] = math.sqrt(2.0) * h
        m.geom_aabb[g] = (0.0, 0.0, 0.0, h, h, h)

    def _renderers(self):
        return [r for r in (self.renderer, *getattr(self, "extra_renderers", ())) if r is not None]


def _resize_nearest(img: np.ndarray, h: int, w: int) -> np.ndarray:
    ys = (np.arange(h) * img.shape[0] / h).astype(int)
    xs = (np.arange(w) * img.shape[1] / w).astype(int)
    return img[ys][:, xs]


def load_expert(world: World):
    """The PPO expert as a function obs -> action (6,)."""
    actor, _ = sim2sim_eval.load_actor(world.wrapped, world.runner_cfg, pins.EXPERT, "cpu")

    def act(obs) -> np.ndarray:
        with torch.inference_mode():
            return actor(obs)[0].numpy().astype(np.float32)
    return act
