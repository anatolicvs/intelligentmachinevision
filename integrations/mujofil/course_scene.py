"""The X2 gate course in mujofil: an egocentric camera fix and per-world drone poses.

mujofil 0.2.6 (third_party/mujofil, commit 339a0fa) renders N MuJoCo Warp worlds in one batch.
Its ParallelScene copies only geom_xpos and geom_xmat from the GPU to the host MjData of each world
(mujofil/__init__.py:1125-1135). The renderer reads the camera pose from data.cam_xpos and
data.cam_xmat (native/vendor/core/scene_bridge.cpp:848-878). So a camera on a moving body keeps the
pose of the first mj_forward. EgoParallelScene also copies cam_xpos and cam_xmat.
tests/test_mujofil.py (test_egocentric_camera_follows_the_drone) shows the frozen camera and the fix.
"""

from __future__ import annotations

import numpy as np

from integrations.drone_mujoco.scene.course import (  # noqa: F401  (re-exported for the benchmark)
    FRONT_CAMERA,
    GATE_SPEC,
    build_course,
)

# Hover thrust of one X2 rotor in N: total mass 1.325 kg times g, over 4 rotors (course.py docstring).
HOVER_THRUST_N = 1.325 * 9.81 / 4.0


def drone_poses(n: int, seed: int = 0) -> np.ndarray:
    """n free-joint poses (x, y, z, qw, qx, qy, qz) of the X2 along the fixed track.

    x uniform in [-6, 0.5] m, y in [-0.8, 0.8] m, z in [0.6, 1.6] m, yaw in [-30, 30] degrees
    around the flight direction (nose along world -x at yaw 0).
    """
    rng = np.random.default_rng(seed)
    q = np.zeros((n, 7))
    q[:, 0] = rng.uniform(-6.0, 0.5, n)
    q[:, 1] = rng.uniform(-0.8, 0.8, n)
    q[:, 2] = rng.uniform(0.6, 1.6, n)
    yaw = np.radians(rng.uniform(-30.0, 30.0, n))
    q[:, 3] = np.cos(yaw / 2.0)
    q[:, 6] = np.sin(yaw / 2.0)
    return q


def _parallel_scene_class():
    import mujofil

    class EgoParallelScene(mujofil.ParallelScene):
        """mujofil.ParallelScene that also syncs the camera poses of every world (see the module text)."""

        def _sync_host(self) -> None:
            super()._sync_host()
            cx = self._d.cam_xpos.numpy()
            cm = self._d.cam_xmat.numpy().reshape(self.num_worlds, self.model.ncam, 9)
            for i, h in enumerate(self._host):
                h.cam_xpos[:] = cx[i]
                h.cam_xmat[:] = cm[i]

    return EgoParallelScene


def set_drone_poses(scene, qpos7: np.ndarray) -> None:
    """Write one free-joint pose per world into the GPU state of a ParallelScene.

    Then it runs kinematics and camlight on the GPU, so geom and camera poses match the new qpos.
    """
    import warp as wp

    q = scene.data.qpos.numpy()
    q[:, :7] = qpos7
    wp.copy(scene.data.qpos, wp.array(q, dtype=float))
    scene._mjw.kinematics(scene.warp_model, scene.data)
    scene._mjw.camlight(scene.warp_model, scene.data)
    scene._dirty = True


def hover(scene) -> None:
    """Set the hover thrust on all four rotors of every world of a ParallelScene."""
    import warp as wp

    c = np.full((scene.num_worlds, scene.model.nu), HOVER_THRUST_N)
    wp.copy(scene.data.ctrl, wp.array(c, dtype=float))


def make_scene(num_worlds: int, width: int, height: int, preset: str = "train", ego_fix: bool = True, **kw):
    """A mujofil scene of the fixed, rotated course with num_worlds worlds.

    ego_fix=False gives the stock mujofil.ParallelScene (frozen egocentric camera), for the test.
    """
    import mujofil

    model = build_course(track="fixed", rotated=True)
    cls = _parallel_scene_class() if ego_fix else mujofil.ParallelScene
    return cls(model, num_worlds=num_worlds, width=width, height=height, preset=preset, **kw)
