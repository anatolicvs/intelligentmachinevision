"""Tests of the mujofil lesson.

CPU part (seconds): the drone poses of the benchmark and the upstream check list.
GPU part (about a minute, skipped without CUDA or mujofil): the egocentric camera fix of course_scene.py.

    python -m pytest integrations/mujofil/tests -q        # mujofil venv, from the repository root
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from integrations.mujofil import course_scene


def test_drone_poses_ranges_and_seed():
    q = course_scene.drone_poses(500, seed=3)
    assert q.shape == (500, 7)
    assert (q[:, 0] >= -6.0).all() and (q[:, 0] <= 0.5).all()
    assert (np.abs(q[:, 1]) <= 0.8).all()
    assert (q[:, 2] >= 0.6).all() and (q[:, 2] <= 1.6).all()
    assert np.allclose(np.linalg.norm(q[:, 3:], axis=1), 1.0)
    assert np.array_equal(q, course_scene.drone_poses(500, seed=3))
    assert not np.array_equal(q, course_scene.drone_poses(500, seed=4))


def test_hover_thrust_is_the_weight_over_four():
    assert course_scene.HOVER_THRUST_N == pytest.approx(1.325 * 9.81 / 4)


def test_upstream_checks_use_the_copied_sources():
    from integrations.mujofil.upstream_check import checks

    names = [c[0] for c in checks(Path("/nonexistent"))]
    assert names[0] == "doctor"
    assert {"minimal_train_gl", "minimal_train_vulkan", "layered", "vs_mjwarp", "bench_rl"} <= set(names)


def test_egl_index_falls_back_to_the_gpu_index(monkeypatch):
    from integrations.mujofil import egl_devices

    monkeypatch.setattr(egl_devices, "gpu_pci", lambda: ["0000:86:00.0"])
    monkeypatch.setattr(egl_devices, "egl_devices", lambda: [
        {"egl_index": 0, "drm": None, "pci": None},
        {"egl_index": 1, "drm": "/dev/dri/card1", "pci": "0000:86:00.0"},
        {"egl_index": 2, "drm": "/dev/dri/card1", "pci": "0000:86:00.0"}])
    assert egl_devices.egl_index(0) == 1  # first EGL device on the PCI address of GPU 0
    assert egl_devices.egl_index(5) == 5  # no such GPU: the GPU index itself


def _gpu_ready() -> bool:
    try:
        import torch

        import mujofil  # noqa: F401
    except Exception:
        return False
    return torch.cuda.is_available()


@pytest.mark.skipif(not _gpu_ready(), reason="needs CUDA, EGL and mujofil")
def test_egocentric_camera_follows_the_drone():
    """Stock ParallelScene keeps cam_xpos of the host MjData at the start pose, so the drone camera does not move.

    EgoParallelScene copies cam_xpos and cam_xmat too. Two poses 2 m apart must give different images.
    """
    import torch

    diffs = {}
    for fix in (False, True):
        sc = course_scene.make_scene(2, 64, 64, preset="raw", ego_fix=fix)
        q = course_scene.drone_poses(2, seed=0)
        q[1, 0] = q[0, 0] + 2.0
        q[1, 1:] = q[0, 1:]
        course_scene.set_drone_poses(sc, q)
        img = sc.render(camera="front")[..., :3].float()
        diffs[fix] = float((img[0] - img[1]).abs().mean())
        del sc
        torch.cuda.empty_cache()
    assert diffs[True] > 5.0 * max(diffs[False], 0.1)


def test_short_paths_drops_local_folders():
    from integrations.mujofil.scrub import short_paths

    tb = '  File "/opt/site/repo/integrations/x/foreground.py", line 191, in step'
    assert short_paths(tb) == '  File "foreground.py", line 191, in step'
    assert short_paths(["error (in function f, /builds/warp/native/warp.cu:869)"]) == ["error (in function f, warp.cu:869)"]
    assert short_paths("see results/course_fps.json") == "see results/course_fps.json"  # relative paths stay
