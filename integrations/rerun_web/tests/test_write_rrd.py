"""Tests of the pure parts of write_rrd.py and one small recording (ours). Runs in the Rerun environment:

  $IMV_DATA/rerun_web/venv/bin/python -m pytest integrations/rerun_web/tests -q
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from integrations.rerun_web import write_rrd as w


def test_quaternion_order():
    # MuJoCo (w, x, y, z) -> Rerun (x, y, z, w), also for a batch.
    assert w.wxyz_to_xyzw(np.array([1.0, 2.0, 3.0, 4.0])).tolist() == [2.0, 3.0, 4.0, 1.0]
    batch = np.arange(8.0).reshape(2, 4)
    assert w.wxyz_to_xyzw(batch).tolist() == [[1, 2, 3, 0], [5, 6, 7, 4]]


def test_box_mesh_is_closed_and_outward():
    v, f, n = w.box_mesh(np.array([0.1, 0.2, 0.3]))
    assert v.shape == (24, 3) and f.shape == (12, 3) and n.shape == (24, 3)
    assert np.allclose(np.abs(v).max(axis=0), [0.1, 0.2, 0.3])
    # Each face normal (from the winding) points away from the centre: the box is seen from outside.
    for tri in f:
        a, b, c = v[tri]
        face_n = np.cross(b - a, c - a)
        assert np.dot(face_n, (a + b + c) / 3) > 0
    # Signed volume of a closed outward mesh = box volume.
    vol = sum(np.dot(v[i], np.cross(v[j], v[k])) for i, j, k in f) / 6
    assert vol == pytest.approx(0.2 * 0.4 * 0.6, rel=1e-5)


def test_cylinder_mesh_volume_and_axis():
    v, f, n = w.cylinder_mesh(0.05, 0.1, segments=64)
    assert np.allclose(v[:, 2].min(), -0.1) and np.allclose(v[:, 2].max(), 0.1)
    vol = sum(np.dot(v[i], np.cross(v[j], v[k])) for i, j, k in f) / 6
    # A 64-gon prism: area = 0.5 * N * r^2 * sin(2 pi / N).
    expected = 0.5 * 64 * 0.05 ** 2 * math.sin(2 * math.pi / 64) * 0.2
    assert vol == pytest.approx(expected, rel=1e-5)


def test_vertex_normals_of_a_tetrahedron_point_outward():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.int32)
    n = w.vertex_normals(v, f)
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0)
    centre = v.mean(axis=0)
    assert all(np.dot(n[i], v[i] - centre) > 0 for i in range(4))


def test_simplify_keeps_shape_and_drops_triangles():
    pytest.importorskip("fast_simplification")
    # A finely split square plate: decimation keeps the outline.
    k = 30
    xs, ys = np.meshgrid(np.linspace(0, 1, k), np.linspace(0, 1, k))
    v = np.stack([xs.ravel(), ys.ravel(), np.zeros(k * k)], axis=1).astype(np.float32)
    idx = np.arange(k * k).reshape(k, k)
    f = np.concatenate([np.stack([idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel()], 1),
                        np.stack([idx[:-1, :-1].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()], 1)])
    v2, f2 = w.simplify(v, f, 0.8)
    assert len(f2) <= 0.3 * len(f)
    assert np.allclose(v2.min(axis=0), [0, 0, 0], atol=1e-4) and np.allclose(v2.max(axis=0), [1, 1, 0], atol=1e-4)
    same_v, same_f = w.simplify(v, f, 0.0)
    assert same_v is v and same_f is f


def test_focal_length_of_mujoco_fovy():
    # fovy 90 degrees, 224 px: the half height equals the focal length.
    assert w.focal_length(90.0, 224) == pytest.approx(112.0)
    assert w.focal_length(42.0, 224) == pytest.approx(112.0 / math.tan(math.radians(21.0)))


def test_body_path():
    assert w.body_path("robot/base") == "world/robot/base"
    assert w.body_path("cube/cube") == "world/cube/cube"


def meta_for(success: bool, nearest: str) -> dict:
    return {"policy": "so101_state", "policy_label": "VLA, state", "checkpoint": "so101_state.pt",
            "instruction": "lift the cube and hold it on the right", "goals": {"left": [0.25, 0.09, 0.15],
                                                                            "right": [0.25, -0.09, 0.15]},
            "success_radius": 0.05, "control_dt": 0.02,
            "outcome": {"goal": "right", "seed": 10001, "success": success, "nearest": nearest,
                        "cube": [0.25, 0.08, 0.15], "dist": {"left": 0.01, "right": 0.17}, "steps": 300}}


def test_episode_card_names_the_failure_kind():
    assert "**wrong side**" in w.episode_card(meta_for(False, "left"))
    assert "**missed the goal**" in w.episode_card(meta_for(False, "right"))
    assert "**success**" in w.episode_card(meta_for(True, "right"))
    assert "lift the cube and hold it on the right" in w.episode_card(meta_for(True, "right"))


def synthetic_episode(path, n: int = 5) -> None:
    """A tiny episode file in the format of rollout.py: one body with one box, one camera."""
    geo = {"geoms": [{"index": 0, "name": "cube/cube", "kind": "box", "body": "cube/cube", "pos": [0, 0, 0],
                      "quat_wxyz": [1, 0, 0, 0], "size": [0.01, 0.01, 0.01], "rgba": [0, 1, 0, 1]}],
           "bodies": ["cube/cube"], "body_ids": [1], "cameras": [{"name": "side", "fovy_deg": 42.0}]}
    meta = dict(meta_for(True, "right"), geometry=geo, joint_names=["a", "b", "c", "d", "e", "f"], image_size=8)
    meta["outcome"]["steps"] = n - 1
    rng = np.random.default_rng(0)
    np.savez_compressed(
        path, meta=np.array(json.dumps(meta)),
        body_pos=np.linspace([0.2, 0, 0.01], [0.25, -0.09, 0.15], n)[:, None].astype(np.float32),
        body_quat_wxyz=np.tile([1, 0, 0, 0], (n, 1, 1)).astype(np.float32),
        cam_pos=np.tile([0.5, 0, 0.3], (n, 1, 1)).astype(np.float32),
        cam_mat=np.tile(np.eye(3), (n, 1, 1, 1)).astype(np.float32),
        qpos=rng.normal(size=(n, 6)).astype(np.float32), cube=np.zeros((n, 3), np.float32),
        image_side=rng.integers(0, 255, (n, 8, 8, 3), dtype=np.uint8),
        actions=rng.normal(size=(n - 1, 6)).astype(np.float32), obs=np.zeros((n - 1, 24), np.float32))


def test_write_small_recording_and_read_it_back(tmp_path):
    rr = pytest.importorskip("rerun")
    assert rr.__version__ == "0.37.1"
    npz = tmp_path / "tiny.npz"
    synthetic_episode(npz)
    row = w.write(npz, tmp_path / "tiny.rrd", jpeg_quality=80, reduction=0.0)
    assert row["states"] == 5 and row["success"] and row["bytes"] > 0
    assert (tmp_path / "tiny.rrd").read_bytes()[:4] == b"RRF2"    # the magic bytes of an .rrd stream
