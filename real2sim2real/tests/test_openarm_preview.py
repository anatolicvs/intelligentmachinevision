"""Parallel grasp preview: noise, paths, choice, scoring, and the physics of the copies in Metamorphysics.

The physics tests need the environment envs/mmp: $R2S_ROOT/envs/mmp/bin/python -m pytest <this file>.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from real2sim2real.core import mmp_preview as V
from real2sim2real.core.registry import Registry
from real2sim2real.openarm import preview_benchmark as B

ROOT = Path(os.environ.get("IMV_DATA", "/nonexistent")) / "real2sim2real" / "openarm_release" / "video" / "robot.openarm"
DOWN = np.array([1.0, 0.0, 0.0, 0.0])      # palm z axis points down


def box(hx, hy, hz):
    return np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)], float)


def toy(finger_friction=1.0, neighbour_x=0.3):
    """A box on a table, and a palm with two fingers on hinges that close along y."""
    size, mass = np.array([0.02, 0.02, 0.05]), 0.3
    inertia = mass / 3 * np.array([size[1]**2 + size[2]**2, size[0]**2 + size[2]**2, size[0]**2 + size[1]**2])
    unit = np.array([0, 0, 0, 1.0])
    obj = V.Part("box", [box(*size)], np.array([0, 0, 0.05]), unit, mass, inertia, 0.6)
    other = V.Part("other", [box(*size)], np.array([neighbour_x, 0, 0.05]), unit, mass, inertia, 0.6)
    table = V.Part("table", [box(0.5, 0.5, 0.02)], np.array([0, 0, -0.02]), unit, 0.0, np.zeros(3), 0.7)
    palm = V.Part("palm", [box(0.02, 0.05, 0.01)], np.zeros(3), unit, 0.5, np.ones(3) * 1e-3, 1.0)
    fingers, hp, hf, ap, af = [], [], [], [], []
    for name, s in (("left", 1.0), ("right", -1.0)):
        fingers.append(V.Part(name, [box(0.01, 0.005, 0.06)], np.array([0, s * 0.055, 0.08]), unit, 0.12,
                              np.array([1.5e-4, 1.5e-4, 1e-5]), finger_friction))
        hp.append(np.array([0, s * 0.055, 0.02]))
        hf.append(np.array([0, 0, -0.06]))
        ap.append(np.array([s, 0, 0]))     # a positive angle moves the tip toward the middle
        af.append(np.array([s, 0, 0]))
    return V.Snapshot(obj, [other], table, palm, fingers, hp, hf, ap, af, np.array([0, 0, 0.12]))


def lift_path(x=0.0):
    z = 0.05 + 0.12
    t = np.array([0.0, 0.2, 0.7, 1.7, 2.2])
    pos = np.array([[x, 0, z], [x, 0, z], [x, 0, z], [x, 0, z + 0.1], [x, 0, z + 0.1]])
    return V.Path(t, pos, np.tile(DOWN, (5, 1)), np.array([0, 0, 1.0, 1.0, 1.0]))


def test_noise_is_repeatable_and_draw_zero_is_clean():
    a, b = V.draw_noise(6, V.Noise(), 3), V.draw_noise(6, V.Noise(), 3)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert np.all(a["xy"][0] == 0) and a["yaw"][0] == 0 and a["friction"][0] == 1 and a["mass"][0] == 1
    assert np.abs(a["friction"] - 1).max() <= 0.3 and not np.array_equal(a["xy"], V.draw_noise(6, V.Noise(), 4)["xy"])


def test_resample_hits_the_knots_and_takes_the_short_way():
    p = lift_path()
    p.quat[2:] *= -1                       # the same rotation with the other sign
    pos, quat, close = V.resample(p, p.t)
    np.testing.assert_allclose(pos, p.pos, atol=1e-12)
    np.testing.assert_allclose(close, p.close, atol=1e-12)
    mid = V.resample(p, np.array([0.45]))[1][0]
    assert abs(mid @ DOWN) == pytest.approx(1.0)


def test_thin_keeps_the_extent_of_a_hull():
    a = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    ring = np.r_[np.c_[np.cos(a), np.sin(a), np.zeros(200)], np.c_[np.cos(a), np.sin(a), np.ones(200)]] * 0.03
    out = V.thin(ring, 26)
    assert len(out) <= 32 and np.allclose(np.ptp(out, 0), np.ptp(ring, 0), atol=1e-6)
    assert V.thin(ring[:10]) is not None and len(V.thin(ring[:10])) == 10


def test_choice_prefers_success_then_quiet_neighbours_then_order():
    res = {"success": np.array([[1, 0], [1, 1], [1, 1], [1, 1]]),
           "neighbour_moved_m": np.array([[0, 0], [.05, .05], [.001, .001], [.001, .001]])}
    assert V.choose(res) == 2


def test_scores_count_a_missing_default_plan_as_a_failure():
    row = {"candidates": [{"approach": [10.0, 45.0, 0.0], "success": True}, {"approach": [0.0, 60.0, 0.0], "success": False}],
           "mmp_success": [[1] * 8, [0] * 8], "mmp_neighbour_m": [[0.0] * 8, [0.0] * 8]}
    s = B.scores(row)
    assert (s["default"], s["first"], s["random"], s["preview_mmp"], s["any"]) == (0.0, 1.0, 0.5, 1.0, 1.0)
    row["candidates"][0]["approach"][0] = None
    assert B.scores(row)["default"] == 1.0
    assert B.scores({"candidates": []})["any"] == 0.0


def test_plugin_is_registered():
    spec = Registry.load().plugins["demos.openarm_preview"]
    assert spec.env == "mmp" and spec.stage == "demos"


def test_copies_lift_with_friction_and_fail_without():
    pytest.importorskip("metamorphysics")
    good = V.preview(toy(), [lift_path(), lift_path(x=0.12)], draws=3)
    assert good["success"][0].all() and not good["success"][1].any()   # the second path closes beside the box
    assert good["lift_m"][0] == pytest.approx(0.1, abs=0.015)
    assert good["hinge_gap_m"] < 0.002
    slip = V.preview(toy(finger_friction=0.02), [lift_path()], draws=3)
    assert not slip["success"].any() and slip["lift_m"].max() < 0.01


def test_copies_do_not_touch_each_other_and_repeat():
    pytest.importorskip("metamorphysics")
    one = V.preview(toy(), [lift_path()], draws=1)
    many = V.preview(toy(), [lift_path()] * 3, draws=1)
    assert np.ptp(many["lift_m"]) < 1e-3 and many["lift_m"][0, 0] == pytest.approx(one["lift_m"][0, 0], abs=1e-3)


def test_neighbour_motion_is_measured():
    pytest.importorskip("metamorphysics")
    push = V.Path(np.array([0.0, 0.2, 0.7, 1.7]), np.array([[0, 0, 0.17], [0, 0, 0.17], [0, 0, 0.17], [0.1, 0, 0.17]]),
                  np.tile(DOWN, (4, 1)), np.array([0, 0, 1.0, 1.0]))   # drags the held box 6 cm into the neighbour
    hit, far = (V.preview(toy(neighbour_x=x), [push], draws=1)["neighbour_moved_m"][0, 0] for x in (0.08, 0.3))
    assert far < 1e-3 and hit == pytest.approx(0.06, abs=0.03)


@pytest.mark.skipif(not (ROOT / "task.json").exists(), reason="needs the built OpenArm scene")
def test_snapshot_matches_the_mujoco_scene():
    mujoco = pytest.importorskip("mujoco")
    from real2sim2real.plugins.robot_openarm import grasp_z
    from real2sim2real.robots import openarm as O
    from real2sim2real.robots import openarm_preview as C
    from real2sim2real.robots import tidybot as T
    task = json.loads((ROOT / "task.json").read_text())
    m = mujoco.MjModel.from_xml_path(str(ROOT / task["scene_xml"]))
    d = mujoco.MjData(m)
    for s in O.SIDES:
        d.qpos[O.ArmIK(m, s).qadr] = task["ready_qpos"][s]
    mujoco.mj_forward(m, d)
    side, before = task["arm"], d.qpos.copy()
    snap = C.snapshot(m, d, task)
    assert np.array_equal(before, d.qpos)
    b = m.body(task["target"]).id
    assert snap.target.mass == pytest.approx(m.body_mass[b]) and np.allclose(snap.target.pos, d.xipos[b])
    ik = O.ArmIK(m, side, d.qpos.copy())
    fp = T.footprint(m, d, b)
    radial = fp.center - O.shoulder_xy(m, d, side)
    cands = C.candidates(ik, fp.center, grasp_z(fp), radial)
    tilt, qs = O.solve_pick(ik, fp.center, grasp_z(fp), radial)
    assert cands[0].azimuth_deg is None and cands[0].tilt_deg == tilt and np.allclose(cands[0].qs[1], qs[1])
    path = C.palm_path(m, d, side, d.qpos[ik.qadr].copy(), cands[0].qs)
    grip = path.pos + V.quat_rot(path.quat, np.broadcast_to(snap.grip_in_palm, path.pos.shape))
    down = np.searchsorted(path.t, 2.6)
    assert np.linalg.norm(grip[down] - np.r_[fp.center, grasp_z(fp)]) < 2e-3
    assert grip[-1][2] - grip[down][2] == pytest.approx(C.LIFT_M, abs=2e-3)
