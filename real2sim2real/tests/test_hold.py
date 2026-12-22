"""Remove and hold (robots/hold.py): the monitor, the contact forces, the TidyBot and G1 task type, friction only.

The robot tests run on the synthetic truth scene (assets.truth chain). The G1 tests skip when the trained walking
policy is missing ($IMV_DATA/real2sim2real/g1_loco/policy.onnx, written by slurms/r2s_g1_loco.sh).
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from real2sim2real.core import audit as A
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle
from real2sim2real.core.registry import PluginSpec
from real2sim2real.plugins import poses_colmap_model as PCM
from real2sim2real.policy import rollout as R
from real2sim2real.robots import hold as H
from real2sim2real.robots import tidybot as T

os.environ.setdefault("MUJOCO_GL", "egl")
ONNX = Path(os.environ.get("IMV_DATA", str(Path.home() / "imv_data"))) / "real2sim2real" / "g1_loco" / "policy.onnx"


def _spec(robot: str, name: str, **params) -> PluginSpec:
    entry = f"real2sim2real.plugins.robot_{robot}:robot"
    return PluginSpec(name=name, stage="robot", env="core", entry=entry, defaults=params)


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    b = SceneBundle(tmp_path_factory.mktemp("hold") / "tabletop").create()
    dispatch.run(b, "capture.synthetic", {"n_frames": 4, "width": 160, "height": 120})
    for p in ("assets.truth", "physics.truth", "curate.truth", "export.mujoco_urdf"):
        dispatch.run(b, p)
    dispatch.run(b, _spec("tidybot", "robot.tidybot", task_type="remove_and_hold"))
    return b


# -- monitor -------------------------------------------------------------------------------------
def _tick(held=True, p=(0.0, 0.0, 0.0)):
    return {"lifted": held, "free": True, "two_sides": True, "removed": True, "in_grip": np.array(p, float),
            "normal_N": 50.0, "hand_force_over_weight": 1.0, "friction_use": 0.1, "friction_use_max": 0.2}


def test_monitor_needs_hold_s_in_a_row():
    mon = H.HoldMonitor(H.HoldSpec(hold_s=3.0), control_hz=10.0)
    assert mon.need == 30
    for _ in range(29):
        mon.update(_tick())
    assert not mon.success
    mon.update(_tick(held=False))  # one dropped tick restarts the count
    assert mon.streak == 0 and mon.best == 29
    for _ in range(30):
        mon.update(_tick())
    assert mon.success and mon.report()["held_s"] == pytest.approx(3.0)


def test_monitor_slip_above_limit_restarts_the_window():
    mon = H.HoldMonitor(H.HoldSpec(hold_s=1.0, max_slip_m=0.01), control_hz=10.0)
    for k in range(10):
        mon.update(_tick(p=(0.0005 * k, 0.0, 0.0)))  # 4.5 mm creep in 1 s: below the limit
    assert mon.success and mon.report()["slip_mm"] == pytest.approx(4.5)
    mon.update(_tick(p=(0.02, 0.0, 0.0)))  # a 2 cm jump in the hand
    assert mon.streak == 1 and mon.slip_restarts == 1 and not mon.success


def test_spec_round_trip_and_params():
    s = H.HoldSpec.from_params({"hold_min_height_m": 0.2, "hold_s": 5})
    assert (s.min_height_m, s.hold_s, s.carry_m) == (0.2, 5.0, 0.15)
    assert H.HoldSpec.from_json(s.to_json()) == s


def test_failure_labels():
    base = {"success": False, "task_type": H.TASK_HOLD}
    assert H.hold_failure_mode({**base, "fail": "unreachable"}) == "unreachable"
    assert H.hold_failure_mode({**base, "both_pads": False}) == "grasp_missed"
    assert H.hold_failure_mode({**base, "two_sides": False}) == "dropped"
    assert H.hold_failure_mode({**base, "support_contact": True, "free": False}) == "touches_support"
    assert H.hold_failure_mode({**base, "success": True}) == "none"


def test_contact_forces_carry_the_weight():
    """A 0.5 kg box resting on a plane: with the plane as the 'hand', the hand force is m g upward."""
    import mujoco
    m = mujoco.MjModel.from_xml_string("""<mujoco><option cone="elliptic" impratio="10"/><worldbody>
      <geom name="floor" type="plane" size="1 1 0.1" friction="0.8 0.005 0.0001"/>
      <body name="box" pos="0 0 0.05"><freejoint/><geom type="box" size="0.05 0.05 0.05" mass="0.5"/></body>
      </worldbody></mujoco>""")
    d = mujoco.MjData(m)
    for _ in range(500):
        mujoco.mj_step(m, d)
    box = set(np.flatnonzero(m.geom_bodyid == m.body("box").id).tolist())
    floor = {m.geom("floor").id}
    con = H.object_contacts(m, d, box, floor)
    assert con["other_geoms"] == [] and len(con["hand_geoms"]) >= 3
    np.testing.assert_allclose(con["hand_force"], [0.0, 0.0, 0.5 * 9.81], atol=1e-3)
    assert con["normal_N"] == pytest.approx(0.5 * 9.81, rel=1e-3) and con["friction_use"] < 1e-3
    assert H.object_contacts(m, d, box, set())["other_geoms"]  # the same contacts count as "other" without a hand


# -- shipped COLMAP model reader -----------------------------------------------------------------
def test_colmap_intrinsics_follow_the_pixel_centre_rules():
    """A 4 x smaller photo: COLMAP centre (W/2) maps to the OpenCV centre (w - 1) / 2."""
    K = np.array([[3200.0, 0, 1557.5], [0, 3200.0, 1039.0], [0, 0, 1]])
    K4 = PCM.colmap_K_to_capture(K, (3115, 2078), (779, 520))
    assert K4[0, 0] == pytest.approx(3200 * 779 / 3115) and K4[1, 1] == pytest.approx(3200 * 520 / 2078)
    assert K4[0, 2] == pytest.approx((779 - 1) / 2, abs=0.2) and K4[1, 2] == pytest.approx((520 - 1) / 2, abs=0.2)


def test_capture_names_repeat_the_capture_rule(tmp_path):
    for i in range(7):
        (tmp_path / f"IMG_{i:03d}.JPG").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("")
    assert PCM.capture_names(tmp_path) == [f"IMG_{i:03d}.JPG" for i in range(7)]
    assert PCM.capture_names(tmp_path, max_frames=3) == ["IMG_000.JPG", "IMG_003.JPG", "IMG_006.JPG"]


# -- TidyBot -------------------------------------------------------------------------------------
def test_tidybot_hold_task_file_and_model(scene):
    import mujoco
    rdir = scene.stage_dir("robot")
    task = json.loads((rdir / "task.json").read_text())
    assert task["task_type"] == "remove_and_hold" and task["goal_region"] is None
    assert task["instruction"] == "pick up the tea tin and hold it"
    assert task["hold"]["min_height_m"] == 0.10 and task["hold"]["hold_s"] == 3.0 and task["back_m"] == 0.30
    m = mujoco.MjModel.from_xml_path(str(rdir / "scene_robot.xml"))
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "goal_region") < 0  # no goal marker
    assert A.audit_model(m, task["movable"]).ok and task["audit"]["ok"]


def test_tidybot_pick_and_place_stays_the_default(scene, tmp_path):
    from real2sim2real.plugins import robot_tidybot as P
    r = P.robot(scene.root, tmp_path, {})
    task = json.loads((tmp_path / "task.json").read_text())
    assert r["task_type"] == task["task_type"] == "pick_and_place" and task["goal_region"]["radius"] == T.GOAL_RADIUS_M
    assert "hold" not in task and task["instruction"] == "put the tea tin in the goal area"
    assert T.Task.from_json(task).task_type == "pick_and_place" and T.Task.from_json(task).hold is None


def test_tidybot_expert_removes_and_holds(scene):
    rdir = scene.stage_dir("robot")
    task = T.Task.from_json(json.loads((rdir / "task.json").read_text()))
    env = T.TidyBotEnv(rdir / task.raw["scene_xml"], task)
    try:
        for seed in (0, 1):
            r = T.run_episode(env, seed)
            assert r["success"], r
            assert r["failure_mode"] == "none" and r["held_s"] >= 3.0 and r["slip_mm"] <= 10.0
            assert r["height_m"] >= 0.10 and r["removed"] and r["free"] and not r["support_contact"]
            assert r["hold_force_over_weight_mean"] == pytest.approx(1.0, abs=0.05)  # still: the hand carries m g
            assert 0.0 < r["friction_use_mean"] < 1.0
    finally:
        env.close()


def test_tidybot_hold_needs_friction(scene, tmp_path):
    """Pads with friction 0.005 squeeze as hard (about 100 N in all) but give at most about 0.5 N of friction
    against 2.45 N of weight: no hold."""
    from real2sim2real.plugins import robot_tidybot as P
    P.robot(scene.root, tmp_path, {"task_type": "remove_and_hold", "pad_friction": 0.005})
    task = T.Task.from_json(json.loads((tmp_path / "task.json").read_text()))
    env = T.TidyBotEnv(tmp_path / task.raw["scene_xml"], task)
    try:
        r = T.run_episode(env, 0)
    finally:
        env.close()
    assert not r["success"] and r["held_s_best"] == 0.0


def test_still_policy_does_not_hold(scene):
    class Still:
        def infer(self, obs):
            return {"actions": np.repeat(np.asarray(obs["observation/state"], float)[None], 10, axis=0)}
    env = R.make_env(scene.stage_dir("robot"))
    try:
        r = R.episode(env, Still(), seed=1000, mode="r2s", replan=5, max_ticks=20)
    finally:
        env.close()
    assert r["success"] is False and r["task_type"] == "remove_and_hold" and r["held_s_best"] == 0.0


# -- G1 ------------------------------------------------------------------------------------------
@pytest.mark.skipif(not ONNX.exists(), reason=f"no trained walking policy at {ONNX}")
def test_g1_expert_removes_and_holds(scene):
    from real2sim2real.robots import g1 as G
    dispatch.run(scene, _spec("g1", "robot.g1", task_type="remove_and_hold", fovy=70.0), select=False)
    rdir = scene.stage_dir("robot", "robot.g1")
    raw = json.loads((rdir / "task.json").read_text())
    assert raw["task_type"] == "remove_and_hold" and raw["place_side"] is None and raw["goal_region"] is None
    task = G.Task.from_json(raw)
    env = G.G1Env(rdir / raw["scene_xml"], task)
    try:
        r = G.run_episode(env, 0)
    finally:
        env.close()
    assert r["success"] and not r["fell"] and r["held_s"] >= 3.0 and r["height_m"] >= 0.10, r
    assert r["hold_force_over_weight_mean"] == pytest.approx(1.0, abs=0.05)
