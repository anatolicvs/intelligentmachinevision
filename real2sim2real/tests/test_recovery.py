"""Recovery of the OpenArm pick: same failed state for each strategy, no shortcut, honest names and counts."""
import json
import os

import numpy as np
import pytest

from real2sim2real.core import audit as A
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle
from real2sim2real.recovery import benchmark as B
from real2sim2real.recovery import pick as R
from real2sim2real.robots import openarm as O

os.environ.setdefault("MUJOCO_GL", "egl")
needs_robot = pytest.mark.skipif(not (O.OPENARM_DIR / "pedestal" / "assembly.xml").exists(),
                                 reason="submodule third_party/openarm_mujoco is not checked out")


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    b = SceneBundle(tmp_path_factory.mktemp("r2s") / "tabletop").create()
    dispatch.run(b, "capture.synthetic", {"n_frames": 4, "width": 160, "height": 120})
    for p in ("assets.truth", "physics.truth", "curate.truth", "export.mujoco_urdf"):
        dispatch.run(b, p)
    dispatch.run(b, "robot.openarm", {"reach_step_m": 0.3, "settle_s": 0.2, "view_size": 64})
    return b


@pytest.fixture(scope="module")
def failed(scene):
    """A first try that misses: the object stands 8 cm from the place of the scan (seed 1)."""
    w, stale, _ = R.begin(scene.stage_dir("robot"), 1, 0.08)
    plan = R.plan_pick(w, stale)
    R.grasp(w, plan)
    return w, plan, R.verify(w)


@needs_robot
def test_the_object_moves_by_the_given_distance(scene):
    w, stale, _ = R.begin(scene.stage_dir("robot"), 3, 0.06)
    assert np.linalg.norm(R.look(w, 0.0, None).center - stale.center) == pytest.approx(0.06, abs=2e-3)
    assert R.tilt_deg(w) < 1.0


@needs_robot
def test_a_fork_does_not_touch_the_failed_state(failed):
    w, plan, _ = failed
    before = w.d.qpos.copy()
    f = w.fork()
    assert np.array_equal(f.d.qpos, before) and np.array_equal(f.ctrl, w.ctrl)
    R.retreat(f)
    assert np.array_equal(w.d.qpos, before) and not np.array_equal(f.d.qpos, before)


@needs_robot
def test_recovery_solves_a_case_that_a_blind_repeat_does_not(failed):
    w, plan, first = failed
    assert not first["success"] and first["failure"] == "missed"
    blind = R.recover(w.fork(), "repeat", first["failure"], plan)
    skill = R.recover(w.fork(), "skill", first["failure"], plan)
    assert [r["success"] for r in blind] == [False, False]
    assert skill[-1]["success"] and skill[-1]["clean"]
    assert skill[-1]["instruction"] == f"Pick up the {w.target.replace('_', ' ')} where it stands now."
    assert skill[-1]["record"]["qpos"].shape[1] == w.m.nq


@needs_robot
def test_a_teleport_during_a_recovery_is_refused(failed):
    w = failed[0].fork()
    adr = w.m.jnt_qposadr[w.m.body(w.target).jntadr[0]]
    w.d.qpos[adr + 2] += 0.05
    with pytest.raises(A.ShortcutError):
        R.retreat(w)


@needs_robot
def test_no_skill_for_an_object_on_the_floor(failed):
    w, plan, _ = failed
    assert R.recover(w.fork(), "skill", "off_table", plan) == []


@needs_robot
def test_plugin_keeps_task_and_recovery_data_apart(scene):
    s = dispatch.run(scene, "demos.openarm_recover", {"n_episodes": 3, "shift_m": 0.08})
    out = scene.path("demos", "demos.openarm_recover") if hasattr(scene, "path") else scene.stage_dir("demos")
    rows = [json.loads(x) for x in (out / "episodes.jsonl").read_text().splitlines()]
    assert s["task"] + s["recovery"] + s["ask_a_person"] == 3 and s["recovery"] >= 1
    for r in rows:
        assert r["split"] in r["file"] and ("after" in r) == (r["split"] == "recovery")
        z = np.load(out / r["file"])
        assert len(z["time"]) == len(z["ctrl"]) == len(z["qpos"]) > 10 and np.all(np.diff(z["time"]) > 0)


def test_mcnemar_counts_only_pairs_that_differ():
    a, b = [True] * 6 + [False, True], [False] * 6 + [False, True]
    assert B.mcnemar(a, b) == {"only_a": 6, "only_b": 0, "p": pytest.approx(2 / 2 ** 6)}
    assert B.mcnemar([True], [True])["p"] == 1.0


def test_summary_counts_an_episode_once():
    ok = {"success": True, "failure": "success", "clean": True, "tilt_deg": 0.0}
    bad = {"success": False, "failure": "missed", "clean": False, "tilt_deg": 0.0}
    rec = {"repeat@0": [bad, bad], "look@0": [bad, ok], "skill@0": [ok]}
    rows = [{"seed": 1, "shift_m": 0.0, "first": ok, "look_first": ok},
            {"seed": 2, "shift_m": 0.0, "first": bad, "look_first": ok, "recovery": rec}]
    s = B.summarize(rows)
    assert s["recovered"]["look@0"]["successes"] == 1 and s["recovered"]["look@0"]["in_first_try"] == 0
    assert s["by_shift"][0]["repeat@0"]["successes"] == 1 and s["by_shift"][0]["skill@0"]["successes"] == 2
    assert s["pairs"]["skill@0 vs repeat@0"]["only_a"] == 1
