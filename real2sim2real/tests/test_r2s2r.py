"""Gates, qualification, robustness variants, looks and claim arithmetic of real2sim2real/r2s2r."""
import json
import os

import numpy as np
import pytest

from real2sim2real.plugins import qualify as Q
from real2sim2real.r2s2r import claims, gates, relook, robustness

os.environ.setdefault("MUJOCO_GL", "egl")


def scene(tmp_path, half=(0.025, 0.02, 0.05), mass=0.3, mu=0.6, z=None, name="scene.xml"):
    """One box on a table, in the format of the exporter: a visual geom and a collision geom."""
    z = half[2] if z is None else z
    size = " ".join(map(str, half))
    p = tmp_path / name
    p.write_text(f"""<mujoco><compiler angle="radian"/><option timestep="0.002" cone="elliptic"/>
<asset><material name="paint" rgba="1 0 0 1"/></asset><worldbody>
<body name="table" pos="0 0 -0.02"><geom name="table_c00" type="box" size="0.5 0.5 0.02"/></body>
<body name="tin" pos="0.1 0.2 {z}" quat="0.9238795 0 0 0.3826834"><freejoint/>
<geom name="tin_visual" type="box" size="{size}" material="paint" contype="0" conaffinity="0" mass="0"/>
<geom name="tin_c00" type="box" size="{size}" mass="{mass}" friction="{mu} 0.005 0.0001"/></body>
</worldbody></mujoco>""")
    return p


def test_a_good_object_passes_and_the_jaws_follow_its_sides(tmp_path):
    r = gates.qualify_object(scene(tmp_path), "tin", required=True)
    assert r["status"] == "PASS" and r["grip_axes"] == [0, 1] and r["grips_passed"] == 12
    # the box stands at 45 degrees; jaws along the world axes would measure 64 mm on both sides
    assert sorted({round(g["width_mm"]) for g in r["grips"]}) == [40, 50]


@pytest.mark.parametrize("defect", [{"mass": 8.0}, {"half": (0.05, 0.06, 0.05)}])
def test_a_defect_fails_the_grip_only_when_the_grip_is_required(tmp_path, defect):
    p = scene(tmp_path, **defect)
    assert gates.qualify_object(p, "tin", required=True)["status"] == "REWORK"
    assert gates.qualify_object(p, "tin", required=False)["status"] == "PASS"


def test_controls_without_force_and_without_friction_do_not_lift(tmp_path):
    root = gates.fixture(scene(tmp_path), "tin")
    assert not gates.grip(root, "tin", 0, 0.48, 0.0)["passed"]
    assert not gates.grip(root, "tin", 0, 0.48, 8.0, jaw_friction=0.02, object_friction=0.02)["passed"]
    # MuJoCo takes the larger friction of the pair: a slippery object alone changes nothing
    r = gates.grip(root, "tin", 0, 0.48, 8.0, object_friction=0.02)
    assert r["passed"] and r["pair_friction"] == gates.JAW_FRICTION


def test_the_fixture_needs_a_free_body(tmp_path):
    with pytest.raises(ValueError, match="no free body"):
        gates.fixture(scene(tmp_path), "table")


class _Bundle:
    def __init__(self, root):
        self.root = root

    def stage_dir(self, stage, name=None):
        d = self.root / stage
        if not d.exists():
            raise FileNotFoundError(stage)
        return d


def _exported(tmp_path, monkeypatch, role="target", **kw):
    (tmp_path / "export" / "simulation_mujoco").mkdir(parents=True)
    xml = scene(tmp_path / "export" / "simulation_mujoco", **kw)
    (tmp_path / "export" / "sim_curation.json").write_text(json.dumps(
        {"objects": [{"id": "tin", "sim_role": "Movable", "task_role": role}, {"id": "table", "sim_role": "Fixed"}]}))
    monkeypatch.setattr(Q, "SceneBundle", _Bundle)
    return xml


def test_require_pass_refuses_missing_changed_and_failed_scenes(tmp_path, monkeypatch):
    xml = _exported(tmp_path, monkeypatch)
    with pytest.raises(Q.NotQualified, match="run the plugin"):
        Q.require_pass(tmp_path)
    assert Q.qualify(tmp_path, tmp_path / "qualify", {"workers": 1})["status"] == "PASS"
    assert Q.require_pass(tmp_path)["status"] == "PASS"
    xml.write_text(xml.read_text().replace('mass="0.3"', 'mass="8"'))
    with pytest.raises(Q.NotQualified, match="changed after"):
        Q.require_pass(tmp_path)
    assert Q.qualify(tmp_path, tmp_path / "qualify", {"workers": 1})["status"] == "REWORK"
    with pytest.raises(Q.NotQualified, match="REWORK"):
        Q.require_pass(tmp_path)


@pytest.mark.parametrize("gap,status", [(0.0005, "PASS"), (0.003, "REWORK")])
def test_the_placement_gap_passes_and_a_floating_object_does_not(tmp_path, monkeypatch, gap, status):
    _exported(tmp_path, monkeypatch, z=0.05 + gap)
    r = Q.qualify(tmp_path, tmp_path / "qualify", {"workers": 1})
    assert r["status"] == status and (status == "PASS" or r["reasons"] == ["tin settle"])


def test_a_scene_without_a_target_is_not_a_pass(tmp_path, monkeypatch):
    _exported(tmp_path, monkeypatch, role="distractor")
    assert Q.qualify(tmp_path, tmp_path / "qualify", {"workers": 1})["status"] == "REWORK"


def test_variants_change_what_they_name_and_nothing_else(tmp_path):
    import mujoco
    def model():
        return mujoco.MjModel.from_xml_path(str(scene(tmp_path)))
    a, b = model(), model()
    robustness.apply(b, {"mass": 1.25, "object_mu": 0.5, "step": 0.5}, [])
    t = b.body("tin").id
    assert np.allclose(b.body_mass[t], 1.25 * a.body_mass[t]) and np.allclose(b.body_inertia[t], 1.25 * a.body_inertia[t])
    assert b.geom("tin_c00").friction[0] == 0.5 * a.geom("tin_c00").friction[0]
    assert b.geom("table_c00").friction[0] == a.geom("table_c00").friction[0] and b.opt.timestep == 0.001
    d = mujoco.MjData(a)
    q = d.qpos.copy()
    robustness.shift(a, d, 1)
    assert np.isclose(np.linalg.norm(d.qpos[:3] - q[:3]), 0.002) and d.qpos[2] == q[2]
    assert np.isclose(np.linalg.norm(d.qpos[3:7]), 1)


def test_looks_keep_the_splits_apart():
    import colorsys
    def hue(x):
        return colorsys.rgb_to_hsv(*x["support"])[0]
    train = [relook.sample_look(np.random.default_rng(i)) for i in range(400)]
    share = np.mean([x["split"] == "clean" for x in train])
    assert 0.2 < share < 0.4
    assert max(hue(x) for x in train if x["split"] == "train") < relook.HELD_OUT_HUES[0][0]
    ood = [relook.sample_look(np.random.default_rng(i), "ood") for i in range(50)]
    assert min(hue(x) for x in ood) >= relook.HELD_OUT_HUES[0][0] - 1e-9
    assert relook.sample_look(np.random.default_rng(3)) == relook.sample_look(np.random.default_rng(3))


def test_published_rates_are_whole_numbers_of_trials():
    for p, ks in claims.ROBOT.items():
        assert [round(100 * k / n, 1) for k, n in zip(ks, claims.TRIALS)] == list(claims.RATES[p])
    for ks, key in ((claims.SIM_1200, "sim"), (claims.TELEOP_180, "teleop")):
        assert [round(100 * k / n, 1) for k, n in zip(ks, claims.TELEOP_TRIALS)] == list(claims.RATES_T4[key])


def test_fisher_and_gate_size():
    assert np.isclose(claims.fisher(3, 4, 1, 4), 34 / 70)  # Fisher's tea tasting table, two-sided: 0.4857
    assert claims.fisher(5, 10, 5, 10) == 1.0
    n = claims.trials_for_gate(0.95)
    assert claims.wilson(n, n)[0] >= 0.95 > claims.wilson(n - 1, n - 1)[0]


def test_a_look_is_undone_and_never_moves_a_camera(tmp_path):
    import mujoco
    m = mujoco.MjModel.from_xml_string("""<mujoco><asset><material name="p" rgba="1 0 0 1"/></asset><worldbody>
<light pos="0 0 2"/><camera name="exterior" pos="0 -1 1" xyaxes="1 0 0 0 0.7 0.7"/>
<body name="table"><geom name="t" type="box" size=".5 .5 .02" group="2" rgba=".5 .4 .3 1"/></body>
<body name="tin" pos="0 0 .1"><freejoint/><geom name="o" type="box" size=".03 .03 .05" material="p"/></body>
</worldbody></mujoco>""")
    try:
        looks = relook.Looks(m, ["table"], ("exterior",), 64)
    except Exception as e:
        pytest.skip(f"no renderer: {e}")
    before, cam = looks.draw(m.qpos0)[0], m.cam_pos.copy()
    looks.set(relook.sample_look(np.random.default_rng(1), "ood"))
    changed = looks.draw(m.qpos0)[0]
    looks.set({"split": "clean"})
    assert not np.array_equal(before, changed) and np.array_equal(before, looks.draw(m.qpos0)[0])
    assert np.array_equal(cam, m.cam_pos)
    looks.close()


def test_each_policy_meets_the_same_looks():
    from real2sim2real.r2s2r.look_eval import eval_look
    for split in ("clean", "train", "ood"):
        looks = [eval_look(split, s) for s in range(1000, 1050)]
        assert looks == [eval_look(split, s) for s in range(1000, 1050)]
        assert {x["split"] for x in looks} == {split}


def test_paired_and_grouped_tests_by_hand():
    from real2sim2real.r2s2r.look_compare import mcnemar, permutation
    assert mcnemar(0, 0) == 1.0 and mcnemar(5, 5) == 1.0
    assert abs(mcnemar(0, 6) - 2 / 64) < 1e-12
    # Four runs against four runs, fully apart: 2 of the 70 ways to deal them give a gap this large.
    assert abs(permutation([9, 8, 7, 6], [1, 2, 3, 4]) - 2 / 70) < 1e-12
    assert permutation([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0


def test_a_value_that_stands_still_becomes_an_outlier():
    from real2sim2real.r2s2r.norm_check import HORIZON, WIDTH, check
    state, actions = np.zeros((50, 2)), np.zeros((50, 2))
    actions[:, 1] = np.linspace(-1, 1, 50)  # a joint that moves
    actions[20, 0] = 1e-3                   # a base that stands still, pushed by 1 mm once
    q01, q99 = np.array([-1e-5, -1.0]), np.array([1e-5, 1.0])
    r = check([(actions, state)], q01, q99, delta_dims=0)
    assert r["outlier_dims"] == [0] and r["outlier_episodes"] == 1
    assert r["outlier_frames"] == HORIZON  # frame 20 is part of ten action chunks
    z = 2 * (1e-3 + 1e-5) / (2e-5 + 1e-6) - 1
    assert abs(r["extra_loss"] - HORIZON * z ** 2 / (HORIZON * WIDTH) / 50) < 1e-9
    # A lower limit of 1 cm for the range removes the outlier.
    assert check([(actions, state)], np.array([-5e-3, -1.0]), np.array([5e-3, 1.0]), 0)["outlier_frames"] == 0


def test_the_last_chunk_repeats_the_last_action():
    from real2sim2real.r2s2r.norm_check import chunks
    a, s = np.arange(12.0)[:, None], np.ones((12, 1))
    c = chunks(a, s, delta_dims=1)
    assert c.shape == (12, 10, 1) and c[0, :, 0].tolist() == list(range(-1, 9)) and set(c[-1, :, 0]) == {10.0}
