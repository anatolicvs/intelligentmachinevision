"""Tests of the engine benchmark that need no GPU. Run in the core or the nabla environment."""
from __future__ import annotations

import numpy as np
import pytest

from real2sim2real.benchmarks.nabla import calibrate, engines, run, scenes

mujoco = pytest.importorskip("mujoco")
XML = """<mujoco><option timestep="0.002" cone="elliptic"/><worldbody>
<body name="table"><geom name="table" type="box" size="1 1 .05" pos="0 0 -.05"/></body>
<body name="box" pos="0 0 .031"><freejoint/><geom name="box" type="box" size=".04 .03 .03" density="500"/></body>
</worldbody><contact><pair geom1="table" geom2="box" friction="0.4 0.4 0.005 0.0001 0.0001"/></contact></mujoco>"""


@pytest.fixture()
def model():
    return mujoco.MjModel.from_xml_string(XML)


def test_file_names_become_absolute(tmp_path):
    (tmp_path / "scene.xml").write_text('<mujoco><compiler meshdir="m"/><asset><mesh file="a.obj"/></asset></mujoco>')
    assert str(tmp_path / "m/a.obj") in scenes.absolute_xml(tmp_path / "scene.xml")


def test_states_are_repeatable_and_distinct(model):
    a, b = (scenes.start_states(model, 32, rollouts=8, steps=20) for _ in range(2))
    assert np.array_equal(a.qpos, b.qpos) and len(np.unique(a.qvel, axis=0)) == 32


def test_reference_does_not_depend_on_threads(model):
    s = scenes.start_states(model, 16, rollouts=8, steps=20)
    one, four = (scenes.reference_step(model, s, 10, threads=n) for n in (1, 4))
    assert np.array_equal(one[1], four[1]) and one[2] == four[2] and one[2][0] >= 1


def test_converged_leaves_the_model_alone(model):
    before = model.opt.tolerance
    assert scenes.converged(model).opt.tolerance < before and model.opt.tolerance == before


def test_slide_stops_at_the_coulomb_distance(model):
    d = mujoco.MjData(model)
    pairs, v, mu = calibrate.object_pairs(model, "box"), 1.0, 0.5
    path = calibrate.slide(model, d, 0, 0, pairs, mu, np.array([v, 0, 0]), model.qpos0.copy(), 10)
    assert path[-1, 0] == pytest.approx(v ** 2 / (2 * mu * 9.81), rel=0.05)


def test_error_floor():
    assert engines.rel_error(np.array([[1e-6]]), np.array([[0.0]]), 0.05)[0] == pytest.approx(2e-5)


def test_table_ratios():
    records = [{"scene": "a", "engine": e, "nv": 4, "forward_s": {"64": t}} for e, t in (("mujoco", 4.0), ("mujoco_warp", 2.0))]
    records.append({"scene": "a", "engine": "nabla", "forward_s": {"64": 1.0}, "forward_backward_s": {"64": 2.0}})
    row = run.summarize(records)[0]
    assert (row["nabla_over_mujoco"], row["nabla_over_mujoco_warp"], row["nabla_with_gradient_steps_per_s"]) == (4.0, 2.0, 32.0)
    assert row["mujoco_gradients_per_s"] == 64 / 4.0 / 8
