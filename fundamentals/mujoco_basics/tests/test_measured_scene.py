"""Checks of measured_scene.py (ours): each line of the scene file has the effect that the README states. CPU only."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from measured_scene import SLAB, TIN_MASS, leave_alone, scene_xml  # noqa: E402

ROOM = ((0.1, -0.2), (0.4, 0.7), 0.75, (0.1, 0.2))


def test_the_upper_face_of_the_table_has_the_measured_height():
    m = mujoco.MjModel.from_xml_string(scene_xml(*ROOM))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert d.geom("table_top").xpos[2] + m.geom("table_top").size[2] == pytest.approx(0.75)
    assert m.geom("table_top").size[2] == SLAB


def test_a_tin_that_starts_on_the_table_stays_and_the_table_carries_its_weight():
    r = leave_alone(scene_xml(*ROOM))
    assert r["moved_mm"] < 0.1
    assert r["weight_N"] == pytest.approx(TIN_MASS * 9.81)
    assert r["table_pushes_N"] == pytest.approx(r["weight_N"], rel=0.01)


def test_a_tin_that_starts_inside_the_table_is_pushed_out():
    r = leave_alone(scene_xml(*ROOM, gap=-0.005))
    assert r["highest_mm"] > -0.1
    assert r["end_mm"] == pytest.approx(0, abs=0.1)


def test_without_the_free_joint_the_tin_hangs_in_the_air():
    free, fixed = (leave_alone(scene_xml(*ROOM, gap=0.02, free=f)) for f in (True, False))
    assert free["degrees_of_freedom"] == 6 and free["end_mm"] == pytest.approx(0, abs=0.1)
    assert fixed["degrees_of_freedom"] == 0 and fixed["end_mm"] == pytest.approx(20)
