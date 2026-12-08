"""Approach angles of fixed_track_check.py.

    python -m pytest -q integrations/drone_mujoco/rl/tests/test_fixed_track_check.py
"""

import pytest

from integrations.drone_mujoco.rl.fixed_track_check import (
    approach_angles,
    random_track_share,
)
from integrations.drone_mujoco.scene import course as C


def test_fixed_track_angles():
    assert approach_angles(C.gate_layout("fixed", True)) == pytest.approx([15.0, 46.7, 76.0], abs=0.05)
    assert approach_angles(C.gate_layout("fixed", False))[0] == pytest.approx(0.0, abs=1e-9)


def test_random_track_share_is_monotone():
    share = random_track_share(n=200, thresholds=(30, 60))
    assert share["share_any_gate"]["30"] >= share["share_any_gate"]["60"]
    assert share["share_any_gate"]["30"] >= share["share_last_gate"]["30"]
