"""Tests of vla/vla_lab/gr00t2_methods.py. Each test checks one statement of the GR00T 2 whitepaper or of the code.

Run (from the repository root):
  third_party/mujoco_playground/.venv/bin/python -m pytest -q vla/tests/test_gr00t2_methods.py
NumPy only. No GPU, no model weights.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

VLA_DIR = Path(__file__).resolve().parents[1]
if str(VLA_DIR) not in sys.path:
    sys.path.insert(0, str(VLA_DIR))

from vla_lab.gr00t2_methods import (  # noqa: E402
    ARM_COLORS,
    GroupRollouts,
    bootstrap_elo,
    bradley_terry_elo,
    draw_marks,
    grpo_advantages,
    project_points,
    steering_marks,
)

# --- Bradley-Terry Elo ----------------------------------------------------------------------------------------------


def test_three_wins_in_four_give_400_log10_3_elo_points():
    """Eq. 4: the maximum-likelihood strength ratio is wins / losses = 3, thus Elo_i - Elo_j = 400 log10 3."""
    comps = [(0, 1, 1.0)] * 3 + [(0, 1, 0.0)]
    elo = bradley_terry_elo(comps, 2, prior=0.0)
    assert elo[0] - elo[1] == pytest.approx(400 * np.log10(3), abs=1e-6)
    assert elo.mean() == pytest.approx(1500.0)


def test_ties_only_give_equal_scores():
    elo = bradley_terry_elo([(0, 1, 0.5), (1, 2, 0.5), (0, 2, 0.5)], 3, prior=0.0)
    assert np.allclose(elo, 1500.0)


def test_true_strengths_are_recovered_from_simulated_ab_runs():
    rng = np.random.default_rng(0)
    true_elo = np.array([1700.0, 1550.0, 1450.0, 1300.0])
    p = 10 ** ((true_elo - 1500) / 400)
    comps = []
    for _ in range(4000):
        i, j = rng.choice(4, size=2, replace=False)
        comps.append((i, j, float(rng.random() < p[i] / (p[i] + p[j]))))
    elo = bradley_terry_elo(comps, 4, prior=0.0)
    assert np.all(np.diff(elo) < 0)  # the order is right
    assert np.abs((elo - elo.mean()) - (true_elo - true_elo.mean())).max() < 25.0


def test_a_policy_without_wins_needs_the_prior():
    comps = [(0, 1, 1.0)] * 5
    with pytest.raises(ValueError):
        bradley_terry_elo(comps, 2, prior=0.0)
    elo = bradley_terry_elo(comps, 2, prior=0.1)
    assert np.isfinite(elo).all() and elo[0] > elo[1]


def test_task_bootstrap_interval_contains_the_point_estimate():
    rng = np.random.default_rng(1)
    by_task = {f"task{k}": [(0, 1, float(rng.random() < 0.7)) for _ in range(10)] for k in range(12)}
    elo, low, high = bootstrap_elo(by_task, 2, n_boot=200, seed=0)
    assert np.all(low <= elo + 1e-9) and np.all(elo <= high + 1e-9)
    assert low[0] > 1500.0  # 70 % wins over 12 tasks: policy 0 is better with 95 % confidence


# --- GRPO advantages --------------------------------------------------------------------------------------------------


def test_first_visit_uses_the_plain_leave_one_out_baseline():
    """h_g = 0 on the first visit: b_i = mean of the other returns (Eq. 12)."""
    g = GroupRollouts("start_a", np.array([1.0, 0.0, 1.0, 1.0]), np.array([4, 4, 4, 4]))
    adv, mem = grpo_advantages([g], memory={})
    raw = np.array([1 - 2 / 3, 0 - 1.0, 1 - 2 / 3, 1 - 2 / 3])
    c = 16 / np.abs(raw).sum()
    assert np.allclose(adv[0], c * raw / 4)
    assert mem["start_a"] == pytest.approx(0.75)  # first visit: m_g = mu_g (ours)


def test_memory_enters_the_baseline_with_weight_two():
    g = GroupRollouts("start_a", np.array([1.0, 0.0]), np.array([3, 5]))
    adv, mem = grpo_advantages([g], memory={"start_a": 0.5})
    b = np.array([(2 * 0.5 + 0.0) / 3, (2 * 0.5 + 1.0) / 3])
    raw = np.array([1.0, 0.0]) - b
    c = 8 / np.abs(raw).sum()
    assert np.allclose(adv[0], c * raw / np.array([3, 5]))
    assert mem["start_a"] == pytest.approx(0.25 * 0.5 + 0.75 * 0.5)  # Eq. 14 with alpha = 0.25


def test_normalization_spreads_the_batch_length_over_the_advantages():
    """Eq. 13: sum over rollouts of |A_hat| * T equals sum of T."""
    rng = np.random.default_rng(2)
    groups = [GroupRollouts(f"s{k}", rng.integers(0, 2, 6).astype(float), rng.integers(2, 9, 6)) for k in range(5)]
    adv, _ = grpo_advantages(groups, memory={})
    lhs = sum(np.sum(np.abs(a) * g.lengths) for a, g in zip(adv, groups))
    if lhs > 0:
        assert lhs == pytest.approx(sum(g.lengths.sum() for g in groups))


def test_equal_returns_give_zero_advantage():
    adv, _ = grpo_advantages([GroupRollouts("s", np.ones(4), np.full(4, 3))], memory={})
    assert np.allclose(adv[0], 0.0)


# --- Visual steering marks --------------------------------------------------------------------------------------------


def _camera():
    intrinsic = (300.0, 300.0, 160.0, 112.0)  # 320 x 224, the GR00T 2 input size (p5)
    t_cam_world = np.eye(4)
    t_cam_world[:3, 3] = [0.0, 0.0, 1.0]  # world origin 1 m in front of the camera
    return intrinsic, t_cam_world


def test_marks_come_from_close_and_open_events():
    intrinsic, t_cw = _camera()
    t = np.arange(60)
    tcp = np.c_[0.002 * t, 0.001 * t, np.zeros_like(t)].astype(float)
    closed = (t >= 10) & (t < 30) | (t >= 45)  # second grasp is never released
    steps = steering_marks(tcp, closed, intrinsic, t_cw, arm="left")
    assert len(steps) == 1
    s = steps[0]
    assert (s["t_grasp"], s["t_release"]) == (10, 30)
    assert np.allclose(s["grasp_px"], project_points(tcp[10], intrinsic, t_cw)[0])
    assert np.allclose(s["release_px"], [160 + 300 * 0.06, 112 + 300 * 0.03])


def test_draw_marks_uses_the_arm_color_at_disc_and_cross():
    intrinsic, t_cw = _camera()
    steps = [{"arm": "right", "grasp_px": [50.0, 60.0], "release_px": [200.0, 100.0], "t_grasp": 0, "t_release": 1}]
    img = draw_marks(np.zeros((224, 320, 3), dtype=np.uint8), steps)
    assert tuple(img[60, 50]) == ARM_COLORS["right"]
    assert tuple(img[100, 200]) == ARM_COLORS["right"]
    assert tuple(img[100 + 5, 200 + 5]) == (0, 0, 0)  # a cross, not a square


def test_a_mark_behind_the_camera_is_an_error():
    intrinsic, t_cw = _camera()
    with pytest.raises(ValueError):
        project_points(np.array([0.0, 0.0, -2.0]), intrinsic, t_cw)
