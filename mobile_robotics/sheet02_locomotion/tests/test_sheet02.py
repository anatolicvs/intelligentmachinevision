"""Tests of sheet 02 (ours). They run against solution.py, or against exercise.py with MR_TARGET=exercise.

No test can fail by chance: the random commands only feed exact identities and a 1e-12 ODE solver.
"""

import math
import pathlib
import sys

import numpy as np
import pytest

from mobile_robotics import course

H = course.sibling(__file__, "helpers")
REPO = pathlib.Path(__file__).resolve().parents[3]
L = H.L_SHEET


def _random_commands(rng, n):
    return np.c_[rng.uniform(-0.5, 0.5, (n, 2)), rng.uniform(0.1, 6.0, n)]


# --- Ex 2: forward kinematics ------------------------------------------------------------------------

def test_ex2_straight_line(mod):
    x, y, th = mod.diffdrive(1.0, 2.0, 0.3, 0.2, 0.2, 5.0, L)
    assert (x, y, th) == pytest.approx((1.0 + math.cos(0.3), 2.0 + math.sin(0.3), 0.3))


def test_ex2_turn_on_the_spot(mod):
    x, y, th = mod.diffdrive(1.0, 2.0, 0.3, -0.1, 0.1, 2.0, L)
    assert (x, y) == pytest.approx((1.0, 2.0))
    assert th == pytest.approx(0.3 + 0.2 * 2.0 / L)                     # omega = (v_r - v_l) / l = 0.4 rad/s


def test_ex2_sheet_sequence_matches_the_official_poses(mod):
    poses = mod.apply_commands(H.SEQUENCE_START, H.COMMANDS, L)
    assert poses.shape == (4, 3)
    np.testing.assert_allclose(poses[0], H.SEQUENCE_START)
    for ours, official in zip(poses[1:], H.OFFICIAL_POSES):              # solution 02 p4 prints 6 decimals
        np.testing.assert_allclose(ours, official, atol=1e-6)


def test_ex2_arc_matches_the_integral_of_the_deck(mod):
    """03-locomotion p5-6 writes the pose as integrals of v and omega. A 1e-12 ODE solver gives them independently."""
    rng = np.random.default_rng(3)
    for (v_l, v_r, t), th in zip(_random_commands(rng, 30), rng.uniform(-3, 3, 30)):
        ours = mod.diffdrive(0.4, -1.3, th, v_l, v_r, t, L)
        ref = H.ode_reference(0.4, -1.3, th, v_l, v_r, t, L)
        pos, ang = H.pose_error(ours, ref)
        assert pos < 1e-9 and ang < 1e-9


def test_ex2_near_straight_command_stays_exact(mod):
    """Trap: v_r - v_l = 1e-13. With an exact == test, the ICC formula divides by 1e-13. It loses about 1e-4 m."""
    x, y, th = mod.diffdrive(1.3, 2.1, 1.0, 0.3, 0.3 + 1e-13, 3.0, L)
    assert math.hypot(x - (1.3 + 0.9 * math.cos(1.0)), y - (2.1 + 0.9 * math.sin(1.0))) < 1e-6
    assert th == pytest.approx(1.0, abs=1e-9)


def test_ex2_rates_match_lime_lab(mod):
    """Reuse check: isaac-sim/lime_lab/kinematics.py:47 diff_drive_forward maps wheel speeds to (v, omega).
    With wheel_radius = 1, its wheel speeds in rad/s equal ours in m/s."""
    sys.path.insert(0, str(REPO / "isaac-sim"))
    from lime_lab.kinematics import diff_drive_forward
    rng = np.random.default_rng(4)
    t = 1e-4
    for v_l, v_r in rng.uniform(-0.5, 0.5, (10, 2)):
        v, w = diff_drive_forward(v_l, v_r, wheel_radius=1.0, wheel_base=L)
        x, y, th = mod.diffdrive(0.0, 0.0, 0.7, v_l, v_r, t, L)
        assert (th - 0.7) / t == pytest.approx(w, abs=1e-9)
        assert (x * math.cos(0.7) + y * math.sin(0.7)) / t == pytest.approx(v, abs=1e-6)


# --- Ex 1: commands between two poses ------------------------------------------------------------------

def test_ex1_one_command_cannot_reach_the_goal(mod):
    """A command that keeps the goal heading turns by 0 or a full turn. Then x stays 1.0 m and never reaches 1.5 m."""
    for v in (-0.3, 0.1, 0.4):
        for turns in (0, 1, -1, 2):
            omega = 2.0 * math.pi * turns / 5.0                          # a full turn in 5 s, or none
            v_l, v_r = v - 0.5 * omega * L, v + 0.5 * omega * L
            x, y, _ = mod.diffdrive(*H.START, v_l, v_r, 5.0, L)
            assert x == pytest.approx(H.START[0], abs=1e-9)


def test_ex1_chord_points_along_the_mean_heading(mod):
    """The lemma behind Ex 1 (README): one command moves the robot along the heading theta + dtheta / 2."""
    rng = np.random.default_rng(5)
    for v_l, v_r, t in _random_commands(rng, 30):
        x, y, th = mod.diffdrive(0.0, 0.0, 0.2, v_l, v_r, t, L)
        mid = 0.2 + 0.5 * (th - 0.2)
        assert abs(x * math.sin(mid) - y * math.cos(mid)) < 1e-10        # cross product with the mean heading


@pytest.mark.parametrize("u", [0.0, 0.1, 0.25, 0.4, 0.5])
def test_ex1_two_half_circles_reach_the_goal(mod, u):
    cmds = mod.two_arc_commands(u, H.D, H.V_MAX, L)
    assert len(cmds) == 2
    pos, ang = H.pose_error(mod.apply_commands(H.START, cmds, L)[-1], H.GOAL)
    assert pos < 1e-9 and ang < 1e-9
    assert mod.path_length(cmds) == pytest.approx(math.pi * H.D / 2)     # pi / 4 for every u in [0, d]
    speeds = np.abs(np.array(cmds)[:, :2])
    assert speeds.max() == pytest.approx(H.V_MAX) and (speeds <= H.V_MAX + 1e-12).all()


@pytest.mark.parametrize("u", [-0.2, 0.8])
def test_ex1_an_overshoot_is_longer(mod, u):
    cmds = mod.two_arc_commands(u, H.D, H.V_MAX, L)
    pos, ang = H.pose_error(mod.apply_commands(H.START, cmds, L)[-1], H.GOAL)
    assert pos < 1e-9 and ang < 1e-9
    assert mod.path_length(cmds) == pytest.approx(math.pi * (abs(u) + abs(H.D - u)) / 2)
    assert mod.path_length(cmds) > math.pi * H.D / 2 + 0.1


def test_ex1_turn_drive_turn(mod):
    v = H.V_MAX
    cmds = mod.turn_drive_turn_commands(H.D, v, L)
    t_turn = math.pi * L / (4 * v)                                        # solution 02 p2: pi l / (4 v)
    np.testing.assert_allclose(cmds, [(v, -v, t_turn), (v, v, H.D / v), (-v, v, t_turn)])
    pos, ang = H.pose_error(mod.apply_commands(H.START, cmds, L)[-1], H.GOAL)
    assert pos < 1e-9 and ang < 1e-9
    assert mod.path_length(cmds) == pytest.approx(H.D)


# --- Extension: Euler integration ----------------------------------------------------------------------

def test_extension_euler_is_first_order(mod):
    exact = mod.diffdrive(1.5, 2.9, 1.170796, 0.2, 0.0, 2.0, L)          # c3, the only arc of the sheet
    e1 = H.pose_error(mod.euler_diffdrive(1.5, 2.9, 1.170796, 0.2, 0.0, 2.0, L, 0.01), exact)[0]
    e2 = H.pose_error(mod.euler_diffdrive(1.5, 2.9, 1.170796, 0.2, 0.0, 2.0, L, 0.001), exact)[0]
    assert 8.0 < e1 / e2 < 12.0                                           # 10 times smaller dt, 10 times smaller error
    for v_l, v_r in ((0.3, 0.3), (0.1, -0.1)):                            # c1 and c2: Euler is exact
        e = H.pose_error(mod.euler_diffdrive(1.5, 2.0, 0.5, v_l, v_r, 3.0, L, 0.5),
                         mod.diffdrive(1.5, 2.0, 0.5, v_l, v_r, 3.0, L))
        assert max(e) < 1e-12


# --- Extension: potential field --------------------------------------------------------------------------

def test_extension_force_is_minus_the_gradient(mod):
    rng = np.random.default_rng(6)
    pts = rng.uniform(0.0, 10.0, (200, 2))
    pts = [p for p in pts if H.clearance(p, H.CUP) > 0.1][:30]
    h = 1e-6
    for p in pts:
        grad = [(mod.potential(p + h * e, H.PF_GOAL, H.CUP) - mod.potential(p - h * e, H.PF_GOAL, H.CUP)) / (2 * h)
                for e in np.eye(2)]
        np.testing.assert_allclose(mod.force(p, H.PF_GOAL, H.CUP), -np.array(grad), rtol=1e-5, atol=1e-5)
    far = np.array([1.0, 9.0])                                            # no wall within d0: attraction only
    assert mod.potential(far, H.PF_GOAL, H.CUP) == pytest.approx(0.5 * (7.5 ** 2 + 4.0 ** 2))


def test_extension_one_start_passes_one_start_is_trapped(mod):
    path, reached = mod.follow_field(H.PF_START_PASS, H.PF_GOAL, H.CUP)
    assert reached and np.linalg.norm(path[-1] - np.array(H.PF_GOAL)) < H.TOL
    np.testing.assert_allclose(path[0], H.PF_START_PASS)
    path, reached = mod.follow_field(H.PF_START_TRAP, H.PF_GOAL, H.CUP)
    end = path[-1]
    assert not reached and np.linalg.norm(end - np.array(H.PF_GOAL)) > 2.0
    assert 3.5 < end[0] < 6.0 and 3.5 < end[1] < 6.5                     # inside the cup
    assert H.ring_is_higher(lambda q: mod.potential(q, H.PF_GOAL, H.CUP), end)   # a true local minimum of U


# --- Helpers (no task needed) -------------------------------------------------------------------------

def test_ode_reference_drives_a_quarter_circle():
    x, y, th = H.ode_reference(0.0, 0.0, 0.0, 0.0, 0.5 * math.pi / 2, 1.0, 0.5)   # R = l/2: pivot on the left wheel
    assert (x, y, th) == pytest.approx((0.25, 0.25, math.pi / 2), abs=1e-10)
