"""Tests of sheet 01 (ours). They run against solution.py, or against exercise.py with MR_TARGET=exercise.

No test draws random numbers that can fail: the random poses only feed exact identities.
"""

import importlib.util
import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from mobile_robotics import course  # noqa: E402

H = course.sibling(__file__, "helpers")
REPO = pathlib.Path(__file__).resolve().parents[3]


def _random_poses(rng, n):
    return np.c_[rng.uniform(-5, 5, (n, 2)), rng.uniform(-math.pi, math.pi, n)]


# --- Ex 1 -------------------------------------------------------------------------------------------

def test_ex1_se2_is_a_rigid_motion(mod):
    T = mod.se2(1.0, 2.0, 0.7)
    R = T[:2, :2]
    np.testing.assert_allclose(R.T @ R, np.eye(2), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0)
    np.testing.assert_allclose(T[2], [0.0, 0.0, 1.0])
    np.testing.assert_allclose(T[:2, 2], [1.0, 2.0])
    np.testing.assert_allclose(R[:, 0], [math.cos(0.7), math.sin(0.7)])   # x axis of the frame, turned by theta


def test_ex1_our_example_numbers(mod):
    """README Ex 1: x1 = (2, 1, pi/2), x2 = (4, 2, pi), l = (1, 0) in the frame of x1. You can check each by hand."""
    T1, T2 = mod.se2(*H.EXAMPLE_X1), mod.se2(*H.EXAMPLE_X2)
    np.testing.assert_allclose(mod.to_global(T1, H.EXAMPLE_L), [2.0, 2.0], atol=1e-12)       # (a)
    np.testing.assert_allclose(mod.to_local(T1, [2.0, 2.0]), [1.0, 0.0], atol=1e-12)         # (b)
    np.testing.assert_allclose(mod.relative(T1, T2), mod.se2(1.0, -2.0, math.pi / 2), atol=1e-12)   # (c)
    np.testing.assert_allclose(mod.landmark_in_frame2(T1, T2, H.EXAMPLE_L), [2.0, 0.0], atol=1e-12)  # (d)


def test_ex1_identities_on_random_poses(mod):
    rng = np.random.default_rng(1)
    poses, other, marks = _random_poses(rng, 50), _random_poses(rng, 50), rng.uniform(-5, 5, (50, 2))
    for p, q, l in zip(poses, other, marks):
        T1, T2 = mod.se2(*p), mod.se2(*q)
        np.testing.assert_allclose(mod.to_local(T1, mod.to_global(T1, l)), l, atol=1e-10)
        np.testing.assert_allclose(T1 @ mod.relative(T1, T2), T2, atol=1e-10)
        np.testing.assert_allclose(mod.landmark_in_frame2(T1, T2, l), mod.to_local(T2, mod.to_global(T1, l)),
                                   atol=1e-10)
    T1 = mod.se2(*poses[0])
    out = mod.to_global(T1, marks)                      # many landmarks at once: shape (n, 2) in, (n, 2) out
    assert out.shape == marks.shape
    np.testing.assert_allclose(out[3], mod.to_global(T1, marks[3]), atol=1e-12)


def test_ex1_invert_is_closed_form(mod, monkeypatch):
    T = mod.se2(-1.5, 0.3, 2.2)
    expected = np.linalg.inv(T)

    def no_inv(*args, **kwargs):
        raise AssertionError("use R^T and -R^T t, not np.linalg.inv")

    monkeypatch.setattr(np.linalg, "inv", no_inv)
    Ti = mod.invert(T)
    np.testing.assert_allclose(Ti, expected, atol=1e-12)
    np.testing.assert_allclose(Ti @ T, np.eye(3), atol=1e-12)


def test_ex1_agrees_with_pora_slam_utils(mod):
    """Reuse check: third_party/pora-exercises/ch14/slam_utils.py:43 se2_between works on pose vectors, we work on matrices."""
    path = REPO / "pora_solutions" / "ch14" / "slam_utils.py"
    if not path.is_file():  # the public copy has only the submodule, with the same file
        path = REPO / "third_party" / "pora-exercises" / "ch14" / "slam_utils.py"
    if not path.is_file():
        pytest.skip("PoRA ch14/slam_utils.py missing: git submodule update --init --depth 1 third_party/pora-exercises")
    spec = importlib.util.spec_from_file_location("pora_slam_utils_for_sheet01", path)
    slam_utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(slam_utils)
    rng = np.random.default_rng(2)
    for a, b in zip(_random_poses(rng, 20), _random_poses(rng, 20)):
        np.testing.assert_allclose(mod.relative(mod.se2(*a), mod.se2(*b)), mod.se2(*slam_utils.se2_between(a, b)),
                                   atol=1e-10)


# --- Ex 2 -------------------------------------------------------------------------------------------

def test_ex2_beam_angles_cover_the_field_of_view(mod):
    a = mod.beam_angles(361)
    assert a.shape == (361,)
    assert a[0] == pytest.approx(-math.pi / 2) and a[-1] == pytest.approx(math.pi / 2)
    np.testing.assert_allclose(np.diff(a), math.pi / 360)


def test_ex2_points_in_the_laser_frame(mod):
    pts = mod.scan_to_points([1.0, 2.0, 3.0], [-math.pi / 2, 0.0, math.pi / 2])
    np.testing.assert_allclose(pts, [[0.0, -1.0], [2.0, 0.0], [0.0, 3.0]], atol=1e-12)


def test_ex2_laser_pose_matches_trigonometry(mod):
    T = mod.laser_in_world(H.ROBOT_POSE, H.LASER_MOUNT)
    x, y, theta = H.laser_pose_trig()
    np.testing.assert_allclose(T[:2, 2], [x, y], atol=1e-12)                       # (1.1414, 0.6414)
    assert float(H.wrap(math.atan2(T[1, 0], T[0, 0]) - theta)) == pytest.approx(0.0, abs=1e-12)   # 5 pi / 4
    assert x == pytest.approx(1.0 + 0.2 / math.sqrt(2)) and y == pytest.approx(0.5 + 0.2 / math.sqrt(2))


def test_ex2_world_points_land_on_the_walls(mod):
    """A synthetic scan taken from the true laser pose. Your world points must lie on the walls that made them."""
    walls = H.world_around_robot()
    ranges, angles, hit = H.synthetic_scan(walls, H.laser_pose_trig())
    seen = hit >= 0
    pts = mod.points_to_world(mod.scan_to_points(ranges[seen], angles[seen]), H.ROBOT_POSE, H.LASER_MOUNT)
    assert pts.shape == (seen.sum(), 2)
    assert H.distance_to_segments(pts, walls).max() < 1e-9
    # Control: the same scan with the flip of the mount forgotten misses the walls. So the test can see that error.
    no_flip = (H.LASER_MOUNT[0], H.LASER_MOUNT[1], 0.0)
    wrong = mod.points_to_world(mod.scan_to_points(ranges[seen], angles[seen]), H.ROBOT_POSE, no_flip)
    assert H.distance_to_segments(wrong, walls).max() > 0.5


def test_ex2_opaque_room_has_no_see_through_beam(mod):
    ranges, angles, _ = H.synthetic_scan(H.opaque_room(), (0.0, 0.0, 0.0))
    assert not mod.see_through(ranges, angles).any()


def test_ex2_see_through_finds_the_beams_that_pass_a_fence(mod):
    walls, n_room = H.fenced_room()
    ranges, angles, hit = H.synthetic_scan(walls, (0.0, 0.0, 0.0))
    truth = H.passed_fence(ranges, angles, hit, n_room)
    flags = mod.see_through(ranges, angles)
    assert truth.sum() >= 40
    assert not (flags & ~truth).any()                    # no false flag
    assert (flags & truth).sum() >= 0.9 * truth.sum()   # finds at least 90 % of the beams that passed


def test_fence_is_opaque_at_grazing_angles():
    """No task needed. A fence of square posts hides its gaps below atan(a / (s - a)) = 26.6 degrees."""
    walls, n_room = H.fenced_room(post=0.05, spacing=0.15)
    ranges, angles, hit = H.synthetic_scan(walls, (0.0, 0.0, 0.0), n_beams=3601)
    truth = H.passed_fence(ranges, angles, hit, n_room)
    cutoff = math.atan(0.05 / (0.15 - 0.05))
    assert not truth[angles < cutoff - 1e-6].any()
    for lo, hi in ((40, 55), (55, 70), (70, 85)):
        sel = (np.degrees(angles) >= lo) & (np.degrees(angles) < hi)
        expected = H.fence_open_fraction(np.radians(0.5 * (lo + hi)))
        assert truth[sel].mean() == pytest.approx(float(expected), abs=0.06)


def test_raycast_hits_a_wall_at_the_right_range():
    """No task needed: a wall x = 2 seen from the origin along 0 and 60 degrees."""
    r, hit = H.raycast(np.array([[2.0, -5.0, 2.0, 5.0]]), (0.0, 0.0), np.radians([0.0, 60.0, 180.0]))
    np.testing.assert_allclose(r[:2], [2.0, 4.0])
    assert list(hit) == [0, 0, -1]


@pytest.mark.private
def test_ex2_real_scan_sees_through_walls(mod):
    """The odd property of laserscan.dat (sheet01.pdf p2, Ex 2b), measured."""
    ranges = H.load_scan()
    angles = mod.beam_angles(len(ranges))
    pts = mod.scan_to_points(ranges, angles)
    flags = mod.see_through(ranges, angles)
    assert flags.sum() >= 60                                    # we measured 75 (figures/results.json)
    assert np.degrees(angles[flags]).min() >= 22.0              # all of them on the left side of the laser
    # Two depths along the same bearings: beams at 61 to 88 degrees end at y = 7.0 m AND at y = 8.7 m.
    sector = (np.degrees(angles) >= 61.0) & (np.degrees(angles) <= 88.0)
    assert (sector & H.line_hits(pts, 1, 7.0, 0.15)).sum() >= 10
    assert (sector & H.line_hits(pts, 1, 8.7, 0.15)).sum() >= 10


@pytest.mark.private
def test_real_scan_file_has_361_beams():
    """No task needed: the data facts that the lesson uses."""
    ranges = H.load_scan()
    assert ranges.shape == (361,)
    assert 0.5 < ranges.min() and ranges.max() < 11.0


# --- Deck 04 (lecture extension) -----------------------------------------------------------------------

def test_deck04_sonar_scan_time(mod):
    n, t_one, t_scan = mod.sonar_scan_time(15.0, 10.0, 330.0)
    assert n == 24
    assert t_one == pytest.approx(20.0 / 330.0)
    assert t_scan == pytest.approx(24 * 20.0 / 330.0)          # 1.4545 s
    assert mod.sonar_scan_time(10.0, 5.0, 340.0)[0] == 36
