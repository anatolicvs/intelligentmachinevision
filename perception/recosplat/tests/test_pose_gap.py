"""Assembly errors and the shift signal of render-and-compare."""

import math

import numpy as np
import pytest

from perception.recosplat import pose_gap as P


def test_rotation_is_a_rotation():
    R = P.rotation([1.0, -2.0, 0.5], 33.0)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert math.degrees(math.acos((np.trace(R) - 1) / 2)) == pytest.approx(33.0)


def test_perturb_has_its_error_in_the_camera_frame():
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = P.rotation([0, 0, 1], 40.0), [1.0, 2.0, 3.0]
    E = np.linalg.inv(T) @ P.perturb(T, [0, 1, 0], 2.0, [0.1, 0, 0])
    np.testing.assert_allclose(E[:3, 3], [0.1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(E[:3, :3], P.rotation([0, 1, 0], 2.0), atol=1e-12)


@pytest.mark.parametrize("degrees, step", [(0.2, 0.0), (1.0, 0.0), (0.0, 0.03), (0.5, 0.02)])
def test_first_order_shift(degrees, step):
    x = np.array([[0.0, 0.0, 2.5]])
    used = P.perturb(np.eye(4), [0, 1, 0], degrees, [step, 0, 0])
    exact = P.pixel_shift(np.eye(4), used, x, 194.0, 224)[0]
    assert exact == pytest.approx(P.pixel_shift_bound(194.0, degrees, step, 2.5), rel=2e-3)


def test_no_error_no_shift():
    T = P.perturb(np.eye(4), [1, 1, 0], 20.0, [1, 2, 3])
    x = np.random.default_rng(0).uniform([-1, -1, 1], [1, 1, 5], (50, 3))
    assert P.pixel_shift(T, T, x, 194.0, 224).max() < 1e-9


def test_fourier_shift_equals_roll():
    img = P.texture(64, seed=1)
    np.testing.assert_allclose(P.shifted(img, 3, -2), np.roll(img, (2, -3), (0, 1)), atol=1e-10)


def test_psnr_falls_about_six_db_for_each_doubling():
    img = P.texture(seed=0)
    v = [P.psnr_of_shift(img, d) for d in (0.25, 0.5, 1.0)]
    assert v[0] - v[1] == pytest.approx(6.0, abs=0.3) and v[1] - v[2] == pytest.approx(6.0, abs=0.5)


@pytest.mark.parametrize("d", [(0.3, -0.2), (2.0, 1.0), (-4.0, 3.0)])
def test_the_pair_shows_the_shift(d):
    """Also with an error of 5 % of the colour range in the render."""
    img = P.texture(seed=2)
    render = P.shifted(img, *d) + np.random.default_rng(0).normal(0, 0.05, img.shape)
    assert np.linalg.norm(P.estimate_shift(render, img) - d) < 0.05


def test_the_pair_is_silent_without_an_error():
    img = P.texture(seed=3)
    assert np.linalg.norm(P.estimate_shift(img, img)) < 1e-9
