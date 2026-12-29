# SPDX-License-Identifier: Apache-2.0
"""Self-calibration from rotation homographies, error budget Jacobians, Monte Carlo, and sloped ground."""

import math

import numpy as np
import pytest

from integrations.policy_api import geometry as geo
from integrations.policy_api.cv import budget as B
from integrations.policy_api.cv import camera as cam
from integrations.policy_api.cv import focal as F

cv2 = pytest.importorskip("cv2")


@pytest.mark.parametrize("f_true,pan_deg,tilt_deg", [
    (640.0, 8.0, 0.0),
    (1000.0, 6.0, -4.0),
    (1800.0, -10.0, 5.0),
])
def test_focal_from_homography_recovers_exact_pan_tilt(f_true, pan_deg, tilt_deg):
    cx, cy = 640.0, 360.0
    k = np.array([[f_true, 0.0, cx], [0.0, f_true, cy], [0.0, 0.0, 1.0]])
    r = cam.rot_y(math.radians(pan_deg)) @ cam.rot_x(math.radians(tilt_deg))
    hmat = k @ r @ np.linalg.inv(k)
    est = F.focal_from_homography(hmat, cx, cy)
    assert est["ok"] is True
    assert est["at_edge"] is False
    assert est["f"] == pytest.approx(f_true, rel=1e-4)
    assert est["cost"] < 1e-6
    assert est["rot_deg"] == pytest.approx(cam.rotation_angle_deg(r), abs=1e-3)


def test_focal_from_homography_handles_singular_and_invalid_inputs():
    for bad in [np.zeros((3, 3)), np.full((3, 3), np.nan), np.eye(2)]:
        res = F.focal_from_homography(bad, 640.0, 360.0)
        assert res["ok"] is False and res["f"] is None
    assert math.isinf(F.rotation_cost(np.eye(3), -100.0))
    assert math.isinf(F.rotation_cost(np.zeros((3, 3)), 1000.0))


def test_pure_roll_gives_flat_rotation_cost_across_f():
    """Rotation about the optical axis gives K R_z K^-1 = R_z independent of f, so cost is 0 for every f."""
    r = cam.rot_z(math.radians(15.0))
    for f in (300.0, 1000.0, 4000.0):
        assert F.rotation_cost(r, f) < 1e-12


def test_error_budget_matches_finite_differences_and_vanishes_in_f_at_cy():
    eb_cy = F.error_budget(1000.0, 50.0, 2.0, 0.05, 10.0, 1.0, (640.0, 360.0), sigma_v_px=0.0)
    assert eb_cy["sigma_Y_terms_m"]["focal"] == pytest.approx(0.0, abs=1e-12)
    assert eb_cy["dominant_Y"] == "pitch"

    # Above-horizon pixel returns above_horizon=True cleanly.
    eb_sky = F.error_budget(1000.0, 50.0, 2.0, 0.05, 5.0, 1.0, (640.0, 100.0))
    assert eb_sky["above_horizon"] is True

    # Verify linear Jacobian budget against central finite differences on pixel_to_ground.
    f, h, p_deg, u, v = 1000.0, 2.0, 15.0, 820.0, 520.0
    sf, sh, sp_deg, sv = 25.0, 0.04, 0.5, 2.0
    eb = F.error_budget(f, sf, h, sh, p_deg, sp_deg, (u, v), sigma_v_px=sv)
    eps = 1e-5
    y_p = lambda ff, hh, pp, vv: float(geo.pixel_to_ground(geo.Camera(ff, 640.0, 360.0, hh, math.radians(pp)), u, vv)[1])
    dy_f = abs((y_p(f + eps, h, p_deg, v) - y_p(f - eps, h, p_deg, v)) / (2 * eps)) * sf
    dy_h = abs((y_p(f, h + eps, p_deg, v) - y_p(f, h - eps, p_deg, v)) / (2 * eps)) * sh
    dy_p = abs((y_p(f, h, p_deg + eps, v) - y_p(f, h, p_deg - eps, v)) / (2 * eps)) * sp_deg
    dy_v = abs((y_p(f, h, p_deg, v + eps) - y_p(f, h, p_deg, v - eps)) / (2 * eps)) * sv
    assert eb["sigma_Y_terms_m"]["focal"] == pytest.approx(dy_f, rel=1e-5)
    assert eb["sigma_Y_terms_m"]["height"] == pytest.approx(dy_h, rel=1e-5)
    assert eb["sigma_Y_terms_m"]["pitch"] == pytest.approx(dy_p, rel=1e-5)
    assert eb["sigma_Y_terms_m"]["pixel_row"] == pytest.approx(dy_v, rel=1e-4)


def test_monte_carlo_matches_linear_budget_in_small_noise_regime():
    eb = F.error_budget(1000.0, 10.0, 2.0, 0.02, 20.0, 0.25, (640.0, 550.0), sigma_v_px=2.0)
    mc = F.monte_carlo(1000.0, 10.0, 2.0, 0.02, 20.0, 0.25, (640.0, 550.0), n=40000, seed=0, sigma_v_px=2.0)
    assert mc["above_horizon_fraction"] == 0.0
    assert mc["Y_median_m"] == pytest.approx(eb["Y_m"], rel=5e-3)
    # 5..95 % range of a Gaussian is 2 * 1.64485 sigma.
    mc_sigma = (mc["Y_p05_p95_m"][1] - mc["Y_p05_p95_m"][0]) / (2.0 * 1.64485)
    assert mc_sigma == pytest.approx(eb["sigma_Y_m"], rel=0.05)

    # All-above-horizon returns None cleanly.
    mc_sky = F.monte_carlo(1000.0, 1.0, 2.0, 0.01, 2.0, 0.1, (640.0, 10.0), n=500)
    assert mc_sky["above_horizon_fraction"] == 1.0 and mc_sky["Y_median_m"] is None


def test_sloped_ground_forward_and_budget_run():
    c = geo.Camera(1000.0, 640.0, 360.0, 2.0, math.radians(10.0))
    _, y_flat = geo.pixel_to_ground(c, 640.0, 500.0)
    assert B.sloped_ground_forward(c, 500.0, 0.0) == pytest.approx(float(y_flat), rel=1e-12)
    # Uphill slope brings the ground intersection closer; downhill pushes it farther.
    y_up = B.sloped_ground_forward(c, 500.0, 2.0)
    y_dn = B.sloped_ground_forward(c, 500.0, -2.0)
    assert y_up < float(y_flat) < y_dn

    # Direct ray-plane check: at (0, Y_up, Y_up * tan(2 deg)), the ray passes through the point.
    z_hit = y_up * math.tan(math.radians(2.0))
    yn = (500.0 - 360.0) / 1000.0
    dy = math.cos(c.pitch) - yn * math.sin(c.pitch)
    dz = -(math.sin(c.pitch) + yn * math.cos(c.pitch))
    lam = y_up / dy
    assert 2.0 + lam * dz == pytest.approx(z_hit, abs=1e-12)

    res = B.run(mc_samples=1000)
    assert res["prototype_audit"]["sign_flipped"] is True
    assert len(res["tiers"]) == 3 * 4 * 3
    assert len(res["slope_study_10deg_2m"]) == 4
