"""Metrics against independent computations: explicit loops, a linear program, a grid search, a known Sim(3)."""
import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

from real2sim2real.benchmarks.omniworld import metrics as M


def test_abs_rel_delta_matches_a_loop():
    rng = np.random.default_rng(0)
    p, g = rng.uniform(0.5, 5, 500), rng.uniform(0.5, 5, 500)
    ar = sum(abs(a - b) / b for a, b in zip(p, g)) / len(p)
    d = sum(max(a / b, b / a) < 1.25 for a, b in zip(p, g)) / len(p)
    assert M.abs_rel_delta(p, g) == pytest.approx((ar, d), abs=1e-12)


def test_scale_l1_is_the_l1_minimum():
    # Grid search of the L1 objective; the minimum of a piecewise linear function lies at a ratio g/p.
    rng = np.random.default_rng(1)
    p = rng.uniform(0.5, 5, 300)
    g = 2.7 * p * np.exp(rng.normal(0, 0.2, 300))
    g[:20] *= 5  # outliers
    s = M.scale_l1(p, g)
    cand = g / p
    best = cand[np.argmin([np.abs(c * p - g).sum() for c in cand])]
    assert np.abs(s * p - g).sum() <= np.abs(best * p - g).sum() * (1 + 1e-6)


def test_scale_shift_l1_matches_a_linear_program():
    rng = np.random.default_rng(2)
    n = 200
    p = rng.uniform(0.5, 5, n)
    g = 1.8 * p + 0.6 + rng.laplace(0, 0.1, n)
    # LP: min sum e, e >= +-(s p + t - g); variables (s, t, e_1..e_n)
    c = np.r_[0, 0, np.ones(n)]
    A = np.block([[p[:, None], np.ones((n, 1)), -np.eye(n)], [-p[:, None], -np.ones((n, 1)), -np.eye(n)]])
    b = np.r_[g, -g]
    lp = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * 2 + [(0, None)] * n)
    s, t = M.scale_shift_l1(p, g)
    assert np.abs(s * p + t - g).sum() <= lp.fun * (1 + 1e-5)


def test_per_frame_median_alignment_removes_any_scale():
    rng = np.random.default_rng(3)
    gts = [rng.uniform(1, 10, (8, 8)) for _ in range(4)]
    preds = [g * f for g, f in zip(gts, (0.1, 3.0, 7.0, 0.5))]
    masks = [np.ones_like(g, bool) for g in gts]
    r = M.evaluate_depth(preds, gts, masks, "per_frame_median")
    assert r["abs_rel"] < 1e-12 and r["delta_1_25"] == 1.0
    # One scale for the whole sequence cannot undo four different factors.
    assert M.evaluate_depth(preds, gts, masks, "scale_l1")["abs_rel"] > 0.3


def test_umeyama_recovers_a_known_sim3():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(50, 3))
    R = Rotation.from_rotvec([0.3, -0.5, 1.1]).as_matrix()
    Y = 2.5 * X @ R.T + np.array([1.0, -2.0, 0.5])
    s, R2, t = M.umeyama_sim3(X, Y)
    assert s == pytest.approx(2.5) and np.allclose(R2, R) and np.allclose(t, [1, -2, 0.5])


def test_trajectory_errors_zero_for_a_similar_path_and_known_rpe():
    rng = np.random.default_rng(5)
    n = 30
    gt = np.tile(np.eye(4), (n, 1, 1))
    gt[:, :3, :3] = Rotation.from_rotvec(rng.normal(0, 0.2, (n, 3))).as_matrix()
    gt[:, :3, 3] = np.cumsum(rng.normal(0, 0.1, (n, 3)), 0)
    S = np.eye(4)
    S[:3, :3] = Rotation.from_rotvec([0.1, 0.2, 0.3]).as_matrix()
    pred = np.array([S @ T for T in gt])
    pred[:, :3, 3] *= 0.25  # same path, other scale and frame
    pred[:, :3, 3] += 3.0
    e = M.trajectory_errors(pred, gt)
    assert e["ate"] < 1e-9 and e["rpe_trans"] < 1e-9 and e["rpe_rot_deg"] < 1e-5
    assert e["sim3_scale"] == pytest.approx(4.0)
