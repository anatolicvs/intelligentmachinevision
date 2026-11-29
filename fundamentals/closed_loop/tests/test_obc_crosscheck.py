"""Tests of the cross-checks against Murray, "Optimization-Based Control" (OBC).

Each test checks one statement of OBC, or one agreement with python-control.
Digest: third_party/_digests/obc.md.

Run (from the repository root):
  /data/dust/group/it/crystalsfirst/aytac/obc/venv/bin/python -m pytest -q fundamentals/closed_loop/tests/test_obc_crosscheck.py
  pixi run --frozen -e pora fund-test        # python-control is absent there: 3 tests skip
"""

import numpy as np
import pytest
from scipy.linalg import solve_discrete_are

from fundamentals.closed_loop import kalman, lqr
from fundamentals.closed_loop import obc_crosscheck as X
from fundamentals.closed_loop import systems as S


@pytest.fixture(scope="module")
def ct():
    """python-control. Tests that ask for it skip when it is not installed."""
    return pytest.importorskip("control")


@pytest.fixture(scope="module")
def plant():
    return X.noisy_double_integrator()


@pytest.fixture(scope="module")
def schedule():
    """Check d, computed once. It skips when isaac-sim/lime_lab is not in the working tree."""
    try:
        return X.gain_scheduling(duration=45.0)
    except ImportError as err:
        pytest.skip(f"lime_lab is not importable: {err}")


# --- a. Receding horizon: OBC Exercises 4.4 and 4.5 ----------------------------

def test_exercise_4_4_horizon_3_gives_the_gain_of_the_book_and_an_unstable_loop():
    Q, R = X.EX44_C.T @ X.EX44_C, np.eye(1)
    K = X.rhc_gain(X.EX44_A, X.EX44_B, Q, R, Q, 3)
    assert np.allclose(K, [[0.1948, 0.1168]], atol=5e-5)            # OBC page 4-29, part (c)
    assert X.spectral_radius(X.EX44_A - X.EX44_B @ K) == pytest.approx(1.931, abs=1e-3)   # part (d)


def test_exercise_4_4_smallest_stable_horizon_is_6():
    r = X.exercise_4_4(max_horizon=40)
    assert r["radius_terminal_cost_y2"][4] > 1.0                    # N = 5: unstable
    assert r["radius_terminal_cost_y2"][5] == pytest.approx(0.867, abs=1e-3)   # N = 6: stable
    assert r["smallest_stable_horizon"] == 6
    assert r["all_longer_horizons_stable"]


def test_exercise_4_4_dare_terminal_cost_is_stable_for_each_horizon():
    r = X.exercise_4_4(max_horizon=40)
    assert max(r["radius_terminal_cost_dare"]) < 1.0                # part (e) asks for N = 1 .. 5
    assert np.allclose(r["radius_terminal_cost_dare"], r["radius_dare"], atol=1e-9)
    assert r["radius_dare"] == pytest.approx(0.951, abs=1e-3)
    assert r["P_dare_error_vs_scipy"] < 1e-9


def test_exercise_4_4_e_with_the_cost_to_go_of_dlqr(ct):
    Q, R = X.EX44_C.T @ X.EX44_C, np.eye(1)
    K_dlqr, P_dlqr, _ = ct.dlqr(X.EX44_A, X.EX44_B, Q, R)
    for N in range(1, 6):
        K = X.rhc_gain(X.EX44_A, X.EX44_B, Q, R, np.asarray(P_dlqr), N)
        assert np.allclose(K, K_dlqr, atol=1e-9)
        assert X.spectral_radius(X.EX44_A - X.EX44_B @ K) < 1.0


def test_the_cvxpy_controller_applies_the_riccati_gain_when_no_limit_is_active():
    r = X.exercise_4_4_with_mpc(steps=8)
    for case in (r["terminal_cost_y2"], r["terminal_cost_dare"]):
        assert case["feasible"] and case["limits_inactive"]
        assert case["first_input_mpc"] == pytest.approx(case["first_input_riccati"], abs=1e-6)
    assert r["terminal_cost_y2"]["state_norm_end"] > 10.0           # horizon 3, cost y^2: it diverges
    assert r["terminal_cost_dare"]["state_norm_end"] < 1.0          # horizon 3, DARE cost: it converges


def test_exercise_4_5_b_condition_holds_for_the_dare_cost_and_fails_for_the_book_cost():
    A, B, Q, R = X.EX45_A, X.EX45_B, X.EX45_Q, X.EX45_R
    K, P, _ = lqr.lqr_discrete_infinite(A, B, Q, R, tol=1e-13)
    assert abs(X.clf_margin(P, A, B, Q, R)) < 1e-9                  # equality: P is the cost-to-go
    assert X.clf_margin(10.0 * P, A, B, Q, R) < 0.0                 # a larger cost still decreases
    assert X.clf_margin(0.1 * P, A, B, Q, R) > 0.0                  # a smaller cost does not
    assert X.clf_margin(X.EX45_P1, A, B, Q, R) > 0.0                # the P1 of the book does not
    near, far = np.array([0.3, -0.1]), X.EX45_X0
    assert abs((K @ near)[0]) < 1.0 < abs((K @ far)[0])
    assert abs(X.clf_decrease(P, near, A, B, Q, R, u_max=1.0)) < 1e-9   # the limit is not active
    assert X.clf_decrease(P, far, A, B, Q, R, u_max=1.0) > 0.0          # the limit is active: local only


def test_exercise_4_5_dare_cost_makes_the_result_independent_of_the_horizon():
    r = X.exercise_4_5(horizons=(1, 3), steps=12)
    dare, book = r["cases"]["P from the DARE"]["by_horizon"], r["cases"]["P1 = 0.1 I (book)"]["by_horizon"]
    assert dare["1"]["closed_loop_cost"] == pytest.approx(dare["3"]["closed_loop_cost"], rel=1e-4)
    assert dare["1"]["plan_against_real_gap"] < 1e-3                # the plan is the real path
    assert book["1"]["radius_without_limit"] == pytest.approx(1.0, abs=1e-9)   # not stable
    assert book["1"]["closed_loop_cost"] > 5.0 * dare["1"]["closed_loop_cost"]
    for case in r["cases"].values():
        for run in case["by_horizon"].values():
            assert run["closed_loop_cost"] >= dare["1"]["closed_loop_cost"] - 1e-3


# --- b. LQR ------------------------------------------------------------------------

@pytest.mark.parametrize("q", [0.5, 1.0, 4.0])
def test_lqr_continuous_gives_the_closed_form_of_example_3_4(q):
    A, B = S.DOUBLE_INTEGRATOR_A, S.DOUBLE_INTEGRATOR_B
    K, P = lqr.lqr_continuous(A, B, np.diag([q**2, 0.0]), np.eye(1))
    K_book, P_book = X.example_3_4(q)                               # OBC page 3-14
    assert np.allclose(K, K_book, atol=1e-9) and np.allclose(P, P_book, atol=1e-9)
    poles = np.linalg.eigvals(A - B @ K)
    assert np.abs(poles[0]) == pytest.approx(np.sqrt(q))            # natural frequency sqrt(q)
    assert -poles[0].real / np.abs(poles[0]) == pytest.approx(1 / np.sqrt(2))   # damping 0.707


def test_lqr_matches_python_control(ct):
    r = X.lqr_against_python_control()
    for row in r["example_3_4_continuous"]:
        assert row["K_gap_vs_control"] < 1e-9 and row["P_gap_vs_control"] < 1e-9
    for row in r["discrete"].values():
        assert row["K_gap_vs_control"] < 1e-9 and row["P_gap_vs_control"] < 1e-9
    p = r["pvtol_hover"]
    assert p["A_gap_vs_control_linearize"] < 1e-5 and p["B_gap_vs_control_linearize"] < 1e-5
    assert p["continuous_K_gap_vs_control"] < 1e-9 and p["continuous_P_gap_vs_control"] < 1e-9
    assert p["discrete_K_gap_vs_control"] < 1e-7 and p["discrete_P_gap_vs_control"] < 1e-7
    assert p["continuous_closed_loop_max_real_part"] < 0.0 and p["discrete_closed_loop_radius"] < 1.0


def test_pvtol_hover_is_an_equilibrium_of_equation_2_9():
    assert np.allclose(X.pvtol(X.PVTOL_HOVER_X, X.PVTOL_HOVER_U), 0.0)
    A, B = S.linearize(X.pvtol, X.PVTOL_HOVER_X, X.PVTOL_HOVER_U)
    assert A[3, 2] == pytest.approx(-X.PVTOL_G, abs=1e-6)           # x'' = -g theta near hover
    assert B[5, 0] == pytest.approx(X.PVTOL_ARM / X.PVTOL_J)        # theta'' = r F1 / J


# --- c. Kalman filter and LQG --------------------------------------------------------

def test_kalman_steady_state_solves_the_filter_riccati_equation(plant):
    A, F, C, Rv, Rw = (plant[k] for k in ("A", "F", "C", "Rv", "Rw"))
    ss = kalman.steady_state(A, F, C, Rv, Rw)
    P = solve_discrete_are(A.T, C.T, F @ Rv @ F.T, Rw)              # the dual of the LQR equation
    assert np.allclose(ss["P_pred"], P, atol=1e-10)
    assert np.allclose(ss["L_pred"], A @ P @ C.T @ np.linalg.inv(Rw + C @ P @ C.T), atol=1e-10)   # Theorem 7.2
    assert np.allclose(ss["L_pred"].ravel(), [0.44, 0.80], atol=1e-9)


def test_kalman_gain_matches_dlqe(ct, plant):
    A, F, C, Rv, Rw = (plant[k] for k in ("A", "F", "C", "Rv", "Rw"))
    ss = kalman.steady_state(A, F, C, Rv, Rw)
    L, P, _ = ct.dlqe(A, F, C, Rv, Rw)
    assert np.allclose(ss["L_pred"], L, atol=1e-9)                  # dlqe returns the gain of Theorem 7.2
    assert np.allclose(ss["P_pred"], P, atol=1e-9)                  # and the covariance P[k|k-1]
    assert not np.allclose(ss["L_corr"], L, atol=1e-3)              # not the gain of the correction step


def test_lemma_7_3_and_the_link_between_the_two_gains(plant):
    A, F, C, Rv, Rw = (plant[k] for k in ("A", "F", "C", "Rv", "Rw"))
    ss = kalman.steady_state(A, F, C, Rv, Rw)
    assert np.allclose(ss["L_corr"], ss["P_filt"] @ C.T @ np.linalg.inv(Rw), atol=1e-10)   # Lemma 7.3
    assert np.allclose(ss["L_pred"], A @ ss["L_corr"], atol=1e-12)                         # L = A L~
    assert not np.allclose(ss["L_corr"], A @ ss["L_pred"], atol=1e-3)                      # page 7-5 prints this


def test_information_form_equals_the_stacked_correction(plant):
    P_pred = kalman.steady_state(*(plant[k] for k in ("A", "F", "C", "Rv", "Rw")))["P_pred"]
    C2, Rw2 = np.array([[1.0, 0.0], [1.0, 0.0]]), np.diag([0.01, 0.09])
    x_pred, y = np.array([0.3, -0.2]), np.array([0.5, 0.1])
    x_a, P_a, _, _ = kalman.correct(x_pred, P_pred, y, C2, Rw2)
    x_b, P_b = kalman.correct_information(x_pred, P_pred, [(y[:1], C2[:1], Rw2[:1, :1]), (y[1:], C2[1:], Rw2[1:, 1:])])
    assert np.allclose(x_a, x_b, atol=1e-12) and np.allclose(P_a, P_b, atol=1e-12)


def test_two_sensors_are_weighted_by_their_inverse_variance():
    """OBC section 7.4. With no prior knowledge the estimate is the weighted mean of the sensors."""
    C2, Rw2 = np.array([[1.0, 0.0], [1.0, 0.0]]), np.diag([0.01, 0.09])
    y = np.array([1.0, 2.0])
    sensors = [(y[:1], C2[:1], Rw2[:1, :1]), (y[1:], C2[1:], Rw2[1:, 1:])]
    x, P = kalman.correct_information(np.zeros(2), 1e9 * np.eye(2), sensors)    # a prior that knows nothing
    assert x[0] == pytest.approx(0.9 * 1.0 + 0.1 * 2.0, abs=1e-8)   # weights 1/0.01 : 1/0.09 = 0.9 : 0.1
    assert P[0, 0] == pytest.approx(1.0 / (1.0 / 0.01 + 1.0 / 0.09), rel=1e-8)
    x_gain, _, _, _ = kalman.correct(np.zeros(2), 1e4 * np.eye(2), y, C2, Rw2)  # the gain form, weak prior
    assert x_gain[0] == pytest.approx(1.1, abs=1e-5)


def test_a_missing_measurement_means_predict_only(plant):
    A, B, F, C, Rv, Rw = (plant[k] for k in ("A", "B", "F", "C", "Rv", "Rw"))
    ys = [np.array([0.1]), None, None, np.array([0.2])]
    xs, Ps = kalman.run_filter(ys, [np.zeros(1)] * 4, np.zeros(2), 0.01 * np.eye(2), A, B, F, C, Rv, Rw)
    assert Ps[2][0, 0] > Ps[1][0, 0] and Ps[3][0, 0] > Ps[2][0, 0]  # no data: the variance grows
    assert Ps[4][0, 0] < Ps[3][0, 0]                                # data again: it shrinks
    assert np.allclose(xs[2], A @ xs[1])                            # the estimate follows the model


def test_the_filter_error_has_the_covariance_that_the_filter_reports():
    r = X.kalman_checks(n_runs=1000, n_steps=200)["sampled"]
    sampled, reported = np.array(r["error_covariance_sampled"]), np.array(r["error_covariance_filter"])
    assert np.allclose(sampled, reported, rtol=0.05, atol=2e-4)
    assert r["innovation_variance_sampled"] == pytest.approx(r["innovation_variance_filter"], rel=0.05)
    assert abs(r["innovation_lag1_correlation"]) < 0.02             # the innovation is white


def test_lqg_cost_prediction_matches_the_lyapunov_cost_and_the_sampled_cost():
    r = X.lqg_separation(n_runs=500, n_steps=1000)
    predicted, sampled = r["predicted"], r["sampled"]
    assert predicted["lqg"] == pytest.approx(predicted["lqg_lyapunov"], rel=1e-9)
    assert sampled["kalman"] == pytest.approx(predicted["lqg"], rel=0.03)
    assert sampled["state"] == pytest.approx(predicted["state_feedback"], rel=0.03)
    assert sampled["difference"] > 5.0 * sampled["kalman"]          # no filter: much worse
    # OBC equation (7.4): the steady covariance is a fixed point, not a zero.
    assert r["equation_7_4"]["residual_P_equals_APAt_plus_FRvFt"] < 1e-12
    assert r["equation_7_4"]["residual_as_printed_APAt_plus_FRvFt_equals_0"] > 1e-3
    assert r["equation_7_4"]["state_feedback_cost_from_covariance"] == pytest.approx(predicted["state_feedback"], rel=1e-9)


def test_separation_the_two_designs_made_alone_are_the_best_pair():
    """OBC Theorem 6.2, discrete time: no other pair of gains has a lower cost."""
    r = X.lqg_separation(n_runs=50, n_steps=50)
    best = r["predicted"]["lqg_lyapunov"]
    one = r["scales"].index(1.0)
    for curve in (r["cost_vs_K_scale"], r["cost_vs_L_scale"]):
        assert curve[one] == pytest.approx(best, rel=1e-12)
        assert min(curve) == curve[one]
    search = r["joint_search"]
    assert search["best_cost"] == pytest.approx(best, rel=1e-9)
    assert search["K_gap_vs_lqr"] < 1e-5 and search["L_gap_vs_kalman"] < 1e-5


# --- d. Gain scheduling ------------------------------------------------------------------

def rows(schedule, law):
    return {row["speed"]: row for row in schedule["rows"] if row["law"].startswith(law)}


def test_fixed_design_is_the_repo_default(schedule):
    assert schedule["v_nom"] == 0.20 and schedule["dt"] == pytest.approx(1.0 / 60.0)
    assert np.allclose(schedule["K_fixed"], [[3.0800, 0, 0], [0, 6.8200, 4.2080]], atol=1e-4)


def test_fixed_gain_costs_less_than_one_percent_inside_the_speed_range(schedule):
    for row in rows(schedule, "fixed").values():
        assert 1.0 - 1e-12 <= row["cost_ratio_to_lqr_at_this_speed"] < 1.01


def test_fixed_gain_settle_time_grows_as_the_speed_falls(schedule):
    fixed = rows(schedule, "fixed")
    ratio = fixed[0.05]["settle_time_s"] / fixed[0.2]["settle_time_s"]
    assert 3.5 < ratio < 4.5                                        # speed ratio 4: about 4 times slower
    distances = [row["settle_distance_m"] for row in fixed.values()]
    assert max(distances) / min(distances) < 1.15                   # about the same distance


def test_pole_invariant_schedule_keeps_the_poles_and_the_settle_time(schedule):
    pole = rows(schedule, "pole-invariant")
    slow = [row["slow_pole_per_s"] for row in pole.values()]
    assert np.allclose(slow, slow[0], rtol=1e-6)                    # OBC page 2-6: the same poles
    times = [row["settle_time_s"] for row in pole.values()]
    assert max(times) / min(times) < 1.05
    assert pole[0.05]["k_cross"] == pytest.approx(4.0 * pole[0.2]["k_cross"])   # gain scales with 1/v
    assert pole[0.05]["turn_rate_limited"]                          # the price: the input limit


def test_lqr_design_fails_at_zero_speed(schedule):
    """OBC page 2-6: the gains go to infinity at v = 0, because the system is not reachable there."""
    assert 0.0 in [entry["v_nom"] for entry in schedule["design_fails_at"]]
    A, B = X.error_model(0.0, schedule["dt"])
    reach = np.hstack([B, A @ B, A @ A @ B])
    assert np.linalg.matrix_rank(reach) == 2                        # the cross error is not reachable


def test_interpolated_gain_equals_the_design_gain_at_a_design_speed():
    speeds = np.array([0.05, 0.10, 0.20, 0.30])
    gains = [v * np.ones((2, 3)) for v in speeds]
    assert np.allclose(X.interpolated_gain(speeds, gains, 0.10), gains[1])
    assert np.allclose(X.interpolated_gain(speeds, gains, 0.15), 0.15)
    assert np.allclose(X.interpolated_gain(speeds, gains, 0.50), gains[-1])     # outside: hold the end value


def test_unicycle_step_is_exact_on_a_circle():
    pose = np.array([0.0, 0.0, 0.0])
    for _ in range(100):
        pose = X.unicycle_step(pose, 1.0, 1.0, 2.0 * np.pi / 100)   # radius 1, one full turn
    assert np.allclose(pose[:2], [0.0, 0.0], atol=1e-9)
