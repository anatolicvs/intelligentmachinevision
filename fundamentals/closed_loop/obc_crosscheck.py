"""Cross-checks of this lesson against R. M. Murray, "Optimization-Based Control" (OBC).

OBC is the supplement to Astrom and Murray, "Feedback Systems" (version 2.3h, 12 Mar 2023).
Digest with page and equation numbers: third_party/_digests/obc.md.
All code in this file is ours. It uses the lesson modules lqr.py, mpc.py, systems.py and
kalman.py, and it compares them with python-control where that library has the same function.

Four checks:
  a. Receding horizon   OBC Exercises 4.4 and 4.5: a short horizon makes the loop unstable.
  b. LQR                lqr.py against control.lqr and control.dlqr; OBC Example 3.4.
  c. Kalman filter      kalman.py against control.dlqe; LQG separation (OBC Theorem 6.2).
  d. Gain scheduling    OBC Example 2.1 on the unicycle law of isaac-sim/lime_lab/control.py.

Run (from the repository root):
  VENV=/data/dust/group/it/crystalsfirst/aytac/obc/venv
  $VENV/bin/python -m fundamentals.closed_loop.obc_crosscheck          # JSON and figures
  $VENV/bin/python -m fundamentals.closed_loop.obc_crosscheck --notebooks third_party/_web/obc
  sbatch slurms/obc_check.sh                                           # all of it on Slurm

Checks a and d need no python-control. Checks b and c report "skipped" without it.
"""

import argparse
import json
import pathlib
import platform
import shutil
import sys
import tempfile
import time

import numpy as np
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov
from scipy.optimize import minimize

from fundamentals.closed_loop import kalman, lqr, mpc
from fundamentals.closed_loop import systems as S

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).parent / "figures"


def spectral_radius(M):
    """Largest absolute eigenvalue. A discrete-time loop is stable when it is below 1."""
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def import_control():
    """Returns the python-control module, or None when it is not installed."""
    try:
        import control
    except ImportError:
        return None
    return control


# --- a. Receding horizon: OBC Exercises 4.4 and 4.5 ----------------------------

# Exercise 4.4 (OBC page 4-29): x[k+1] = A x[k] + B u[k], y = C x.
EX44_A = np.array([[1.0, 0.1], [0.0, 2.0]])
EX44_B = np.array([[0.0], [0.5]])
EX44_C = np.array([[1.0, 0.0]])

# Exercise 4.5 (OBC page 4-30): double integrator with a step of 1 s, |u| <= 1.
EX45_A = np.array([[1.0, 1.0], [0.0, 1.0]])
EX45_B = np.array([[0.0], [1.0]])
EX45_Q = np.diag([1.0, 0.0])
EX45_R = np.eye(1)
EX45_P1 = np.diag([0.1, 0.1])
EX45_X0 = np.array([2.0, 1.0])


def rhc_gain(A, B, Q, R, Qf, N):
    """The gain of a receding-horizon controller without limits.

    The controller solves the N-step problem and applies the first input only.
    Without limits that input is u = -K x, with K the FIRST gain of the
    finite-horizon recursion (lqr.lqr_discrete_finite). K does not change with time,
    because each new solve starts the same N-step problem again.
    """
    Ks, _ = lqr.lqr_discrete_finite(A, B, Q, R, Qf, N)
    return Ks[0]


def exercise_4_4(max_horizon=40):
    """OBC Exercise 4.4: closed-loop stability against the horizon N, for two terminal costs."""
    A, B = EX44_A, EX44_B
    Q, R = EX44_C.T @ EX44_C, np.eye(1)
    K_inf, P_inf, steps = lqr.lqr_discrete_infinite(A, B, Q, R, tol=1e-13)
    horizons = list(range(1, max_horizon + 1))
    rho_q = [spectral_radius(A - B @ rhc_gain(A, B, Q, R, Q, N)) for N in horizons]
    rho_p = [spectral_radius(A - B @ rhc_gain(A, B, Q, R, P_inf, N)) for N in horizons]
    stable = [N for N, rho in zip(horizons, rho_q) if rho < 1.0]
    return {
        "source": "OBC Exercise 4.4, page 4-29",
        "K_N3": rhc_gain(A, B, Q, R, Q, 3).ravel().tolist(),
        "K_N3_book": [0.1948, 0.1168],
        "radius_N3": rho_q[2],
        "smallest_stable_horizon": stable[0],
        "all_longer_horizons_stable": stable == list(range(stable[0], max_horizon + 1)),
        "horizons": horizons,
        "radius_terminal_cost_y2": rho_q,
        "radius_terminal_cost_dare": rho_p,
        "K_dare": K_inf.ravel().tolist(),
        "P_dare": P_inf.tolist(),
        "radius_dare": spectral_radius(A - B @ K_inf),
        "riccati_steps": steps,
        "P_dare_error_vs_scipy": float(np.max(np.abs(P_inf - solve_discrete_are(A, B, Q, R)))),
        "open_loop_radius": spectral_radius(A),
    }


def exercise_4_4_with_mpc(steps=10, bound=1e4):
    """The same exercise with the lesson's cvxpy controller (mpc.run_mpc), N = 3.

    The limits are set so wide that no limit is active. Then the first input of the
    optimization equals -K x from the Riccati recursion.
    """
    A, B = EX44_A, EX44_B
    Q, R = EX44_C.T @ EX44_C, np.eye(1)
    _, P_inf, _ = lqr.lqr_discrete_infinite(A, B, Q, R, tol=1e-13)
    x0, wide = np.array([1.0, 0.0]), bound * np.ones(2)
    out = {}
    for name, Qf in (("terminal_cost_y2", Q), ("terminal_cost_dare", P_inf)):
        r = mpc.run_mpc(x0, A, B, Qf, Q, R, 3, wide, -wide, bound, np.inf, steps)
        K = rhc_gain(A, B, Q, R, Qf, 3)
        norms = np.linalg.norm(r["x"], axis=1)
        out[name] = {
            "feasible": bool(r["feasible"]),
            "first_input_mpc": float(r["u"][0, 0]),
            "first_input_riccati": float((-K @ x0)[0]),
            "state_norm_start": float(norms[0]),
            "state_norm_end": float(norms[-1]),
            "largest_state": float(np.max(np.abs(r["x"]))),
            "largest_input": float(np.max(np.abs(r["u"]))),
            "limits_inactive": bool(np.max(np.abs(r["x"])) < bound and np.max(np.abs(r["u"])) < bound),
        }
    out["steps"] = steps
    return out


def clf_margin(V, A, B, Q, R):
    """Largest eigenvalue of  riccati_step(V) - V.

    For V(x) = x'Vx and no input limit,
        min_u V(Ax + Bu) - V(x) + x'Qx + u'Ru  =  x' (riccati_step(V) - V) x.
    OBC Exercise 4.5(b) asks for this value to be <= 0 at all x. A margin <= 0 says yes.
    """
    _, V_back = lqr.riccati_step(A, B, Q, R, V)
    return float(np.max(np.linalg.eigvalsh(V_back - V)))


def clf_decrease(V, x, A, B, Q, R, u_max=np.inf):
    """min over |u| <= u_max of  V(Ax + Bu) - V(x) + x'Qx + u'Ru  at one state x.

    One input only. The expression is a convex parabola in u, so the limited minimum
    is the free minimum, clipped to the limit.
    """
    u = -np.linalg.solve(R + B.T @ V @ B, B.T @ V @ A @ x)
    u = np.clip(u, -u_max, u_max)
    x_next = A @ x + B @ u
    return float(x_next @ V @ x_next - x @ V @ x + x @ Q @ x + u @ R @ u)


def plan_gap(run):
    """Largest difference between a predicted plan and the path that the system took."""
    gap = 0.0
    for i, plan in enumerate(run["plans"]):
        for j in range(min(plan.shape[0], len(run["x"]) - i)):
            gap = max(gap, float(np.max(np.abs(plan[j] - run["x"][i + j]))))
    return gap


def exercise_4_5(horizons=(1, 2, 3, 5), steps=30, bound=1e4):
    """OBC Exercise 4.5: four terminal costs on the double integrator, with mpc.run_mpc.

    The book uses one horizon. We add a sweep over the horizon (ours), because the
    terminal cost matters most when the horizon is short.
    """
    A, B, Q, R = EX45_A, EX45_B, EX45_Q, EX45_R
    _, P, _ = lqr.lqr_discrete_infinite(A, B, Q, R, tol=1e-13)
    wide = bound * np.ones(2)
    cases = {"P1 = 0.1 I (book)": EX45_P1, "P from the DARE": P, "0.1 P": 0.1 * P, "10 P": 10.0 * P}
    out = {"source": "OBC Exercise 4.5, page 4-30", "horizons": list(horizons), "steps": steps,
           "P_dare": P.tolist(), "cases": {}}
    for name, Qf in cases.items():
        case = {"clf_margin_all_states_no_limit": clf_margin(Qf, A, B, Q, R), "by_horizon": {}}
        for N in horizons:
            r = mpc.run_mpc(EX45_X0, A, B, Qf, Q, R, N, wide, -wide, 1.0, np.inf, steps)
            along = [clf_decrease(Qf, x, A, B, Q, R, u_max=1.0) for x in r["x"][:-1]]
            case["by_horizon"][str(N)] = {
                "closed_loop_cost": float(r["cost"]),
                "final_state_norm": float(np.linalg.norm(r["x"][-1])),
                "radius_without_limit": spectral_radius(A - B @ rhc_gain(A, B, Q, R, Qf, N)),
                "clf_worst_along_trajectory": float(np.max(along)),
                "clf_violations_along_trajectory": int(sum(value > 1e-9 for value in along)),
                "largest_input": float(np.max(np.abs(r["u"]))),
                "plan_against_real_gap": plan_gap(r),
                "x1": r["x"][:, 0].tolist(),
            }
        out["cases"][name] = case
    long = mpc.run_mpc(EX45_X0, A, B, P, Q, R, 30, wide, -wide, 1.0, np.inf, steps)
    out["reference_cost_horizon_30"] = float(long["cost"])
    return out


# --- b. LQR against python-control ---------------------------------------------

# Planar vectored-thrust aircraft (PVTOL). Parameter values: OBC page 1-13.
PVTOL_M, PVTOL_J, PVTOL_ARM, PVTOL_G, PVTOL_C = 4.0, 0.0475, 0.25, 9.8, 0.05
PVTOL_HOVER_X = np.zeros(6)
PVTOL_HOVER_U = np.array([0.0, PVTOL_M * PVTOL_G])
# Weights of OBC Example 3.5 (page 3-16).
PVTOL_QX = np.diag([100.0, 10.0, 36.0 / np.pi, 0.0, 0.0, 0.0])
PVTOL_QU = np.diag([10.0, 1.0])


def pvtol(x, u):
    """PVTOL dynamics, OBC equation (2.9). State [x, y, theta, x', y', theta']; input [F1, F2]."""
    _, _, theta, xd, yd, thd = x
    f1, f2 = u
    sin, cos = np.sin(theta), np.cos(theta)
    return np.array([
        xd, yd, thd,
        (f1 * cos - f2 * sin - PVTOL_C * xd) / PVTOL_M,
        (f1 * sin + f2 * cos - PVTOL_M * PVTOL_G - PVTOL_C * yd) / PVTOL_M,
        PVTOL_ARM * f1 / PVTOL_J,
    ])


def example_3_4(q):
    """OBC Example 3.4 (page 3-14): closed form for the double integrator, Qx = diag(q^2, 0), Qu = 1."""
    K = np.array([[q, np.sqrt(2 * q)]])
    P = np.array([[np.sqrt(2 * q**3), q], [q, np.sqrt(2 * q)]])
    return K, P


def _gap(a, b):
    """Largest entry of |a - b|, relative to the largest entry of |b|."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)) / max(1.0, np.max(np.abs(b))))


def lqr_against_python_control(pvtol_dt=0.05):
    """lqr.py against control.lqr and control.dlqr. Returns relative gaps of K and P."""
    ct = import_control()
    if ct is None:
        return {"skipped": "python-control is not installed"}
    out = {"python_control_version": ct.__version__}
    A, B = S.DOUBLE_INTEGRATOR_A, S.DOUBLE_INTEGRATOR_B

    # Continuous time: OBC Example 3.4 for three values of q.
    rows = []
    for q in (0.5, 1.0, 4.0):
        Q, R = np.diag([q**2, 0.0]), np.eye(1)
        K, P = lqr.lqr_continuous(A, B, Q, R)
        K_ct, P_ct, _ = ct.lqr(A, B, Q, R)
        K_book, P_book = example_3_4(q)
        poles = np.linalg.eigvals(A - B @ K)
        rows.append({
            "q": q, "K": K.ravel().tolist(),
            "K_gap_vs_control": _gap(K, K_ct), "P_gap_vs_control": _gap(P, P_ct),
            "K_gap_vs_closed_form": _gap(K, K_book), "P_gap_vs_closed_form": _gap(P, P_book),
            "natural_frequency": float(np.abs(poles[0])),
            "damping_ratio": float(-poles[0].real / np.abs(poles[0])),
        })
    out["example_3_4_continuous"] = rows

    # Discrete time: the three discrete plants of this file and of the lesson.
    discrete = {
        "lesson_problem_4 (Q = I, R = 10)": (EX45_A, EX45_B, np.eye(2), 10.0 * np.eye(1)),
        "obc_exercise_4_5": (EX45_A, EX45_B, EX45_Q, EX45_R),
        "obc_exercise_4_4": (EX44_A, EX44_B, EX44_C.T @ EX44_C, np.eye(1)),
    }
    out["discrete"] = {}
    for name, (Ad, Bd, Q, R) in discrete.items():
        K, P, steps = lqr.lqr_discrete_infinite(Ad, Bd, Q, R, tol=1e-13)
        K_ct, P_ct, _ = ct.dlqr(Ad, Bd, Q, R)
        out["discrete"][name] = {"K": K.ravel().tolist(), "riccati_steps": steps,
                                 "K_gap_vs_control": _gap(K, K_ct), "P_gap_vs_control": _gap(P, P_ct)}

    # PVTOL at hover: our central differences against control.linearize, then both LQR forms.
    Ac, Bc = S.linearize(pvtol, PVTOL_HOVER_X, PVTOL_HOVER_U)
    plant = ct.nlsys(lambda t, x, u, params: pvtol(x, u), None, inputs=2, states=6, name="pvtol_ours")
    lin = ct.linearize(plant, PVTOL_HOVER_X, PVTOL_HOVER_U)
    K, P = lqr.lqr_continuous(Ac, Bc, PVTOL_QX, PVTOL_QU)
    K_ct, P_ct, _ = ct.lqr(Ac, Bc, PVTOL_QX, PVTOL_QU)
    Ad, Bd = np.eye(6) + pvtol_dt * Ac, pvtol_dt * Bc          # Euler model, as in Problem 2 of the lesson
    Kd, Pd, steps = lqr.lqr_discrete_infinite(Ad, Bd, PVTOL_QX, PVTOL_QU, tol=1e-9, max_iters=200000)
    Kd_ct, Pd_ct, _ = ct.dlqr(Ad, Bd, PVTOL_QX, PVTOL_QU)
    out["pvtol_hover"] = {
        "A_gap_vs_control_linearize": _gap(Ac, lin.A), "B_gap_vs_control_linearize": _gap(Bc, lin.B),
        "continuous_K_gap_vs_control": _gap(K, K_ct), "continuous_P_gap_vs_control": _gap(P, P_ct),
        "continuous_K": np.round(K, 4).tolist(),
        "continuous_closed_loop_max_real_part": float(np.max(np.linalg.eigvals(Ac - Bc @ K).real)),
        "discrete_dt": pvtol_dt, "discrete_riccati_steps": steps,
        "discrete_K_gap_vs_control": _gap(Kd, Kd_ct), "discrete_P_gap_vs_control": _gap(Pd, Pd_ct),
        "discrete_closed_loop_radius": spectral_radius(Ad - Bd @ Kd),
    }
    return out


# --- c. Kalman filter and LQG ---------------------------------------------------

def noisy_double_integrator(dt=0.1):
    """A cart with a random force and a noisy position sensor. Our test plant for check c.

        position' = velocity,  velocity' = u + v      sampled with step dt (exact for a held input)
        y = position + w
    Returns a dict with A, B, F, C, Rv, Rw (OBC equation 7.5) and the LQR weights Q, R.
    """
    A = np.array([[1.0, dt], [0.0, 1.0]])
    B = np.array([[0.5 * dt**2], [dt]])
    return {"dt": dt, "A": A, "B": B, "F": B.copy(), "C": np.array([[1.0, 0.0]]),
            "Rv": np.array([[1.0]]), "Rw": np.array([[0.01]]),
            "Q": np.diag([1.0, 0.0]), "R": np.array([[0.1]])}


def kalman_checks(n_runs=2000, n_steps=400, seed=0):
    """kalman.py against control.dlqe, against the OBC formulas, and against sampled data."""
    p = noisy_double_integrator()
    A, B, F, C, Rv, Rw = p["A"], p["B"], p["F"], p["C"], p["Rv"], p["Rw"]
    ss = kalman.steady_state(A, F, C, Rv, Rw)
    out = {
        "plant": "double integrator, dt = 0.1, Rv = 1, Rw = 0.01 (ours)",
        "steps_to_steady_state": ss["steps"],
        "L_pred": ss["L_pred"].ravel().tolist(), "L_corr": ss["L_corr"].ravel().tolist(),
        "P_pred": ss["P_pred"].tolist(), "P_filt": ss["P_filt"].tolist(),
        # Lemma 7.3 (OBC page 7-5):  L~ = P[k|k] C' Rw^-1
        "lemma_7_3_gap": _gap(ss["L_corr"], ss["P_filt"] @ C.T @ np.linalg.inv(Rw)),
        # Link of the two forms. The book prints L~ = A L (page 7-5). The formulas give L = A L~.
        "gap_L_equals_A_Lcorr": _gap(ss["L_pred"], A @ ss["L_corr"]),
        "gap_Lcorr_equals_A_L_as_printed": _gap(ss["L_corr"], A @ ss["L_pred"]),
        # Riccati equation of OBC page 7-4, with P = P[k|k-1].
        "filter_riccati_residual": _gap(
            A @ ss["P_pred"] @ A.T + F @ Rv @ F.T
            - A @ ss["P_pred"] @ C.T @ np.linalg.solve(Rw + C @ ss["P_pred"] @ C.T, C @ ss["P_pred"] @ A.T),
            ss["P_pred"]),
    }
    ct = import_control()
    if ct is None:
        out["dlqe"] = {"skipped": "python-control is not installed"}
    else:
        L, P, _ = ct.dlqe(A, F, C, Rv, Rw)
        out["dlqe"] = {"python_control_version": ct.__version__,
                       "L_gap": _gap(ss["L_pred"], L), "P_gap": _gap(ss["P_pred"], P),
                       "L_dlqe": np.asarray(L).ravel().tolist()}

    # Sampled data: many runs of the plant with the time-varying filter, no control input.
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    P0 = np.eye(n)
    x = rng.multivariate_normal(np.zeros(n), P0, size=n_runs)
    x_hat, P = np.zeros((n_runs, n)), P0
    innovations, variances, err_cov, err_count = [], [], np.zeros((n, n)), 0
    for k in range(n_steps):
        v = rng.normal(0.0, np.sqrt(Rv[0, 0]), size=(n_runs, 1))
        w = rng.normal(0.0, np.sqrt(Rw[0, 0]), size=(n_runs, 1))
        x = x @ A.T + v @ F.T
        y = x @ C.T + w
        _, P_pred = kalman.predict(np.zeros(n), P, A, F, Rv)
        _, P, gain, _ = kalman.correct(np.zeros(n), P_pred, np.zeros(1), C, Rw)
        x_pred = x_hat @ A.T
        innovation = y - x_pred @ C.T
        x_hat = x_pred + innovation @ gain.T
        innovations.append(innovation[:, 0])
        variances.append((P_pred[0, 0], P[0, 0]))
        if k >= n_steps // 2:                                    # steady part
            err = x - x_hat
            err_cov += err.T @ err
            err_count += n_runs
    innovations = np.array(innovations)[n_steps // 2:]
    out["sampled"] = {
        "runs": n_runs, "steps": n_steps,
        "error_covariance_sampled": (err_cov / err_count).tolist(),
        "error_covariance_filter": P.tolist(),
        "innovation_variance_sampled": float(np.var(innovations)),
        "innovation_variance_filter": float((Rw + C @ ss["P_pred"] @ C.T)[0, 0]),
        "innovation_lag1_correlation": float(np.mean(innovations[1:] * innovations[:-1]) / np.var(innovations)),
    }
    out["position_variance_trace"] = [list(map(float, pair)) for pair in variances[:25]]

    # Two position sensors with different noise: stacked correction against the information form.
    C2, Rw2 = np.array([[1.0, 0.0], [1.0, 0.0]]), np.diag([0.01, 0.09])
    x_pred, y2 = np.array([0.3, -0.2]), np.array([0.5, 0.1])
    x_a, P_a, _, _ = kalman.correct(x_pred, ss["P_pred"], y2, C2, Rw2)
    x_b, P_b = kalman.correct_information(
        x_pred, ss["P_pred"], [(y2[:1], C2[:1], Rw2[:1, :1]), (y2[1:], C2[1:], Rw2[1:, 1:])])
    out["information_form"] = {"x_gap": _gap(x_b, x_a), "P_gap": _gap(P_b, P_a),
                               "sensor_weights_at_no_prior": [0.9, 0.1]}

    # Missing measurements: predict only. The variance of the position must grow.
    grow, P_run = [], ss["P_filt"]
    for _ in range(5):
        _, P_run = kalman.predict(np.zeros(n), P_run, A, F, Rv)
        grow.append(float(P_run[0, 0]))
    out["predict_only_position_variance"] = grow
    return out


def lqg_design(p):
    """LQR gain and Kalman gain for the plant p, each designed alone (OBC Theorem 6.2)."""
    K, S_cost, _ = lqr.lqr_discrete_infinite(p["A"], p["B"], p["Q"], p["R"], tol=1e-13)
    ss = kalman.steady_state(p["A"], p["F"], p["C"], p["Rv"], p["Rw"])
    return K, S_cost, ss


def lqg_cost_exact(p, K, L_corr):
    """Steady-state cost per step, E[x'Qx + u'Ru], of the loop u = -K x[k|k] with any gains.

    State of the loop: z = [x, e] with e = x - x[k|k-1]. The covariance of z solves a
    discrete Lyapunov equation, the steady form of OBC equation (7.3).
    Returns np.inf when the loop is unstable.
    """
    A, B, F, C, Rv, Rw, Q, R = (p[k] for k in ("A", "B", "F", "C", "Rv", "Rw", "Q", "R"))
    n = A.shape[0]
    keep = np.eye(n) - L_corr @ C                       # e[k|k] = keep e[k|k-1] - L~ w
    A_loop = np.block([[A - B @ K, B @ K @ keep], [np.zeros((n, n)), A @ keep]])
    if spectral_radius(A_loop) >= 1.0:
        return np.inf
    G = np.block([[F, -B @ K @ L_corr], [F, -A @ L_corr]])
    noise = np.block([[Rv, np.zeros((Rv.shape[0], Rw.shape[0]))], [np.zeros((Rw.shape[0], Rv.shape[0])), Rw]])
    Z = solve_discrete_lyapunov(A_loop, G @ noise @ G.T)
    H_z, H_w = np.hstack([-K, K @ keep]), -K @ L_corr   # u = H_z z + H_w w
    cost_x = np.trace(Q @ Z[:n, :n])
    cost_u = np.trace(R @ (H_z @ Z @ H_z.T + H_w @ Rw @ H_w.T))
    return float(cost_x + cost_u)


def lqg_simulate(p, K, L_corr, estimator, n_runs, n_steps, seed):
    """Sampled cost per step of the loop, for three estimators.

        "state"       the controller reads the true state (plain LQR)
        "kalman"      the controller reads x[k|k] of the steady Kalman filter
        "difference"  position = y, velocity = (y - y_before) / dt: no filter (our naive baseline)
    """
    A, B, F, C, Rv, Rw, Q, R = (p[k] for k in ("A", "B", "F", "C", "Rv", "Rw", "Q", "R"))
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    x, x_pred = np.zeros((n_runs, n)), np.zeros((n_runs, n))
    y_before = np.zeros((n_runs, 1))
    total, count, burn_in = 0.0, 0, n_steps // 5
    for k in range(n_steps):
        y = x @ C.T + rng.normal(0.0, np.sqrt(Rw[0, 0]), size=(n_runs, 1))
        if estimator == "state":
            x_hat = x
        elif estimator == "kalman":
            x_hat = x_pred + (y - x_pred @ C.T) @ L_corr.T
        else:
            x_hat = np.hstack([y, (y - y_before) / p["dt"]])
        u = -x_hat @ K.T
        if k >= burn_in:
            total += float(np.sum((x @ Q) * x) + np.sum((u @ R) * u))
            count += n_runs
        v = rng.normal(0.0, np.sqrt(Rv[0, 0]), size=(n_runs, 1))
        x = x @ A.T + u @ B.T + v @ F.T
        x_pred = x_hat @ A.T + u @ B.T
        y_before = y
    return total / count


def lqg_separation(n_runs=2000, n_steps=2000, seed=1):
    """OBC Theorem 6.2 in discrete time: the two gains that are designed alone are the best pair."""
    p = noisy_double_integrator()
    A, B, F, Q, R = p["A"], p["B"], p["F"], p["Q"], p["R"]
    K, S_cost, ss = lqg_design(p)
    W = F @ p["Rv"] @ F.T
    weight = R + B.T @ S_cost @ B
    cost_state = float(np.trace(S_cost @ W))                               # LQR with the true state
    penalty = float(np.trace(weight @ K @ ss["P_filt"] @ K.T))             # price of the estimation error
    out = {
        "plant": "double integrator, dt = 0.1, Rv = 1, Rw = 0.01, Q = diag(1, 0), R = 0.1 (ours)",
        "K": K.ravel().tolist(), "L_corr": ss["L_corr"].ravel().tolist(),
        "predicted": {"state_feedback": cost_state, "estimation_penalty": penalty,
                      "lqg": cost_state + penalty, "lqg_lyapunov": lqg_cost_exact(p, K, ss["L_corr"])},
        "sampled": {name: lqg_simulate(p, K, ss["L_corr"], name, n_runs, n_steps, seed)
                    for name in ("state", "kalman", "difference")},
        "samples": n_runs * (n_steps - n_steps // 5),
    }

    # State covariance of the plain LQR loop: iterate OBC equation (7.3) with kalman.predict.
    A_cl, P_x = A - B @ K, np.zeros((2, 2))
    for _ in range(5000):
        _, P_x = kalman.predict(np.zeros(2), P_x, A_cl, F, p["Rv"])
    out["equation_7_4"] = {
        "residual_P_equals_APAt_plus_FRvFt": _gap(A_cl @ P_x @ A_cl.T + W, P_x),
        "residual_as_printed_APAt_plus_FRvFt_equals_0": float(np.max(np.abs(A_cl @ P_x @ A_cl.T + W))),
        "state_feedback_cost_from_covariance": float(np.trace((Q + K.T @ R @ K) @ P_x)),
    }

    # Separation: scale one gain, keep the other. The cost must be lowest at scale 1.
    scales = np.round(np.linspace(0.4, 1.8, 29), 3)
    out["scales"] = scales.tolist()
    out["cost_vs_K_scale"] = [lqg_cost_exact(p, s * K, ss["L_corr"]) for s in scales]
    out["cost_vs_L_scale"] = [lqg_cost_exact(p, K, s * ss["L_corr"]) for s in scales]

    # Separation, stronger: search all four gain entries at once, from a wrong start.
    def objective(theta):
        value = lqg_cost_exact(p, theta[:2].reshape(1, 2), theta[2:].reshape(2, 1))
        return value if np.isfinite(value) else 1e9
    start = np.concatenate([0.6 * K.ravel(), 1.3 * ss["L_corr"].ravel()])
    best = minimize(objective, start, method="Nelder-Mead",
                    options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 20000, "maxfev": 20000})
    out["joint_search"] = {
        "start_cost": float(objective(start)), "best_cost": float(best.fun),
        "K_found": best.x[:2].tolist(), "L_corr_found": best.x[2:].tolist(),
        "K_gap_vs_lqr": _gap(best.x[:2], K.ravel()), "L_gap_vs_kalman": _gap(best.x[2:], ss["L_corr"].ravel()),
    }
    return out


# --- d. Gain scheduling for the unicycle tracking law -----------------------------

def load_lime_controller():
    """Imports LimeUnicycleLQR from isaac-sim/lime_lab/control.py. The file stays as it is."""
    lime_dir = str(REPO / "isaac-sim")
    if lime_dir not in sys.path:
        sys.path.append(lime_dir)
    from lime_lab import constants
    from lime_lab.control import LimeUnicycleLQR
    return LimeUnicycleLQR, constants


def error_model(v, dt):
    """The error model inside LimeUnicycleLQR (control.py:94-113), at speed v."""
    A = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, v * dt], [0.0, 0.0, 1.0]])
    B = np.array([[dt, 0.0], [0.0, 0.0], [0.0, dt]])
    return A, B


def pole_invariant_gain(K_design, v_design, v):
    """Gain schedule in the manner of OBC Example 2.1 (page 2-5), for the unicycle.

    OBC places the lateral poles at the roots of s^2 + a1 s + a2 for each speed.
    The unicycle has  e_cross' = v e_yaw,  e_yaw' = omega.  The law
        omega = -(a2 / v) e_cross - a1 e_yaw
    gives  e_cross'' + a1 e_cross' + a2 e_cross = 0  at each speed v.
    We read a1 and a2 from the fixed design: a1 = K[1, 2], a2 = v_design K[1, 1].
    The car of OBC has one more factor v in the input, so its gains scale with 1/v^2 and 1/v.
    """
    K = np.array(K_design, dtype=float)
    K[1, 1] = K_design[1, 1] * v_design / v
    return K


def lateral_poles(A_loop, dt):
    """Continuous-time poles (1/s) of the cross and yaw errors. The along-track error is separate."""
    return np.log(np.linalg.eigvals(A_loop[1:, 1:]).astype(complex)) / dt


def unicycle_step(pose, v, w, dt):
    """Exact motion of a unicycle for one step with constant speed v and turn rate w."""
    x, y, th = pose
    if abs(w) < 1e-9:
        return np.array([x + v * np.cos(th) * dt, y + v * np.sin(th) * dt, th])
    return np.array([x + v / w * (np.sin(th + w * dt) - np.sin(th)),
                     y - v / w * (np.cos(th + w * dt) - np.cos(th)), th + w * dt])


def track_line(controller, gain_of_speed, speed_of_time, duration, offset=0.1, kicks=()):
    """Drives the unicycle along the x axis with the command method of the repo class.

    gain_of_speed(v) returns the gain K that the controller uses at reference speed v.
    kicks: list of (time, sideways jump in m). Returns time, cross error, turn rate, cost.
    """
    dt = controller.dt
    Q, R = np.diag([10.0, 25.0, 8.0]), np.diag([1.0, 0.5])      # defaults of control.py:89-90
    pose, x_ref = np.array([0.0, offset, 0.0]), 0.0
    kicks = sorted(kicks)
    ts, cross, turn, cost = [], [], [], 0.0
    for k in range(int(round(duration / dt))):
        t = k * dt
        while kicks and t >= kicks[0][0]:
            pose = pose + np.array([0.0, kicks.pop(0)[1], 0.0])
        v_ref = float(speed_of_time(t))
        controller.K = gain_of_speed(v_ref)                     # set on the object, not in the file
        ref_pose = np.array([x_ref, 0.0, 0.0])
        v_cmd, w_cmd = controller.command(pose, ref_pose, v_ref, 0.0)
        e = np.array([pose[0] - x_ref, pose[1], pose[2]])
        du = np.array([v_cmd - v_ref, w_cmd])
        cost += float(e @ Q @ e + du @ R @ du)
        ts.append(t)
        cross.append(pose[1])
        turn.append(w_cmd)
        pose = unicycle_step(pose, v_cmd, w_cmd, dt)
        x_ref += v_ref * dt
    return np.array(ts), np.array(cross), np.array(turn), cost


def settle_time(ts, cross, band):
    """First time after which |cross error| stays below the band. None when it never does."""
    outside = np.nonzero(np.abs(cross) > band)[0]
    if outside.size == 0:
        return 0.0
    if outside[-1] == len(ts) - 1:
        return None
    return float(ts[outside[-1] + 1])


def interpolated_gain(design_speeds, design_gains, v):
    """OBC page 2-6:  K(v) = sum_j rho_j(v) K_j, with linear weights between two design speeds."""
    v = float(np.clip(v, design_speeds[0], design_speeds[-1]))
    j = int(np.clip(np.searchsorted(design_speeds, v) - 1, 0, len(design_speeds) - 2))
    rho = (v - design_speeds[j]) / (design_speeds[j + 1] - design_speeds[j])
    return (1.0 - rho) * design_gains[j] + rho * design_gains[j + 1]


def gain_scheduling(speeds=(0.05, 0.10, 0.20, 0.30), duration=90.0, offset=0.10):
    """What the fixed design of LimeUnicycleLQR (v_nom = 0.20) loses at other speeds."""
    LimeUnicycleLQR, constants = load_lime_controller()
    fixed = LimeUnicycleLQR()                                   # v_nom = 0.20, the repo default
    dt, v_nom, K_fixed = fixed.dt, fixed.v_nom, fixed.K.copy()
    Q, R = np.diag([10.0, 25.0, 8.0]), np.diag([1.0, 0.5])
    x0 = np.array([0.0, offset, 0.0])
    lqr_gains = {v: LimeUnicycleLQR(v_nom=v).K.copy() for v in speeds}
    laws = {
        "fixed LQR (v_nom = 0.20)": lambda v: K_fixed,
        "LQR solved again at each speed": lambda v: lqr_gains[v],
        "pole-invariant schedule (OBC Ex. 2.1)": lambda v: pole_invariant_gain(K_fixed, v_nom, v),
    }
    out = {"class": "isaac-sim/lime_lab/control.py:LimeUnicycleLQR", "dt": dt, "v_nom": v_nom,
           "K_fixed": K_fixed.tolist(), "offset_m": offset, "settle_band_m": 0.05 * offset,
           "speed_limit": constants.MAX_LINEAR_SPEED, "turn_limit": constants.MAX_ANGULAR_SPEED,
           "rows": [], "traces": {}}
    runner = LimeUnicycleLQR()
    for v in speeds:
        A, B = error_model(v, dt)
        optimum = None
        for name, law in laws.items():
            K = law(v)
            A_cl = A - B @ K
            cost_linear = float(x0 @ solve_discrete_lyapunov(A_cl.T, Q + K.T @ R @ K) @ x0)
            optimum = cost_linear if name.startswith("LQR solved") else optimum
            lateral = lateral_poles(A_cl, dt)
            ts, cross, turn, cost = track_line(runner, lambda _v, K=K: K, lambda t: v, duration, offset)
            t_settle = settle_time(ts, cross, 0.05 * offset)
            out["rows"].append({
                "speed": v, "law": name, "k_cross": float(K[1, 1]), "k_yaw": float(K[1, 2]),
                "slow_pole_per_s": float(max(s.real for s in lateral)),
                "lateral_poles_complex": bool(max(abs(s.imag) for s in lateral) > 1e-6),
                "settle_time_s": t_settle,
                "settle_distance_m": None if t_settle is None else v * t_settle,
                "cost_linear_model": cost_linear, "cost_simulated": cost,
                "largest_turn_rate": float(np.max(np.abs(turn))),
                "turn_rate_limited": bool(np.max(np.abs(turn)) >= constants.MAX_ANGULAR_SPEED - 1e-9),
            })
            out["traces"][f"{name} | {v:.2f}"] = {"t": ts[::30].tolist(), "cross": cross[::30].tolist()}
        for row in out["rows"][-len(laws):]:
            row["cost_ratio_to_lqr_at_this_speed"] = row["cost_linear_model"] / optimum

    # Outside the speed range of the Lime: where does the fixed gain start to oscillate?
    k_cross, k_yaw = K_fixed[1, 1], K_fixed[1, 2]
    out["fixed_gain_oscillates_above_speed"] = float(k_yaw**2 / (4.0 * k_cross))
    out["beyond_the_limit"] = []
    for v in (0.7, 1.0, 2.0):
        A, B = error_model(v, dt)
        K_opt, _, _ = lqr.lqr_discrete_infinite(A, B, Q, R, tol=1e-7)
        cost = [float(x0 @ solve_discrete_lyapunov((A - B @ K).T, Q + K.T @ R @ K) @ x0) for K in (K_fixed, K_opt)]
        lateral = lateral_poles(A - B @ K_fixed, dt)
        out["beyond_the_limit"].append({
            "speed": v, "cost_ratio_fixed_to_lqr": cost[0] / cost[1],
            "damping_ratio_fixed": float(min(-s.real / abs(s) for s in lateral))})

    # Low speed: the design itself fails. OBC page 2-6: not reachable at v = 0.
    out["design_fails_at"] = []
    for v in (0.0, 0.03):
        try:
            LimeUnicycleLQR(v_nom=v)
        except RuntimeError as err:
            out["design_fails_at"].append({"v_nom": v, "error": str(err)})

    # Speed that changes with time, gains interpolated between four design speeds (OBC page 2-6).
    design = np.array(speeds)
    lqr_stack = [lqr_gains[v] for v in speeds]
    pole_stack = [pole_invariant_gain(K_fixed, v_nom, v) for v in speeds]
    profile = lambda t: 0.175 - 0.125 * np.cos(2.0 * np.pi * t / 60.0)      # 0.05 to 0.30 m/s
    kicks = [(15.0, 0.05), (30.0, 0.05), (45.0, 0.05), (58.0, 0.05)]
    varying = {
        "fixed LQR (v_nom = 0.20)": lambda v: K_fixed,
        "LQR, interpolated": lambda v: interpolated_gain(design, lqr_stack, v),
        "pole-invariant, interpolated": lambda v: interpolated_gain(design, pole_stack, v),
        "pole-invariant, exact 1/v": lambda v: pole_invariant_gain(K_fixed, v_nom, v),
    }
    out["varying_speed"] = {"profile": "v(t) = 0.175 - 0.125 cos(2 pi t / 60) m/s", "kicks": kicks, "laws": {}}
    for name, law in varying.items():
        ts, cross, turn, cost = track_line(runner, law, profile, 75.0, 0.0, list(kicks))
        out["varying_speed"]["laws"][name] = {
            "rms_cross_error_mm": float(1e3 * np.sqrt(np.mean(cross**2))),
            "cost": cost, "largest_turn_rate": float(np.max(np.abs(turn))),
            "t": ts[::30].tolist(), "cross": cross[::30].tolist()}
    mid = 0.075
    out["interpolation_error_at_0.075"] = {
        "k_cross_exact": float(pole_invariant_gain(K_fixed, v_nom, mid)[1, 1]),
        "k_cross_interpolated": float(interpolated_gain(design, pole_stack, mid)[1, 1])}
    return out


# --- Figures ----------------------------------------------------------------------

def make_figures(results, out_dir):
    """Draws one figure for each of the checks a, c and d."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out_dir / name, dpi=110)
        plt.close(fig)
        print("wrote", out_dir / name)

    a, a5 = results["a_exercise_4_4"], results["a_exercise_4_5"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    shown = 16
    axes[0].semilogy(a["horizons"][:shown], a["radius_terminal_cost_y2"][:shown], "o-", label="terminal cost y² (book)")
    axes[0].semilogy(a["horizons"][:shown], a["radius_terminal_cost_dare"][:shown], "s-", label="terminal cost x'Px, P from the DARE")
    axes[0].axhline(1.0, color="k", lw=0.8, ls=":")
    axes[0].set(xlabel="horizon N", ylabel="largest |eigenvalue| of the loop",
                title="OBC Exercise 4.4: above the dotted line the loop is unstable")
    axes[0].legend()
    shown_horizon = "2" if "2" in next(iter(a5["cases"].values()))["by_horizon"] else str(a5["horizons"][0])
    for name, case in a5["cases"].items():
        run = case["by_horizon"][shown_horizon]
        axes[1].plot(run["x1"], "o-", ms=3, label=f"{name}: cost {run['closed_loop_cost']:.2f}")
    axes[1].set(xlabel="step", ylabel="position x1",
                title=f"OBC Exercise 4.5 with mpc.run_mpc, N = {shown_horizon}, |u| ≤ 1")
    axes[1].legend()
    save(fig, "obc_01_horizon_stability.png")

    c, g = results["c_kalman"], results["c_lqg"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    trace = np.array(c["position_variance_trace"])
    saw_t = np.repeat(np.arange(1, len(trace) + 1), 2)
    axes[0].plot(saw_t, trace.ravel(), "-", color="tab:blue", lw=1)
    axes[0].plot(np.arange(1, len(trace) + 1), trace[:, 0], "^", color="tab:red", label="after predict: P[k|k-1]")
    axes[0].plot(np.arange(1, len(trace) + 1), trace[:, 1], "v", color="tab:green", label="after correct: P[k|k]")
    axes[0].axhline(c["P_pred"][0][0], color="tab:red", ls=":", lw=0.8)
    axes[0].axhline(c["P_filt"][0][0], color="tab:green", ls=":", lw=0.8)
    axes[0].set(yscale="log", xlabel="step k", ylabel="variance of the position estimate [m²]",
                title="Predict raises the variance, correct lowers it")
    axes[0].legend()
    axes[1].plot(g["scales"], g["cost_vs_K_scale"], label="scale the LQR gain K")
    axes[1].plot(g["scales"], g["cost_vs_L_scale"], label="scale the Kalman gain L~")
    axes[1].plot(1.0, g["sampled"]["kalman"], "k*", ms=12, label=f"sampled: {g['sampled']['kalman']:.4f}")
    axes[1].axhline(g["predicted"]["state_feedback"], color="gray", ls=":", label="LQR with the true state")
    axes[1].set(xlabel="scale factor (1 = designed alone)", ylabel="cost per step", ylim=(0, 2 * g["predicted"]["lqg"]),
                title="LQG: the two separate designs are the best pair")
    axes[1].legend()
    save(fig, "obc_02_kalman_lqg.png")

    d = results["d_gain_scheduling"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, law in zip(axes[:2], ("fixed LQR (v_nom = 0.20)", "pole-invariant schedule (OBC Ex. 2.1)")):
        for key, tr in d["traces"].items():
            if key.startswith(law):
                ax.plot(tr["t"], 1e3 * np.array(tr["cross"]), label=f"v = {key.split('|')[1].strip()} m/s")
        ax.axhline(1e3 * d["settle_band_m"], color="k", ls=":", lw=0.8)
        ax.set(xlabel="time [s]", ylabel="cross-track error [mm]", title=law, xlim=(0, 45))
        ax.legend()
    for name, run in d["varying_speed"]["laws"].items():
        axes[2].plot(run["t"], 1e3 * np.array(run["cross"]), label=f"{name}: RMS {run['rms_cross_error_mm']:.1f} mm")
    axes[2].set(xlabel="time [s]", ylabel="cross-track error [mm]", title="Speed varies 0.05 to 0.30 m/s; four 50 mm kicks")
    axes[2].legend(fontsize=7)
    save(fig, "obc_03_gain_schedule.png")


# --- Notebook verification ----------------------------------------------------------

def run_notebooks(source, report_path, keep_dir=None, timeout=1800):
    """Runs each downloaded OBC notebook with nbclient and writes a JSON report.

    source: the download folder (third_party/_web/obc). The notebooks run in a
    temporary copy, so the download folder does not change.
    keep_dir: when set, the executed notebooks (with plots) go there.
    """
    import nbclient
    import nbformat
    from nbclient import NotebookClient

    source = pathlib.Path(source).resolve()
    records = []
    with tempfile.TemporaryDirectory(prefix="obc_nb_") as tmp:
        work = pathlib.Path(tmp)
        for folder in ("notebooks", "exercises"):
            if (source / folder).is_dir():
                shutil.copytree(source / folder, work / folder)
        for path in sorted(work.glob("*/*.ipynb")):
            nb = nbformat.read(path, as_version=4)
            client = NotebookClient(nb, timeout=timeout, kernel_name="python3", allow_errors=True,
                                    interrupt_on_timeout=True, resources={"metadata": {"path": str(path.parent)}})
            start, fatal = time.time(), None
            try:
                client.execute()
            except Exception as err:                      # kernel death, missing kernel, timeout
                fatal = f"{type(err).__name__}: {err}"[:400]
            code = [cell for cell in nb.cells if cell.cell_type == "code"]
            first, n_err, n_fig = None, 0, 0
            for i, cell in enumerate(code):
                for output in cell.get("outputs", []):
                    if output.output_type == "error":
                        n_err += 1
                        if first is None:
                            first = {"code_cell": i, "ename": output.ename, "evalue": str(output.evalue)[:400],
                                     "source_line": cell.source.strip().splitlines()[0][:120] if cell.source.strip() else ""}
                    elif "image/png" in output.get("data", {}):
                        n_fig += 1
            record = {
                "notebook": str(path.relative_to(work)),
                "status": "pass" if (n_err == 0 and fatal is None) else "fail",
                "runtime_s": round(time.time() - start, 1),
                "code_cells": len(code),
                "cells_run": sum(cell.get("execution_count") is not None for cell in code),
                "error_cells": n_err, "figures": n_fig, "first_error": first, "fatal": fatal,
            }
            records.append(record)
            print(f"[notebook] {record['status']:4s} {record['runtime_s']:7.1f} s  {record['notebook']}"
                  + (f"  first error: {first['ename']}: {first['evalue'][:100]}" if first else ""), flush=True)
            if keep_dir is not None:
                target = pathlib.Path(keep_dir) / path.relative_to(work)
                target.parent.mkdir(parents=True, exist_ok=True)
                nbformat.write(nb, target)
    packages = {}
    for name in ("control", "numpy", "scipy", "matplotlib", "cvxpy"):
        try:
            packages[name] = __import__(name).__version__
        except ImportError:
            packages[name] = None
    report = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"), "host": platform.node(),
        "python": platform.python_version(), "interpreter": sys.executable,
        "packages": {**packages, "nbclient": nbclient.__version__},
        "timeout_per_cell_s": timeout,
        "passed": sum(r["status"] == "pass" for r in records),
        "failed": sum(r["status"] == "fail" for r in records),
        "notebooks": records,
    }
    pathlib.Path(report_path).write_text(json.dumps(report, indent=1))
    print(f"[notebook] {report['passed']} passed, {report['failed']} failed -> {report_path}")
    return report


# --- Main -----------------------------------------------------------------------------

def run_all(quick=False):
    """Runs the four checks. Returns one dict with all measured numbers."""
    ct = import_control()
    runs, steps = (200, 500) if quick else (2000, 2000)
    return {
        "meta": {
            "date": time.strftime("%Y-%m-%d %H:%M:%S"), "host": platform.node(),
            "python": platform.python_version(), "numpy": np.__version__,
            "python_control": None if ct is None else ct.__version__,
            "book": "R. M. Murray, Optimization-Based Control, v2.3h, 12 Mar 2023",
        },
        "a_exercise_4_4": exercise_4_4(),
        "a_exercise_4_4_mpc": exercise_4_4_with_mpc(),
        "a_exercise_4_5": exercise_4_5(),
        "b_lqr": lqr_against_python_control(),
        "c_kalman": kalman_checks(),
        "c_lqg": lqg_separation(n_runs=runs, n_steps=steps),
        "d_gain_scheduling": gain_scheduling(),
    }


def print_summary(r):
    a, m, e5 = r["a_exercise_4_4"], r["a_exercise_4_4_mpc"], r["a_exercise_4_5"]
    print(f"a. Exercise 4.4: K(N=3) = {np.round(a['K_N3'], 4).tolist()}, radius {a['radius_N3']:.3f} (unstable); "
          f"smallest stable horizon N = {a['smallest_stable_horizon']}; DARE terminal cost: radius {a['radius_dare']:.3f} for each N")
    print(f"   mpc.run_mpc, N = 3, {m['steps']} steps: |x| {m['terminal_cost_y2']['state_norm_start']:.2f} -> "
          f"{m['terminal_cost_y2']['state_norm_end']:.2f} (terminal y^2), -> {m['terminal_cost_dare']['state_norm_end']:.3f} (DARE)")
    for name, case in e5["cases"].items():
        costs = ", ".join(f"N={N}: {run['closed_loop_cost']:.2f}" for N, run in case["by_horizon"].items())
        print(f"   Exercise 4.5, {name:18s}: CLF margin {case['clf_margin_all_states_no_limit']:+.3f}; cost {costs}")
    b = r["b_lqr"]
    if "skipped" in b:
        print("b. LQR against python-control:", b["skipped"])
    else:
        gaps = [row["K_gap_vs_control"] for row in b["example_3_4_continuous"]]
        gaps += [v["K_gap_vs_control"] for v in b["discrete"].values()]
        gaps += [b["pvtol_hover"]["continuous_K_gap_vs_control"], b["pvtol_hover"]["discrete_K_gap_vs_control"]]
        print(f"b. LQR against python-control {b['python_control_version']}: largest relative gap of K = {max(gaps):.1e} over {len(gaps)} cases")
    c, g = r["c_kalman"], r["c_lqg"]
    print(f"c. Kalman: L = {np.round(c['L_pred'], 4).tolist()}, gap to dlqe: {c['dlqe'].get('L_gap', 'skipped')}; "
          f"LQG cost predicted {g['predicted']['lqg']:.4f}, sampled {g['sampled']['kalman']:.4f}; "
          f"true state {g['sampled']['state']:.4f}; no filter {g['sampled']['difference']:.4f}")
    d = r["d_gain_scheduling"]
    for row in d["rows"]:
        settle = "none" if row["settle_time_s"] is None else f"{row['settle_time_s']:5.1f} s"
        print(f"d. v = {row['speed']:.2f}  {row['law']:38s} settle {settle}  cost ratio {row['cost_ratio_to_lqr_at_this_speed']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=str(OUT), help="folder for obc_crosscheck.json and the figures")
    parser.add_argument("--quick", action="store_true", help="fewer random samples in check c")
    parser.add_argument("--notebooks", metavar="DIR", help="run the OBC notebooks of this download folder instead")
    parser.add_argument("--report", help="path of the notebook report (default: DIR/run_report.json)")
    parser.add_argument("--keep", metavar="DIR", help="folder for the executed notebooks")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds for one notebook cell")
    args = parser.parse_args()
    if args.notebooks:
        report = args.report or str(pathlib.Path(args.notebooks) / "run_report.json")
        run_notebooks(args.notebooks, report, args.keep, args.timeout)
        return
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = run_all(args.quick)
    (out_dir / "obc_crosscheck.json").write_text(json.dumps(results, indent=1, default=float))
    print("wrote", out_dir / "obc_crosscheck.json")
    make_figures(results, out_dir)
    print_summary(results)


if __name__ == "__main__":
    main()
