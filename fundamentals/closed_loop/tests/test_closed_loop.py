"""Tests of the chapter algorithms. Each test checks a statement of PoRA chapter 3.

Run (from the repository root):  pixi run -e pora fund-test
"""

import numpy as np
import pytest
from scipy.linalg import solve_discrete_are

from fundamentals.closed_loop import flat_tracking, ilqr, lqr, mpc, pid, so101
from fundamentals.closed_loop import systems as S

UPRIGHT = np.array([0.0, np.pi, 0.0, 0.0])
DT = 0.1


def cartpole_lti():
    """Problem 2 part (a): A = I + dt df/ds, B = dt df/du at the upright state."""
    Ac, Bc = S.linearize(S.cartpole, UPRIGHT, [0.0])
    return np.eye(4) + DT * Ac, DT * Bc


# --- 3.1.1 PID ---------------------------------------------------------------

@pytest.mark.parametrize("kp,kd", [(2.0, 3.0), (1.0, 0.2), (10.0, 1.0)])
def test_pd_eigenvalue_formula_of_example_3_1_1(kp, kd):
    A_cl = S.DOUBLE_INTEGRATOR_A - S.DOUBLE_INTEGRATOR_B @ np.array([[kp, kd]])
    numeric = np.sort_complex(np.linalg.eigvals(A_cl))
    formula = np.sort_complex(pid.pd_double_integrator_eigenvalues(kp, kd))
    assert np.allclose(numeric, formula)
    assert np.all(formula.real < 0)   # kp > 0 and kd > 0 give a stable loop


def test_pd_stabilizes_the_inverted_pendulum_of_problem_1():
    kp, kd = -10.0, -0.5   # the notebook values, with u = kp theta + kd theta_dot
    A, B = S.linearize(S.pendulum, [0.0, 0.0], [0.0])
    assert np.allclose(A, [[0, 1], [9.81, 0]], atol=1e-6)        # Example 3.3.1
    assert np.max(np.linalg.eigvals(A).real) > 0                 # open loop: unstable
    assert np.all(np.linalg.eigvals(A + B @ np.array([[kp, kd]])).real < 0)
    xs, _ = S.simulate(S.pendulum, [np.deg2rad(80.0), 0.0], lambda k, x: kp * x[0] + kd * x[1], 0.03, 1000)
    assert abs(xs[-1, 0]) < 0.05


def test_integral_term_removes_the_steady_state_error():
    """Section 3.1.1: the I term removes the steady-state error. Constant force on a mass."""
    def final_error(ki):
        controller, x, v, dt = pid.PID(4.0, ki, 3.0, 0.01), 0.0, 0.0, 0.01
        for _ in range(3000):
            u = controller.step(1.0, x)
            v += (u - 2.0) * dt      # -2.0 is a constant disturbance force
            x += v * dt
        return abs(1.0 - x)
    assert final_error(0.0) == pytest.approx(0.5, abs=0.01)   # PD: error = disturbance / kp
    assert final_error(2.0) < 0.01                            # PID: error goes to zero


# --- 3.2 LQR -----------------------------------------------------------------

def test_lqr_double_integrator_of_algorithm_3_2_1():
    K, P = lqr.lqr_continuous(S.DOUBLE_INTEGRATOR_A, S.DOUBLE_INTEGRATOR_B, np.eye(2), np.eye(1))
    assert np.allclose(K, [[1.0, np.sqrt(3.0)]])
    assert np.all(np.linalg.eigvals(S.DOUBLE_INTEGRATOR_A - S.DOUBLE_INTEGRATOR_B @ K).real < 0)


def test_cartpole_jacobians_match_problem_2():
    Ac, Bc = S.linearize(S.cartpole, UPRIGHT, [0.0])
    mp, mc, l, g = 2.0, 10.0, 1.0, 9.81
    expected_A = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [0, mp * g / mc, 0, 0], [0, (mc + mp) * g / (mc * l), 0, 0]])
    expected_B = np.array([[0], [0], [1 / mc], [1 / (mc * l)]])
    assert np.allclose(Ac, expected_A, atol=1e-6)
    assert np.allclose(Bc, expected_B, atol=1e-6)


def test_riccati_recursion_converges_to_the_dare_solution():
    A, B = cartpole_lti()
    K, P, steps = lqr.lqr_discrete_infinite(A, B, np.eye(4), np.eye(1), tol=1e-10)
    assert np.allclose(P, solve_discrete_are(A, B, np.eye(4), np.eye(1)), rtol=1e-5)
    assert np.all(np.abs(np.linalg.eigvals(A - B @ K)) < 1)
    Ks, _ = lqr.lqr_discrete_finite(A, B, np.eye(4), np.eye(1), np.zeros((4, 4)), 2000)
    assert np.allclose(Ks[0], K, atol=1e-6)   # a long finite horizon gives the same first gain


def test_lqr_balances_the_cartpole_of_problem_2c():
    A, B = cartpole_lti()
    K, _, _ = lqr.lqr_discrete_infinite(A, B, np.eye(4), np.eye(1))
    assert np.allclose(np.round(K, 2), [[-0.73, 231.85, -4.22, 68.25]], atol=0.02)
    start = [0.0, 3 * np.pi / 4, 0.0, 0.0]
    xs, _ = S.simulate(S.cartpole, start, lambda k, x: -K @ (x - UPRIGHT), DT, 300)
    assert np.max(np.abs(xs[-1] - UPRIGHT)) < 0.1


def test_lqr_tracks_an_infeasible_reference_badly_as_problem_2d_says():
    A, B = cartpole_lti()
    K, _, _ = lqr.lqr_discrete_infinite(A, B, np.eye(4), np.eye(1))
    def ref(t):
        w = 2 * np.pi / 10.0
        return np.array([10 * np.sin(w * t), np.pi, 10 * w * np.cos(w * t), 0.0])
    xs, _ = S.simulate(S.cartpole, UPRIGHT, lambda k, x: -K @ (x - ref(k * DT)), DT, 300)
    theta_error = np.abs(xs[:, 1] - np.pi)
    assert theta_error.max() > 0.1        # the pole cannot stay upright while the cart accelerates
    assert theta_error.max() < np.pi / 2  # but the loop keeps it from falling


def test_affine_lqr_reduces_to_plain_lqr():
    A, B = cartpole_lti()
    N, Q, R = 50, np.eye(4), np.eye(1)
    Ks, _ = lqr.lqr_discrete_finite(A, B, Q, R, Q, N)
    zeros_n, zeros_m = np.zeros(4), np.zeros(1)
    Ka, ka = lqr.lqr_affine([A] * N, [B] * N, [zeros_n] * N, [Q] * N, [R] * N, [np.zeros((4, 1))] * N,
                            [zeros_n] * N, [zeros_m] * N, Q, zeros_n)
    assert np.allclose(Ka[0], Ks[0])
    assert np.allclose(ka[0], 0.0)


# --- 3.3.3 iLQR --------------------------------------------------------------

@pytest.fixture(scope="module")
def swing_up():
    """Problem 3: cart-pole swing-up with the notebook's cost matrices."""
    f = lambda s, u: S.euler_step(S.cartpole, s, u, DT)
    return ilqr.ilqr(f, np.zeros(4), UPRIGHT, 99, np.diag([10.0, 10.0, 2.0, 2.0]), 1e-2 * np.eye(1), 1e2 * np.eye(4))


def test_ilqr_plan_reaches_the_upright_state(swing_up):
    assert swing_up.costs[-1] < swing_up.costs[0]
    assert all(b <= a + 1e-9 for a, b in zip(swing_up.costs, swing_up.costs[1:]))   # line search: no increase
    assert np.max(np.abs(swing_up.x_nominal[-1] - UPRIGHT)) < 0.05


def test_ilqr_open_loop_fails_and_closed_loop_succeeds_as_problem_3d_says(swing_up):
    """The plan uses the Euler model. The simulation uses exact physics. Only feedback absorbs the difference."""
    open_xs, _ = S.simulate(S.cartpole, np.zeros(4), lambda k, x: swing_up.control(k, x, closed_loop=False), DT, 99)
    closed_xs, _ = S.simulate(S.cartpole, np.zeros(4), lambda k, x: swing_up.control(k, x, closed_loop=True), DT, 99)
    assert abs(open_xs[-1, 1] - np.pi) > 1.0
    assert np.max(np.abs(closed_xs[-1] - UPRIGHT)) < 0.05


# --- 3.4 MPC -----------------------------------------------------------------

A_MPC = np.array([[1.0, 1.0], [0.0, 1.0]])
B_MPC = np.array([[0.0], [1.0]])
Q_MPC, R_MPC = np.eye(2), 10.0 * np.eye(1)
X_UPPER, X_LOWER, X0 = np.array([1.0, 5.0]), np.array([-6.0, -5.0]), np.array([-5.5, 3.0])


def run(Qf, N=3, r_N=np.inf):
    return mpc.run_mpc(X0, A_MPC, B_MPC, Qf, Q_MPC, R_MPC, N, X_UPPER, X_LOWER, 1.0, r_N, steps=20)


def test_mpc_obeys_the_constraints():
    result = run(Q_MPC)
    assert result["feasible"]
    assert np.all(np.abs(result["u"]) <= 1.0 + 1e-6)
    assert np.all(result["x"] <= X_UPPER + 1e-6) and np.all(result["x"] >= X_LOWER - 1e-6)


def test_dare_terminal_cost_is_better_than_Qf_equal_Q_as_problem_4c_says():
    plain, dare = run(Q_MPC), run(solve_discrete_are(A_MPC, B_MPC, Q_MPC, R_MPC))
    assert dare["cost"] < plain["cost"]
    # With the DARE terminal cost the first plan and the real trajectory agree. With Qf = Q they differ.
    gap = lambda r: np.max(np.abs(r["plans"][0][1:4] - r["x"][1:4]))
    assert gap(dare) < 1e-4 < gap(plain)


def test_terminal_constraint_needs_a_longer_horizon_as_problem_4d_says():
    Qf = solve_discrete_are(A_MPC, B_MPC, Q_MPC, R_MPC)
    assert not run(Qf, N=3, r_N=0.0)["feasible"]     # horizon too short to reach the origin
    costs = [run(Qf, N=N, r_N=0.0)["cost"] for N in (6, 10, 15)]
    assert costs[0] > costs[1] >= costs[2] - 1e-6    # a longer horizon lowers the cost


# --- 3.1.2 flatness-based tracking -------------------------------------------

def unicycle_end_error(closed_loop, seed):
    """Problem 5: follow the cubic reference for 25 s with noise on v and omega."""
    rng = np.random.default_rng(seed)
    cx, cy = flat_tracking.cubic_coefficients((0, 0, 0.5, -np.pi / 2), (5, 5, 0.5, -np.pi / 2), 25.0)
    x, dt = np.array([0.0, 0.0, 0.5, -np.pi / 2]), 0.05
    for k in range(500):
        t = k * dt
        if closed_loop:
            u = flat_tracking.tracking_control(cx, cy, t, x)
            u[1] = np.clip(u[1], -1.0, 1.0)          # om_max = 1, as in the notebook
        else:
            u = flat_tracking.open_loop_control(cx, cy, t)
        noise = np.sqrt(0.2) * rng.standard_normal(2)
        f = lambda s, c: np.array([(s[2] + noise[0]) * np.cos(s[3]), (s[2] + noise[0]) * np.sin(s[3]), c[0], c[1] + noise[1]])
        for _ in range(5):
            x = S.rk4_step(f, x, u, dt / 5)
    return np.hypot(x[0] - 5.0, x[1] - 5.0)


def test_cubic_reference_meets_its_boundary_conditions():
    cx, cy = flat_tracking.cubic_coefficients((0, 0, 0.5, -np.pi / 2), (5, 5, 0.5, -np.pi / 2), 25.0)
    x, y, xd, yd, _, _ = flat_tracking.reference(cx, cy, 25.0)
    assert np.allclose([x, y, np.hypot(xd, yd), np.arctan2(yd, xd)], [5, 5, 0.5, -np.pi / 2])


def test_closed_loop_tracking_beats_open_loop_under_noise():
    open_errors = [unicycle_end_error(False, s) for s in range(5)]
    closed_errors = [unicycle_end_error(True, s) for s in range(5)]
    assert max(closed_errors) < 0.5 < min(open_errors)


# --- the algorithms on the SO-101 model --------------------------------------

needs_so101 = pytest.mark.skipif(
    not so101.SCENE.exists(),
    reason="needs the SO-101 model: git submodule update --init --depth 1 third_party/mujoco_menagerie")


@needs_so101
def test_so101_lqr_is_stable():
    _, _, _, eigenvalue_sizes = so101.design_lqr(so101.So101Torque())
    assert eigenvalue_sizes.max() < 1.0


@needs_so101
def test_so101_integral_term_removes_the_gravity_error():
    pd, pid_result = so101.run("pd"), so101.run("pid")
    assert pd["final_error"] > 0.01           # gravity leaves a steady error with PD alone
    assert pid_result["final_error"] < 0.005


@needs_so101
def test_so101_feedforward_helps_only_when_the_model_is_right():
    known, unknown = so101.run("lqr", payload_kg=0.0), so101.run("lqr", payload_kg=0.1)
    assert unknown["final_error"] > 2 * known["final_error"]   # a payload the model does not know
    assert so101.run("pid", payload_kg=0.1)["final_error"] < 0.005
