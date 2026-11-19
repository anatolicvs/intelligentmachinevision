"""Linear model predictive control (MPC). PoRA section 3.4, with the setup of Problem 4.

At each step the controller solves a short optimization problem from the
measured state. It applies only the first control. Then it solves again.
"""

import cvxpy as cvx
import numpy as np


def solve_mpc(x0, A, B, Qf, Q, R, N, x_upper, x_lower, r_u, r_N=np.inf):
    """Solves one finite-horizon problem.

        minimize    x_N' Qf x_N + sum_{k<N} (x_k' Q x_k + u_k' R u_k)
        subject to  x_{k+1} = A x_k + B u_k
                    x_lower <= x_k <= x_upper
                    |u_k| <= r_u          (each entry)
                    |x_N| <= r_N          (each entry; terminal constraint)
                    x_0 = measured state

    Returns (x, u, status). x and u are None when the problem has no solution.
    """
    n, m = Q.shape[0], R.shape[0]
    x, u = cvx.Variable((N + 1, n)), cvx.Variable((N, m))
    cost = cvx.quad_form(x[N], cvx.psd_wrap(Qf))
    constraints = [x[0] == x0]
    for k in range(N):
        cost += cvx.quad_form(x[k], cvx.psd_wrap(Q)) + cvx.quad_form(u[k], cvx.psd_wrap(R))
        constraints += [x[k + 1] == A @ x[k] + B @ u[k], cvx.norm_inf(u[k]) <= r_u]
    for k in range(N + 1):
        constraints += [x[k] <= x_upper, x[k] >= x_lower]
    if np.isfinite(r_N):
        constraints += [cvx.norm_inf(x[N]) <= r_N]
    problem = cvx.Problem(cvx.Minimize(cost), constraints)
    problem.solve(solver=cvx.CLARABEL)
    if problem.status not in ("optimal", "optimal_inaccurate"):
        return None, None, problem.status
    return x.value, u.value, problem.status


def run_mpc(x0, A, B, Qf, Q, R, N, x_upper, x_lower, r_u, r_N=np.inf, steps=20):
    """Runs the receding-horizon loop on the exact linear model.

    Returns a dict:
        x, u        closed-loop trajectory (what the system did)
        plans       the predicted states of each solve (what the controller expected)
        cost        sum of x'Qx + u'Ru along the closed-loop trajectory
        feasible    False when one solve had no solution; the loop stops there
    """
    x = np.asarray(x0, dtype=float)
    xs, us, plans, cost = [x], [], [], 0.0
    for _ in range(steps):
        plan_x, plan_u, _ = solve_mpc(x, A, B, Qf, Q, R, N, x_upper, x_lower, r_u, r_N)
        if plan_u is None:
            return {"x": np.array(xs), "u": np.array(us), "plans": plans, "cost": cost, "feasible": False}
        u = plan_u[0]                      # apply only the first control
        cost += float(x @ Q @ x + u @ R @ u)
        x = A @ x + B @ u
        xs.append(x)
        us.append(u)
        plans.append(plan_x)
    return {"x": np.array(xs), "u": np.array(us), "plans": plans, "cost": cost, "feasible": True}
