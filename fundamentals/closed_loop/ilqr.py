"""Iterative LQR (iLQR). PoRA section 3.3.3, with the cost of Problem 3.

Problem:  find controls u_0 .. u_{N-1} that minimize

    J = 1/2 (x_N - goal)' QN (x_N - goal)
        + 1/2 sum_k [ (x_k - goal)' Q (x_k - goal) + u_k' R u_k ]

subject to the nonlinear discrete dynamics x_{k+1} = f(x_k, u_k).

The result is a nominal trajectory AND a feedback gain for each step.
"""

import dataclasses

import numpy as np

from fundamentals.closed_loop.systems import linearize


@dataclasses.dataclass
class IlqrResult:
    x_nominal: np.ndarray   # (N + 1, n) planned states
    u_nominal: np.ndarray   # (N, m) planned controls
    K: np.ndarray           # (N, m, n) feedback gains
    costs: list             # cost after each iteration
    iterations: int

    def control(self, k: int, x: np.ndarray, closed_loop: bool = True) -> np.ndarray:
        """Returns the control for step k.

        closed_loop=False replays the plan.  closed_loop=True adds the feedback
        term:  u = u_nominal[k] - K[k] (x - x_nominal[k]).
        """
        k = min(k, len(self.u_nominal) - 1)
        if not closed_loop:
            return self.u_nominal[k]
        return self.u_nominal[k] - self.K[k] @ (x - self.x_nominal[k])


def _cost(xs, us, goal, Q, R, QN):
    dx = xs[:-1] - goal
    stage = 0.5 * (np.einsum("ki,ij,kj->", dx, Q, dx) + np.einsum("ki,ij,kj->", us, R, us))
    end = xs[-1] - goal
    return stage + 0.5 * end @ QN @ end


def _rollout(f, x0, us):
    xs = [x0]
    for u in us:
        xs.append(f(xs[-1], u))
    return np.array(xs)


def ilqr(f, x0, goal, N, Q, R, QN, eps=1e-3, max_iters=200, mu=1e-6):
    """Runs iLQR. Steps 1 to 7 of section 3.3.3.

    Args:
        f: discrete dynamics, x_next = f(x, u).
        mu: regularization. The chapter recommends to add mu * I to H_uu.
    """
    x0, goal = np.asarray(x0, dtype=float), np.asarray(goal, dtype=float)
    n, m = Q.shape[0], R.shape[0]

    # Step 1: a feasible nominal trajectory. Zero controls, rolled out through f.
    us = np.zeros((N, m))
    xs = _rollout(f, x0, us)
    costs = [_cost(xs, us, goal, Q, R, QN)]
    K = np.zeros((N, m, n))

    for iteration in range(1, max_iters + 1):
        # Steps 2 to 4, the backward pass. P and p describe the cost-to-go of
        # the deviation from the nominal trajectory.
        P, p = QN, QN @ (xs[N] - goal)
        k_ff = np.zeros((N, m))
        for t in reversed(range(N)):
            A, B = linearize(f, xs[t], us[t])     # step 2: linearize the dynamics
            q = Q @ (xs[t] - goal)                # step 3: expand the cost
            r = R @ us[t]
            h_x, h_u = q + A.T @ p, r + B.T @ p   # step 4: one affine LQR step
            H_xx = Q + A.T @ P @ A
            H_xu = A.T @ P @ B
            H_uu = R + B.T @ P @ B + mu * np.eye(m)
            K[t] = np.linalg.solve(H_uu, H_xu.T)
            k_ff[t] = np.linalg.solve(H_uu, h_u)
            P = H_xx - H_xu @ K[t]
            P = 0.5 * (P + P.T)
            p = h_x - H_xu @ k_ff[t]

        # Step 5, the forward pass, with a line search on the step length alpha.
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.0):
            new_xs, new_us = [x0], []
            for t in range(N):
                u = us[t] - alpha * k_ff[t] - K[t] @ (new_xs[t] - xs[t])
                new_us.append(u)
                new_xs.append(f(new_xs[t], u))
            new_xs, new_us = np.array(new_xs), np.array(new_us)
            new_cost = _cost(new_xs, new_us, goal, Q, R, QN)
            if np.isfinite(new_cost) and new_cost < costs[-1]:
                break

        # Steps 6 and 7: the new trajectory becomes the nominal one. Stop on a small change.
        change = np.max(np.abs(new_us - us))
        xs, us = new_xs, new_us
        costs.append(new_cost)
        if change < eps:
            break

    return IlqrResult(xs, us, K.copy(), costs, iteration)
