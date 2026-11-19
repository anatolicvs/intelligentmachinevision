"""The linear quadratic regulator (LQR). PoRA section 3.2.

All functions use the sign of the chapter text:   u = -K x.
(Problem 2 of the chapter puts the minus sign into K. The control is the same.)
"""

import numpy as np
from scipy.linalg import solve_continuous_are


def lqr_continuous(A, B, Q, R):
    """Infinite horizon, continuous time (Algorithm 3.2.1).

    Minimizes  integral of (x'Qx + u'Ru) dt  subject to  x' = Ax + Bu.
    Solves  A'P + PA - P B R^-1 B'P + Q = 0,  then  K = R^-1 B'P.
    Returns (K, P).
    """
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ P)
    return K, P


def riccati_step(A, B, Q, R, P_next):
    """One backward step of the discrete Riccati recursion (section "Discrete-time LQR").

        K = (R + B'P B)^-1 B'P A
        P = Q + A'P A - A'P B K
    Returns (K, P) for the step before P_next.
    """
    K = np.linalg.solve(R + B.T @ P_next @ B, B.T @ P_next @ A)
    P = Q + A.T @ P_next @ A - A.T @ P_next @ B @ K
    return K, 0.5 * (P + P.T)


def lqr_discrete_finite(A, B, Q, R, Qf, N):
    """Finite horizon, discrete time. Starts at P_N = Qf and goes backward.

    Returns (Ks, Ps): Ks[t] is the gain for step t, Ps[t] the cost-to-go matrix.
    The gain changes with time. Use Ks[t] at step t:  u_t = -Ks[t] x_t.
    """
    P = Qf
    Ks, Ps = [None] * N, [None] * (N + 1)
    Ps[N] = Qf
    for t in reversed(range(N)):
        Ks[t], P = riccati_step(A, B, Q, R, P)
        Ps[t] = P
    return Ks, Ps


def lqr_discrete_infinite(A, B, Q, R, tol=1e-4, max_iters=10000):
    """Infinite horizon, discrete time: repeat the Riccati step until P stops changing.

    Problem 2 gives this rule: start at P = 0, stop when the largest entry of
    the change of P is below 1e-4. The limit solves the DARE.
    Returns (K, P, number of steps).
    """
    P = np.zeros_like(Q, dtype=float)
    for i in range(1, max_iters + 1):
        K, P_new = riccati_step(A, B, Q, R, P)
        if np.max(np.abs(P_new - P)) < tol:
            return K, P_new, i
        P = P_new
    raise RuntimeError("The Riccati recursion did not converge. Is (A, B) stabilizable?")


def lqr_affine(A, B, c, Q, R, S, q, r, Qf, qf):
    """Time-varying LQR with affine dynamics and linear cost terms.

    Section "LQR with affine dynamics and quadratic and linear costs".
    This is the inner solver of iLQR.

        dynamics   x_{t+1} = A_t x_t + B_t u_t + c_t
        stage cost 1/2 x'Q_t x + 1/2 u'R_t u + x'S_t u + q_t'x + r_t'u
        end cost   1/2 x'Qf x + qf'x

    Each of A, B, c, Q, R, S, q, r is a list with one entry for each step.
    Returns (Ks, ks):   u_t = -Ks[t] x_t - ks[t].
    """
    N = len(A)
    P, p = Qf, qf
    Ks, ks = [None] * N, [None] * N
    for t in reversed(range(N)):
        h_x = q[t] + A[t].T @ (p + P @ c[t])
        h_u = r[t] + B[t].T @ (p + P @ c[t])
        H_xx = Q[t] + A[t].T @ P @ A[t]
        H_xu = S[t] + A[t].T @ P @ B[t]
        H_uu = R[t] + B[t].T @ P @ B[t]
        Ks[t] = np.linalg.solve(H_uu, H_xu.T)
        ks[t] = np.linalg.solve(H_uu, h_u)
        P = H_xx - H_xu @ Ks[t]
        P = 0.5 * (P + P.T)
        p = h_x - H_xu @ ks[t]
    return Ks, ks


def tracking_control(u_nominal, K, x, x_nominal):
    """The LQR tracking law (section 3.2.2):   u = u_nominal - K (x - x_nominal).

    u_nominal is the feedforward term. -K (x - x_nominal) is the feedback term.
    """
    return u_nominal - K @ (x - x_nominal)
