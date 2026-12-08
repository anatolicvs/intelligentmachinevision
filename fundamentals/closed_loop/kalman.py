"""The linear Kalman filter in predictor-corrector form. OBC section 7.3.

Source of the equations: R. M. Murray, "Optimization-Based Control" (OBC), version 2.3h,
chapter 7, pages 7-3 to 7-7. The code is ours. Digest: third_party/_digests/obc.md.

Model (OBC equation 7.5):

    x[k+1] = A x[k] + B u[k] + F v[k]      v: disturbance,   covariance Rv
    y[k]   = C x[k] + w[k]                 w: sensor noise,  covariance Rw

Names follow OBC: Rv and Rw are noise covariances, L is an estimator gain.
In lqr.py the letter R is an input weight and K is a feedback gain. Do not mix them.

Two estimates exist at each step k:
    x[k|k-1], P[k|k-1]   the prediction:  it uses the measurements up to step k-1
    x[k|k],   P[k|k]     the correction:  it uses the measurement of step k too
"""

import numpy as np


def predict(x, P, A, F, Rv, B=None, u=None):
    """Step 1, prediction (OBC page 7-5). Time moves one step. The covariance grows.

        x[k|k-1] = A x[k-1|k-1] + B u[k-1]
        P[k|k-1] = A P[k-1|k-1] A' + F Rv F'
    Returns (x_pred, P_pred).
    """
    x_pred = A @ x
    if B is not None and u is not None:
        x_pred = x_pred + B @ np.atleast_1d(u)
    P_pred = A @ P @ A.T + F @ Rv @ F.T
    return x_pred, 0.5 * (P_pred + P_pred.T)


def correct(x_pred, P_pred, y, C, Rw):
    """Step 2, correction (OBC page 7-5). A measurement arrives. The covariance shrinks.

        L~       = P[k|k-1] C' (Rw + C P[k|k-1] C')^-1
        x[k|k]   = x[k|k-1] - L~ (C x[k|k-1] - y[k])
        P[k|k]   = P[k|k-1] - L~ C P[k|k-1]
    Returns (x, P, L~, innovation). The innovation is y[k] - C x[k|k-1].
    """
    S = Rw + C @ P_pred @ C.T                      # covariance of the innovation
    gain = np.linalg.solve(S, C @ P_pred).T        # P C' S^-1 (S and P are symmetric)
    innovation = np.atleast_1d(y) - C @ x_pred
    x = x_pred + gain @ innovation
    P = P_pred - gain @ C @ P_pred
    return x, 0.5 * (P + P.T), gain, innovation


def correct_information(x_pred, P_pred, measurements):
    """Step 2 in information form (OBC page 7-7). Each sensor adds one term.

        I[k|k] = I[k|k-1] + sum_i C_i' Rw_i^-1 C_i            with I = P^-1
        Z[k|k] = Z[k|k-1] + sum_i C_i' Rw_i^-1 y_i            with Z = P^-1 x

    measurements: list of (y_i, C_i, Rw_i), one entry for each independent sensor.
    Returns (x, P). The result equals `correct` with the sensors stacked.
    """
    info = np.linalg.inv(P_pred)
    z = info @ x_pred
    for y, C, Rw in measurements:
        info = info + C.T @ np.linalg.solve(Rw, C)
        z = z + C.T @ np.linalg.solve(Rw, np.atleast_1d(y))
    P = np.linalg.inv(info)
    return P @ z, 0.5 * (P + P.T)


def predictor_gain(A, P_pred, C, Rw):
    """The gain of Theorem 7.2 (OBC page 7-3):  L = A P C' (Rw + C P C')^-1.

    It belongs to the one-step form (7.8):  x[k+1] = A x[k] + B u[k] - L (C x[k] - y[k]),
    where x[k] is the prediction x[k|k-1] and P is P[k|k-1].
    """
    S = Rw + C @ P_pred @ C.T
    return A @ np.linalg.solve(S, C @ P_pred).T


def steady_state(A, F, C, Rv, Rw, tol=1e-13, max_iters=100000):
    """Repeats predict and correct until P[k|k-1] stops changing.

    Returns a dict:
        P_pred   steady P[k|k-1]. It solves the filter Riccati equation of OBC page 7-4.
        P_filt   steady P[k|k].
        L_corr   steady gain L~ of the correction step.
        L_pred   steady gain L of Theorem 7.2. `control.dlqe` returns this one.
        steps    number of iterations.
    """
    n = A.shape[0]
    x, P = np.zeros(n), np.eye(n)
    P_pred_old = np.full((n, n), np.inf)
    for i in range(1, max_iters + 1):
        _, P_pred = predict(x, P, A, F, Rv)
        _, P, gain, _ = correct(x, P_pred, np.zeros(C.shape[0]), C, Rw)
        if np.max(np.abs(P_pred - P_pred_old)) < tol * max(1.0, np.max(np.abs(P_pred))):
            return {"P_pred": P_pred, "P_filt": P, "L_corr": gain,
                    "L_pred": predictor_gain(A, P_pred, C, Rw), "steps": i}
        P_pred_old = P_pred
    raise RuntimeError("The Kalman recursion did not converge. Is (A, C) detectable?")


def run_filter(ys, us, x0, P0, A, B, F, C, Rv, Rw):
    """Runs the filter over a record of measurements.

    ys[k] is the measurement of step k+1 (step 0 is the initial estimate x0, P0).
    us[k] is the input of step k. An entry ys[k] = None means "no measurement":
    the filter then predicts only (OBC page 7-5).
    Returns (xs, Ps): the corrected estimates x[k|k] and P[k|k] for k = 0 .. len(ys).
    """
    x, P = np.asarray(x0, dtype=float), np.asarray(P0, dtype=float)
    xs, Ps = [x], [P]
    for y, u in zip(ys, us):
        x, P = predict(x, P, A, F, Rv, B, u)
        if y is not None:
            x, P, _, _ = correct(x, P, y, C, Rw)
        xs.append(x)
        Ps.append(P)
    return np.array(xs), np.array(Ps)
