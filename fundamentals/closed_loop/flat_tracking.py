"""Trajectory tracking for the extended unicycle with differential flatness.

PoRA section 3.1.2, Example 3.1.2 and Problem 5.

The flat output is the position (x, y). Its second derivative is a virtual
input w. A PD law gives w. The matrix J maps w back to the real inputs:

    [x'', y''] = J(theta, v) [a, omega],     J = [[cos, -v sin], [sin, v cos]]
"""

import numpy as np

V_MIN = 1e-2  # J has no inverse at v = 0. This guard is ours; the chapter only names the problem.


def cubic_coefficients(start, end, t_f):
    """Coefficients of x_d(t) and y_d(t) on the basis 1, t, t^2, t^3 (Problem 5).

    start and end are states (x, y, v, theta). Four conditions fix each cubic:
    position and velocity at t = 0 and at t = t_f.
    Returns (cx, cy), four coefficients each.
    """
    M = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [1, t_f, t_f**2, t_f**3],
        [0, 1, 2 * t_f, 3 * t_f**2],
    ], dtype=float)
    x0, y0, v0, th0 = start
    xf, yf, vf, thf = end
    cx = np.linalg.solve(M, [x0, v0 * np.cos(th0), xf, vf * np.cos(thf)])
    cy = np.linalg.solve(M, [y0, v0 * np.sin(th0), yf, vf * np.sin(thf)])
    return cx, cy


def reference(cx, cy, t):
    """Returns the reference at time t: (x, y, x', y', x'', y'')."""
    pos = np.array([1, t, t**2, t**3])
    vel = np.array([0, 1, 2 * t, 3 * t**2])
    acc = np.array([0, 0, 2, 6 * t])
    return cx @ pos, cy @ pos, cx @ vel, cy @ vel, cx @ acc, cy @ acc


def controls_from_virtual(w, v, theta):
    """Maps the virtual input w = [x'', y''] to the real input [a, omega] = J^-1 w."""
    v = V_MIN if abs(v) < V_MIN else v
    J = np.array([[np.cos(theta), -v * np.sin(theta)], [np.sin(theta), v * np.cos(theta)]])
    return np.linalg.solve(J, w)


def open_loop_control(cx, cy, t):
    """The feedforward control alone: the inputs that follow the reference with no error."""
    _, _, xd, yd, xdd, ydd = reference(cx, cy, t)
    return controls_from_virtual(np.array([xdd, ydd]), np.hypot(xd, yd), np.arctan2(yd, xd))


def tracking_control(cx, cy, t, state, kp=2.0, kd=2.0):
    """The closed-loop law of Example 3.1.2 (equation 3.7):

        w1 = x_d'' + kp (x_d - x) + kd (x_d' - x')
        w2 = y_d'' + kp (y_d - y) + kd (y_d' - y')
        [a, omega] = J^-1 [w1, w2]
    """
    x, y, v, theta = state
    x_d, y_d, xd_d, yd_d, xdd_d, ydd_d = reference(cx, cy, t)
    x_dot, y_dot = v * np.cos(theta), v * np.sin(theta)
    w = np.array([
        xdd_d + kp * (x_d - x) + kd * (xd_d - x_dot),
        ydd_d + kp * (y_d - y) + kd * (yd_d - y_dot),
    ])
    return controls_from_virtual(w, v, theta)
