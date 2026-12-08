"""Stage 2 and stage 4: the average velocity field, and the walk along it.

Many straight lines pass through one point. A model that minimizes a squared error
learns the average of their velocities. For simple data this average has an exact formula.
Source: the post, section 4 ("But there is a catch" and its "Go deeper" box) and section 5 (part 2).
"""

import numpy as np
from scipy.spatial.distance import cdist

from .paths import linear_schedule


def _column(value, count):
    """A scalar or one value for each point, as a column (count, 1)."""
    return np.broadcast_to(np.asarray(value, dtype=float).reshape(-1, 1), (count, 1))


def _responsibilities(x, means, alpha, var, weights):
    """Share of each component at the points x: r[m, k] ~ w_k N(x_m; alpha_m mean_k, var_m I)."""
    diff = x[:, None, :] - alpha[:, :, None] * means[None, :, :]
    logit = -0.5 * (diff**2).sum(axis=2) / var
    if weights is not None:
        logit = logit + np.log(weights)[None, :]
    logit = logit - logit.max(axis=1, keepdims=True)
    r = np.exp(logit)
    return r / r.sum(axis=1, keepdims=True), diff


def mixture_posteriors(x, t, means, sd, weights=None, schedule=linear_schedule, floor=0.0):
    """E[x1 | x_t = x] and E[x0 | x_t = x] when the data is a mixture of round Gaussians.

    Component k has the mean means[k] and the standard deviation sd in each direction.
    sd = 0 gives a finite data set: each data point is one component.
    t is one time for all points, or one time for each point.
    `floor` is a lower limit for sigma_t. It keeps the formula finite at t = 1 when sd = 0.
    Returns (x1_mean, x0_mean, responsibilities).
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    means = np.asarray(means, dtype=float)
    alpha, sigma, _, _ = (_column(value, len(x)) for value in schedule(t))
    sigma = np.maximum(sigma, floor)
    var = sigma**2 + alpha**2 * sd**2  # variance of x_t inside one component
    r, diff = _responsibilities(x, means, alpha, var, weights)
    # Gaussian conditioning inside one component, then the average over the components.
    pull = np.einsum("mk,mkd->md", r, diff)
    x1_mean = r @ means + (alpha * sd**2 / var) * pull
    x0_mean = (sigma / var) * pull
    return x1_mean, x0_mean, r


def mixture_velocity(x, t, means, sd, weights=None, schedule=linear_schedule, floor=0.0):
    """The average velocity u_t(x) = E[velocity of the path | x_t = x] for mixture data.

    u = alpha' E[x1 | x] + sigma' E[x0 | x]. This is the exact minimum of the training loss.
    """
    x1_mean, x0_mean, _ = mixture_posteriors(x, t, means, sd, weights, schedule, floor)
    _, _, d_alpha, d_sigma = (_column(value, len(x1_mean)) for value in schedule(t))
    return d_alpha * x1_mean + d_sigma * x0_mean


def empirical_velocity(x, t, data, schedule=linear_schedule, floor=0.0):
    """The average velocity for a finite data set. On the straight path it is the formula of the post:

        w_i ~ exp(-|x - t x_i|^2 / (2 (1 - t)^2)),    u_t(x) = (sum_i w_i x_i - x) / (1 - t)
    """
    return mixture_velocity(x, t, data, 0.0, None, schedule, floor)


def mixture_log_density(x, t, means, sd, weights=None, schedule=linear_schedule):
    """log p_t(x) for mixture data in two dimensions."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    means = np.asarray(means, dtype=float)
    alpha, sigma, _, _ = schedule(t)
    var = float(sigma) ** 2 + float(alpha) ** 2 * sd**2
    w = np.full(len(means), 1.0 / len(means)) if weights is None else np.asarray(weights, dtype=float)
    diff = x[:, None, :] - float(alpha) * means[None, :, :]
    logit = -0.5 * (diff**2).sum(axis=2) / var + np.log(w)[None, :] - np.log(2.0 * np.pi * var)
    top = logit.max(axis=1)
    return top + np.log(np.exp(logit - top[:, None]).sum(axis=1))


def euler(field, start, steps, t0=0.0, t1=1.0, return_path=False):
    """Walks along a velocity field with `steps` Euler steps: x <- x + dt * field(x, t).

    The field is evaluated at t0, t0 + dt, ..., t1 - dt. It is never evaluated at t1.
    """
    x = np.array(start, dtype=float)
    dt = (t1 - t0) / steps
    path = [x.copy()]
    for k in range(steps):
        x = x + dt * field(x, t0 + k * dt)
        if return_path:
            path.append(x.copy())
    return (x, np.array(path)) if return_path else x


# ------------------------------------------------------------------ numbers that describe samples

def flow_map_determinant(field, start, steps, t1, h=1e-4):
    """Determinant of the slope of the map: start point -> position at time t1. 2-D only.

    A positive value at each point means that the map has no fold: neighbors do not swap sides.
    """
    columns = []
    for i in range(2):
        d = np.zeros(2)
        d[i] = h
        columns.append((euler(field, start + d, steps, 0.0, t1) - euler(field, start - d, steps, 0.0, t1)) / (2.0 * h))
    return columns[0][:, 0] * columns[1][:, 1] - columns[0][:, 1] * columns[1][:, 0]


def nearest_distance(points, targets):
    """For each point, the distance to the nearest target. Returns (len(points),)."""
    return cdist(points, targets).min(axis=1)


def energy_distance(a, b):
    """Distance between two sample sets: 2 E|a - b| - E|a - a'| - E|b - b'|. It is 0 for equal distributions."""
    return float(2.0 * cdist(a, b).mean() - cdist(a, a).mean() - cdist(b, b).mean())


def straightness(path):
    """Length of each trajectory divided by the straight distance of its ends. 1 means a straight line.

    `path` has the shape (steps + 1, particles, 2).
    """
    length = np.linalg.norm(np.diff(path, axis=0), axis=2).sum(axis=0)
    chord = np.linalg.norm(path[-1] - path[0], axis=1)
    return length / np.maximum(chord, 1e-12)


def figure_velocity(x, t, data, floor=0.015):
    """The velocity as the figure code of the post computes it (figures.js, function `vel`).

    It replaces 1 - t by max(1 - t, floor) in the weights and in the division.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    data = np.asarray(data, dtype=float)
    s = max(1.0 - t, floor)
    r, _ = _responsibilities(x, data, _column(t, len(x)), _column(s * s, len(x)), None)
    return (r @ data - x) / s
