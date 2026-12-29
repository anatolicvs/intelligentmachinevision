"""Stage 6: change the velocity at sampling time, after the training.

Two forms. The first one follows a condition more strongly. The second one pushes
the predicted end point away from a forbidden region. Source: the post, section 5 (part 3).
"""

import numpy as np

from .paths import endpoint_from_velocity


def classifier_free(v_uncond, v_cond, w):
    """v = v_uncond + w (v_cond - v_uncond). w = 1 is the plain conditional velocity."""
    return v_uncond + w * (v_cond - v_uncond)


def disc_cost(center, radius):
    """A cost for an end point p: 0 outside the disc, 0.5 (radius - distance)^2 inside."""
    center = np.asarray(center, dtype=float)

    def cost(p):
        depth = np.clip(radius - np.linalg.norm(p - center, axis=1), 0.0, None)
        return 0.5 * depth**2

    return cost


def endpoint_cost(field, cost, x, t):
    """The cost of the predicted end point x1_hat = x + (1 - t) v(x, t), for each point x."""
    return cost(endpoint_from_velocity(x, t, field(x, t)))


def endpoint_cost_gradient(field, cost, x, t, h=1e-4):
    """Slope of that cost for the current position x, from central differences."""
    grad = np.zeros_like(x)
    for i in range(x.shape[1]):
        d = np.zeros(x.shape[1])
        d[i] = h
        grad[:, i] = (endpoint_cost(field, cost, x + d, t) - endpoint_cost(field, cost, x - d, t)) / (2 * h)
    return grad


def constraint_guided(field, cost, strength):
    """A new field: v(x, t) - strength * slope of the end-point cost."""
    return lambda x, t: field(x, t) - strength * endpoint_cost_gradient(field, cost, x, t)
