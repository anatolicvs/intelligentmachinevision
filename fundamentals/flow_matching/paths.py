"""Stage 1: the path from one noise point to one data point, and what a model can predict.

Symbols: x0 is a noise point, x1 is a data point, x_t is the point between them at time t.
Source: the post, sections 0, 4 and 5 (part 1), and the "Go deeper" box of section 6.
"""

import numpy as np


# ------------------------------------------------------------------ the toy data of the post

def ring_centers(radius=2.6, modes=8):
    """The centers of the clusters: `modes` points on a circle. Returns (modes, 2)."""
    angle = np.arange(modes) * 2.0 * np.pi / modes
    return radius * np.stack((np.cos(angle), np.sin(angle)), axis=1)


def ring(n, rng, radius=2.6, sd=0.18, modes=8):
    """n data points in `modes` clusters. Point i belongs to cluster i % modes.

    The post draws its figures 2 and 4 from this set (figures.js, function `ring`).
    """
    centers = ring_centers(radius, modes)
    return centers[np.arange(n) % modes] + sd * rng.standard_normal((n, 2))


# ------------------------------------------------------------------ schedules: how noise turns into data

def linear_schedule(t):
    """The straight path: alpha = t, sigma = 1 - t. Returns (alpha, sigma, d alpha/dt, d sigma/dt)."""
    t = np.asarray(t, dtype=float)
    return t, 1.0 - t, np.ones_like(t), -np.ones_like(t)


def vp_schedule(t):
    """A variance-preserving path: alpha = sin(pi t / 2), sigma = cos(pi t / 2), so alpha^2 + sigma^2 = 1.

    It is the cosine schedule of diffusion in continuous time, with the time direction of this folder.
    """
    t = np.asarray(t, dtype=float)
    a = 0.5 * np.pi
    return np.sin(a * t), np.cos(a * t), a * np.cos(a * t), -a * np.sin(a * t)


def interpolate(x0, x1, t, schedule=linear_schedule):
    """The point of the path at time t: x_t = alpha_t x1 + sigma_t x0."""
    alpha, sigma, _, _ = schedule(t)
    return alpha * x1 + sigma * x0


def conditional_velocity(x0, x1, t=0.0, schedule=linear_schedule):
    """The velocity of one path: d x_t / dt = alpha' x1 + sigma' x0. On the straight path: x1 - x0."""
    _, _, d_alpha, d_sigma = schedule(t)
    return d_alpha * x1 + d_sigma * x0


def conditional_velocity_at(x, x1, t):
    """The same velocity of the straight path, written with the position: (x1 - x) / (1 - t)."""
    return (x1 - x) / (1.0 - t)


# ------------------------------------------------------------------ three things a model can predict

def endpoint_from_velocity(x, t, v):
    """Go on with the velocity v for the time that is left: x1_hat = x + (1 - t) v."""
    return x + (1.0 - t) * v


def noise_from_velocity(x, t, v):
    """Go back with the velocity v for the time that has passed: x0_hat = x - t v."""
    return x - t * v


def velocity_from_endpoint(x, t, x1_hat):
    """v = (x1_hat - x) / (1 - t). The division makes an error of x1_hat larger near t = 1."""
    return (x1_hat - x) / (1.0 - t)


def velocity_from_noise(x, t, x0_hat):
    """v = (x - x0_hat) / t. The division makes an error of x0_hat larger near t = 0."""
    return (x - x0_hat) / t


def score_from_velocity(x, t, v):
    """The score, the slope of log p_t, from the velocity of the straight path: s = (t v - x) / (1 - t)."""
    return (t * v - x) / (1.0 - t)


def velocity_from_score(x, t, s):
    """The velocity of the straight path from the score: v = (x + (1 - t) s) / t."""
    return (x + (1.0 - t) * s) / t


# ------------------------------------------------------------------ how pi0 draws the training time

PI0_S = 0.999  # the largest training time of pi0


def pi0_time_density(tau, s=PI0_S):
    """Density of the training time of pi0: p(tau) = 3 / (2 s) * sqrt(1 - tau / s) on 0 <= tau <= s."""
    tau = np.asarray(tau, dtype=float)
    inside = (tau >= 0.0) & (tau <= s)
    return np.where(inside, 1.5 / s * np.sqrt(np.clip(1.0 - tau / s, 0.0, None)), 0.0)


def pi0_time_cdf(tau, s=PI0_S):
    """P(time <= tau) for the density above: 1 - (1 - tau / s)^1.5."""
    tau = np.clip(np.asarray(tau, dtype=float), 0.0, s)
    return 1.0 - (1.0 - tau / s) ** 1.5


def sample_pi0_time(n, rng, s=PI0_S):
    """Draws n training times. A Beta(1.5, 1) number b gives tau = s (1 - b)."""
    return s * (1.0 - rng.beta(1.5, 1.0, size=n))


def to_openpi_time(tau):
    """The openpi code counts time the other way: t = 1 is noise and t = 0 is the action."""
    return 1.0 - tau


def to_openpi_velocity(v):
    """In the openpi direction the target is noise minus action, so the velocity changes its sign."""
    return -v
