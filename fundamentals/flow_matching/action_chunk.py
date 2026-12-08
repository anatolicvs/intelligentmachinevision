"""Stage 7a: one action chunk, made by diffusion and by flow matching.

An action chunk is a short list of future actions. Here it is a curve of 50 points
in a plane. Both samplers get an ideal predictor: it knows the true chunk.
Source: the post, sections 1 and 6 (figure 5). The diffusion step is equation (7)
of Ho et al., "Denoising Diffusion Probabilistic Models", 2020.
"""

import numpy as np


def demo_chunk(h=50):
    """The curve of figure 5 of the post: h points from the left to the right, with one arc."""
    s = np.linspace(0.0, 1.0, h)
    return np.stack((-2.6 + 5.2 * s, -1.8 + 2.4 * np.sin(np.pi * s) + 1.4 * s), axis=1)


def cosine_alpha_bar(steps=50, offset=0.008):
    """Signal share of each diffusion step, cosine schedule: alpha_bar[0] = 1 (clean), alpha_bar[steps] ~ 0."""
    k = np.arange(steps + 1) / steps
    f = np.cos((k + offset) / (1.0 + offset) * np.pi / 2.0) ** 2
    return f / f[0]


def ddpm_posterior(clean, x, a_now, a_prev):
    """Mean and standard deviation of the chunk one diffusion step earlier, when the true chunk is known.

    a_now and a_prev are the signal shares of the current step and of the step before it.
    """
    beta = min(1.0 - a_now / a_prev, 0.999)
    mean = (np.sqrt(a_prev) * beta * clean + np.sqrt(1.0 - beta) * (1.0 - a_prev) * x) / (1.0 - a_now)
    return mean, np.sqrt(beta * (1.0 - a_prev) / (1.0 - a_now))


def ddpm_sample(clean, start, rng, steps=50):
    """Diffusion sampling with the ideal predictor. Returns the path (steps + 1, h, 2).

    Each step mixes the true chunk with the current chunk and then adds new noise.
    The last step adds no noise.
    """
    ab = cosine_alpha_bar(steps)
    x = np.array(start, dtype=float)
    path = [x.copy()]
    for k in range(steps, 0, -1):
        mean, sd = ddpm_posterior(clean, x, ab[k], ab[k - 1])
        x = mean + (sd if k > 1 else 0.0) * rng.standard_normal(x.shape)
        path.append(x.copy())
    return np.array(path)


def flow_sample(clean, start, steps=10):
    """Flow-matching sampling with the ideal predictor. Returns the path (steps + 1, h, 2).

    With one true chunk, the velocity at each point of the line is clean - start.
    """
    x = np.array(start, dtype=float)
    path = [x.copy()]
    for k in range(steps):
        t = k / steps
        velocity = (clean - x) / (1.0 - t)  # equals clean - start on the straight line
        x = x + velocity / steps
        path.append(x.copy())
    return np.array(path)


def detour(path):
    """Travelled length of each waypoint divided by the straight distance of its ends. Returns (h,)."""
    length = np.linalg.norm(np.diff(path, axis=0), axis=2).sum(axis=0)
    return length / np.linalg.norm(path[-1] - path[0], axis=1)
