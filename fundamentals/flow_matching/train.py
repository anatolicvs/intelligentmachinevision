"""Stage 3: train a small network with the regression loss of flow matching.

One training step:
    1. Take a data point x1 and a noise point x0. Draw a time t.
    2. Make the point x_t = (1 - t) x0 + t x1 on the straight line.
    3. Move the output of the network at (x_t, t) toward the target x1 - x0.

No step solves a differential equation. Source: the post, section 4.
The network is a plain NumPy program, so each line of the gradient is visible.
"""

from dataclasses import dataclass, field

import numpy as np

from .paths import sample_pi0_time

FREQUENCIES = np.array([1.0, 2.0, 4.0, 8.0])


def features(x, t):
    """Input of the network: the position, the time, and sine and cosine waves of the time."""
    t = np.broadcast_to(np.asarray(t, dtype=float).reshape(-1, 1), (len(x), 1))
    phase = 2.0 * np.pi * t * FREQUENCIES[None, :]
    return np.hstack((x, t, np.sin(phase), np.cos(phase)))


def init_params(rng, hidden=128, n_in=11, n_out=2):
    """Weights of a network with two hidden layers."""
    def layer(a, b):
        return rng.standard_normal((a, b)) / np.sqrt(a), np.zeros(b)
    w1, b1 = layer(n_in, hidden)
    w2, b2 = layer(hidden, hidden)
    w3, b3 = layer(hidden, n_out)
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": 0.1 * w3, "b3": b3}


def forward(params, x, t, cache=False):
    """The predicted velocity at the points x and the times t."""
    f = features(x, t)
    h1 = np.tanh(f @ params["w1"] + params["b1"])
    h2 = np.tanh(h1 @ params["w2"] + params["b2"])
    out = h2 @ params["w3"] + params["b3"]
    return (out, (f, h1, h2)) if cache else out


def loss_and_grad(params, x, t, target):
    """Mean squared error against the target velocity, and its slope for each weight."""
    out, (f, h1, h2) = forward(params, x, t, cache=True)
    err = out - target
    loss = float((err**2).sum(axis=1).mean())
    d_out = 2.0 * err / len(x)
    grad = {"w3": h2.T @ d_out, "b3": d_out.sum(axis=0)}
    d_h2 = (d_out @ params["w3"].T) * (1.0 - h2**2)
    grad["w2"], grad["b2"] = h1.T @ d_h2, d_h2.sum(axis=0)
    d_h1 = (d_h2 @ params["w2"].T) * (1.0 - h1**2)
    grad["w1"], grad["b1"] = f.T @ d_h1, d_h1.sum(axis=0)
    return loss, grad


def cfm_batch(data, batch, rng, time_sampling="uniform"):
    """One training batch: the points x_t, their times, and the targets x1 - x0."""
    x1 = data[rng.integers(0, len(data), size=batch)]
    x0 = rng.standard_normal(x1.shape)
    t = sample_pi0_time(batch, rng) if time_sampling == "pi0" else rng.uniform(0.0, 1.0, size=batch)
    xt = (1.0 - t[:, None]) * x0 + t[:, None] * x1
    return xt, t, x1 - x0


@dataclass
class TrainResult:
    params: dict
    losses: list = field(default_factory=list)  # one mean loss for each block of 100 steps


def train_cfm(data, steps=6000, batch=512, lr=2e-3, hidden=128, seed=0, time_sampling="uniform"):
    """Trains the network with Adam. Returns the weights and the loss curve."""
    rng = np.random.default_rng(seed)
    params = init_params(rng, hidden)
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(p) for k, p in params.items()}
    losses, block = [], []
    for step in range(1, steps + 1):
        xt, t, target = cfm_batch(data, batch, rng, time_sampling)
        loss, grad = loss_and_grad(params, xt, t, target)
        rate = lr * 0.5 * (1.0 + np.cos(np.pi * step / steps))  # the step size falls to zero
        for k in params:
            m[k] = 0.9 * m[k] + 0.1 * grad[k]
            v[k] = 0.999 * v[k] + 0.001 * grad[k] ** 2
            m_hat, v_hat = m[k] / (1.0 - 0.9**step), v[k] / (1.0 - 0.999**step)
            params[k] = params[k] - rate * m_hat / (np.sqrt(v_hat) + 1e-8)
        block.append(loss)
        if step % 100 == 0:
            losses.append(float(np.mean(block)))
            block = []
    return TrainResult(params, losses)


def network_field(params):
    """The trained network as a velocity field for `fields.euler`."""
    return lambda x, t: forward(params, x, t)
