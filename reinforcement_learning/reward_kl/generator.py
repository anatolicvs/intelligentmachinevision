"""A one-step generator that learns from a reward and from a KL term (the training idea of FLiTo, on two numbers).

    start    copy the teacher roughly: a regression from noise to the end points of its 100 small steps
    tune     repeat: 1. make shapes x = G(z)
                     2. a helper network learns the score of these shapes (flow matching, several updates)
                     3. move x up the reward and down the KL, then move the weights of G so that it follows

The KL part is distribution matching distillation: at a noise level t the slope of KL(q_t || p_t) for one sample is
t (score of q_t - score of p_t). The teacher gives the score of p_t. The helper gives the score of q_t.
"""

import numpy as np

from fundamentals.flow_matching.fields import euler, mixture_velocity
from fundamentals.flow_matching.paths import score_from_velocity
from fundamentals.flow_matching.train import cfm_batch, forward, init_params, loss_and_grad

from . import toy

T_MIN, T_MAX = 0.02, 0.95   # noise levels of the KL term; near t = 1 a small error of the helper becomes a large score


class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999):
        self.lr, self.b1, self.b2, self.n = lr, b1, b2, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grad, scale=1.0):
        self.n += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grad[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grad[k] ** 2
            m, v = self.m[k] / (1 - self.b1**self.n), self.v[k] / (1 - self.b2**self.n)
            params[k] = params[k] - scale * self.lr * m / (np.sqrt(v) + 1e-8)


def generate(g, z):
    """One network call: noise in, shape out."""
    return forward(g, z, 0.0)


def follow(g, z, move):
    """The slope of the weights that makes G(z) go along `move`: a regression to the point x + move."""
    x = generate(g, z)
    return loss_and_grad(g, z, 0.0, x + 0.5 * len(z) * move / len(z))[1]


def start(steps=3000, batch=512, seed=0, lr=2e-3):
    """The rough one-step copy of the teacher."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((20000, 2))
    x = euler(lambda y, t: mixture_velocity(y, t, toy.CENTERS, toy.SD), z, 100)
    g = init_params(rng)
    opt = Adam(g, lr)
    for k in range(steps):
        i = rng.integers(0, len(z), batch)
        opt.step(g, loss_and_grad(g, z[i], 0.0, x[i])[1], 0.5 * (1 + np.cos(np.pi * k / steps)))
    return g


def kl_move(x, helper, rng):
    """The direction for each sample that lowers KL(q_t || p_t), one random noise level for each sample."""
    t = rng.uniform(T_MIN, T_MAX, len(x))
    xt = t[:, None] * x + (1 - t[:, None]) * rng.standard_normal(x.shape)
    s_q = score_from_velocity(xt, t[:, None], forward(helper, xt, t))
    return t[:, None] * (toy.teacher_score(xt, t) - s_q)


def tune(g, reward_weight, kl_weight, steps=2000, helper_steps=5, batch=512, lr=5e-4, helper_lr=1e-3, seed=1, watch=None):
    """Maximizes reward_weight E[r] - kl_weight KL. Returns the new weights of the generator (the average of the last half)."""
    rng = np.random.default_rng(seed)
    g = {k: v.copy() for k, v in g.items()}
    opt = Adam(g, lr, b1=0.0)
    mean, count = {k: np.zeros_like(v) for k, v in g.items()}, 0
    if kl_weight:
        helper = init_params(rng)
        h_opt = Adam(helper, 2e-3)
        first = generate(g, rng.standard_normal((20000, 2)))
        for _ in range(1500):  # the helper starts with the shapes of the untuned generator
            h_opt.step(helper, loss_and_grad(helper, *cfm_batch(first, batch, rng))[1])
        h_opt = Adam(helper, helper_lr)
    for k in range(steps):
        z = rng.standard_normal((batch, 2))
        x = generate(g, z)
        move = reward_weight * toy.reward_slope(x)
        if kl_weight:
            for _ in range(helper_steps):
                own = generate(g, rng.standard_normal((batch, 2)))
                h_opt.step(helper, loss_and_grad(helper, *cfm_batch(own, batch, rng))[1])
            move = move + kl_weight * kl_move(x, helper, rng)
        opt.step(g, follow(g, z, move), 0.5 * (1 + np.cos(np.pi * k / steps)))
        if k >= steps // 2:
            count += 1
            for n in g:
                mean[n] += (g[n] - mean[n]) / count
        if watch and k % watch[0] == 0:
            watch[1](k, x)
    return mean
