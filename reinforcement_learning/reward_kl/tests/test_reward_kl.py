"""Each formula against an independent computation; the training against the statements of the lesson."""

import numpy as np

from fundamentals.flow_matching.fields import mixture_log_density
from fundamentals.flow_matching.train import forward, init_params
from reinforcement_learning.reward_kl import discrete as D
from reinforcement_learning.reward_kl import generator as G
from reinforcement_learning.reward_kl import toy


def test_reward_slope_and_teacher_score_match_finite_differences():
    rng = np.random.default_rng(0)
    x, h = rng.normal(0, 2, (40, 2)), 1e-5
    for t in (0.3, 0.8):
        for i in range(2):
            d = np.zeros(2)
            d[i] = h
            r = (toy.reward(x + d) - toy.reward(x - d)) / (2 * h)
            s = (mixture_log_density(x + d, t, toy.CENTERS, toy.SD) - mixture_log_density(x - d, t, toy.CENTERS, toy.SD)) / (2 * h)
            np.testing.assert_allclose(toy.reward_slope(x)[:, i], r, atol=1e-4)
            np.testing.assert_allclose(toy.teacher_score(x, np.full(40, t))[:, i], s, atol=1e-4)


def test_best_answer_is_p_times_exp_reward_on_a_grid():
    g = np.linspace(-4, 4, 801)
    x = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    for beta in (0.3, 1.0, 10.0):
        q = np.exp(mixture_log_density(x, 1.0, toy.CENTERS, toy.SD) + toy.reward(x) / beta)
        q /= q.sum()
        w, means, sd_a, _ = toy.best(beta)
        np.testing.assert_allclose((q[:, None] * x).sum(0), w @ means, atol=1e-6)
        var = (q * x[:, 0] ** 2).sum() - (q * x[:, 0]).sum() ** 2
        np.testing.assert_allclose(var, w @ (means[:, 0] ** 2 + sd_a**2) - (w @ means[:, 0]) ** 2, atol=1e-6)


def test_no_other_answer_beats_the_exact_one():
    rng, log_p, r = np.random.default_rng(1), np.log(np.full(8, 1 / 8)), toy.reward(toy.CENTERS)
    for beta in (0.3, 3.0):
        q = D.best(log_p, r, beta)
        top = q @ r - beta * D.kl(q, log_p)
        for _ in range(200):
            other = rng.dirichlet(np.ones(8)) if rng.random() < 0.5 else D.softmax(np.log(np.maximum(q, 1e-30)) + 0.1 * rng.standard_normal(8))
            assert other @ r - beta * D.kl(other, log_p) <= top + 1e-12


def test_follow_gives_the_slope_of_the_weights():
    """follow(g, z, move) must be minus the slope of mean(G(z) . move) for a fixed move."""
    rng = np.random.default_rng(2)
    g, z, move = init_params(rng, hidden=16), rng.standard_normal((30, 2)), rng.standard_normal((30, 2))
    grad, h = G.follow(g, z, move), 1e-6
    for key, at in (("w1", (0, 3)), ("w2", (5, 7)), ("w3", (2, 1)), ("b2", (4,))):
        up, down = {k: v.copy() for k, v in g.items()}, {k: v.copy() for k, v in g.items()}
        up[key][at] += h
        down[key][at] -= h
        slope = ((forward(up, z, 0.0) - forward(down, z, 0.0)) * move).sum(1).mean() / (2 * h)
        np.testing.assert_allclose(grad[key][at], -slope, atol=1e-7)


def test_policy_gradient_reaches_the_exact_answer_and_collapses_without_kl():
    log_p, r = np.log(np.full(8, 1 / 8)), toy.reward(toy.CENTERS)
    np.testing.assert_allclose(D.policy_gradient(log_p, r, 1.0), D.best(log_p, r, 1.0), atol=0.01)
    assert D.policy_gradient(log_p, r, 0.0).max() > 0.98


def test_reward_alone_breaks_shapes_that_the_reward_cannot_see():
    g = G.start(steps=600)
    z = np.random.default_rng(3).standard_normal((4000, 2))
    before = toy.measure(G.generate(g, z))
    after = toy.measure(G.generate(G.tune(g, 1.0, 0.0, steps=600), z))
    assert after["picture_error"] < 0.1 * before["picture_error"]
    assert after["broken_shapes"] > 0.9
