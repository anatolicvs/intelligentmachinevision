"""The NumPy code of memory.py against independent computations."""

import itertools

import numpy as np

from perception.rememsplat import memory as M


def test_need_of_the_four_cases():
    alpha = np.array([1.0, 1.0, 0.0, 1.0])
    error = np.array([0.02, 0.2, 0.0, 0.065])  # explained, wrong colour, empty, half way between the two limits
    np.testing.assert_allclose(M.need(alpha, error), [0.0, 1.0, 1.0, 0.5])


def test_untrained_score_keeps_a_floor_and_opens_on_need():
    s = M.selection_score(np.array([0.0, 0.1, 1.0]))
    np.testing.assert_allclose(s, [1 / (1 + np.e), 0.5, 1 / (1 + np.exp(-9))])


def test_first_and_second_chunk_budget():
    assert M.token_budget(np.ones(24 * 18 * 18)) == round(0.8 * 7776)
    assert M.token_budget(np.zeros(100)) == 16
    assert M.token_budget(np.ones(8)) == 8  # never more tokens than patches


def test_weighted_kmeans_finds_the_best_split_of_a_small_set():
    """All 2-cluster splits of 8 points on the unit circle, by brute force."""
    rng = np.random.default_rng(3)
    angle = np.r_[rng.normal(0.2, 0.1, 4), rng.normal(1.4, 0.1, 4)]
    x, w = np.c_[np.cos(angle), np.sin(angle)], rng.uniform(0.1, 1, 8)
    best = max((np.linalg.norm((x * w[:, None])[s].sum(0)) + np.linalg.norm((x * w[:, None])[~s].sum(0)), tuple(s))
               for s in (np.array(b, bool) for b in itertools.product([0, 1], repeat=8)) if s.any() and not s.all())
    _, assign = M.weighted_kmeans(x, w, np.array([0, 7]))
    got = sum(np.linalg.norm((x * w[:, None])[assign == k].sum(0)) for k in (0, 1))
    np.testing.assert_allclose(got, best[0])


def test_a_patch_without_weight_does_not_move_the_centre():
    x = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    centre, _ = M.weighted_kmeans(x, np.array([1.0, 1.0, 0.0]), np.array([0]))
    unit = x[:2] / np.linalg.norm(x[:2], axis=1, keepdims=True)
    np.testing.assert_allclose(centre[0], unit.sum(0) / np.linalg.norm(unit.sum(0)))


def test_cluster_tokens_weighted_mean_and_cut():
    tokens, weight = np.array([[1.0], [3.0], [10.0]]), np.array([0.5, 1.0, 0.04])
    mean, gate = M.cluster_tokens(tokens, weight, np.array([0, 0, 1]), 2)
    np.testing.assert_allclose(mean, [[3.5 / 1.5]])  # the second cluster has the gate 0.04 and disappears
    np.testing.assert_allclose(gate, [1.25 / 1.5])


def test_views_that_see_and_retrieval_order():
    T = np.stack([np.eye(4)] * 3)
    T[1, :3, :3] = np.diag([-1.0, 1.0, -1.0])  # looks backwards
    T[2, 0, 3] = 5.0  # stands five metres to the right
    K = np.array([[100.0, 0, 50], [0, 100, 50], [0, 0, 1]])
    points = np.array([[0.0, 0, 2], [5, 0, 2], [0, 0, -2], [0, 9, 1], [2.5, 0, 6]])
    count = M.views_that_see(points, T, K, 100)
    assert count.tolist() == [1, 1, 1, 0, 2]
    got = M.retrieve(count, np.random.default_rng(0), 3)
    assert got[0] == 4 and len(got) == 3 and 3 not in got
    assert len(M.retrieve(count, np.random.default_rng(0))) == 4  # a token that no view sees never returns


def test_patch_mean():
    x = np.arange(2 * 28 * 28, dtype=float).reshape(2, 28, 28)
    np.testing.assert_allclose(M.patch_mean(x)[1, 1, 0], x[1, 14:28, 0:14].mean())
