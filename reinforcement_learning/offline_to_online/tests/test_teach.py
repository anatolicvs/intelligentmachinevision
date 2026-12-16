"""The helpers of the presentation notebook (teach.py) against direct computations."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import teach  # noqa: E402


class TestTeach(unittest.TestCase):
    def test_bc_weight_moves_the_action_from_the_false_bump_to_the_data(self):
        a0 = teach.bc_regularized_action(0.0)
        self.assertAlmostEqual(a0, teach.A[np.argmax(teach.learned_q(teach.A))])
        self.assertGreater(a0, 0.7)  # alpha = 0: the actor goes to the extrapolation bump
        self.assertLess(abs(teach.bc_regularized_action(10.0) - 0.2), 0.05)  # large alpha: the dataset action

    def test_offline_share(self):
        self.assertEqual(teach.offline_share_retained(1000, 0), 1.0)
        self.assertAlmostEqual(teach.offline_share_retained(1000, 1000), 0.5)
        np.testing.assert_allclose(teach.offline_share_symmetric(0.5, [0, 10, 10 ** 5]), 0.5)
        np.testing.assert_array_equal(teach.updates_done([0, 5, 10, 30], wsrl_steps=10, utd=2), [0, 0, 0, 40])

    def test_expectile_against_a_dense_search(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=200)
        for tau in (0.5, 0.7, 0.9, 0.99):
            grid = np.linspace(x.min(), x.max(), 20001)
            loss = [np.mean(np.abs(tau - (x < v)) * (x - v) ** 2) for v in grid]
            self.assertAlmostEqual(teach.expectile(x, tau), grid[int(np.argmin(loss))], places=3)
        self.assertAlmostEqual(teach.expectile(x, 0.5), x.mean(), places=6)

    def test_best_of_n_against_monte_carlo(self):
        p = np.array([0.5, 0.3, 0.2, 0.0])
        q = np.array([0.0, 2.0, 1.0, 9.0])  # the last action has the highest Q but no data
        exact = teach.best_of_n_pmf(p, q, 3)
        rng = np.random.default_rng(1)
        draws = rng.choice(4, size=(200_000, 3), p=p)
        best = draws[np.arange(len(draws)), np.argmax(q[draws], axis=1)]
        mc = np.bincount(best, minlength=4) / len(best)
        np.testing.assert_allclose(exact, mc, atol=0.005)
        self.assertEqual(exact[3], 0.0)
        np.testing.assert_allclose(teach.best_of_n_pmf(p, q, 1), p)
        self.assertGreater(teach.best_of_n_pmf(p, q, 200)[1], 0.999)

    def test_flow_map_pushes_the_gaussian_to_the_behavior(self):
        rng = np.random.default_rng(2)
        a = teach.flow_map(rng.normal(size=50_000))
        hist, edges = np.histogram(a, bins=40, range=(-1, 1), density=True)
        centers = 0.5 * (edges[1:] + edges[:-1])
        np.testing.assert_allclose(hist, teach.behavior_pdf(centers), atol=0.25)
        r = teach.dsrl_reachable(0.5)
        self.assertTrue(np.all(np.diff(r) >= 0))
        self.assertLess(r.max() - r.min(), np.ptp(teach.dsrl_reachable(2.0)))

    def test_boltzmann_score_is_eta_dq(self):
        q = teach.true_q(teach.A)
        pi = teach.boltzmann(q, 5.0)
        score = np.gradient(np.log(pi), teach.A)
        np.testing.assert_allclose(score[5:-5], 5.0 * np.gradient(q, teach.A)[5:-5], atol=1e-6)
        self.assertAlmostEqual(np.trapezoid(pi, teach.A), 1.0, places=6)

    def test_chunks(self):
        self.assertEqual(teach.backups_to_propagate(500, 1), 500)
        self.assertEqual(teach.backups_to_propagate(500, 5), 100)
        self.assertAlmostEqual(teach.chunk_reward([-1, -1, 0, -1], [0, 0, 1, 0], 0.9), -1 - 0.9)


if __name__ == "__main__":
    unittest.main()
