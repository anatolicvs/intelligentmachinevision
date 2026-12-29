"""Tests of the deployment summary: Wilson interval, folder names, pooled rows of several runs."""
import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import deploy  # noqa: E402


def fake_run(root, name, successes, episodes, device="cuda", p95=1.0):
    d = os.path.join(root, name)
    os.makedirs(d)
    with open(os.path.join(d, "deploy.json"), "w") as f:
        json.dump({"successes": successes, "episodes": episodes, "success_rate": successes / episodes,
                   "seeds": [100000, 100000 + episodes - 1], "control_rate_hz": 20.0, "mean_length": 300.0,
                   "device": device, "device_name": "x", "torch_threads": 1,
                   "latency_per_step_ms": {"p50": p95 / 2, "p95": p95, "max": p95, "n": 10},
                   "latency_per_inference_ms": {"p50": p95 / 2, "p95": p95, "max": p95, "n": 2}}, f)
    return d


class TestDeploySummary(unittest.TestCase):
    def test_wilson(self):
        lo, hi = deploy.wilson(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.2775, places=4)        # 1.96^2 / (10 + 1.96^2)
        lo, hi = deploy.wilson(50, 100)
        self.assertAlmostEqual(lo + hi, 1.0, places=9)      # symmetric at p = 0.5
        self.assertTrue(math.isnan(deploy.wilson(0, 0)[0]))

    def test_names(self):
        name = "/x/cube-double_offline_a300_k100000_sd2_20261211_1200/"
        self.assertEqual(deploy.method_of(name), ("cube-double", "offline_a300_k100000"))
        self.assertEqual(deploy.run_seed(name), 2)

    def test_pooled_rows(self):
        root = tempfile.mkdtemp()
        fresh, gpu, cpu = (os.path.join(root, k) for k in ("fresh", "gpu", "cpu"))
        fake_run(fresh, "antsoccer_yours_full_sd2_t", 30, 50)
        fake_run(fresh, "antsoccer_yours_full_sd3_t", 20, 50)
        fake_run(fresh, "antsoccer_qsm_i10_a1_sd2_t", 5, 50)
        fake_run(gpu, "antsoccer_yours_full_sd2_t", 1, 3, "cuda", p95=2.5)
        fake_run(cpu, "antsoccer_yours_full_sd2_t", 1, 3, "cpu", p95=4.0)
        rows = {r["agent"]: r for r in deploy.summarize(fresh, [gpu, cpu], os.path.join(root, "rows.json"), None)}
        own = rows["yours_full"]
        self.assertEqual((own["runs"], own["episodes"], own["successes"]), (2, 100, 50))
        self.assertAlmostEqual(own["success_rate"], 0.5)
        self.assertAlmostEqual(own["success_std_over_runs"], 0.1)
        self.assertEqual(own["latency_gpu"]["per_inference_ms"]["p95"], 2.5)
        self.assertEqual(own["latency_cpu"]["per_inference_ms"]["p95"], 4.0)
        self.assertNotIn("latency_gpu", rows["qsm_i10_a1"])
        with open(os.path.join(root, "rows.json")) as f:
            self.assertEqual(len(json.load(f)), 2)


if __name__ == "__main__":
    unittest.main()
