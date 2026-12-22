"""Tests of experiments/r2s_report.py against independent computations (ours)."""
import json
import math

import numpy as np

from real2sim2real.experiments import r2s_report as R
from real2sim2real.policy.rollout import wilson as rollout_wilson


def test_wilson_matches_the_rollout_interval():
    for k, n in [(0, 100), (18, 100), (186, 200), (400, 400)]:
        assert np.allclose(R.wilson(k, n), rollout_wilson(k, n), atol=1e-12)


def test_t_quantiles_match_a_numeric_integral():
    # Independent check: integrate the Student t density with the trapezoid rule and find the 97.5 % point.
    for df, q in R.T975.items():
        x = np.linspace(0.0, q, 200_001)
        c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
        pdf = c * (1 + x * x / df) ** (-(df + 1) / 2)
        assert abs(0.5 + np.trapezoid(pdf, x) - 0.975) < 1e-5


def test_t_interval_of_known_values():
    lo, hi = R.t_interval([0.05, 0.18, 0.29, 0.10])
    mean, sd = 0.155, float(np.std([0.05, 0.18, 0.29, 0.10], ddof=1))
    assert abs((lo + hi) / 2 - mean) < 1e-12 and abs((hi - lo) / 2 - 3.182446 * sd / 2) < 1e-12


def test_paired_bootstrap_holds_the_mean_and_shrinks_with_n():
    rng = np.random.default_rng(1)
    d = rng.normal(0.5, 1.0, 400)
    lo, hi = R.paired_bootstrap(d)
    assert lo < d.mean() < hi
    # Half width near 1.96 / sqrt(400) = 0.098 (no chance of a miss at this tolerance in practice: seed fixed).
    assert 0.07 < (hi - lo) / 2 < 0.13


def test_artifixer_table_pairs_frames(tmp_path):
    rows = lambda vals: [{"frame": f"f{i}", "psnr": v, "ssim": 0.5, "lpips": 0.3} for i, v in enumerate(vals)]
    block = lambda vals: {"n": len(vals), "rows": rows(vals),
                          **{m: {"mean": float(np.mean([r[m] for r in rows(vals)]))} for m in ("psnr", "ssim", "lpips")}}
    d = {"methods": {"base_3dgut": block([20, 22, 24]),
                     "artifixer_14b_seed42": block([21, 23, 25]), "artifixer_14b_seed43": block([22, 24, 26])}}
    p = tmp_path / "artifixer_bench_toy.json"
    p.write_text(json.dumps(d))
    t = R.artifixer_table(p)
    r = t["methods"]["artifixer_14b"]
    assert r["seeds"] == [42, 43] and abs(r["psnr_minus_base"] - 1.5) < 1e-12
    assert r["psnr_minus_base_ci95"] == [1.5, 1.5]  # constant differences give a zero-width interval


def test_pi05_table_pools_seeds(tmp_path):
    for s, k in enumerate([5, 18, 29, 10]):
        (tmp_path / f"pi05_tidybot_main_seed{s}.json").write_text(json.dumps({"successes": k, "episodes": 100}))
    (tmp_path / "pi05_droid_tidybot_main.json").write_text(json.dumps({"successes": 0, "episodes": 100}))
    t = R.pi05_table(tmp_path)["tidybot_main"]
    assert t["pooled"] == [62, 400] and t["droid_zero_shot"] == [0, 100]
    assert np.allclose(t["pooled_wilson95"], rollout_wilson(62, 400))
