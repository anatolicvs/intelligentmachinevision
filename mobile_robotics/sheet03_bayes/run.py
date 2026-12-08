"""Sheet 03: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/sheet03_bayes/run.py                     # our solution
  pixi run --frozen -e pora python mobile_robotics/sheet03_bayes/run.py --target exercise   # your exercise.py
The Monte Carlo study draws 10 seeds x 1,000,000 cases for each of 5 posteriors (about 10 s).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mobile_robotics import course  # noqa: E402


def interval(values) -> dict:
    """Mean over the seeds, the spread, and a 95 % interval of the mean (normal approximation)."""
    v = np.asarray(values, dtype=float)
    half = 1.96 * v.std(ddof=1) / math.sqrt(len(v))
    return {"mean": float(v.mean()), "std_over_seeds": float(v.std(ddof=1)), "min": float(v.min()),
            "max": float(v.max()), "ci95": [float(v.mean() - half), float(v.mean() + half)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", choices=course.TARGETS, default=None, help="default: MR_TARGET or solution")
    parser.add_argument("--draws", type=int, default=None, help="draws for each seed (default helpers.MC_DRAWS)")
    args = parser.parse_args()
    m = course.load(HERE, args.target)
    H = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE)
    suffix = "" if course.target_name(args.target) == "solution" else "_exercise"
    n = args.draws or H.MC_DRAWS

    blue = [(H.RELIABILITY, "blue")]
    blue_green = [(H.RELIABILITY, "blue"), (H.RELIABILITY_2, "green")]
    cases = {  # name: (exact value, Monte Carlo function of one seed)
        "1a": (m.taxi_posterior(H.PRIOR_BLUE_A, blue), lambda s: m.monte_carlo_taxi(H.PRIOR_BLUE_A, blue, n, s)),
        "1b": (m.taxi_posterior(H.PRIOR_BLUE_B, blue), lambda s: m.monte_carlo_taxi(H.PRIOR_BLUE_B, blue, n, s)),
        "1c": (m.taxi_posterior(H.PRIOR_BLUE_B, blue_green),
               lambda s: m.monte_carlo_taxi(H.PRIOR_BLUE_B, blue_green, n, s)),
        "2a_q0.5": (float(m.vacuum_posterior_dirty(0.5)), lambda s: m.monte_carlo_vacuum(0.5, n, s)),
        "2a_q0": (float(m.vacuum_posterior_dirty(0.0)), lambda s: m.monte_carlo_vacuum(0.0, n, s)),
        "2b_q1": (float(m.vacuum_posterior_dirty(1.0)), lambda s: m.monte_carlo_vacuum(1.0, n, s)),
    }
    results = {"target": course.target_name(args.target), "draws_per_seed": n, "seeds": list(H.MC_SEEDS),
               "posteriors": {}}
    for name, (exact, draw) in cases.items():
        runs = [draw(s) for s in H.MC_SEEDS]
        est = [r[0] for r in runs]
        matched = float(np.mean([r[1] for r in runs]))
        row = {"exact": exact, "official": H.OFFICIAL[name], "monte_carlo": interval(est),
               "cases_kept_per_seed": matched,
               "standard_error_per_seed": H.standard_error(exact, int(matched)) if matched else None}
        lo, hi = row["monte_carlo"]["ci95"]
        row["exact_inside_ci95"] = bool(lo <= exact <= hi) or bool(np.isclose(lo, hi) and np.isclose(lo, exact))
        results["posteriors"][name] = row

    freq = {f"prior {p:g} (Ex 1{k})": {key: round(val, 6) for key, val in m.natural_frequencies(p, H.RELIABILITY,
                                                                                            1000).items()}
            for k, p in (("a", H.PRIOR_BLUE_A), ("b", H.PRIOR_BLUE_B))}
    results["natural_frequencies_of_1000"] = freq
    H.plot_natural_frequencies({k: {kk: int(round(vv)) for kk, vv in v.items()} for k, v in freq.items()},
                               out / f"sheet03_natural_frequencies{suffix}.png")

    priors = np.linspace(0.001, 0.999, 999)
    curves = {f"witness right in {r:.0%} of cases": ([m.taxi_posterior(p, [(r, "blue")]) for p in priors], c)
              for r, c in ((0.9, "tab:purple"), (H.RELIABILITY, "tab:blue"), (0.6, "tab:cyan"))}
    marks = {"(a)": (H.PRIOR_BLUE_A, results["posteriors"]["1a"]["exact"]),
             "(b), (c)": (H.PRIOR_BLUE_B, results["posteriors"]["1b"]["exact"])}
    H.plot_base_rate(priors, curves, marks, out / f"sheet03_base_rate{suffix}.png")
    results["base_rate"] = {"break_even_prior": 1.0 - H.RELIABILITY,
                            "posterior_at_break_even": m.taxi_posterior(1.0 - H.RELIABILITY, blue),
                            "posterior_at_prior_0.5": m.taxi_posterior(0.5, blue),
                            "posterior_at_prior_0.01": m.taxi_posterior(0.01, blue)}

    q = np.linspace(0.0, 1.0, 201)
    post = np.asarray(m.vacuum_posterior_dirty(q))
    mc_points = {f"q = {qq:g}": (qq, results["posteriors"][key]["monte_carlo"]["mean"],
                                 results["posteriors"][key]["monte_carlo"]["min"],
                                 results["posteriors"][key]["monte_carlo"]["max"])
                 for qq, key in ((0.0, "2a_q0"), (0.5, "2a_q0.5"), (1.0, "2b_q1"))}
    H.plot_vacuum(q, post, mc_points, out / f"sheet03_vacuum{suffix}.png")
    results["vacuum_curve"] = {"min": float(post.min()), "argmin_q": float(q[post.argmin()]),
                               "max": float(post.max()), "argmax_q": float(q[post.argmax()]),
                               "decreasing": bool((np.diff(post) < 0).all()),
                               "prediction_dirty_q0.5": (1 - H.P_CLEANED) * 0.5,
                               "trap_no_prediction_step_q0.5": float(m.bayes_rule([0.5, 0.5],
                                                                                  [H.P_ZC_DIRTY, H.P_ZC_CLEAN])[0])}

    p2 = m.repeated_measurements(H.PITFALL_PRIOR_X1, H.PITFALL_P_Z_X1, H.PITFALL_P_Z_X2, 50)
    H.plot_repeated(p2, out / f"sheet03_repeated_measurements{suffix}.png")
    results["deck05_p24"] = {"first_n_with_p_x2_above_half": int(np.argmax(p2 > 0.5)),
                             "p_x2_after_18": float(p2[18]), "p_x2_after_19": float(p2[19]),
                             "crossing_formula_log99_over_log_9_7": math.log(99) / math.log(9 / 7)}

    (out / f"results{suffix}.json").write_text(json.dumps(results, indent=1) + "\n")
    for name, row in results["posteriors"].items():
        mc = row["monte_carlo"]
        print(f"{name:8s} exact {row['exact']:.6f}  official {row['official']:.4f}  Monte Carlo {mc['mean']:.6f} "
              f"(95 % CI {mc['ci95'][0]:.6f} to {mc['ci95'][1]:.6f}, exact inside: {row['exact_inside_ci95']})")
    print(f"deck 05 p24: x2 wins after {results['deck05_p24']['first_n_with_p_x2_above_half']} integrations. "
          f"Files in {out.relative_to(HERE.parents[1])}/")


if __name__ == "__main__":
    main()
