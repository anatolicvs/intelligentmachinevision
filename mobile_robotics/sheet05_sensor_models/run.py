"""Sheet 05: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/sheet05_sensor_models/run.py                     # our solution
  pixi run --frozen -e pora python mobile_robotics/sheet05_sensor_models/run.py --target exercise   # your exercise.py
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from mobile_robotics import course  # noqa: E402

import numpy as np  # noqa: E402
from scipy import special, stats  # noqa: E402

X2 = np.array([1.0, 2.0, 0.5])  # Ex 2 check: robot pose (ours)
L2 = np.array([4.0, 6.0])  # Ex 2 check: landmark; range 5 m, bearing atan2(4, 3) - 0.5 = 0.427 rad
CASES = [(0.2, 0.1), (0.5, 1.0), (0.5, 2.0)]  # (sigma_r [m], sigma_b [rad]) of the Ex 2 checks (ours)


def ex1(m, h) -> tuple[dict, tuple]:
    uni, home = float(m.likelihood(m.UNIVERSITY)), float(m.likelihood(m.HOME))
    factors = {}
    for name, place in [("university", m.UNIVERSITY), ("home", m.HOME)]:
        e = np.linalg.norm(m.TOWERS - place, axis=1)
        factors[name] = {"expected_distances": e.tolist(),
                         "per_tower": [float(h.normal_pdf(d - ei, v)) for d, ei, v in zip(m.DISTANCES, e, m.VARIANCES)]}
    prior = np.array([m.PRIOR_HOME, m.PRIOR_UNIVERSITY])
    post = m.posterior([home, uni], prior)
    flat = m.posterior([home, uni], [0.5, 0.5])
    xs, ys = np.arange(0.0, 18.0001, 0.05), np.arange(-2.0, 14.0001, 0.05)
    Z = m.likelihood_grid(xs, ys)
    j, i = np.unravel_index(np.argmax(Z), Z.shape)
    inter = h.circle_intersections(m.TOWERS[0], m.DISTANCES[0], m.TOWERS[1], m.DISTANCES[1])
    big = {}
    for half in (25.0, 40.0):  # two boxes around the towers: the integral over m must not depend on the box
        g = np.arange(-half + 8.5, half + 8.5 + 1e-9, 0.05)
        big[f"box_half_width_{half:g}_m"] = h.integrate_2d(m.likelihood, g, g - 3.0)
    dz = 0.1
    grid = np.arange(-6.0, 16.0 + 1e-9, dz)
    over_z = {}
    for name, place in [("university", m.UNIVERSITY), ("home", m.HOME)]:
        total = sum(float(m.likelihood(place, d=np.array([a, b]))) for a in grid for b in grid)
        over_z[name] = total * dz * dz
    res = {"likelihood_university": uni, "likelihood_home": home, "ratio_university_to_home": uni / home,
           "factors": factors, "p_z_with_prior": float(home * prior[0] + uni * prior[1]),
           "posterior_home": float(post[0]), "posterior_university": float(post[1]),
           "posterior_home_flat_prior": float(flat[0]), "posterior_university_flat_prior": float(flat[1]),
           "grid_max": float(Z[j, i]), "grid_argmax": [float(xs[i]), float(ys[j])],
           "exact_max": float(1.0 / (2.0 * math.pi * math.sqrt(m.VARIANCES.prod()))),
           "circle_intersections": inter.tolist(),
           "likelihood_at_intersections": [float(m.likelihood(p)) for p in inter],
           "integral_over_places_m": big, "integral_over_readings_z": over_z,
           "likelihood_at_towers": [float(m.likelihood(t)) for t in m.TOWERS]}
    marks = {"university m0": (m.UNIVERSITY, uni), "home m1": (m.HOME, home),
             "tower x0": (m.TOWERS[0], float(m.likelihood(m.TOWERS[0]))),
             "tower x1": (m.TOWERS[1], float(m.likelihood(m.TOWERS[1])))}
    return res, (xs, ys, Z, marks)


def ex2(m, h, n: int) -> tuple[dict, list]:
    r_hat, b_hat = (float(v) for v in m.expected_measurement(X2, L2))
    out, panels = {"pose": X2.tolist(), "landmark": L2.tolist(), "r_hat": r_hat, "b_hat": b_hat, "cases": []}, []
    for k, (s_r, s_b) in enumerate(CASES):
        var_r, var_b = s_r * s_r, s_b * s_b
        zr = np.linspace(0.0, r_hat + 12 * s_r, 1201)
        zb = np.linspace(-math.pi, math.pi, 2001)[:-1]
        R, B = np.meshgrid(zr, zb)
        Z = np.stack([R, B], axis=-1)
        p = m.range_bearing_likelihood(Z, X2, L2, var_r, var_b)
        integral = float(np.trapezoid(p.sum(axis=0) * (zb[1] - zb[0]), zr))
        wrapped = h.normal_pdf(R - r_hat, var_r) * h.wrapped_normal_pdf(h.wrap(B - b_hat), var_b)
        integral_wrapped = float(np.trapezoid(wrapped.sum(axis=0) * (zb[1] - zb[0]), zr))
        predicted = float(special.erf(math.pi / (math.sqrt(2.0) * s_b)) * stats.norm.cdf(r_hat / s_r))
        z = h.sample_range_bearing(np.random.default_rng(100 + k), X2, L2, var_r, var_b, n)
        logp = np.log(m.range_bearing_likelihood(z, X2, L2, var_r, var_b))
        e_b = h.wrap(z[:, 1] - b_hat)
        pit_r = stats.norm.cdf((z[:, 0] - r_hat) / s_r)
        pit_b = stats.norm.cdf(e_b / s_b)
        out["cases"].append({
            "sigma_r": s_r, "sigma_b": s_b, "integral_over_z": integral, "predicted_integral": predicted,
            "integral_wrapped_normal": integral_wrapped,
            "mean_log_p_samples": float(logp.mean()), "mean_log_p_se": float(logp.std(ddof=1) / math.sqrt(n)),
            "mean_log_p_exact_gaussian": float(-math.log(2.0 * math.pi * s_r * s_b) - 1.0),
            "ks_p_range": float(stats.kstest(pit_r, "uniform").pvalue),
            "ks_p_bearing": float(stats.kstest(pit_b, "uniform").pvalue)})
        if k in (0, 2):
            panels.append({"z_r": z[:, 0], "r_hat": r_hat, "var_r": var_r, "e_b": e_b, "var_b": var_b})
    # The wrap trap: the landmark straight behind the robot. The reading -pi + 0.01 is 0.02 rad from pi - 0.01.
    x_back, l_back = np.array([0.0, 0.0, 0.0]), np.array([-3.0, 0.0])
    z_back = np.array([3.0, -math.pi + 0.01])
    naive = float(h.normal_pdf(0.0, 0.04) * h.normal_pdf(z_back[1] - math.pi, 0.01))
    out["wrap_trap"] = {"reading": z_back.tolist(), "b_hat": float(m.expected_measurement(x_back, l_back)[1]),
                        "ours": float(m.range_bearing_likelihood(z_back, x_back, l_back, 0.04, 0.01)),
                        "without_wrap": naive}
    return out, panels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--target", choices=course.TARGETS, default=None, help="default: MR_TARGET or solution")
    parser.add_argument("--n", type=int, default=200_000, help="sampled readings per case of Ex 2")
    args = parser.parse_args()
    m = course.load(HERE, args.target)
    h = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE)
    suffix = "" if course.target_name(args.target) == "solution" else "_exercise"

    r1, (xs, ys, Z, marks) = ex1(m, h)
    h.plot_likelihood(xs, ys, Z, marks, m.TOWERS, m.DISTANCES, out / f"sheet05_likelihood{suffix}.png")
    r2, panels = ex2(m, h, args.n)
    h.plot_range_bearing(panels, out / f"sheet05_range_bearing{suffix}.png")
    results = {"target": course.target_name(args.target), "ex1": r1, "ex2": r2}
    (out / f"results{suffix}.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"Ex 1a: p(z | university) = {r1['likelihood_university']:.5f}, p(z | home) = {r1['likelihood_home']:.5f}")
    print(f"Ex 1b: integral over m = {r1['integral_over_places_m']}, over z = {r1['integral_over_readings_z']}")
    print(f"Ex 1c: p(home | z) = {r1['posterior_home']:.4f}, p(university | z) = {r1['posterior_university']:.4f}")
    for c in r2["cases"]:
        print(f"Ex 2: sigma ({c['sigma_r']}, {c['sigma_b']}): integral {c['integral_over_z']:.6f} "
              f"(predicted {c['predicted_integral']:.6f}, wrapped {c['integral_wrapped_normal']:.6f}); "
              f"mean log p {c['mean_log_p_samples']:.4f} (Gaussian {c['mean_log_p_exact_gaussian']:.4f})")
    print(f"Files in {out.relative_to(HERE.parents[1])}/")


if __name__ == "__main__":
    main()
