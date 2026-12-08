"""All measurements of the lesson: calibration, transfer, cousins and the quality example.

Run from the repository root:

  pixi run --frozen -e pora python -m integrations.real2worlds2real.experiments            # about 4 minutes
  pixi run --frozen -e pora python -m integrations.real2worlds2real.experiments --quick    # about 30 seconds

The full run writes `results/lesson.json` and the figures in `figures/`. A quick run writes to a temporary folder.

E1  Calibration: three motions, hidden parameters, four ways to get the parameter (paper Table 3, in small).
E2  Transfer: plan a shove in each twin, do it in the real world (paper Table 1(a), in small).
E3  Cousins: a fixed number of demonstrations, shared between 1 to 1000 worlds (paper Fig. 4(b), in small).
E4  Quality: the completeness-aware measure against the mean over the matched objects (paper Table 2 rule).
"""

from __future__ import annotations

import os

# One math thread for each process: the matrices are small, and the worker processes share the cores.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402

from integrations.real2worlds2real import calibration, cousins, shove, world_quality, worlds  # noqa: E402

HERE = Path(__file__).resolve().parent
# One fixed color for each way to get the parameter (Okabe-Ito palette, safe for color-blind readers).
COLOR = {"default": "#999999", "prior": "#E69F00", "closed_form": "#0072B2", "twin_loop": "#D55E00"}
LABEL = {"default": "simulator default", "prior": "prior", "closed_form": "closed form", "twin_loop": "twin loop"}
INK2, GRID = "#666666", "#e7e7e7"
plt.rcParams.update({"axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
                     "lines.linewidth": 1.8, "savefig.dpi": 130})

DEFAULT = {
    "worlds": 10, "friction_range": [0.15, 0.60], "release_speed_range": [0.8, 1.4], "slide_seconds": 1.5,
    "track_noise_m": 0.001, "heldout_speed": 1.0,
    "hold_margin_deg": 3.0, "slide_margin_deg": [4.0, 8.0], "incline_seconds": 1.0,
    "heldout_extra_tilt_deg": 5.0, "heldout_incline_seconds": 0.6,
    "length_range": [0.30, 0.80], "image_scale_error": 0.15, "swing_angle": 0.3, "swing_seconds": 4.0,
    "angle_noise_deg": 0.5, "heldout_swing_angle": 0.8,
    "targets_m": [0.15, 0.225, 0.30, 0.375, 0.45],
    "demos": 1000, "cousin_counts": [1, 3, 10, 30, 100, 300, 1000], "cousin_seeds": 3,
    "test_worlds": 100, "test_episodes": 2, "policy_steps": 4000,
}
QUICK = {**DEFAULT, "worlds": 3, "demos": 120, "cousin_counts": [1, 10, 120], "cousin_seeds": 1,
         "test_worlds": 20, "test_episodes": 1, "policy_steps": 1500}


def median(values):
    return float(np.median(values))


# ------------------------------------------------------------------------------------------------------- E1

def calibrate_slides(cfg, rng):
    rows = []
    for _ in range(cfg["worlds"]):
        friction = float(rng.uniform(*cfg["friction_range"]))
        speed = float(rng.uniform(*cfg["release_speed_range"]))
        real = worlds.slide_model(worlds.real_slide(friction))
        t, x = worlds.rollout_slide(real, speed, cfg["slide_seconds"])
        seen = worlds.observe(x, cfg["track_noise_m"], rng)
        fit = calibration.twin_fit_slide(t, seen)
        estimate = {"default": calibration.MUJOCO_DEFAULT_FRICTION, "prior": calibration.FRICTION_PRIOR,
                    "closed_form": calibration.closed_form_slide(t, seen)["friction"],
                    "twin_loop": fit.values["friction"]}
        truth = worlds.stop_distance(real, cfg["heldout_speed"])
        rows.append({
            "friction": friction, "release_speed": speed, "estimate": estimate, "rollouts": fit.evaluations,
            "fit_rms_m": fit.loss, "history": fit.history, "t": t.tolist(), "seen": seen.tolist(),
            "parameter_error": {k: calibration.relative_error(v, friction) for k, v in estimate.items()},
            "prediction_error": {k: calibration.relative_error(
                calibration.predict_stop_distance(v, cfg["heldout_speed"]), truth) for k, v in estimate.items()},
        })
    return rows


def calibrate_inclines(cfg, rng):
    rows = []
    for _ in range(cfg["worlds"]):
        friction = float(rng.uniform(*cfg["friction_range"]))
        hold_tilt = float(np.arctan(friction) - np.radians(cfg["hold_margin_deg"]))
        slide_tilt = float(np.arctan(friction) + np.radians(rng.uniform(*cfg["slide_margin_deg"])))
        held = worlds.rollout_slide(worlds.slide_model(worlds.real_slide(friction, tilt=hold_tilt)), 0.0,
                                    cfg["incline_seconds"])[1][-1]
        real = worlds.slide_model(worlds.real_slide(friction, tilt=slide_tilt))
        t, x = worlds.rollout_slide(real, 0.0, cfg["incline_seconds"])
        seen = worlds.observe(x, cfg["track_noise_m"], rng)
        bounds = calibration.friction_bounds(hold_tilt, slide_tilt)
        fit = calibration.twin_fit_slide(t, seen, tilt=slide_tilt, release=False, friction_range=bounds)
        estimate = {"default": calibration.MUJOCO_DEFAULT_FRICTION, "prior": calibration.FRICTION_PRIOR,
                    "closed_form": calibration.closed_form_incline(t, seen, slide_tilt)["friction"],
                    "twin_loop": fit.values["friction"]}
        steep = slide_tilt + np.radians(cfg["heldout_extra_tilt_deg"])
        truth = worlds.rollout_slide(worlds.slide_model(worlds.real_slide(friction, tilt=steep)), 0.0,
                                     cfg["heldout_incline_seconds"])[1][-1]
        rows.append({
            "friction": friction, "hold_tilt_deg": float(np.degrees(hold_tilt)),
            "slide_tilt_deg": float(np.degrees(slide_tilt)), "moved_at_hold_tilt_m": float(held),
            "moved_at_slide_tilt_m": float(x[-1]), "bounds": list(bounds), "estimate": estimate,
            "rollouts": fit.evaluations,
            "parameter_error": {k: calibration.relative_error(v, friction) for k, v in estimate.items()},
            "prediction_error": {k: calibration.relative_error(calibration.predict_incline_distance(
                v, steep, cfg["heldout_incline_seconds"]), truth) for k, v in estimate.items()},
            "bound_violation": {k: calibration.violates_bounds(v, bounds) for k, v in estimate.items()},
        })
    return rows


def calibrate_pendulums(cfg, rng):
    rows = []
    for _ in range(cfg["worlds"]):
        length = float(rng.uniform(*cfg["length_range"]))
        prior = length * (1.0 + float(rng.uniform(-cfg["image_scale_error"], cfg["image_scale_error"])))
        real = worlds.pendulum_model(worlds.real_pendulum(length))
        t, angle = worlds.rollout_pendulum(real, cfg["swing_angle"], cfg["swing_seconds"])
        seen = worlds.observe(angle, np.radians(cfg["angle_noise_deg"]), rng)
        fit = calibration.twin_fit_pendulum(t, seen, prior, (0.7 * prior, 1.3 * prior))
        estimate = {"prior": prior, "closed_form": calibration.closed_form_pendulum(t, seen)["length"],
                    "twin_loop": fit.values["length"]}
        truth = calibration.measure_period(*worlds.rollout_pendulum(real, cfg["heldout_swing_angle"], 8.0))
        rows.append({
            "length": length, "estimate": estimate, "rollouts": fit.evaluations, "fit_rms_rad": fit.loss,
            "t": t.tolist(), "seen": seen.tolist(),
            "parameter_error": {k: calibration.relative_error(v, length) for k, v in estimate.items()},
            "prediction_error": {k: calibration.relative_error(
                calibration.predict_period(v, cfg["heldout_swing_angle"]), truth) for k, v in estimate.items()},
        })
    return rows


def side_checks(cfg, rng):
    """Three facts that the lesson states: the readback, the mass and the scale error."""
    model = worlds.slide_model(worlds.SlideSpec(friction=calibration.MUJOCO_DEFAULT_FRICTION))
    worlds.apply_friction(model, 0.2, geoms=("puck",))
    one_geom = worlds.effective_friction(model)
    worlds.apply_friction(model, 0.2)
    both_geoms = worlds.effective_friction(model)
    distances = {str(mass): worlds.stop_distance(worlds.slide_model(worlds.SlideSpec(friction=0.3, mass=mass)), 1.0)
                 for mass in (0.1, 0.2, 0.4)}
    real = worlds.slide_model(worlds.real_slide(0.3))
    t, x = worlds.rollout_slide(real, 1.0, cfg["slide_seconds"])
    exact = calibration.closed_form_slide(t, x)["friction"]
    scaled = calibration.closed_form_slide(t, 1.10 * x)["friction"]
    swing = worlds.rollout_pendulum(worlds.pendulum_model(worlds.real_pendulum(0.5)), cfg["swing_angle"],
                                    cfg["swing_seconds"])
    return {
        "readback": {"requested": 0.2, "set_on_puck_only": one_geom, "set_on_puck_and_table": both_geoms},
        "stop_distance_m_by_mass_kg": distances,
        "scale_error": {"track_scale": 1.10, "friction_no_error": exact, "friction_with_error": scaled,
                        "friction_ratio": scaled / exact,
                        "length_from_period_m": calibration.closed_form_pendulum(*swing)["length"],
                        "note": "The period is a time. A scale error of the image does not change it."},
    }


def summarize(rows, methods):
    out = {"parameter_error_median": {m: median([r["parameter_error"][m] for r in rows]) for m in methods},
           "parameter_error_max": {m: float(max(r["parameter_error"][m] for r in rows)) for m in methods},
           "prediction_error_median": {m: median([r["prediction_error"][m] for r in rows]) for m in methods},
           "twin_rollouts_mean": float(np.mean([r["rollouts"] for r in rows]))}
    if "bound_violation" in rows[0]:
        out["bound_violation_percent"] = {m: float(100 * np.mean([r["bound_violation"][m] for r in rows]))
                                          for m in methods}
    return out


# ------------------------------------------------------------------------------------------------------- E2

def transfer(cfg, slide_rows):
    out = {}
    for method in ("default", "prior", "closed_form", "twin_loop"):
        misses = []
        for row in slide_rows:
            real = worlds.slide_model(worlds.real_slide(row["friction"]))
            misses += [shove.program_error(row["estimate"][method], real, d) for d in cfg["targets_m"]]
        misses = np.array(misses)
        out[method] = {"shoves": int(len(misses)), "success_rate": shove.success_rate(misses),
                       "mean_abs_miss_m": float(np.abs(misses).mean()), "misses_m": misses.tolist()}
    return out


# ------------------------------------------------------------------------------------------------------- E3

def _cousin_run(job):
    cfg, count, seed = job
    rng = np.random.default_rng([seed, count])
    twin = worlds.SlideSpec(friction=float(np.mean(cfg["friction_range"])))
    specs = [twin] if count == 1 else cousins.make_cousins(twin, count, rng, cfg["friction_range"])
    observations, actions = shove.make_demos(specs, cfg["demos"], rng)
    policy = shove.fit_policy(observations, actions, steps=cfg["policy_steps"], seed=seed)
    unseen = [worlds.real_slide(s.friction, mass=s.mass) for s in
              cousins.make_cousins(twin, cfg["test_worlds"], np.random.default_rng(10_000 + seed),
                                   cfg["friction_range"])]
    misses = shove.evaluate(policy, unseen, cfg["test_episodes"], np.random.default_rng(20_000 + seed))
    return {"worlds": count, "seed": seed, "demos": int(len(actions)), "success_rate": shove.success_rate(misses),
            "mean_abs_miss_m": float(np.abs(misses).mean()),
            "train_rmse_m_s": float(np.sqrt(np.mean((policy.act(observations) - actions) ** 2)))}


def cousin_scaling(cfg, workers):
    jobs = [(cfg, count, seed) for count in cfg["cousin_counts"] for seed in range(cfg["cousin_seeds"])]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs = list(pool.map(_cousin_run, jobs))
    table = []
    for count in cfg["cousin_counts"]:
        rates = [r["success_rate"] for r in runs if r["worlds"] == count]
        misses = [r["mean_abs_miss_m"] for r in runs if r["worlds"] == count]
        table.append({"worlds": count, "demos_per_world": cfg["demos"] / count,
                      "success_rate_mean": float(np.mean(rates)), "success_rate_min": float(min(rates)),
                      "success_rate_max": float(max(rates)), "mean_abs_miss_m": float(np.mean(misses))})
    return {"runs": runs, "table": table}


# ------------------------------------------------------------------------------------------------------- E4

def quality_example():
    """Three reconstructions of a scene with five objects. The numbers are an example, not a measurement."""
    cases = {"all five objects, each 2 cm off": {"errors_m": [0.02] * 5, "false": 0},
             "two objects, each 2 mm off, three missed": {"errors_m": [0.002] * 2, "false": 0},
             "all five objects 2 cm off, three invented": {"errors_m": [0.02] * 5, "false": 3}}
    out = {}
    for name, case in cases.items():
        q = [world_quality.position_quality(e) for e in case["errors_m"]]
        out[name] = {"mean_over_matched": float(np.mean(q)),
                     "completeness_quality": world_quality.completeness_quality(q, 5, case["false"]),
                     "object_f1": world_quality.object_f1(len(q), 5, case["false"])}
    return out


# -------------------------------------------------------------------------------------------------- figures

def figure_tracks(result, out):
    slide, swing = result["slide"]["rows"][0], result["pendulum"]["rows"][0]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    t, seen = np.array(slide["t"]), np.array(slide["seen"])
    axes[0].plot(t, 100 * (seen - seen[0]), ".", color="#191919", ms=4, label="observed track")
    for method in ("default", "prior", "twin_loop"):
        model = worlds.slide_model(worlds.SlideSpec(friction=slide["estimate"][method]))
        speed = slide["release_speed"]
        axes[0].plot(*_cm(worlds.rollout_slide(model, speed, t[-1])), color=COLOR[method],
                     label=f"twin, {LABEL[method]}: friction {slide['estimate'][method]:.2f}")
    axes[0].set(xlabel="time (s)", ylabel="distance (cm)",
                title=f"Slide: the hidden friction is {slide['friction']:.2f}")
    axes[0].legend(fontsize=7.5)
    t, seen = np.array(swing["t"]), np.array(swing["seen"])
    axes[1].plot(t, np.degrees(seen), ".", color="#191919", ms=3, label="observed angle")
    for method in ("closed_form", "twin_loop"):
        model = worlds.pendulum_model(worlds.PendulumSpec(length=swing["estimate"][method]))
        tt, angle = worlds.rollout_pendulum(model, float(np.mean(seen[:2])), t[-1])
        axes[1].plot(tt, np.degrees(angle), color=COLOR[method],
                     label=f"twin, {LABEL[method]}: length {swing['estimate'][method]:.3f} m")
    axes[1].set(xlabel="time (s)", ylabel="angle (degrees)",
                title=f"Pendulum: the hidden length is {swing['length']:.3f} m")
    axes[1].set_ylim(top=1.75 * np.degrees(np.abs(seen).max()))
    axes[1].legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "calibration_tracks.png")
    plt.close(fig)


def _cm(track):
    return track[0], 100 * track[1]


def figure_errors(result, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4))
    motions = ["slide", "incline", "pendulum"]
    for ax, key, title in ((axes[0], "parameter_error_median", "Parameter error (median, %)"),
                           (axes[1], "prediction_error_median", "Error on a new trial (median, %)")):
        for i, method in enumerate(("default", "prior", "closed_form", "twin_loop")):
            values = [result[m]["summary"][key].get(method, np.nan) for m in motions]
            ax.bar(np.arange(3) + 0.2 * (i - 1.5), values, 0.2, color=COLOR[method], label=LABEL[method])
        ax.set_yscale("log")
        ax.set_xticks(np.arange(3), motions)
        ax.set_title(title)
    axes[0].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "calibration_errors.png")
    plt.close(fig)


def figure_transfer(result, out):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    rng = np.random.default_rng(0)
    for i, method in enumerate(("default", "prior", "closed_form", "twin_loop")):
        misses = 100 * np.array(result["transfer"][method]["misses_m"])
        ax.plot(i + rng.uniform(-0.18, 0.18, len(misses)), misses, ".", color=COLOR[method], ms=5)
    ax.axhspan(-100 * shove.TOLERANCE, 100 * shove.TOLERANCE, color="#009E73", alpha=0.15, lw=0)
    ax.set_xticks(range(4), [f"{LABEL[m]}\n{100 * result['transfer'][m]['success_rate']:.0f} % success"
                             for m in ("default", "prior", "closed_form", "twin_loop")], fontsize=7.5)
    ax.set_yscale("symlog", linthresh=5.0)
    ax.set_yticks([-2, 0, 2, 5, 10, 20, 50, 100, 200], ["-2", "0", "2", "5", "10", "20", "50", "100", "200"])
    ax.set(ylabel="miss in the real world (cm)", title="Plan the shove in a twin, do it in the real world")
    fig.tight_layout()
    fig.savefig(out / "transfer.png")
    plt.close(fig)


def figure_cousins(result, out):
    table = result["cousins"]["table"]
    counts = [row["worlds"] for row in table]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.fill_between(counts, [100 * r["success_rate_min"] for r in table],
                    [100 * r["success_rate_max"] for r in table], color="#0072B2", alpha=0.2, lw=0)
    ax.plot(counts, [100 * r["success_rate_mean"] for r in table], "o-", color="#0072B2")
    ax.set_xscale("log")
    ax.set(xlabel=f"number of worlds that share {result['config']['demos']} demonstrations",
           ylabel="success in unseen worlds (%)", ylim=(0, 104),
           title="More worlds help when the number of demonstrations is fixed")
    fig.tight_layout()
    fig.savefig(out / "cousins_scaling.png")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------- main

def run(cfg, workers=4):
    start = time.time()
    rng = np.random.default_rng(2026)
    result = {"config": cfg, "versions": {"python": platform.python_version(), "mujoco": mujoco.__version__,
                                          "numpy": np.__version__, "scipy": scipy.__version__}}
    for name, function, methods in (("slide", calibrate_slides, ("default", "prior", "closed_form", "twin_loop")),
                                    ("incline", calibrate_inclines, ("default", "prior", "closed_form", "twin_loop")),
                                    ("pendulum", calibrate_pendulums, ("prior", "closed_form", "twin_loop"))):
        rows = function(cfg, rng)
        result[name] = {"rows": rows, "summary": summarize(rows, methods)}
    result["side_checks"] = side_checks(cfg, rng)
    result["transfer"] = transfer(cfg, result["slide"]["rows"])
    result["cousins"] = cousin_scaling(cfg, workers)
    result["quality_example"] = quality_example()
    result["seconds"] = time.time() - start
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="a short run for a check; it writes to a temporary folder")
    parser.add_argument("--out", type=Path, default=None, help="folder for lesson.json and the figures")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--figures-only", action="store_true", help="draw the figures again from results/lesson.json")
    args = parser.parse_args(argv)
    if args.figures_only:
        result = json.loads((HERE / "results" / "lesson.json").read_text())
        for draw in (figure_tracks, figure_errors, figure_transfer, figure_cousins):
            draw(result, HERE / "figures")
        return
    result = run(QUICK if args.quick else DEFAULT, args.workers)
    scratch = Path(tempfile.mkdtemp(prefix="real2worlds2real_quick_")) if args.quick and not args.out else None
    results = args.out or scratch or HERE / "results"
    figures = args.out or scratch or HERE / "figures"
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    for draw in (figure_tracks, figure_errors, figure_transfer, figure_cousins):
        draw(result, figures)
    for name in ("slide", "pendulum"):               # keep the raw track of the first world only
        for row in result[name]["rows"][1:]:
            for key in ("t", "seen", "history"):
                row.pop(key, None)
    (results / "lesson.json").write_text(json.dumps(result, indent=1) + "\n")
    for name in ("slide", "incline", "pendulum"):
        print(name, json.dumps(result[name]["summary"]))
    print("transfer", {k: v["success_rate"] for k, v in result["transfer"].items()})
    print("cousins", [(r["worlds"], round(r["success_rate_mean"], 3)) for r in result["cousins"]["table"]])
    print(f"{result['seconds']:.0f} s -> {results / 'lesson.json'}")


if __name__ == "__main__":
    main()
