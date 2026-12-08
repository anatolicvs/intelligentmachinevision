"""Figures of the ViPE lesson, made only from results/results.json and results/upstream_vipe.json.

    PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m integrations.vipe.plots
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from integrations.vipe import metrics  # noqa: E402

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, RED, GRAY, PURPLE = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#7f7f7f", "#9467bd"


def _save(fig, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / name, dpi=110)
    plt.close(fig)
    print("wrote", out / name)


def fig_ba(r: dict, out: Path) -> None:
    h = r["ba"]["history_seed0"]
    f_true = r["ba"]["focal_true"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(h["focal"], color=BLUE)
    ax[0].axhline(f_true, color=GRAY, ls="--", label=f"true focal length {f_true:.0f} px")
    ax[0].set_xlabel("solver step (frontend, then backend)")
    ax[0].set_ylabel("focal length [px]")
    ax[0].legend()
    ax[0].set_title("Focal length during the run (seed 0)")
    ax[1].semilogy(h["cost"], color=ORANGE)
    ax[1].set_xlabel("solver step")
    ax[1].set_ylabel("energy of Eq. 1")
    ax[1].set_title("Energy")
    v = r["ba"]["variants"]
    names = list(v)
    x = np.arange(len(names))
    ax[2].bar(x - 0.2, [v[n]["ate_m"]["mean"] * 100 for n in names], 0.4, color=BLUE, label="ATE [cm], metric")
    ax[2].bar(x + 0.2, [abs(v[n]["focal_err_pct"]["mean"]) for n in names], 0.4, color=ORANGE, label="|focal error| [%]")
    ax[2].set_xticks(x, [n.replace("_", "\n") for n in names], fontsize=8)
    ax[2].set_yscale("log")
    ax[2].legend(fontsize=8)
    ax[2].set_title("Variants, mean of 3 seeds")
    _save(fig, out, "ba_variants.png")


def fig_yaw(r: dict, out: Path) -> None:
    y = r["yaw"]
    deg = np.degrees(y["yaw_span_rad"])
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(deg, y["with_prior"]["focal_abs_err_pct_mean"], "o-", color=BLUE, label="with depth prior")
    ax.plot(deg, y["without_prior"]["focal_abs_err_pct_mean"], "s--", color=ORANGE, label="without depth prior")
    ax.set_yscale("log")
    ax.set_xlabel("total camera turn over the clip [deg]")
    ax.set_ylabel("|focal error| [%], mean of 3 seeds")
    ax.set_title("A turn shows the focal length")
    ax.legend()
    _save(fig, out, "focal_vs_rotation.png")


def fig_dynamic(r: dict, out: Path) -> None:
    d = r["dynamic"]
    frac = np.array(d["dynamic_pixel_fraction_all_frames"]) * 100
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for m, c, mk in (("plain", RED, "o"), ("huber", ORANGE, "s"), ("mask", GREEN, "^")):
        ax[0].plot(frac, d["methods"][m]["rot_err_deg_mean"], mk + "-", color=c, label=m)
        ax[1].plot(frac, np.abs(d["methods"][m]["focal_err_pct"]), mk + "-", color=c, label=m)
    ax[0].set_ylabel("rotation error [deg]")
    ax[1].set_ylabel("|focal error| [%]")
    for a in ax:
        a.set_xlabel("share of pixels on the box that moves with the camera [%]")
        a.legend()
    ax[0].set_title("A moving object bends the poses")
    ax[1].set_title("... and the focal length")
    _save(fig, out, "dynamic_object.png")


def fig_depth(r: dict, out: Path) -> None:
    da = r["depth_align"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    labels = ["Eq. 6 form", "code form", "no mask", "with bounds", "no bounds"]
    vals = [da["moving_box"]["paper_form"], da["moving_box"]["code_form"], da["moving_box"]["no_mask"],
            da["outliers_5pct_x5"]["with_quantiles"], da["outliers_5pct_x5"]["without_quantiles"]]
    ax[0].bar(range(5), [100 * v["static_depth_median_rel_err"] for v in vals], color=[GREEN, RED, GRAY, GREEN, RED])
    ax[0].set_xticks(range(5), labels, fontsize=8)
    ax[0].set_ylabel("median depth error, static pixels [%]")
    ax[0].set_title("Eq. 6: what enters the fit")
    m = da["momentum"]
    ms = list(m["frames_to_63pct"])
    ax[1].bar(range(len(ms)), [m["frames_to_63pct"][k] for k in ms], color=BLUE, label="frames to follow 63 % of a step")
    ax2 = ax[1].twinx()
    ax2.plot(range(len(ms)), [m["jitter_std_before_step"][k] for k in ms], "o-", color=ORANGE, label="jitter (std)")
    ax[1].set_xticks(range(len(ms)), [f"m = {k}" for k in ms])
    ax[1].set_ylabel("frames")
    ax2.set_ylabel("std of the scale")
    ax[1].set_title("Momentum: smooth but slow")
    ax[1].legend(loc="upper left", fontsize=8)
    ax2.legend(loc="center left", fontsize=8)
    _save(fig, out, "depth_alignment.png")


def fig_lift_sampson(r: dict, out: Path) -> None:
    lf = r["lift"]
    truth = np.array(lf["truth"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(truth[:, 0], truth[:, 2], "k-", lw=3, alpha=0.4, label="true hand path")
    style = {"vipe_like": (GREEN, "poses + metric depth"), "camera_frame": (RED, "no poses (camera frame)"),
             "no_metric_scale": (ORANGE, "poses, no metric scale")}
    for name, (c, lab) in style.items():
        p = np.array(lf["paths"][name]["points"])
        ax[0].plot(p[:, 0], p[:, 2], "o-", color=c, ms=3, label=lab)
    ax[0].set_xlabel("x [m] (frame of camera 0)")
    ax[0].set_ylabel("z [m], forward")
    ax[0].set_aspect("equal")
    ax[0].legend(fontsize=8)
    ax[0].set_title("A hand track lifted to 3D (top view)")
    s = r["sampson"]
    ax[1].plot(s["focal_factor"], s["sampson_px_clean"], "o-", color=BLUE, label="noise-free flow")
    ax[1].plot(s["focal_factor"], s["sampson_px_noisy"], "s--", color=ORANGE, label=f"flow noise {s['flow_noise_px']} px")
    ax[1].set_xlabel("focal length / true focal length")
    ax[1].set_ylabel("mean Sampson error [px]")
    ax[1].legend()
    ax[1].set_title("Eq. 7: right focal length, smallest error")
    _save(fig, out, "lift_and_sampson.png")


def fig_upstream(up: dict, out: Path) -> None:
    runs = up["runs"]
    if "centers" not in runs.get("base", {}):
        return
    base = np.array(runs["base"]["centers"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    colors = {"base": BLUE, "nomask": RED, "robotmask": GREEN, "noprior": PURPLE, "fixedK": ORANGE, "dense": GRAY}
    for name, c in colors.items():
        if "centers" not in runs.get(name, {}):
            continue
        p = np.array(runs[name]["centers"])
        s, R, t = metrics.umeyama(p, base) if name != "base" else (1.0, np.eye(3), np.zeros(3))
        q = s * p @ R.T + t
        ax[0].plot(q[:, 0], q[:, 2], "-", color=c, label=f"{name} (vfov {runs[name]['vfov_deg']:.1f} deg)")
    ax[0].set_xlabel("x (frame of camera 0, units of base)")
    ax[0].set_ylabel("z, forward")
    ax[0].set_aspect("equal", adjustable="datalim")
    ax[0].legend(fontsize=7)
    ax[0].set_title("ViPE camera paths, DynamicRobot.mp4\n(each aligned to base with Sim(3))", fontsize=10)
    for name, c in (("base", BLUE), ("nomask", RED), ("robotmask", GREEN)):
        if "centers" not in runs.get(f"{name}_rev", {}) or "centers" not in runs.get(name, {}):
            continue
        fwd = np.array(runs[name]["centers"])
        rev = np.array(runs[f"{name}_rev"]["centers"])[::-1]
        a = fwd / metrics.path_length(fwd)
        b = rev / metrics.path_length(rev)
        _, R, t = metrics.umeyama(b, a, with_scale=False)
        ax[1].plot(a[:, 0], a[:, 2], "-", color=c, label=f"{name} forward")
        b2 = b @ R.T + t
        ax[1].plot(b2[:, 0], b2[:, 2], ":", color=c, label=f"{name} reversed video")
    ax[1].set_xlabel("x (path length 1)")
    ax[1].set_ylabel("z")
    ax[1].set_aspect("equal", adjustable="datalim")
    ax[1].legend(fontsize=7)
    ax[1].set_title("Shuttle test: forward and reversed video", fontsize=10)
    _save(fig, out, "upstream_paths.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    a = parser.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    r = json.loads((HERE / "results" / "results.json").read_text())
    fig_ba(r, a.out)
    fig_yaw(r, a.out)
    fig_dynamic(r, a.out)
    fig_depth(r, a.out)
    fig_lift_sampson(r, a.out)
    up_path = HERE / "results" / "upstream_vipe.json"
    if up_path.exists():
        fig_upstream(json.loads(up_path.read_text()), a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
