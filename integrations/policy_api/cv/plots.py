# SPDX-License-Identifier: Apache-2.0
"""Figures for integrations/policy_api/cv (ours): tile pipeline diagram and result plots from results/*.json.

    bash integrations/policy_api/cv/run.sh -m integrations.policy_api.cv.plots

Draws no video frames (the videos carry no license). Reads only JSON files under results/ and writes
SVG/PNG files under figures/.
"""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np

from integrations.policy_api.cv import common

REPO = common.HERE.parents[2]
PALETTE = {"blue": "#1f5a99", "orange": "#db6a2a", "green": "#3a8f3a", "red": "#c43c35", "purple": "#7a4ca3",
           "gray": "#555555"}


def _load(name: str) -> dict | None:
    p = common.RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def make_pipeline_diagram() -> list[pathlib.Path]:
    """Architecture diagram in the tile style of shared/flow_figure.py (no Mermaid)."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from shared import flow_figure as ff

    fig = ff.Figure(
        slug="policy-api-cv",
        title="Computer vision stack of integrations/policy_api/cv",
        desc=("Camera SE(3) frames feed Zhang checkerboard calibration, rotation self-calibration and ground error "
              "budgets, and two-view matching with RANSAC/MAGSAC. All measured statistics go into results JSON."),
        stages=(
            ff.Stage("camera", ("Camera + SE(3)",), "input", "stereo", "camera.py: ray, IPM, BEV"),
            ff.Stage("calib", ("Calibration",), "step", "exercise", "calib.py: Zhang + LM"),
            ff.Stage("focal", ("Self-Calib", "Error Budget"), "step", "chart", "focal.py + budget.py"),
            ff.Stage("match", ("Matching +", "Two-View"), "step", "track", "matching.py: ORB/SIFT/LoFTR"),
            ff.Stage("results", ("Verified JSON",), "data", "database", "results/*.json + plots"),
        ),
        group=("calib", "match", "CPU evaluation + unit tests"),
        feedback=("results", "camera", "ray error and pitch budget feed ground mapping"),
        pitch=290,
        margin=155,
    )
    common.FIGURES.mkdir(parents=True, exist_ok=True)
    out = common.FIGURES / "cv_pipeline"
    svg = out.with_suffix(".svg")
    svg.write_text(ff.render(fig), encoding="utf-8")
    written = [svg]
    tool = shutil.which("rsvg-convert")
    if tool:
        png = out.with_suffix(".png")
        subprocess.run([tool, "-z", "2.0", "-o", str(png), str(svg)], check=True)
        written.append(png)
    return written


def make_calib_figure() -> pathlib.Path | None:
    sweep = _load("calib_sweep.json")
    images = _load("calib_images.json")
    degen = _load("calib_degenerate.json")
    if not (sweep and images and degen):
        return None

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=160)

    # Panel A: |fx| error vs number of views (noise 0.5 px, closed-form vs LM, plus rendered boards).
    ax = axes[0]
    s_cells = [c for c in sweep["cells"] if abs(c["noise_px"] - 0.5) < 1e-9]
    vs = [c["views"] for c in s_cells]
    fx_lm = [c["fx_abs_err"]["median"] for c in s_cells]
    fx_cf = [(c["views"], c["closed_form_fx_abs_err"]["median"]) for c in s_cells if "closed_form_fx_abs_err" in c]
    ax.plot(vs, fx_lm, "o-", color=PALETTE["blue"], lw=2, label="LM 0.5 px noise")
    ax.plot([x[0] for x in fx_cf], [x[1] for x in fx_cf], "s--", color=PALETTE["orange"], lw=1.8,
            label="Zhang closed-form (no dist)")
    iv = [c["views"] for c in images["cells"]]
    ifx = [c["fx_abs_err"]["median"] for c in images["cells"]]
    ax.plot(iv, ifx, "^-", color=PALETTE["green"], lw=2, label="Rendered boards (sub-px)")
    ax.set_yscale("log")
    ax.set_xlabel("Board views")
    ax.set_ylabel("Median |fx - f_true| (px)")
    ax.set_title("A. Focal Error vs Views")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, frameon=False)

    # Panel B: The reprojection RMS trap (training vs held-out RMS and ray error).
    ax = axes[1]
    rms_tr = [c["rms_px"]["median"] for c in s_cells]
    rms_ho = [c["heldout_rms_px"]["median"] for c in s_cells]
    ray_err = [c["ray_err_px"]["median"] for c in s_cells]
    ax.plot(vs, rms_tr, "o-", color=PALETTE["gray"], lw=2, label="Train RMS (px)")
    ax.plot(vs, rms_ho, "s-", color=PALETTE["red"], lw=2, label="Held-out RMS (px)")
    ax.plot(vs, ray_err, "^--", color=PALETTE["purple"], lw=1.8, label="Full-frame ray err (px)")
    ax.set_yscale("log")
    ax.set_xlabel("Board views (noise = 0.5 px)")
    ax.set_ylabel("Error (px)")
    ax.set_title("B. Reprojection RMS Trap")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, frameon=False)

    # Panel C: Board tilt sweep + degenerate sets (10 views, noise = 0.5 px).
    ax = axes[2]
    tilts = [t["max_tilt_deg"] for t in degen["tilt_sweep"]]
    tfx = [t["fx_abs_err"]["median"] for t in degen["tilt_sweep"]]
    tray = [t["ray_err_px"]["median"] for t in degen["tilt_sweep"]]
    ax.plot(tilts, tfx, "o-", color=PALETTE["blue"], lw=2, label="|fx| err (px)")
    ax.plot(tilts, tray, "s--", color=PALETTE["red"], lw=2, label="Ray err (px)")
    par = next(s for s in degen["sets"] if s["mode"] == "parallel")
    ax.axhline(par["fx_abs_err"]["median"], color=PALETTE["orange"], ls=":", lw=1.8,
               label=f"Parallel (rank 2): {par['fx_abs_err']['median']:.0f} px")
    ax.set_yscale("log")
    ax.set_xlabel("Max board tilt (deg)")
    ax.set_ylabel("Median error (px)")
    ax.set_title("C. Tilt vs Degenerate Views")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    out = common.FIGURES / "calib_curves.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_focal_budget_figure() -> pathlib.Path | None:
    pts = _load("focal_points.json")
    syn = _load("focal_synthetic.json")
    vid = _load("focal_video.json")
    bud = _load("focal_budget.json")
    if not (pts and syn and vid and bud):
        return None

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=160)

    # Panel A: Self-calibration accuracy (pan/tilt vs roll points, and pure pan vs driving parallax).
    ax = axes[0]
    for ax_kind, col, mk, lbl in (("pan_tilt", PALETTE["blue"], "o-", "Points: pan/tilt (0.5 px)"),
                                  ("roll", PALETTE["red"], "s--", "Points: pure roll")):
        sub = [c for c in pts["cells"] if c["noise_px"] == 0.5 and c["axis"] == ax_kind]
        ax.plot([c["angle_deg"] for c in sub], [c["abs_rel_err"]["median"] * 100 for c in sub], mk, color=col,
                lw=2, label=lbl)
    for kind, col, mk, lbl in (("pan", PALETTE["green"], "^-", "Rendered: pure pan"),
                               ("drive", PALETTE["orange"], "d--", "Rendered: drive (parallax)")):
        sub = [c for c in syn["cells"] if c["kind"] == kind]
        ax.plot([c["true_rot_deg"] for c in sub], [c["abs_rel_err"]["median"] * 100 for c in sub], mk, color=col,
                lw=2, label=lbl)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Camera rotation (deg)")
    ax.set_ylabel("Median |f_est - f_true| / f (%)")
    ax.set_title("A. Rotation Self-Calibration")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.5, frameon=False)

    # Panel B: Real loader video per-shot focal length vs prototype assumed 640 px.
    ax = axes[1]
    shots = vid["shots"]
    xs, meds, lo_e, hi_e, labels = [], [], [], [], []
    for i, (sk, sv) in enumerate(sorted(shots.items(), key=lambda kv: int(kv[0]))):
        if sv["f_median"] is None:
            continue
        xs.append(i)
        meds.append(sv["f_median"])
        ci = sv.get("f_ci95_median") or sv.get("f_p10_p90") or [sv["f_median"], sv["f_median"]]
        lo_e.append(max(0.0, sv["f_median"] - ci[0]))
        hi_e.append(max(0.0, ci[1] - sv["f_median"]))
        labels.append(f"S{sk}\n(n={sv['accepted']})")
    ax.errorbar(xs, meds, yerr=[lo_e, hi_e], fmt="o", color=PALETTE["blue"], capsize=5, lw=2, ms=7,
                label="Shot median (95% CI)")
    ax.axhline(vid["f_all_median"], color=PALETTE["green"], ls="-", lw=2,
               label=f"All-shot median: {vid['f_all_median']:.0f} px")
    ax.axhline(640.0, color=PALETTE["red"], ls="--", lw=2, label="Prototype assumed: 640 px")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Focal length f (px)")
    ax.set_title("B. Loader Video Focal Estimates")
    ax.set_ylim(500, 2150)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, framealpha=0.92, loc="center right", bbox_to_anchor=(0.99, 0.30))

    # Panel C: Ground variance share across image rows (video self-calib, 10 deg pitch, 2 m height).
    ax = axes[2]
    prof = [r for r in bud["row_profile_10deg_2m"] if not r["budget"].get("above_horizon")]
    rows = [r["row"] for r in prof]
    sh_p = [r["budget"]["share_Y"]["pitch"] * 100 for r in prof]
    sh_f = [r["budget"]["share_Y"]["focal"] * 100 for r in prof]
    sh_h = [r["budget"]["share_Y"]["height"] * 100 for r in prof]
    sh_v = [r["budget"]["share_Y"]["pixel_row"] * 100 for r in prof]
    ax.stackplot(rows, sh_p, sh_f, sh_h, sh_v,
                 labels=("Pitch (1 deg)", f"Focal ({bud['tier_sigmas_f_px']['video_self_calibrated']:.0f} px)",
                         "Height (5 cm)", "Pixel row (5 px)"),
                 colors=(PALETTE["red"], PALETTE["blue"], PALETTE["green"], PALETTE["orange"]), alpha=0.8)
    ax.axvline(360, color="white", ls="--", lw=1.2)
    ax.text(364, 8, "v = cy\n(dY/df = 0)", color="white", fontsize=8, fontweight="bold")
    ax.set_xlabel("Image row v (px, top -> bottom)")
    ax.set_ylabel("Variance share of sigma_Y^2 (%)")
    ax.set_title("C. Ground Error Budget (10 deg, 2 m)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7.5, loc="center right", framealpha=0.85)

    fig.tight_layout()
    out = common.FIGURES / "focal_budget.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_matching_figure() -> pathlib.Path | None:
    syn = _load("matching_synthetic.json")
    vid = _load("matching_video.json")
    lrn = _load("matching_synthetic_learned.json")
    if not (syn and vid):
        return None

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=160)

    # Panel A: Degradations at gap=10 (learned vs classical if available, else ORB vs SIFT).
    ax = axes[0]
    src = lrn if lrn else syn
    conds = ["clean", "haze_0.08", "dust_0.7", "contrast_0.1", "moving_box"]
    clabels = ["Clean", "Haze\n0.08", "Dust\n0.7", "Low Ctr\n0.1", "Mover\n(raw)"]
    methods = [m for m in ("orb", "sift", "disk_lightglue", "loftr")
               if any(c["method"] == m for c in src["cells"])]
    m_colors = {"orb": PALETTE["orange"], "sift": PALETTE["blue"],
                "disk_lightglue": PALETTE["purple"], "loftr": PALETTE["green"]}
    m_names = {"orb": "ORB", "sift": "SIFT", "disk_lightglue": "DISK+LG", "loftr": "LoFTR"}
    w = 0.8 / len(methods)
    x = np.arange(len(conds))
    for i, m in enumerate(methods):
        vals = []
        for cond in conds:
            hit = [c for c in src["cells"] if c["method"] == m and c["condition"] == cond
                   and c["gap"] == 10 and not c["masked"] and c["estimator"] == "ransac" and c["ransac_px"] == 1.0]
            vals.append(hit[0]["t_dir_err_deg"]["median"] if hit and "t_dir_err_deg" in hit[0] else np.nan)
        ax.bar(x + (i - (len(methods) - 1) / 2) * w, vals, width=w, color=m_colors[m], label=m_names[m])
    ax.set_xticks(x)
    ax.set_xticklabels(clabels, fontsize=8)
    ax.set_ylabel("Median t-direction err (deg)")
    ax.set_title("A. Degradations (gap = 10)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, frameon=False)

    # Panel B: RANSAC threshold & MAGSAC on moving_box (gap = 10).
    ax = axes[1]
    pxs = [0.5, 1.0, 2.0, 4.0, 8.0]
    for m, col, mk in (("orb", PALETTE["orange"], "o-"), ("sift", PALETTE["blue"], "s-")):
        ys = []
        for px in pxs:
            hit = [c for c in syn["cells"] if c["method"] == m and c["condition"] == "moving_box"
                   and c["gap"] == 10 and not c["masked"] and c["estimator"] == "ransac"
                   and abs(c["ransac_px"] - px) < 1e-9]
            ys.append(hit[0]["t_dir_err_deg"]["median"] if hit else np.nan)
        ax.plot(pxs, ys, mk, color=col, lw=2, label=f"{m.upper()} RANSAC")
        mag = [c for c in syn["cells"] if c["method"] == m and c["condition"] == "moving_box"
               and c["gap"] == 10 and not c["masked"] and c["estimator"] == "magsac"]
        if mag:
            ax.scatter([1.0], [mag[0]["t_dir_err_deg"]["median"]], color=col, marker="*", s=140, zorder=5,
                       label=f"{m.upper()} MAGSAC ({mag[0]['t_dir_err_deg']['median']:.2f} deg)")
    ax.set_xscale("log")
    ax.set_xticks(pxs)
    ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("RANSAC threshold (px)")
    ax.set_ylabel("Median t-direction err (deg)")
    ax.set_title("B. RANSAC Threshold vs MAGSAC")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.5, frameon=False)

    # Panel C: Loader video within-shot vs across-cut & yellow-machine masking (SIFT, gap = 1..30).
    ax = axes[2]
    gaps = [1, 3, 10, 30]
    for masked, col, mk, lbl in ((False, PALETTE["red"], "o--", "SIFT within (unmasked)"),
                                 (True, PALETTE["blue"], "s-", "SIFT within (yellow masked)")):
        ys = []
        for g in gaps:
            hit = [c for c in vid["cells"] if c["method"] == "sift" and c["masked"] == masked
                   and c["kind"] == "within" and c["gap"] == g]
            ys.append(hit[0]["h_inlier_ratio"]["median"] * 100 if hit else np.nan)
        ax.plot(gaps, ys, mk, color=col, lw=2, label=lbl)
    ac = [c["h_inlier_ratio"]["median"] * 100 for c in vid["cells"]
          if c["method"] == "sift" and c["masked"] and c["kind"] == "across_cut"]
    if ac:
        ax.axhline(float(np.median(ac)), color=PALETTE["gray"], ls=":", lw=2,
                   label=f"Across-cut median ({np.median(ac):.1f}%)")
    ax.set_xlabel("Frame gap (30 fps)")
    ax.set_ylabel("Homography inlier ratio (%)")
    ax.set_title("C. Loader Video: Masking & Cuts")
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, frameon=False)

    fig.tight_layout()
    out = common.FIGURES / "matching_robustness.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    common.FIGURES.mkdir(parents=True, exist_ok=True)
    written = make_pipeline_diagram()
    for fn in (make_calib_figure, make_focal_budget_figure, make_matching_figure):
        p = fn()
        if p is not None:
            written.append(p)
    for p in written:
        print(f"[plots] wrote {p}")


if __name__ == "__main__":
    main()
