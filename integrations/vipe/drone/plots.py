"""Figures of Task 11, from the results file and the raw files of one run.

    $PY -m integrations.vipe.drone.plots --videos $IMV_DATA/vipe_drone/videos --runs $IMV_DATA/vipe_drone/vipe

$PY is the Python of the ViPE environment (matplotlib, OpenEXR). Writes integrations/vipe/figures/drone_*.png:
  drone_focal.png        focal length error for each motion: GeoCalib alone, ViPE, lesson BA with true flow
  drone_paths.png        true and ViPE camera paths, seen from above, one flight for each motion and scene
  drone_depth.png        one frame: image, true depth, ViPE depth, relative depth error
  drone_texture.png      what texture changes: good feature tracks, track error, ViPE path error, depth error
  drone_focal_scale.png  a wrong focal length becomes a wrong metric scale: scale ratio against focal ratio
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from integrations.vipe.drone import evaluate as E
from integrations.vipe.drone import gt_metrics as G

HERE = Path(__file__).resolve().parents[1]
RESULT = HERE / "results" / "drone_vipe.json"
FIG = HERE / "figures"
MOTIONS = ("ppo", "yaw", "forward", "sideways", "hover")
LABEL = {"ppo": "PPO racing", "yaw": "yaw only", "forward": "forward only", "sideways": "sideways only", "hover": "hover"}
SERIES = (  # (key, label, colour)
    ("fixedK", "GeoCalib alone (first guess)", "#444444"),
    ("dense", "ViPE: GeoCalib + BA", "#246bce"),
    ("lesson", "lesson BA, true flow + noise", "#147a68"),
)
COLOR = {"plain": "#b45b1b", "textured": "#246bce", "true": "#222222"}


def _cell(res: dict, series: str, key: str, cell: str) -> dict:
    if series == "lesson":
        return res["lesson_ba"][key][cell]
    return res["settings"][series][key][cell]


def focal(res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    x = np.arange(len(MOTIONS))
    for ax, variant in zip(axes, ("plain", "textured")):
        for k, (series, label, colour) in enumerate(SERIES):
            m, lo, hi = [], [], []
            for mo in MOTIONS:
                c = _cell(res, series, "focal_err_pct", f"{variant}/{mo}")
                m.append(c["mean"])
                lo.append(c["mean"] - c["lo"] if np.isfinite(c["lo"]) else 0.0)
                hi.append(c["hi"] - c["mean"] if np.isfinite(c["hi"]) else 0.0)
            ax.errorbar(x + (k - 1) * 0.22, m, yerr=[lo, hi], fmt="o", color=colour, label=label, capsize=3, ms=5)
        ax.axhline(0.0, color="#222222", lw=0.8)
        ax.axhline(20.0, color="#999999", lw=0.8, ls="--")
        ax.text(-0.4, 23.0, "lesson BA starts at +20 %", ha="left", va="bottom", fontsize=8, color="#666666")
        ax.set_xticks(x, [LABEL[m] for m in MOTIONS], rotation=15)
        ax.set_title(f"{variant} scene")
        ax.set_yscale("symlog", linthresh=1.0)
        ticks = [-100, -10, -1, 0, 1, 10, 100, 1000]
        ax.set_yticks(ticks, [f"{t:+d}" if t else "0" for t in ticks])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("focal length error (%), mean and 95 % interval")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Which motion shows the focal length? True focal length: 240 px (90 degree vertical view)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "drone_focal.png", dpi=130)
    plt.close(fig)


def _median_flight(res: dict, variant: str, motion: str) -> str:
    recs = [r for r in res["per_video"]["vipe"] if r["variant"] == variant and r["motion"] == motion
            and E._get(r, "dense", "ok")]
    if not recs:
        return ""
    recs.sort(key=lambda r: r["dense"]["ate_se3_m"])
    return recs[len(recs) // 2]["name"]


def paths(res: dict, videos: Path, runs: Path) -> None:
    fig, axes = plt.subplots(2, len(MOTIONS), figsize=(16, 6.6))
    for row, variant in enumerate(("plain", "textured")):
        for col, motion in enumerate(MOTIONS):
            ax = axes[row, col]
            name = _median_flight(res, variant, motion)
            if not name:
                ax.set_title(f"{variant} / {motion}: no ViPE output")
                continue
            gt = E.load_gt(videos / name)
            pose = np.load(runs / name / "dense" / "pose" / f"{name}.npz")
            est = pose["data"].astype(np.float64)
            true = gt["c2w"][pose["inds"].astype(int)]
            scaled = G.path_length(true) >= G.MIN_PATH_FOR_SCALE_M
            s, R, t = G.align(est, true, with_scale=scaled)
            moved = G.apply(s, R, t, est)
            for c2w, colour, label in ((true, COLOR["true"], "true"), (moved, "#246bce", "ViPE, aligned")):
                p = c2w[:, :3, 3]
                ax.plot(p[:, 0], p[:, 1], color=colour, lw=1.5, label=label)
                step = max(1, len(p) // 8)
                view = c2w[::step, :3, 2]  # OpenCV camera axis in the world
                ax.quiver(p[::step, 0], p[::step, 1], view[:, 0], view[:, 1], color=colour, scale=12, width=0.006)
            e = res_entry(res, name)["dense"]
            fit = f"Sim(3) ATE {100 * e['ate_sim3_m']:.1f} cm" if scaled else f"SE(3) ATE {100 * e['ate_se3_m']:.1f} cm"
            ax.set_title(f"{variant} / {LABEL[motion]}\n{name}: {fit}", fontsize=9)
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(alpha=0.3)
            ax.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Camera paths from above (x, y in m); arrows: viewing direction. Flight with the median error of each cell")
    fig.tight_layout()
    fig.savefig(FIG / "drone_paths.png", dpi=120)
    plt.close(fig)


def res_entry(res: dict, name: str) -> dict:
    return next(r for r in res["per_video"]["vipe"] if r["name"] == name)


def depth(res: dict, videos: Path, runs: Path, motion: str = "ppo") -> None:
    import cv2

    fig, axes = plt.subplots(2, 4, figsize=(15, 6.2))
    for row, variant in enumerate(("plain", "textured")):
        name = _median_flight(res, variant, motion)
        if not name:
            continue
        gt = E.load_gt(videos / name)
        pred = E.read_depth_zip(runs / name / "dense" / "depth" / f"{name}.zip")
        k = sorted(pred)[len(pred) // 2]
        cap = cv2.VideoCapture(str(videos / name / f"{name}.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        _, bgr = cap.read()
        cap.release()
        g = gt["depth"][k].astype(np.float32)
        p = pred[k]
        valid = (g >= G.DEPTH_MIN_M) & (g <= G.DEPTH_MAX_M) & np.isfinite(p) & (p > 0)
        rel = np.where(valid, np.abs(p - g) / g, np.nan)
        f = G.depth_frame(p, g)
        panels = (
            (bgr[:, :, ::-1], f"{name}, frame {k}", None),
            (np.where(valid, g, np.nan), "true depth (m)", (0, 12)),
            (np.where(np.isfinite(p), p, np.nan), "ViPE depth (m)", (0, 12)),
            (rel, f"|d - d*| / d*: AbsRel {f['abs_rel']:.3f}, delta1 {f['delta1']:.2f}", (0, 0.5)),
        )
        for col, (img, title, lim) in enumerate(panels):
            ax = axes[row, col]
            if lim is None:
                ax.imshow(img)
            else:
                im = ax.imshow(img, vmin=lim[0], vmax=lim[1], cmap="magma" if col < 3 else "viridis")
                fig.colorbar(im, ax=ax, fraction=0.035)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.suptitle("Metric depth of ViPE against the MuJoCo depth render (white: sky or beyond 20 m, not scored)")
    fig.tight_layout()
    fig.savefig(FIG / "drone_depth.png", dpi=120)
    plt.close(fig)


def _quartiles(res: dict, variant: str, motion: str, *keys) -> tuple[float, float, float]:
    vals = [E._get(r, *keys) for r in res["per_video"]["vipe"] if r["variant"] == variant and r["motion"] == motion]
    vals = np.array([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if len(vals) == 0:
        return np.nan, np.nan, np.nan
    return tuple(np.percentile(vals, [25, 50, 75]))


def texture(res: dict) -> None:
    """Track panels: mean and 95 % interval. ViPE panels: median and quartiles, because a few failed runs dominate a mean."""
    panels = (
        ("mean", res["tracks"]["good_tracks_per_frame"], "good feature tracks per frame", False),
        ("mean", res["tracks"]["epe_over_3px_fraction"], "share of tracks more than 3 px off", False),
        ("quart", ("dense", "ate_sim3_m"), "ViPE path error, Sim(3) ATE (m)", True),
        ("quart", ("dense", "depth", "abs_rel_median_scaled"), "ViPE depth error after a median scale", True),
    )
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.9))
    x = np.arange(len(MOTIONS))
    for ax, (kind, src, title, log) in zip(axes, panels):
        for k, variant in enumerate(("plain", "textured")):
            if kind == "mean":
                c = [src[f"{variant}/{m}"] for m in MOTIONS]
                mid = np.array([v["mean"] for v in c])
                err = np.array([[v["mean"] - v["lo"], v["hi"] - v["mean"]] if np.isfinite(v["lo"]) else [0, 0] for v in c]).T
            else:
                q = np.array([_quartiles(res, variant, m, *src) for m in MOTIONS])
                mid, err = q[:, 1], np.stack([q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]])
            ax.errorbar(x + (k - 0.5) * 0.25, mid, yerr=err, fmt="o", color=COLOR[variant], label=variant, capsize=3)
        if log:
            ax.set_yscale("log")
        ax.set_xticks(x, [LABEL[m] for m in MOTIONS], rotation=25, fontsize=8)
        ax.set_title(title + ("\n(median and quartiles)" if kind == "quart" else "\n(mean and 95 % interval)"), fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Same flights, two scenes: what the texture changes")
    fig.tight_layout()
    fig.savefig(FIG / "drone_texture.png", dpi=120)
    plt.close(fig)


def focal_scale(res: dict) -> None:
    """Each translating flight: focal ratio f / f* against scale ratio (path size / true size)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharex=True, sharey=True)
    groups = (
        ("lesson BA, true flow + noise", res["per_video"]["lesson"], lambda r: r["lesson_ba"]),
        ("ViPE dense (focal length free)", res["per_video"]["vipe"], lambda r: r.get("dense") or {}),
        ("ViPE fixedK (GeoCalib focal length)", res["per_video"]["vipe"], lambda r: r.get("fixedK") or {}),
    )
    marker = {"ppo": "o", "forward": "^", "sideways": "s"}
    for ax, (title, recs, get) in zip(axes, groups):
        for motion, mk in marker.items():
            for variant in ("plain", "textured"):
                pts = [(1 + get(r).get("focal_err_pct", np.nan) / 100.0, get(r).get("scale_ratio", np.nan))
                       for r in recs if r["motion"] == motion and r["variant"] == variant]
                pts = np.array([p for p in pts if np.all(np.isfinite(p))])
                if len(pts):
                    ax.scatter(pts[:, 0], pts[:, 1], marker=mk, color=COLOR[variant], alpha=0.7, s=28,
                               label=f"{variant}, {LABEL[motion]}")
        grid = np.array([0.08, 6.0])
        ax.plot(grid, grid, color="#999999", ls="--", lw=1, label="scale ratio = focal ratio")
        ax.axhline(1.0, color="#cccccc", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-2, 30)
        ax.set_ylim(0.1, 200)
        outside = sum(1 for r in recs if r["motion"] in marker and not (1e-2 <= 1 + get(r).get("focal_err_pct", np.nan) / 100.0 <= 30))
        ax.set_title(f"{title}\n{outside} runs outside the x range (focal ratio below 0.01 or not positive)"
                     if outside else title, fontsize=9)
        ax.set_xlabel("focal ratio f / f*")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("scale ratio: path size / true size")
    axes[2].legend(fontsize=7, loc="upper left")
    fig.suptitle("Focal ratio against path size. Lesson BA: forward paths follow the focal length, sideways paths stay at 1")
    fig.tight_layout()
    fig.savefig(FIG / "drone_focal_scale.png", dpi=120)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--result", type=Path, default=RESULT)
    a = ap.parse_args(argv)
    res = json.loads(a.result.read_text())
    res["per_video"] = json.loads(a.result.with_name(res["per_video_file"]).read_text())
    FIG.mkdir(exist_ok=True)
    focal(res)
    texture(res)
    focal_scale(res)
    paths(res, a.videos, a.runs)
    depth(res, a.videos, a.runs)
    print("figures:", sorted(p.name for p in FIG.glob("drone_*.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
