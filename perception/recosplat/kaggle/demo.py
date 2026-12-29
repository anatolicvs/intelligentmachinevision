"""The pictures of the Kaggle notebook: one room, one stream, and what the model builds from it.

Each `show_*` function writes one picture into $RECO_DEMO_OUT (default: the working folder) and prints the line
"@@show FILE". The notebook turns that line into an inline picture. The functions call the lesson modules and hold
no model code. They run in the ReCoSplat environment (PyTorch, gsplat, MuJoCo, Matplotlib).

    show_scene(scene_file)                              input pictures and cameras, before the model runs
    show_stream(views, stream, hidden, result, scene)   held-out views, turntable, depth, camera path (not shown)
    show_quality(results), show_cache(results), show_probe(results)   the measurements of run_small.measure
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from integrations.anysplat import geometry as G
from integrations.anysplat import metrics as M
from perception.recosplat import room as Room
from perception.recosplat import views as V

OUT = Path(os.environ.get("RECO_DEMO_OUT", "."))
CENTER = np.array([0.0, 0.0, 0.2])  # every camera of room.orbit aims near this point
MODES = {"posed_calibrated": ("given poses, given K", "#257de0", "o"),
         "unposed_calibrated": ("own poses, given K", "#f47230", "s"),
         "unposed_uncalibrated": ("own poses, own K", "#00b894", "^")}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def show(name: str, fig=None, announce: bool = True) -> Path:
    """Save the figure, if one is given. With announce, ask the notebook to show the file now."""
    path = OUT / name
    if fig is not None:
        fig.savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
        _plt().close(fig)
    if announce:
        print(f"@@show {path}", flush=True)
    return path


def interval(x) -> tuple[float, float]:
    """Mean and the half width of its 95 % Student interval."""
    m, lo, hi = G.mean_ci95(x)
    return m, (hi - lo) / 2


def _top_view(ax) -> None:
    ax.add_patch(_plt().Rectangle((-4, -4), 8, 8, fill=False, ec=MUTED, lw=1.5))
    ax.plot(*CENTER[:2], "+", color=MUTED, ms=10)
    ax.set_xlim(-4.3, 4.3), ax.set_ylim(-4.3, 4.3), ax.set_aspect("equal")
    ax.grid(color=GRID), ax.set_xlabel("x (m)"), ax.set_ylabel("y (m)")


def show_scene(scene_file) -> None:
    """Six pictures of the stream, and all 80 cameras seen from above."""
    plt = _plt()
    views = V.load_views(Path(scene_file))
    stream, hidden = V.split(len(views.rgb))
    fig = plt.figure(figsize=(13, 5.2))
    grid = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 0.3, 1.9], wspace=0.05)
    for k, i in enumerate(V.pick(stream, 6)):
        ax = fig.add_subplot(grid[k // 3, k % 3])
        ax.imshow(views.rgb[i]), ax.set_axis_off()
        ax.set_title(f"picture {i + 1}", fontsize=9, color=INK)
    ax = fig.add_subplot(grid[:, 4])
    _top_view(ax)
    c, z = views.T_wc[:, :3, 3], views.T_wc[:, :3, 2]
    ax.quiver(c[stream, 0], c[stream, 1], z[stream, 0], z[stream, 1], color="#257de0", alpha=0.35, scale=18, width=0.004)
    ax.plot(c[stream, 0], c[stream, 1], "o", ms=3.5, color="#257de0", label=f"{len(stream)} pictures in the stream")
    ax.plot(c[hidden, 0], c[hidden, 1], "x", ms=7, mew=2, color="#f47230", label=f"{len(hidden)} pictures held back")
    ax.annotate("first picture", c[0, :2], xytext=(10, -14), textcoords="offset points", color=INK, fontsize=9)
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    ax.set_title("The cameras seen from above", color=INK)
    show("scene.png", fig)


def _draw(scene: dict, poses: np.ndarray, K, batch: int = 4) -> np.ndarray:
    """Renders (V, 224, 224, 3) in [0, 1] of the Gaussian scene at poses in the world of the model."""
    import torch

    from perception.recosplat import upstream as U

    T = torch.tensor(poses, dtype=torch.float32, device=scene["means"].device)
    with torch.no_grad():
        out = [U.render(scene, p, K)[0].clamp(0, 1) for p in T.split(batch)]
    return torch.cat(out).permute(0, 2, 3, 1).float().cpu().numpy()


def _gif(frames: list[np.ndarray], path: Path, ms: int = 70) -> None:
    from PIL import Image

    images = [Image.fromarray((f.clip(0, 1) * 255).round().astype(np.uint8)) for f in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=ms, loop=0, optimize=True)


def show_stream(views: V.Views, stream: list[int], hidden: list[int], result, scene: dict) -> dict:
    """Everything one pass over the stream gives: new views, a turntable, depth maps and the camera path.

    Writes held_out.png, turntable.gif, depth.png and path.png for the next cells of the notebook, and stream.json."""
    import torch

    plt = _plt()
    K = torch.tensor(views.K, dtype=torch.float32, device=scene["means"].device)
    T_true = views.T_wc[stream]
    summary = {"gaussians": int(len(scene["means"])), **V.pose_scores(T_true, result.T_wc)}

    # 1. Each held-out picture, next to the render at its true pose. One Sim(3) maps that pose into the model's world.
    _, T_hidden = V.map_targets(T_true, result.T_wc, views.T_wc[hidden])
    pred = _draw(scene, T_hidden, K)
    psnr = [M.psnr(a, b) for a, b in zip(pred, views.rgb[hidden])]
    summary["held_out_psnr"], summary["held_out_psnr_ci95"] = interval(psnr)
    pick = V.pick(list(range(len(hidden))), 4)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.3))
    for j, k in enumerate(pick):
        for row, (img, text) in enumerate(((views.rgb[hidden[k]], f"held back: picture {hidden[k] + 1}"),
                                           (pred[k], f"ReCoSplat render, {psnr[k]:.1f} dB"))):
            axes[row, j].imshow(img), axes[row, j].set_axis_off()
            axes[row, j].set_title(text, fontsize=9, color=INK)
    fig.tight_layout()
    show("held_out.png", fig, announce=False)

    # 2. A full circle above the path of the input cameras. The last quarter of it was never filmed.
    start = math.atan2(T_true[0, 1, 3], T_true[0, 0, 3])
    ring = start + 2 * math.pi * np.arange(48) / 48
    poses = np.stack([G.look_at_cv([2.3 * math.cos(a), 2.3 * math.sin(a), 1.7], CENTER) for a in ring])
    _, poses_model = V.map_targets(T_true, result.T_wc, poses)
    rendered = _draw(scene, poses_model, K)
    truth, _ = Room.render(Room.room(views.seed), poses, side=224)
    gap = np.ones((224, 6, 3))
    _gif([np.concatenate([t / 255.0, gap, r], 1) for t, r in zip(truth, rendered)], OUT / "turntable.gif")
    show("turntable.gif", announce=False)

    # 3. Depth: the model's z of three stream pictures, with the best scale for each picture, against MuJoCo.
    pick = V.pick(list(range(len(stream))), 3)
    fig, axes = plt.subplots(3, 3, figsize=(9.6, 9.4))
    absrel = []
    for j, k in enumerate(pick):
        true, own = views.depth[stream[k]], result.depth[k]
        err = G.depth_errors(true, own, true < V.SKY_DEPTH)
        absrel.append(err["absrel"])
        lo, hi = np.percentile(true, [1, 99])
        axes[0, j].imshow(views.rgb[stream[k]])
        axes[1, j].imshow(true, cmap="viridis", vmin=lo, vmax=hi)
        axes[2, j].imshow(own * err["scale"], cmap="viridis", vmin=lo, vmax=hi)
        axes[0, j].set_title(f"picture {stream[k] + 1}", fontsize=9, color=INK)
        axes[2, j].set_title(f"error {100 * err['absrel']:.1f} % of the depth", fontsize=9, color=INK)
        for ax in axes[:, j]:
            ax.set_axis_off()
    for row, label in enumerate(("picture", "true depth (MuJoCo)", "ReCoSplat depth")):
        axes[row, 0].text(-0.06, 0.5, label, transform=axes[row, 0].transAxes, rotation=90, va="center", ha="right",
                          color=INK)
    fig.tight_layout()
    show("depth.png", fig, announce=False)
    summary["depth_absrel"] = float(np.mean(absrel))

    # 4. The camera path that the model found, moved into the room by one Sim(3), against the true path.
    s, R, t = G.umeyama_sim3(result.T_wc[:, :3, 3], T_true[:, :3, 3])
    own = s * result.T_wc[:, :3, 3] @ R.T + t
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    _top_view(ax)
    ax.plot(T_true[:, 0, 3], T_true[:, 1, 3], "-", color=MUTED, lw=2, label="true path")
    ax.plot(own[:, 0], own[:, 1], "o", ms=3.5, color="#f47230", label="path found by the model")
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    ax.set_title(f"Rotation error {summary['rot_err_deg']:.2f} degrees, position error "
                 f"{100 * summary['ate_m']:.1f} cm", fontsize=10, color=INK)
    show("path.png", fig, announce=False)
    (OUT / "stream.json").write_text(json.dumps(summary, indent=1))
    return summary


def _modes_at(res: dict, n: int) -> dict:
    return {r["mode"]: r for r in res["modes"] if r["n_views"] == n}


def show_quality(res: dict) -> None:
    """PSNR of the 16 held-out pictures against the number of views, with the 95 % interval over the pictures."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, kind, title in ((axes[0], "known", "Camera at its true pose"),
                            (axes[1], "refined", "Camera after 100 refinement steps")):
        for mode, (label, color, marker) in MODES.items():
            rows = sorted((r for r in res["modes"] if r["mode"] == mode), key=lambda r: r["n_views"])
            key = f"{kind}_psnr_views" if f"{kind}_psnr_views" in rows[0] else "known_psnr_views"
            m, h = zip(*(interval(r[key]) for r in rows))
            n = [r["n_views"] for r in rows]
            ax.errorbar(n, m, yerr=h, color=color, marker=marker, capsize=3, lw=2, label=label)
        ax.set_xscale("log", base=2), ax.set_xticks(n, [str(x) for x in n])
        ax.set_xlabel("pictures in the stream"), ax.set_title(title, color=INK), ax.grid(color=GRID)
    axes[0].set_ylabel("PSNR of the held-out pictures (dB)")
    axes[1].legend(loc="lower right", fontsize=9, frameon=False)
    fig.tight_layout()
    show("quality.png", fig)


def show_cache(res: dict, announce: bool = True) -> None:
    """Cache size and speed against the number of views, without and with the released compression."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for policy, color in (("no compression", MUTED), ("both", "#257de0")):
        rows = sorted((r for r in res["cache"] if r["policy"] == policy), key=lambda r: r["n_views"])
        n = [r["n_views"] for r in rows]
        label = "released compression" if policy == "both" else policy
        axes[0].plot(n, [r["counted_mb"] for r in rows], "-", color=color, lw=2, label=f"{label}: count")
        axes[0].plot(n, [r["cache_mb"] for r in rows], "o", color=color, ms=7, mfc="none", mew=2,
                     label=f"{label}: bytes in the model")
        axes[1].plot(n, [r["views_per_s"] for r in rows], "o-", color=color, lw=2, label=label)
    axes[0].set_ylabel("key/value cache (MB)"), axes[1].set_ylabel("pictures per second")
    for ax in axes:
        ax.set_xlabel("pictures in the stream"), ax.grid(color=GRID), ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    show("cache.png", fig, announce)


def show_probe(res: dict, announce: bool = True) -> None:
    """What the new points do when the last chunk gets a known turn: move back, or fade."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for arm, color, label in (("compare", "#257de0", "render of the old scene shown"),
                              ("blind", MUTED, "render hidden")):
        rows = sorted((r for r in res["probe"] if r["arm"] == arm), key=lambda r: r["turn_deg"])
        x = [r["turn_deg"] for r in rows]
        axes[0].plot(x, [100 * r["corrected_share"] for r in rows], "o-", color=color, lw=2, label=label)
        axes[1].plot(x, [100 * r["kept_share"] for r in rows], "o-", color=color, lw=2, label=label)
    axes[0].set_ylabel("share of the turn that the points undo (%)")
    axes[1].set_ylabel("new points above the opacity limit (%)")
    axes[0].set_ylim(-10, 100)
    for ax in axes:
        ax.set_xlabel("turn of the last 8 cameras (degrees)"), ax.grid(color=GRID)
        ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    show("probe.png", fig, announce)
