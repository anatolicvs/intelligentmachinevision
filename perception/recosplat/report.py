"""Join the rows of the GPU runs into results/*.json and draw the figures of the README.

    python -m perception.recosplat.report --main DIR --speed DIR --probe DIR [--re10k DIR ...] --expected SRC/results \
        [--re10k-check DIR ...] [--float32 DIR]

Each folder is a run folder of slurms/recosplat.sh; one folder can serve all options. Needs NumPy, SciPy and
Matplotlib, no GPU. Every mean comes with the 95 % Student interval over the scenes (seeds).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception.recosplat import kv_cache as C
from perception.recosplat import re10k as R

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666"
MODE_STYLE = {"posed_calibrated": ("given poses, given K", BLUE, "o"),
              "unposed_calibrated": ("own poses, given K", ORANGE, "s"),
              "unposed_uncalibrated": ("own poses, own K", AQUA, "^")}
FAMILY = {("room", "natural"): "room", ("orbit", "fine"): "orbit, fine", ("orbit", "coarse"): "orbit, coarse",
          ("orbit", "none"): "orbit, none", ("flythrough", "fine"): "flythrough, fine",
          ("flythrough", "coarse"): "flythrough, coarse", ("flythrough", "none"): "flythrough, none"}
METRICS = ("rot_err_deg", "ate_m", "ate_rel", "rre_deg", "rta_deg", "auc5", "auc20", "focal_err", "depth_absrel",
           "depth_absrel_median", "known_psnr", "known_ssim", "known_lpips", "refined_psnr", "refined_ssim",
           "refined_lpips", "known_psnr_predicted_focal", "gaussians", "seconds", "peak_gb", "cache_used_mb")


def interval(x) -> dict:
    """Mean, median and the half width of the 95 % interval of the mean."""
    from scipy import stats

    x = np.asarray(x, float)
    n = len(x)
    half = float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)) if n > 1 else None
    return {"mean": float(x.mean()), "ci95": half, "median": float(np.median(x)), "n": n}


def read_rows(folder: Path, pattern: str) -> list[dict]:
    return [r for f in sorted(folder.glob(pattern)) for r in json.loads(f.read_text())]


def modes(main: Path) -> dict:
    """{stream length of the scene: rows of (family, N, model, mode) with each metric as an interval}"""
    out = {}
    for name, folders in (("scenes80", ("experiment", "anysplat")), ("scenes320", ("experiment_long", "anysplat_long"))):
        groups = defaultdict(list)
        for folder in folders:
            for r in read_rows(main / folder, "rows_*.json"):
                groups[(FAMILY[(r["path"], r["texture"])], r["n_views"], r["model"], r["mode"])].append(r)
        rows = []
        for (family, n, model, mode), rs in sorted(groups.items()):
            if len({r["seed"] for r in rs}) != len(rs):
                raise ValueError(f"a seed appears twice in {family}, {n}, {model}, {mode}")
            row = {"family": family, "n_views": n, "model": model, "mode": mode, "gpu": sorted({r["gpu"] for r in rs})}
            row |= {m: interval([r[m] for r in rs]) for m in METRICS if rs[0].get(m) is not None}
            first = [r for r in rs if r["seed"] == 0]  # the scene of the Kaggle notebook (room 0)
            if first:
                row["seed0"] = {m: first[0][m] for m in METRICS if first[0].get(m) is not None}
            rows.append(row)
        out[name] = rows
    return out


def paired(main: Path) -> list[dict]:
    """Differences inside the same scene: posed against unposed, and ReCoSplat against AnySplat without any camera."""
    by = defaultdict(dict)
    for folder in ("experiment", "anysplat", "experiment_long", "anysplat_long"):
        for r in read_rows(main / folder, "rows_*.json"):
            key = (folder.endswith("long"), FAMILY[(r["path"], r["texture"])], r["n_views"], r["seed"])
            by[key]["anysplat" if r["model"] == "anysplat" else r["mode"]] = r
    pairs = {"posed minus unposed, known pose": ("posed_calibrated", "unposed_calibrated", "known_psnr"),
             "given K minus own K, refined": ("unposed_calibrated", "unposed_uncalibrated", "refined_psnr"),
             "ReCoSplat minus AnySplat, own K, refined": ("unposed_uncalibrated", "anysplat", "refined_psnr"),
             "ReCoSplat minus AnySplat, own K, known pose": ("unposed_uncalibrated", "anysplat", "known_psnr")}
    out = []
    for name, (a, b, metric) in pairs.items():
        diffs = defaultdict(list)
        for (long, family, n, _), rows in by.items():
            if a in rows and b in rows:
                diffs[(long, family, n)].append(rows[a][metric] - rows[b][metric])
        out += [{"pair": name, "scene_views": 320 if long else 80, "family": family, "n_views": n, "db": interval(d)}
                for (long, family, n), d in sorted(diffs.items())]
    return out


def float32_rows(run: Path) -> list[dict]:
    """The float32 attention (GPUs below compute capability 8.0) against the released bfloat16 flash kernel.

    Both kernels ran on the same scenes in the same job (stage float32). Each row holds both means and the mean of the
    difference inside each scene, float32 minus flash, for one (family, N, mode)."""
    by = defaultdict(dict)
    for kernel in ("flash", "float32"):
        for r in read_rows(run / "float32" / kernel, "rows_*.json"):
            by[(FAMILY[(r["path"], r["texture"])], r["n_views"], r["mode"], r["seed"])][kernel] = r
    groups = defaultdict(list)
    for (family, n, mode, _), pair in sorted(by.items()):
        if len(pair) == 2:
            groups[(family, n, mode)].append(pair)
    rows = []
    for (family, n, mode), pairs in sorted(groups.items()):
        row = {"family": family, "n_views": n, "mode": mode, "gpu": sorted({p[k]["gpu"] for p in pairs for k in p})}
        for m in ("rot_err_deg", "known_psnr", "refined_psnr", "depth_absrel"):
            if pairs[0]["flash"].get(m) is not None:
                row[m] = {k: interval([p[k][m] for p in pairs]) for k in ("flash", "float32")}
                row[m]["float32_minus_flash"] = interval([p["float32"][m] - p["flash"][m] for p in pairs])
        first = [p for p in pairs if p["flash"]["seed"] == 0]  # room 0 is the scene of the Kaggle notebook
        if first:
            row["seed0"] = {k: {m: first[0][k][m] for m in ("rot_err_deg", "known_psnr", "refined_psnr")
                                if first[0][k].get(m) is not None} for k in ("flash", "float32")}
        rows.append(row)
    return rows


def probe(folder: Path) -> list[dict]:
    """(source, arm, error, size) -> intervals. `psnr_loss` is the loss against the same arm without an error."""
    rows = read_rows(folder, "probe_*.json")
    base = {(r["scene"], r["arm"]): r for r in rows if r["error"] == "none"}
    groups = defaultdict(list)
    for r in rows:
        r["psnr_loss"] = base[(r["scene"], r["arm"])]["held_psnr"] - r["held_psnr"]
        r["opacity_ratio"] = r["mean_opacity"] / base[(r["scene"], r["arm"])]["mean_opacity"]
        groups[(r["path"], r["arm"], r["error"], r["size"])].append(r)
    keys = ("held_psnr", "psnr_loss", "mean_opacity", "opacity_ratio", "kept_share", "render_vs_picture_psnr",
            "corrected_share")
    return [{"source": p, "arm": arm, "error": e, "size": s, **{k: interval([r[k] for r in rs]) for k in keys if k in rs[0]}}
            for (p, arm, e, s), rs in sorted(groups.items())]


def axes_style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")


def band(ax, x, rows, metric, **kw):
    y = np.array([r[metric]["mean"] for r in rows])
    e = np.array([r[metric]["ci95"] or 0.0 for r in rows])
    ax.plot(x, y, lw=2, ms=6, **kw)
    ax.fill_between(x, y - e, y + e, color=kw["color"], alpha=0.15, lw=0)


def log2_ticks(ax, values) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(values, [str(v) for v in values])
    ax.minorticks_off()


def figure_modes(m: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    families = ("room", "orbit, fine", "flythrough, fine")
    fig, axes = plt.subplots(3, 3, figsize=(11, 8.6), sharex=True, sharey="row")
    panels = (("rot_err_deg", "Rotation error (deg)"), ("known_psnr", "PSNR at the known pose (dB)"),
              ("refined_psnr", "PSNR after refinement (dB)"))
    for j, family in enumerate(families):
        for i, (metric, label) in enumerate(panels):
            ax = axes[i, j]
            axes_style(ax)
            for mode, (name, color, marker) in MODE_STYLE.items():
                rows = [r for r in m["scenes80"] if r["family"] == family and r["model"] == "recosplat" and r["mode"] == mode]
                if not rows or metric not in rows[0] or (metric == "rot_err_deg" and mode == "posed_calibrated"):
                    continue
                band(ax, [r["n_views"] for r in rows], rows, metric, color=color, marker=marker, label=name)
            rows = [r for r in m["scenes80"] if r["family"] == family and r["model"] == "anysplat"]
            if rows:
                band(ax, [r["n_views"] for r in rows], rows, metric, color=GRAY, marker="D", ls="--",
                     label="AnySplat: own poses, own K")
            log2_ticks(ax, (8, 16, 32, 64))
            if metric == "rot_err_deg":
                ax.set_yscale("log")
                ax.set_yticks((0.3, 1, 3, 10, 30), ["0.3", "1", "3", "10", "30"])
                ax.minorticks_off()
                ax.set_title({"room": "Room, 60 degrees", "orbit, fine": "Gate course, orbit, 60 degrees",
                              "flythrough, fine": "Gate course, flythrough, 90 degrees"}[family], fontsize=11, color=INK)
            if j == 0:
                ax.set_ylabel(label, fontsize=10, color=INK)
            if i == 2:
                ax.set_xlabel("Views in the stream", fontsize=10, color=INK)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(out / "modes.png", dpi=150)
    plt.close(fig)


def figure_cache(speed: list[dict], out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    styles = {"no compression": (GRAY, "D"), "early-layer truncation": (ORANGE, "s"), "selective retention": (AQUA, "^"),
              "both": (BLUE, "o")}
    views = np.arange(8, 601, 8)
    for policy, (color, marker) in styles.items():
        rows = [r for r in speed if r["policy"] == policy and r["chunk"] == 8]
        n = [r["n_views"] for r in rows]
        p = next(q for q in C.POLICIES if q.name == policy)
        axes[0].plot(views, [C.cache_bytes(C.Stream(int(v)), p) / 1e9 for v in views], color=color, lw=1.6)
        axes[0].plot(n, [r["cache_measured_bytes"] / 1e9 for r in rows], color=color, marker=marker, ls="", ms=6)
        axes[1].plot(n, [r["peak_gib"] for r in rows], color=color, marker=marker, lw=2, ms=6)
        axes[2].plot(n, [r["views_per_s_end"] for r in rows], color=color, marker=marker, lw=2, ms=6, label=policy)
    for ax, title in zip(axes, ("Cache (GB): line = count, mark = model", "Peak GPU memory (GiB)",
                                "Speed at the end of the stream (views/s)")):
        axes_style(ax)
        ax.set_title(title, fontsize=10.5, color=INK)
        ax.set_xlabel("Views in the stream", fontsize=10, color=INK)
        ax.set_ylim(bottom=0)
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "cache_and_speed.png", dpi=150)
    plt.close(fig)


def figure_probe(rows: list[dict], out: Path) -> None:
    """Two kinds of error (rows) and three answers (columns). The first mark of each line is the run without an error."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.6), sharey="col")
    sources = {"re10k": ("real videos", BLUE, "o"), "room": ("room", ORANGE, "s")}
    for i, (error, label, sizes) in enumerate((("turn", "Turn of the last eight cameras (deg)", (0.5, 1.0, 2.0, 4.0, 8.0)),
                                               ("step", "Step to the side (% of the depth)", (0.01, 0.02, 0.04, 0.08)))):
        for source, (name, color, marker) in sources.items():
            for arm, ls in (("compare", "-"), ("blind", ":")):
                by = {(r["error"], r["size"]): r for r in rows if r["source"] == source and r["arm"] == arm}
                rs = [by[("none", 0.0)], *[by[(error, s)] for s in sizes]]
                x = np.arange(len(rs))
                kw = dict(color=color, marker=marker, ls=ls)
                if arm == "compare":
                    band(axes[i, 0], x[1:], rs[1:], "corrected_share", **kw)
                band(axes[i, 1], x, rs, "kept_share", **kw)
                band(axes[i, 2], x, rs, "held_psnr", label=name if arm == "compare" else f"{name}, render hidden", **kw)
        for j, title in enumerate(("Share of the error that the new points undo", "Share of the new points that stay visible",
                                   "PSNR near the last chunk (dB)")):
            ax = axes[i, j]
            axes_style(ax)
            ax.set_xlabel(label, fontsize=9.5, color=INK)
            ax.set_xticks(np.arange(len(sizes) + 1), ["0", *[f"{100 * s:g}" if error == "step" else f"{s:g}" for s in sizes]])
            if i == 0:
                ax.set_title(title, fontsize=10.5, color=INK)
        axes[i, 0].axhline(1, color=MUTED, lw=1)
        axes[i, 0].text(0.05, 0.94, "1 = full repair", fontsize=9, color=MUTED, va="top")
        axes[i, 0].set_ylim(-0.1, 1.08)
        axes[i, 1].set_ylim(0, 0.7)
    handles, labels = axes[0, 2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "probe.png", dpi=150)
    plt.close(fig)


def figure_pictures(main: Path, out: Path, n: int = 64) -> None:
    """Held-out views of seed 0: the true picture, the three modes and AnySplat."""
    import matplotlib.pyplot as plt

    scenes = (("room_s0", "Room"), ("orbit_tex_s0", "Orbit"), ("flythrough_tex_s0", "Flythrough"))
    columns = [("gt", "True picture"), *[(m, s[0]) for m, s in MODE_STYLE.items()], ("anysplat", "AnySplat")]
    fig, axes = plt.subplots(len(scenes), len(columns), figsize=(2.3 * len(columns), 2.35 * len(scenes) + 0.3))
    for i, (scene, label) in enumerate(scenes):
        truth = np.load(main / "experiment" / f"img_{scene}_n{n}_posed_calibrated.npz")["gt"]
        for j, (key, title) in enumerate(columns):
            ax = axes[i, j]
            if key == "gt":
                img = truth[1]
            else:
                f = (main / "anysplat" / f"img_{scene}_n{n}_anysplat.npz" if key == "anysplat"
                     else main / "experiment" / f"img_{scene}_n{n}_{key}.npz")
                img = np.load(f)["pred"][1].transpose(1, 2, 0)
            ax.imshow(img)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(label, fontsize=10, color=INK)
    fig.tight_layout(pad=0.5)
    fig.savefig(out / "held_out_views.png", dpi=110)
    plt.close(fig)


def figure_pipeline(out: Path) -> None:
    from shared.flow_figure import Figure, Stage, render

    fig = Figure(
        slug="recosplat-step", title="One chunk of the stream",
        desc=("Eight pictures enter the network. A small cache gives the past. The camera head predicts the poses. The "
              "model renders the scene so far at these poses and compares it with the pictures. The heads then add one "
              "Gaussian for each pixel to the scene, and the next chunk starts."),
        stages=(Stage("in", ("Chunk of 8", "pictures"), "input", "stereo", "224 x 224"),
                Stage("net", ("Attention", "network"), "step", "network", "reads the cache", gpu=True),
                Stage("pose", ("Camera", "poses"), "step", "track", "predicted or given", gpu=True),
                Stage("cmp", ("Render and", "compare"), "step", "cube_check", "old scene, new poses", gpu=True),
                Stage("heads", ("Point and", "Gaussian heads"), "step", "network", "1 Gaussian per pixel", gpu=True),
                Stage("scene", ("Gaussian", "scene"), "data", "database", "+ 50,176 per view")),
        group=("net", "heads", "ReCoSplat, one forward pass"), feedback=("scene", "cmp", "the scene for the next chunk"))
    svg = out / "pipeline.svg"
    svg.write_text(render(fig), encoding="utf-8")
    tool = shutil.which("rsvg-convert")
    if tool:
        subprocess.run([tool, "-z", "2", "-o", str(svg.with_suffix(".png")), str(svg)], check=True)


def gpu_name(run: Path) -> str:
    """The GPU of a run folder, from the first row of its nvidia-smi log."""
    with open(run / "gpu_util_0.csv") as f:
        f.readline()
        return f.readline().split(", ")[2].strip()


def write(path: Path, data) -> None:
    def short(x):
        if isinstance(x, float):
            return float(f"{x:.6g}")
        if isinstance(x, dict):
            return {k: short(v) for k, v in x.items()}
        return [short(v) for v in x] if isinstance(x, list) else x

    path.write_text(json.dumps(short(data), indent=1) + "\n")
    print(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--main", type=Path, help="run folder with experiment/ and anysplat/")
    ap.add_argument("--speed", type=Path, help="run folder with speed.json")
    ap.add_argument("--probe", type=Path, help="run folder with probe_*.json")
    ap.add_argument("--re10k", type=Path, nargs="+", default=[], help="run folders with re10k/")
    ap.add_argument("--expected", type=Path, help="folder results/ of the upstream repository")
    ap.add_argument("--re10k-check", type=Path, nargs="*", default=[],
                    help="run folders with rows of --re10k from another GPU type, compared scene by scene")
    ap.add_argument("--float32", type=Path, help="run folder with float32/ (stage float32)")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    results, figures = a.out / "results", a.out / "figures"
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["font.family"] = "DejaVu Sans"
    figure_pipeline(figures)
    if a.main:
        m = modes(a.main)
        write(results / "modes.json", m | {"paired": paired(a.main)})
        figure_modes(m, figures)
        figure_pictures(a.main, figures)
    if a.speed:
        speed = json.loads((a.speed / "speed.json").read_text())
        write(results / "speed.json", [{k: v for k, v in r.items() if k != "chunk_seconds"} for r in speed])
        figure_cache(speed, figures)
    if a.probe:
        rows = probe(a.probe)
        write(results / "probe.json", rows)
        figure_probe(rows, figures)
    if a.re10k:
        measured, gpu = {}, {}
        for folder in a.re10k:
            m = R.merge(folder / "re10k")
            measured |= m
            gpu |= dict.fromkeys(m, gpu_name(folder))
        out = {"rows": [{"protocol": p, "mode": i, "gpu": gpu[(p, i)], **v} for (p, i), v in sorted(measured.items())],
               "comparison": [c | {"gpu": gpu[(c["protocol"], c["mode"])]} for c in R.compare(measured, a.expected)],
               "modes_share_poses": [{"gpu": gpu_name(f), **x} for f in a.re10k for x in R.modes_share_poses(f / "re10k")],
               "same_scenes_other_gpu": [{"gpus": [gpu_name(f), gpu_name(g)], **x} for f in a.re10k for g in a.re10k_check
                                         for x in R.same_scenes(f / "re10k", g / "re10k")],
               "own_code_against_upstream": [{"gpu": gpu_name(f), **json.loads((f / "crosscheck.json").read_text())}
                                             for f in [*a.re10k, *a.re10k_check] if (f / "crosscheck.json").exists()]}
        write(results / "re10k.json", out)
    if a.float32:
        write(results / "float32.json", float32_rows(a.float32))


if __name__ == "__main__":
    main()
