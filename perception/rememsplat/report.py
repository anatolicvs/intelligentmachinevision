"""Join the rows of the GPU runs into results/*.json and draw the figures of the README.

    python -m perception.rememsplat.report --run DIR

DIR is a run folder of slurms/rememsplat.sh. Needs NumPy, SciPy, Pillow and Matplotlib, no GPU. Every mean comes with
the 95 % Student interval over the scenes or trajectories. PAPER holds the published numbers of arXiv 2612.17335.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666"
STYLE = {"chunks": ("no memory", GRAY, "s"), "spatial": ("spatial memory", AQUA, "^"),
         "generator": ("both memories", ORANGE, "D"), "chunks_refined": ("no memory + refiner", "#9b59b6", "v"),
         "full": ("both memories + refiner", BLUE, "o")}
FAMILY = {("room", "natural"): "room", ("orbit", "fine"): "orbit, fine", ("orbit", "coarse"): "orbit, coarse",
          ("orbit", "none"): "orbit, none", ("flythrough", "fine"): "flythrough, fine",
          ("flythrough", "coarse"): "flythrough, coarse", ("flythrough", "none"): "flythrough, none"}
MAIN = ("room", "orbit, fine", "flythrough, fine")
# Published rows: (PSNR, SSIM, LPIPS, millions of Gaussians). Tables "tab:quan_tartanair", "tab:quan_others",
# "tab:ablation_main" (256 views) and "tab:cost" (GiB, views per second, millions of Gaussians; one H100).
PAPER = {("v2", 768, "full"): (22.45, 0.628, 0.359, 2.08), ("v1", 192, "full"): (26.66, 0.802, 0.298, 0.80),
         ("v1", 384, "full"): (25.34, 0.778, 0.237, 1.37), ("v1", 768, "full"): (23.80, 0.739, 0.261, 2.36),
         ("v1", 0, "full"): (24.37, 0.731, 0.272, 2.87), ("v1", 384, "chunks"): (15.88, 0.517, 0.470, None),
         ("v1", 384, "spatial"): (22.75, 0.686, 0.312, None), ("v1", 384, "generator"): (22.96, 0.689, 0.309, 1.40)}
PAPER_COST = {("generator", 128): (9.8, 54.81, 0.81), ("generator", 256): (12.0, 72.82, 1.40),
              ("generator", 512): (18.1, 84.61, 2.82), ("generator", 1024): (34.9, 81.88, 5.99),
              ("full", 128): (15.7, 26.76, 0.80), ("full", 256): (19.8, 24.37, 1.37),
              ("full", 512): (26.2, 20.28, 2.36), ("full", 1024): (37.8, 15.97, 5.49)}


def interval(x) -> dict:
    """Mean and half width of the 95 % interval of the mean."""
    from scipy import stats

    x = np.asarray(x, float)
    n = len(x)
    half = float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)) if n > 1 else None
    return {"mean": float(x.mean()), "ci95": half, "n": n}


def read_rows(folder: Path) -> list[dict]:
    return [r for f in sorted(folder.glob("rows_*.json")) for r in json.loads(f.read_text())]


def bench_rows(folder: Path) -> list[dict]:
    """One row for each trajectory, length and variant. Two jobs can have written the same one; a finished run wins."""
    best = {}
    for r in read_rows(folder):
        key = (r["sequence"], r["frames"], r["variant"])
        if key not in best or best[key].get("out_of_memory"):
            best[key] = r
    return list(best.values())


def group(rows: list[dict], keys: tuple[str, ...]) -> dict:
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return dict(sorted(out.items(), key=lambda kv: tuple(map(str, kv[0]))))


def scene_rows(run: Path) -> tuple[list[dict], list[dict]]:
    """(one row for each model, variant, scene family and N; the paired differences inside the same scene)"""
    rows = []
    for length, folders in ((80, ("scenes", "reco", "any")), (320, ("scenes_long", "reco_long", "any_long"))):
        for folder in folders:
            for r in read_rows(run / folder):
                rows.append(r | {"scene_views": length, "family": FAMILY[(r["path"], r["texture"])],
                                 "variant": r.get("variant", r["mode"])})
    table = []
    for (length, family, n, model, variant), rs in group(
            rows, ("scene_views", "family", "n_views", "model", "variant")).items():
        if len({r["seed"] for r in rs}) != len(rs):
            raise ValueError(f"a seed appears twice in {family}, {n}, {model}, {variant}")
        table.append({"scene_views": length, "family": family, "n_views": n, "model": model, "variant": variant,
                      "gpu": sorted({r["gpu"] for r in rs}), "gaussians": interval([r["gaussians"] for r in rs]),
                      "seconds": interval([r["seconds"] for r in rs]), "peak_gb": interval([r["peak_gb"] for r in rs])}
                     | {m: interval([r[f"known_{m}"] for r in rs]) for m in ("psnr", "ssim", "lpips")}
                     | ({"refined_psnr": interval([r["refined_psnr"] for r in rs])}  # 100 pose steps on each held-out view
                        if all(r.get("refined_psnr") is not None for r in rs) else {}))
    by = defaultdict(dict)
    for r in rows:
        by[(r["scene_views"], r["family"], r["n_views"], r["seed"])][r["variant"] if r["model"] == "rememsplat"
                                                                    else r["model"]] = r["known_psnr"]
    pairs = (("spatial", "chunks"), ("generator", "spatial"), ("full", "generator"), ("full", "recosplat"),
             ("generator", "recosplat"), ("full", "anysplat"))
    diff = []
    for a, b in pairs:
        d = defaultdict(list)
        for (length, family, n, _), v in by.items():
            if a in v and b in v:
                d[(length, family, n)].append(v[a] - v[b])
        diff += [{"pair": f"{a} - {b}", "scene_views": k[0], "family": k[1], "n_views": k[2], "db": interval(x)}
                 for k, x in sorted(d.items())]
    return table, diff


def curves(folder: Path, n_views: int) -> list[dict]:
    """Means over the scenes of everything that the runs recorded after each chunk."""
    rows = [r | {"family": FAMILY[(r["path"], r["texture"])]} for r in read_rows(folder) if r["n_views"] == n_views]
    out = []
    for (family, variant), rs in group(rows, ("family", "variant")).items():
        out.append({"family": family, "variant": variant, "n_scenes": len(rs), "laps": rs[0]["laps"],
                    "views_after_chunk": np.cumsum(rs[0]["chunk_views"]).tolist(),
                    **{k: np.mean([r[k] for r in rs], 0).tolist()
                       for k in ("chunk_tokens", "chunk_retrieved", "map_sizes", "first_chunk_psnr")},
                    "first_chunk_change_db": interval([r["first_chunk_psnr"][-1] - r["first_chunk_psnr"][0] for r in rs]),
                    "psnr": interval([r["known_psnr"] for r in rs])})
    return out


def unit_rows(folder: Path) -> list[dict]:
    """Loss of PSNR when the unit of length of the model is wrong by a factor, paired inside the same scene."""
    rows = [r | {"family": FAMILY[(r["path"], r["texture"])]} for r in read_rows(folder)]
    base = {(r["scene"], r["variant"]): r["known_psnr"] for r in rows if r["scale_factor"] == 1.0}
    return [{"family": f, "variant": v, "scale_factor": s, "psnr": interval([r["known_psnr"] for r in rs]),
             "change_db": interval([r["known_psnr"] - base[(r["scene"], r["variant"])] for r in rs])}
            for (f, v, s), rs in group(rows, ("family", "variant", "scale_factor")).items()]


def first_unit_rows(run: Path) -> list[dict]:
    """The unit of length from the 24 views of chunk 1 against the unit from all 256 views, paired inside each scene."""
    base = {(r["scene"], r["variant"]): r for r in read_rows(run / "scenes_long") if r["n_views"] == 256}
    rows = [r | {"family": FAMILY[(r["path"], r["texture"])]} for r in read_rows(run / "first_unit")]
    out = []
    for (family, variant), rs in group(rows, ("family", "variant")).items():
        pairs = [(r, base[(r["scene"], variant)]) for r in rs if (r["scene"], variant) in base]
        out.append({"family": family, "variant": variant, "n_views": 256, "unit_views": rs[0]["unit_views"],
                    "unit_ratio": interval([f["unit_m"] / b["unit_m"] for f, b in pairs]),
                    "psnr_all_views_unit": interval([b["known_psnr"] for _, b in pairs]),
                    "psnr_first_chunk_unit": interval([f["known_psnr"] for f, _ in pairs]),
                    "change_db": interval([f["known_psnr"] - b["known_psnr"] for f, b in pairs])})
    return out


def tartanair(run: Path) -> dict:
    """Rows against the paper, paired differences between the variants, and every single trajectory."""
    rows = [r | {"set": "v2"} for r in bench_rows(run / "v2")]
    rows += [r | {"set": "v1"} for f in ("v1", "v1_256", "v1_all") for r in bench_rows(run / f)]
    table, diff = [], []
    for source in ("v2", "v1", "v1_256", "v1_all"):
        here = [r | {"key": 0 if source == "v1_all" else r["frames"]} for r in bench_rows(run / source)]
        for (frames, variant), rs in group(here, ("key", "variant")).items():
            ok = [r for r in rs if not r.get("out_of_memory")]
            name = "v2" if source == "v2" else "v1"
            row = {"set": name, "frames": frames, "variant": variant, "sequences": len(ok),
                   "out_of_memory": len(rs) - len(ok), "n_views": sorted({r["n_views"] for r in ok}) if frames else "all",
                   "gpu": sorted({r["gpu"] for r in ok}),
                   **{m: interval([r[m] for r in ok]) for m in ("psnr", "ssim", "lpips", "gaussians", "seconds", "peak_gib")}}
            if (name, frames, variant) in PAPER:
                row["paper"] = dict(zip(("psnr", "ssim", "lpips", "million_gaussians"), PAPER[(name, frames, variant)]))
            table.append(row)
        by = {(r["key"], r["sequence"], r["variant"]): r for r in here if not r.get("out_of_memory")}
        for a, b in (("spatial", "chunks"), ("generator", "spatial"), ("full", "generator"), ("chunks_refined", "chunks"),
                     ("full", "chunks_refined"), ("full_history48", "full"), ("full_steps1", "generator"),
                     ("full_steps2", "full_steps1"), ("full", "full_steps2"), ("full_history96", "generator")):
            for frames in sorted({k[0] for k in by}):
                d = [by[(frames, s, a)]["psnr"] - by[(frames, s, b)]["psnr"] for f, s, v in by
                     if f == frames and v == a and (frames, s, b) in by]
                if d:
                    diff.append({"set": "v2" if source == "v2" else "v1", "frames": frames, "pair": f"{a} - {b}",
                                 "db": interval(d), "better": int(np.sum(np.array(d) > 0))})
    keep = ("set", "sequence", "frames", "total_frames", "variant", "n_views", "psnr", "ssim", "lpips", "gaussians",
            "seconds", "peak_gib")
    return {"rows": table, "paired": diff, "trajectories": [{k: r[k] for k in keep} for r in rows if "psnr" in r]}


def speed_rows(folder: Path) -> list[dict]:
    out = []
    for (variant, n), rs in group([r for r in bench_rows(folder) if "psnr" in r], ("variant", "n_views")).items():
        row = {"variant": variant, "n_views": n, "gpu": sorted({r["gpu"] for r in rs}),
               "views_per_second": interval([n / r["seconds"] for r in rs]), "seconds": interval([r["seconds"] for r in rs]),
               "peak_gib": interval([r["peak_gib"] for r in rs]), "gaussians": interval([r["gaussians"] for r in rs]),
               "psnr": interval([r["psnr"] for r in rs]),
               "map_copies_gib": interval([sum(r["map_sizes"]) * 92 / 2**30 for r in rs])}
        if (variant, n) in PAPER_COST:
            row["paper"] = dict(zip(("peak_gib", "views_per_second", "million_gaussians"), PAPER_COST[(variant, n)]))
        out.append(row)
    return sorted(out, key=lambda r: (r["variant"], r["n_views"]))


def axes_style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")


def save(fig, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def figure_flatland(rows: list[dict], out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5))
    style = {"chunks": ("a layer for every chunk", GRAY, "s"), "spatial": ("only where the map fails", AQUA, "^"),
             "refined": ("and the old splats get repaired", BLUE, "o")}
    for r in (r for r in rows if r["sigma_m"] == 0.02):
        name, color, marker = style[r["variant"]]
        x = np.arange(1, len(r["added"]) + 1)
        axes[0].plot(x, np.cumsum(r["added"]), color=color, marker=marker, lw=2, ms=5, label=name)
        axes[1].plot(x, r["psnr_first_chunk"], color=color, marker=marker, lw=2, ms=5)
    for ax, label in zip(axes, ("Splats in the map", "PSNR of the views of chunk 1 (dB)")):
        axes_style(ax)
        ax.set_xlabel("Chunks seen"), ax.set_title(label, fontsize=10.5, color=INK, loc="left")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, out / "flatland.png")


def figure_stream(long: list[dict], laps: list[dict], out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.4))
    for j, family in enumerate(MAIN):
        for r in (r for r in long if r["family"] == family and r["variant"] in STYLE):
            name, color, marker = STYLE[r["variant"]]
            axes[0, j].plot(r["views_after_chunk"], np.array(r["map_sizes"]) / 1e6, color=color, marker=marker, lw=2,
                            ms=4, label=name)
            axes[1, j].plot(r["views_after_chunk"], r["first_chunk_psnr"], color=color, marker=marker, lw=2, ms=4)
        axes[0, j].set_title({"room": "Room", "orbit, fine": "Gate course, orbit",
                              "flythrough, fine": "Gate course, flythrough"}[family], fontsize=10.5, color=INK)
        axes[1, j].set_xlabel("Views seen")
    for ax in axes.flat:
        axes_style(ax)
    axes[0, 0].set_ylabel("Gaussians in the map (millions)"), axes[1, 0].set_ylabel("PSNR near chunk 1 (dB)")
    axes[0, 0].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    save(fig, out / "stream.png")


def figure_tartanair(t: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), width_ratios=(1.2, 1))
    cases = [("v1", 192, "V1, 128"), ("v1", 384, "V1, 256"), ("v1", 768, "V1, 512"), ("v1", 0, "V1, all\n96 old views"),
             ("v2", 768, "V2, 512")]
    rows = {(r["set"], r["frames"], r["variant"]): r for r in t["rows"]}
    for i, (s, f, _) in enumerate(cases):
        r = rows.get((s, f, "full_history96" if f == 0 else "full"))
        if r:
            axes[0].errorbar(i - 0.1, r["psnr"]["mean"], yerr=r["psnr"]["ci95"], fmt="o", color=BLUE, ms=8, capsize=3,
                             label="this run" if i == 0 else None)
            axes[0].plot(i + 0.1, PAPER[(s, f, "full")][0], "D", color=ORANGE, ms=7, label="paper" if i == 0 else None)
    axes[0].set_xticks(range(len(cases)), [c[2] for c in cases]), axes[0].set_ylabel("PSNR of held-out views (dB)")
    axes[0].set_title("Full model, input views", fontsize=10.5, color=INK, loc="left")
    order = ("chunks", "spatial", "generator", "chunks_refined", "full")
    for i, v in enumerate(order):
        r = rows.get(("v1", 384, v))
        if r:
            axes[1].errorbar(i - 0.1, r["psnr"]["mean"], yerr=r["psnr"]["ci95"], fmt="o", color=BLUE, ms=8, capsize=3)
            if "paper" in r:
                axes[1].plot(i + 0.1, r["paper"]["psnr"], "D", color=ORANGE, ms=7)
    axes[1].set_xticks(range(5), ["no\nmemory", "spatial", "spatial\n+ token", "no memory\n+ refiner", "all\nparts"], fontsize=9)
    axes[1].set_title("V1, 256 views, parts of the model", fontsize=10.5, color=INK, loc="left")
    axes[0].legend(frameon=False, fontsize=9)
    for ax in axes:
        axes_style(ax)
    fig.tight_layout()
    save(fig, out / "tartanair.png")


def figure_renders(run: Path, out: Path, n: int = 64) -> None:
    """Held-out pictures of three scenes: the truth and each model."""
    import matplotlib.pyplot as plt

    cols = [("truth", None, None), ("both memories", "scenes", "generator"), ("+ refiner", "scenes", "full"),
            ("ReCoSplat, given poses", "reco", "posed_calibrated"), ("AnySplat, no poses", "any", "anysplat")]
    names = ("room_s0", "orbit_tex_s0", "flythrough_tex_s0")
    fig, axes = plt.subplots(3, len(cols), figsize=(11, 6.9))
    for i, name in enumerate(names):
        for j, (label, folder, tag) in enumerate(cols):
            ax = axes[i, j]
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            f = run / (folder or "scenes") / f"img_{name}_n{n}_{tag or 'full'}.npz"
            if f.exists():
                img = np.load(f)["gt" if tag is None else "pred"][1]
                ax.imshow(img if img.shape[-1] == 3 else img.transpose(1, 2, 0))
            if i == 0:
                ax.set_title(label, fontsize=10, color=INK)
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.95, 0.02, 0.02)
    save(fig, out / "renders.png")


def figure_tartanair_renders(run: Path, out: Path) -> None:
    """Held-out pictures of TartanAir V2 (CC BY 4.0) above the renders of the generator and of the full model."""
    import matplotlib.pyplot as plt
    from PIL import Image

    names = ("JapaneseAlley", "OldTownSummer", "Supermarket", "Antiquity3D", "VictorianStreet", "ShoreCaves")
    sheets = {}
    for variant in ("generator", "full"):
        for name in names:
            found = sorted((run / "v2").glob(f"{name}__*_768_{variant}/renders/chunk_*.png"))
            if found:
                sheets[(name, variant)] = np.asarray(Image.open(found[-1]))
    fig, axes = plt.subplots(3, len(names), figsize=(12, 6.2))
    for j, name in enumerate(names):
        for i, (variant, label) in enumerate((("generator", "truth"), ("generator", "both memories"), ("full", "all parts"))):
            ax = axes[i, j]
            ax.set_xticks([]), ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if (name, variant) in sheets:  # 12 views side by side, the truth in the upper half
                y, x = (0 if i == 0 else 252), 5 * 252
                ax.imshow(sheets[(name, variant)][y:y + 252, x:x + 252])
            if j == 0:
                ax.set_ylabel(label, fontsize=10, color=INK)
    fig.subplots_adjust(0.025, 0.005, 0.998, 0.998, 0.02, 0.02)
    save(fig, out / "tartanair_renders.png")


def figure_pipeline(out: Path) -> None:
    from shared.flow_figure import Figure, Stage, render

    fig = Figure(
        slug="rememsplat-step", title="One chunk of the stream",
        desc=("24 pictures with their cameras enter. The old map is rendered into these cameras. Where the render is empty "
              "or wrong, new tokens start. The decoder reads the pictures and 2048 old tokens, and each new token becomes 32 "
              "Gaussians. The refiner then repairs the new Gaussians and the old ones that these pictures show."),
        stages=(Stage("in", ("24 pictures", "with cameras"), "input", "stereo", "252 x 252"),
                Stage("look", ("Render the", "old map"), "step", "cube_check", "spatial memory", gpu=True),
                Stage("tokens", ("New tokens", "where it fails"), "step", "track", "weighted k-means", gpu=True),
                Stage("dec", ("Decoder", "+ old tokens"), "step", "network", "token memory", gpu=True),
                Stage("ref", ("Refiner,", "4 steps"), "step", "chart", "error maps", gpu=True),
                Stage("map", ("Gaussian", "map"), "data", "database", "32 for each token")),
        group=("look", "ref", "ReMemSplat, one forward pass"), feedback=("map", "look", "the map for the next chunk"))
    svg = out / "pipeline.svg"
    svg.write_text(render(fig), encoding="utf-8")
    tool = shutil.which("rsvg-convert")
    if tool:
        subprocess.run([tool, "-z", "2", "-o", str(svg.with_suffix(".png")), str(svg)], check=True)


def num(x: dict, digits: int = 2, scale: float = 1.0, ci: bool = True) -> str:
    text = f"{x['mean'] * scale:.{digits}f}"
    return text + (f" ± {x['ci95'] * scale:.{digits}f}" if ci and x.get("ci95") is not None else "")


def signed(x: dict) -> str:
    return f"{x['mean']:+.2f} ± {x['ci95']:.2f}"


def tables(res: Path) -> dict[str, list[str]]:
    """The result tables of the README as Markdown lines. tests/test_readme.py compares them with the document."""
    data = {n: json.loads((res / f"{n}.json").read_text()) for n in ("scenes", "stream", "unit", "tartanair", "speed", "flatland")}
    out = {}
    rows = {(r["set"], r["frames"], r["variant"]): r for r in data["tartanair"]["rows"]}
    diff = {(r["set"], r["frames"], r["pair"]): r for r in data["tartanair"]["paired"]}
    lines = ["| Data set, input views | Trajectories | PSNR (dB) | Paper | SSIM | Paper | LPIPS | Paper | Gaussians (M) | Paper |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s, f, v, name in (("v1", 192, "full", "V1, 128"), ("v1", 384, "full", "V1, 256"), ("v1", 768, "full", "V1, 512"),
                          ("v1", 0, "full_history96", "V1, all, 96 old views"), ("v2", 768, "full", "V2, 512")):
        r, p = rows[(s, f, v)], PAPER[(s, f, "full")]
        lines.append(f"| {name} | {r['sequences']} | {num(r['psnr'])} | {p[0]:.2f} | {num(r['ssim'], 3, ci=False)} | {p[1]:.3f} | "
                     f"{num(r['lpips'], 3, ci=False)} | {p[2]:.3f} | {num(r['gaussians'], 2, 1e-6, False)} | {p[3]:.2f} |")
    out["paper"] = lines
    lines = ["| Parts | PSNR (dB) | Paper | SSIM | LPIPS | Gaussians (M) | Seconds |", "|---|---|---|---|---|---|---|"]
    for v, name in (("chunks", "No memory, no refiner"), ("spatial", "Spatial memory"), ("generator", "Spatial and token memory"),
                    ("chunks_refined", "No memory, with refiner"), ("full", "All parts"),
                    ("full_history48", "All parts, 48 old views for the refiner"), ("full_steps1", "All parts, 1 refiner step"),
                    ("full_steps2", "All parts, 2 refiner steps")):
        r = rows[("v1", 384, v)]
        p = PAPER.get(("v1", 384, v))
        lines.append(f"| {name} | {num(r['psnr'])} | {f'{p[0]:.2f}' if p else ''} | {num(r['ssim'], 3, ci=False)} | "
                     f"{num(r['lpips'], 3, ci=False)} | {num(r['gaussians'], 2, 1e-6, False)} | {num(r['seconds'], 1, ci=False)} |")
    out["parts"] = lines
    lines = ["| Added part | Change of PSNR (dB) | Trajectories that gain |", "|---|---|---|"]
    for pair, name in (("spatial - chunks", "Spatial memory"), ("generator - spatial", "Token memory"),
                       ("full - generator", "Refiner, with both memories"), ("full - chunks_refined", "Both memories, with the refiner"),
                       ("full_history48 - full", "48 old views in place of all")):
        r = diff[("v1", 384, pair)]
        lines.append(f"| {name} | {signed(r['db'])} | {r['better']} of {r['db']['n']} |")
    out["paired"] = lines
    cell = {(r["scene_views"], r["family"], r["n_views"], r["model"], r["variant"]): r for r in data["scenes"]["rows"]}
    models = (("rememsplat", "chunks"), ("rememsplat", "generator"), ("rememsplat", "full"), ("recosplat", "posed_calibrated"),
              ("anysplat", "unposed_uncalibrated"))
    lines = ["| Scene, stream views | ReMemSplat, no memory | Both memories | All parts | ReCoSplat | AnySplat |", "|---|---|---|---|---|---|"]
    million = list(lines)
    for length, family, n in ((80, "room", 16), (80, "room", 64), (320, "room", 256), (80, "orbit, fine", 64), (320, "orbit, fine", 256),
                              (80, "flythrough, fine", 64), (320, "flythrough, fine", 256), (80, "orbit, coarse", 64),
                              (80, "flythrough, coarse", 64), (80, "orbit, none", 64), (80, "flythrough, none", 64)):
        got = [cell.get((length, family, n, m, v)) for m, v in models]
        head = f"| {family[0].upper() + family[1:]}, {n} | "
        lines.append(head + " | ".join(num(r["psnr"]) if r else "not run" for r in got) + " |")
        million.append(head + " | ".join(num(r["gaussians"], 2, 1e-6, False) if r else "not run" for r in got) + " |")
    out["scenes"], out["scenes_gaussians"] = lines, million
    lines = ["| Scene | Parts | New tokens in lap 1 | Lap 2 | Lap 3 | Lap 4 | Gaussians at the end (M) |", "|---|---|---|---|---|---|---|"]
    for family in MAIN:
        for r in (r for r in data["stream"]["laps"] if r["family"] == family and r["variant"] in ("chunks", "generator", "full")):
            lap = np.reshape(r["chunk_tokens"], (r["laps"], -1)).sum(1)
            lines.append(f"| {family[0].upper() + family[1:]} | {STYLE[r['variant']][0]} | " + " | ".join(f"{x:,.0f}" for x in lap)
                         + f" | {r['map_sizes'][-1] / 1e6:.2f} |")
    out["laps"] = lines
    factors = sorted({r["scale_factor"] for r in data["unit"]["wrong_factor"]} - {1.0})
    lines = ["| Scene | Parts | " + " | ".join(f"x {f:g}" for f in factors) + " |", "|---|---|" + "---|" * len(factors)]
    by = {(r["family"], r["variant"], r["scale_factor"]): r for r in data["unit"]["wrong_factor"]}
    for family in MAIN:
        for v in ("generator", "full"):
            lines.append(f"| {family[0].upper() + family[1:]} | {STYLE[v][0]} | "
                         + " | ".join(signed(by[(family, v, f)]["change_db"]) for f in factors) + " |")
    out["unit"] = lines
    lines = ["| Scene | Parts | Unit of chunk 1 / unit of all views | PSNR, unit of all views (dB) | PSNR, unit of chunk 1 (dB) | Change (dB) |",
             "|---|---|---|---|---|---|"]
    by = {(r["family"], r["variant"]): r for r in data["unit"]["first_chunk"]}
    for family in MAIN:
        for v in ("generator", "full"):
            r = by[(family, v)]
            lines.append(f"| {family[0].upper() + family[1:]} | {STYLE[v][0]} | {num(r['unit_ratio'], 2)} | "
                         f"{num(r['psnr_all_views_unit'])} | {num(r['psnr_first_chunk_unit'])} | {signed(r['change_db'])} |")
    out["first_unit"] = lines
    lines = ["| Parts | Views | Views per second | Paper | Peak memory (GiB) | Paper | Gaussians (M) | PSNR (dB) |", "|---|---|---|---|---|---|---|---|"]
    names = {"generator": "Both memories", "full": "All parts", "full_history48": "All parts, 48 old views"}
    for r in data["speed"]:
        p = PAPER_COST[("generator" if r["variant"] == "generator" else "full", r["n_views"])]
        lines.append(f"| {names[r['variant']]} | {r['n_views']} | {num(r['views_per_second'], 1, ci=False)} | {p[1]:.1f} | "
                     f"{num(r['peak_gib'], 1, ci=False)} | {p[0]:.1f} | {num(r['gaussians'], 2, 1e-6, False)} | {num(r['psnr'], 2, ci=False)} |")
    out["speed"] = lines
    lines = ["| Depth error of a patch | Map | Splats | Views of chunk 1: first, last (dB) | All views (dB) |", "|---|---|---|---|---|"]
    names = {"chunks": "a layer for every chunk", "spatial": "only where the map fails", "refined": "and old splats get repaired"}
    for r in data["flatland"]:
        lines.append(f"| {100 * r['sigma_m']:.0f} cm | {names[r['variant']]} | {r['splats']:.0f} | {r['psnr_first_chunk'][0]:.1f}, "
                     f"{r['psnr_first_chunk'][-1]:.1f} | {r['psnr_all'][-1]:.1f} |")
    out["flatland"] = lines
    return out


def write(path: Path, data) -> None:
    def short(x):
        if isinstance(x, float):
            return float(f"{x:.6g}")
        if isinstance(x, dict):
            return {str(k): short(v) for k, v in x.items()}
        return [short(v) for v in x] if isinstance(x, (list, tuple)) else x

    path.write_text(json.dumps(short(data), indent=1) + "\n")
    print(f"{path}: {path.stat().st_size / 1e3:.0f} kB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, help="run folder; without it, the script only prints the tables")
    ap.add_argument("--out", type=Path, default=HERE, help="folder with results/ and figures/")
    a = ap.parse_args()
    res, figs = a.out / "results", a.out / "figures"
    if a.run is None:
        for name, lines in tables(res).items():
            print(f"\n[{name}]", *lines, sep="\n")
        return
    res.mkdir(parents=True, exist_ok=True), figs.mkdir(parents=True, exist_ok=True)
    table, diff = scene_rows(a.run)
    write(res / "scenes.json", {"rows": table, "paired": diff})
    long, laps = curves(a.run / "scenes_long", 256), curves(a.run / "laps", 48)
    write(res / "stream.json", {"long": long, "laps": laps})
    write(res / "unit.json", {"wrong_factor": unit_rows(a.run / "unit"), "first_chunk": first_unit_rows(a.run)})
    t = tartanair(a.run)
    write(res / "tartanair.json", t)
    write(res / "speed.json", speed_rows(a.run / "speed"))
    demo = {f.parent.name: json.loads(f.read_text()) for f in sorted((a.run / "demo").glob("*/summary.json"))}
    if demo:
        write(res / "demo.json", demo)
        shutil.copyfile(a.run / "demo/room/held_out.png", figs / "demo_room.png")
    flat = HERE / "results/flatland.json"
    if flat.exists():
        figure_flatland(json.loads(flat.read_text()), figs)
    figure_stream(long, laps, figs)
    figure_tartanair(t, figs)
    figure_renders(a.run, figs)
    figure_tartanair_renders(a.run, figs)
    figure_pipeline(figs)


if __name__ == "__main__":
    main()
