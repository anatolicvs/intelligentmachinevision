"""Tables and figures of the AnySplat lesson from one run folder of slurms/anysplat.sh.

Writes results/summary.json (aggregates only: no paths, no host names) and figures/*.png.
Intervals: t interval over seeds (or scenes) for means; the count is next to each value.

Usage (AnySplat venv): python -m integrations.anysplat.summarize --run DIR [--vrnerf-run DIR] [--before-run DIR]
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from integrations.anysplat.geometry import mean_ci95

HERE = Path(__file__).resolve().parent
PAPER_VRNERF = {"sparse3": (20.63, 0.738, 0.339), "sparse16": (22.32, 0.784, 0.304),
                "dense32": (23.09, 0.781, 0.230), "dense64": (22.13, 0.779, 0.250)}


def ci(values) -> dict:
    v = [float(x) for x in values if x is not None and np.isfinite(x)]
    m, lo, hi = mean_ci95(v)
    return {"mean": m, "ci95": [lo, hi], "n": len(v)}


def load_rows(pattern: str) -> list[dict]:
    return [r for f in sorted(glob.glob(pattern)) for r in json.loads(Path(f).read_text())]


def texture_of(r: dict) -> str:
    return r.get("texture") or ("fine" if r.get("textured", True) else "none")


def group_of(r: dict) -> str:
    crop = r.get("crop")
    pp = "_pp" if crop not in (None, "null") else ""
    return f"{r['path']}_{texture_of(r)}{pp}"


EXP_KEYS = ("fx_rel_err", "pp_err_px", "f_pred_mean", "rot_err_mean_deg", "ate_rmse_m", "ate_firstcam_noscale_m",
            "ate_firstcam_scaled_m", "first_cam_rot_deg", "first_cam_trans", "scale", "rre_mean_deg", "rta_mean_deg",
            "auc5", "auc10", "auc30", "depth_absrel_sim3", "depth_delta1_sim3", "depth_absrel_median",
            "depth_delta1_median", "gtpose_psnr", "gtpose_ssim", "gtpose_lpips", "gtpose_trueK_psnr",
            "gtpose_trueK_ssim", "gtpose_trueK_lpips", "upstream_psnr", "upstream_ssim", "upstream_lpips",
            "context_psnr", "render_depth_absrel", "render_depth_delta1", "seconds", "peak_mem_gb",
            "n_gaussians", "render_ms_per_view")


def experiment(run: Path) -> dict:
    rows = load_rows(str(run / "experiment" / "rows_*.json"))
    out = defaultdict(dict)
    for g in sorted({group_of(r) for r in rows}):
        for n in sorted({r["n_views"] for r in rows}):
            rs = [r for r in rows if group_of(r) == g and r["n_views"] == n]
            if not rs:
                continue
            d = {k: ci([r[k] for r in rs]) for k in EXP_KEYS if k in rs[0]}
            d["abs_fx_rel_err"] = ci([abs(r["fx_rel_err"]) for r in rs])
            d["f_true"] = rs[0]["f_true"]
            # Wilson interval for a rate: share of scenes with rotation error under 5 degrees
            k5 = sum(r["rot_err_mean_deg"] < 5.0 for r in rs)
            d["rot_under_5deg"] = {"k": k5, "n": len(rs), "wilson95": wilson(k5, len(rs))}
            out[g][str(n)] = d
    return {"rows": len(rows), "groups": out}


def spearman_ci(x, y, n_boot: int = 2000, seed: int = 0) -> dict:
    """Spearman rank correlation with a percentile bootstrap 95 % interval over the rows."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return {"rho": float("nan"), "ci95": [float("nan"), float("nan")], "n": int(len(x))}

    def rho(a, b):
        ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
        return float(np.corrcoef(ra, rb)[0, 1])

    rng = np.random.default_rng(seed)
    boots = [rho(x[i], y[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(n_boot))]
    boots = [b for b in boots if np.isfinite(b)]
    return {"rho": rho(x, y), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "n": int(len(x))}


def relations(run: Path) -> dict:
    """Does the focal error go with the depth error and with the pose error? One row per scene, per N."""
    rows = load_rows(str(run / "experiment" / "rows_*.json"))
    out = {}
    for n in sorted({r["n_views"] for r in rows}):
        rs = [r for r in rows if r["n_views"] == n]
        fx = [abs(r["fx_rel_err"]) for r in rs]
        out[str(n)] = {
            "absfx_vs_depth_absrel_sim3": spearman_ci(fx, [r["depth_absrel_sim3"] for r in rs]),
            "absfx_vs_depth_absrel_median": spearman_ci(fx, [r["depth_absrel_median"] for r in rs]),
            "absfx_vs_rot_err": spearman_ci(fx, [r["rot_err_mean_deg"] for r in rs]),
            "psnr_vs_lpips_upstream": spearman_ci([r["upstream_psnr"] for r in rs], [r["upstream_lpips"] for r in rs]),
        }
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(c - h), float(c + h)]


def vrnerf(run: Path) -> dict:
    rows = load_rows(str(run / "vrnerf" / "vrnerf_rows_*.json"))
    out = {"rows": len(rows)}
    for key, paper in PAPER_VRNERF.items():
        rs = [r for r in rows if r["setting"] == key]
        if not rs:
            continue
        scenes = sorted({r["scene"] for r in rs})
        d = {"paper": dict(zip(("psnr", "ssim", "lpips"), paper)), "n_ctx": rs[0]["n_ctx"] if rs else None}
        for m in ("psnr", "ssim", "lpips", "seconds", "peak_mem_gb", "n_gaussians"):
            d[m] = ci([np.mean([r[m] for r in rs if r["scene"] == s]) for s in scenes])  # over scenes
            d[m + "_per_selection"] = ci([r[m] for r in rs])  # over 12 view selections
        d["per_scene_psnr"] = {s: float(np.mean([r["psnr"] for r in rs if r["scene"] == s])) for s in scenes}
        d["scale_factor_range"] = [min(r["scale_factor"] for r in rs), max(r["scale_factor"] for r in rs)]
        out[key] = d
    return out


def fit(run: Path) -> dict:
    rows = load_rows(str(run / "fit" / "fit_rows_*.json"))
    out = defaultdict(dict)
    for g in sorted({f"{r['path']}_{texture_of(r)}" for r in rows}):
        for n in sorted({r["n_views"] for r in rows}):
            rs = [r for r in rows if f"{r['path']}_{texture_of(r)}" == g and r["n_views"] == n]
            if not rs:
                continue
            d = {"anysplat_seconds": ci([r["anysplat_seconds"] for r in rs]), "n_scenes": len(rs)}
            for method in ("anysplat_post", "gsplat_depth"):
                steps = [h["step"] for h in rs[0][method]]
                d[method] = {str(s): {m: ci([r[method][i][m] for r in rs])
                                      for m in ("psnr", "ssim", "lpips", "fit_seconds", "n_gaussians")}
                             for i, s in enumerate(steps)}
            # seconds until per-scene gsplat reaches the PSNR of the AnySplat forward pass (true K, true pose)
            t_match = []
            for r in rs:
                target = r["anysplat_post"][0]["psnr"]
                hit = [h["fit_seconds"] for h in r["gsplat_depth"] if h["psnr"] >= target]
                t_match.append(hit[0] if hit else np.nan)
            d["gsplat_seconds_to_match_anysplat"] = ci(t_match)
            d["gsplat_never_matched"] = int(np.sum(~np.isfinite(t_match)))
            out[g][str(n)] = d
    return dict(out)


def fit_throughput(run: Path) -> dict:
    """Views per second of the two fits and peak GPU memory, per batch size (views per optimizer step)."""
    rows = load_rows(str(run / "fit" / "fit_rows_*.json"))
    out = {}
    for b in sorted({r.get("batch_views", 1) for r in rows}):
        rs = [r for r in rows if r.get("batch_views", 1) == b]
        d = {"rows": len(rs), "procs_per_gpu": sorted({r.get("procs_per_gpu", 1) for r in rs})}
        for method in ("gsplat_depth", "anysplat_post"):
            last = [r[method][-1] for r in rs]
            d[method + "_views_per_s"] = ci([h["step"] / h["fit_seconds"] for h in last])
            if all("peak_mem_gb" in h for h in last):
                d[method + "_peak_mem_gb"] = ci([h["peak_mem_gb"] for h in last])
        out[str(b)] = d
    return out


def gpu_util(run: Path) -> dict:
    f = run / "gpu_util.csv"
    if not f.exists():
        return {}
    util, mem = defaultdict(list), defaultdict(list)
    with open(f) as fh:
        for row in csv.reader(fh):
            if not row or row[0].startswith("timestamp"):
                continue
            util[row[1].strip()].append(float(row[2].strip().split()[0]))
            mem[row[1].strip()].append(float(row[3].strip().split()[0]))
    return {g: {"mean_util_pct": float(np.mean(u)), "max_mem_mib": float(np.max(mem[g])), "samples": len(u)}
            for g, u in sorted(util.items())}


def figures(exp: dict, vr: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    groups = [g for g in exp["groups"] if "_pp" not in g]
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    for g in groups:
        ns = sorted(int(n) for n in exp["groups"][g])
        for a, key, lab in ((ax[0], "abs_fx_rel_err", "|focal error| (relative)"),
                            (ax[1], "rot_err_mean_deg", "rotation error after Sim(3) (deg)"),
                            (ax[2], "depth_absrel_median", "depth AbsRel (median scale)"),
                            (ax[3], "upstream_lpips", "held-out LPIPS (upstream poses)")):
            m = [exp["groups"][g][str(n)][key]["mean"] for n in ns]
            lo = [exp["groups"][g][str(n)][key]["ci95"][0] for n in ns]
            hi = [exp["groups"][g][str(n)][key]["ci95"][1] for n in ns]
            a.plot(ns, m, marker="o", label=g)
            a.fill_between(ns, lo, hi, alpha=0.15)
            a.set_xscale("log", base=2)
            a.set_xlabel("context views N")
            a.set_title(lab, fontsize=10)
    ax[1].set_yscale("log")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "mujoco_sweep.png", dpi=110)
    plt.close(fig)


def example_figure(run: Path, out: Path, names=("orbit_tex_s0_n8", "orbit_coarse_s0_n8", "flythrough_coarse_s0_n8",
                                                 "orbit_plain_s0_n8")) -> None:
    """Held-out view 0 and 1 of some scenes: truth, gt-pose render, upstream-protocol render (half size)."""
    from PIL import Image

    tiles = []
    for n in names:
        f = run / "experiment" / "images" / f"{n}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        row = [np.concatenate([z[k][i] for k in ("gt", "gtpose", "upstream")], 2) for i in (0, 1)]
        tiles.append(np.concatenate(row, 2))
    if not tiles:
        return
    img = np.concatenate(tiles, 1).transpose(1, 2, 0)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).resize((img.shape[1] // 2, img.shape[0] // 2), Image.BILINEAR).save(
        out / "heldout_examples.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "summary.json")
    ap.add_argument("--vrnerf-run", type=Path, default=None, help="take the VR-NeRF rows from this run (default --run)")
    ap.add_argument("--before-run", type=Path, default=None,
                    help="a run with the old fit settings: its fit throughput goes to fit_throughput_before")
    a = ap.parse_args()
    exp = experiment(a.run)
    vr = vrnerf(a.vrnerf_run or a.run)
    res = {"experiment": exp, "relations": relations(a.run) if exp["rows"] else {}, "vrnerf": vr, "fit": fit(a.run),
           "fit_throughput": fit_throughput(a.run), "gpu": gpu_util(a.run)}
    if a.before_run:
        res["fit_throughput_before"] = fit_throughput(a.before_run)
        res["gpu_before"] = gpu_util(a.before_run)
    bench = a.run / "bench" / "bench.json"
    if bench.exists():
        res["bench"] = json.loads(bench.read_text())
    for name in ("model_info_0.json",):
        p = a.run / "experiment" / name
        if p.exists():
            info = json.loads(p.read_text())
            res["model"] = {k: info[k] for k in ("hf_revision", "upstream_commit", "params_total",
                                                 "params_without_patch_embed", "missing_keys", "unexpected_keys",
                                                 "load_seconds", "gpu") if k in info}
    proof = a.run / "proof" / "summary.json"
    if proof.exists():
        res["proof"] = json.loads(proof.read_text())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    if exp["rows"]:
        figures(exp, vr, HERE / "figures")
        example_figure(a.run, HERE / "figures")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
