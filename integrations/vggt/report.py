"""results/summary.json and the figures of the VGGT lesson from the JSON files of one run folder (own code, Apache-2.0)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# Values of the paper (arXiv 2503.11651 v1): Table 3 (ETH3D, 10 random frames, metres) and Table 9 (H100, 336 x 518).
PAPER = {"eth3d": {"point_head": {"acc": 0.901, "comp": 0.518, "overall": 0.709}, "depth_camera": {"acc": 0.873, "comp": 0.482, "overall": 0.677}},
         "runtime": {"pictures": [1, 2, 4, 8, 10, 20, 50, 100, 200], "seconds": [0.04, 0.05, 0.07, 0.11, 0.14, 0.31, 1.04, 3.12, 8.75],
                     "gb": [1.88, 2.07, 2.45, 3.23, 3.63, 5.58, 11.41, 21.15, 40.63]}}


def by_scene(rows: list[dict], value) -> dict:
    """Mean over scenes with a 95 % bootstrap interval. Draws of one scene are averaged first: they are not independent."""
    groups = defaultdict(list)
    for r in rows:
        v = value(r)
        if v is not None and np.isfinite(v):
            groups[r["scene"]].append(v)
    x = np.array([np.mean(v) for v in groups.values()])
    if not len(x):
        return {"scenes": 0}
    m = np.random.default_rng(0).choice(x, (10_000, len(x))).mean(1)
    return {"mean": float(x.mean()), "ci95": [float(q) for q in np.percentile(m, [2.5, 97.5])], "median": float(np.median(x)), "scenes": len(x)}


def separation(good: np.ndarray, bad: np.ndarray) -> float:
    """Chance that a random good set has a higher signal than a random bad one (area under the ROC curve). 0.5: useless."""
    d = good[:, None] - bad[None]
    return float(np.mean((d > 0) + 0.5 * (d == 0)))


def read(folder: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


def summarize(run: Path) -> dict:
    out: dict = {"paper": PAPER}
    if (run / "runtime.json").exists():
        out["runtime"] = json.loads((run / "runtime.json").read_text())
    P = read(run / "points")
    if P:
        out["points"] = {"cases": len(P), "frames_per_case": 10,
                         **{m: {k: by_scene(P, lambda r: r[m][k]) for k in ("acc", "comp", "overall", "acc_median", "comp_median")} for m in ("depth_camera", "point_head")},
                         "point_minus_depth_overall": by_scene(P, lambda r: r["point_head"]["overall"] - r["depth_camera"]["overall"]),
                         "cameras": {k: by_scene(P, lambda r: r["cameras"][k]) for k in ("auc5", "auc10", "auc30")},
                         "depth": {k: by_scene(P, lambda r: r["depth"][k]) for k in ("absrel", "delta1")},
                         "mean_distance_predicted": by_scene(P, lambda r: r["unit"]["mean_distance_predicted_valid"]),
                         "metres_per_unit_over_mean_distance": by_scene(P, lambda r: r["depth_camera"]["metres_per_unit"] / r["unit"]["mean_distance_true_m"]),
                         "metres_per_unit_range": [min(r["depth_camera"]["metres_per_unit"] for r in P), max(r["depth_camera"]["metres_per_unit"] for r in P)],
                         "per_scene": {s: {m: float(np.mean([r[m]["overall"] for r in P if r["scene"] == s])) for m in ("depth_camera", "point_head")}
                                       | {"auc30": float(np.mean([r["cameras"]["auc30"] for r in P if r["scene"] == s]))} for s in sorted({r["scene"] for r in P})}}
    R = read(run / "inside")
    if R:
        M = [r for r in R if r["pairs"]]
        out["inside"] = {"cases": len(R), "cases_with_matches": len(M), "matches": sum(r["matches"] for r in M), "chance": float(np.mean([r["chance"] for r in R])),
                         "auc30_by_step": [by_scene(R, lambda r: r["cameras_by_step"][i]["auc30"]) for i in range(4)],
                         "auc30_without_exchange": by_scene(R, lambda r: r["cameras_without_exchange"]["auc30"]),
                         "dino": by_scene(M, lambda r: r["dino"]),
                         **{k: [by_scene(M, lambda r: r[k][i]) for i in range(24)] for k in ("head_mean_by_round", "best_head_by_round")}}
    W = read(run / "few")
    if W:
        out["few"] = {d: {str(n): {m: {k: by_scene(rows, lambda r: r[m][k]) for k in ("auc5", "auc30", "seconds")}
                                   | {"all_photos_placed": float(np.mean([r[m]["placed"] == n for r in rows]))} for m in ("colmap", "vggt", "vggt_refined")}
                                  | {"cases": len(rows), "refinement_accepted": float(np.mean([r["vggt_refined"].get("refined", False) for r in rows])),
                                     "refined_minus_vggt_auc5_when_accepted": by_scene([r for r in rows if r["vggt_refined"].get("refined")], lambda r: r["vggt_refined"]["auc5"] - r["vggt"]["auc5"])}
                              for n in sorted({r["photos"] for r in W}) if (rows := [r for r in W if r["dataset"] == d and r["photos"] == n])} for d in ("eth3d", "mip360")}
        out["few"]["focal_error_eth3d"] = {m: by_scene([r for r in W if r["dataset"] == "eth3d" and "focal_px" in r[m]], lambda r: abs(r[m]["focal_px"] / r["focal_px_true"] - 1)) for m in ("colmap", "vggt", "vggt_refined")}
        # The limit 0.5 of the second look was chosen on draw 0 of 5 and 10 photos (11 scenes): those cases are left out here.
        test = [r for r in W if "agreement" in r["vggt"] and not (r["draw"] == 0 and r["photos"] in (5, 10))]
        wrong = np.array([r["vggt"]["auc30"] < 0.5 for r in test])
        flagged = np.array([r["vggt"]["agreement"] < 0.5 for r in test])
        out["second_look"] = {"cases": len(test), "wrong": int(wrong.sum()), "wrong_and_stopped": int((wrong & flagged).sum()), "right_and_stopped": int((~wrong & flagged).sum()),
                              "auc30_all": float(np.mean([r["vggt"]["auc30"] for r in test])),
                              "auc30_of_passed": float(np.mean([r["vggt"]["auc30"] for r, f in zip(test, flagged) if not f])),
                              "wrong_but_refinement_accepted": int(sum(w and r["vggt_refined"].get("refined", False) for r, w in zip(test, wrong)))}
    C = read(run / "trust")
    if C:
        bad = np.array([r["auc30"] < 0.5 for r in C])
        sig = {k: np.array([r[k] for r in C]) for k in ("agreement", "confidence", "lowest_photo_confidence")}
        out["trust"] = {"cases": len(C), "bad": int(bad.sum()), "separation": {k: separation(v[~bad], v[bad]) for k, v in sig.items()},
                        "confidence_under_1.5": {"bad": int((sig["confidence"][bad] < 1.5).sum()), "good": int((sig["confidence"][~bad] < 1.5).sum())},
                        "agreement_under_0.5": {"bad": int((sig["agreement"][bad] < 0.5).sum()), "good": int((sig["agreement"][~bad] < 0.5).sum())},
                        "confidence_good_quantiles": [float(q) for q in np.percentile(sig["confidence"][~bad], [5, 50, 95])],
                        "confidence_bad_quantiles": [float(q) for q in np.percentile(sig["confidence"][bad], [5, 50, 95])]}
    H = read(run / "chain")
    if H:
        res: dict = {}
        for kind, keys in (("tabletop", ("camera_rmse_mm", "rotation_rmse_deg", "scale_error", "poses_seconds")), ("splat", ("psnr_mean", "ssim_mean", "poses_seconds"))):
            res[kind] = {}
            for n in sorted({r["photos"] for r in H if r["kind"] == kind}):
                res[kind][str(n)] = {}
                for m in ("colmap", "vggt", "vggt_refined"):
                    rows = [r for r in H if (r["kind"], r["photos"], r["poses"]) == (kind, n, m)]
                    good = [r for r in rows if "error" not in r and r.get("placed") == n]
                    get = lambda r, k: abs(r[k]) if k == "scale_error" else r["splat"][k] if k.endswith("_mean") else r[k]  # noqa: E731
                    res[kind][str(n)][m] = {"cases": len(rows), "finished_with_all_photos": len(good), "refinement_accepted": sum(bool(r.get("refined")) for r in rows),
                                            "stopped_by_second_look": sum((r.get("agreement") if r.get("agreement") is not None else 1) < 0.5 for r in rows),
                                            **{k: by_scene(good, lambda r: get(r, k)) for k in keys}}
                    if kind == "splat":
                        res[kind][str(n)][m]["psnr_by_scene"] = {r["scene"]: r["splat"]["psnr_mean"] for r in good}
        out["chain"] = res
    return out


def figures(s: dict, folder: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})
    color = {"colmap": "#8a8a8a", "vggt": "#db6a2a", "vggt_refined": "#1f5fa8"}
    label = {"colmap": "COLMAP", "vggt": "VGGT", "vggt_refined": "VGGT + refinement"}
    made = []

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(folder / name, dpi=160)
        plt.close(fig)
        made.append(folder / name)
    if "few" in s:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
        for a, d, title in zip(ax, ("eth3d", "mip360"), ("ETH3D (13 scenes)", "Mip-NeRF 360 (7 scenes)")):
            n = [int(k) for k in s["few"][d]]
            for m in color:
                v = [s["few"][d][str(k)][m]["auc30"] for k in n]
                a.plot(n, [x["mean"] for x in v], "o-", color=color[m], label=label[m])
                a.fill_between(n, [x["ci95"][0] for x in v], [x["ci95"][1] for x in v], color=color[m], alpha=.13, lw=0)
            a.set(title=title, xlabel="photos", xticks=n, ylim=(0, 1))
        ax[0].set_ylabel("camera score AUC@30 (1 = perfect)")
        ax[1].legend(frameon=False, loc="lower right")
        save(fig, "few_photos.png")
    if "inside" in s:
        fig, a = plt.subplots(figsize=(6.4, 3.4))
        r = np.arange(1, 25)
        for k, c, l in (("best_head_by_round", "#1f5fa8", "best of 16 heads"), ("head_mean_by_round", "#db6a2a", "mean of the heads")):
            a.plot(r, [100 * x["mean"] for x in s["inside"][k]], "o-", ms=4, color=c, label=l)
        a.axhline(100 * s["inside"]["dino"]["mean"], color="#5ba829", ls="--", label="DINOv2 features alone")
        a.axhline(100 * s["inside"]["chance"], color="#8a8a8a", ls=":", label="chance")
        a.set(xlabel="round (global attention block)", ylabel="right matches (%)", xticks=r[::2], ylim=(0, None))
        a.legend(frameon=False)
        save(fig, "matches_by_block.png")
    return made


def write(run: Path) -> None:
    s = summarize(run)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(*figures(s, HERE / "figures"), sep="\n")
