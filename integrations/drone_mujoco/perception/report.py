"""Tables and figures of the perception lesson from a run folder.

    python -m integrations.drone_mujoco.perception.report --run DIR --cv DIR --out integrations/drone_mujoco/perception/results

Writes compact results files (the README quotes them) and PNG figures. The raw run folders stay in $IMV_DATA.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SPLITS = ("test_iid", "shift_colour", "shift_light", "course")


def t_interval(a) -> list:
    """95 % t interval of a mean over seeds."""
    from scipy import stats

    a = np.asarray(a, float)
    if len(a) < 2:
        return [float("nan")] * 2
    h = stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / math.sqrt(len(a))
    return [float(a.mean() - h), float(a.mean() + h)]


def strip_seed(name: str) -> str:
    return name.rsplit("_s", 1)[0]


def keypoint_summary(sweeps: list[Path]) -> dict:
    runs = [json.loads(p.read_text()) for sw in sweeps for p in sorted((sw / "runs").glob("*.json"))]
    groups: dict[str, list] = {}
    for r in runs:
        v = [p["val_err_px"] for p in r["curve"]]
        r["val_rise_px"] = r["final_val_err_px"] - min(v)  # > 0: the validation error went up again
        r["gap_px"] = r["final_val_err_px"] - r["final_train_err_px"]  # generalization gap at the end
        groups.setdefault(strip_seed(r["config"]["name"]), []).append(r)
    out = {}
    for key, rs in sorted(groups.items()):
        c = dict(rs[0]["config"])
        c.pop("seed")
        c.pop("name")
        gpus = sorted({r["gpu"] for r in rs})
        row = {"config": c, "seeds": len(rs), "seed_list": sorted(r["config"]["seed"] for r in rs),
               "total_steps": rs[0]["total_steps"], "effective_lr": rs[0]["effective_lr"],
               "train_s_mean": float(np.mean([r["train_s"] for r in rs])), "gpu": rs[0]["gpu"],
               "train_s_by_gpu": {g: float(np.mean([r["train_s"] for r in rs if r["gpu"] == g])) for g in gpus}}
        for tag in ("best_val_err_px", "final_val_err_px", "final_train_err_px", "best_step", "val_rise_px", "gap_px"):
            v = [r[tag] for r in rs]
            row[tag] = {"mean": float(np.mean(v)), "ci95": t_interval(v), "values": v}
        for when in ("best_val", "final"):
            row[when] = {}
            for s in SPLITS:
                if when not in rs[0]["test"]:
                    continue
                e = [r["test"][when][s]["corner_err_px_mean"] for r in rs]
                ok = [r["test"][when][s]["pose_ok_rate"] for r in rs]
                rot = [r["test"][when][s]["rot_err_deg_median"] for r in rs]
                tr = [r["test"][when][s]["t_err_pct_median"] for r in rs]
                row[when][s] = {"corner_err_px": {"mean": float(np.mean(e)), "ci95": t_interval(e), "values": e},
                                "pose_ok_rate": {"mean": float(np.mean(ok)), "ci95": t_interval(ok)},
                                "rot_err_deg_median": float(np.mean(rot)), "t_err_pct_median": float(np.mean(tr))}
        # learning curve of seed 0
        r0 = [r for r in rs if r["config"]["seed"] == 0]
        row["curve_seed0"] = r0[0]["curve"] if r0 else rs[0]["curve"]
        out[key] = row
    return out


def fig_calibration(cal: dict, path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    rows = [r for r in cal["table"] if r["set"] == "good" and not r["k3_free"]]
    n = [r["n_views"] for r in rows]
    ax[0].plot(n, [r["rms"]["median"] for r in rows], "o-", label="reprojection RMS (calibration views)")
    ax[0].plot(n, [r["heldout_rms"]["median"] for r in rows], "s-", label="RMS on 30 held-out views")
    ax[0].plot(n, [r["ray_err_mean_r_lt_200_px"]["median"] for r in rows], "^-",
               label="model error, image radius < 200 px")
    ax[0].plot(n, [r["ray_err_mean_r_ge_300_px"]["median"] for r in rows], "v-",
               label="model error, image radius >= 300 px (no board corners)")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xticks(n, [str(v) for v in n])
    ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_xlabel("calibration views")
    ax[0].set_ylabel("pixels (median of 20 subsets)")
    ax[0].legend(fontsize=7)
    ax[0].set_title("good views")
    labels, rms, err = [], [], []
    for s in ("good", "fronto_parallel", "central_small"):
        for r in cal["table"]:
            if r["set"] == s and r["n_views"] == 30 and not r["k3_free"]:
                labels.append(s.replace("_", "\n"))
                rms.append(r["rms"]["median"])
                err.append(r["ray_err_mean_r_lt_200_px"]["median"])
    x = np.arange(len(labels))
    ax[1].bar(x - 0.2, rms, 0.4, label="reprojection RMS")
    ax[1].bar(x + 0.2, err, 0.4, label="model error, radius < 200 px")
    ax[1].set_yscale("log")
    ax[1].set_xticks(x, labels)
    ax[1].set_title("30 views each")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_learning_curves(ks: dict, path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for a, pre in zip(ax, ("pre", "scratch")):
        for n, col in zip((250, 1000, 4000, 16000), ("C0", "C1", "C2", "C3")):
            r = ks.get(f"size_n{n}_{pre}")
            if not r:
                continue
            c = r["curve_seed0"]
            st = [p["step"] for p in c]
            a.plot(st, [p["train_err_px"] for p in c], "--", color=col)
            a.plot(st, [p["val_err_px"] for p in c], "-", color=col, label=f"n = {n}")
        a.set_yscale("log")
        a.set_xlabel("step")
        a.set_title(("ImageNet-pretrained" if pre == "pre" else "from scratch") + ": dashed train, solid val")
        a.legend(fontsize=7)
    ax[0].set_ylabel("corner error (px)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_size_sweep(ks: dict, path: Path) -> None:
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
    for a, s in zip(ax, SPLITS):
        for pre, mk in (("pre", "o-"), ("scratch", "s--")):
            ns, m, lo, hi = [], [], [], []
            for n in (250, 1000, 4000, 16000, 64000):
                r = ks.get(f"size_n{n}_{pre}")
                if not r:
                    continue
                e = r["best_val"][s]["corner_err_px"]
                ns.append(n)
                m.append(e["mean"])
                lo.append(e["mean"] - e["ci95"][0])
                hi.append(e["ci95"][1] - e["mean"])
            a.errorbar(ns, m, yerr=[lo, hi], fmt=mk, capsize=3, label=pre)
            r = ks.get(f"near_n16000_{pre}")
            if r:
                e = r["best_val"][s]["corner_err_px"]
                a.errorbar([16000 * 1.15], [e["mean"]], yerr=[[e["mean"] - e["ci95"][0]], [e["ci95"][1] - e["mean"]]],
                           fmt="*", ms=10, capsize=3, color=a.lines[-1].get_color(), label=f"{pre}, train_near")
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xticks([250, 1000, 4000, 16000, 64000], ["250", "1k", "4k", "16k", "64k"])
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_title(s)
        a.set_xlabel("training images")
    ax[0].set_ylabel("corner error (px), best-val weights")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_optim(ks: dict, path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    names = {"size_n4000_pre": "AdamW, warmup + cosine", "opt_adamw_constant": "AdamW, constant",
             "opt_sgd_warmup_cosine": "SGD, warmup + cosine", "opt_sgd_constant": "SGD, constant"}
    for k, lab in names.items():
        if k in ks:
            c = ks[k]["curve_seed0"]
            ax[0].plot([p["step"] for p in c], [p["val_err_px"] for p in c], label=lab)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("step")
    ax[0].set_ylabel("val corner error (px)")
    ax[0].legend(fontsize=7)
    ax[0].set_title("optimizer and schedule (n = 4000)")
    for scaled, mk in (("scaled", "o-"), ("fixed", "s--")):
        bs, m = [], []
        for b in (32, 64, 128, 512):
            k = {64: "opt_sgd_warmup_cosine", 128: "batch_b128_scaled"}.get(b, f"batch_b{b}_{scaled}")
            if b == 64 and scaled == "fixed":
                continue
            if k in ks:
                bs.append(b)
                m.append(ks[k]["best_val"]["test_iid"]["corner_err_px"]["mean"])
        ax[1].plot(bs, m, mk, label=f"LR {scaled}")
    ax[1].set_xscale("log", base=2)
    ax[1].set_xlabel("batch size (96 epochs each)")
    ax[1].set_ylabel("test_iid corner error (px)")
    ax[1].legend()
    ax[1].set_title("SGD: batch size and the linear LR rule")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_gate_pose(gp: dict, path: Path) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    ds = sorted({r["distance_m"] for r in gp["table"]})
    for a_deg in sorted({r["angle_deg"] for r in gp["table"]}):
        rows = [r for r in gp["table"] if r["angle_deg"] == a_deg]
        ax[0].plot(ds, [r["corner_err_px"] for r in rows], "o-", label=f"{a_deg:.0f} deg")
        ax[1].plot(ds, [r["rot_err_deg"] for r in rows], "o-", label=f"{a_deg:.0f} deg")
        ax[2].plot(ds, [r["oracle_rot_err_deg"] for r in rows], "o-", label=f"{a_deg:.0f} deg")
    ax[0].set_ylabel("corner error (px)")
    ax[1].set_ylabel("rotation error (deg), detector")
    ax[2].set_ylabel("rotation error (deg), true corners + 0.5 px noise")
    for a in ax:
        a.set_xlabel("distance (m)")
    ax[0].legend(fontsize=7, title="view angle")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_features(ft: dict, path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for variant, col in (("textured", "C0"), ("course", "C1"), ("textureless", "C2")):
        for rt, ls in ((True, "-"), (False, "--")):
            rows = [r for r in ft["table"] if r["variant"] == variant and r["kind"] == "translate"
                    and r["method"] == "sift" and r["ratio_test"] == rt]
            rows.sort(key=lambda r: r["step"])
            ax[0].plot([r["median_baseline_m"] for r in rows], [r["median_precision"] for r in rows], ls, marker="o",
                       color=col, label=f"{variant}, {'ratio test' if rt else 'cross check'}")
            if rt:
                ax[1].plot([r["median_baseline_m"] for r in rows], [r["success_rate"] for r in rows], ls, marker="o",
                           color=col, label=variant)
    ax[0].set_xlabel("baseline (m)")
    ax[0].set_ylabel("SIFT match precision (true within 3 px)")
    ax[0].legend(fontsize=7, loc="lower left")
    ax[1].set_xlabel("baseline (m)")
    ax[1].set_ylabel("pose success rate (SIFT, ratio test)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_data(data: Path, path: Path, per_split: int = 4) -> None:
    """The first images of each split with the 4 labelled corners (green: TL, TR; magenta: BR, BL)."""
    import cv2

    rows = []
    for s in ("train", "train_near", "val") + SPLITS:
        f = sorted(data.glob(f"{s}_[0-9]*_procedural.npz"))
        if not f:
            continue
        d = np.load(f[0])
        tiles = []
        for i in range(per_split):
            im = cv2.cvtColor(d["images"][i], cv2.COLOR_RGB2BGR).copy()
            for k, c in enumerate(d["corners"][i]):
                cv2.circle(im, tuple(int(round(v)) for v in c), 3, (0, 255, 0) if k < 2 else (255, 0, 255), 1)
            cv2.putText(im, s, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            tiles.append(im)
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def course_analysis(ckpt: Path, data: Path, fig: Path | None = None) -> dict:
    """Why the network fails on the `course` split: does it put corners on another gate?

    The course gates have fixed colours, so the colour detector of gate_pose.py finds each other gate.
    For each image: the mean corner error, whether a second gate is visible (detected), its size relative to
    the target, and how many predicted corners lie within 5 px of a corner of that other gate.
    """
    import cv2
    import torch

    from integrations.drone_mujoco.perception import gate_pose
    from integrations.drone_mujoco.perception.export_onnx import load
    from integrations.drone_mujoco.perception.train_keypoints import predict

    import torch.nn.functional as F

    from integrations.drone_mujoco.perception.keypoint_net import STRIDE, normalize

    model, _ = load(ckpt)
    d = np.load(sorted(data.glob("course_*_procedural.npz"))[0])
    with torch.no_grad():
        pred = predict(model, torch.from_numpy(d["images"]))
    err = np.linalg.norm(pred - d["corners"], axis=-1).mean(1)
    # the softmax heatmaps of the failing images: where does the probability mass sit?
    bad_idx = np.where(err > 10)[0]
    with torch.no_grad():
        x = normalize(torch.from_numpy(d["images"][bad_idx]))
        h = model.heatmaps(x).float()
        nb, k, hh, ww = h.shape
        prob = F.softmax(h.reshape(nb, k, -1) * model.beta.float(), -1).reshape(nb, k, hh, ww).numpy()
    gy, gx = np.mgrid[0:hh, 0:ww]
    cell_u, cell_v = (gx + 0.5) * STRIDE - 0.5, (gy + 0.5) * STRIDE - 0.5

    def size(q):
        return float(cv2.arcLength(q.astype(np.float32).reshape(-1, 1, 2), True))

    rows, mass = [], []
    for i in range(len(err)):
        hue = float(d["hue"][i])
        other = None
        for h in (0.0, 120.0, 240.0):
            if abs(h - hue) < 1:
                continue
            q = gate_pose.detect_gate(d["images"][i], h, min_area=20.0)
            if q is not None and (other is None or size(q) > size(other)):
                other = q
        on_other = 0
        rel = float("nan")
        if other is not None:
            dist = np.linalg.norm(pred[i][:, None, :] - other[None, :, :], axis=-1).min(1)
            on_other = int((dist < 5.0).sum())
            rel = size(other) / size(d["corners"][i])
        rows.append({"err": float(err[i]), "other_visible": other is not None, "other_rel_size": rel,
                     "corners_on_other": on_other})
        if err[i] > 10:
            b = int(np.where(bad_idx == i)[0][0])
            for j in range(4):
                if np.linalg.norm(pred[i, j] - d["corners"][i, j]) <= 10:
                    continue
                near = lambda pt: float(prob[b, j][np.hypot(cell_u - pt[0], cell_v - pt[1]) < 8].sum())
                mass.append((near(d["corners"][i, j]), max(near(o) for o in other) if other is not None else 0.0))
    fail = [r for r in rows if r["err"] > 10]
    ok = [r for r in rows if r["err"] <= 10]

    def frac(rs, f):
        k = sum(bool(f(r)) for r in rs)
        from integrations.drone_mujoco.perception.train_keypoints import wilson

        return {"k": k, "n": len(rs), "rate": k / max(len(rs), 1), "ci95": wilson(k, len(rs))}

    out = {"checkpoint": ckpt.name, "images": len(rows), "mean_err_px": float(err.mean()),
           "median_err_px": float(np.median(err)), "failures_gt_10px": len(fail)}
    if mass:
        mt, mo = np.array(mass).T
        out["failing_corners"] = {"corners": len(mass), "mass_within_8px_of_true_corner_median": float(np.median(mt)),
                                  "mass_within_8px_of_other_gate_corner_median": float(np.median(mo)),
                                  "both_at_least_0.2": int(((mt >= 0.2) & (mo >= 0.2)).sum())}
    for tag, rs in (("failures", fail), ("successes", ok)):
        sizes = [r["other_rel_size"] for r in rs if r["other_visible"]]
        out[tag] = {"other_gate_visible": frac(rs, lambda r: r["other_visible"]),
                    "a_corner_on_other_gate": frac(rs, lambda r: r["corners_on_other"] > 0),
                    "other_rel_size_median": float(np.median(sizes)) if sizes else None}
    if fig is not None:
        idx = np.argsort(-err)[[0, 3, 10, 30, 60, 100]]
        tiles = []
        for i in idx:
            im = cv2.cvtColor(d["images"][i], cv2.COLOR_RGB2BGR).copy()
            for k in range(4):
                cv2.circle(im, tuple(int(round(v)) for v in d["corners"][i, k]), 4, (0, 255, 0), 1)
                cv2.drawMarker(im, tuple(int(round(v)) for v in pred[i, k]), (255, 0, 255), cv2.MARKER_CROSS, 8, 1)
            cv2.putText(im, "error %.1f px" % err[i], (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            tiles.append(im)
        cv2.imwrite(str(fig), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, nargs="+", required=True,
                    help="run folders with sweep/ and onnx/; the runs of all folders are pooled by name")
    ap.add_argument("--onnx", type=Path, nargs="*", default=[],
                    help="export folders (with gate_keypoints.json); each gives results/onnx_FOLDER.json")
    ap.add_argument("--baseline", type=Path, default=None, help="classical_baseline.json of the train_keypoints baseline")
    ap.add_argument("--cv", type=Path, required=True, help="folder with geometry, calibration, features, gate_pose")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=None, help="folder of the keypoint splits, for the sample figure")
    args = ap.parse_args()
    out = args.out
    (out / "figures").mkdir(parents=True, exist_ok=True)
    geo = json.loads((args.cv / "geometry.json").read_text())
    (out / "geometry.json").write_text(json.dumps(geo, indent=1))
    cal = json.loads((args.cv / "calibration.json").read_text())
    cal_small = {k: v for k, v in cal.items() if k != "rows"}
    (out / "calibration.json").write_text(json.dumps(cal_small, indent=1))
    fig_calibration(cal, out / "figures" / "calibration.png")
    ft = json.loads((args.cv / "features.json").read_text())
    ft_small = {k: v for k, v in ft.items() if k not in ("rows",)}
    ft_small["gate_face"] = {"noise_px": ft["gate_face"]["noise_px"], "cases": len(ft["gate_face"]["rows"])}
    (out / "features.json").write_text(json.dumps(ft_small, indent=1))
    fig_features(ft, out / "figures" / "features.png")
    gp = json.loads((args.cv / "gate_pose.json").read_text())
    gp_small = {k: v for k, v in gp.items() if k not in ("rows", "flight_rows")}
    (out / "gate_pose.json").write_text(json.dumps(gp_small, indent=1))
    fig_gate_pose(gp, out / "figures" / "gate_pose.png")
    sweeps = [r / "sweep" for r in args.run if (r / "sweep" / "runs").exists()]
    if sweeps:
        ks = keypoint_summary(sweeps)
        (out / "keypoints.json").write_text(json.dumps(ks, indent=1))
        fig_learning_curves(ks, out / "figures" / "learning_curves.png")
        fig_size_sweep(ks, out / "figures" / "size_sweep.png")
        fig_optim(ks, out / "figures" / "optimizer.png")
    for r in args.run:
        if (r / "sweep" / "classical_baseline.json").exists():
            (out / "classical_baseline.json").write_text((r / "sweep" / "classical_baseline.json").read_text())
        if (r / "bench" / "bench.json").exists():
            (out / "bench.json").write_text((r / "bench" / "bench.json").read_text())
    if args.baseline is not None:
        (out / "classical_baseline.json").write_text(args.baseline.read_text())
    for d in args.onnx:
        (out / f"onnx_{d.name}.json").write_text((d / "gate_keypoints.json").read_text())
    if args.data is not None:
        fig_data(args.data, out / "figures" / "data_splits.jpg")
        ckpts = {}
        for n in ("size_n16000_pre_s0", "size_n16000_scratch_s0", "hue_n16000_fullhue_s0", "size_n64000_pre_s0",
                  "size_n64000_scratch_s0", "near_n16000_pre_s0", "near_n16000_scratch_s0"):
            found = [r / "sweep" / "checkpoints" / f"{n}.pt" for r in args.run
                     if (r / "sweep" / "checkpoints" / f"{n}.pt").exists()]
            if found:
                ckpts[n] = found[0]
        if ckpts:
            figs = {"size_n16000_pre_s0": "course_failures.jpg", "near_n16000_pre_s0": "course_failures_near.jpg"}
            ca = {n: course_analysis(p, args.data, out / "figures" / figs[n] if n in figs else None)
                  for n, p in ckpts.items()}
            (out / "course_analysis.json").write_text(json.dumps(ca, indent=1))
    print("written to", out)


if __name__ == "__main__":
    main()
