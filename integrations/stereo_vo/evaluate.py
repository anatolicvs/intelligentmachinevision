# SPDX-License-Identifier: Apache-2.0
"""Score every stereo VO run of one job against the MuJoCo truth, with the protocol of the cuVSLAM lesson (own code).

    python -m integrations.stereo_vo.evaluate --job $STEREO_VO_WS/runs/JOB --set drone \
        --src $IMV_DATA/cuvslam/drone --cuvslam integrations/cuvslam/results/cuvslam_drone.json \
        --out integrations/stereo_vo/results/stereo_vo_drone.json

Methods and where their poses come from:
  twin_vo_ba, twin_vo_pnp   JOB/twin_vo/<set>/NAME_{ba,pnp}.txt   kitti_runner with and without bundle adjustment
  twin_vo_ba_f500           JOB/twin_vo_f500/<set>/NAME_ba.txt     the same with max_stereo_factors = 500 instead of 150
  twin_vo_ros               JOB/ros/<set>/NAME.txt                  stereo_vo_node fed by kitti_reader (ROS 2 topics)
  numpy_vo_ba, numpy_vo_pnp JOB/numpy_vo/<set>/NAME_{ba,pnp}.npy   the own NumPy pipeline (numpy_vo/)
  numpy_vo_ba_f1000         JOB/numpy_vo_f1000/<set>/NAME_ba.npy   the same with max_stereo_factors = 1000
  cuvslam_stereo            SRC/NAME/est_stereo.npy                 cuVSLAM 17.0.1, saved by the cuVSLAM lesson

Every run goes through integrations.cuvslam.track.score (the longest tracked run, then
integrations.vipe.drone.gt_metrics.trajectory_errors), so all methods share one protocol. Added here:
  rpe_metric_m, rpe_metric_deg   RPE over 5 frames without any scale fit: stereo claims metric scale
  ate_start_m                    RMS position error with both paths expressed in their first frame (no fit)
  end_m                          position error of the last frame, both paths in their first frame
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess

import numpy as np

from integrations.cuvslam.track import longest_valid_run, score
from integrations.vipe.drone import gt_metrics
from integrations.vipe.drone.gt_metrics import t_interval

REPO = pathlib.Path(__file__).resolve().parents[2]
METHODS = ("twin_vo_ba", "twin_vo_pnp", "twin_vo_ba_f500", "twin_vo_ros", "numpy_vo_ba", "numpy_vo_pnp", "numpy_vo_ba_f1000",
           "cuvslam_stereo")
DRONE_MOTIONS = ("ppo", "forward", "sideways", "yaw", "hover")
VARIANTS = ("plain", "textured")
ROOM_CONDITIONS = ("rich", "light", "fast2x", "fast3x", "blur", "sparse")
KEYS = ("ate_se3_m", "ate_start_m", "end_m", "rpe_metric_m", "rpe_metric_deg", "scale_ratio", "drift_pct")


def load_kitti_txt(path: pathlib.Path, n: int) -> np.ndarray:
    """twin_vo trajectory file (frame index + 3 x 4) into (n, 4, 4); frames it does not list stay NaN."""
    out = np.full((n, 4, 4), np.nan)
    if not path.exists() or path.stat().st_size == 0:
        return out
    d = np.loadtxt(path, ndmin=2)
    idx = d[:, 0].astype(int)
    keep = (idx >= 0) & (idx < n)
    mats = np.tile(np.eye(4), (int(keep.sum()), 1, 1))
    mats[:, :3, :] = d[keep, 1:13].reshape(-1, 3, 4)
    out[idx[keep]] = mats
    return out


def extra_metrics(est: np.ndarray, gt: np.ndarray) -> dict:
    valid = np.isfinite(est).all(axis=(1, 2))
    a, b = longest_valid_run(valid)
    if b - a < 10:
        return {}
    e, g = est[a:b], gt[a:b]
    e0 = np.linalg.inv(e[0]) @ e
    g0 = np.linalg.inv(g[0]) @ g
    err = np.linalg.norm(e0[:, :3, 3] - g0[:, :3, 3], axis=1)
    r = gt_metrics.rpe(e, g, scale=1.0)
    return {"ate_start_m": float(np.sqrt(np.mean(err**2))), "end_m": float(err[-1]),
            "rpe_metric_m": r["trans_rmse_m"], "rpe_metric_deg": r["rot_mean_deg"]}


def score_run(est: np.ndarray, gt: np.ndarray) -> dict:
    with np.errstate(all="ignore"):
        finite = np.isfinite(est).all(axis=(1, 2))
        spread = np.abs(est[finite][:, :3, 3]).max() if finite.any() else np.inf
        dets = np.linalg.det(est[finite][:, :3, :3]) if finite.any() else np.array([0.0])
        if not np.isfinite(spread) or spread > 1e6 or np.abs(dets - 1.0).max() > 1e-3:
            # A diverged run (positions beyond 1000 km, or rotations that are no longer rotations):
            # the fits are not defined. Count it, score nothing.
            return {"tracked_frac": float(finite.mean()), "diverged": True}
        try:
            rec = score(est, gt)
        except (ZeroDivisionError, np.linalg.LinAlgError):   # no scale in the Sim(3) fit, or a singular pose
            return {"tracked_frac": float(finite.mean()), "diverged": True}
        rec.update(extra_metrics(est, gt))
    return rec


def condition_of(src: pathlib.Path) -> dict:
    meta = json.loads((src / "meta.json").read_text())
    c = meta["condition"]
    if "motion" in c:   # drone flight
        return {"variant": c["variant"], "motion": c["motion"], "seed": c["seed"], "cell": f"{c['motion']}/{c['variant']}"}
    return {"condition": c["name"], "seed": meta.get("seed"), "cell": c["name"]}   # room loop


def collect(job: pathlib.Path, set_name: str, src_root: pathlib.Path) -> list[dict]:
    runs = []
    for src in sorted(d for d in src_root.iterdir() if (d / "gt.npy").exists()):
        gt = np.load(src / "gt.npy")
        n = len(gt)
        cond = condition_of(src)
        cands = {
            "twin_vo_ba": job / "twin_vo" / set_name / f"{src.name}_ba.txt",
            "twin_vo_pnp": job / "twin_vo" / set_name / f"{src.name}_pnp.txt",
            "twin_vo_ba_f500": job / "twin_vo_f500" / set_name / f"{src.name}_ba.txt",
            "twin_vo_ros": job / "ros" / set_name / f"{src.name}.txt",
            "numpy_vo_ba": job / "numpy_vo" / set_name / f"{src.name}_ba.npy",
            "numpy_vo_pnp": job / "numpy_vo" / set_name / f"{src.name}_pnp.npy",
            "numpy_vo_ba_f1000": job / "numpy_vo_f1000" / set_name / f"{src.name}_ba.npy",
            "cuvslam_stereo": src / "est_stereo.npy",
        }
        for method, path in cands.items():
            if not path.exists():
                continue
            est = np.load(path) if path.suffix == ".npy" else load_kitti_txt(path, n)
            if len(est) != n:
                fixed = np.full((n, 4, 4), np.nan)
                fixed[:min(n, len(est))] = est[:n]
                est = fixed
            rec = {"sequence": src.name, "method": method, "frames": n, **cond}
            if method == "twin_vo_ros":
                # The node drops a frame when its queue is full; score the frames it wrote, as
                # third_party/Stereo_VO/twin_vo/python/evaluate_kitti.py:96-98 does.
                written = np.isfinite(est).all(axis=(1, 2))
                rec["written_frac"] = float(written.mean())
                est, gt_used = est[written], gt[written]
                rec.update(score_run(est, gt_used) if written.sum() >= 10 else {"tracked_frac": 0.0})
                runs.append(rec)
                continue
            rec.update(score_run(est, gt))
            runs.append(rec)
    return runs


def summarize(runs: list[dict], cells: list[str]) -> dict:
    out = {}
    for c in cells + ["all"]:
        out[c] = {}
        for m in METHODS:
            recs = [r for r in runs if r["method"] == m and (c == "all" or r["cell"] == c)]
            if not recs:
                continue
            entry = {"runs": len(recs), "tracked_all": int(sum(r.get("tracked_frac", 0) == 1.0 for r in recs)),
                     "diverged": int(sum(bool(r.get("diverged")) for r in recs))}
            for k in KEYS:
                entry[k] = t_interval([r.get(k, float("nan")) for r in recs])
            out[c][m] = entry
    return out


def run_log(job: pathlib.Path) -> dict:
    """Counts from the runner logs: PnP failures, window restarts, time per frame."""
    out = {}
    for name, sub in (("twin_vo", "twin_vo"), ("twin_vo_f500", "twin_vo_f500"), ("numpy_vo", "numpy_vo"),
                      ("numpy_vo_f1000", "numpy_vo_f1000"), ("ros", "ros")):
        for f in sorted((job / sub).glob("*/runs.jsonl")):
            last = {}
            for x in f.read_text().splitlines():
                if x.strip():
                    r = json.loads(x)
                    last[(r.get("sequence"), r.get("mode", r.get("method")))] = r   # a resumed job appends again
            recs = list(last.values())
            key = f"{name}/{f.parent.name}"
            errors = [r for r in recs if r.get("exit", 0) != 0 or "error" in r]
            entry = {"runs": len(recs), "errors": len(errors)}
            for field in ("pnp_failed", "restarts", "ms_per_frame", "dropped"):
                vals = [r[field] for r in recs if field in r]
                if vals:
                    entry[field + "_sum" if field != "ms_per_frame" else "ms_per_frame_median"] = (
                        float(np.median(vals)) if field == "ms_per_frame" else int(sum(vals)))
            fps = [r["frames"] / r["runner_s"] for r in recs if r.get("runner_s") and r.get("frames")]
            if fps:
                entry["ms_per_frame_median"] = float(np.median([1e3 / x for x in fps]))
            out[key] = entry
    return out


def check_cuvslam(runs: list[dict], cuvslam_json: pathlib.Path | None) -> dict:
    """The re-scored cuVSLAM runs against the numbers that the cuVSLAM lesson published."""
    if cuvslam_json is None or not cuvslam_json.exists():
        return {}
    pub = {r["sequence"]: r for r in json.loads(cuvslam_json.read_text())["runs"] if r.get("mode") == "stereo"}
    diffs = [abs(r["ate_se3_m"] - pub[r["sequence"]]["ate_se3_m"]) for r in runs
             if r["method"] == "cuvslam_stereo" and r["sequence"] in pub and "ate_se3_m" in r]
    return {"file": str(cuvslam_json.relative_to(REPO)) if cuvslam_json.is_relative_to(REPO) else cuvslam_json.name,
            "job": json.loads(cuvslam_json.read_text()).get("job"), "compared": len(diffs),
            "max_abs_diff_m": float(max(diffs)) if diffs else float("nan")}


def fmt(c: dict, scale: float = 100.0, digits: int = 2) -> str:
    if c["n"] == 0 or not math.isfinite(c["mean"]):
        return "no run"
    if c["n"] == 1 or not math.isfinite(c["lo"]):
        return f"{c['mean'] * scale:.{digits}f}"
    return f"{c['mean'] * scale:.{digits}f} [{c['lo'] * scale:.{digits}f}, {c['hi'] * scale:.{digits}f}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--job", type=pathlib.Path, required=True)
    ap.add_argument("--set", required=True, help="drone or room: the subfolder name of each method")
    ap.add_argument("--src", type=pathlib.Path, required=True, help="the cuVSLAM sequence folders (truth)")
    ap.add_argument("--cuvslam", type=pathlib.Path, help="published cuVSLAM results, for the consistency check")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--force", action="store_true", help="overwrite a results file that another job folder wrote")
    args = ap.parse_args()
    if args.out.exists() and not args.force:
        old = json.loads(args.out.read_text()).get("job")
        if old != args.job.name:
            raise SystemExit(f"{args.out} holds the results of job folder {old}, not {args.job.name}: use --force")
    runs = collect(args.job, args.set, args.src)
    if args.set == "drone":
        cells = [f"{m}/{v}" for m in DRONE_MOTIONS for v in VARIANTS]
    else:
        cells = list(ROOM_CONDITIONS)
    commit = subprocess.run(["git", "-C", str(REPO / "third_party" / "Stereo_VO"), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    result = {"job": args.job.name, "set": args.set, "twin_vo_commit": commit,
              "protocol": "integrations/cuvslam/track.py score() + extra metrics of integrations/stereo_vo/evaluate.py",
              "cuvslam_check": check_cuvslam(runs, args.cuvslam), "logs": run_log(args.job),
              "summary": summarize(runs, cells), "runs": runs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, default=float))
    print(f"{'cell':18s} " + " ".join(f"{m:>22s}" for m in METHODS))
    for c, per in result["summary"].items():
        print(f"{c:18s} " + " ".join(f"{fmt(per[m]['ate_se3_m']) if m in per else '':>22s}" for m in METHODS))
    print(json.dumps(result["cuvslam_check"]))


if __name__ == "__main__":
    main()
