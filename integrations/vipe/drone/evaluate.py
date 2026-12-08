"""Measure ViPE, the lesson BA and feature tracks against the exact ground truth of the drone videos.

    $PY -m integrations.vipe.drone.evaluate lesson  --videos V --out E [--workers N]   # lesson BA + feature tracks
    $PY -m integrations.vipe.drone.evaluate vipe    --videos V --runs R --out E [--workers N]
    $PY -m integrations.vipe.drone.evaluate summary --videos V --runs R --out E --result FILE [--gpu-log CSV]

$PY is the Python of the ViPE environment (OpenEXR, OpenCV, SciPy). V holds the videos of render.py, R the runs
of run_vipe.py. E gets one JSON file for each video: E/lesson/NAME.json and E/vipe/NAME.json. The summary
writes the results file of the lesson: a mean and a 95 % t interval for each cell (variant x motion x setting),
the paired effect of the texture, the runtime, the GPU memory and the throughput of each runner phase. The
records of the single videos go next to it, into FILE_videos.json.
Protocol: gt_metrics.py.
"""

from __future__ import annotations

import os

# One BLAS thread for each worker process: set before NumPy loads, so the imports below come late.
# ruff: noqa: E402
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import datetime as dt
import json
import multiprocessing as mp
import re
import time
import zipfile
from pathlib import Path

import numpy as np

from integrations.vipe.drone import gt_metrics as G

SETTINGS = ("dense", "fixedK", "gtK")
VARIANTS = ("plain", "textured")
MOTIONS = ("ppo", "yaw", "forward", "sideways", "hover")
LOG_TIME = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) - vipe - INFO - (Processing|Finished processing) ")


def load_gt(folder: Path) -> dict:
    z = np.load(folder / "gt.npz")
    return {k: z[k] for k in z.files}


def read_depth_zip(path: Path) -> dict[int, np.ndarray]:
    """Frame number -> depth (H, W) float32 from the zipped EXR files of ViPE (channel Z, half floats)."""
    import Imath
    import OpenEXR

    out = {}
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            with z.open(name) as f:
                exr = OpenEXR.InputFile(f)
                dw = exr.header()["dataWindow"]
                w, h = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
                raw = exr.channel("Z", Imath.PixelType(Imath.PixelType.HALF))
                out[int(Path(name).stem)] = np.frombuffer(raw, np.float16).reshape(h, w).astype(np.float32)
    return out


def processing_seconds(log: Path) -> float | None:
    """Time from "Processing NAME" to "Finished processing NAME" in the ViPE log: the run without model loading."""
    stamps = {}
    if not log.exists():
        return None
    for line in log.read_text(errors="replace").splitlines():
        m = LOG_TIME.match(line)
        if m:
            stamps[m.group(2)] = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f")
    if len(stamps) < 2:
        return None
    return (stamps["Finished processing"] - stamps["Processing"]).total_seconds()


# ---------------------------------------------------------------------------------------------------- lesson


def _lesson_one(args) -> dict:
    folder, out = map(Path, args)
    meta = json.loads((folder / "meta.json").read_text())
    dst = out / "lesson" / f"{meta['name']}.json"
    if dst.exists():
        return json.loads(dst.read_text())
    from integrations.vipe.drone import features, lesson_ba

    gt = load_gt(folder)
    depth = gt["depth"].astype(np.float32)
    start = time.time()
    scene = lesson_ba.build_scene(gt["c2w"], depth, gt["K"], float(gt["zfar"]), seed=meta["seed"])
    rec = {"name": meta["name"], "variant": meta["variant"], "motion": meta["motion"], "seed": meta["seed"]}
    rec["lesson_ba"] = lesson_ba.run(scene)
    rec["lesson_ba"]["seconds"] = round(time.time() - start, 2)
    rec["tracks"] = features.track_stats(str(folder / f"{meta['name']}.mp4"), gt["c2w"], gt["K"], depth, float(gt["zfar"]))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(rec, indent=1))
    return rec


# ---------------------------------------------------------------------------------------------------- vipe


def _vipe_setting(folder: Path, name: str, setting: str, gt: dict, meta: dict) -> dict:
    run = folder / setting
    rec: dict = {"present": (run / "run.json").exists()}
    if not rec["present"]:
        return rec
    rj = json.loads((run / "run.json").read_text())
    rec.update(exit_code=rj["exit_code"], seconds=rj["seconds"], peak_gpu_mib=rj.get("peak_gpu_mib"),
               phase=rj.get("phase"), processing_s=processing_seconds(run / "run.log"))
    pose_f, intr_f = run / "pose" / f"{name}.npz", run / "intrinsics" / f"{name}.npz"
    if rj["exit_code"] != 0 or not pose_f.exists() or not intr_f.exists():
        rec["ok"] = False
        return rec
    rec["ok"] = True
    pose, intr = np.load(pose_f), np.load(intr_f)
    inds = pose["inds"].astype(int)
    est = pose["data"].astype(np.float64)
    gt_c2w = gt["c2w"][inds]
    rec["frames"] = len(inds)
    f_true = float(gt["K"][0])
    fx = intr["data"][:, 0].astype(np.float64)
    rec["focal_px"] = float(np.mean(fx))
    rec["focal_err_pct"] = G.focal_error_pct(rec["focal_px"], f_true)
    from integrations.vipe import metrics as M

    rec["fov_err_deg"] = M.focal_error_deg(rec["focal_px"], f_true, meta["height"])
    rec.update(G.trajectory_errors(est, gt_c2w))
    if rec["processing_s"]:
        rec["frames_per_s"] = rec["frames"] / rec["processing_s"]
    depth_f = run / "depth" / f"{name}.zip"
    if setting == "dense" and depth_f.exists():
        pred = read_depth_zip(depth_f)
        gt_d = gt["depth"]
        frames = []
        for k, d in sorted(pred.items()):
            if k >= len(gt_d):
                continue
            g = gt_d[k].astype(np.float32)
            if d.shape != g.shape:
                rec["depth_resized"] = True
                ys = (np.arange(g.shape[0]) * d.shape[0] / g.shape[0]).astype(int)
                xs = (np.arange(g.shape[1]) * d.shape[1] / g.shape[1]).astype(int)
                d = d[ys][:, xs]
            frames.append(G.depth_frame(d, g))
        rec["depth"] = G.depth_errors(frames)
    return rec


def _vipe_one(args) -> dict:
    vfolder, runs, out = map(Path, args)
    meta = json.loads((vfolder / "meta.json").read_text())
    name = meta["name"]
    gt = load_gt(vfolder)
    rec = {"name": name, "variant": meta["variant"], "motion": meta["motion"], "seed": meta["seed"],
           "frames": meta["frames"], "fps": meta["fps"], "sky_fraction": meta["sky_fraction"],
           "gt_path_m": meta["path_length_m"]}
    for s in SETTINGS:
        try:
            rec[s] = _vipe_setting(runs / name, name, s, gt, meta)
        except Exception as e:  # noqa: BLE001  (a broken output file is a result, not a crash)
            rec[s] = {"present": True, "ok": False, "error": f"{type(e).__name__}: {e}"}
    dst = out / "vipe" / f"{name}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(rec, indent=1))
    return rec


# ---------------------------------------------------------------------------------------------------- summary


def _cells(records: list[dict], getter) -> dict:
    out = {}
    for v in VARIANTS:
        for m in MOTIONS:
            vals = [getter(r) for r in records if r["variant"] == v and r["motion"] == m]
            out[f"{v}/{m}"] = G.t_interval([x for x in vals if x is not None])
    return out


def _get(r: dict, *keys):
    for k in keys:
        if not isinstance(r, dict) or k not in r:
            return None
        r = r[k]
    return r


def _paired(records: list[dict], getter) -> dict:
    """Textured minus plain for the same flight (motion, seed): mean and t interval for each motion."""
    by = {(r["variant"], r["motion"], r["seed"]): r for r in records}
    out = {}
    for m in MOTIONS:
        diffs = []
        for (v, mm, s), r in by.items():
            if v != "plain" or mm != m or ("textured", m, s) not in by:
                continue
            a, b = getter(r), getter(by[("textured", m, s)])
            if a is not None and b is not None and np.isfinite(a) and np.isfinite(b):
                diffs.append(b - a)
        out[m] = G.t_interval(diffs)
    return out


def _gpu_phases(runs: Path, gpu_log: Path | None) -> list[dict]:
    """Throughput and GPU memory of each runner phase, from _timeline.jsonl and the nvidia-smi log."""
    tl = runs / "_timeline.jsonl"
    if not tl.exists():
        return []
    rows = [json.loads(line) for line in tl.read_text().splitlines() if line.strip()]
    samples = []
    if gpu_log and gpu_log.exists():
        with open(gpu_log) as f:
            for row in csv.reader(f):
                if len(row) < 5 or not row[1].strip().isdigit():
                    continue
                t = dt.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
                samples.append((t, int(row[1]), float(row[2].split()[0]), float(row[3].split()[0]), float(row[4].split()[0])))
    out = []
    for job in sorted({r["slurm_job"] for r in rows}):
        for phase in ("calibrate", "fill"):
            rs = [r for r in rows if r["slurm_job"] == job and r["phase"] == phase]
            if not rs:
                continue
            t0, t1 = min(r["start"] for r in rs), max(r["end"] for r in rs)
            rec = {
                "slurm_job": job, "phase": phase, "runs": len(rs), "failed": sum(r["exit_code"] != 0 for r in rs),
                "wall_s": round(t1 - t0, 1), "runs_per_min": round(60.0 * len(rs) / max(t1 - t0, 1e-9), 2),
                "per_gpu": len({(r["gpu"], r["slot"]) for r in rs}) // max(1, len({r["gpu"] for r in rs})),
                "gpus": len({r["gpu"] for r in rs}),
                "peak_gpu_mib_of_one_run": max((r["peak_gpu_mib"] or 0) for r in rs),
            }
            win = [s for s in samples if t0 <= s[0] <= t1]
            if win:
                rec["gpu_util_mean_pct"] = round(float(np.mean([s[2] for s in win])), 1)
                rec["gpu_mem_mean_pct"] = round(float(np.mean([100 * s[3] / s[4] for s in win])), 1)
                rec["gpu_mem_peak_pct"] = round(float(np.max([100 * s[3] / s[4] for s in win])), 1)
            out.append(rec)
    return out


def summary(videos: Path, runs: Path, out: Path, result: Path, gpu_log: Path | None) -> dict:
    vip = [json.loads(p.read_text()) for p in sorted((out / "vipe").glob("*.json"))]
    les = [json.loads(p.read_text()) for p in sorted((out / "lesson").glob("*.json"))]
    flights = json.loads((videos / "flights.json").read_text())
    res: dict = {
        "protocol": G.__doc__.strip(),
        "videos": len(vip),
        "flights": {k: flights[k] for k in ("ppo_tried", "ppo_success", "render_seconds")},
        "settings": {},
        "lesson_ba": {},
        "tracks": {},
        "paired_texture_effect": {},
    }
    keys = ("focal_err_pct", "ate_sim3_m", "ate_se3_m", "scale_ratio", "rpe_trans_m", "rpe_rot_deg", "rot_err_deg",
            "rot_err_fit_deg",
            "seconds", "processing_s", "frames_per_s", "peak_gpu_mib")
    for s in SETTINGS:
        cell = {k: _cells(vip, lambda r, s=s, k=k: _get(r, s, k)) for k in keys}
        cell["abs_focal_err_pct"] = _cells(vip, lambda r, s=s: abs(_get(r, s, "focal_err_pct")) if _get(r, s, "ok") else None)
        if s == "dense":
            for k in ("abs_rel", "delta1", "abs_rel_median_scaled", "depth_scale"):
                cell[f"depth_{k}"] = _cells(vip, lambda r, k=k: _get(r, "dense", "depth", k))
        cell["ok"] = {f"{v}/{m}": [int(sum(bool(_get(r, s, "ok")) for r in vip if r["variant"] == v and r["motion"] == m)),
                                    int(sum(r["variant"] == v and r["motion"] == m for r in vip))]
                      for v in VARIANTS for m in MOTIONS}
        res["settings"][s] = cell
    for k in ("focal_err_pct", "ate_sim3_m", "ate_se3_m", "scale_ratio", "rot_err_deg", "valid_flow_fraction", "seconds"):
        res["lesson_ba"][k] = _cells(les, lambda r, k=k: _get(r, "lesson_ba", k))
    res["lesson_ba"]["abs_focal_err_pct"] = _cells(les, lambda r: abs(_get(r, "lesson_ba", "focal_err_pct")))
    for k in ("corners_per_frame", "good_tracks_per_frame", "good_fraction", "corners_on_sky_fraction",
              "epe_median_px", "epe_p90_px", "epe_over_3px_fraction"):
        res["tracks"][k] = _cells(les, lambda r, k=k: _get(r, "tracks", k))
    pe = res["paired_texture_effect"]
    pe["dense_abs_focal_err_pct"] = _paired(vip, lambda r: abs(_get(r, "dense", "focal_err_pct")) if _get(r, "dense", "ok") else None)
    pe["dense_ate_sim3_m"] = _paired(vip, lambda r: _get(r, "dense", "ate_sim3_m"))
    pe["dense_depth_abs_rel"] = _paired(vip, lambda r: _get(r, "dense", "depth", "abs_rel"))
    pe["tracks_epe_median_px"] = _paired(les, lambda r: _get(r, "tracks", "epe_median_px"))
    pe["tracks_good_per_frame"] = _paired(les, lambda r: _get(r, "tracks", "good_tracks_per_frame"))
    res["gpu_phases"] = _gpu_phases(runs, gpu_log)
    res["failures"] = [{"name": r["name"], "setting": s, "exit_code": _get(r, s, "exit_code"), "error": _get(r, s, "error")}
                       for r in vip for s in SETTINGS if _get(r, s, "present") and not _get(r, s, "ok")]
    result.parent.mkdir(parents=True, exist_ok=True)
    per_video = result.with_name(result.stem + "_videos.json")
    res["per_video_file"] = per_video.name
    result.write_text(json.dumps(res, indent=1))
    per_video.write_text(json.dumps({"vipe": vip, "lesson": les}, separators=(",", ":")) + "\n")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["lesson", "vipe", "summary"])
    ap.add_argument("--videos", type=Path, required=True)
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--result", type=Path)
    ap.add_argument("--gpu-log", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    folders = sorted(p.parent for p in a.videos.glob("*/meta.json"))
    start = time.time()
    if a.command == "lesson":
        with mp.get_context("fork").Pool(a.workers) as pool:
            recs = pool.map(_lesson_one, [(str(f), str(a.out)) for f in folders], chunksize=1)
        print(f"lesson: {len(recs)} videos in {time.time() - start:.1f} s", flush=True)
    elif a.command == "vipe":
        with mp.get_context("fork").Pool(a.workers) as pool:
            recs = pool.map(_vipe_one, [(str(f), str(a.runs), str(a.out)) for f in folders], chunksize=1)
        ok = sum(bool(_get(r, s, "ok")) for r in recs for s in SETTINGS)
        print(f"vipe: {len(recs)} videos, {ok} runs evaluated, {time.time() - start:.1f} s", flush=True)
    else:
        res = summary(a.videos, a.runs, a.out, a.result, a.gpu_log)
        print(f"summary: {res['videos']} videos -> {a.result}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
