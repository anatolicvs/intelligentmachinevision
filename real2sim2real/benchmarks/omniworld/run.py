"""Run the OmniWorld-Game geometry benchmark (ours, Apache-2.0).

Four steps. The first three write one JSON file for each sequence, so a stopped run continues where it stopped.

  models    VGGT-1B and DA3METRIC-LARGE under the protocol of the OmniWorld paper (appendix, "3D Geometric
            Prediction"): mono depth on the first 200 frames (scale per frame), video depth on the first
            100 frames (one scale, or one scale and shift, per sequence), camera poses of VGGT.
  poses     The photo/video path of the testbed with its own plugins, first part (CPU): capture.images ->
            poses.colmap on 100 frames (every second of the first 200).
  metric    Second part (GPU): metric.mono_depth on the same scenes, then camera error, registration, depth
            of the metric stage, and the metric scale on the scenes that have one.
  report    Means and 95 % bootstrap intervals over sequences -> real2sim2real/results/omniworld_geometry.json

    python -m real2sim2real.benchmarks.omniworld.run models   --out RUN --shard 0/4
    python -m real2sim2real.benchmarks.omniworld.run poses    --out RUN --workers 8
    python -m real2sim2real.benchmarks.omniworld.run metric   --out RUN --workers 8 --gpus 4
    python -m real2sim2real.benchmarks.omniworld.run report   --out RUN

COLMAP runs through colmap_threads.py, which sets its thread count (the reason is in that file). Each worker
has its own share of the cores, and each stage has a time limit, so one bad process cannot hold the job.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import data as D
from . import metrics as M

REPO = Path(__file__).resolve().parents[3]
VGGT_REPO, VGGT_REVISION = "facebook/VGGT-1B", "860abec7937da0a4c03c41d3c269c366e82abdf9"
MONO_FRAMES, VIDEO_FRAMES, PIPE_FRAMES = 200, 100, 100


def shard(items: list, spec: str) -> list:
    i, n = map(int, spec.split("/"))
    return items[i::n]


def gt_stack(seq: D.Sequence, ids) -> tuple[list[np.ndarray], list[np.ndarray]]:
    ds, ms = zip(*(seq.depth(i) for i in ids))
    return list(ds), list(ms)


def upsample(d: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    import torch
    import torch.nn.functional as TF
    t = torch.from_numpy(np.ascontiguousarray(d, dtype=np.float32))[None, None]
    return TF.interpolate(t, size=shape, mode="bilinear", align_corners=False)[0, 0].numpy().astype(np.float64)


def depth_report(preds, gts, masks, metric_factor: float | None) -> dict:
    """Mono metrics on all given frames, video metrics on the first VIDEO_FRAMES, metric if a factor exists."""
    out = {"mono": M.evaluate_depth(preds, gts, masks, "per_frame_median")}
    v = slice(0, VIDEO_FRAMES)
    out["video_scale"] = M.evaluate_depth(preds[v], gts[v], masks[v], "scale_l1")
    out["video_scale_shift"] = M.evaluate_depth(preds[v], gts[v], masks[v], "scale_shift_l1")
    if metric_factor:
        out["metric"] = M.evaluate_depth(preds, [g * metric_factor for g in gts], masks, "none")
        ratio = np.concatenate([p[m] / (g[m] * metric_factor) for p, g, m in zip(preds, gts, masks)])
        out["metric"]["median_pred_over_gt"] = float(np.median(ratio))
    return out


# ----------------------------------------------------------------------------------------------- models
def run_vggt(seq: D.Sequence, model, dtype) -> dict:
    import torch
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    ids = seq.frame_ids()[:MONO_FRAMES]
    paths = [str(seq.path / "image" / f"{i:06d}.png") for i in ids]
    gts, masks = gt_stack(seq, ids)
    shape = gts[0].shape
    t0 = time.time()
    mono = []
    for b in range(0, len(paths), 25):  # each frame alone: batch of 25 one-frame scenes
        imgs = load_and_preprocess_images(paths[b:b + 25]).to("cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
            pred = model(imgs[:, None])
        mono += [upsample(d[0, ..., 0].float().cpu().numpy(), shape) for d in pred["depth"]]
    t_mono = time.time() - t0
    imgs = load_and_preprocess_images(paths[:VIDEO_FRAMES]).to("cuda")
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        pred = model(imgs[None])
    torch.cuda.synchronize()
    t_video = time.time() - t0
    video = [upsample(d[..., 0].float().cpu().numpy(), shape) for d in pred["depth"][0]]
    extr, _ = pose_encoding_to_extri_intri(pred["pose_enc"], imgs.shape[-2:])
    w2c = np.tile(np.eye(4), (VIDEO_FRAMES, 1, 1))
    w2c[:, :3, :] = extr[0].float().cpu().numpy()
    c2w = np.linalg.inv(w2c)
    gt_c2w = seq.poses_c2w()[ids[:VIDEO_FRAMES]]
    res = {"mono": M.evaluate_depth(mono, gts, masks, "per_frame_median"),
           "video_scale": M.evaluate_depth(video, gts[:VIDEO_FRAMES], masks[:VIDEO_FRAMES], "scale_l1"),
           "video_scale_shift": M.evaluate_depth(video, gts[:VIDEO_FRAMES], masks[:VIDEO_FRAMES], "scale_shift_l1"),
           "poses": {**M.trajectory_errors(c2w, gt_c2w), "gt_path_length": path_length(gt_c2w)},
           "seconds": {"mono_200": t_mono, "video_100": t_video}, "input_hw": list(imgs.shape[-2:])}
    res["poses"]["ate_over_path"] = res["poses"]["ate"] / max(res["poses"]["gt_path_length"], 1e-12)
    return res


def run_da3(seq: D.Sequence, factor: float | None) -> dict:
    sys.path.insert(0, str(REPO))
    from real2sim2real.plugins.metric_mono import DA3_REVISION, metric_depths
    ids = seq.frame_ids()[:MONO_FRAMES]
    gts, masks = gt_stack(seq, ids)
    K = seq.intrinsics()[ids]
    t0 = time.time()
    preds = metric_depths([seq.image(i) for i in ids], K, 504, DA3_REVISION)
    sec = time.time() - t0
    preds = [p.astype(np.float64) if p.shape == g.shape else upsample(p, g.shape) for p, g in zip(preds, gts)]
    return {**depth_report(preds, gts, masks, factor), "seconds": {"mono_200": sec}, "process_res": 504}


def path_length(c2w: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(c2w[:, :3, 3], axis=0), axis=1).sum())


def models(out: Path, spec: str) -> None:
    import torch
    sys.path.insert(0, str(REPO / "third_party/vggt"))
    from vggt.models.vggt import VGGT
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    factors = D.metric_scales()
    model = VGGT.from_pretrained(VGGT_REPO, revision=VGGT_REVISION).to("cuda").eval()
    for seq in shard(D.sequences(), spec):
        for name, fn in (("vggt", lambda s: run_vggt(s, model, dtype)), ("da3_metric", lambda s: run_da3(s, factors.get(s.uid)))):
            f = out / name / f"{seq.name}.json"
            if f.exists():
                continue
            f.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            r = fn(seq)
            r["wall_s"] = time.time() - t0
            r["gpu"] = torch.cuda.get_device_name()
            f.write_text(json.dumps(r, indent=1) + "\n")
            print(f"[models] {name} {seq.name} mono {r['mono']['abs_rel']:.3f} {time.time() - t0:.0f} s", flush=True)


# --------------------------------------------------------------------------------------------- pipeline
CHAIN = {"poses": ("capture.images", "poses.colmap"), "metric": ("metric.mono_depth",)}
STAGE_TIMEOUT_S, ATTEMPTS = 3600, 2
MAX_COLMAP_THREADS = 16


def core_shares(cores: list[int], workers: int) -> list[list[int]]:
    """Split the usable cores into one block for each worker (at least one core each)."""
    return [cores[i * len(cores) // workers:(i + 1) * len(cores) // workers] or [cores[i % len(cores)]]
            for i in range(workers)]


def start_worker(slots) -> None:
    """Pool initializer: a private block of cores, one OpenBLAS thread, one GPU. Child processes inherit all three."""
    cores, gpu = slots.get()
    os.sched_setaffinity(0, cores)
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS=str(len(cores)), CUDA_VISIBLE_DEVICES=str(gpu))


def colmap_spec(threads: int):
    """The poses.colmap plugin of the registry with the entry of colmap_threads.py, a thread count and the lens
    model of the published numbers."""
    from dataclasses import replace

    from real2sim2real.core.registry import Registry
    spec = Registry.load().get("poses.colmap")
    return replace(spec, entry="real2sim2real.benchmarks.omniworld.colmap_threads:run",
                   defaults={**spec.defaults, "camera_model": "PINHOLE", "num_threads": threads})


def run_stage(run, attempts: int = ATTEMPTS) -> dict:
    """Call run() up to `attempts` times. A stage that still fails is a benchmark result, not a crash.

    A stage that hit the time limit also gets its second try: COLMAP draws at random, and one scene of the
    reported run needed more than an hour in the first try and 15 minutes in the second."""
    errors: list[str] = []
    for _ in range(attempts):
        t0 = time.time()
        try:
            r = run()
            return {"ok": True, "seconds": time.time() - t0, "result": r, "failed_attempts": errors}
        except Exception as e:
            errors.append(repr(e)[:500])
    return {"ok": False, "seconds": time.time() - t0, "error": errors[-1], "failed_attempts": errors}


def scene_of(out: Path, seq: D.Sequence):
    from real2sim2real.core.bundle import SceneBundle
    root = out / "pipeline_scenes" / seq.name
    b = SceneBundle(root)
    if not b.manifest_path.exists():
        b.create(meta={"source": f"OmniWorld-Game benchmark {seq.name}"})
    return b


def sampled_frames() -> np.ndarray:
    """The first 200 frames, every second one: the frames with ground truth."""
    return np.linspace(0, MONO_FRAMES - 1, PIPE_FRAMES).round().astype(int)


def pipeline_one(seq_path: str, out: str, step: str) -> str:
    """Run the stages of one step on one sequence. pipeline_stages/ keeps what is done; a failure ends the chain."""
    from real2sim2real.core import dispatch
    uid, split = Path(seq_path).name.split("_split-")
    seq = D.Sequence(Path(seq_path), uid, int(split))
    b = scene_of(Path(out), seq)
    state_file = Path(out) / "pipeline_stages" / f"{seq.name}.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    stages = json.loads(state_file.read_text()) if state_file.exists() else {}
    frames = b.root.parent / f"{seq.name}_frames"
    frames.mkdir(parents=True, exist_ok=True)
    for k, i in enumerate(sampled_frames()):
        link = frames / f"{k:06d}.png"
        if not link.is_symlink():
            link.symlink_to(seq.path / "image" / f"{i:06d}.png")
    params = {"capture.images": {"path": str(frames), "max_frames": PIPE_FRAMES}}
    for plugin in CHAIN[step]:
        if any(not v["ok"] for v in stages.values()):
            break
        if plugin not in stages:
            spec = colmap_spec(min(len(os.sched_getaffinity(0)), MAX_COLMAP_THREADS)) if plugin == "poses.colmap" else plugin
            stages[plugin] = run_stage(lambda: dispatch.run(b, spec, params.get(plugin, {}), timeout=STAGE_TIMEOUT_S))
            state_file.write_text(json.dumps(stages, indent=1, default=float) + "\n")
    if step == "metric":
        f = Path(out) / "pipeline" / f"{seq.name}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(evaluate_scene(seq, b, stages), indent=1, default=float) + "\n")
    return f"{seq.name} " + " ".join(f"{p}={'ok' if v['ok'] else 'failed'}:{v['seconds']:.0f}s" for p, v in stages.items())


def evaluate_scene(seq: D.Sequence, b, stages: dict) -> dict:
    """Camera, depth and scale errors of the finished stages against the ground truth."""
    from real2sim2real.plugins.poses import read_cameras
    sampled = sampled_frames()
    res: dict = {"sampled_gt_frames": sampled.tolist(), "stages": stages, "poses": {"registered": 0}}
    gt_all = seq.poses_c2w()
    factor = D.metric_scales().get(seq.uid)
    if stages.get("poses.colmap", {}).get("ok"):
        cams = read_cameras(b.stage_dir("poses", "poses.colmap") / "cameras.json")
        idx = sampled[cams["index"]]
        c2w = np.linalg.inv(cams["T_cw"])
        gt = gt_all[idx]
        e = M.trajectory_errors(c2w, gt)
        e["gt_path_length"] = path_length(gt)
        e["ate_over_path"] = e["ate"] / max(e["gt_path_length"], 1e-12)
        e["registered"] = int(len(idx))
        e["focal_px_colmap"] = float(cams["K"][0, 0, 0])
        e["focal_px_gt_range"] = [float(seq.intrinsics()[idx, 0, 0].min()), float(seq.intrinsics()[idx, 0, 0].max())]
        res["poses"] = e
    if res["stages"].get("metric.mono_depth", {}).get("ok"):
        mdir = b.stage_dir("metric", "metric.mono_depth")
        cams = read_cameras(mdir / "cameras.json")
        idx = sampled[cams["index"]]
        if factor:  # metric cameras against metric ground truth: the scale should be 1
            gt_m = gt_all[idx].copy()
            gt_m[:, :3, 3] *= factor
            e = M.trajectory_errors(np.linalg.inv(cams["T_cw"]), gt_m)
            res["metric_scale"] = {"factor_m_per_unit": factor, "sim3_scale_gt_over_pred": e["sim3_scale"],
                                   "scale_error": 1.0 / e["sim3_scale"] - 1.0, "ate_m": e["ate"]}
        from PIL import Image
        preds, gts, masks = [], [], []
        for k, i in zip(cams["index"], idx):
            png = mdir / "depth" / f"Depth_{k + 1:06d}.png"
            if png.exists():
                g, m = seq.depth(int(i))
                p = np.asarray(Image.open(png), np.float64) / 1000.0
                if p.shape != g.shape:
                    p = upsample(p, g.shape)
                m = m & (p > 0)
                preds.append(p), gts.append(g), masks.append(m)
        if preds:
            res["depth"] = {"mono": M.evaluate_depth(preds, gts, masks, "per_frame_median"),
                            "sequence_scale": M.evaluate_depth(preds, gts, masks, "scale_l1"),
                            "frames": len(preds)}
            if factor:
                res["depth"]["metric"] = M.evaluate_depth(preds, [g * factor for g in gts], masks, "none")
    return res


def pipeline(out: Path, spec: str, workers: int, gpus: int, step: str) -> None:
    seqs = shard(D.sequences(), spec)
    ctx = multiprocessing.get_context("spawn")
    slots = ctx.Queue()
    for i, cores in enumerate(core_shares(sorted(os.sched_getaffinity(0)), workers)):
        slots.put((cores, i % max(gpus, 1)))
    failed = 0
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=start_worker, initargs=(slots,)) as pool:
        futs = {pool.submit(pipeline_one, str(s.path), str(out), step): s.name for s in seqs}
        for fu in as_completed(futs):
            try:
                print(f"[{step}]", fu.result(), flush=True)
            except Exception as e:  # an error of the runner itself: report it, finish the others, exit 1
                failed += 1
                print(f"[{step}] {futs[fu]} RUNNER ERROR {e!r}", flush=True)
    if failed:
        raise SystemExit(f"[{step}] {failed} sequences with a runner error")


# ----------------------------------------------------------------------------------------------- report
def bootstrap(x: list[float], n: int = 10000, seed: int = 0) -> dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if x.size == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, x.size)).mean(1)
    return {"mean": float(x.mean()), "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "median": float(np.median(x)), "n": int(x.size)}


def get(d: dict, path: str):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


GOOD_POSES = {"min_registered": 95, "max_ate_over_path": 0.01}


def good_poses(p: dict | None) -> bool:
    """True when COLMAP placed at least 95 of 100 frames and the path error is under 1 % of the path length."""
    return bool(p) and p.get("registered", 0) >= GOOD_POSES["min_registered"] \
        and p.get("ate_over_path", 1.0) < GOOD_POSES["max_ate_over_path"]


def repeat_poses(first: dict[str, dict], repeat: Path) -> dict:
    """COLMAP poses of a second run (folder `repeat`) against the first: how far does the outcome depend on chance?"""
    from real2sim2real.core.bundle import SceneBundle
    pairs = {}
    for seq in D.sequences():
        f = repeat / "pipeline_stages" / f"{seq.name}.json"
        stages = json.loads(f.read_text()) if f.exists() else {}
        if seq.name not in first or "poses.colmap" not in stages:
            continue
        stages.pop("metric.mono_depth", None)
        b = SceneBundle(repeat / "pipeline_scenes" / seq.name)
        pairs[seq.name] = (get(first[seq.name], "poses"), evaluate_scene(seq, b, stages)["poses"])
    a, b = ({n for n, v in pairs.items() if good_poses(v[i])} for i in (0, 1))
    return {"scenes": len(pairs), "good_in_both": len(a & b), "good_in_first_only": sorted(a - b),
            "good_in_repeat_only": sorted(b - a), "good_in_neither": len(pairs) - len(a | b),
            "crashed_attempts_in_repeat": sum(len(v.get("failed_attempts", [])) for f in (repeat / "pipeline_stages").glob("*.json")
                                              for v in json.loads(f.read_text()).values())}


def report(out: Path, dest: Path, repeat: Path | None = None) -> dict:
    rows = {m: {f.stem: json.loads(f.read_text()) for f in sorted((out / m).glob("*.json"))}
            for m in ("vggt", "da3_metric", "pipeline")}
    keys = {
        "vggt": ["mono.abs_rel", "mono.delta_1_25", "video_scale.abs_rel", "video_scale.delta_1_25",
                 "video_scale_shift.abs_rel", "video_scale_shift.delta_1_25", "poses.ate_over_path",
                 "poses.rpe_rot_deg", "seconds.video_100"],
        "da3_metric": ["mono.abs_rel", "mono.delta_1_25", "video_scale.abs_rel", "video_scale.delta_1_25",
                       "video_scale_shift.abs_rel", "video_scale_shift.delta_1_25", "metric.abs_rel",
                       "metric.delta_1_25", "metric.median_pred_over_gt", "seconds.mono_200"],
        "pipeline": ["poses.registered", "poses.ate_over_path", "poses.rpe_rot_deg", "depth.mono.abs_rel",
                     "depth.sequence_scale.abs_rel", "depth.sequence_scale.delta_1_25", "depth.metric.abs_rel",
                     "metric_scale.scale_error"],
    }
    summary = {m: {k: bootstrap([get(r, k) for r in rows[m].values()]) for k in keys[m]} for m in keys}
    stage_ok = {p: sum(1 for r in rows["pipeline"].values() if r["stages"].get(p, {}).get("ok")) for p in
                ("capture.images", "poses.colmap", "metric.mono_depth")}
    paper = {"source": "OmniWorld paper (arXiv 2509.12201 v1), Table benchmark_mono_video_depth, 18 test sequences",
             "VGGT": {"mono_abs_rel": 0.531, "mono_delta": 0.554, "video_scale_abs_rel": 0.440, "video_scale_delta": 0.625,
                      "video_scale_shift_abs_rel": 0.194, "video_scale_shift_delta": 0.755, "fps": 18.75},
             "MoGe-2": {"mono_abs_rel": 0.401, "mono_delta": 0.589}}
    worst = sorted((get(r, "mono.abs_rel") for r in rows["vggt"].values()), reverse=True)[:18]
    per_scene = {n: {"registered": get(r, "poses.registered"), "ate_over_path": get(r, "poses.ate_over_path"),
                     "rpe_rot_deg": get(r, "poses.rpe_rot_deg"), "depth_sequence_abs_rel": get(r, "depth.sequence_scale.abs_rel"),
                     "scale_error": get(r, "metric_scale.scale_error"),
                     "focal_ratio_gt_max_over_min": (lambda f: f[1] / f[0] if f else None)(get(r, "poses.focal_px_gt_range")),
                     "failed_stage": next((p for p, v in r["stages"].items() if not v["ok"]), None),
                     "colmap_seconds": r["stages"].get("poses.colmap", {}).get("seconds")}
                 for n, r in rows["pipeline"].items()}
    crashes = sum(len(v.get("failed_attempts", [])) for r in rows["pipeline"].values()
                  for v in r["stages"].values() if v["ok"])
    res = {"dataset": {"repo": "InternRobotics/OmniWorld", "revision": "4e34897a2fcf8e1cc44b1ae8d2bbd0188c8f2841",
                       "subset": "benchmark/geometric_prediction", "license": "CC BY-NC-SA 4.0",
                       "sequences": {m: len(v) for m, v in rows.items()}},
           "protocol": {"mono": f"first {MONO_FRAMES} frames, median scale per frame",
                        "video": f"first {VIDEO_FRAMES} frames, one L1 scale (or scale and shift) per sequence",
                        "pipeline": f"{PIPE_FRAMES} frames (every second of the first {MONO_FRAMES}): capture.images, poses.colmap, metric.mono_depth",
                        "intervals": "95 % bootstrap over sequences (10,000 resamples, seed 0)"},
           "models": {"vggt": f"{VGGT_REPO}@{VGGT_REVISION}", "da3_metric": "depth-anything/DA3METRIC-LARGE (pipeline pin)"},
           "summary": summary, "pipeline_stage_ok": stage_ok, "pipeline_retries": crashes, "pipeline_per_scene": per_scene,
           "pipeline_good_poses": {**GOOD_POSES, "scenes": sum(good_poses(r.get("poses")) for r in rows["pipeline"].values()),
                                   "of": len(rows["pipeline"])},
           **({"colmap_repeat": repeat_poses(rows["pipeline"], repeat)} if repeat else {}),
           "vggt_mono_abs_rel_mean_of_18_worst": float(np.mean(worst)) if worst else None, "paper": paper,
           "run": json.loads((out / "run_info.json").read_text()) if (out / "run_info.json").exists() else {}}
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=1) + "\n")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["models", "poses", "metric", "report"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--dest", type=Path, default=REPO / "real2sim2real/results/omniworld_geometry.json")
    ap.add_argument("--repeat", type=Path, help="report only: a second run folder, to compare its COLMAP poses")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.step == "models":
        models(a.out, a.shard)
    elif a.step in CHAIN:
        pipeline(a.out, a.shard, a.workers, a.gpus, a.step)
    else:
        print(json.dumps(report(a.out, a.dest, a.repeat)["summary"], indent=1))


if __name__ == "__main__":
    main()
