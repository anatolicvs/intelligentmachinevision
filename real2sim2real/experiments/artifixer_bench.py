"""ArtiFixer benchmark: base 3DGUT splat against ArtiFixer, ArtiFixer3D and ArtiFixer3D+ on held-out photos.

Two scenes (`--dataset`):
- eyeful (default): the Eyeful Tower kitchen split of the SpAItial comparison (`experiments/spaitial_bench.py`):
  train = rig cameras 16, 18, 19, 20, 21 at every 10th shot (160 photos); test = rig camera 17 at all 318 shots.
  Poses from the COLMAP model of the Eyeful Tower release (metres).
- mipnerf360: one Mip-NeRF 360 scene (default counter): test = every 8th photo; train = 9 other photos by farthest
  point sampling of the camera centres (the 9-view setting of the ArtiFixer paper, Table 2, with our own selection).
  Metric scale from the metric.mono_depth stage of the real2sim2real scene of the same photos (Depth Anything 3).
The test photos never enter any training step.

Stages (one command each, `python -m real2sim2real.experiments.artifixer_bench STAGE ...`):

    scene    gsplat env (CPU): resample all photos to one shared pinhole camera (plugins/artifixer_scene.py),
             write images.bin in the order train, then test; triangulate start points from the 160 train photos
             at their known poses (pycolmap SIFT, exhaustive matching, triangulation with fixed poses).
    prep     ArtiFixer container (GPU): upstream scene preparation: 3DGUT splat (10,000 steps), renders of all
             frames, caption (Qwen3-VL-4B), split.json. Metric scale 1.0 for Eyeful (metric poses); for Mip-NeRF 360
             the Depth Anything 3 scale of real2sim2real (the MoGe-2 weights of the upstream phase are gone).
    fix      container (GPU): ArtiFixer on the held-out frames (`--render_trajectory val_frames`).
    distill  container (GPU): ArtiFixer3D: a new 3DGUT splat from anchors + ArtiFixer frames, then renders.
    plus     container (GPU): ArtiFixer3D+: ArtiFixer on the ArtiFixer3D renders.
    eval     container (GPU or CPU): PSNR, SSIM (upstream model_eval/image_metrics.py) and LPIPS (AlexNet,
             upstream model_eval/lpipsPytorch) of every method on the test frames -> one JSON file.

The ArtiFixer weights are under the NVIDIA OneWay Noncommercial License (research use); this script downloads
nothing. Run `bash real2sim2real/envs/artifixer.sh` first.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ARTIFIXER_DIR = REPO / "third_party" / "ArtiFixer"
TRAIN_CAMERAS = ("16", "18", "19", "20", "21")
TEST_CAMERA = "17"
TRAIN_SHOT_STRIDE = 10


def imv_data() -> Path:
    return Path(os.environ.get("IMV_DATA", str(Path.home() / "imv_data")))


# ---------------------------------------------------------------- split (pure functions, tested on the CPU)

def shot_of(name: str) -> int:
    """'16_DSC0091.jpg' -> 91 (the DSC number; shots of the rig are 9 numbers apart)."""
    return int(Path(name).stem.split("_DSC")[1])


def camera_of(name: str) -> str:
    return Path(name).stem.split("_")[0]


def eyeful_split(names: list[str]) -> tuple[list[str], list[str]]:
    """Train and test names in benchmark order.

    Train: the TRAIN_CAMERAS at every TRAIN_SHOT_STRIDE-th shot of the sorted shot list, ordered by shot, then
    camera. Test: all shots of TEST_CAMERA, ordered by shot (one smooth path, one held-out segment).
    """
    shots = sorted({shot_of(n) for n in names if camera_of(n) == TEST_CAMERA})
    keep = set(shots[::TRAIN_SHOT_STRIDE])
    train = [n for n in names if camera_of(n) in TRAIN_CAMERAS and shot_of(n) in keep]
    train.sort(key=lambda n: (shot_of(n), camera_of(n)))
    test = sorted((n for n in names if camera_of(n) == TEST_CAMERA), key=shot_of)
    return train, test


def farthest_point_order(centres: np.ndarray, k: int, first: int = 0) -> list[int]:
    """k indices by farthest point sampling of camera centres, starting at `first` (deterministic)."""
    centres = np.asarray(centres, float)
    pick = [first]
    d = np.linalg.norm(centres - centres[first], axis=1)
    while len(pick) < min(k, len(centres)):
        nxt = int(np.argmax(d))
        pick.append(nxt)
        d = np.minimum(d, np.linalg.norm(centres - centres[nxt], axis=1))
    return pick


def mipnerf_split(names: list[str], centres: np.ndarray, n_train: int, test_every: int = 8):
    """Mip-NeRF 360 rule: every 8th photo (sorted by name) is a test photo. Train: n_train of the other photos by
    farthest point sampling of the camera centres, starting at the first one. Both lists sorted by name."""
    order = np.argsort(names)
    names = [names[i] for i in order]
    centres = np.asarray(centres)[order]
    test = [n for i, n in enumerate(names) if i % test_every == 0]
    rest = [i for i in range(len(names)) if i % test_every != 0]
    pick = farthest_point_order(centres[rest], n_train)
    train = sorted(names[rest[j]] for j in pick)
    return train, test


# ---------------------------------------------------------------- stage: scene (gsplat env)

def stage_scene(args) -> None:
    sys.path.insert(0, str(REPO))
    from real2sim2real.plugins import artifixer_scene as S
    from real2sim2real.plugins import colmap_bin as cb

    out = Path(args.out)
    if args.dataset == "eyeful":
        src = Path(args.eyeful)
        sparse = src / "colmap/sparse/0"
        names = sorted(p.name for p in (src / "images_4").glob("*.jpg"))
    else:
        src = Path(args.mipnerf) / args.mip_scene
        sparse = src / "sparse/0"
        names = sorted(p.name for p in (src / "images_4").glob("*.JPG"))
    cams = cb.read_cameras(sparse / "cameras.bin")
    ims = {Path(im.name).name: im for im in cb.read_images(sparse / "images.bin")}
    if args.dataset == "eyeful":
        train, test = eyeful_split(names)
    else:
        names = [n for n in names if n in ims]
        train, test = mipnerf_split(names, np.array([ims[n].centre() for n in names]), args.views)
    from PIL import Image
    views = []
    for n in train + test:
        im = ims[n]
        cam = cams[im.camera_id]
        w, h = Image.open(src / "images_4" / n).size
        K = cam.K() * np.array([[w / cam.width], [h / cam.height], [1.0]])  # COLMAP size -> images_4 size
        views.append(S.View(src / "images_4" / n, K, w, h, im.camera_from_world(), n))
    colmap = out / "colmap"
    info = S.write_scene(colmap, views, args.width, args.height)
    (out / "train_images.txt").write_text("\n".join(train) + "\n")
    (out / "test_images.txt").write_text("\n".join(test) + "\n")
    if args.dataset == "mipnerf360":
        # Nine photos around a 360 orbit share too few SIFT matches (18 triangulated points in a test run). Upstream
        # builds its sparse reconstructions from the full-scene SfM points with a subset of views
        # (data_processing/run_sparse_reconstruction.py); we do the same, but keep only points that lie inside at
        # least 2 train views.
        xyz, rgb = cb.read_points3d(sparse / "points3D.bin")
        Kc = S.shared_K(info["f"], args.width, args.height)
        seen = np.zeros(len(xyz), int)
        for v in views[:len(train)]:
            uv, z = S.project(Kc, v.camera_from_world, xyz)
            seen += (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < args.width) & (uv[:, 1] >= 0) & (uv[:, 1] < args.height)
        keep = seen >= 2
        cb.write_points3d(colmap / "sparse/0/points3D.bin", xyz[keep], rgb[keep])
        tri = {"rule": "dataset SfM points inside >= 2 train views", "points_all": int(len(xyz)),
               "points_kept": int(keep.sum())}
        xyz = xyz[keep]
    else:
        xyz, tri = triangulate_train(out, views[:len(train)], train, info, args, S, cb)
    meta = {"dataset": args.dataset, "source": str(src).replace(str(imv_data()), "$IMV_DATA"),
            "train": len(train), "test": len(test), "train_images": train,
            "metric_scale": 1.0 if args.dataset == "eyeful" else mip_metric_scale(args),
            "metric_scale_source": "Eyeful poses in metres" if args.dataset == "eyeful" else args.metric_scale_from,
            "shared_camera": {k: info[k] for k in ("width", "height", "f")}, "points": int(len(xyz)),
            "triangulation": tri}
    (out / "scene.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta, indent=1))


def mip_metric_scale(args) -> float | None:
    """Metres per COLMAP unit of a Mip-NeRF 360 scene, from a metric stage of real2sim2real (metric.mono_depth:
    Depth Anything 3 metric depth against the SfM points of the same COLMAP model). The upstream MoGe-2 phase cannot
    run: the Hugging Face repositories of MoGe-2 hold no model.pt (checked 2026-12-18)."""
    if not args.metric_scale_from:
        return None
    path = Path(args.metric_scale_from.replace("$IMV_DATA", str(imv_data())))
    return float(json.loads(path.read_text())["sfm_scale"]["scale"])


def triangulate_train(out: Path, train_views, train: list[str], info: dict, args, S, cb):
    """Start points from the train photos only: triangulation at a larger size of the shared camera."""
    hi = out / "triangulation_images"
    k = args.tri_scale
    info_hi = S.write_scene(hi, train_views, k * args.width, k * args.height, f=k * info["f"])
    xyz, rgb, tri = triangulate(hi, train, info_hi, args.threads)
    tri["image_size"] = [k * args.width, k * args.height]
    cb.write_points3d(out / "colmap" / "sparse/0/points3D.bin", xyz, rgb)
    return xyz, tri


def triangulate(colmap: Path, train: list[str], info: dict, threads: int):
    """SIFT features of the train photos, exhaustive matching, triangulation at the known (fixed) poses."""
    import shutil

    import pycolmap
    sys.path.insert(0, str(REPO))
    from real2sim2real.plugins import colmap_bin as cb
    work = colmap.parent / "triangulation_work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    db = work / "database.db"
    f, W, H = info["f"], info["width"], info["height"]
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    reader.camera_params = f"{f},{f},{W / 2},{H / 2}"
    sift = pycolmap.SiftExtractionOptions()
    sift.max_num_features = 8192
    sift.num_threads = threads
    t0 = time.time()
    pycolmap.extract_features(db, colmap / "images", image_names=train, camera_mode=pycolmap.CameraMode.SINGLE,
                              camera_model="PINHOLE", reader_options=reader, sift_options=sift,
                              device=pycolmap.Device.cpu)
    match = pycolmap.SiftMatchingOptions()
    match.num_threads = threads
    pycolmap.match_exhaustive(db, sift_options=match, device=pycolmap.Device.cpu)
    t1 = time.time()
    # A legacy model (cameras.bin, images.bin, empty points3D.bin) with the database ids and the known poses.
    known = {im.name: im for im in cb.read_images(colmap / "sparse/0/images.bin")}
    with pycolmap.Database(db) as d:
        db_images = d.read_all_images()
        db_cams = d.read_all_cameras()
    model = work / "known"
    model.mkdir()
    cb.write_cameras(model / "cameras.bin", [cb.Camera(c.camera_id, "PINHOLE", W, H, np.array([f, f, W / 2, H / 2]))
                                             for c in db_cams])
    cb.write_images(model / "images.bin", [cb.Image(i.image_id, known[i.name].qvec, known[i.name].tvec,
                                                    i.camera_id, i.name) for i in db_images])
    cb.write_points3d(model / "points3D.bin", np.zeros((0, 3)), np.zeros((0, 3)))
    rec = pycolmap.Reconstruction(str(model))
    out_dir = work / "triangulated"
    out_dir.mkdir()
    rec = pycolmap.triangulate_points(rec, db, colmap / "images", out_dir)
    pts = [p for p in rec.points3D.values() if p.track.length() >= 3 and p.error < 2.0]
    xyz = np.array([p.xyz for p in pts])
    rgb = np.array([p.color for p in pts])
    stats = {"matching_seconds": round(t1 - t0, 1), "points_all": int(len(rec.points3D)),
             "points_kept": int(len(pts)), "rule": "track length >= 3 and reprojection error < 2 px",
             "pycolmap": pycolmap.__version__}
    return xyz, rgb, stats


# ---------------------------------------------------------------- container stages

def run(cmd: list[str], log: Path, cwd: Path = ARTIFIXER_DIR) -> None:
    """Run one upstream command; its wall time goes to <log>.seconds (read by the eval stage)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    print("+", " ".join(cmd), flush=True)
    t0 = time.time()
    with open(log, "a") as f:
        f.write("+ " + " ".join(cmd) + "\n")
        f.flush()
        proc = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}); see {log}")
    log.with_suffix(".seconds").write_text(f"{time.time() - t0:.1f}\n")


def stage_prep(args) -> None:
    root = Path(args.out)
    scale = json.loads((root / "scene.json").read_text()).get("metric_scale")
    # A known metric scale skips the MoGe-2 phase (its weights are no longer on the Hugging Face Hub).
    metric = ["--metric_scale", str(scale)] if scale else []
    run([sys.executable, "-m", "data_processing.prepare_colmap_artifixer_inputs",
         "--colmap_dir", str(root / "colmap"), "--output_root", str(root / "prep" / args.scene_id),
         "--selected_image_names_file", str(root / "train_images.txt"),
         "--captioning_model_id", args.captioner, "--text_encoder_model_id", args.text_encoder,
         *metric, "--reconstruction_steps", str(args.recon_steps)],
        root / "logs" / "prep.log")


def stage_fix(args, split: Path, save_dir: Path, render_name: str) -> None:
    run([sys.executable, "-m", "model_eval.run_inference", "--evalset", "reconstructed_colmap",
         "--checkpoint", args.checkpoint, "--model_id", args.model_id, "--save_dir", str(save_dir),
         "--render_name", render_name, "--split_path", str(split), "--render_trajectory", "val_frames",
         "--inference_pipeline", "kv_cache", "--num_inference_steps", str(args.steps),
         "--frames_per_block", "7", "--local_attn_size", "21", "--sink_size", "7",
         "--camera_pose_alignment", "mean", "--seed", str(args.seed), "--save_frame_outputs_only",
         *(["--recompute_neighbor_kv"] if args.recompute_kv else [])],
        Path(args.out) / "logs" / f"fix_{render_name}.log")


def find_pred_dir(save_dir: Path, scene_id: str) -> Path:
    hits = sorted(save_dir.rglob(f"{scene_id}/frames/batch_0000/pred"))
    if len(hits) != 1:
        raise SystemExit(f"expected one pred folder under {save_dir}, found {hits}")
    return hits[0]


def stage_distill(args, pred_dir: Path, out_root: Path) -> None:
    root = Path(args.out)
    run([sys.executable, "-m", "data_processing.run_artifixer3d", "--scene_root", str(root / "prep" / args.scene_id),
         "--artifixer_frames_dir", str(pred_dir), "--output_root", str(out_root),
         "--artifixer3d_plus_inference_split_path", str(out_root / "split_artifixer3d_plus.json"),
         "--artifixer3d_steps", str(args.distill_steps)],
        root / "logs" / f"distill_{out_root.name}.log")


# ---------------------------------------------------------------- metrics (container)

def load_rgb(path: Path):
    import torch
    from PIL import Image
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"), np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1)[None]


def score_folder(pred_paths: list[Path], gt_paths: list[Path], device: str = "cuda") -> dict:
    """Per-frame PSNR, SSIM and LPIPS (AlexNet) with the upstream kernels; images must have the GT size."""
    import torch
    sys.path.insert(0, str(ARTIFIXER_DIR))
    from model_eval.image_metrics import psnr, ssim
    from model_eval.lpipsPytorch import lpips
    rows = []
    with torch.no_grad():
        for p, g in zip(pred_paths, gt_paths):
            x, y = load_rgb(p).to(device), load_rgb(g).to(device)
            if x.shape != y.shape:
                raise SystemExit(f"{p}: shape {tuple(x.shape)} differs from the ground truth {tuple(y.shape)}")
            rows.append({"frame": g.name, "psnr": float(psnr(x, y)), "ssim": float(ssim(x, y)),
                         "lpips": float(lpips(x * 2 - 1, y * 2 - 1, net_type="alex"))})
    return {"n": len(rows), **{k: summary([r[k] for r in rows]) for k in ("psnr", "ssim", "lpips")}, "rows": rows}


def summary(x: list[float]) -> dict:
    """Mean, median and a 95 % bootstrap interval of the mean (2,000 resamples, seed 0)."""
    a = np.asarray(x, float)
    rng = np.random.default_rng(0)
    boots = a[rng.integers(0, len(a), (2000, len(a)))].mean(1)
    return {"mean": float(a.mean()), "median": float(np.median(a)),
            "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["scene", "prep", "fix", "distill", "plus", "eval"])
    ap.add_argument("--dataset", choices=["eyeful", "mipnerf360"], default="eyeful")
    ap.add_argument("--eyeful", default=str(imv_data() / "real2sim2real" / "bench_eyeful" / "kitchen"))
    ap.add_argument("--mipnerf", default=str(imv_data() / "real2sim2real" / "mipnerf360" / "360_v2"))
    ap.add_argument("--mip-scene", dest="mip_scene", default="counter")
    ap.add_argument("--metric-scale-from", dest="metric_scale_from",
                    default="$IMV_DATA/real2sim2real/scenes/mipnerf360/counter/metric/metric.mono_depth/metric_transform.json",
                    help="mipnerf360: metric_transform.json of a metric.mono_depth run on the same COLMAP model")
    ap.add_argument("--views", type=int, default=9, help="mipnerf360: number of train photos")
    ap.add_argument("--out", default=None, help="default $IMV_DATA/artifixer/bench/<scene id>")
    ap.add_argument("--scene-id", dest="scene_id", default=None, help="default eyeful_kitchen or mip360_<scene>")
    ap.add_argument("--width", type=int, default=None, help="default 576 (eyeful, portrait) or 768 (mipnerf360)")
    ap.add_argument("--height", type=int, default=None, help="default 864 (eyeful) or 512 (mipnerf360)")
    ap.add_argument("--threads", type=int, default=min(32, os.cpu_count() or 8))
    ap.add_argument("--tri-scale", dest="tri_scale", type=int, default=2, help="image size factor for triangulation")
    ap.add_argument("--captioner", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--text-encoder", dest="text_encoder", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    ap.add_argument("--recon-steps", dest="recon_steps", type=int, default=10000)
    ap.add_argument("--checkpoint", default=str(imv_data() / "artifixer" / "checkpoints" / "artifixer-1.3b.pt"))
    ap.add_argument("--model-id", dest="model_id", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    ap.add_argument("--tag", default="1p3b", help="name of the model variant in folders and results")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--distill-steps", dest="distill_steps", type=int, default=30000)
    ap.add_argument("--recompute-kv", dest="recompute_kv", action="store_true",
                    help="drop the reference-view KV cache (less memory, same output; docs/setup.md 'Hardware')")
    ap.add_argument("--results", default=None, help="eval: output JSON")
    args = ap.parse_args(argv)
    mip = args.dataset == "mipnerf360"
    args.scene_id = args.scene_id or (f"mip360_{args.mip_scene}" if mip else "eyeful_kitchen")
    args.width = args.width or (768 if mip else 576)
    args.height = args.height or (512 if mip else 864)
    args.out = args.out or str(imv_data() / "artifixer" / "bench" / args.scene_id)
    root = Path(args.out)
    prep = root / "prep" / args.scene_id
    run_name = f"{args.tag}_seed{args.seed}"
    if args.stage == "scene":
        stage_scene(args)
    elif args.stage == "prep":
        stage_prep(args)
    elif args.stage == "fix":
        stage_fix(args, prep / "split.json", root / "fix" / run_name, run_name)
    elif args.stage == "distill":
        stage_distill(args, find_pred_dir(root / "fix" / run_name, args.scene_id), root / "artifixer3d" / run_name)
    elif args.stage == "plus":
        stage_fix(args, root / "artifixer3d" / run_name / "split_artifixer3d_plus.json", root / "plus" / run_name,
                  run_name + "_plus")
    elif args.stage == "eval":
        from real2sim2real.experiments.artifixer_bench_eval import evaluate
        evaluate(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
