"""Benchmark: our open reconstruction against SpAItial Echo-3 on the same 160 photos.

Data: the kitchen scene of the Eyeful Tower dataset (VR-NeRF, Meta; README licence MIT since 2026-03-11).
A camera rig with 19 cameras took 318 shots of an office kitchen. The dataset gives calibrated poses in
metres, undistorted COLMAP images and a reference mesh. Its official test split holds out camera 17
(all 318 shots).

Protocol:
1. Train input (both methods): cameras 16, 18, 19, 20, 21 (rig heights 0.9 m and 1.25 m, the
   neighbours of camera 17) at every 10th shot: 5 x 32 = 160 photos. Echo-3 costs 900 + 1 credit per
   photo, so 160 photos use 1,060 credits.
2. Both methods get the same photos, intrinsics and poses (gravity +Y up, metres), as a phone with
   ARKit gives them. The photos are the undistorted COLMAP images at 1/4 size, cropped to 3:4 and
   resized to 1440 x 1920. The bundle stores them as an iPhone held upright does: 1920 x 1440
   landscape sensor frames (see sensor_frame), the only sizes the capture validator accepts.
3. Test: camera 17 at all 318 shots, never seen by either method.

The API needs EXIF capture times. The dataset has none, so the bundle gets synthetic times in shot
order (2 s per shot, 0.25 s per camera). The capture bundle layout is the one of core/capture.py.

Steps (from the repository root, core environment, internet):

    python -m real2sim2real.experiments.spaitial_bench fetch --root $IMV_DATA/real2sim2real/bench_eyeful
    python -m real2sim2real.experiments.spaitial_bench prepare --root ...
    python -m real2sim2real.experiments.spaitial_bench submit --root ... --spend   # paid: 1,060 credits
    python -m real2sim2real.experiments.spaitial_bench collect --root ...          # poll, then download
    python -m real2sim2real.experiments.spaitial_bench ours --root ...             # our fits (GPU node)

`submit` needs SPAITIAL_API_KEY in the environment and the flag --spend. Without --spend it only
prints the free quote.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import struct
import time
import urllib.request
import uuid
import zipfile
from pathlib import Path

import numpy as np

from ..core import capture as C
from ..core import frames as F
from ..core import geometry as G

BUCKET = "https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/EyefulTower"
SCENE = "kitchen"
TRAIN_CAMERAS = ("16", "18", "19", "20", "21")
TEST_CAMERA = "17"  # splits.json "test" of the dataset
SHOT_STRIDE = 10
LONG_EDGE = 1920
META_FILES = ("cameras.json", "splits.json", "mesh.obj", "mesh.mtl", "mesh.jpg",
              "colmap/sparse/0/cameras.bin", "colmap/sparse/0/images.bin")
T0 = dt.datetime(2024, 1, 1, 0, 0, 0, tzinfo=dt.timezone.utc)


def get(url: str, dst: Path, tries: int = 4) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    for k in range(tries):
        try:
            tmp = dst.with_suffix(dst.suffix + ".part")
            with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.rename(dst)
            return
        except Exception:  # noqa: BLE001 - retry any network error
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def read_colmap_cameras(path: Path) -> dict[int, tuple[int, int, int, tuple]]:
    """cameras.bin: camera_id -> (model id, width, height, params). PINHOLE is model 1 (fx, fy, cx, cy)."""
    out = {}
    with open(path, "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            n = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8}[model]
            out[cid] = (model, w, h, struct.unpack("<" + "d" * n, f.read(8 * n)))
    return out


def read_colmap_images(path: Path) -> dict[str, tuple[np.ndarray, int]]:
    """images.bin: name -> (camera_from_world 4 x 4, OpenCV axes; camera_id). The 2D points are skipped."""
    out = {}
    with open(path, "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            f.read(4)  # image_id
            w, x, y, z = struct.unpack("<4d", f.read(32))
            t = struct.unpack("<3d", f.read(24))
            cid = struct.unpack("<i", f.read(4))[0]
            name = bytearray()
            while (c := f.read(1)) != b"\0":
                name += c
            f.seek(24 * struct.unpack("<Q", f.read(8))[0], 1)
            T = np.eye(4)
            T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
            T[:3, 3] = t
            out[name.decode()] = (T, cid)
    return out


def shots(scene_dir: Path) -> dict[str, dict[int, str]]:
    """camera -> shot index (frameId) -> image name, from the dataset's cameras.json."""
    table: dict[str, dict[int, str]] = {}
    for k in json.loads((scene_dir / "cameras.json").read_text())["KRT"]:
        cam, name = k["cameraId"].split("/")
        table.setdefault(cam, {})[int(k["frameId"])] = name
    return table


def selection(scene_dir: Path) -> tuple[list[tuple[int, str, str]], list[tuple[int, str, str]]]:
    """Train and test lists of (shot, camera, image name). Train is shot-major, so EXIF times increase."""
    table = shots(scene_dir)
    n_shots = len(table[TEST_CAMERA])
    train = [(s, c, table[c][s]) for s in range(0, n_shots, SHOT_STRIDE) for c in TRAIN_CAMERAS]
    test = [(s, TEST_CAMERA, table[TEST_CAMERA][s]) for s in range(n_shots)]
    split = json.loads((scene_dir / "splits.json").read_text())
    if not all(f"{TEST_CAMERA}/{n}" in set(split["test"]) for _, _, n in test):
        raise ValueError("camera 17 is no longer the official test camera of splits.json")
    return train, test


def fetch(root: Path, workers: int = 16) -> dict:
    scene_dir = root / SCENE
    for f in META_FILES:
        get(f"{BUCKET}/{SCENE}/{f}", scene_dir / f)
    train, test = selection(scene_dir)
    jobs = [(f"{BUCKET}/{SCENE}/colmap/images_4/{n}.jpg", scene_dir / "images_4" / f"{n}.jpg")
            for _, _, n in train + test]
    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: get(*j), jobs))
    manifest = {"source": f"{BUCKET}/{SCENE}", "licence": "MIT (EyefulTower README, since 2026-03-11)",
                "files": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [scene_dir / f for f in META_FILES] + [d for _, d in jobs]}}
    (root / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return {"train": len(train), "test": len(test), "files": len(manifest["files"])}


def gravity_up(T_cw: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """Up direction of the dataset world: the rig is a vertical pole, so the camera centres of one shot
    lie on a vertical line. Mean first principal axis over all shots, signed against the camera +y."""
    centres = F.invert_rigid(T_cw)[:, :3, 3]
    axes = []
    for g in groups:
        p = centres[g] - centres[g].mean(0)
        a = np.linalg.svd(p, full_matrices=False)[2][0]
        axes.append(a * np.sign(a[np.argmax(np.abs(a))]))
    up = np.mean(axes, 0)
    up /= np.linalg.norm(up)
    cam_down = F.invert_rigid(T_cw)[:, :3, 1]
    return -up if (cam_down @ up).mean() > 0 else up


def sensor_frame(rgb: np.ndarray, K: np.ndarray, T_cw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An upright portrait frame as an iPhone held upright stores it: the landscape sensor image.

    The stored image S is the upright image U turned 90 degrees counter-clockwise (np.rot90, k=1):
    S[i, j] = U[j, w - 1 - i]. Camera axes of S: x_S = y_U, y_S = -x_U, z_S = z_U, so
    fx_S = fy_U, cx_S = cy_U, fy_S = fx_U, cy_S = w - 1 - cx_U. World up then lies along the image
    x axis, and the hold vote of the API (|M[0][1]| >= |M[1][1]|) says portrait.
    """
    w = rgb.shape[1]
    K_s = np.array([[K[1, 1], 0, K[1, 2]], [0, K[0, 0], w - 1 - K[0, 2]], [0, 0, 1.0]])
    R = np.eye(4)
    R[:3, :3] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
    return np.ascontiguousarray(np.rot90(rgb, 1)), K_s, R @ T_cw


def prepare(root: Path) -> dict:
    """Capture bundle (train), test set and capture.zip, all in one gravity-aligned +Y-up world."""
    from PIL import Image
    scene_dir = root / SCENE
    train, test = selection(scene_dir)
    cams = read_colmap_cameras(scene_dir / "colmap/sparse/0/cameras.bin")
    imgs = read_colmap_images(scene_dir / "colmap/sparse/0/images.bin")
    names = sorted(imgs)
    T_all = np.stack([imgs[n][0] for n in names])
    row = {n: i for i, n in enumerate(names)}
    table = shots(scene_dir)
    groups = [np.array([row[f"{table[c][s]}.jpg"] for c in table if s in table[c]])
              for s in range(len(table[TEST_CAMERA]))]
    up = gravity_up(T_all, groups)
    R_g = G.rotation_between(up, np.array([0.0, 1.0, 0.0]))
    world_from_dataset = np.eye(4)
    world_from_dataset[:3, :3] = R_g
    dataset_from_world = np.linalg.inv(world_from_dataset)

    used = train + test
    sizes = {}
    for _, _, n in used:
        with Image.open(scene_dir / "images_4" / f"{n}.jpg") as im:
            sizes[n] = im.size
    # One crop for all cameras, 3:4 like an iPhone frame held upright, then 1440 x 1920.
    wc = min(s[0] for s in sizes.values())
    hc = min(min(s[1] for s in sizes.values()), int(round(wc * 4 / 3)))
    wc = min(wc, int(round(hc * 3 / 4)))
    ho, wo = LONG_EDGE, LONG_EDGE * 3 // 4

    def load(n: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        T, cid = imgs[f"{n}.jpg"]
        model, W, H, p = cams[cid]
        if model != 1:
            raise ValueError(f"camera {cid} is not PINHOLE")
        w4, h4 = sizes[n]
        K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1.0]])
        K = F.scale_intrinsics(K, w4 / W, h4 / H)
        x0, y0 = (w4 - wc) // 2, (h4 - hc) // 2
        K[0, 2] -= x0
        K[1, 2] -= y0
        K = F.scale_intrinsics(K, wo / wc, ho / hc)
        with Image.open(scene_dir / "images_4" / f"{n}.jpg") as im:
            rgb = im.convert("RGB").crop((x0, y0, x0 + wc, y0 + hc)).resize((wo, ho), Image.LANCZOS)
        return np.asarray(rgb), K, T @ dataset_from_world

    out = root / "capture"
    tr = [sensor_frame(*load(n)) for _, _, n in train]
    times = [T0 + dt.timedelta(seconds=2.0 * (k // len(TRAIN_CAMERAS)) + 0.25 * (k % len(TRAIN_CAMERAS)))
             for k in range(len(train))]
    C.write(out, [r[0] for r in tr], np.stack([r[1] for r in tr]), np.stack([r[2] for r in tr]), timestamps=times,
            orientation=None)
    zip_path = root / "capture.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out).as_posix(),
                        compress_type=zipfile.ZIP_STORED if p.suffix == ".jpg" else zipfile.ZIP_DEFLATED)
    test_dir = root / "test"
    (test_dir / "images").mkdir(parents=True, exist_ok=True)
    frames = []
    for s, c, n in test:
        rgb, K, T = load(n)
        Image.fromarray(rgb).save(test_dir / "images" / f"{n}.jpg", quality=95)
        frames.append({"image": f"{n}.jpg", "shot": s, "camera": c, "width": wo, "height": ho,
                       "fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "camera_from_world": T.tolist()})
    (test_dir / "cameras.json").write_text(json.dumps({"schema": "imv.cameras.v1", "world": "y_up", "metric": True,
                                                       "source": "eyeful colmap", "frames": frames}, indent=1) + "\n")
    info = {"train": [{"bundle_image": f"Image_{k + 1:06d}.jpg", "shot": s, "camera": c, "source": n}
                      for k, (s, c, n) in enumerate(train)],
            "test": len(test), "bundle_size_px": [ho, wo], "test_size_px": [wo, ho], "crop_images_4_px": [wc, hc],
            "world_from_dataset": world_from_dataset.tolist(), "up_in_dataset": up.tolist(),
            "zip_bytes": zip_path.stat().st_size}
    (root / "selection.json").write_text(json.dumps(info, indent=1) + "\n")
    C.read(out)  # layout check
    return {k: info[k] for k in ("test", "bundle_size_px", "test_size_px", "zip_bytes")} | {"train": len(train)}


def submit(root: Path, model: str, spend: bool) -> dict:
    from ..core import spaitial_api as api
    zip_path = root / "capture.zip"
    n = C.read(root / "capture").n
    quote = api.quote(model, n)
    if not spend:
        return {"quote": quote, "note": "no --spend: nothing submitted"}
    state = root / "spaitial" / "request.json"
    if state.exists():
        raise FileExistsError(f"{state} exists: a request was already made; use collect")
    state.parent.mkdir(parents=True, exist_ok=True)
    key = str(uuid.uuid4())
    file_id = api.upload_zip(zip_path, model=model, frame_count=n)
    req = api.create_world(file_id, model=model, title=f"imv bench eyeful {SCENE} {n} frames", idempotency_key=key)
    state.write_text(json.dumps({"model": model, "frames": n, "quote": quote, "file_id": file_id,
                                 "idempotency_key": key, "response": req,
                                 "submitted_utc": dt.datetime.now(dt.timezone.utc).isoformat()}, indent=1) + "\n")
    return {"request_id": req.get("request_id"), "quote": quote}


def collect(root: Path, poll_s: float = 30.0, timeout_s: float = 6 * 3600) -> dict:
    from ..core import spaitial_api as api
    sdir = root / "spaitial"
    req = json.loads((sdir / "request.json").read_text())
    rid = req["response"]["request_id"]
    t0 = time.time()
    while True:
        st = api.status(rid)
        (sdir / "status.json").write_text(json.dumps(st, indent=1) + "\n")
        if st.get("status") in ("COMPLETED", "FAILED", "CANCELLED"):
            break
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"{rid} still {st.get('status')} after {timeout_s} s")
        time.sleep(poll_s)
    result = api.result(rid)
    (sdir / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    if st["status"] != "COMPLETED":
        return {"status": st["status"], "error": result.get("error"), "validation": result.get("validation")}
    files = {"splat.spz": f"/worlds/requests/{rid}/splat", "cameras.json": f"/worlds/requests/{rid}/cameras"}
    for name, path in files.items():
        api.download(path, sdir / name)
    from ..core.splat_io import spz_to_npz
    (sdir / "splat_raw.json").write_text(json.dumps(spz_to_npz(sdir / "splat.spz", sdir / "splat_raw.npz")) + "\n")
    for kind in ("mesh", "floorplan"):
        try:
            api.export(rid, kind, sdir / {"mesh": "mesh.ply", "floorplan": "floorplan.png"}[kind])
        except Exception as e:  # noqa: BLE001 - exports are extras; the splat is the benchmark object
            (sdir / f"export_{kind}_error.txt").write_text(repr(e) + "\n")
    try:
        api.export(rid, "mesh-simplified", sdir / "mesh_simplified.ply")
    except Exception as e:  # noqa: BLE001
        (sdir / "export_mesh-simplified_error.txt").write_text(repr(e) + "\n")
    return {"status": "COMPLETED", "files": sorted(p.name for p in sdir.iterdir())}


def ours(root: Path, steps: int, seeds: int, depth_weights: list[float], per_gpu: int = 1) -> dict:
    """Our chain on the same bundle: capture trajectory as poses (SfM only for points), DA3 depth brought
    to the pose scale, then gsplat fits (depth weights x seeds), one per GPU, trained on all 160 frames."""
    import itertools
    import os
    import shutil
    import subprocess
    import sys
    from ..core import dispatch
    from ..core.bundle import SceneBundle
    base = SceneBundle(root / "ours" / "base")
    if not base.manifest_path.exists():
        base.create(meta={"source": "eyeful kitchen benchmark bundle (spaitial_bench prepare)"})
    for plugin, params in [("capture.bundle", {"path": str(root / "capture.zip")}),
                           ("poses.colmap", {"align_to_capture": True, "use_capture_intrinsics": True}),
                           ("metric.mono_depth", {"floor_plane": "lowest", "max_depth_m": 10.0})]:
        if not base.done(plugin.split(".")[0], plugin):
            print(plugin, json.dumps(dispatch.run(base, plugin, params))[:400], flush=True)
    n_gpu = int(os.environ.get("R2S_GPUS", "0")) or len(
        subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines())
    tb_root = os.environ.get("TENSORBOARD_ROOT") or str(root / "tensorboard")
    job = os.environ.get("SLURM_JOB_ID", "local")
    procs = []
    for k, (dw, seed) in enumerate(itertools.product(depth_weights, range(seeds))):
        run = root / "ours" / f"dw{dw:g}_s{seed}"
        if not run.exists():
            shutil.copytree(base.root, run, ignore=shutil.ignore_patterns("recon"))
        params = {"steps": steps, "seed": seed, "depth_weight": dw, "max_side": LONG_EDGE, "test_every": 0,
                  "tensorboard_dir": str(Path(tb_root) / "real2sim2real" / f"bench_eyeful_dw{dw:g}_seed{seed}_{job}")}
        code = ("import json; from real2sim2real.core import dispatch; from real2sim2real.core.bundle import SceneBundle;"
                f"print(json.dumps(dispatch.run(SceneBundle({str(run)!r}), 'recon.gsplat', {params!r})))")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(k % max(n_gpu, 1))}
        procs.append(((dw, seed), subprocess.Popen([sys.executable, "-c", code], env=env)))
        while sum(p.poll() is None for _, p in procs) >= max(n_gpu, 1) * per_gpu:
            time.sleep(5)
    failed = [key for key, p in procs if p.wait() != 0]
    if failed:
        raise RuntimeError(f"recon runs failed: {failed}")
    return {"runs": [f"dw{dw:g}_s{s}" for (dw, s), _ in procs]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["fetch", "prepare", "submit", "collect", "ours"])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--model", default="echo-3")
    ap.add_argument("--spend", action="store_true", help="really submit (paid); without it only the free quote")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--depth-weights", type=float, nargs="+", default=[0.0, 0.1])
    a = ap.parse_args()
    if a.step == "fetch":
        r = fetch(a.root)
    elif a.step == "prepare":
        r = prepare(a.root)
    elif a.step == "submit":
        r = submit(a.root, a.model, a.spend)
    elif a.step == "ours":
        r = ours(a.root, a.steps, a.seeds, a.depth_weights)
    else:
        r = collect(a.root)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
