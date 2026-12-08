"""Convert one open Hypersim scene into the folder layout that VLSplat reads.

Hypersim (Roberts et al., ICCV 2021) is a photorealistic synthetic indoor data set under CC BY-SA 3.0. It ships
ground-truth camera poses, per-pixel world positions and per-pixel NYU40 labels, and it needs no account. This
module takes the place of ScanNet++ and ScanNet v2 (their terms of use need a signed agreement).

The script reads single files out of the remote scene zip with HTTP range requests, so it does not download the
full archive. It writes (names as upstream expects them, see the lesson README):

    <out>/images/cCC_FFFF.png            tone-mapped RGB, 1024 x 768
    <out>/sparse/0/cameras.txt           one PINHOLE camera (COLMAP text format)
    <out>/sparse/0/images.txt            world-to-camera pose of each frame
    <out>/sparse/0/points3D.ply          initial points: voxel centers of the ground-truth positions
    <out>/train_test_lists.json          every 8th frame of each camera is a test view
    <out>/gt/render/cCC_FFFF.png         13-class render-level ground truth (255 = void)
    <out>/gt/points/<scene>_vh_clean_2.labels.ply   the same points as points3D.ply with an NYU40 label
    <out>/meta.json                      pins, scale, class shares and a reprojection self-check

Run: python -m integrations.vlsplat.hypersim --scene ai_048_010 --cameras cam_00 cam_01 --out DIR
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HYPERSIM_URL = "https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/{scene}.zip"
# Two metadata files of the Hypersim code repository at a pinned commit: the frames of the public release and the
# camera parameters of each scene. They are read at run time, not copied.
ML_HYPERSIM_COMMIT = "3463c5c4a75f3cbfc65ed31cfd6e87204b3a2254"
RAW = "https://raw.githubusercontent.com/apple/ml-hypersim/{commit}/"
SPLIT_PATH = "evermotion_dataset/analysis/metadata_images_split_scene_v1.csv"
CAMERA_PATH = "contrib/mikeroberts3000/metadata_camera_parameters.csv"
WIDTH, HEIGHT = 1024, 768

# The 13 render-level classes of upstream script/exp_eval_common.py (TARGET_CLASSES, VOID_ID = 255).
RENDER_CLASSES = ("wall", "floor", "cabinet", "ceiling", "bed", "chair", "sofa", "door", "window", "picture",
                  "monitor", "desk", "curtain")
VOID = 255
# NYU40 id -> class, the table NYU40_ID_TO_CLASS of upstream script/eval_3d_point_semantic.py.
NYU40_TO_CLASS = {1: "wall", 2: "floor", 3: "cabinet", 10: "cabinet", 15: "cabinet", 22: "ceiling", 4: "bed",
                  5: "chair", 6: "sofa", 8: "door", 9: "window", 11: "picture", 7: "desk", 14: "desk",
                  16: "curtain"}


def nyu40_to_render_lut() -> np.ndarray:
    """Lookup table from NYU40 id (index 0..40, Hypersim -1 goes to index 41) to a render-level class id."""
    lut = np.full(42, VOID, dtype=np.uint8)
    for nyu, name in NYU40_TO_CLASS.items():
        lut[nyu] = RENDER_CLASSES.index(name)
    return lut


def nyu40_to_render(semantic: np.ndarray) -> np.ndarray:
    """Map a Hypersim NYU40 label image (-1 = no label) to the 13 render classes with 255 as void."""
    s = np.where((semantic >= 0) & (semantic <= 40), semantic, 41).astype(np.int64)
    return nyu40_to_render_lut()[s]


# ---------------------------------------------------------------------------------------------------- cameras
def intrinsics_from_fov(width: int, height: int, hfov: float) -> tuple[float, float, float, float]:
    """Pinhole focal lengths and principal point for a centered camera with square pixels and horizontal FOV."""
    fx = 0.5 * width / np.tan(0.5 * hfov)
    return float(fx), float(fx), 0.5 * width, 0.5 * height


def hypersim_to_colmap(r_world_cam: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera rotation and translation in the COLMAP camera frame.

    Hypersim: columns of r_world_cam are the camera x (right), y (up) and z (backward) axes in world coordinates.
    COLMAP and 3DGS: x right, y down, z forward. Flip y and z, then invert the rigid transform.
    """
    r_wc = r_world_cam @ np.diag([1.0, -1.0, -1.0])
    r_cw = r_wc.T
    return r_cw, -r_cw @ center


def rotmat_to_qvec(r: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) of a rotation matrix (Shepperd's method, w >= 0)."""
    m = np.asarray(r, dtype=np.float64)
    tr = np.trace(m)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def project(points: np.ndarray, r_cw: np.ndarray, t_cw: np.ndarray, k: tuple) -> np.ndarray:
    """Pixel coordinates (COLMAP convention: the center of pixel (row i, col j) is (j + 0.5, i + 0.5))."""
    fx, fy, cx, cy = k
    pc = points @ r_cw.T + t_cw
    return np.stack([fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy], axis=1)


# ---------------------------------------------------------------------------------------------------- tone map
def tonemap_scale(rgb: np.ndarray, valid: np.ndarray, percentile: float = 90.0, target: float = 0.8,
                  gamma: float = 1.0 / 2.2) -> float:
    """Exposure scale such that the given brightness percentile maps to `target` after gamma.

    The rule of code/python/tools/scene_generate_images_tonemap.py of ml-hypersim (lines 78-106 at the pinned
    commit): brightness 0.3 R + 0.59 G + 0.11 B, its 90th percentile goes to 0.8 after gamma 1/2.2.
    """
    if not np.any(valid):
        return 1.0
    brightness = 0.3 * rgb[..., 0] + 0.59 * rgb[..., 1] + 0.11 * rgb[..., 2]
    current = float(np.percentile(brightness[valid], percentile))
    if current < 1e-4:
        return 0.0
    return float(np.power(target, 1.0 / gamma) / current)


def tonemap(rgb: np.ndarray, scale: float, gamma: float = 1.0 / 2.2) -> np.ndarray:
    """Linear HDR RGB to 8-bit sRGB-like RGB with one exposure scale."""
    out = np.power(np.clip(scale * rgb, 0.0, None), gamma)
    return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------- points
def voxel_majority(points: np.ndarray, colors: np.ndarray, labels: np.ndarray, voxel: float):
    """Reduce points to one point per voxel: mean position, mean color and the most frequent label.

    Returns (xyz float32, rgb uint8, label int64), sorted by voxel key, so the output is deterministic.
    """
    key = np.floor(points / voxel).astype(np.int64)
    key -= key.min(axis=0)
    dims = key.max(axis=0) + 1
    flat = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    uniq, inv, counts = np.unique(flat, return_inverse=True, return_counts=True)
    n = len(uniq)
    xyz = np.zeros((n, 3))
    rgb = np.zeros((n, 3))
    np.add.at(xyz, inv, points)
    np.add.at(rgb, inv, colors.astype(np.float64))
    xyz /= counts[:, None]
    rgb /= counts[:, None]
    # Majority label: count (voxel, label) pairs, then keep the label with the largest count per voxel.
    lab = labels.astype(np.int64)
    lab_shift = lab - lab.min()
    pair = inv.astype(np.int64) * (lab_shift.max() + 1) + lab_shift
    pu, pc = np.unique(pair, return_counts=True)
    pv = pu // (lab_shift.max() + 1)
    pl = pu % (lab_shift.max() + 1) + lab.min()
    order = np.lexsort((-pl, pc, pv))  # by voxel, then count; ties go to the smaller label
    last = np.r_[pv[order][1:] != pv[order][:-1], True]
    label = np.zeros(n, dtype=np.int64)
    label[pv[order][last]] = pl[order][last]
    return xyz.astype(np.float32), np.clip(rgb + 0.5, 0, 255).astype(np.uint8), label


# ---------------------------------------------------------------------------------------------------- remote zip
class RangeFile(io.RawIOBase):
    """Read-only, seekable file over HTTP range requests (enough for zipfile to read single members)."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2.0 * (attempt + 1))
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def open_scene_zip(scene: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(RangeFile(HYPERSIM_URL.format(scene=scene)), buffer_size=1 << 16))


def read_h5(data: bytes) -> np.ndarray:
    import h5py

    with h5py.File(io.BytesIO(data), "r") as f:
        return f["dataset"][()]


def camera_hfov(scene: str, camera_csv: Path) -> float:
    """Horizontal field of view of a scene with a standard, centered projection (else: ValueError).

    M_cam_from_uv maps normalized image coordinates to a camera ray. For a centered pinhole camera it is
    diag(tan(hfov / 2), tan(vfov / 2), -1) with zeros elsewhere.
    """
    row = next(r for r in csv.DictReader(camera_csv.open()) if r["scene_name"] == scene)
    m = np.array([[float(row[f"M_cam_from_uv_{i}{j}"]) for j in range(3)] for i in range(3)])
    if np.abs(m - np.diag(np.diag(m))).max() > 1e-9 or abs(m[2, 2] + 1.0) > 1e-6:
        raise ValueError(f"{scene}: tilt-shift camera, not a centered pinhole camera")
    hfov = 2.0 * np.arctan(m[0, 0])
    vfov = 2.0 * np.arctan(m[1, 1])
    if abs(np.tan(vfov / 2) / np.tan(hfov / 2) - HEIGHT / WIDTH) > 1e-6:
        raise ValueError(f"{scene}: pixels are not square")
    return float(hfov)


def public_frames(scene: str, camera: str, split_csv: Path) -> list[int]:
    rows = csv.DictReader(split_csv.open())
    return sorted(int(r["frame_id"]) for r in rows
                  if r["scene_name"] == scene and r["camera_name"] == camera
                  and r["included_in_public_release"] == "True")


# ---------------------------------------------------------------------------------------------------- writers
def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray | None = None, label: np.ndarray | None = None):
    from plyfile import PlyData, PlyElement

    fields = [("x", "f4"), ("y", "f4"), ("z", "f4")]
    if rgb is not None:
        fields += [("nx", "f4"), ("ny", "f4"), ("nz", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    if label is not None:
        fields += [("label", "u2")]
    el = np.zeros(len(xyz), dtype=fields)
    el["x"], el["y"], el["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if rgb is not None:
        el["red"], el["green"], el["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    if label is not None:
        el["label"] = label
    PlyData([PlyElement.describe(el, "vertex")]).write(str(path))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", default="ai_048_010")
    ap.add_argument("--cameras", nargs="+", default=["cam_00", "cam_01"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--pixel-stride", type=int, default=4, help="position-map stride for the point cloud")
    ap.add_argument("--voxel", type=float, default=0.02, help="voxel size in meters for the point cloud")
    ap.add_argument("--test-every", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    from PIL import Image

    out = Path(args.out)
    for sub in ("images", "sparse/0", "gt/render", "gt/points", "_cache"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    split_csv = out / "_cache" / Path(SPLIT_PATH).name
    camera_csv = out / "_cache" / Path(CAMERA_PATH).name
    for path, rel in ((split_csv, SPLIT_PATH), (camera_csv, CAMERA_PATH)):
        if not path.is_file():
            urllib.request.urlretrieve(RAW.format(commit=ML_HYPERSIM_COMMIT) + rel, path)

    t0 = time.time()
    z = open_scene_zip(args.scene)
    meta_rows = csv.reader(io.StringIO(z.read(f"{args.scene}/_detail/metadata_scene.csv").decode()))
    scene_meta = {r[0]: r[1] for r in meta_rows if len(r) == 2}
    m_per_unit = float(scene_meta["meters_per_asset_unit"])
    hfov = camera_hfov(args.scene, camera_csv)
    k = intrinsics_from_fov(WIDTH, HEIGHT, hfov)

    jobs = []  # (camera, frame, R_world_cam, center_m)
    for cam in args.cameras:
        det = f"{args.scene}/_detail/{cam}"
        pos = read_h5(z.read(f"{det}/camera_keyframe_positions.hdf5")) * m_per_unit
        rot = read_h5(z.read(f"{det}/camera_keyframe_orientations.hdf5"))
        for f in public_frames(args.scene, cam, split_csv):
            jobs.append((cam, f, rot[f].astype(np.float64), pos[f].astype(np.float64)))

    def fetch(job):
        cam, f, _, _ = job
        zz = open_scene_zip(args.scene)  # one connection per thread: ZipFile is not thread safe
        base = f"{args.scene}/images/scene_{cam}"
        names = {
            "color": f"{base}_final_hdf5/frame.{f:04d}.color.hdf5",
            "entity": f"{base}_geometry_hdf5/frame.{f:04d}.render_entity_id.hdf5",
            "semantic": f"{base}_geometry_hdf5/frame.{f:04d}.semantic.hdf5",
            "position": f"{base}_geometry_hdf5/frame.{f:04d}.position.hdf5",
        }
        return {key: read_h5(zz.read(name)) for key, name in names.items()}

    cache = {}
    with ThreadPoolExecutor(args.workers) as ex:
        for job, arrays in zip(jobs, ex.map(fetch, jobs)):
            cache[(job[0], job[1])] = arrays
    t_fetch = time.time() - t0

    # One exposure for the whole scene (median of the per-frame scales): 3DGS assumes constant appearance.
    scales = [tonemap_scale(a["color"].astype(np.float64), a["entity"] != -1) for a in cache.values()]
    scale = float(np.median(scales))

    names, cam_lines, pts, cols, labs, reproj = [], [], [], [], [], []
    rng = np.random.default_rng(0)
    for idx, (cam, f, r_wc, c) in enumerate(jobs, start=1):
        a = cache[(cam, f)]
        name = f"c{cam[-2:]}_{f:04d}"
        names.append((cam, name))
        rgb = tonemap(a["color"].astype(np.float64), scale)
        Image.fromarray(rgb).save(out / "images" / f"{name}.png")
        Image.fromarray(nyu40_to_render(a["semantic"])).save(out / "gt" / "render" / f"{name}.png")
        r_cw, t_cw = hypersim_to_colmap(r_wc, c)
        q = rotmat_to_qvec(r_cw)
        cam_lines.append(f"{idx} {q[0]:.12f} {q[1]:.12f} {q[2]:.12f} {q[3]:.12f} "
                         f"{t_cw[0]:.12f} {t_cw[1]:.12f} {t_cw[2]:.12f} 1 {name}.png\n\n")
        p = a["position"].astype(np.float64) * m_per_unit
        ok = np.isfinite(p).all(axis=-1)
        s = args.pixel_stride
        sub = (slice(s // 2, None, s), slice(s // 2, None, s))
        pts.append(p[sub][ok[sub]])
        cols.append(rgb[sub][ok[sub]])
        labs.append(a["semantic"][sub][ok[sub]])
        # Self-check: the world position of a pixel must project back to the center of that pixel.
        ii, jj = np.nonzero(ok)
        pick = rng.choice(len(ii), size=min(2000, len(ii)), replace=False)
        uv = project(p[ii[pick], jj[pick]], r_cw, t_cw, k)
        reproj.append(np.hypot(uv[:, 0] - (jj[pick] + 0.5), uv[:, 1] - (ii[pick] + 0.5)))

    (out / "sparse/0/cameras.txt").write_text(
        f"# Camera list with one line of data per camera:\n1 PINHOLE {WIDTH} {HEIGHT} {k[0]:.9f} {k[1]:.9f} "
        f"{k[2]:.9f} {k[3]:.9f}\n")
    (out / "sparse/0/images.txt").write_text("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n" + "".join(cam_lines))

    xyz, rgb, lab = voxel_majority(np.concatenate(pts), np.concatenate(cols), np.concatenate(labs), args.voxel)
    lab = np.where((lab >= 1) & (lab <= 40), lab, 0)  # 0 = no label (ignore)
    write_ply(out / "sparse/0/points3D.ply", xyz, rgb=rgb)
    write_ply(out / "gt/points" / f"{args.scene}_vh_clean_2.labels.ply", xyz, label=lab)

    test, train = [], []
    for cam in args.cameras:
        cam_names = [n for c_, n in names if c_ == cam]
        for i, n in enumerate(cam_names):
            (test if i % args.test_every == 0 else train).append(f"{n}.png")
    (out / "train_test_lists.json").write_text(json.dumps({"train": train, "test": test}, indent=1))

    gt_all = np.stack([nyu40_to_render(a["semantic"]) for a in cache.values()])
    share = {RENDER_CLASSES[i]: round(float(np.mean(gt_all == i)), 4) for i in range(len(RENDER_CLASSES))}
    share["void"] = round(float(np.mean(gt_all == VOID)), 4)
    pt_share = {name: int(np.isin(lab, [n for n, c_ in NYU40_TO_CLASS.items() if c_ == name]).sum())
                for name in dict.fromkeys(NYU40_TO_CLASS.values())}
    reproj = np.concatenate(reproj)
    meta = {
        "scene": args.scene, "cameras": args.cameras, "frames": len(jobs), "train": len(train), "test": len(test),
        "source": HYPERSIM_URL.format(scene=args.scene), "license": "CC BY-SA 3.0 (Hypersim)",
        "ml_hypersim_commit": ML_HYPERSIM_COMMIT, "meters_per_asset_unit": m_per_unit, "hfov_rad": hfov,
        "intrinsics_fx_fy_cx_cy": k, "exposure_scale": scale,
        "exposure_scale_per_frame_min_max": [float(np.min(scales)), float(np.max(scales))],
        "points": int(len(xyz)), "voxel_m": args.voxel, "pixel_stride": args.pixel_stride,
        "render_gt_pixel_share": share, "point_gt_count": pt_share,
        "reprojection_px_median_max": [float(np.median(reproj)), float(np.max(reproj))],
        "fetch_seconds": round(t_fetch, 1), "total_seconds": round(time.time() - t0, 1),
        "points3D_sha256": hashlib.sha256((out / "sparse/0/points3D.ply").read_bytes()).hexdigest(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
