"""Capture stage: bring frames, intrinsics, optional ARKit poses and optional depth into <scene>/capture/."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from ..core import capture as C
from ..core import frames as F


def synthetic(scene: Path, out: Path, params: dict) -> dict:
    """Render the synthetic tabletop (real2sim2real/fixtures/tabletop.py) as a phone capture.

    The truth (scene.xml, object poses, masks, exact poses) goes to <scene>/truth/ for the checks.
    """
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    from ..fixtures import tabletop as T
    cap = T.render(n_frames=params.get("n_frames", 48), width=params.get("width", 640),
                   height=params.get("height", 480), yaw_deg=params.get("yaw_deg", 37.0),
                   seed=params.get("seed", 0))
    depth = cap.depth.copy()
    depth[depth > params.get("depth_max_m", 5.0)] = 0.0  # a phone LiDAR reads up to about 5 m
    C.write(out, cap.images, cap.K, cap.camera_from_world_arkit, depth if params.get("depth", True) else None)
    T.write_truth(cap, Path(scene) / "truth")
    return {"frames": int(len(cap.images)), "width": int(cap.images.shape[2]), "height": int(cap.images.shape[1]),
            "trajectory": "arkit_y_up", "depth": bool(params.get("depth", True))}


def bundle(scene: Path, out: Path, params: dict) -> dict:
    """Import a capture bundle folder or ZIP in the layout of core/capture.py (the capture bundle of the SpAItial API)."""
    src = Path(params["path"]).expanduser()
    tmp = Path(scene) / "capture_runs" / "unzipped"
    cap = C.read(src, extract_to=tmp if src.suffix == ".zip" else None)
    if Path(out).resolve() != cap.root.resolve():
        C.clear(out)
        for sub in ("images", "cameras", "depth"):
            if (cap.root / sub).is_dir():
                shutil.copytree(cap.root / sub, Path(out) / sub, dirs_exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
    C.read(out)  # the copy passes the layout checks
    return {"frames": cap.n, "width": cap.width, "height": cap.height,
            "trajectory": "arkit_y_up" if cap.camera_from_world is not None else None,
            "depth": cap.depth_paths is not None,
            "fx_spread_px": float(np.ptp(cap.K[:, 0, 0]))}


def _polycam_frames(root: Path, corrected: bool = True) -> tuple[list[Path], Path, Path | None]:
    kf = root / "keyframes"
    if not kf.is_dir():
        raise FileNotFoundError(f"{root}: no keyframes/ folder; export 'raw data' with Polycam developer mode on")
    if corrected and (kf / "corrected_images").is_dir():
        img_dir, cam_dir = kf / "corrected_images", kf / "corrected_cameras"
    else:
        img_dir, cam_dir = kf / "images", kf / "cameras"
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    depth_dir = kf / "depth" if (kf / "depth").is_dir() else None
    return images, cam_dir, depth_dir


def polycam(scene: Path, out: Path, params: dict) -> dict:
    """Import a Polycam 'raw data' export (folder or ZIP) as a capture bundle.

    Polycam stores per keyframe a JSON with fx, fy, cx, cy, width, height and t_00 ... t_23: the
    3 x 4 ARKit camera transform (world_from_camera, OpenGL camera axes, +Y-up gravity world, metres),
    the keys that nerfstudio's polycam_utils.py reads (there with other axes). Depth maps are 16-bit PNG in millimetres.
    """
    import json
    from PIL import Image
    src = Path(params["path"]).expanduser()
    if src.suffix == ".zip":
        tmp = Path(scene) / "capture_runs" / "polycam_unzipped"
        C._safe_extract(src, tmp)
        subs = [p for p in tmp.iterdir() if p.is_dir()]
        src = tmp if (tmp / "keyframes").is_dir() else subs[0]
    images, cam_dir, depth_dir = _polycam_frames(src, params.get("corrected", True))
    min_blur = params.get("min_blur_score", 0.0)
    keep, Ks, T_cw, depth = [], [], [], []
    skipped = 0
    for img in images:
        cam = json.loads((cam_dir / f"{img.stem}.json").read_text())
        if cam.get("blur_score", np.inf) < min_blur:
            skipped += 1
            continue
        T_gl = np.array([[cam[f"t_{r}{c}"] for c in range(4)] for r in range(3)] + [[0, 0, 0, 1]], float)
        T_cv = F.convert_world_from_camera(T_gl, cam_src="opengl", cam_dst="opencv")
        T_cw.append(F.invert_rigid(T_cv))
        Ks.append(F.intrinsics_matrix(cam["fx"], cam["fy"], cam["cx"], cam["cy"]))
        keep.append(img)
        if depth_dir is not None:
            d = depth_dir / f"{img.stem}.png"
            depth.append(np.asarray(Image.open(d), dtype=np.float32) / 1000.0 if d.exists() else None)
    if not keep:
        raise ValueError("no frame left after the blur filter")
    frames = [np.asarray(Image.open(p).convert("RGB")) for p in keep]
    use_depth = bool(depth) and all(d is not None for d in depth)
    C.write(out, frames, np.stack(Ks), np.stack(T_cw), depth if use_depth else None)
    return {"frames": len(keep), "skipped_blur": skipped, "width": int(frames[0].shape[1]),
            "height": int(frames[0].shape[0]), "trajectory": "arkit_y_up", "depth": use_depth,
            "source": "polycam_" + ("corrected" if "corrected" in cam_dir.name else "raw")}


def images(scene: Path, out: Path, params: dict) -> dict:
    """Import a folder of photos or one video, without poses or depth (for example a public scan).

    The intrinsics are a guess (focal = focal_factor x long side, centre of the picture) until a
    poses plugin estimates them. Video frames are sampled evenly; params: max_frames, max_side.
    """
    from PIL import Image
    src = Path(params["path"]).expanduser()
    max_side = params.get("max_side", 1920)
    if src.is_dir():
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        frames = [np.asarray(Image.open(p).convert("RGB")) for p in files]
    else:
        import av
        with av.open(str(src)) as c:
            frames = [f.to_ndarray(format="rgb24") for f in c.decode(c.streams.video[0])]
    n_max = params.get("max_frames", 300)
    if len(frames) > n_max:
        frames = [frames[i] for i in np.linspace(0, len(frames) - 1, n_max).round().astype(int)]
    h, w = frames[0].shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        size = (int(round(w * s)), int(round(h * s)))
        frames = [np.asarray(Image.fromarray(f).resize(size, Image.LANCZOS)) for f in frames]
        h, w = frames[0].shape[:2]
    f = params.get("focal_factor", 1.2) * max(h, w)
    K = F.intrinsics_matrix(f, f, (w - 1) / 2, (h - 1) / 2)
    C.write(out, frames, K, None, None)
    return {"frames": len(frames), "width": int(w), "height": int(h), "trajectory": None, "depth": False,
            "intrinsics": "guess", "source": src.name}
