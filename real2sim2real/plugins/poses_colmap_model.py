"""Poses stage from a shipped COLMAP model: read sparse/0 of a public dataset, no new structure from motion.

Public scans such as Mip-NeRF 360 (Barron et al., CVPR 2022) ship the COLMAP model of the full-size photos
(`sparse/0`: cameras.bin, images.bin, points3D.bin) and smaller copies of the photos (`images_4`). This plugin
keeps those poses and points and writes them in the layout of poses.colmap: cameras.json (world "unknown",
not metric, OpenCV camera axes) and points.npz (xyz, rgb, error, track length) for the metric stage.

Frame order: capture.images sorts the photo files by name and, above `max_frames`, keeps an even subset.
This plugin repeats that rule on the same folder, so frame k of the capture is the photo with the same name
in the model. Intrinsics: COLMAP puts the centre of the first pixel at (0.5, 0.5), OpenCV at (0, 0), so
c_opencv = c_colmap - 0.5; then core/frames.scale_intrinsics maps K to the capture size.
Only distortion-free models (PINHOLE, SIMPLE_PINHOLE) are accepted; Mip-NeRF 360 ships PINHOLE.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core import capture as C
from ..core import frames as F
from ..core.bundle import SceneBundle
from .poses import write_cameras

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def capture_names(images_dir: Path, max_frames: int = 300) -> list[str]:
    """File names of the capture frames, in capture order: the selection rule of capture.images."""
    files = sorted(p.name for p in Path(images_dir).expanduser().iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if len(files) > max_frames:
        files = [files[i] for i in np.linspace(0, len(files) - 1, max_frames).round().astype(int)]
    return files


def colmap_K_to_capture(K_colmap: np.ndarray, model_size: tuple[int, int], capture_size: tuple[int, int]) -> np.ndarray:
    """K of the capture frames (OpenCV pixel centres) from K of the model (COLMAP pixel centres).

    model_size and capture_size are (width, height)."""
    K = np.array(K_colmap, float)
    K[0, 2] -= 0.5
    K[1, 2] -= 0.5
    return F.scale_intrinsics(K, capture_size[0] / model_size[0], capture_size[1] / model_size[1])


def run(scene: Path, out: Path, params: dict) -> dict:
    import pycolmap
    sb = SceneBundle(scene)
    cap = C.read(sb.capture_dir)
    model = Path(params["model"]).expanduser()
    names = capture_names(Path(params["images"]), int(params.get("max_frames", 300)))
    if len(names) != cap.n:
        raise ValueError(f"{len(names)} photos in {params['images']} after the frame rule, {cap.n} in the capture")
    rec = pycolmap.Reconstruction(str(model))
    by_name = {img.name: img for img in rec.images.values()}
    index, T_cw, Ks, missing = [], [], [], []
    for k, name in enumerate(names):
        img = by_name.get(name)
        if img is None:
            missing.append(name)
            continue
        cam = rec.cameras[img.camera_id]
        if cam.model.name not in ("PINHOLE", "SIMPLE_PINHOLE"):
            raise ValueError(f"camera model {cam.model.name} has distortion; undistort the photos first")
        T = np.eye(4)
        T[:3, :4] = img.cam_from_world().matrix() if callable(img.cam_from_world) else img.cam_from_world.matrix()
        index.append(k)
        T_cw.append(T)
        Ks.append(colmap_K_to_capture(np.asarray(cam.calibration_matrix(), float), (cam.width, cam.height),
                                      (cap.width, cap.height)))
    if len(index) < 3:
        raise RuntimeError(f"only {len(index)} capture frames are in the model {model}")
    pts = list(rec.points3D.values())
    out = Path(out)
    write_cameras(out / "cameras.json", cap, np.stack(T_cw), world="unknown", metric=False,
                  source=f"poses.colmap_model ({model.parent.parent.name}/{model.parent.name}/{model.name})",
                  index=index, K_override=np.stack(Ks))
    np.savez_compressed(out / "points.npz", xyz=np.array([p.xyz for p in pts]), rgb=np.array([p.color for p in pts]),
                        error=np.array([p.error for p in pts]), track=np.array([p.track.length() for p in pts]))
    cam0 = rec.cameras[by_name[names[index[0]]].camera_id]
    stats = {"registered": len(index), "frames": cap.n, "missing": missing[:20], "points": len(pts),
             "mean_reprojection_error_px": float(np.mean([p.error for p in pts])) if pts else None,
             "camera_model": cam0.model.name, "model_size": [int(cam0.width), int(cam0.height)],
             "capture_size": [cap.width, cap.height], "focal_px": float(Ks[0][0, 0]), "pycolmap": pycolmap.__version__}
    (out / "colmap_report.json").write_text(json.dumps(stats, indent=1) + "\n")
    return stats
