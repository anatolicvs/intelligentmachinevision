"""Poses stage without ARKit: structure from motion with pycolmap (BSD-3).

SIFT features, exhaustive matching (captures of a few hundred frames), incremental mapping, one
shared camera (SIMPLE_PINHOLE by default: square pixels). Output: cameras.json in the reconstruction world (world "unknown", not
metric, OpenCV camera axes, as COLMAP stores cam_from_world) and points.npz (xyz, rgb, error,
track length) for the metric stage and the splat start. Frames that do not register are left out.

align_to_capture (for a capture with a trajectory, for example ARKit): the trajectory stays the pose
source. SfM then only gives the points: they move into the trajectory world by the Sim(3) between the
registered SfM camera centres and the trajectory centres (Umeyama). cameras.json then lists every
frame with its capture pose and capture K (world "y_up", metric), and the report gives the fit error.

Pixel centres: COLMAP puts the centre of the top-left pixel at (0.5, 0.5), cameras.json at (0, 0) (the OpenCV
rule of core/frames.py). So K leaves COLMAP with c - 0.5, and a known capture K goes in with c + 0.5.

Threads: without a limit, pycolmap starts one matcher thread for each core of the machine. Each thread calls OpenBLAS,
whose thread table has a fixed size: with many cores it overflows, and the process crashes or hangs. So the plugin sets
num_threads in all three steps (default: the cores that the process may use, at most MAX_THREADS).
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

from ..core import capture as C
from ..core import frames as F
from ..core import geometry as G
from ..core.bundle import SceneBundle
from .poses import write_cameras


MAX_THREADS = 16


def thread_count(params: dict) -> int:
    """num_threads of the parameters, or the cores that this process may use, at most MAX_THREADS."""
    return int(params.get("num_threads") or min(len(os.sched_getaffinity(0)), MAX_THREADS))


def opencv_cameras(views, names: dict[str, int]) -> tuple[list[int], list[np.ndarray], list[np.ndarray]]:
    """Capture index, camera_from_world (4 x 4) and K (OpenCV pixel centres) of each registered image.

    views: (image name, cam_from_world 3 x 4, camera model name, K with COLMAP pixel centres), any order.
    names: image name -> capture frame index. The output follows the capture order.
    """
    index, T_cw, Ks = [], [], []
    for name, cam_from_world, model, K_colmap in sorted(views, key=lambda v: names[v[0]]):
        if model not in ("PINHOLE", "SIMPLE_PINHOLE"):
            raise ValueError(f"camera model {model} has distortion; undistort first or use PINHOLE")
        T = np.eye(4)
        T[:3, :4] = cam_from_world
        index.append(names[name])
        T_cw.append(T)
        Ks.append(F.convert_intrinsics(K_colmap, "colmap", "opencv"))
    return index, T_cw, Ks


def cameras_from_reconstruction(rec, names: dict[str, int]):
    """opencv_cameras of a pycolmap Reconstruction."""
    views = []
    for img in rec.images.values():
        cam = rec.cameras[img.camera_id]
        pose = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        views.append((img.name, pose.matrix(), cam.model.name, np.asarray(cam.calibration_matrix(), float)))
    return opencv_cameras(views, names)


def run(scene: Path, out: Path, params: dict) -> dict:
    import pycolmap
    sb = SceneBundle(scene)
    cap = C.read(sb.capture_dir)
    out = Path(out)
    work = out / "colmap"
    shutil.rmtree(work, ignore_errors=True)
    (work / "sparse").mkdir(parents=True)
    db = work / "database.db"
    reader = pycolmap.ImageReaderOptions()
    k0 = cap.K[0]
    if params.get("use_capture_intrinsics", False):  # known K, for example from ARKit
        k0 = F.convert_intrinsics(k0, "opencv", "colmap")
        reader.camera_params = f"{k0[0, 0]},{k0[1, 1]},{k0[0, 2]},{k0[1, 2]}"
    sift, matching, mapping = (pycolmap.SiftExtractionOptions(), pycolmap.SiftMatchingOptions(),
                               pycolmap.IncrementalPipelineOptions())
    sift.num_threads = matching.num_threads = mapping.num_threads = threads = thread_count(params)
    sift.max_num_features = params.get("max_features", 8192)
    pycolmap.extract_features(db, cap.root / "images", camera_mode=pycolmap.CameraMode.SINGLE,
                              camera_model="PINHOLE" if reader.camera_params else params.get("camera_model", "SIMPLE_PINHOLE"), reader_options=reader,
                              sift_options=sift)
    pycolmap.match_exhaustive(db, sift_options=matching)
    maps = pycolmap.incremental_mapping(db, cap.root / "images", work / "sparse", options=mapping)
    if not maps:
        raise RuntimeError("COLMAP registered no model")
    rec = max(maps.values(), key=lambda r: r.num_reg_images())
    index, T_cw, Ks = cameras_from_reconstruction(rec, {p.name: i for i, p in enumerate(cap.image_paths)})
    pts = list(rec.points3D.values())
    xyz = np.array([p.xyz for p in pts])
    extra = {}
    if params.get("align_to_capture", False):
        if cap.camera_from_world is None:
            raise ValueError("align_to_capture needs cameras/camera_trajectory.json in the capture")
        al = G.align_trajectories(F.invert_rigid(np.stack(T_cw)), cap.world_from_camera()[index])
        xyz = al.sim3.apply(xyz)
        extra = {"sfm_to_capture": al.to_json()}
        write_cameras(out / "cameras.json", cap, cap.camera_from_world, world="y_up", metric=True,
                      source="capture trajectory; points from poses.colmap", extra=extra)
    else:
        write_cameras(out / "cameras.json", cap, np.stack(T_cw), world="unknown", metric=False,
                      source="poses.colmap", index=index, K_override=np.stack(Ks))
    np.savez_compressed(out / "points.npz", xyz=xyz, rgb=np.array([p.color for p in pts]),
                        error=np.array([p.error for p in pts]), track=np.array([p.track.length() for p in pts]))
    stats = {"registered": len(index), "frames": cap.n, "points": len(pts), **extra,
             "mean_reprojection_error_px": float(np.mean([p.error for p in pts])) if pts else None,
             "camera_model": rec.cameras[rec.images[next(iter(rec.images))].camera_id].model.name,
             "focal_px": float(Ks[0][0, 0]), "pycolmap": pycolmap.__version__, "num_threads": threads}
    (out / "colmap_report.json").write_text(json.dumps(stats, indent=1) + "\n")
    return stats
