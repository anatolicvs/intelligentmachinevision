#!/usr/bin/env python3
"""Cross-check: the real nvblox (nvblox_torch 0.0.10, CUDA) against the NumPy lesson fundamentals/tsdf_mapping.

The lesson claims to follow the nvblox update rules line by line. This script feeds the SAME depth
images to both and compares the maps voxel by voxel, and both maps with the exact distance of the ball scene.

Needs a GPU with sm_75 or newer (the wheel has kernels for sm_75, 80, 86, 89, 90; not for the V100, sm_70).
Environment: /data/dust/group/it/crystalsfirst/aytac/nvblox_torch/venv (uv, torch 2.9.1, nvblox_torch cu12ubuntu22).
Run on a GPU node: sbatch slurms/nvblox_torch_check.sh. Output: perception/figures/nvblox_torch_check.json
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from fundamentals.gpu_physics import so101  # noqa: E402
from fundamentals.tsdf_mapping import esdf, scenes, tsdf  # noqa: E402

VOXEL = 0.01
RESOLUTION = (160, 120)
BOUNDS = ([-0.3, -0.3, -0.06], [0.3, 0.3, 0.4])
VIEWS = 8
OUT = REPO_ROOT / "perception" / "figures" / "nvblox_torch_check.json"
# MuJoCo camera (x right, y up, view along -z) to OpenCV camera (x right, y down, view along +z), used by nvblox.
MJ_TO_CV = np.diag([1.0, -1.0, -1.0])


def frames():
    model, data = scenes.ball_scene()
    intrinsic = so101.pinhole(60.0, RESOLUTION)
    poses = scenes.ring_poses([0, 0, 0.1], 0.6, 0.35, 8)[:VIEWS]
    images = scenes.capture(
        model, data, poses, intrinsic, RESOLUTION, max_depth=3.0, sigma_at_1m=0.0
    )
    return intrinsic, poses, images


def numpy_map(intrinsic, poses, images) -> tsdf.VoxelGrid:
    grid = tsdf.VoxelGrid.from_bounds(*BOUNDS, VOXEL)
    for (rotation, position), depth in zip(poses, images):
        tsdf.integrate(grid, depth, intrinsic, rotation, position)
    return grid


def nvblox_map(intrinsic, poses, images):
    from nvblox_torch.mapper import Mapper, QueryType
    from nvblox_torch.projective_integrator_types import ProjectiveIntegratorType
    from nvblox_torch.sensor import Sensor

    fx, fy, cx, cy = intrinsic
    sensor = Sensor.from_camera(
        fu=fx, fv=fy, cu=cx, cv=cy, width=RESOLUTION[0], height=RESOLUTION[1]
    )
    mapper = Mapper(
        voxel_sizes_m=[VOXEL], integrator_types=[ProjectiveIntegratorType.TSDF]
    )
    times = []
    for (rotation, position), depth in zip(poses, images):
        t_w_c = np.eye(4, dtype=np.float32)
        t_w_c[:3, :3] = np.asarray(rotation) @ MJ_TO_CV
        t_w_c[:3, 3] = position
        d = torch.from_numpy(np.ascontiguousarray(depth, dtype=np.float32)).cuda()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        mapper.add_depth_frame(d, torch.from_numpy(t_w_c), sensor)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    mapper.update_esdf()
    torch.cuda.synchronize()
    esdf_ms = (time.perf_counter() - t0) * 1000.0
    return mapper, QueryType, times, esdf_ms


def main() -> None:
    intrinsic, poses, images = frames()
    grid = numpy_map(intrinsic, poses, images)
    field_np = esdf.esdf(grid)
    centers = grid.centers().reshape(-1, 3)
    truth = scenes.ball_scene_distance(centers)

    mapper, QueryType, frame_ms, esdf_ms = nvblox_map(intrinsic, poses, images)
    q = torch.from_numpy(centers.astype(np.float32)).cuda()
    tsdf_nv = (
        mapper.query_layer(QueryType.TSDF, q, mapper_id=0).cpu().numpy()
    )  # [distance, weight]
    # ESDF queries take (x, y, z, sphere radius); radius 0 gives the plain distance (tests/test_query_esdf.py).
    q4 = torch.cat([q, torch.zeros_like(q[:, :1])], dim=1).contiguous()
    esdf_nv = (
        mapper.query_layer(QueryType.ESDF, q4, mapper_id=0).cpu().numpy().reshape(-1)
    )

    d_np, w_np = grid.distance.reshape(-1), grid.weight.reshape(-1)
    d_nv, w_nv = tsdf_nv[:, 0], tsdf_nv[:, 1]
    seen_np, seen_nv = w_np > 0, w_nv > 0
    both = seen_np & seen_nv
    trunc = tsdf.TRUNCATION_VOXELS * VOXEL
    band = both & (
        np.abs(truth) < trunc
    )  # the surface band, where both maps carry information
    free = both & (truth > 0.5 * VOXEL) & (truth < 0.2)
    result = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "nvblox_torch": (
            __import__("nvblox_torch").__version__
            if hasattr(__import__("nvblox_torch"), "__version__")
            else "0.0.10"
        ),
        "host": platform.node(),
        "voxel_m": VOXEL,
        "views": VIEWS,
        "observed_voxels": {
            "numpy": int(seen_np.sum()),
            "nvblox": int(seen_nv.sum()),
            "both": int(both.sum()),
            "jaccard": round(float(both.sum() / max(1, (seen_np | seen_nv).sum())), 4),
        },
        "tsdf_band_vs_each_other_mm": {
            "mean_abs": round(float(np.abs(d_np - d_nv)[band].mean() * 1000), 3),
            "p95_abs": round(
                float(np.percentile(np.abs(d_np - d_nv)[band], 95) * 1000), 3
            ),
        },
        "tsdf_band_vs_truth_mm": {
            "numpy": round(float(np.abs(d_np - truth)[band].mean() * 1000), 3),
            "nvblox": round(float(np.abs(d_nv - truth)[band].mean() * 1000), 3),
        },
        "weight_band": {
            "numpy_mean": round(float(w_np[band].mean()), 4),
            "nvblox_mean": round(float(w_nv[band].mean()), 4),
            "max_numpy": round(float(w_np.max()), 4),
            "max_nvblox": round(float(w_nv.max()), 4),
        },
        "esdf_free_space_vs_truth_mm": {
            "numpy": round(
                float(np.abs(field_np.reshape(-1) - truth)[free].mean() * 1000), 3
            ),
            "nvblox": round(float(np.abs(esdf_nv - truth)[free].mean() * 1000), 3),
        },
        "gpu_ms": {
            "integrate_per_frame_median": round(
                float(np.median(frame_ms[1:] or frame_ms)), 3
            ),
            "integrate_first_frame": round(float(frame_ms[0]), 3),
            "esdf_update": round(esdf_ms, 3),
        },
        "conventions": "MuJoCo camera -> OpenCV camera via diag(1,-1,-1); voxel centers at (k + 0.5) * voxel in both maps",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
