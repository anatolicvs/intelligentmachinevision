"""Step 3 of the map: a triangle mesh of the surface, for the eyes.

Plain words. The surface is where the TSDF changes sign. Marching cubes looks at each
cube of 8 neighbor voxels. If some corners are positive and some negative, the surface
passes through the cube, and the algorithm puts triangles there.
nvblox does this per block on the GPU (third_party/nvblox/nvblox/include/nvblox/mesh/mesh_integrator.h).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fundamentals.tsdf_mapping.tsdf import VoxelGrid


def extract_mesh(grid: VoxelGrid, min_weight: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (n, 3) in world coordinates and triangles (m, 3). Cubes with an unseen corner give no triangle."""
    from skimage import measure

    seen = grid.weight >= min_weight
    if not seen.any() or grid.distance[seen].min() >= 0.0 or grid.distance[seen].max() <= 0.0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int)
    vertices, faces, _, _ = measure.marching_cubes(grid.distance, level=0.0, spacing=(grid.voxel_size,) * 3)

    # Keep a triangle only when all 8 corner voxels of its cube were seen.
    # An unseen voxel holds the start value 0, and 0 means "on the surface":
    # without this filter the border between seen and unseen space becomes a false wall.
    ok = complete_cubes(seen)
    cube = np.floor(vertices[faces].mean(axis=1) / grid.voxel_size).astype(int)
    cube = np.clip(cube, 0, np.array(ok.shape) - 1)
    faces = faces[ok[cube[:, 0], cube[:, 1], cube[:, 2]]]
    used = np.unique(faces)
    renumber = np.full(len(vertices), -1, dtype=int)
    renumber[used] = np.arange(len(used))
    return vertices[used] + grid.origin + 0.5 * grid.voxel_size, renumber[faces]


def complete_cubes(seen: np.ndarray) -> np.ndarray:
    """True for each cube whose 8 corner voxels were all seen. Entry [i, j, k] is the cube with lowest corner (i, j, k)."""
    ok = np.ones(tuple(n - 1 for n in seen.shape), dtype=bool)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                ok &= seen[dx:seen.shape[0] - 1 + dx, dy:seen.shape[1] - 1 + dy, dz:seen.shape[2] - 1 + dz]
    return ok


def save_ply(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Write an ASCII PLY file. MeshLab, Blender and Rerun open it."""
    lines = ["ply", "format ascii 1.0", f"element vertex {len(vertices)}", "property float x", "property float y",
             "property float z", f"element face {len(faces)}", "property list uchar int vertex_indices", "end_header"]
    lines += [f"{x:.5f} {y:.5f} {z:.5f}" for x, y, z in vertices]
    lines += [f"3 {a} {b} {c}" for a, b, c in faces]
    Path(path).write_text("\n".join(lines) + "\n")
