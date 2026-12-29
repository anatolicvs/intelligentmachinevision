"""The mapping lesson in one run: TSDF, ESDF, mesh, clearance. Prints measured numbers and saves one figure.

Run (from the repository root):  pixi run -e gpusim map-demo
Steps 1 to 3 use the ball scene, where the true distance has a formula. Step 4 uses the SO-101 table.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_imv")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fundamentals.gpu_physics import so101  # noqa: E402
from fundamentals.tsdf_mapping import esdf, mesh, scenes, so101_map, tsdf  # noqa: E402

VOXEL = 0.01
RESOLUTION = (160, 120)
BOUNDS = ([-0.3, -0.3, -0.06], [0.3, 0.3, 0.4])
FIGURE = Path(__file__).resolve().parent / "figures" / "tsdf_mapping_demo.png"


def ball_map(views: int, sigma: float = 0.0, weighting: str = tsdf.WEIGHTING) -> tsdf.VoxelGrid:
    model, data = scenes.ball_scene()
    intrinsic = so101.pinhole(60.0, RESOLUTION)
    poses = scenes.ring_poses([0, 0, 0.1], 0.6, 0.35, 8)[:views]
    images = scenes.capture(model, data, poses, intrinsic, RESOLUTION, max_depth=3.0, sigma_at_1m=sigma)
    grid = tsdf.VoxelGrid.from_bounds(*BOUNDS, VOXEL)
    for (rotation, position), depth in zip(poses, images):
        tsdf.integrate(grid, depth, intrinsic, rotation, position, weighting=weighting)
    return grid


def main() -> None:
    rows = []
    maps = {}
    for views in (1, 2, 4, 8):
        grid = ball_map(views)
        maps[views] = grid
        truth = scenes.ball_scene_distance(grid.centers())
        free = grid.observed & (truth > 0.5 * VOXEL) & (truth < 0.2)
        field = esdf.esdf(grid)
        vertices, faces = mesh.extract_mesh(grid)
        mesh_err = np.abs(scenes.ball_scene_distance(vertices)).mean() if len(vertices) else np.nan
        rows.append((views, grid.observed.mean() * 100, grid.block_count(),
                     np.abs(field - truth)[free].mean() * 1000, mesh_err * 1000, len(faces)))
    print("Steps 1-3, ball scene, 1 cm voxels")
    print("views | seen % | 8x8x8 blocks | ESDF error mm | mesh error mm | triangles")
    for r in rows:
        print(f"{r[0]:5d} | {r[1]:6.1f} | {r[2]:12d} | {r[3]:13.2f} | {r[4]:13.2f} | {r[5]:9d}")
    dense_blocks = int(np.prod([np.ceil(s / tsdf.VOXELS_PER_BLOCK_SIDE) for s in maps[8].shape]))
    print(f"dense grid: {dense_blocks} blocks")

    print("\nStep 4, SO-101 table, clearance of a straight joint motion")
    so101_map.main()

    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150)
    grid = maps[8]
    k = int(round((0.15 - grid.origin[2]) / VOXEL - 0.5))  # the slice through the ball center
    extent = [grid.origin[1], grid.origin[1] + grid.shape[1] * VOXEL, grid.origin[0], grid.origin[0] + grid.shape[0] * VOXEL]
    tsdf_slice = np.where(grid.observed[:, :, k], grid.distance[:, :, k], np.nan)
    im0 = axes[0].imshow(tsdf_slice, origin="lower", extent=extent, cmap="coolwarm", vmin=-0.04, vmax=0.04)
    axes[0].set_title("Step 1: TSDF at z = 0.15 m (8 views)")
    fig.colorbar(im0, ax=axes[0], label="m")
    im1 = axes[1].imshow(esdf.esdf(grid)[:, :, k], origin="lower", extent=extent, cmap="viridis")
    axes[1].set_title("Step 2: ESDF at z = 0.15 m")
    fig.colorbar(im1, ax=axes[1], label="m")
    views = [r[0] for r in rows]
    axes[2].plot(views, [r[3] for r in rows], "-o", label="ESDF error (seen free space)")
    axes[2].plot(views, [r[4] for r in rows], "-s", label="mesh error")
    axes[2].set_xlabel("depth views fused")
    axes[2].set_ylabel("mean error [mm]")
    axes[2].set_title("Step 3: more views, better map")
    axes[2].grid(alpha=0.3)
    axes[2].legend()
    for ax in axes[:2]:
        ax.set_xlabel("y [m]")
        ax.set_ylabel("x [m]")
    fig.tight_layout()
    fig.savefig(FIGURE)
    print(f"\nfigure: {FIGURE}")


if __name__ == "__main__":
    main()
