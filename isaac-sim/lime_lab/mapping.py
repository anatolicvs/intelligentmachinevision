"""2D occupancy grid from LiDAR scans, and TSDF and ESDF from depth images, for ``lime_room``.

All poses are inputs: nothing in this module estimates them.
``compare_maps`` is the map score of Lime Tutorial 14 (``isaac/14_slam.py``).
TSDF and ESDF come from ``fundamentals/tsdf_mapping/``, a NumPy version of the nvblox update rule.
"""

from __future__ import annotations

import math
import sys
from typing import Tuple

import numpy as np

from . import constants as C
from .sensor_fusion import sanitize_lidar_scan

if str(C.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(C.REPO_ROOT))

from fundamentals.tsdf_mapping import esdf as _esdf  # noqa: E402
from fundamentals.tsdf_mapping import tsdf as _tsdf  # noqa: E402


class OccupancyGrid2D:
    """2D occupancy grid in log-odds. The default bounds enclose ``lime_room`` and its walls."""

    def __init__(
        self,
        x_bounds: Tuple[float, float] = (-2.2, 4.2),
        y_bounds: Tuple[float, float] = (-2.7, 2.7),
        resolution: float = 0.05,
        l_occ: float = 0.85,
        l_free: float = -0.35,
        l_min: float = -3.0,
        l_max: float = 4.0,
    ):
        self.ox = float(x_bounds[0])
        self.oy = float(y_bounds[0])
        self.resolution = float(resolution)
        self.width = int(round((x_bounds[1] - x_bounds[0]) / self.resolution))
        self.height = int(round((y_bounds[1] - y_bounds[0]) / self.resolution))
        self.l_occ = float(l_occ)
        self.l_free = float(l_free)
        self.l_min = float(l_min)
        self.l_max = float(l_max)
        self.log_odds = np.zeros((self.height, self.width), dtype=np.float32)
        self.scans_integrated = 0
        self.total_hit_beams = 0
        self.phantom_hit_count = 0

    def world_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        col = int(math.floor((x - self.ox) / self.resolution))
        row = int(math.floor((y - self.oy) / self.resolution))
        return row, col

    def integrate_scan(
        self,
        pose: np.ndarray,
        ranges: np.ndarray,
        angles: np.ndarray,
        apply_scan_fix: bool = True,
        max_range: float = C.LIDAR_MAX_RANGE,
    ) -> None:
        """Add one scan, taken at ``pose`` = [x, y, yaw], to the grid.

        With ``apply_scan_fix=False`` a raw ``-1.0`` counts as a range. It marks a cell 1 m away, on the opposite
        side of the beam. slam_toolbox reads the raw scan in the same way (Lime Tutorial 14).
        """
        r_arr = sanitize_lidar_scan(ranges) if apply_scan_fix else np.asarray(ranges, dtype=np.float64)
        rx, ry, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        self.scans_integrated += 1

        for r, ang in zip(r_arr, angles):
            if np.isnan(r):
                continue
            beam_angle = yaw + float(ang)
            c_a, s_a = math.cos(beam_angle), math.sin(beam_angle)

            if np.isinf(r):
                # No return: free up to max_range, no occupied cell
                n_steps = int(max_range / self.resolution)
                ts = np.linspace(self.resolution, max_range - self.resolution, max(1, n_steps))
                xs = rx + ts * c_a
                ys = ry + ts * s_a
                cols = np.floor((xs - self.ox) / self.resolution).astype(int)
                rows = np.floor((ys - self.oy) / self.resolution).astype(int)
                ok = (cols >= 0) & (cols < self.width) & (rows >= 0) & (rows < self.height)
                self.log_odds[rows[ok], cols[ok]] = np.clip(
                    self.log_odds[rows[ok], cols[ok]] + self.l_free, self.l_min, self.l_max
                )
            else:
                self.total_hit_beams += 1
                if r < C.LIDAR_MIN_RANGE:
                    self.phantom_hit_count += 1
                # A raw -1.0 gives a point 1 m away on the opposite side of the beam
                hit_x = rx + float(r) * c_a
                hit_y = ry + float(r) * s_a
                if r > 0.0:
                    n_steps = max(1, int(r / self.resolution) - 1)
                    ts = np.linspace(self.resolution, max(self.resolution, r - self.resolution), n_steps)
                    xs = rx + ts * c_a
                    ys = ry + ts * s_a
                    cols = np.floor((xs - self.ox) / self.resolution).astype(int)
                    rows = np.floor((ys - self.oy) / self.resolution).astype(int)
                    ok = (cols >= 0) & (cols < self.width) & (rows >= 0) & (rows < self.height)
                    self.log_odds[rows[ok], cols[ok]] = np.clip(
                        self.log_odds[rows[ok], cols[ok]] + self.l_free, self.l_min, self.l_max
                    )
                hr, hc = self.world_to_cell(hit_x, hit_y)
                if 0 <= hr < self.height and 0 <= hc < self.width:
                    self.log_odds[hr, hc] = float(np.clip(self.log_odds[hr, hc] + self.l_occ, self.l_min, self.l_max))

    @property
    def phantom_fraction(self) -> float:
        """Share of the finite beams that are shorter than the minimum range."""
        return float(self.phantom_hit_count / self.total_hit_beams) if self.total_hit_beams > 0 else 0.0

    @property
    def occupied_mask(self) -> np.ndarray:
        return self.log_odds > 0.6

    @property
    def free_mask(self) -> np.ndarray:
        return self.log_odds < -0.3

    def to_ros_trinary(self) -> np.ndarray:
        """uint8 image: 254 free, 205 unknown, 0 occupied. Row 0 is the lowest y."""
        out = np.full((self.height, self.width), 205, dtype=np.uint8)
        out[self.free_mask] = 254
        out[self.occupied_mask] = 0
        return out


def build_ground_truth_grid(
    x_bounds: Tuple[float, float] = (-2.2, 4.2),
    y_bounds: Tuple[float, float] = (-2.7, 2.7),
    resolution: float = 0.05,
    include_cone: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """Occupancy of ``lime_room`` at LiDAR height, from the box list. A cell counts by the position of its centre.

    Returns ``(occupied_mask, free_mask, ox, oy, resolution)``. ``free_mask`` covers only cells inside the room.
    """
    ox, oy = float(x_bounds[0]), float(y_bounds[0])
    w = int(round((x_bounds[1] - x_bounds[0]) / resolution))
    h = int(round((y_bounds[1] - y_bounds[0]) / resolution))
    rows, cols = np.indices((h, w))
    wx = ox + (cols + 0.5) * resolution
    wy = oy + (rows + 0.5) * resolution

    occ = np.zeros((h, w), dtype=bool)
    for _name, cx, cy, sx, sy, sz in C.all_room_boxes(include_cone=include_cone):
        if sz < C.LIDAR_HEIGHT:
            continue
        in_box = (np.abs(wx - cx) <= 0.5 * sx) & (np.abs(wy - cy) <= 0.5 * sy)
        occ |= in_box

    in_room = (wx >= C.ROOM_X[0]) & (wx <= C.ROOM_X[1]) & (wy >= C.ROOM_Y[0]) & (wy <= C.ROOM_Y[1])
    free = in_room & (~occ)
    return occ, free, ox, oy, resolution


def _dilate(mask: np.ndarray, cells: int) -> np.ndarray:
    out = mask.copy()
    for dy in range(-cells, cells + 1):
        for dx in range(-cells, cells + 1):
            out |= np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
    return out


def compare_maps(
    est_occ: np.ndarray,
    est_ox: float,
    est_oy: float,
    est_res: float,
    truth_occ: np.ndarray,
    truth_free: np.ndarray,
    truth_ox: float,
    truth_oy: float,
    truth_res: float,
    tolerance_m: float = 0.10,
) -> Tuple[float, float]:
    """Precision and recall of an estimated map. Port of ``compare_maps`` in ``14_slam.py`` (Lime Tutorial 14).

    Precision: share of the estimated occupied cells that lie within ``tolerance_m`` of a true occupied cell.
    Recall: share of the true wall faces towards the room that have an estimated cell within ``tolerance_m``.
    """
    n = max(1, int(round(tolerance_m / truth_res)))

    def cell_centres(mask, ox, oy, res):
        r, c = np.nonzero(mask)
        return np.stack([ox + (c + 0.5) * res, oy + (r + 0.5) * res], axis=1)

    def lookup(mask, ox, oy, res, xy):
        if len(xy) == 0:
            return np.zeros(0, dtype=bool)
        col = np.floor((xy[:, 0] - ox) / res).astype(int)
        row = np.floor((xy[:, 1] - oy) / res).astype(int)
        inside = (col >= 0) & (row >= 0) & (col < mask.shape[1]) & (row < mask.shape[0])
        out = np.zeros(len(xy), dtype=bool)
        out[inside] = mask[row[inside], col[inside]]
        return out

    est_xy = cell_centres(est_occ, est_ox, est_oy, est_res)
    precision = float(lookup(_dilate(truth_occ, n), truth_ox, truth_oy, truth_res, est_xy).mean()) if len(est_xy) else 0.0

    rows, cols = np.indices(truth_occ.shape)
    tx = truth_ox + (cols + 0.5) * truth_res
    ty = truth_oy + (rows + 0.5) * truth_res
    room = (tx > C.ROOM_X[0]) & (tx < C.ROOM_X[1]) & (ty > C.ROOM_Y[0]) & (ty < C.ROOM_Y[1])
    faces = truth_occ & _dilate(truth_free & room, 1)
    face_xy = cell_centres(faces, truth_ox, truth_oy, truth_res)
    recall = float(lookup(_dilate(est_occ, n), est_ox, est_oy, est_res, face_xy).mean()) if len(face_xy) else 0.0
    return precision, recall


def evaluate_scan_phantom_hits(
    pose: np.ndarray,
    ranges: np.ndarray,
    angles: np.ndarray,
    truth_occ: np.ndarray,
    grid_meta: Tuple[float, float, float],
    apply_scan_fix: bool = False,
    tolerance_m: float = 0.10,
) -> dict:
    """Compare the end points of one scan with the true map.

    A phantom hit is a finite range below the minimum range, for example the raw ``-1.0`` of a beam without return.

    Args:
        pose: ``[x, y, yaw]`` in the world frame.
        ranges, angles: ranges [m] and beam angles [rad] in the robot frame.
        truth_occ: occupied mask of :func:`build_ground_truth_grid`.
        grid_meta: ``(ox, oy, resolution)`` of ``truth_occ`` [m].
        apply_scan_fix: replace ``-1.0`` by ``+inf`` first. These beams then have no end point.
        tolerance_m: an end point within this distance of an occupied cell is on a wall.

    Returns:
        dict with ``total_hits``, ``true_wall_hits``, ``phantom_hits``, ``false_interior_hits`` (not on a wall),
        ``hit_precision``, ``phantom_fraction``, ``hit_xy`` and ``phantom_mask``.
    """
    r_arr = sanitize_lidar_scan(ranges) if apply_scan_fix else np.asarray(ranges, dtype=np.float64)
    ang_arr = np.asarray(angles, dtype=np.float64)
    finite = np.isfinite(r_arr)
    r_fin = r_arr[finite]
    ang_fin = ang_arr[finite]

    rx, ry, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    beam_angles = yaw + ang_fin
    if len(r_fin) > 0:
        hit_xy = np.stack([rx + r_fin * np.cos(beam_angles), ry + r_fin * np.sin(beam_angles)], axis=1)
    else:
        hit_xy = np.zeros((0, 2), dtype=np.float64)

    ox, oy, res = float(grid_meta[0]), float(grid_meta[1]), float(grid_meta[2])
    n = max(1, int(round(tolerance_m / res)))
    dilated = _dilate(truth_occ, n)

    if len(hit_xy) > 0:
        col = np.floor((hit_xy[:, 0] - ox) / res).astype(int)
        row = np.floor((hit_xy[:, 1] - oy) / res).astype(int)
        inside = (col >= 0) & (row >= 0) & (col < dilated.shape[1]) & (row < dilated.shape[0])
        on_wall = np.zeros(len(hit_xy), dtype=bool)
        on_wall[inside] = dilated[row[inside], col[inside]]
    else:
        on_wall = np.zeros(0, dtype=bool)

    phantom_mask = r_fin < C.LIDAR_MIN_RANGE
    total_hits = int(len(r_fin))
    true_wall_hits = int(on_wall.sum())
    phantom_hits = int(phantom_mask.sum())
    false_interior_hits = total_hits - true_wall_hits
    hit_precision = float(true_wall_hits / total_hits) if total_hits > 0 else 0.0
    phantom_fraction = float(phantom_hits / total_hits) if total_hits > 0 else 0.0

    return {
        "total_hits": total_hits,
        "true_wall_hits": true_wall_hits,
        "phantom_hits": phantom_hits,
        "false_interior_hits": false_interior_hits,
        "hit_precision": hit_precision,
        "phantom_fraction": phantom_fraction,
        "hit_xy": hit_xy,
        "phantom_mask": phantom_mask,
    }


class LimeTSDFMapper:
    """TSDF and ESDF of ``fundamentals/tsdf_mapping/`` on one voxel grid. The default grid encloses ``lime_room``."""

    def __init__(
        self,
        lower: Tuple[float, float, float] = (-2.1, -2.6, 0.0),
        upper: Tuple[float, float, float] = (4.1, 2.6, 0.70),
        voxel_size: float = 0.08,
    ):
        self.grid = _tsdf.VoxelGrid.from_bounds(lower, upper, voxel_size)

    def integrate_depth(
        self,
        depth_m: np.ndarray,
        cam_pos_world: np.ndarray,
        cam_rot_world: np.ndarray,
        hfov_rad: float = C.CAMERA_HFOV,
    ) -> int:
        """Fuse one depth image [m] with its camera pose. Returns the number of voxels that changed.

        ``cam_rot_world`` turns camera axes (x right, y up, view along -z) into world axes.
        """
        h, w = depth_m.shape
        fx = w / (2.0 * math.tan(hfov_rad / 2.0))
        intrinsic = (fx, fx, w / 2.0, h / 2.0)
        return _tsdf.integrate(
            self.grid,
            depth_m,
            intrinsic,
            cam_rot_world,
            cam_pos_world,
            max_distance=4.0,
        )

    def compute_esdf(self) -> np.ndarray:
        """Distance of each voxel to the nearest surface voxel [m], negative inside an object."""
        return _esdf.esdf(self.grid)

    def query_clearance(self, esdf_field: np.ndarray, points_world: np.ndarray) -> np.ndarray:
        """ESDF values [m] at world points (trilinear). NaN outside the grid."""
        return _tsdf.sample(self.grid, esdf_field, points_world)
