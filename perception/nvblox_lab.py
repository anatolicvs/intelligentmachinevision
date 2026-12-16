#!/usr/bin/env python3
"""Isaac ROS Nvblox lab: three experiments on the nvblox rules, in NumPy (no GPU, no ROS).

H1  Inverse-square vs constant TSDF weighting under depth noise sigma_z = alpha z^2 (10 seeds).
H2  The mapping modes static_tsdf, dynamic and human_with_static_tsdf on the SAME depth frames, with the upstream
    TSDF decay, occupancy decay, freespace (Dynablox) and ESDF rules. Three scenarios: camera watches the intruder
    leave; camera turns away; intruder stands still for 3 s. Measure: seconds until the cost map forgets it.
H3  ESDF sphere-gradient trajectory optimization on the reBot B601-DM twin.

Run:  pixi run --frozen -e gpusim python perception/nvblox_lab.py   (writes figures/nvblox_summary.json and a PNG)
Test: third_party/mujoco_playground/.venv/bin/python -m pytest -q tests/test_integrated_portfolio_suite.py -k nvblox

References:
  - Docs: https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/index.html
  - Paper: research/nvblox_2211.00714.pdf (Millane et al., ICRA 2024)
  - Upstream C++/CUDA: third_party/nvblox & third_party/isaac_ros_nvblox
  - Repo foundations: fundamentals/tsdf_mapping/{tsdf,esdf,collision}.py & hardware/rebot_b601_dm/
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_imv")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fundamentals.tsdf_mapping.collision import clearance
from fundamentals.tsdf_mapping.esdf import cost_map, esdf, obstacle_slice, surface_sites
from fundamentals.tsdf_mapping.tsdf import TRUNCATION_VOXELS, VoxelGrid, integrate, project, sample
from hardware.rebot_b601_dm.kinematics_and_twin import B601_HOME_Q, ReBotB601Twin


def _look_at_camera_rotation(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return 3x3 world-from-camera rotation matching `fundamentals.tsdf_mapping.tsdf.project` (view along -Z_cam)."""
    fwd = target - cam_pos
    fwd = fwd / np.linalg.norm(fwd)
    z_cam = -fwd  # camera looks along -z
    x_cam = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    x_cam = x_cam / np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    return np.column_stack([x_cam, y_cam, z_cam])


def _render_analytic_box_depth(
    height: int,
    width: int,
    intrinsic: tuple[float, float, float, float],
    cam_rot: np.ndarray,
    cam_pos: np.ndarray,
    boxes: list[tuple[np.ndarray, np.ndarray, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Ray-cast depth + semantic label image against axis-aligned 3D boxes `(bmin, bmax, class_id)` and z=0 floor."""
    fx, fy, cx, cy = intrinsic
    cols, rows = np.meshgrid(np.arange(width, dtype=np.float64) + 0.5, np.arange(height, dtype=np.float64) + 0.5)
    # Camera frame ray: x = (u-cx)/fx, y = (cy-v)/fy, z = -1 (unit optical depth z_opt = 1)
    dirs_cam = np.stack([(cols - cx) / fx, (cy - rows) / fy, -np.ones_like(cols)], axis=-1)
    dirs_w = dirs_cam @ cam_rot.T  # since cam_rot columns are camera axes in world, optical depth t scales dirs_w!

    depth = np.full((height, width), np.inf, dtype=np.float64)
    sem = np.zeros((height, width), dtype=np.int32)

    # Floor plane z = 0
    vz = dirs_w[..., 2]
    hit_floor = vz < -1e-6
    t_floor = np.where(hit_floor, -cam_pos[2] / np.where(hit_floor, vz, -1.0), np.inf)
    valid_floor = hit_floor & (t_floor > 0.05) & (t_floor < 6.0)
    depth[valid_floor] = t_floor[valid_floor]

    # Slab intersection for each AABB box
    inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), np.inf)
    for bmin, bmax, cls_id in boxes:
        t1 = (bmin - cam_pos) * inv_d
        t2 = (bmax - cam_pos) * inv_d
        tmin = np.maximum.reduce(np.minimum(t1, t2), axis=-1)
        tmax = np.minimum.reduce(np.maximum(t1, t2), axis=-1)
        hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < depth)
        t_hit = np.maximum(tmin, 0.05)
        closer = hit & (t_hit < depth)
        depth[closer] = t_hit[closer]
        sem[closer] = cls_id

    depth = np.where(np.isfinite(depth), depth, 0.0)
    return depth.astype(np.float32), sem


# -----------------------------------------------------------------------------
# Hypothesis 1: Quadratic Stereo Depth Noise (1/z^2 vs Constant Weighting)
# -----------------------------------------------------------------------------


def run_h1_sensor_weighting_experiment(seed: int = 11) -> dict[str, Any]:
    """Prove `inverse_square` TSDF weighting beats `constant` under physical stereo noise sigma_z = alpha * z^2."""
    rng = np.random.default_rng(seed)
    intrinsic = (120.0, 120.0, 48.0, 36.0)
    h, w = 72, 96
    box = [(np.array([0.28, -0.10, 0.0]), np.array([0.44, 0.10, 0.24]), 1)]
    target = np.array([0.36, 0.0, 0.12])

    # Mix 4 close wrist-camera views (0.45 m, crisp) with 10 far overhead/room views (1.8-2.4 m, noisy)
    radii = [0.45, 0.48, 0.50, 0.52] + [1.85, 1.95, 2.05, 2.15, 2.25, 2.35, 1.90, 2.10, 2.20, 2.30]
    angles = np.linspace(-0.85, 0.85, len(radii))

    grid_const = VoxelGrid.from_bounds([0.16, -0.24, 0.0], [0.56, 0.24, 0.32], voxel_size=0.02)
    grid_invsq = VoxelGrid.from_bounds([0.16, -0.24, 0.0], [0.56, 0.24, 0.32], voxel_size=0.02)

    alpha_stereo = 0.014  # ~1.4 cm @ 1m, ~5.6 cm @ 2m (typical wide-FOV compact stereo)
    rmse_trace_const, rmse_trace_invsq = [], []
    # Front wall of box is at x = 0.28 for y in [-0.10, 0.10], z in [0.04, 0.20]
    ys_eval = np.linspace(-0.07, 0.07, 8)
    zs_eval = np.linspace(0.05, 0.19, 8)
    eval_pts = np.array([[0.28, y, z] for y in ys_eval for z in zs_eval])

    for dist_r, ang in zip(radii, angles):
        cam_pos = np.array([0.28 - dist_r * np.cos(ang), dist_r * np.sin(ang), 0.22 + 0.12 * dist_r])
        cam_rot = _look_at_camera_rotation(cam_pos, target)
        clean_d, _ = _render_analytic_box_depth(h, w, intrinsic, cam_rot, cam_pos, box)
        sigma = alpha_stereo * (clean_d**2)
        noisy_d = np.where(clean_d > 0, np.clip(clean_d + rng.normal(0.0, sigma), 0.05, 8.0), 0.0).astype(np.float32)

        integrate(grid_const, noisy_d, intrinsic, cam_rot, cam_pos, max_weight=20.0, weighting="constant")
        integrate(grid_invsq, noisy_d, intrinsic, cam_rot, cam_pos, max_weight=20.0, weighting="inverse_square")

        # True signed distance on exact front surface x=0.28 is 0.0 m
        tsdf_c = sample(grid_const, grid_const.distance, eval_pts, outside=np.nan)
        tsdf_i = sample(grid_invsq, grid_invsq.distance, eval_pts, outside=np.nan)
        rmse_trace_const.append(float(np.sqrt(np.nanmean(tsdf_c**2)) * 1000.0))
        rmse_trace_invsq.append(float(np.sqrt(np.nanmean(tsdf_i**2)) * 1000.0))

    return {
        "final_surface_rmse_constant_mm": round(rmse_trace_const[-1], 2),
        "final_surface_rmse_inverse_square_mm": round(rmse_trace_invsq[-1], 2),
        "rmse_reduction_pct": round((1.0 - rmse_trace_invsq[-1] / rmse_trace_const[-1]) * 100.0, 2),
        "active_8x8x8_blocks": grid_invsq.block_count(),
        "dense_equivalent_blocks": int(np.prod([np.ceil(s / 8) for s in grid_invsq.shape])),
        "trace_const_mm": rmse_trace_const,
        "trace_invsq_mm": rmse_trace_invsq,
    }


# -----------------------------------------------------------------------------
# Hypothesis 2: `isaac_ros_nvblox` mapping modes: static_tsdf vs dynamic vs human_with_static_tsdf
# -----------------------------------------------------------------------------
#
# An intruder (a person, a cart) enters the table area and leaves again. Does the cost map
# forget it? Each mode gets the SAME camera path and the SAME depth images. Only the mapping rules differ.
# The rules are those of nvblox v0.0.10 and isaac_ros_nvblox 5.0 (sources on each constant below).
# Simplifications (ours): NumPy on a dense grid, a 10 Hz depth stream, perfect people segmentation.
#
# Defaults: Isaac ROS 5.0 nvblox parameter reference,
# https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/isaac_ros_nvblox/api/parameters.html. nvblox defaults assume a 0.05 m voxel. This lab uses 0.025 m voxels, thus
# the metric thresholds below are scaled by H2_VOXEL / 0.05 to keep the same size in voxels.

H2_VOXEL = 0.025
H2_SCALE = H2_VOXEL / 0.05
FRAME_DT_S = 0.1  # our depth rate (10 Hz). The ROS default integrate_depth_rate_hz is 40.
DECAY_TSDF_PERIOD_S = 1.0 / 5.0  # decay_tsdf_rate_hz = 5. nvblox_node.cpp:595-600 calls decayTsdf() in every mode.
TSDF_DECAY_FACTOR = 0.95  # tsdf_decay_factor
TSDF_DECAYED_WEIGHT = 1e-3  # tsdf_decayed_weight_threshold
DECAY_OCC_PERIOD_S = 1.0 / 10.0  # decay_dynamic_occupancy_rate_hz = 10 (dynamic and human modes only)


def _logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


LOGODDS_OCCUPIED = _logit(0.7)  # occupied_region_occupancy_probability
LOGODDS_FREE = _logit(0.3)  # free_region_occupancy_probability
LOGODDS_DECAY_OCCUPIED = _logit(0.4)  # occupied_region_decay_probability
LOGODDS_DECAY_FREE = _logit(0.55)  # free_region_decay_probability
LOGODDS_LIMIT = _logit(0.99)  # projective_occupancy_integrator_impl.cuh:71-72 clamps to [0.01, 0.99]
OCC_HALF_WIDTH_M = 0.1 * H2_SCALE  # occupied_region_half_width_m (occupancy_integrator_params.h:37-38)
FREESPACE_OCC_TSDF_M = 0.15 * H2_SCALE  # max_tsdf_distance_for_occupancy_m
FREESPACE_MIN_FREE_S = 1.0  # min_duration_since_occupied_for_freespace_ms = 1000
FREESPACE_RESET_S = 2.0  # min_consecutive_occupancy_duration_for_reset_ms = 2000
FREESPACE_KEEP_S = 0.2  # max_unobserved_to_keep_consecutive_occupancy_ms = 200
H2_MODES = ("static_tsdf", "dynamic", "human_with_static_tsdf")
# Predictions from the constants alone (ours). TSDF: a capped weight of 5 falls below 1e-3 after n decays,
# 5 * 0.95^n < 1e-3. Occupancy: the clamped log-odds logit(0.99) reaches 0.5 after ceil(4.6 / 0.405) decays.
TSDF_CLEAR_S = float(np.ceil(np.log(TSDF_DECAYED_WEIGHT / 5.0) / np.log(TSDF_DECAY_FACTOR))) * DECAY_TSDF_PERIOD_S
OCC_CLEAR_S = float(np.ceil(LOGODDS_LIMIT / -LOGODDS_DECAY_OCCUPIED)) * DECAY_OCC_PERIOD_S


class NvbloxModeMap:
    """The layers of one nvblox mapping mode: TSDF (static mapper), freespace, occupancy (foreground mapper)."""

    def __init__(self, mode: str, lower, upper, voxel_size: float = H2_VOXEL) -> None:
        if mode not in H2_MODES:
            raise ValueError(f"Unknown nvblox mode: {mode}")
        self.mode = mode
        self.grid = VoxelGrid.from_bounds(lower, upper, voxel_size)
        self.centers = self.grid.centers().reshape(-1, 3)
        n = self.centers.shape[0]
        self.occ_log_odds = np.zeros(n, dtype=np.float64)  # 0 = probability 0.5 = unknown
        self.fs_last_occupied = np.full(n, -1.0)  # -1: not initialized (FreespaceVoxel timestamp 0)
        self.fs_consecutive = np.zeros(n)
        self.fs_high_confidence = np.zeros(n, dtype=bool)
        self.time = 0.0
        self._next_tsdf_decay = DECAY_TSDF_PERIOD_S
        self._next_occ_decay = DECAY_OCC_PERIOD_S

    # --- helpers -------------------------------------------------------------------------------------
    def _view(self, depth: np.ndarray, intrinsic, rot: np.ndarray, pos: np.ndarray):
        u, v, z = project(self.centers, intrinsic, rot, pos)
        col, row = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        h, w = depth.shape
        in_view = (z > 1e-6) & (z <= 7.0) & (col >= 0) & (col < w) & (row >= 0) & (row < h)
        meas = np.zeros_like(z)
        meas[in_view] = depth[row[in_view], col[in_view]]
        return in_view, col, row, z, meas

    def _integrate_occupancy(self, depth, mask, intrinsic, rot, pos) -> None:
        """Projective occupancy update (projective_occupancy_integrator_impl.cuh:30-56). Inactive pixels: no vote."""
        in_view, col, row, z, meas = self._view(depth, intrinsic, rot, pos)
        active = np.zeros_like(in_view)
        active[in_view] = mask[row[in_view], col[in_view]]
        ok = in_view & (meas > 0.0) & active & (z <= meas + OCC_HALF_WIDTH_M)
        occupied = ok & (z > meas - OCC_HALF_WIDTH_M)
        free = ok & ~occupied
        self.occ_log_odds[occupied] += LOGODDS_OCCUPIED
        self.occ_log_odds[free] += LOGODDS_FREE
        np.clip(self.occ_log_odds, -LOGODDS_LIMIT, LOGODDS_LIMIT, out=self.occ_log_odds)

    def _dynamic_mask(self, depth, intrinsic, rot, pos) -> np.ndarray:
        """Pixels whose 3D point falls into high-confidence freespace (Dynablox, DynamicsDetector)."""
        fx, fy, cx, cy = intrinsic
        h, w = depth.shape
        cols, rows = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        valid = depth > 0.0
        p_cam = np.stack([(cols - cx) * depth / fx, (cy - rows) * depth / fy, -depth], axis=-1)
        p_world = pos + p_cam[valid] @ rot.T
        idx = np.floor((p_world - self.grid.origin) / self.grid.voxel_size).astype(np.int64)
        inside = np.all((idx >= 0) & (idx < np.array(self.grid.shape)), axis=1)
        flat = np.ravel_multi_index(idx[inside].T, self.grid.shape)
        dyn_valid = np.zeros(int(valid.sum()), dtype=bool)
        dyn_valid[inside] = self.fs_high_confidence[flat]
        mask = np.zeros_like(valid)
        mask[valid] = dyn_valid
        return mask

    def _update_freespace(self, in_view: np.ndarray) -> None:
        """freespace_integrator_impl.cuh:160-235 (Dynablox Eq. 8-12), for the voxels that the frame observes."""
        from scipy import ndimage

        t = self.time
        init = in_view & (self.fs_last_occupied < 0.0)
        self.fs_last_occupied[init] = t
        self.fs_consecutive[init] = 0.0
        upd = in_view & ~init
        recent = upd & (t - self.fs_last_occupied <= FREESPACE_KEEP_S)
        self.fs_consecutive[recent] += FRAME_DT_S
        self.fs_consecutive[upd & ~recent] = 0.0
        near_surface = upd & (self.grid.distance.reshape(-1) <= FREESPACE_OCC_TSDF_M)
        self.fs_last_occupied[near_surface] = t
        is_free = (upd & (self.grid.weight.reshape(-1) > 1e-6) & (self.fs_last_occupied >= 0.0)
                   & (self.fs_last_occupied <= t - FREESPACE_MIN_FREE_S))
        # check_neighborhood = True: all 26 neighbors free as well
        is_free &= ndimage.minimum_filter(is_free.reshape(self.grid.shape), size=3, mode="nearest").reshape(-1)
        reset = upd & (self.fs_consecutive >= FREESPACE_RESET_S)
        self.fs_high_confidence[reset] = False
        keep = upd & ~reset
        self.fs_high_confidence[keep] |= is_free[keep]

    def _decay(self, in_view: np.ndarray) -> None:
        """Timed decays. `in_view`: the voxels that the last depth frame observes (excluded from TSDF decay)."""
        if self.time + 1e-9 >= self._next_tsdf_decay:  # decayTsdfExcludeLastView (every mode)
            w = self.grid.weight.reshape(-1)
            out = ~in_view
            w[out] *= TSDF_DECAY_FACTOR
            w[out & (w < TSDF_DECAYED_WEIGHT)] = 0.0
            self._next_tsdf_decay += DECAY_TSDF_PERIOD_S
        if self.mode != "static_tsdf" and self.time + 1e-9 >= self._next_occ_decay:
            lo = self.occ_log_odds  # occupancy_decay_integrator_impl.cuh:36-66: decay toward 0.5, never past it
            pos_side = lo >= 0.0
            stepped = np.where(pos_side, lo + LOGODDS_DECAY_OCCUPIED, lo + LOGODDS_DECAY_FREE)
            crossed = np.where(pos_side, stepped < 0.0, stepped >= 0.0)
            self.occ_log_odds = np.where(crossed, 0.0, stepped)
            self._next_occ_decay += DECAY_OCC_PERIOD_S

    # --- one depth frame ----------------------------------------------------------------------------
    def step(self, depth: np.ndarray, human_mask: np.ndarray, intrinsic, rot: np.ndarray, pos: np.ndarray) -> None:
        """One frame of MultiMapper::integrateDepth (multi_mapper_impl.h:23-126) plus the timed decays."""
        self.time += FRAME_DT_S
        in_view, _, _, z, meas = self._view(depth, intrinsic, rot, pos)
        # DepthObservationSpace (depth_observation_space.h:30-55): a voxel counts as observed if it projects into a
        # valid depth pixel and lies at most one truncation distance behind that depth. Occluded voxels still decay.
        observed = in_view & (meas > 0.0) & (z <= meas + TRUNCATION_VOXELS * self.grid.voxel_size)
        if self.mode == "static_tsdf":
            integrate(self.grid, depth, intrinsic, rot, pos)
        elif self.mode == "human_with_static_tsdf":
            # People pixels go to the occupancy layer only. The rest goes to the TSDF.
            integrate(self.grid, np.where(human_mask, 0.0, depth).astype(np.float32), intrinsic, rot, pos)
            self._integrate_occupancy(depth, human_mask, intrinsic, rot, pos)
        else:  # dynamic: full depth into the TSDF, dynamic pixels also into the occupancy layer
            dyn_mask = self._dynamic_mask(depth, intrinsic, rot, pos)  # freespace of the previous update
            integrate(self.grid, depth, intrinsic, rot, pos)
            self._integrate_occupancy(depth, dyn_mask, intrinsic, rot, pos)
            self._update_freespace(observed)
        self._decay(observed)

    def esdf(self) -> np.ndarray:
        """Static ESDF (sites in high-confidence freespace are ignored) merged with the occupancy ESDF."""
        from scipy import ndimage

        sites = surface_sites(self.grid).reshape(-1)
        if self.mode == "dynamic":
            sites &= ~self.fs_high_confidence  # esdf_integrator.h:64-70
        occupied = self.occ_log_odds > 0.0  # probability above 0.5
        sites = (sites | occupied).reshape(self.grid.shape)
        if not sites.any():
            return np.full(self.grid.shape, 2.0, dtype=np.float32)
        dist = ndimage.distance_transform_edt(~sites, sampling=self.grid.voxel_size)
        inside = ((self.grid.weight >= 1e-4) & (self.grid.distance < 0.0)) | occupied.reshape(self.grid.shape)
        return np.where(inside, -dist, dist).astype(np.float32)


H2_INTRINSIC = (110.0, 110.0, 48.0, 36.0)
H2_SHAPE = (72, 96)
H2_BOUNDS = ([0.15, -0.25, 0.0], [0.60, 0.28, 0.30])
H2_FIXTURE = (np.array([0.34, 0.13, 0.0]), np.array([0.46, 0.23, 0.22]), 1)
H2_INTRUDER = (np.array([0.32, -0.06, 0.0]), np.array([0.42, 0.04, 0.24]), 2)
H2_WATCH_POS, H2_WATCH_TARGET = np.array([-0.15, -0.48, 0.52]), np.array([0.38, 0.0, 0.12])
H2_AWAY_POS, H2_AWAY_TARGET = np.array([0.10, 0.42, 0.48]), np.array([0.42, 0.18, 0.12])
# scenario: (intruder enters [s], intruder leaves [s], camera looks away from [s] (None: never), end [s])
H2_SCENARIOS = {
    "pass_through_watch": (2.0, 3.5, None, 8.0),
    "pass_through_look_away": (2.0, 3.5, 3.5, 40.0),
    "stand_still_look_away": (2.0, 5.0, 5.0, 40.0),
}


def _zone(centers_xy: np.ndarray, lo, hi) -> np.ndarray:
    return ((centers_xy[..., 0] >= lo[0]) & (centers_xy[..., 0] <= hi[0])
            & (centers_xy[..., 1] >= lo[1]) & (centers_xy[..., 1] <= hi[1]))


def run_h2_scenario(enter_s: float, leave_s: float, away_s: float | None, end_s: float) -> dict[str, Any]:
    """All three modes see the same frames. Returns lethal cells per frame in the intruder and fixture zones."""
    maps = {m: NvbloxModeMap(m, *H2_BOUNDS) for m in H2_MODES}
    centers_xy = maps["static_tsdf"].grid.centers()[:, :, 0, :2]
    intruder_zone = _zone(centers_xy, (0.30, -0.08), (0.44, 0.06))  # footprint + robot radius
    fixture_zone = _zone(centers_xy, (0.34, 0.13), (0.46, 0.23))
    times, traces, fixture = [], {m: [] for m in H2_MODES}, {m: [] for m in H2_MODES}
    n_frames = int(round(end_s / FRAME_DT_S))
    for k in range(n_frames):
        t = (k + 1) * FRAME_DT_S
        present = enter_s < t <= leave_s + 1e-9
        boxes = [H2_FIXTURE, H2_INTRUDER] if present else [H2_FIXTURE]
        if away_s is not None and t > away_s + 1e-9:
            pos, target = H2_AWAY_POS, H2_AWAY_TARGET
        else:
            pos = H2_WATCH_POS + np.array([0.02 * np.sin(3.0 * t), 0.0, 0.0])  # small hand-held motion
            target = H2_WATCH_TARGET
        rot = _look_at_camera_rotation(pos, target)
        depth, sem = _render_analytic_box_depth(*H2_SHAPE, H2_INTRINSIC, rot, pos, boxes)
        human = sem == 2
        times.append(round(t, 3))
        for m, nv in maps.items():
            nv.step(depth, human, H2_INTRINSIC, rot, pos)
            slice_2d = obstacle_slice(nv.grid, nv.esdf(), min_height=0.09, max_height=0.22)
            cmap = cost_map(slice_2d, robot_radius=0.04, inflation_radius=0.12)
            traces[m].append(int((cmap[intruder_zone] >= 254).sum()))
            fixture[m].append(int((cmap[fixture_zone] >= 254).sum()))
    t_arr = np.array(times)
    result: dict[str, Any] = {"times_s": times, "lethal_intruder_zone": traces, "lethal_fixture_zone": fixture,
                              "enter_s": enter_s, "leave_s": leave_s, "away_s": away_s, "end_s": end_s}
    clear, peak = {}, {}
    for m in H2_MODES:
        tr = np.array(traces[m])
        peak[m] = int(tr[(t_arr > enter_s) & (t_arr <= leave_s + 1e-9)].max())
        after = t_arr > leave_s + 1e-9
        nonzero = np.nonzero(after & (tr > 0))[0]
        if not np.any(after & (tr > 0)):
            clear[m] = 0.0
        elif nonzero[-1] == len(tr) - 1:
            clear[m] = None  # still lethal at the end of the run
        else:
            clear[m] = round(float(t_arr[nonzero[-1] + 1] - leave_s), 2)
    result["peak_lethal_while_present"] = peak
    result["seconds_to_clear_after_leaving"] = clear
    result["fixture_lethal_at_end"] = {m: fixture[m][-1] for m in H2_MODES}
    return result


def run_h2_dynamic_modes_experiment(scenarios: dict | None = None) -> dict[str, Any]:
    """Run each scenario of H2_SCENARIOS for the three mapping modes."""
    scenarios = scenarios or H2_SCENARIOS
    return {name: run_h2_scenario(*spec) for name, spec in scenarios.items()}


# -----------------------------------------------------------------------------
# Hypothesis 3: 3D ESDF Collision-Free Trajectory Optimization on `reBot-Arm B601-DM`
# -----------------------------------------------------------------------------


def optimize_b601_trajectory_with_esdf(
    twin: ReBotB601Twin,
    grid: VoxelGrid,
    esdf_field: np.ndarray,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    n_waypoints: int = 28,
    safety_margin_m: float = 0.055,
    n_iters: int = 45,
) -> dict[str, Any]:
    """CHOMP / cuMotion-inspired trajectory optimizer pushing B601-DM link spheres out of ESDF obstacle fields."""
    t0 = time.perf_counter()
    # Initial straight joint-space interpolation (collides directly through center obstacle!)
    alphas = np.linspace(0.0, 1.0, n_waypoints)[:, None]
    traj_init = (1.0 - alphas) * q_start[None, :] + alphas * q_goal[None, :]
    traj = traj_init.copy()

    def _traj_min_clearance(q_seq: np.ndarray) -> tuple[float, np.ndarray]:
        per_wp = np.zeros(len(q_seq), dtype=np.float64)
        for idx, q in enumerate(q_seq):
            centers, radii = twin.collision_spheres_world(q)
            per_wp[idx] = clearance(grid, esdf_field, centers, radii)
        return float(np.min(per_wp)), per_wp

    init_min_clr, init_clr_curve = _traj_min_clearance(traj_init)

    eps_x = grid.voxel_size * 0.75
    eps_q = 1e-3
    clearance_history = [init_min_clr]

    for _it in range(n_iters):
        grad_total = np.zeros_like(traj)
        # 1. Smoothness gradient (discrete second-difference Laplacian keeping endpoints fixed)
        grad_smooth = np.zeros_like(traj)
        grad_smooth[1:-1] = 2.0 * traj[1:-1] - traj[:-2] - traj[2:]

        # 2. Obstacle ESDF sphere-hinge repulsive gradient
        grad_obs = np.zeros_like(traj)
        for wp in range(1, n_waypoints - 1):
            q_wp = traj[wp]
            centers, radii = twin.collision_spheres_world(q_wp)
            dists = sample(grid, esdf_field, centers, outside=1.0)
            SignedClr = dists - radii
            active = SignedClr < safety_margin_m
            if not np.any(active):
                continue

            # Spatial ESDF gradient at active spheres via central differences
            act_centers = centers[active]
            grad_x = np.zeros_like(act_centers)
            for ax_i in range(3):
                delta = np.zeros(3)
                delta[ax_i] = eps_x
                d_plus = sample(grid, esdf_field, act_centers + delta, outside=1.0)
                d_minus = sample(grid, esdf_field, act_centers - delta, outside=1.0)
                grad_x[:, ax_i] = (d_plus - d_minus) / (2.0 * eps_x)

            weights = safety_margin_m - SignedClr[active]  # hinge severity
            # Finite-difference sphere positions wrt 6 arm joints (fast & exact for arbitrary sphere chain)
            for j in range(6):
                dq = np.zeros(6)
                dq[j] = eps_q
                c_plus, _ = twin.collision_spheres_world(q_wp + dq)
                dc_dq = (c_plus[active] - act_centers) / eps_q
                # Cost = 0.5 * sum((margin - clr)^2) -> dCost/dq = -sum(weight * grad_x . dc_dq)
                grad_obs[wp, j] = -float(np.sum(weights[:, None] * grad_x * dc_dq))

        grad_total[1:-1] = 0.32 * grad_smooth[1:-1] + 2.4 * grad_obs[1:-1]
        step = np.clip(grad_total, -0.045, 0.045)
        traj[1:-1] = np.clip(traj[1:-1] - step[1:-1], twin.lower + 0.02, twin.upper - 0.02)
        cur_min, _ = _traj_min_clearance(traj)
        clearance_history.append(cur_min)

    opt_ms = (time.perf_counter() - t0) * 1000.0
    final_min_clr, final_clr_curve = _traj_min_clearance(traj)
    tcp_init = np.array([twin.fk_tcp(q)[0] for q in traj_init])
    tcp_opt = np.array([twin.fk_tcp(q)[0] for q in traj])

    return {
        "initial_min_clearance_m": round(init_min_clr, 4),
        "optimized_min_clearance_m": round(final_min_clr, 4),
        "collision_resolved": bool(init_min_clr < 0.0 and final_min_clr > 0.025),
        "optimization_latency_ms": round(opt_ms, 2),
        "init_clr_curve": init_clr_curve,
        "final_clr_curve": final_clr_curve,
        "tcp_init": tcp_init,
        "tcp_opt": tcp_opt,
        "traj_opt": traj,
    }


def run_nvblox_scientific_lab(out_dir: Path | None = None) -> dict[str, Any]:
    out_dir = out_dir or (Path(__file__).resolve().parent / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    h1 = run_h1_sensor_weighting_experiment()
    reductions = np.array([run_h1_sensor_weighting_experiment(seed=s)["rmse_reduction_pct"] for s in range(10)])
    h1_seeds = {"rmse_reduction_pct_mean": round(float(reductions.mean()), 2),
                "rmse_reduction_pct_std": round(float(reductions.std(ddof=1)), 2),
                "rmse_reduction_pct_min": round(float(reductions.min()), 2)}
    h2 = run_h2_dynamic_modes_experiment()

    # Build a 3D tabletop TSDF/ESDF scene for B601-DM with a central obstacle wall between Pick and Place
    twin = ReBotB601Twin()
    grid_b601 = VoxelGrid.from_bounds([0.10, -0.32, 0.02], [0.62, 0.32, 0.52], voxel_size=0.02)
    central_wall = [(np.array([0.31, -0.035, 0.02]), np.array([0.47, 0.035, 0.25]), 1)]
    intrinsic = (120.0, 120.0, 48.0, 36.0)
    for az in [-0.75, -0.25, 0.25, 0.75]:
        c_pos = np.array([0.38 - 0.52 * np.cos(az), 0.52 * np.sin(az), 0.48])
        c_rot = _look_at_camera_rotation(c_pos, np.array([0.39, 0.0, 0.14]))
        d_img, _ = _render_analytic_box_depth(72, 96, intrinsic, c_rot, c_pos, central_wall)
        integrate(grid_b601, d_img, intrinsic, c_rot, c_pos)
    esdf_b601 = esdf(grid_b601)

    q_pick, _, ok1 = twin.solve_ik_6d(np.array([0.38, -0.15, 0.12]), target_approach_dir=np.array([0.0, 0.0, -1.0]))
    q_place, _, ok2 = twin.solve_ik_6d(np.array([0.38, 0.15, 0.12]), target_approach_dir=np.array([0.0, 0.0, -1.0]))
    assert ok1 and ok2, "Failed to solve B601 pick/place endpoints"
    h3 = optimize_b601_trajectory_with_esdf(twin, grid_b601, esdf_b601, q_pick, q_place)

    # Render 4-panel publication-grade figure
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig = plt.figure(figsize=(15.4, 9.8), dpi=180)
    fig.suptitle(
        "nvblox rules in NumPy: 1/z² weighting, mapping modes and ESDF arm planning (reBot B601-DM twin)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: H1 1/z^2 vs Constant Weighting under Stereo Noise
    ax1 = fig.add_subplot(2, 2, 1)
    views = np.arange(1, len(h1["trace_const_mm"]) + 1)
    ax1.plot(views, h1["trace_const_mm"], "--o", color="#dc2626", lw=2.0, ms=4.5, label=f"Constant Weight w=1 ({h1['final_surface_rmse_constant_mm']:.1f} mm RMSE)")
    ax1.plot(views, h1["trace_invsq_mm"], "-s", color="#059669", lw=2.3, ms=5.0, label=f"Nvblox Inverse-Square 1/z² ({h1['final_surface_rmse_inverse_square_mm']:.1f} mm RMSE, -{h1['rmse_reduction_pct']:.0f}%)")
    ax1.axvspan(4.5, 14.3, color="#fef3c7", alpha=0.45, label="Far Stereo Views Integrated (z = 1.85–2.35 m)")
    ax1.set_title(f"(a) H1: 1/z² vs constant weight, σ_z ∝ z² noise (10 seeds: -{h1_seeds['rmse_reduction_pct_mean']:.0f} ± {h1_seeds['rmse_reduction_pct_std']:.1f} %)")
    ax1.set_xlabel("Integrated View Index (1–4 Close Wrist, 5–14 Far Overhead)")
    ax1.set_ylabel("Reconstructed Surface TSDF RMSE [mm]")
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper left", fontsize=7.8)

    # Panel B: H2 seconds until the intruder zone has no lethal cell, same frames for every mode
    ax2 = fig.add_subplot(2, 2, 2)
    scen_names = list(h2.keys())
    colors = {"static_tsdf": "#dc2626", "dynamic": "#2563eb", "human_with_static_tsdf": "#059669"}
    width = 0.26
    for j, m in enumerate(H2_MODES):
        vals = [h2[sn]["seconds_to_clear_after_leaving"][m] for sn in scen_names]
        xs = np.arange(len(scen_names)) + (j - 1) * width
        heights = [v if v is not None else h2[sn]["end_s"] for v, sn in zip(vals, scen_names)]
        ax2.bar(xs, heights, width, color=colors[m], label=m)
        for x, v in zip(xs, vals):
            ax2.text(x, (v if v else 0.12) * 1.08, "never" if v is None else f"{v:.1f} s", ha="center", fontsize=7.4)
    ax2.axhline(TSDF_CLEAR_S, color="#64748b", ls=":", lw=1.2, label=f"TSDF decay prediction {TSDF_CLEAR_S:.1f} s")
    ax2.axhline(OCC_CLEAR_S, color="#94a3b8", ls="--", lw=1.2, label=f"occupancy decay prediction {OCC_CLEAR_S:.1f} s")
    ax2.set_yscale("log")
    ax2.set_ylim(0.1, 80)
    ax2.set_xticks(np.arange(len(scen_names)))
    ax2.set_xticklabels([sn.replace("_", " ") for sn in scen_names], fontsize=8.2)
    ax2.set_ylabel("Seconds after the intruder leaves until 0 lethal cells")
    ax2.set_title("(b) H2: same depth frames, three nvblox mapping modes")
    ax2.grid(True, axis="y", alpha=0.28)
    ax2.legend(loc="upper left", fontsize=7.2)

    # Panel C: 3D ESDF Trajectory Optimization on reBot-Arm B601-DM
    ax3 = fig.add_subplot(2, 2, 3, projection="3d")
    # Draw central obstacle box wireframe
    ox = [0.31, 0.47]
    oy = [-0.035, 0.035]
    oz = [0.02, 0.25]
    for z_val in oz:
        ax3.plot([ox[0], ox[1], ox[1], ox[0], ox[0]], [oy[0], oy[0], oy[1], oy[1], oy[0]], [z_val] * 5, color="#dc2626", lw=1.6)
    for x_v in ox:
        for y_v in oy:
            ax3.plot([x_v, x_v], [y_v, y_v], oz, color="#dc2626", lw=1.4)
    ax3.plot(h3["tcp_init"][:, 0], h3["tcp_init"][:, 1], h3["tcp_init"][:, 2], "--", color="#ef4444", lw=2.2, label="Unplanned Joint Interp (COLLIDES)")
    ax3.plot(h3["tcp_opt"][:, 0], h3["tcp_opt"][:, 1], h3["tcp_opt"][:, 2], "-o", color="#059669", lw=2.5, ms=3.5, label="Nvblox 3D ESDF Optimized Arc")
    mid_chain = twin.link_chain_positions(h3["traj_opt"][len(h3["traj_opt"]) // 2])
    ax3.plot(mid_chain[:, 0], mid_chain[:, 1], mid_chain[:, 2], "-o", color="#2563eb", lw=2.4, ms=4.5, label="B601-DM Mid-Arc Clearance Pose")
    ax3.set_title("(c) H3: ESDF sphere-gradient path on the reBot B601-DM twin")
    ax3.set_xlabel("X [m]")
    ax3.set_ylabel("Y [m]")
    ax3.set_zlabel("Z [m]")
    ax3.set_xlim(0.0, 0.58)
    ax3.set_ylim(-0.26, 0.26)
    ax3.set_zlim(0.0, 0.48)
    ax3.view_init(elev=25, azim=-42)
    ax3.legend(loc="upper left", fontsize=7.6)

    # Panel D: Link-Sphere Minimum Clearance Profile Across Trajectory Waypoints
    ax4 = fig.add_subplot(2, 2, 4)
    wps = np.arange(len(h3["init_clr_curve"]))
    ax4.axhline(0.0, color="#dc2626", lw=1.8, ls="-", label="Zero Clearance (Surface Contact / Collision)")
    ax4.axhline(0.03, color="#64748b", lw=1.3, ls=":", label="30 mm Safety Margin Target")
    ax4.plot(wps, h3["init_clr_curve"] * 1000.0, "--o", color="#ef4444", lw=2.0, ms=4, label=f"Initial Path (Min = {h3['initial_min_clearance_m']*1000:.1f} mm)")
    ax4.plot(wps, h3["final_clr_curve"] * 1000.0, "-s", color="#059669", lw=2.3, ms=4.5, label=f"ESDF-Optimized Path (Min = +{h3['optimized_min_clearance_m']*1000:.1f} mm)")
    ax4.fill_between(wps, -90, 0, color="#fee2e2", alpha=0.35)
    ax4.set_title(f"(d) B601-DM Whole-Arm Sphere Clearance Profile ({h3['optimization_latency_ms']:.1f} ms Solve)")
    ax4.set_xlabel("Trajectory Waypoint Index")
    ax4.set_ylabel("Minimum Arm-to-Obstacle ESDF Clearance [mm]")
    ax4.set_ylim(-90, 160)
    ax4.grid(True, alpha=0.28)
    ax4.legend(loc="lower right", fontsize=7.8)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig_path = out_dir / "02_nvblox_modes_and_b601_collision_free_planning.png"
    fig.savefig(fig_path)
    plt.close(fig)

    summary = {
        "h1_sensor_noise_weighting": {k: v for k, v in h1.items() if not k.startswith("trace_")},
        "h1_over_10_seeds": h1_seeds,
        "h2_mapping_modes": {
            name: {
                "intruder_enters_s": r["enter_s"],
                "intruder_leaves_s": r["leave_s"],
                "camera_looks_away_s": r["away_s"],
                "peak_lethal_cells_while_present": r["peak_lethal_while_present"],
                "seconds_to_clear_after_leaving": r["seconds_to_clear_after_leaving"],
                "fixture_lethal_cells_at_end": r["fixture_lethal_at_end"],
            }
            for name, r in h2.items()
        },
        "h2_predictions_s": {"tsdf_decay": round(TSDF_CLEAR_S, 2), "occupancy_decay": round(OCC_CLEAR_S, 2)},
        "h3_b601_esdf_trajectory_optimization": {
            "initial_min_clearance_m": h3["initial_min_clearance_m"],
            "optimized_min_clearance_m": h3["optimized_min_clearance_m"],
            "collision_resolved": h3["collision_resolved"],
            "optimization_latency_ms": h3["optimization_latency_ms"],
        },
        "figure": str(fig_path.relative_to(REPO_ROOT)),
    }
    (out_dir / "nvblox_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_nvblox_scientific_lab()
    print(json.dumps(res, indent=2))
