"""Lecture 15, grid-based SLAM with Rao-Blackwellized particle filters: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 15
Read README.md of this folder first. The functions match solution.py one to one.

Conventions: a pose is (x, y, theta). Odometry u = (rot1, trans, rot2). A map is an array of log odds
(sheet 08). A particle set is helpers.ParticleSet: poses (N, 3), maps (N, rows, cols), logw (N,).
Useful helpers (helpers.py):
  local_window(geometry, pose) -> (rows, cols, sub)   the cells that a scan from `pose` can reach, and their geometry
  occupied_points(logodds, geometry), scan_points(ranges, angles)    point sets for the scan matcher
  log_pose_density(x_next, u, x_prev, alpha)          log p(x_next | x_prev, u) of the odometry model
  proposal_points(log_target, center) -> (points, dV) the K = 343 points around the maximum of a target
  sample_gaussian(rng, mu, cov), wrap(angle), normalized(logw)
  pf.sample_motion_model(rng, u, poses, alpha)        sheet 06: the odometry motion model
  mapping.integrate_scan(...)                         sheet 08: mapping with known poses
  icp.scan_match(reference, current, initial_pose)    sheet 10: ICP
  fastslam.stochastic_universal_sampling(w, rng)      sheet 09: parent indices
"""

from __future__ import annotations

import math  # noqa: F401

import numpy as np  # noqa: F401
from scipy import ndimage  # noqa: F401

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")
mapping = helpers.mapping
ParticleSet = helpers.ParticleSet
MAX_RANGE, MATCH_RANGE, ALPHA = helpers.MAX_RANGE, helpers.MATCH_RANGE, helpers.ALPHA
SIGMA_HIT, Z_HIT, Z_RAND, D_CAP = helpers.SIGMA_HIT, helpers.Z_HIT, helpers.Z_RAND, helpers.D_CAP


# ---------------------------------------------------------------- Task 1: the likelihood of a scan in one map
def distance_field(logodds, resolution: float, threshold: float = 0.0, cap: float = D_CAP) -> np.ndarray:
    """Task 1: return the distance (m) from each cell center to the closest occupied cell center, at most `cap`.

    A cell is occupied if its log odds are above `threshold`. A map with no occupied cell gives `cap` everywhere.
    Hint: scipy.ndimage.distance_transform_edt(mask, sampling=resolution) measures the distance to the closest
    False entry of mask. Trap: pass the free cells as True, not the occupied ones.
    """
    raise NotImplementedError("lecture 15, Task 1: the distance field of a map")


def scan_log_likelihood(dist, geometry, poses, ranges, angles, max_range: float = MAX_RANGE,
                        sigma: float = SIGMA_HIT, z_hit: float = Z_HIT, z_rand: float = Z_RAND,
                        cap: float = D_CAP) -> np.ndarray:
    """Task 1: return log p(z | x, m) of one scan for each pose in `poses` (P, 3), shape (P,).

    Skip the beams with range >= max_range (no hit). For each other beam k: end point
    (x + r_k cos(theta + a_k), y + r_k sin(theta + a_k)); its distance d_k by bilinear interpolation of `dist`
    between the four closest cell centers (scipy.ndimage.map_coordinates, order=1, mode="nearest"; the center of
    cell (row, col) has the fractional index (row, col)); d_k = cap for an end point off the grid.
    p_k = z_hit N(d_k; 0, sigma^2) + z_rand / max_range. Return the sum of log p_k over the beams.
    Trap: the fractional index of a world x is (x - origin_x) / resolution - 0.5, not without the 0.5.
    """
    raise NotImplementedError("lecture 15, Task 1: the log likelihood of a scan for many poses")


# ---------------------------------------------------------------- Task 2: the RBPF with the motion proposal
def motion_proposal_step(particles, u, ranges, angles, rng, alpha=ALPHA, max_range: float = MAX_RANGE,
                         match_range: float = MATCH_RANGE) -> np.ndarray:
    """Task 2: one step of the plain RBPF. Change `particles` in place and return the log weight gains (N,).

    1. New poses from the odometry motion model: helpers.pf.sample_motion_model(rng, u, particles.poses, alpha).
    2. For each particle i: (rows, cols, sub) = helpers.local_window(geometry, new pose); the window of map i;
       gain_i = scan_log_likelihood(distance_field(window), sub, new pose, ranges, angles, match_range) in the
       map BEFORE this scan. Only beams shorter than match_range count (helpers.MATCH_RANGE says why).
    3. Then write mapping.integrate_scan(window, sub, new pose, ranges, angles, max_range) back into the window.
    Set particles.poses and add the gains to particles.logw. Trap: weigh first, then map. A map that already
    holds the scan agrees with it at any pose.
    """
    raise NotImplementedError("lecture 15, Task 2: one RBPF step with the motion proposal")


# ---------------------------------------------------------------- Task 3: scan matching in the map of a particle
def scan_match_pose(logodds, geometry, ranges, angles, guess, max_range: float = MATCH_RANGE):
    """Task 3: return (pose, ok): the pose near `guess` where the scan fits the map best.

    reference = helpers.occupied_points(window of the map around the guess, sub geometry) (world frame);
    current = helpers.scan_points(ranges, angles, max_range) (robot frame);
    result = helpers.icp.scan_match(reference, current, guess, max_iterations=30); its pose is the robot pose.
    Return (guess, False) if a point set has fewer than helpers.MIN_POINTS points, or if the result is not finite,
    has an RMSE above helpers.MAX_MATCH_RMSE, or lies more than helpers.MAX_JUMP_XY (m) or MAX_JUMP_THETA (rad)
    from the guess. Wrap the angle of the result.
    """
    raise NotImplementedError("lecture 15, Task 3: scan matching against the map of a particle")


# ---------------------------------------------------------------- Task 4: the improved proposal
def gaussian_from_samples(points, log_target):
    """Task 4: return (mu, cov, log_eta) of the points (K, 3) with weights exp(log_target) (deck p28).

    eta = sum_j exp(log_target_j), mu = sum_j w_j x_j / eta, cov = sum_j w_j (x_j - mu)(x_j - mu)^T / eta.
    Subtract max(log_target) before exp. Angles: use differences to the point with the largest weight, wrapped.
    Raise ValueError if no log_target is finite.
    """
    raise NotImplementedError("lecture 15, Task 4: the Gaussian of weighted sample points")


def improved_proposal_step(particles, u, ranges, angles, rng, alpha=ALPHA, use_motion: bool = True,
                           max_range: float = MAX_RANGE, match_range: float = MATCH_RANGE) -> np.ndarray:
    """Task 4: one step with the improved proposal. Change `particles` in place; return ok (N,) bool.

    For each particle i (previous pose x, map m), in the local window around guess = x (+) u
    (helpers.mcl_motion.apply_odometry):
      x*, ok_i = scan_match_pose(m, ..., guess).
      Failure: draw the pose from the motion model and add log p(z | x_t, m) (as in Task 2).
      Success: write a function log_target(points) of points (P, 3):
          scan_log_likelihood(...) + helpers.log_pose_density(points, u, x, alpha)     if use_motion
          scan_log_likelihood(...) + log c, c = p(guess | x, u) (one constant)        otherwise (deck p26-28)
        points, dV = helpers.proposal_points(log_target, x*)
        (mu, cov, log eta) = gaussian_from_samples(points, log_target(points))
        x_t = helpers.sample_gaussian(rng, mu, cov), angle wrapped; log weight += log eta + log dV.
      Integrate the whole scan (max_range) at x_t into map i. Matching and weights use match_range.
    Trap: compute the distance field of the map BEFORE the scan enters it, as in Task 2.
    """
    raise NotImplementedError("lecture 15, Task 4: one RBPF step with the improved proposal")


# ---------------------------------------------------------------- Task 5: selective resampling
def effective_sample_size(logw) -> float:
    """Task 5: n_eff = 1 / sum_i w_i^2 for the normalized weights w_i = exp(logw_i) / sum_j exp(logw_j).

    Trap: subtract max(logw) before exp; log weights of -2000 are common.
    """
    raise NotImplementedError("lecture 15, Task 5: the number of effective particles")


def resample_if_needed(particles, rng, threshold: float = 0.5):
    """Task 5: return (particle set, parent indices or None).

    If n_eff >= threshold * N: return the same set and None. Else draw the parents with
    helpers.fastslam.stochastic_universal_sampling(helpers.normalized(logw), rng) and return a NEW ParticleSet
    with copies of the parents' poses and maps and all log weights 0, plus the parent indices.
    threshold = inf resamples at every step.
    """
    raise NotImplementedError("lecture 15, Task 5: resample when n_eff falls below the threshold")
