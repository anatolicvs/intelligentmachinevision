"""Lecture 15, grid-based SLAM with Rao-Blackwellized particle filters: our reference solution.

The course has no exercise sheet for lecture 15. We wrote 5 tasks from the deck 15-slam-gridrbpf.pdf (private copy):
  Task 1  The weight of a particle: the likelihood of a scan in the particle's own map (p8, p29).
  Task 2  The RBPF with the motion proposal: sample, weigh, map with known poses (p5-9, p21).
  Task 3  Scan matching: the most likely pose in the map of a particle (p12-14). It calls scan_match of sheet 10.
  Task 4  The improved proposal: a Gaussian from K points around the scan-matcher pose, and the weight eta (p25-29).
  Task 5  Selective resampling with the number of effective particles n_eff (p32-35).
README.md gives the formulas and our numbers. helpers.run_rbpf runs the filter with these functions.

Conventions: a pose is (x, y, theta). Odometry u = (rot1, trans, rot2). A map is an array of log odds
(sheet 08). A particle set is helpers.ParticleSet: poses (N, 3), maps (N, rows, cols), logw (N,).

Try exercise.py first. Compare with this file after your tests pass or when you are stuck.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from mobile_robotics import course

helpers = course.sibling(__file__, "helpers")
mapping = helpers.mapping
ParticleSet = helpers.ParticleSet
MAX_RANGE, MATCH_RANGE, ALPHA = helpers.MAX_RANGE, helpers.MATCH_RANGE, helpers.ALPHA
SIGMA_HIT, Z_HIT, Z_RAND, D_CAP = helpers.SIGMA_HIT, helpers.Z_HIT, helpers.Z_RAND, helpers.D_CAP


# ---------------------------------------------------------------- Task 1: the likelihood of a scan in one map
def distance_field(logodds, resolution: float, threshold: float = 0.0, cap: float = D_CAP) -> np.ndarray:
    """Task 1: distance (m) from each cell center to the closest occupied cell center, at most `cap`.

    A cell is occupied if its log odds are above `threshold` (p > 0.5 for 0). A map with no occupied cell gives
    `cap` everywhere. scipy.ndimage.distance_transform_edt measures the distance to the closest zero entry.
    """
    occupied = np.asarray(logodds) > threshold
    if not occupied.any():
        return np.full(occupied.shape, float(cap))
    return np.minimum(ndimage.distance_transform_edt(~occupied, sampling=resolution), cap)


def scan_log_likelihood(dist, geometry, poses, ranges, angles, max_range: float = MAX_RANGE,
                        sigma: float = SIGMA_HIT, z_hit: float = Z_HIT, z_rand: float = Z_RAND,
                        cap: float = D_CAP) -> np.ndarray:
    """Task 1: log p(z | x, m) of one scan for each pose in `poses` (P, 3); the beam endpoint model.

    Beams with a range of max_range or more (no hit) do not count. For each other beam: put its end point into the
    map, read the distance d from `dist` by bilinear interpolation between the four closest cell centers,
    p = z_hit N(d; 0, sigma^2) + z_rand / max_range. End points off the grid get d = cap. Sum the log p of the beams.
    """
    poses = np.atleast_2d(np.asarray(poses, dtype=float))
    r, a = np.asarray(ranges, dtype=float), np.asarray(angles, dtype=float)
    hit = np.isfinite(r) & (r > 0.0) & (r < max_range)
    r, a = r[hit], a[hit]
    heading = poses[:, 2:3] + a[None, :]
    ex = poses[:, 0:1] + r[None, :] * np.cos(heading)
    ey = poses[:, 1:2] + r[None, :] * np.sin(heading)
    col = (ex - geometry.origin[0]) / geometry.resolution - 0.5           # fractional index of the cell centers
    row = (ey - geometry.origin[1]) / geometry.resolution - 0.5
    d = ndimage.map_coordinates(np.asarray(dist, dtype=float), [row.ravel(), col.ravel()], order=1,
                                mode="nearest").reshape(ex.shape)
    off = (row < -0.5) | (row > geometry.shape[0] - 0.5) | (col < -0.5) | (col > geometry.shape[1] - 0.5)
    d = np.where(off, cap, d)
    p = z_hit * np.exp(-0.5 * (d / sigma) ** 2) / (math.sqrt(2.0 * math.pi) * sigma) + z_rand / max_range
    return np.log(p).sum(axis=1)


# ---------------------------------------------------------------- Task 2: the RBPF with the motion proposal
def motion_proposal_step(particles, u, ranges, angles, rng, alpha=ALPHA, max_range: float = MAX_RANGE,
                         match_range: float = MATCH_RANGE) -> np.ndarray:
    """Task 2: one step of the plain RBPF (deck p5-9). Changes `particles` in place; returns the log weight gains (N,).

    1. Sample each new pose from the odometry motion model (sheet 06 sample_motion_model).
    2. Weigh: add log p(z | x_t, m_{t-1}) of the particle's OWN map, before the map sees this scan (Task 1).
       Only the beams shorter than match_range count (helpers.MATCH_RANGE explains why).
    3. Map with known poses: integrate the whole scan at the new pose into that particle's map (sheet 08).
    Work in the local window helpers.local_window(geometry, pose): it holds every cell that the scan can reach.
    """
    geo = particles.geometry
    new = helpers.pf.sample_motion_model(rng, u, particles.poses, alpha)
    gain = np.empty(particles.n)
    for i in range(particles.n):
        rows, cols, sub = helpers.local_window(geo, new[i])
        window = particles.maps[i][rows, cols]
        dist = distance_field(window, geo.resolution)
        gain[i] = scan_log_likelihood(dist, sub, new[i], ranges, angles, match_range)[0]
        particles.maps[i][rows, cols] = mapping.integrate_scan(window, sub, new[i], ranges, angles, max_range)
    particles.poses = new
    particles.logw = particles.logw + gain
    return gain


# ---------------------------------------------------------------- Task 3: scan matching in the map of a particle
def scan_match_pose(logodds, geometry, ranges, angles, guess, max_range: float = MATCH_RANGE):
    """Task 3: the pose that aligns the scan with the map best, near `guess` (deck p12). Returns (pose, ok).

    Reference points: the centers of the occupied cells of the map in the local window around the guess.
    Current points: the end points of the beams shorter than max_range, in the robot frame. Call scan_match of
    sheet 10 from the guess.
    ok is False (and pose = guess) if a point set has fewer than helpers.MIN_POINTS points, the result is not finite,
    its RMSE is above helpers.MAX_MATCH_RMSE, or it moved more than MAX_JUMP_XY or MAX_JUMP_THETA from the guess.
    """
    guess = np.asarray(guess, dtype=float)
    current = helpers.scan_points(ranges, angles, max_range)
    rows, cols, sub = helpers.local_window(geometry, guess)
    reference = helpers.occupied_points(np.asarray(logodds)[rows, cols], sub)
    if len(current) < helpers.MIN_POINTS or len(reference) < helpers.MIN_POINTS:
        return guess.copy(), False
    res = helpers.icp.scan_match(reference, current, guess, max_iterations=30)
    pose = np.asarray(res.pose, dtype=float).copy()
    pose[2] = helpers.wrap(pose[2])
    ok = (bool(np.all(np.isfinite(pose))) and res.rmse <= helpers.MAX_MATCH_RMSE
          and math.hypot(pose[0] - guess[0], pose[1] - guess[1]) <= helpers.MAX_JUMP_XY
          and abs(float(helpers.wrap(pose[2] - guess[2]))) <= helpers.MAX_JUMP_THETA)
    return (pose, True) if ok else (guess.copy(), False)


# ---------------------------------------------------------------- Task 4: the improved proposal
def gaussian_from_samples(points, log_target):
    """Task 4: (mu, cov, log_eta) of the points (K, 3) weighed by exp(log_target) (deck p28; paper eq. 15-17).

    eta = sum_j exp(log_target_j); mu = sum_j w_j x_j / eta; cov = sum_j w_j (x_j - mu)(x_j - mu)^T / eta.
    Angles: take the differences to the point with the largest weight, wrapped, so a cloud around +-pi stays whole.
    Work with log_target - max(log_target): exp of a log likelihood of -1000 is 0 in floating point.
    """
    pts = np.asarray(points, dtype=float)
    lt = np.asarray(log_target, dtype=float)
    k = int(np.argmax(lt))
    top = float(lt[k])
    if not np.isfinite(top):
        raise ValueError("log_target needs at least one finite value")
    w = np.exp(lt - top)
    s = float(w.sum())
    d = pts - pts[k]
    d[:, 2] = helpers.wrap(d[:, 2])
    mean_d = w @ d / s
    mu = pts[k] + mean_d
    mu[2] = float(helpers.wrap(mu[2]))
    c = d - mean_d
    cov = (w[:, None] * c).T @ c / s
    return mu, cov, top + math.log(s)


def improved_proposal_step(particles, u, ranges, angles, rng, alpha=ALPHA, use_motion: bool = True,
                           max_range: float = MAX_RANGE, match_range: float = MATCH_RANGE) -> np.ndarray:
    """Task 4: one step with the improved proposal (deck p25-29). Changes `particles` in place; returns ok (N,) bool.

    For each particle i with previous pose x and map m:
    1. guess = x (+) u (no noise); x* = scan_match_pose(m, ..., guess) (Task 3).
    2. If the match failed: sample from the motion model and add log p(z | x_t, m), as in Task 2.
    3. Else: the target of the proposal, as a function of points (P, 3):
         log target = log p(z | x_j, m) + log p(x_j | x, u)      (use_motion=True, paper eq. 15-17)
         log target = log p(z | x_j, m) + log c                  (use_motion=False, deck p26-28)
       with c = p(guess | x, u), the peak of the motion model: one constant for all particles (deck p26).
       (points, dV) = helpers.proposal_points(log target, x*): K points around the maximum (deck p27).
       (mu, cov, log eta) = gaussian_from_samples(points, log target(points)) (deck p28).
       Draw x_t from N(mu, cov) (helpers.sample_gaussian). Add log eta + log dV to the log weight
       (deck p29: the sum times the cell volume dV approximates the integral).
    4. Integrate the whole scan at x_t into the map of particle i (sheet 08).
    Steps 1 to 3 use only the beams shorter than match_range, as in Task 2.
    """
    geo = particles.geometry
    ok = np.zeros(particles.n, dtype=bool)
    for i in range(particles.n):
        prev = particles.poses[i].copy()
        guess = helpers.mcl_motion.apply_odometry(prev[None], u)[0]
        rows, cols, sub = helpers.local_window(geo, guess)
        window = particles.maps[i][rows, cols]
        dist = distance_field(window, geo.resolution)
        x_star, ok[i] = scan_match_pose(particles.maps[i], geo, ranges, angles, guess, match_range)
        if ok[i]:
            log_c = float(helpers.log_pose_density(guess[None], u, prev, alpha)[0])

            def log_target(pts, prev=prev, dist=dist, sub=sub, log_c=log_c):
                obs = scan_log_likelihood(dist, sub, pts, ranges, angles, match_range)
                return obs + (helpers.log_pose_density(pts, u, prev, alpha) if use_motion else log_c)

            pts, dv = helpers.proposal_points(log_target, x_star)
            mu, cov, log_eta = gaussian_from_samples(pts, log_target(pts))
            new = helpers.sample_gaussian(rng, mu, cov)
            new[2] = float(helpers.wrap(new[2]))
            gain = log_eta + math.log(dv)
        else:
            new = helpers.pf.sample_motion_model(rng, u, prev[None], alpha)[0]
            gain = scan_log_likelihood(dist, sub, new, ranges, angles, match_range)[0]
        particles.logw[i] += gain
        particles.maps[i][rows, cols] = mapping.integrate_scan(window, sub, new, ranges, angles, max_range)
        particles.poses[i] = new
    return ok


# ---------------------------------------------------------------- Task 5: selective resampling
def effective_sample_size(logw) -> float:
    """Task 5: n_eff = 1 / sum_i w_i^2 of the normalized weights w = exp(logw) / sum exp(logw) (deck p34)."""
    w = np.exp(np.asarray(logw, dtype=float) - np.max(logw))
    w /= w.sum()
    return float(1.0 / np.sum(w * w))


def resample_if_needed(particles, rng, threshold: float = 0.5):
    """Task 5: resample only if n_eff < threshold * N (deck p35). Returns (particle set, parent indices or None).

    Below the threshold: draw parents with stochastic universal sampling (sheet 09), copy the poses AND the maps of
    the parents (the new set must not share memory with the old one), and set all log weights to 0.
    threshold = inf resamples at every step (deck p32: the filter of deck 09).
    """
    n = particles.n
    if effective_sample_size(particles.logw) >= threshold * n:
        return particles, None
    idx = np.asarray(helpers.fastslam.stochastic_universal_sampling(helpers.normalized(particles.logw), rng))
    return ParticleSet(particles.poses[idx].copy(), particles.maps[idx], np.zeros(n), particles.geometry), idx
