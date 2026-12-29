"""Trajectory errors against ground truth. Pure NumPy; each function has a test in tests/test_metrics.py.

Definitions (Sturm et al., "A Benchmark for the Evaluation of RGB-D SLAM Systems", IROS 2012):
  ATE  absolute trajectory error: align the estimate to the truth with one rigid transform, then take
       the root mean square of the position differences. It measures global consistency.
  RPE  relative pose error: compare the motion over a fixed time step in the estimate and in the truth.
       It measures drift, with no alignment.
A pose is a pair (position (3,), rotation matrix (3, 3)) of the body in a fixed frame.
"""

from __future__ import annotations

import math

import numpy as np

from . import rig

# Two-sided 95 % quantile of Student's t for n - 1 degrees of freedom, n = 2 .. 10.
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def rigid_align(est, ref):
    """Rotation R and translation t that minimize sum |ref_i - (R est_i + t)|^2 (Kabsch, no scale)."""
    est = np.asarray(est, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    mu_e, mu_r = est.mean(axis=0), ref.mean(axis=0)
    cov = (ref - mu_r).T @ (est - mu_e)
    u, _, vt = np.linalg.svd(cov)
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rot = u @ d @ vt
    return rot, mu_r - rot @ mu_e


def ate(est_pos, ref_pos) -> dict:
    """Absolute trajectory error after a rigid alignment over all poses."""
    est_pos = np.asarray(est_pos, dtype=np.float64)
    ref_pos = np.asarray(ref_pos, dtype=np.float64)
    rot, trans = rigid_align(est_pos, ref_pos)
    aligned = est_pos @ rot.T + trans
    err = np.linalg.norm(aligned - ref_pos, axis=1)
    return {"rmse": float(np.sqrt(np.mean(err**2))), "mean": float(err.mean()), "median": float(np.median(err)),
            "max": float(err.max()), "errors": err, "aligned": aligned, "rot": rot, "trans": trans}


def start_aligned_error(est_pos, est_rot, ref_pos, ref_rot) -> np.ndarray:
    """Position error of each pose when only the first pose is aligned. It shows the growth of drift."""
    est_pos, ref_pos = np.asarray(est_pos, dtype=np.float64), np.asarray(ref_pos, dtype=np.float64)
    rot = np.asarray(ref_rot[0]) @ np.asarray(est_rot[0]).T
    trans = ref_pos[0] - rot @ est_pos[0]
    return np.linalg.norm(est_pos @ rot.T + trans - ref_pos, axis=1)


def relative(pos, rot, i, j):
    """Motion from pose i to pose j, in the frame of pose i: (R_i^T (p_j - p_i), R_i^T R_j)."""
    ri_t = np.swapaxes(rot[i], -1, -2)
    return np.einsum("...ij,...j->...i", ri_t, pos[j] - pos[i]), ri_t @ rot[j]


def pairs_by_time(t, delta: float, tol: float):
    """Index pairs (i, j) with t[j] - t[i] = delta within tol. A lost scan gives no pair, not a wrong pair."""
    t = np.asarray(t, dtype=np.float64)
    j = np.searchsorted(t, t + delta - tol)
    i = np.arange(len(t))
    ok = j < len(t)
    i, j = i[ok], j[ok]
    ok = np.abs(t[j] - t[i] - delta) <= tol
    return i[ok], j[ok]


def rpe(est_pos, est_rot, ref_pos, ref_rot, pairs) -> dict:
    """Relative pose error over the index pairs (i, j). Translation in m (RMSE), rotation in degrees (mean, max)."""
    i, j = pairs
    if len(i) == 0:
        return {"trans_rmse": float("nan"), "rot_mean_deg": float("nan"), "rot_max_deg": float("nan"), "pairs": 0}
    dp_e, dr_e = relative(np.asarray(est_pos), np.asarray(est_rot), i, j)
    dp_r, dr_r = relative(np.asarray(ref_pos), np.asarray(ref_rot), i, j)
    # Error motion E = ref^-1 * est for each pair.
    e_rot = np.swapaxes(dr_r, -1, -2) @ dr_e
    e_pos = np.einsum("...ji,...j->...i", dr_r, dp_e - dp_r)
    ang = np.degrees(np.linalg.norm(rig.so3_log(e_rot), axis=1))
    tr = np.linalg.norm(e_pos, axis=1)
    return {"trans_rmse": float(np.sqrt(np.mean(tr**2))), "rot_mean_deg": float(ang.mean()),
            "rot_max_deg": float(ang.max()), "pairs": int(len(i))}


def rotation_error_deg(est_rot, ref_rot, align_rot=None) -> np.ndarray:
    """Angle between each estimated and true rotation, after the left rotation `align_rot`."""
    est_rot = np.asarray(est_rot, dtype=np.float64)
    if align_rot is not None:
        est_rot = align_rot @ est_rot
    delta = np.swapaxes(np.asarray(ref_rot), -1, -2) @ est_rot
    return np.degrees(np.linalg.norm(rig.so3_log(delta), axis=1))


def slerp(q0, q1, u):
    """Spherical interpolation of quaternions (x, y, z, w). u has shape (n,)."""
    q0, q1 = np.asarray(q0, dtype=np.float64), np.asarray(q1, dtype=np.float64)
    dot = np.sum(q0 * q1, axis=-1)
    q1 = np.where(dot[..., None] < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    small = theta < 1e-6
    s = np.sin(np.where(small, 1.0, theta))
    w0 = np.where(small, 1.0 - u, np.sin((1.0 - u) * theta) / s)
    w1 = np.where(small, u, np.sin(u * theta) / s)
    out = w0[..., None] * q0 + w1[..., None] * q1
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def interpolate_poses(t_ref, pos_ref, quat_ref, t):
    """Truth at the times t: linear in position, spherical in rotation. Times outside the range clamp."""
    t_ref = np.asarray(t_ref, dtype=np.float64)
    t = np.clip(np.asarray(t, dtype=np.float64), t_ref[0], t_ref[-1])
    hi = np.clip(np.searchsorted(t_ref, t, side="right"), 1, len(t_ref) - 1)
    lo = hi - 1
    u = (t - t_ref[lo]) / (t_ref[hi] - t_ref[lo])
    pos = (1.0 - u)[:, None] * np.asarray(pos_ref)[lo] + u[:, None] * np.asarray(pos_ref)[hi]
    quat = slerp(np.asarray(quat_ref)[lo], np.asarray(quat_ref)[hi], u)
    return pos, rig.rot_from_quat(quat)


def path_length(pos) -> float:
    pos = np.asarray(pos, dtype=np.float64)
    return float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)))


def summary(values) -> dict:
    """Mean, sample standard deviation and the 95 % t interval of the mean of a few seeds."""
    x = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=np.float64)
    n = int(x.size)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "ci95": float("nan"),
                "min": float("nan"), "max": float("nan")}
    std = float(x.std(ddof=1)) if n > 1 else 0.0
    half = T_975.get(n - 1, 1.96) * std / math.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "mean": float(x.mean()), "std": std, "ci95": float(half),
            "min": float(x.min()), "max": float(x.max())}
