"""Camera geometry for the AnySplat lesson: Sim(3) alignment, pose errors, pose AUC, intrinsics and depth errors.

Own NumPy code, written for this lesson from the textbook formulas. Conventions:

* A pose ``T_wc`` is a 4 x 4 camera-to-world matrix in the OpenCV camera frame (x right, y down, z forward).
* An extrinsic ``E = inv(T_wc)`` maps world points into the camera frame.
* ``K`` is the 3 x 3 pinhole matrix in pixels.

Why Sim(3): images fix a scene only up to a similarity transform. Any rotation and translation of the world
(the gauge) and any common scale of the scene and the camera centres give the same pixels. AnySplat puts
its world at the first camera (upstream ``src/model/encoder/anysplat.py:575``) and picks its own unit.
So a comparison with ground truth first removes 7 numbers: rotation (3), translation (3) and scale (1).
"""

from __future__ import annotations

import itertools
import math

import numpy as np

# MuJoCo cameras look along -z with y up; OpenCV cameras look along +z with y down.
MJ_TO_CV = np.diag([1.0, -1.0, -1.0])


def rot_angle_deg(R: np.ndarray) -> float:
    """Geodesic angle of a rotation matrix, in degrees: acos((trace(R) - 1) / 2)."""
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def rot_err_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Angle of R_a^T R_b in degrees."""
    return rot_angle_deg(R_a.T @ R_b)


def vec_angle_deg(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    """Angle between two vectors in degrees (0 to 180)."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < eps or nb < eps:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1.0, 1.0))))


def project_to_so3(M: np.ndarray) -> np.ndarray:
    """Closest rotation (Frobenius norm) to a 3 x 3 matrix, by SVD with det = +1."""
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares similarity dst ~ s R src + t (Umeyama 1991, eq. 40-42).

    src, dst: (N, 3), N >= 3 points that are not on one line. Returns (s, R, t).
    """
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    var_s = (xs**2).sum() / len(src)
    cov = xd.T @ xs / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / var_s)
    t = mu_d - s * R @ mu_s
    return s, R, t


def align_sim3_poses(T_true: np.ndarray, T_pred: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Sim(3) that maps the true world into the predicted world, from whole camera poses.

    The rotation is the chordal mean of R_pred_i R_true_i^T; this works for 2 cameras too, where the
    centres alone leave a rotation about the baseline free. Then scale and translation come from the
    camera centres by least squares. Returns (s, R, t) with c_pred ~ s R c_true + t.
    """
    T_true = np.asarray(T_true, float)
    T_pred = np.asarray(T_pred, float)
    M = sum(Tp[:3, :3] @ Tt[:3, :3].T for Tt, Tp in zip(T_true, T_pred))
    R = project_to_so3(M)
    c_t = T_true[:, :3, 3] @ R.T
    c_p = T_pred[:, :3, 3]
    xt, xp = c_t - c_t.mean(0), c_p - c_p.mean(0)
    denom = (xt**2).sum()
    s = float((xt * xp).sum() / denom) if denom > 1e-12 else 1.0
    t = c_p.mean(0) - s * c_t.mean(0)
    return s, R, t


def apply_sim3_to_pose(s: float, R: np.ndarray, t: np.ndarray, T_wc: np.ndarray) -> np.ndarray:
    """Pose of the same camera in the other world: R_new = R R_wc, c_new = s R c + t."""
    out = np.eye(4)
    out[:3, :3] = R @ T_wc[:3, :3]
    out[:3, 3] = s * R @ T_wc[:3, 3] + t
    return out


def invert_sim3(s: float, R: np.ndarray, t: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Inverse similarity: x = (1/s) R^T (y - t)."""
    return 1.0 / s, R.T, -(R.T @ t) / s


def pose_errors_after_sim3(T_true: np.ndarray, T_pred: np.ndarray, use_umeyama: bool | None = None) -> dict:
    """Absolute errors after one Sim(3) alignment of the true poses into the predicted world.

    Translation errors are given in the units of the true world (metres), so the predicted centres
    are mapped back with the inverse similarity.
    """
    n = len(T_true)
    if use_umeyama is None:
        use_umeyama = n >= 3
    if use_umeyama:
        s, R, t = umeyama_sim3(T_true[:, :3, 3], T_pred[:, :3, 3])
    else:
        s, R, t = align_sim3_poses(T_true, T_pred)
    si, Ri, ti = invert_sim3(s, R, t)
    rot, trans = [], []
    for Tt, Tp in zip(T_true, T_pred):
        Tb = apply_sim3_to_pose(si, Ri, ti, Tp)
        rot.append(rot_err_deg(Tt[:3, :3], Tb[:3, :3]))
        trans.append(float(np.linalg.norm(Tt[:3, 3] - Tb[:3, 3])))
    return {
        "scale": s,
        "rot_err_deg": rot,
        "trans_err_m": trans,
        "rot_err_mean_deg": float(np.mean(rot)),
        "ate_rmse_m": float(np.sqrt(np.mean(np.square(trans)))),
        "method": "umeyama_centres" if use_umeyama else "rotation_mean",
    }


def relative_pose_errors(T_true: np.ndarray, T_pred: np.ndarray, sign_ambiguity: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Scale-free errors for all ordered-free pairs i < j: rotation error and translation-direction error.

    The relative motion is E_j inv(E_i) with E = inv(T_wc). With sign_ambiguity the direction error is
    min(a, 180 - a), as in the pose AUC of VGGT and AnySplat (upstream src/utils/pose.py:87-88).
    """
    E_t = np.linalg.inv(T_true)
    E_p = np.linalg.inv(T_pred)
    rre, rta = [], []
    for i, j in itertools.combinations(range(len(T_true)), 2):
        Mt = E_t[j] @ np.linalg.inv(E_t[i])
        Mp = E_p[j] @ np.linalg.inv(E_p[i])
        rre.append(rot_err_deg(Mt[:3, :3], Mp[:3, :3]))
        a = vec_angle_deg(Mt[:3, 3], Mp[:3, 3])
        rta.append(min(a, 180.0 - a) if sign_ambiguity else a)
    return np.array(rre), np.array(rta)


def pose_auc(rre: np.ndarray, rta: np.ndarray, max_deg: int) -> float:
    """AUC of the accuracy curve of max(RRE, RTA) over the thresholds 1, 2, ..., max_deg degrees.

    Same value as upstream calculate_auc_np (src/utils/pose.py:151-169): the mean of the cumulative
    histogram with 1-degree bins. A pair with an error above max_deg counts as a miss.
    """
    err = np.maximum(rre, rta)
    return float(np.mean([(err < k).mean() for k in range(1, max_deg + 1)]))


def intrinsics_errors(K_true: np.ndarray, K_pred: np.ndarray) -> dict:
    """Relative focal errors and principal-point error in pixels."""
    fx_t, fy_t, cx_t, cy_t = K_true[0, 0], K_true[1, 1], K_true[0, 2], K_true[1, 2]
    fx_p, fy_p, cx_p, cy_p = K_pred[0, 0], K_pred[1, 1], K_pred[0, 2], K_pred[1, 2]
    return {
        "fx_rel_err": float((fx_p - fx_t) / fx_t),
        "fy_rel_err": float((fy_p - fy_t) / fy_t),
        "pp_err_px": float(math.hypot(cx_p - cx_t, cy_p - cy_t)),
    }


def fov_deg(f_px: float, size_px: float) -> float:
    """Full field of view for focal f and image size: 2 atan(size / (2 f))."""
    return float(np.degrees(2.0 * np.arctan(size_px / (2.0 * f_px))))


def depth_errors(d_true: np.ndarray, d_pred: np.ndarray, mask: np.ndarray | None = None, scale: float | None = None) -> dict:
    """AbsRel and delta1 of a depth map (paper eq. for AbsRel, L470-477 of the arXiv source).

    scale: a fixed factor for d_pred (for example 1/s of the Sim(3)). None = the per-image median ratio.
    """
    d_true = np.asarray(d_true, float)
    d_pred = np.asarray(d_pred, float)
    m = np.isfinite(d_true) & (d_true > 0) & np.isfinite(d_pred) & (d_pred > 0)
    if mask is not None:
        m &= mask
    if not m.any():
        return {"absrel": float("nan"), "delta1": float("nan"), "scale": float("nan")}
    if scale is None:
        scale = float(np.median(d_true[m]) / np.median(d_pred[m]))
    p = d_pred[m] * scale
    t = d_true[m]
    ratio = np.maximum(p / t, t / p)
    return {"absrel": float(np.mean(np.abs(p - t) / t)), "delta1": float(np.mean(ratio < 1.25)), "scale": float(scale)}


def mujoco_cam_to_cv_pose(cam_xpos: np.ndarray, cam_xmat: np.ndarray) -> np.ndarray:
    """OpenCV camera-to-world pose from MuJoCo data.cam_xpos and data.cam_xmat (3 x 3, row major)."""
    T = np.eye(4)
    T[:3, :3] = np.asarray(cam_xmat, float).reshape(3, 3) @ MJ_TO_CV
    T[:3, 3] = cam_xpos
    return T


def look_at_cv(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """OpenCV camera-to-world pose at eye, looking at target (z forward, y down)."""
    eye = np.asarray(eye, float)
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, float))
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(z, np.array([0.0, 1.0, 0.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = eye
    return T


def mean_ci95(x) -> tuple[float, float, float]:
    """Mean and a 95 % t interval (n - 1 degrees of freedom). For n = 1 the interval is NaN."""
    from scipy import stats

    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(x.mean())
    if len(x) < 2:
        return m, float("nan"), float("nan")
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    return m, m - h, m + h
