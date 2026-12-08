"""Error measures against exact ground truth, for Task 11. Own code; NumPy only (SciPy for the t quantile).

Poses are camera-to-world 4 x 4 matrices in OpenCV axes, as ViPE writes them (vipe/utils/io.py L146-L164).
The protocol below was fixed before the first ViPE output was read:

  focal length error   100 (f_est / f_true - 1), in %
  ATE (Sim(3))         RMS camera-centre error after the best rotation, shift and scale (Umeyama)
  ATE (SE(3))          the same without the scale: the error in metres if you trust the unit of ViPE
  scale ratio          size of the ViPE path / size of the true path = 1 / s of the Sim(3) fit. Only for a true
                       path of 0.5 m or more; a turn on the spot and a hover give no usable scale
  RPE                  over 5 frames: translation error (m, after the Sim(3) scale) and rotation error (degrees)
  rotation error       rot_err_deg: mean angle between true and ViPE orientations after the SE(3) fit of the camera
                       centres. Added after the first ViPE outputs: rot_err_fit_deg, the same angle after the best
                       rotation of the orientations themselves. The centres of a straight path or of a turn on the spot
                       leave the roll about the path free, so rot_err_deg is not defined there; rot_err_fit_deg is
  depth                frames of the dense run; pixels with a true depth of 0.1 m to 20 m and a finite ViPE depth.
                       AbsRel = mean |d - d*| / d*, delta1 = share of pixels with max(d / d*, d* / d) < 1.25,
                       each per frame, then the mean over the frames. No scale fit ("metric"); also with a
                       median scale for each frame ("shape only"). Depth scale = median over frames of median(d / d*)
  interval             95 % Student t interval of the mean over the flights of one cell
"""

from __future__ import annotations

import math

import numpy as np

from integrations.vipe import metrics as M

MIN_PATH_FOR_SCALE_M = 0.5
RPE_DELTA = 5
DEPTH_MIN_M, DEPTH_MAX_M = 0.1, 20.0


def focal_error_pct(f_est: float, f_true: float) -> float:
    return 100.0 * (f_est / f_true - 1.0)


def rotation_angle_deg(R: np.ndarray) -> np.ndarray:
    """Angle of rotation matrices (..., 3, 3) in degrees."""
    c = (np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def align(est_c2w: np.ndarray, gt_c2w: np.ndarray, with_scale: bool) -> tuple[float, np.ndarray, np.ndarray]:
    """Sim(3) or SE(3) fit (s, R, t) of the ViPE camera centres onto the true ones: gt ~ s R est + t."""
    return M.umeyama(est_c2w[:, :3, 3], gt_c2w[:, :3, 3], with_scale=with_scale)


def apply(s: float, R: np.ndarray, t: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """Move ViPE poses into the true world with the fit: rotation R, scale s on positions, shift t."""
    out = c2w.copy()
    out[:, :3, :3] = np.einsum("ab,nbc->nac", R, c2w[:, :3, :3])
    out[:, :3, 3] = s * c2w[:, :3, 3] @ R.T + t
    return out


def ate(est_c2w: np.ndarray, gt_c2w: np.ndarray, with_scale: bool) -> dict:
    s, R, t = align(est_c2w, gt_c2w, with_scale)
    moved = apply(s, R, t, est_c2w)
    err = np.linalg.norm(moved[:, :3, 3] - gt_c2w[:, :3, 3], axis=1)
    rot = rotation_angle_deg(np.einsum("nba,nbc->nac", gt_c2w[:, :3, :3], moved[:, :3, :3]))
    return {"rmse_m": float(np.sqrt(np.mean(err**2))), "scale": float(s), "rot_mean_deg": float(np.mean(rot))}


def rpe(est_c2w: np.ndarray, gt_c2w: np.ndarray, delta: int = RPE_DELTA, scale: float = 1.0) -> dict:
    """Relative pose error over `delta` frames. ViPE translations are multiplied by `scale` first."""
    est = est_c2w.copy()
    est[:, :3, 3] *= scale
    inv = np.linalg.inv
    t_err, r_err = [], []
    for i in range(len(est) - delta):
        d_gt = inv(gt_c2w[i]) @ gt_c2w[i + delta]
        d_est = inv(est[i]) @ est[i + delta]
        e = inv(d_gt) @ d_est
        t_err.append(np.linalg.norm(e[:3, 3]))
        r_err.append(rotation_angle_deg(e[:3, :3]))
    if not t_err:
        return {"trans_rmse_m": float("nan"), "rot_mean_deg": float("nan")}
    return {"trans_rmse_m": float(np.sqrt(np.mean(np.square(t_err)))), "rot_mean_deg": float(np.mean(r_err))}


def rotation_fit_error_deg(est_c2w: np.ndarray, gt_c2w: np.ndarray) -> float:
    """Mean angle between true and ViPE orientations after the best global rotation R (R R_est ~ R_true, SVD)."""
    est_r, gt_r = est_c2w[:, :3, :3], gt_c2w[:, :3, :3]
    U, _, Vt = np.linalg.svd(np.einsum("nab,ncb->ac", gt_r, est_r))
    R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return float(np.mean(rotation_angle_deg(np.einsum("nba,bc,ncd->nad", gt_r, R, est_r))))


def path_length(c2w: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(c2w[:, :3, 3], axis=0), axis=1)))


def trajectory_errors(est_c2w: np.ndarray, gt_c2w: np.ndarray) -> dict:
    """All pose measures of the protocol for one video."""
    gt_len = path_length(gt_c2w)
    rigid = ate(est_c2w, gt_c2w, with_scale=False)
    out = {
        "gt_path_m": gt_len,
        "est_path": path_length(est_c2w),
        "ate_se3_m": rigid["rmse_m"],
        "rot_err_deg": rigid["rot_mean_deg"],
        "rot_err_fit_deg": rotation_fit_error_deg(est_c2w, gt_c2w),
        "scale_defined": gt_len >= MIN_PATH_FOR_SCALE_M,
    }
    if out["scale_defined"]:
        sim = ate(est_c2w, gt_c2w, with_scale=True)
        out.update(ate_sim3_m=sim["rmse_m"], scale_ratio=1.0 / sim["scale"], scale_err_pct=100.0 * (1.0 / sim["scale"] - 1.0))
        r = rpe(est_c2w, gt_c2w, scale=sim["scale"])
    else:
        out.update(ate_sim3_m=float("nan"), scale_ratio=float("nan"), scale_err_pct=float("nan"))
        r = rpe(est_c2w, gt_c2w, scale=1.0)
    out.update(rpe_trans_m=r["trans_rmse_m"], rpe_rot_deg=r["rot_mean_deg"])
    return out


def depth_frame(pred: np.ndarray, gt: np.ndarray) -> dict | None:
    """Depth measures of one frame; None when no pixel is valid."""
    valid = np.isfinite(gt) & (gt >= DEPTH_MIN_M) & (gt <= DEPTH_MAX_M) & np.isfinite(pred) & (pred > 0)
    if valid.sum() < 100:
        return None
    p, g = pred[valid].astype(np.float64), gt[valid].astype(np.float64)
    ratio = np.maximum(p / g, g / p)
    s = np.median(g) / np.median(p)
    return {
        "abs_rel": float(np.mean(np.abs(p - g) / g)),
        "delta1": float(np.mean(ratio < 1.25)),
        "abs_rel_median_scaled": float(np.mean(np.abs(s * p - g) / g)),
        "scale": float(np.median(p / g)),
        "valid_fraction": float(valid.mean()),
    }


def depth_errors(frames: list[dict | None]) -> dict:
    ok = [f for f in frames if f is not None]
    if not ok:
        return {"frames": 0}
    out = {k: float(np.mean([f[k] for f in ok])) for k in ("abs_rel", "delta1", "abs_rel_median_scaled", "valid_fraction")}
    out["depth_scale"] = float(np.median([f["scale"] for f in ok]))
    out["frames"] = len(ok)
    return out


def t_interval(values, conf: float = 0.95) -> dict:
    """Mean, Student t interval of the mean, and median of the finite values; n = number of finite values."""
    from scipy import stats

    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    n = len(x)
    if n == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "median": float("nan"), "n": 0}
    m, med = float(x.mean()), float(np.median(x))
    if n == 1:
        return {"mean": m, "lo": float("nan"), "hi": float("nan"), "median": med, "n": 1}
    h = float(stats.t.ppf(0.5 + conf / 2.0, n - 1) * x.std(ddof=1) / math.sqrt(n))
    return {"mean": m, "lo": m - h, "hi": m + h, "median": med, "n": n}
