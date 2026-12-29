"""Error measures of the ViPE paper, own implementation.

  - ATE: absolute trajectory error after the best rigid alignment (paper, Section 4.1.1), with the Umeyama method.
    `ate` also fits a scale, unless with_scale=False.
  - Focal error: absolute difference of the field-of-view angles (paper, Section 4.1.1).
  - Sampson error: first-order distance of a match to its epipolar line (paper, Eq. 7).
  - Shuttle error: run the video forward and backward and compare the two trajectories (paper, Section 4.1.2).
No upstream code.
"""

from __future__ import annotations

import numpy as np

from integrations.vipe import camera


def relative_to_first(R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera poses rewritten so that camera 0 is the world frame."""
    R0, t0 = R[0], t[0]
    R0_inv, t0_inv = camera.invert(R0, t0)
    R_new = np.einsum("nab,bc->nac", R, R0_inv)
    t_new = np.einsum("nab,b->na", R, t0_inv) + t
    return R_new, t_new


def centers(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Camera positions (N, 3) of world-to-camera poses."""
    return -np.einsum("nba,nb->na", R, t)


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity (s, R, t) that minimizes sum ||dst - (s R src + t)||^2 (Umeyama 1991)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    cov = b.T @ a / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    var = np.mean(np.sum(a**2, axis=1))
    s = float(np.trace(np.diag(S) @ D) / var) if with_scale and var > 0 else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def ate(est: np.ndarray, true: np.ndarray, with_scale: bool = True) -> tuple[float, float]:
    """Root mean square position error after alignment, and the scale of the alignment."""
    s, R, t = umeyama(est, true, with_scale)
    err = true - (s * est @ R.T + t)
    return float(np.sqrt(np.mean(np.sum(err**2, axis=1)))), s


def path_length(points: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))


def shuttle_ate(forward: np.ndarray, backward_reversed: np.ndarray) -> float:
    """S-ATE of the paper: scale both paths to length 1, align them rigidly, take the RMSE.

    `backward_reversed` holds the camera positions of the reversed video, put back into forward frame order.
    """
    a = forward / max(path_length(forward), 1e-12)
    b = backward_reversed / max(path_length(backward_reversed), 1e-12)
    return ate(b, a, with_scale=False)[0]


def focal_error_deg(f_est: float, f_true: float, size_px: float) -> float:
    """Absolute difference of the field-of-view angles in degrees across size_px pixels."""
    return float(np.degrees(abs(camera.focal_to_fov(f_est, size_px) - camera.focal_to_fov(f_true, size_px))))


def intrinsic_matrix(f: float, cx: float, cy: float) -> np.ndarray:
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])


def fundamental(f: float, cx: float, cy: float, R_ji: np.ndarray, t_ji: np.ndarray) -> np.ndarray:
    """F with x_j^T F x_i = 0 for camera i to camera j: F = K^-T [t]x R K^-1."""
    K_inv = np.linalg.inv(intrinsic_matrix(f, cx, cy))
    return K_inv.T @ camera.hat(t_ji) @ R_ji @ K_inv


def sampson(x_i: np.ndarray, x_j: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Sampson error of each match (Eq. 7): |y^T F x| / sqrt(||S F x||^2 + ||S F^T y||^2), S = diag(1, 1, 0)."""
    xh = np.concatenate([x_i, np.ones((len(x_i), 1))], axis=1)
    yh = np.concatenate([x_j, np.ones((len(x_j), 1))], axis=1)
    Fx = xh @ F.T
    Fty = yh @ F
    num = np.abs(np.sum(yh * Fx, axis=1))
    den = np.sqrt(Fx[:, 0] ** 2 + Fx[:, 1] ** 2 + Fty[:, 0] ** 2 + Fty[:, 1] ** 2)
    return num / np.maximum(den, 1e-12)


def pose_errors(R_est, t_est, R_true, t_true) -> dict:
    """Errors of estimated poses against the truth, both rewritten relative to frame 0."""
    R_t, t_t = relative_to_first(R_true, t_true)
    R_e, t_e = relative_to_first(R_est, t_est)
    c_t, c_e = centers(R_t, t_t), centers(R_e, t_e)
    ate_metric, _ = ate(c_e, c_t, with_scale=False)
    ate_sim, scale = ate(c_e, c_t, with_scale=True)
    rot = [camera.rotation_angle_deg(a, b) for a, b in zip(R_e, R_t)]
    return {
        "ate_m": ate_metric,
        "ate_sim3_m": ate_sim,
        "scale_to_truth": scale,
        "rot_err_deg_mean": float(np.mean(rot)),
        "rot_err_deg_max": float(np.max(rot)),
        "path_length_true_m": path_length(c_t),
        "path_length_est": path_length(c_e),
    }
