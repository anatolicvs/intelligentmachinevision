"""Similarity alignment, gravity alignment and support planes.

The metric stage of the pipeline needs three operations:

1. A similarity transform (Sim(3): scale s, rotation R, translation t) that maps one set of camera
   centres onto another, for example VGGT poses onto ARKit poses. The report gives the same numbers
   as the SpAItial `input_alignment` block: scale, rmse_m and rotation_rmse_deg.
2. A rotation that turns a measured up direction into +z, with no turn about the vertical axis.
3. A support plane (floor or table top) by RANSAC, for the height origin and as a gravity check.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Sim3:
    """y = s R x + t."""

    s: float
    R: np.ndarray
    t: np.ndarray

    def apply(self, X: np.ndarray) -> np.ndarray:
        return self.s * np.asarray(X, float) @ self.R.T + self.t

    def matrix(self) -> np.ndarray:
        M = np.eye(4)
        M[:3, :3] = self.s * self.R
        M[:3, 3] = self.t
        return M

    def inverse(self) -> "Sim3":
        return Sim3(1.0 / self.s, self.R.T, -(self.R.T @ self.t) / self.s)

    def apply_to_poses(self, T_wc: np.ndarray) -> np.ndarray:
        """Camera poses T_world_from_camera of the source world, expressed in the target world.

        The rotation part turns with R; the centre maps with the full similarity. The camera axes stay.
        """
        T_wc = np.asarray(T_wc, float)
        out = T_wc.copy()
        out[..., :3, :3] = np.einsum("ij,...jk->...ik", self.R, T_wc[..., :3, :3])
        out[..., :3, 3] = self.apply(T_wc[..., :3, 3])
        return out

    @staticmethod
    def from_matrix(M: np.ndarray) -> "Sim3":
        A = np.asarray(M, float)[:3, :3]
        s = float(np.cbrt(np.linalg.det(A)))
        return Sim3(s, A / s, np.asarray(M, float)[:3, 3].copy())

    def to_json(self) -> dict:
        return {"scale": self.s, "rotation": self.R.tolist(), "translation": self.t.tolist(),
                "matrix": self.matrix().tolist()}


def project_to_so3(M: np.ndarray) -> np.ndarray:
    """Closest rotation to a 3 x 3 matrix in the Frobenius norm (SVD with det = +1)."""
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def rotation_angle_deg(R: np.ndarray) -> float:
    """Angle of a rotation matrix in degrees."""
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> Sim3:
    """Least-squares similarity dst ~ s R src + t (Umeyama 1991, eq. 40 to 42).

    src, dst: (N, 3) with N >= 3 points that are not on one line.
    """
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError(f"need two (N, 3) arrays, got {src.shape} and {dst.shape}")
    if len(src) < 3:
        raise ValueError("need at least 3 points")
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    var_s = (xs**2).sum() / len(src)
    if var_s < 1e-12:
        raise ValueError("source points coincide")
    cov = xd.T @ xs / len(src)
    U, S, Vt = np.linalg.svd(cov)
    if S[1] < 1e-9 * max(S[0], 1e-30):
        raise ValueError("points are on one line: rotation about that line is free")
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / var_s) if with_scale else 1.0
    return Sim3(s, R, mu_d - s * R @ mu_s)


@dataclass
class TrajectoryAlignment:
    """Sim(3) from a source trajectory into a reference trajectory, with residuals in reference units."""

    sim3: Sim3
    rmse_m: float
    max_error_m: float
    rotation_rmse_deg: float
    n_frames: int

    def to_json(self) -> dict:
        d = asdict(self)
        d["sim3"] = self.sim3.to_json()
        return d


def align_trajectories(T_src: np.ndarray, T_ref: np.ndarray, with_scale: bool = True) -> TrajectoryAlignment:
    """Align camera poses T_world_from_camera (N, 4, 4) of two reconstructions of the same frames.

    The centres give the Sim(3) by Umeyama. The rotation residual compares each aligned camera
    rotation with its reference rotation. Both pose sets must use the same camera axes.
    """
    T_src, T_ref = np.asarray(T_src, float), np.asarray(T_ref, float)
    sim = umeyama(T_src[:, :3, 3], T_ref[:, :3, 3], with_scale=with_scale)
    aligned = sim.apply_to_poses(T_src)
    err = np.linalg.norm(aligned[:, :3, 3] - T_ref[:, :3, 3], axis=1)
    rot = np.array([rotation_angle_deg(a[:3, :3].T @ r[:3, :3]) for a, r in zip(aligned, T_ref)])
    return TrajectoryAlignment(sim, float(np.sqrt(np.mean(err**2))), float(err.max()),
                               float(np.sqrt(np.mean(rot**2))), len(T_src))


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation that turns direction a into direction b (Rodrigues)."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -1.0 + 1e-12:  # opposite: turn by pi about any axis normal to a
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c)


def gravity_alignment(up: np.ndarray) -> np.ndarray:
    """Rotation that maps the measured up direction onto +z with the smallest turn."""
    return rotation_between(up, np.array([0.0, 0.0, 1.0]))


def fit_plane(P: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares plane n . x + d = 0 through points P (N, 3), |n| = 1."""
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[-1]
    return n, -float(n @ c)


def ransac_plane(points: np.ndarray, up: np.ndarray, thresh: float, iters: int = 2000,
                 max_tilt_deg: float = 20.0, below: float | None = None,
                 seed: int = 0) -> tuple[np.ndarray, float, np.ndarray]:
    """Plane with the most inliers among planes nearly normal to `up`.

    `below`: use only points lower than this height along up (the floor is under the cameras).
    Returns the normal n (with n . up > 0), the offset d and the inlier mask over all points.
    """
    points = np.asarray(points, float)
    up = np.asarray(up, float) / np.linalg.norm(up)
    rng = np.random.default_rng(seed)
    cand = points if below is None else points[points @ up < below]
    if len(cand) < 3:
        raise ValueError("fewer than 3 candidate points")
    cos_max = np.cos(np.radians(max_tilt_deg))
    best, best_count = None, -1
    for _ in range(iters):
        s = cand[rng.choice(len(cand), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n /= norm
        if n @ up < 0:
            n = -n
        if n @ up < cos_max:
            continue
        inl = np.abs(points @ n - n @ s[0]) < thresh
        if inl.sum() > best_count:
            best, best_count = inl, int(inl.sum())
    if best is None:
        raise RuntimeError("no plane normal to up found")
    n, d = fit_plane(points[best])
    if n @ up < 0:
        n, d = -n, -d
    return n, d, best
