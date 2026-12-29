"""3D Gaussian splatting from first principles, in NumPy: one reference renderer for the lesson.

Own code from the formulas of 3DGS (Kerbl et al. 2023, eq. 4-6) and EWA splatting (Zwicker et al. 2002).
The test tests/test_splat_math_gpu.py compares it with gsplat 1.4.0 `rasterization` (the rasterizer of
AnySplat, upstream src/model/decoder/decoder_splatting_cuda.py:78-86).

Steps for one camera (world-to-camera rotation W, translation t, pinhole K):
1. Covariance in the world: Sigma = R S S^T R^T, R from the unit quaternion, S = diag(scale).
2. Mean in the camera: mu_c = W mu + t.
3. Jacobian of the projection (u, v) = (fx x/z + cx, fy y/z + cy) at mu_c:
   J = [[fx/z, 0, -fx x/z^2], [0, fy/z, -fy y/z^2]].
4. Covariance on the image: Sigma' = J W Sigma W^T J^T, plus eps2d on the diagonal (a low-pass filter).
5. Opacity at pixel p: alpha = o exp(-0.5 d^T Sigma'^-1 d), d = p - mu_2d; skip alpha < 1/255, cap 0.999
   (gsplat 1.4.0 csrc/rasterize_to_pixels_fwd.cu:146-147).
6. Front-to-back compositing in depth order: C = sum_i c_i alpha_i T_i + T_end * background,
   with the transmittance T_i = prod_{j<i} (1 - alpha_j). A pixel stops before the Gaussian that would
   bring T to 1e-4 or below (same file, line 152).
"""

from __future__ import annotations

import numpy as np

SH_C0 = 0.28209479177387814  # 1 / (2 sqrt(pi)), the constant spherical harmonic


def quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    """Rotation matrices (..., 3, 3) from quaternions (..., 4) in the order w, x, y, z."""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def covariance_3d(scales: np.ndarray, quats_wxyz: np.ndarray) -> np.ndarray:
    """Sigma = R S S^T R^T for each Gaussian: (N, 3, 3), symmetric and positive semi-definite."""
    R = quat_wxyz_to_mat(quats_wxyz)
    M = R * np.asarray(scales, float)[:, None, :]  # R @ diag(s)
    return M @ np.swapaxes(M, -1, -2)


def projection_jacobian(mu_c: np.ndarray, fx: float, fy: float) -> np.ndarray:
    """J (N, 2, 3) of the pinhole projection at camera points mu_c (N, 3)."""
    x, y, z = mu_c[:, 0], mu_c[:, 1], mu_c[:, 2]
    J = np.zeros((len(mu_c), 2, 3))
    J[:, 0, 0] = fx / z
    J[:, 0, 2] = -fx * x / z**2
    J[:, 1, 1] = fy / z
    J[:, 1, 2] = -fy * y / z**2
    return J


def project_gaussians(means, covs, viewmat, K, eps2d: float = 0.3):
    """Image means (N, 2), image covariances (N, 2, 2) and camera depths (N,) of 3D Gaussians.

    viewmat: 4 x 4 world-to-camera matrix (OpenCV frame). Sigma' = J W Sigma W^T J^T + eps2d I.
    """
    W, t = viewmat[:3, :3], viewmat[:3, 3]
    mu_c = means @ W.T + t
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    J = projection_jacobian(mu_c, fx, fy)
    cov_c = W @ covs @ W.T
    cov2d = J @ cov_c @ np.swapaxes(J, -1, -2) + eps2d * np.eye(2)
    uv = np.stack([fx * mu_c[:, 0] / mu_c[:, 2] + cx, fy * mu_c[:, 1] / mu_c[:, 2] + cy], -1)
    return uv, cov2d, mu_c[:, 2]


def rasterize(means, quats_wxyz, scales, opacities, colors, viewmat, K, width, height,
              background=(0.0, 0.0, 0.0), eps2d: float = 0.3, near: float = 0.01):
    """Reference renderer: RGB image (H, W, 3), accumulated depth (H, W) and alpha (H, W).

    colors: (N, 3) RGB in [0, 1]. Pixel centres at (i + 0.5, j + 0.5), as in gsplat.
    The depth is sum_i z_i alpha_i T_i without division by alpha (gsplat "RGB+D" mode).
    """
    covs = covariance_3d(scales, quats_wxyz)
    uv, cov2d, z = project_gaussians(np.asarray(means, float), covs, np.asarray(viewmat, float), np.asarray(K, float), eps2d)
    keep = z > near
    order = np.argsort(z[keep], kind="stable")
    idx = np.nonzero(keep)[0][order]
    ys, xs = np.mgrid[0:height, 0:width]
    px = np.stack([xs + 0.5, ys + 0.5], -1).astype(float)
    img = np.zeros((height, width, 3))
    dep = np.zeros((height, width))
    T = np.ones((height, width))
    done = np.zeros((height, width), bool)
    for i in idx:
        inv = np.linalg.inv(cov2d[i])
        d = px - uv[i]
        power = -0.5 * np.einsum("hwi,ij,hwj->hw", d, inv, d)
        a = np.minimum(0.999, opacities[i] * np.exp(power))
        a = np.where((power <= 0) & (a >= 1.0 / 255.0) & ~done, a, 0.0)
        stop = T * (1.0 - a) <= 1e-4
        done |= stop
        a = np.where(stop, 0.0, a)
        w = a * T
        img += w[..., None] * np.asarray(colors[i], float)
        dep += w * z[i]
        T = T * (1.0 - a)
    img += T[..., None] * np.asarray(background, float)
    return img, dep, 1.0 - T


def composite_1d(alphas, colors, background=0.0):
    """Front-to-back compositing along one ray: returns (colour, transmittance left)."""
    T = 1.0
    c = 0.0
    for a, col in zip(alphas, colors):
        c += col * a * T
        T *= 1.0 - a
    return c + T * background, T
