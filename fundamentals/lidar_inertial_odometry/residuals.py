"""The two LiDAR residuals of GenZ-LIO, their Jacobians and their variances.

A scan point p (sensor frame) goes to the world with the pose (R, t): p_w = R p + t.

point-to-plane   z = n^T (p_w - q)        distance to the plane with normal n through q
point-to-point   z = || p_w - p' ||       distance to the matched map point p'

Both are one number for each point, so the filter can stack them in one vector.
Equations: Lee et al., "GenZ-LIO", arXiv 2603.16273v3, Section V-C and V-D. The LiDAR
frame is the IMU frame in this lesson (the upstream program has an extrinsic transform).
"""

# Upstream pointers (cocel-postech/genz-lio at commit 51527d0, folder cpp/genz_lio/core/).
# They help the reader to find the same step there. They are not the origin of this code.
#   HybridMetricUpdate.cpp:81-125    plane residual, Jacobian row and variance
#   HybridMetricUpdate.cpp:127-193   point residual, Jacobian row and variance
#   HybridMetricUpdate.cpp:176-180   discretization variance N_vox_acc * d_root^2 / N_pt_eval
#   VoxelMap.cpp:132                 covariance of a point from range and angle noise

import numpy as np


def body_covariance(points, range_sigma, angle_sigma):
    """3x3 covariance of each point in the sensor frame from range and bearing noise.

    range_sigma in m acts along the ray, angle_sigma in rad acts across the ray and grows
    with the range (Yuan et al., VoxelMap, arXiv 2109.07082, Section III-A).
    """
    r = np.linalg.norm(points, axis=1)
    d = points / r[:, None]
    along = d[:, :, None] * d[:, None, :]
    return range_sigma**2 * along + ((r * angle_sigma) ** 2)[:, None, None] * (np.eye(3) - along)


def plane_residual(R, t, p, normal, center):
    """z (N,) and H (N, 6): the derivative of z to a small change [dt, dtheta] of the pose."""
    pw = p @ R.T + t
    z = np.einsum("ni,ni->n", pw - center, normal)
    H = np.concatenate([normal, np.cross(p, normal @ R)], axis=1)
    return z, H


def plane_variance(R, t, p, cov_body, normal, center, plane_cov):
    """Variance of the plane residual from the plane uncertainty and the point uncertainty."""
    pw = p @ R.T + t
    jac = np.concatenate([pw - center, -normal], axis=1)
    n_body = normal @ R
    return (np.einsum("ni,nij,nj->n", jac, plane_cov, jac)
            + np.einsum("ni,nij,nj->n", n_body, cov_body, n_body))


def point_residual(R, t, p, target):
    """z (N,), H (N, 6) and the unit direction u (N, 3) of the point-to-point residual."""
    r = p @ R.T + t - target
    z = np.linalg.norm(r, axis=1)
    u = r / np.maximum(z, 1e-12)[:, None]
    H = np.concatenate([u, np.cross(p, u @ R)], axis=1)
    return z, H, u


def point_variance(R, cov_body, target_cov, u, voxels_accessed, points_evaluated, root, lambda_po,
                   use_disc=True):
    """R_comb = lambda_po * (R_norm + R_disc) of the point residual.

    R_norm  the point and target covariances along the residual direction u
    R_disc  N_vox_acc * d_root^2 / N_pt_eval: large when the search looked into many voxels
            and found few points, so that the nearest stored point is a poor match
    """
    u_body = u @ R
    norm = (np.einsum("ni,nij,nj->n", u_body, cov_body, u_body)
            + np.einsum("ni,nij,nj->n", u, target_cov, u))
    disc = voxels_accessed * root**2 / np.maximum(points_evaluated, 1)
    return lambda_po * (norm + (disc if use_disc else 0.0))


def condition_numbers(H):
    """lambda_max / lambda_min of the translation block and of the rotation block of H^T H."""
    out = []
    for block in (slice(0, 3), slice(3, 6)):
        lam = np.linalg.eigvalsh(H[:, block].T @ H[:, block])
        out.append(float(lam[-1] / max(lam[0], 1e-300)))
    return out
