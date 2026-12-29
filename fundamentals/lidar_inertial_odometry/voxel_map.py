"""The map: a table of cubes ("root voxels"), each a plane or a bag of points.

Each root voxel of side d_root keeps its first points, each with a 3x3 covariance. From
these points the voxel fits a plane. A flat voxel gives point-to-plane matches with a
known uncertainty of the plane. A query without a plane match takes the nearest stored
point (point-to-point). The table is a sorted array of packed 64-bit keys.

The search for a match is the voxel-pruned search of GenZ-LIO (arXiv 2603.16273v3,
Section V-B): look only into the neighbor voxels that the position of the query in its
own voxel makes possible, and skip a neighbor that is farther than the best point so far.
The plane uncertainty is that of VoxelMap (Yuan et al., arXiv 2109.07082, Section III-A).

A voxel that is not flat has finer voxels below it (class LayeredMap), as in the octree of
VoxelMap. Our simplification: two fixed levels, one table for each, not a tree of nodes.
"""

# Upstream pointers (cocel-postech/genz-lio at commit 51527d0, folder cpp/genz_lio/core/).
# They help the reader to find the same step there. They are not the origin of this code.
#   VoxelMap.hpp:155-295             plane fit and its covariance
#   VoxelPrunedSearch.cpp:342-390    candidate voxels
#   VoxelPrunedSearch.cpp:392-424    distance from the query to a neighbor voxel
#   VoxelPrunedSearch.cpp:426-588    search for one point; the skip test is at line 544

from dataclasses import dataclass

import numpy as np

from .voxelize import pack_keys

# The seven ways to step to a neighbor: three faces, three edges, one corner.
_STEPS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=bool)
_KEY_WEIGHTS = np.array([1 << 42, 1 << 21, 1], dtype=np.int64)
ALL_27 = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=np.int64)
FACES_7 = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.int64)


def fit_planes(points, covs, counts, planar_threshold, min_spread, views=None, min_incidence=0.05):
    """Fits one plane to each row of points. Vectorized over M voxels.

    points (M, K, 3), covs (M, K, 3, 3), counts (M,): only the first counts[m] points are valid.
    Returns is_plane, normal, center, plane_cov (6x6 of [normal, center]), radius, eigenvalues.

    The normal is the eigenvector u_0 of the smallest eigenvalue of the scatter matrix A.
    A change dp_i of point i changes the normal by
        dn = sum over m != 0 of  u_m * (p_i - q)^T (u_0 u_m^T + u_m u_0^T) dp_i / (N (lambda_0 - lambda_m))
    and the center by dp_i / N. The 6x6 covariance is the sum of J_i cov_i J_i^T over the points.

    views (M, K, 3) holds the unit direction from the sensor to each point at the time of its
    measurement. A set of points that the sensor saw from the side of the fitted plane is no
    surface: it is a piece of one scan line that bends around an edge. Such a set is no plane
    (our rule; mean |normal . view| must be above min_incidence).
    """
    M, K, _ = points.shape
    valid = (np.arange(K)[None, :] < counts[:, None]).astype(float)
    n = np.maximum(counts, 1).astype(float)
    center = (points * valid[..., None]).sum(axis=1) / n[:, None]
    d = (points - center[:, None, :]) * valid[..., None]
    scatter = np.einsum("mki,mkj->mij", d, d) / n[:, None, None]
    lam, U = np.linalg.eigh(scatter)                      # ascending eigenvalues
    u0 = U[:, :, 0]
    is_plane = (lam[:, 0] < planar_threshold) & (lam[:, 1] > min_spread) & (lam[:, 1] > 10.0 * lam[:, 0]) & (counts >= 5)
    if views is not None:
        incidence = (np.abs(np.einsum("mki,mi->mk", views, u0)) * valid).sum(axis=1) / n
        is_plane &= incidence > min_incidence
    J = np.zeros((M, K, 6, 3))
    d_u0 = np.einsum("mki,mi->mk", d, u0)
    for m in (1, 2):
        um = U[:, :, m]
        gap = lam[:, 0] - lam[:, m]
        gap = np.where(np.abs(gap) < 1e-12, -1e-12, gap)
        d_um = np.einsum("mki,mi->mk", d, um)
        row = (d_u0[..., None] * um[:, None, :] + d_um[..., None] * u0[:, None, :]) / (n * gap)[:, None, None]
        J[:, :, :3, :] += um[:, None, :, None] * row[:, :, None, :]
    J[:, :, 3:, :] = np.eye(3)[None, None] / n[:, None, None, None]
    J *= valid[:, :, None, None]
    plane_cov = np.einsum("mkia,mkab,mkjb->mij", J, covs, J, optimize=True)
    plane_cov[~is_plane] = 0.0
    return is_plane, u0, center, plane_cov, np.sqrt(np.maximum(lam[:, 2], 0.0)), lam


@dataclass
class Matches:
    """The result of one search for N query points."""

    plane: np.ndarray          # (N,) bool, the point has a plane match
    normal: np.ndarray         # (N, 3)
    center: np.ndarray         # (N, 3)
    plane_cov: np.ndarray      # (N, 6, 6)
    point: np.ndarray          # (N,) bool, the point has a point match
    target: np.ndarray         # (N, 3) the nearest stored point
    target_cov: np.ndarray     # (N, 3, 3)
    voxels_accessed: np.ndarray   # (N,) N_vox_acc of the point search
    points_evaluated: np.ndarray  # (N,) N_pt_eval of the point search


class VoxelMap:
    def __init__(self, root=0.5, max_points=32, planar_threshold=1.0e-3, min_spread=4.0e-3, spacing=None):
        self.root = root
        self.max_points = max_points
        self.planar_threshold = planar_threshold   # m^2, on the smallest eigenvalue (upstream Config.hpp:37)
        self.min_spread = min_spread               # m^2, on the middle eigenvalue: a line of points is no plane
        self.spacing = root / 10.0 if spacing is None else spacing   # m, see insert()
        cap = 4096
        self.size = 0
        self.keys = np.zeros(cap, dtype=np.int64)
        self.points = np.zeros((cap, max_points, 3))
        self.covs = np.zeros((cap, max_points, 3, 3), dtype=np.float32)
        self.views = np.zeros((cap, max_points, 3), dtype=np.float32)
        self.count = np.zeros(cap, dtype=np.int64)
        self.is_plane = np.zeros(cap, dtype=bool)
        self.normal = np.zeros((cap, 3))
        self.center = np.zeros((cap, 3))
        self.plane_cov = np.zeros((cap, 6, 6))
        self.radius = np.zeros(cap)
        self._sorted_keys = np.zeros(0, dtype=np.int64)
        self._sorted_index = np.zeros(0, dtype=np.int64)

    # ------------------------------------------------------------------ storage

    def _grow(self, need):
        cap = len(self.keys)
        if need <= cap:
            return
        new_cap = max(need, 2 * cap)
        for name in ("keys", "points", "covs", "views", "count", "is_plane", "normal", "center", "plane_cov", "radius"):
            old = getattr(self, name)
            new = np.zeros((new_cap,) + old.shape[1:], dtype=old.dtype)
            new[:cap] = old
            setattr(self, name, new)

    def lookup(self, keys):
        """Index of the voxel of each key, -1 when the map does not have the voxel."""
        if self.size == 0:
            return np.full(keys.shape, -1, dtype=np.int64)
        pos = np.minimum(np.searchsorted(self._sorted_keys, keys), self.size - 1)
        return np.where(self._sorted_keys[pos] == keys, self._sorted_index[pos], -1)

    def insert(self, points, covs, origin):
        """Adds world points with their covariances. origin is the sensor position, for the view directions.

        A full voxel does not change again. A point nearer than `spacing` to a point that an earlier
        call stored in its voxel is not stored: a sensor that stands still must not fill the map with copies.
        Points that come first get a place first. Sort the input so that the best points are first.
        """
        if len(points) == 0:
            return
        keys = pack_keys(np.floor(points / self.root))
        old = self.lookup(keys)
        seen = np.flatnonzero(old >= 0)
        if len(seen):
            diff = self.points[old[seen]] - points[seen, None, :]
            dist2 = np.einsum("nki,nki->nk", diff, diff)
            dist2[np.arange(self.max_points)[None, :] >= self.count[old[seen], None]] = np.inf
            fresh = np.ones(len(points), dtype=bool)
            fresh[seen] = dist2.min(axis=1) > self.spacing**2
            keys, points, covs = keys[fresh], points[fresh], covs[fresh]
            if len(points) == 0:
                return
        order = np.argsort(keys, kind="stable")
        keys, points, covs = keys[order], points[order], covs[order]
        views = points - origin
        views /= np.linalg.norm(views, axis=1, keepdims=True)
        unique, start, counts = np.unique(keys, return_index=True, return_counts=True)
        index = self.lookup(unique)
        new = index < 0
        n_new = int(new.sum())
        self._grow(self.size + n_new)
        index[new] = self.size + np.arange(n_new)
        self.keys[index[new]] = unique[new]
        self.size += n_new
        if n_new:
            sorter = np.argsort(self.keys[: self.size])
            self._sorted_keys, self._sorted_index = self.keys[: self.size][sorter], sorter
        group = np.repeat(np.arange(len(unique)), counts)
        rank = np.arange(len(keys)) - start[group]
        voxel = index[group]
        slot = self.count[voxel] + rank
        keep = slot < self.max_points
        self.points[voxel[keep], slot[keep]] = points[keep]
        self.covs[voxel[keep], slot[keep]] = covs[keep]
        self.views[voxel[keep], slot[keep]] = views[keep]
        before = self.count[index].copy()
        self.count[index] = np.minimum(before + counts, self.max_points)
        changed = index[(self.count[index] != before) & (self.count[index] >= 5)]
        for begin in range(0, len(changed), 2048):
            part = changed[begin: begin + 2048]
            fit = fit_planes(self.points[part], self.covs[part].astype(float), self.count[part],
                             self.planar_threshold, self.min_spread, self.views[part].astype(float))
            (self.is_plane[part], self.normal[part], self.center[part], self.plane_cov[part],
             self.radius[part]) = fit[:5]

    # ------------------------------------------------------------------ search

    def candidates(self, points):
        """The root voxel and up to seven neighbors of each query point.

        The position of the point in its voxel selects the neighbors. Each axis has three
        parts. In the middle part no neighbor on this axis can be near. In an outer part
        the neighbor on that side can be near. A point in the middle of the voxel has no
        neighbor, a point near one face has 1, near an edge 3, near a corner 7.

        Returns index (N, 8) with -1 for "no such candidate", and gap2 (N, 8), the squared
        distance from the point to the candidate voxel (0 for the root voxel).
        """
        scaled = points / self.root
        base = np.floor(scaled)
        frac = scaled - base
        side = (frac > 2.0 / 3.0).astype(np.int64) - (frac < 1.0 / 3.0).astype(np.int64)
        to_face = np.where(side > 0, 1.0 - frac, frac) * self.root
        key0 = pack_keys(base)
        N = len(points)
        index = np.full((N, 8), -1, dtype=np.int64)
        gap2 = np.zeros((N, 8))
        index[:, 0] = self.lookup(key0)
        for s, step in enumerate(_STEPS, start=1):
            possible = np.all(side[:, step] != 0, axis=1)
            shift = side * step
            found = self.lookup(key0 + shift @ _KEY_WEIGHTS)
            index[:, s] = np.where(possible, found, -1)
            gap2[:, s] = (to_face[:, step] ** 2).sum(axis=1)
        return index, gap2

    def fixed_candidates(self, points, shifts):
        """Candidates from a fixed list of voxel shifts (for the 27-voxel and 7-voxel searches)."""
        key0 = pack_keys(np.floor(points / self.root))
        index = np.stack([self.lookup(key0 + shift @ _KEY_WEIGHTS) for shift in shifts], axis=1)
        return index, np.zeros(index.shape)

    def nearest(self, points, index, gap2, tau_closest, prune=True):
        """The nearest stored point among the candidate voxels (paper, Algorithm 2).

        d_closest starts at tau_closest. A neighbor voxel is skipped when its distance to
        the query is not smaller than d_closest. Returns found, target index pair (voxel, slot),
        squared distance, voxels accessed and points evaluated for each query.
        """
        N = len(points)
        best2 = np.full(N, tau_closest**2)
        best_voxel = np.full(N, -1, dtype=np.int64)
        best_slot = np.zeros(N, dtype=np.int64)
        accessed = np.zeros(N, dtype=np.int64)
        evaluated = np.zeros(N, dtype=np.int64)
        slots = np.arange(self.max_points)
        for s in range(index.shape[1]):
            active = index[:, s] >= 0
            if prune and s > 0:
                active &= gap2[:, s] < best2
            rows = np.flatnonzero(active)
            if len(rows) == 0:
                continue
            voxel = index[rows, s]
            count = self.count[voxel]
            diff = self.points[voxel] - points[rows, None, :]
            dist2 = np.einsum("nki,nki->nk", diff, diff)
            dist2[slots[None, :] >= count[:, None]] = np.inf
            slot = np.argmin(dist2, axis=1)
            d2 = dist2[np.arange(len(rows)), slot]
            accessed[rows] += 1
            evaluated[rows] += count
            better = d2 < best2[rows]
            best2[rows[better]] = d2[better]
            best_voxel[rows[better]] = voxel[better]
            best_slot[rows[better]] = slot[better]
        return best_voxel >= 0, best_voxel, best_slot, best2, accessed, evaluated

    def plane_match(self, points, covs, sigma_num=3.0):
        """The best plane for each point among its candidate voxels, -1 when no plane is accepted.

        points (N, 3) world, covs (N, 3, 3) world. A plane is accepted when the point is inside
        sigma_num standard deviations of the plane and not farther than 3 radii from its center.
        Among the accepted planes the one with the highest probability density wins.
        """
        N = len(points)
        index, _ = self.candidates(points)
        best_score = np.zeros(N)
        best = np.full(N, -1, dtype=np.int64)
        for s in range(8):
            rows = np.flatnonzero(index[:, s] >= 0)
            rows = rows[self.is_plane[index[rows, s]]]
            if len(rows) == 0:
                continue
            voxel = index[rows, s]
            n, q = self.normal[voxel], self.center[voxel]
            diff = points[rows] - q
            dist = np.einsum("ni,ni->n", diff, n)
            jac = np.concatenate([diff, -n], axis=1)
            var = (np.einsum("ni,nij,nj->n", jac, self.plane_cov[voxel], jac)
                   + np.einsum("ni,nij,nj->n", n, covs[rows], n))
            tangent2 = np.einsum("ni,ni->n", diff, diff) - dist**2
            ok = (dist**2 < sigma_num**2 * var) & (tangent2 <= (3.0 * self.radius[voxel]) ** 2)
            score = np.where(ok, np.exp(-0.5 * dist**2 / var) / np.sqrt(var), 0.0)
            better = score > best_score[rows]
            best_score[rows[better]] = score[better]
            best[rows[better]] = voxel[better]
        return best


class LayeredMap:
    """Root voxels plus finer voxels where a root voxel is not flat.

    A voxel that holds a wall and a part of the floor is not flat, but its halves can be.
    Level 0 has the root size, each next level has half the side. A point goes to a finer
    level only when its voxel on the level above is not a plane. The plane search goes from
    coarse to fine. The point search uses level 0 only.
    """

    def __init__(self, root=0.5, levels=2, max_points=(32, 16), planar_threshold=1.0e-3):
        self.root = root
        self.levels = [VoxelMap(root / 2**k, max_points[k], planar_threshold, min_spread=4.0e-3 / 4**k)
                       for k in range(levels)]

    def insert(self, points, covs, origin):
        for level in self.levels:
            if len(points) == 0:
                return
            level.insert(points, covs, origin)
            voxel = level.lookup(pack_keys(np.floor(points / level.root)))
            flat = level.is_plane[np.maximum(voxel, 0)]
            points, covs = points[~flat], covs[~flat]

    def match(self, points, covs, sigma_num=3.0, tau_closest=0.5, use_points=True):
        """Plane match first, point match for the rest (paper, Section V-B)."""
        N = len(points)
        out = Matches(np.zeros(N, dtype=bool), np.zeros((N, 3)), np.zeros((N, 3)), np.zeros((N, 6, 6)),
                      np.zeros(N, dtype=bool), np.zeros((N, 3)), np.zeros((N, 3, 3)),
                      np.zeros(N, dtype=np.int64), np.zeros(N, dtype=np.int64))
        rest = np.arange(N)
        for level in self.levels:
            if len(rest) == 0:
                break
            best = level.plane_match(points[rest], covs[rest], sigma_num)
            hit = best >= 0
            rows, voxel = rest[hit], best[hit]
            out.plane[rows] = True
            out.normal[rows], out.center[rows], out.plane_cov[rows] = (level.normal[voxel], level.center[voxel],
                                                                       level.plane_cov[voxel])
            rest = rest[~hit]
        if use_points and len(rest):
            base = self.levels[0]
            index, gap2 = base.candidates(points[rest])
            found, voxel, slot, _, accessed, evaluated = base.nearest(points[rest], index, gap2, tau_closest)
            hit = rest[found]
            out.point[hit] = True
            out.target[hit] = base.points[voxel[found], slot[found]]
            out.target_cov[hit] = base.covs[voxel[found], slot[found]]
            out.voxels_accessed[rest] = accessed
            out.points_evaluated[rest] = evaluated
        return out
