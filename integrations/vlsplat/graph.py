"""Stage 2 of VLSplat: from codebook groups to scene-graph nodes (our own code, CPU, numpy and scipy).

Upstream: scene_graph_builder/build_scene_graph_nodes.py and graph_io.py at the pinned commit.

1. Eligibility: a codebook group becomes a node only if at least 100 Gaussians have cosine >= 0.9 to its row
   (_eligible_groups_by_high_sim_pct, lines 1330-1377; config GRAPH min_high_sim_count, codebook_cosine_threshold).
2. Spatial clean-up (paper Eq. 1): two Gaussians connect when their centers are closer than
   alpha (sigma_i + sigma_j), where sigma is the standard deviation of each Gaussian along the line between the
   centers. Candidates are the k = 4 nearest centers (lines 127-331). Connected components then give pieces;
   the largest pieces that hold 90 % of the Gaussians form the object, and their axis-aligned box is bbox_tight
   (lines 449-631).
3. Class: each view where the group renders >= 1000 pixels inside a 10 % image margin casts one vote: the mask label
   with the most of those pixels. The label with the most view votes wins (lines 965-1125).
4. Edges: target nodes connect when their boxes, grown by 10 % per side, overlap by >= 1e-4 (cubic meters in a
   metric scene). graph_io.py lines 1-7 say that the edges are "written for inspection only" and "never read back".
"""
from __future__ import annotations

import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ALPHA_MIN, ALPHA_MAX = 0.32, 2.05  # build_scene_graph_nodes.py lines 43-44


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Rotation matrices of (N, 4) quaternions (w, x, y, z); they need not be unit length."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def covariance(scale: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """Sigma = R diag(s)^2 R^T, the covariance of a 3D Gaussian (3DGS, Kerbl et al. 2023, Eq. 6)."""
    r = quat_to_rotmat(quat)
    s = np.asarray(scale, dtype=np.float64)
    return np.einsum("nij,nj,nkj->nik", r, s * s, r)


def alpha_from_tolerance(u: float) -> float:
    """Overlap tolerance u in [0, 1] to the gap scale alpha (lines 167-176). u = 0.5 gives 1.185."""
    return ALPHA_MIN + float(np.clip(u, 0.0, 1.0)) * (ALPHA_MAX - ALPHA_MIN)


def directional_sigma(cov: np.ndarray, d_hat: np.ndarray) -> np.ndarray:
    """Standard deviation of each Gaussian along a unit direction: sqrt(d^T Sigma d)."""
    return np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", d_hat, cov, d_hat), 0.0))


def anisotropic_edges(mu: np.ndarray, cov: np.ndarray, k: int = 4, tolerance: float = 0.5,
                      eps: float = 1e-6) -> np.ndarray:
    """Edges (i < j) of the hard anisotropic test among the k nearest centers (paper Eq. 1).

    keep (i, j) if ||mu_j - mu_i|| <= alpha (sigma_i + sigma_j); coincident centers always connect.
    Upstream adds eps^2 under the square root of each sigma (line 233); we do the same.
    """
    n = len(mu)
    if n < 2:
        return np.zeros((0, 2), dtype=np.int64)
    _, nn = cKDTree(mu).query(mu, k=min(k, n - 1) + 1)
    pairs = np.stack([np.repeat(np.arange(n), nn.shape[1] - 1), nn[:, 1:].reshape(-1)], 1)
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    d = mu[pairs[:, 1]] - mu[pairs[:, 0]]
    dist = np.linalg.norm(d, axis=1)
    d_hat = d / (dist[:, None] + eps)
    si = np.sqrt(directional_sigma(cov[pairs[:, 0]], d_hat) ** 2 + eps ** 2)
    sj = np.sqrt(directional_sigma(cov[pairs[:, 1]], d_hat) ** 2 + eps ** 2)
    keep = (dist < eps) | (dist - alpha_from_tolerance(tolerance) * (si + sj) <= 0.0)
    return pairs[keep]


def components(n: int, edges: np.ndarray) -> np.ndarray:
    """Connected-component label of each of n nodes."""
    if len(edges) == 0:
        return np.arange(n)
    a = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    return connected_components(a, directed=False)[1]


def mass_selection(labels: np.ndarray, fraction: float = 0.9) -> set[int]:
    """Largest components first (ties: smaller label) until they hold ceil(fraction * N) points (lines 449-477)."""
    ids, counts = np.unique(labels, return_counts=True)
    order = sorted(zip(ids.tolist(), counts.tolist()), key=lambda t: (-t[1], t[0]))
    target = max(1, math.ceil(fraction * len(labels)))
    chosen, total = set(), 0
    for lab, c in order:
        chosen.add(lab)
        total += c
        if total >= target:
            break
    return chosen


def aabb(xyz: np.ndarray) -> np.ndarray:
    """(2, 3) box: row 0 = min corner, row 1 = max corner."""
    return np.stack([xyz.min(axis=0), xyz.max(axis=0)])


def roi_box(mu: np.ndarray, cov: np.ndarray, k: int = 4, tolerance: float = 0.5, fraction: float = 0.9):
    """bbox_tight of one node and the keep mask (lines 535-631 with margin 0, no group restriction).

    The box of the selected components is computed first; then every Gaussian inside that box is kept, and
    bbox_tight is the box of the kept Gaussians.
    """
    labels = components(len(mu), anisotropic_edges(mu, cov, k, tolerance))
    sel = np.isin(labels, list(mass_selection(labels, fraction)))
    box = aabb(mu[sel])
    keep = np.all((mu >= box[0]) & (mu <= box[1]), axis=1)
    return aabb(mu[keep]), keep, labels


def expand_box(box: np.ndarray, fraction: float = 0.1) -> np.ndarray:
    """Grow a box by `fraction` of its own extent on every side (graph_io.expand_bbox)."""
    ext = box[1] - box[0]
    return np.stack([box[0] - fraction * ext, box[1] + fraction * ext])


def overlap_volume(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.prod(np.maximum(0.0, np.minimum(a[1], b[1]) - np.maximum(a[0], b[0]))))


def target_edges(boxes: dict[int, np.ndarray], margin: float = 0.1, min_overlap: float = 1e-4):
    """Undirected edges between target nodes whose expanded boxes overlap by >= min_overlap (graph_io 46-61)."""
    ids = sorted(boxes)
    out = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if overlap_volume(expand_box(boxes[a], margin), expand_box(boxes[b], margin)) >= min_overlap:
                out.append((a, b))
    return out


def eligible_groups(groups: np.ndarray, cos: np.ndarray, tau_cb: float = 0.9, min_count: int = 100) -> list[int]:
    """Groups with >= min_count members whose cosine to the group's codebook row is >= tau_cb."""
    ids, counts = np.unique(groups[cos >= tau_cb], return_counts=True)
    return sorted(int(g) for g, c in zip(ids, counts) if c >= min_count)


# ------------------------------------------------------------------------------------------------ class votes
def _vote_key(item):
    """Upstream tie rule (lines 1082-1085, 1113-1116): more pixels or votes, then not 'none', then not 'sam2', then
    the larger label string."""
    label, value = item
    return (int(value), label != "none", label != "sam2", label)


def view_winner(mask_labels: np.ndarray, group_pixels: np.ndarray) -> str:
    """The label of one view: the mask label that covers most of the group's pixels ('none' = no mask)."""
    labs, counts = np.unique(mask_labels[group_pixels], return_counts=True)
    return max(zip(labs.tolist(), counts.tolist()), key=_vote_key)[0]


def vote_class(view_labels: list[np.ndarray], view_groups: list[np.ndarray], group: int,
               min_render_pixels: int = 1000, margin: float = 0.1) -> tuple[str, dict]:
    """Class of one group from per-view label images (strings, 'none' where no mask) and rendered group ids.

    A view votes only when the group covers >= min_render_pixels pixels inside the margin rectangle.
    """
    votes: dict[str, int] = {}
    for lab, grp in zip(view_labels, view_groups):
        h, w = grp.shape
        yy, xx = np.mgrid[0:h, 0:w]
        rect = (xx > w * margin) & (xx < w * (1 - margin)) & (yy > h * margin) & (yy < h * (1 - margin))
        px = (grp == group) & rect
        if px.sum() < min_render_pixels:
            continue
        win = view_winner(lab, px)
        votes[win] = votes.get(win, 0) + 1
    if not votes:
        return "none", votes
    return max(votes.items(), key=_vote_key)[0], votes
