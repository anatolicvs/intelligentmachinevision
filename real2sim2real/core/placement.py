"""Correct the pose of an object mesh in a scanned scene: which way round, how it rests, how much it floats.

A generated or fitted mesh often has the right shape and a slightly wrong pose. Three steps repair it:

1. choose_twin: render the mesh in the poses a symmetric object is confused by (half turns, quarter turns) and
   keep the pose whose silhouette, colour and depth fit the photos best.
2. refine: a pattern search on the same cost, capped so that it cannot leave the chosen pose.
3. rest_on_plane: decide if the object belongs on the plane, turn its support face flat, drop it to contact.

The ideas and the default numbers come from PointsCoder/OpenReal2Sim (MIT, commit d96616c,
openreal2sim/steps/reconstruction/steps/pose_candidate_search.py). The code here is our own: NumPy, SciPy and
trimesh, no GPU, no OpenGL. With per_channel=True and support="box" its results agree with the upstream functions.

Units are metres and degrees. Every transform is a 4 x 4 rigid motion that acts on the vertices it was given.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import rotation_angle_deg, rotation_between


# -- rigid motions -----------------------------------------------------------------------------
def turn(axis, degrees: float) -> np.ndarray:
    """Rotation matrix about an axis (Rodrigues)."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    t = np.radians(degrees)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def about(R: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """4 x 4 motion that turns with R and leaves `centre` where it is."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = centre - R @ centre
    return T


def shift(v) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = v
    return T


def move(T: np.ndarray, V: np.ndarray) -> np.ndarray:
    return V @ T[:3, :3].T + T[:3, 3]


# -- a small rasterizer ------------------------------------------------------------------------
def rasterize(V: np.ndarray, F: np.ndarray, C: np.ndarray, K: np.ndarray, width: int, height: int,
              near: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Albedo (h, w, 3) and depth (h, w) of a mesh in the OpenCV camera frame; depth 0 is background.

    C holds one colour per face, 0 to 255. There is no light: a photo is compared with the plain surface colour.
    A face with a vertex behind the near plane is left out.
    """
    z = V[:, 2]
    safe = np.where(z > near, z, 1.0)
    X = (K[0, 0] * V[:, 0] / safe + K[0, 2])[F]
    Y = (K[1, 1] * V[:, 1] / safe + K[1, 2])[F]
    Z = z[F]
    x0, x1 = np.maximum(np.ceil(X.min(1)), 0), np.minimum(np.floor(X.max(1)), width - 1)
    y0, y1 = np.maximum(np.ceil(Y.min(1)), 0), np.minimum(np.floor(Y.max(1)), height - 1)
    area = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])
    keep = np.flatnonzero((Z.min(1) > near) & (x0 <= x1) & (y0 <= y1) & (np.abs(area) > 1e-12))
    depth, colour = np.zeros((height, width)), np.zeros((height, width, 3))
    if len(keep) == 0:
        return colour, depth
    # One row for each pixel in the bounding rectangle of each face.
    nx, ny = (x1 - x0 + 1)[keep].astype(int), (y1 - y0 + 1)[keep].astype(int)
    n = nx * ny
    f = np.repeat(keep, n)
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    wide = np.repeat(nx, n)
    px, py = x0[f] + k % wide, y0[f] + k // wide
    dx, dy = px - X[f, 0], py - Y[f, 0]
    w1 = (dx * (Y[f, 2] - Y[f, 0]) - (X[f, 2] - X[f, 0]) * dy) / area[f]
    w2 = ((X[f, 1] - X[f, 0]) * dy - dx * (Y[f, 1] - Y[f, 0])) / area[f]
    w0 = 1.0 - w1 - w2
    hit = np.flatnonzero((w0 >= 0) & (w1 >= 0) & (w2 >= 0))
    f = f[hit]
    zi = 1.0 / (w0[hit] / Z[f, 0] + w1[hit] / Z[f, 1] + w2[hit] / Z[f, 2])  # 1/z is linear on the image
    pixel = (py[hit] * width + px[hit]).astype(int)
    order = np.argsort(-zi, kind="stable")  # far to near: the nearest face writes last
    depth.reshape(-1)[pixel[order]] = zi[order]
    colour.reshape(-1, 3)[pixel[order]] = C[f[order]]
    return colour, depth


def box_centre(V: np.ndarray) -> np.ndarray:
    """Centre of the oriented bounding box: the point a symmetric outline turns about."""
    import trimesh
    return np.linalg.inv(trimesh.bounds.oriented_bounds(V)[0])[:3, 3]


# -- the cost of one pose ----------------------------------------------------------------------
@dataclass
class View:
    """One photo of the object: colour (h, w, 3), depth in metres, object mask, K, T_camera_from_world."""

    rgb: np.ndarray
    depth: np.ndarray
    mask: np.ndarray
    K: np.ndarray
    T_cw: np.ndarray

    def crop(self, pad: int = 24, max_side: int = 96) -> "View":
        """The part of the photo around the mask, every n-th pixel so that no side is longer than max_side.

        A pose far outside pays through the clipped silhouette."""
        ys, xs = np.nonzero(self.mask)
        h, w = self.mask.shape
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, w)
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, h)
        K = self.K.copy()
        K[0, 2] -= x0
        K[1, 2] -= y0
        n = int(np.ceil(max(x1 - x0, y1 - y0) / max_side))
        K[:2] /= n
        s = np.s_[y0:y1:n, x0:x1:n]
        return View(self.rgb[s], self.depth[s], self.mask[s], K, self.T_cw)


WEIGHTS = {"silhouette": 1.0, "colour": 1.0, "depth": 1.0}


def score_render(colour, depth, view: View, depth_scale: float, weights: dict | None = None,
                 per_channel: bool = False) -> tuple[float, dict]:
    """Cost of one render against one photo, lower is better. Each term lies between 0 and 1.

    silhouette: 1 - IoU of the two outlines. colour: (1 - correlation) / 2, blind to brightness and contrast.
    One mean and one spread for all three channels keep the hue. per_channel=True is the upstream form: it removes
    the mean of each channel, so a face of one colour looks like any other face of one colour.
    depth: median depth error over depth_scale (a quarter of the object diagonal by default).
    """
    weights = weights or WEIGHTS
    drawn = depth > 1e-6
    both = drawn & view.mask
    union = np.count_nonzero(drawn | view.mask)
    terms = {"silhouette": 1.0 - (np.count_nonzero(both) / union if union else 0.0), "colour": 1.0, "depth": 1.0}
    if np.count_nonzero(both) >= 25:  # fewer pixels say nothing: keep the worst colour and depth
        def unit(x):
            x = x.reshape(-1, 3 if per_channel else 1).astype(float)
            return (x - x.mean(0)) / np.maximum(x.std(0), 1e-6)
        r = float(np.mean(unit(colour[both]) * unit(view.rgb[both])))
        terms["colour"] = float(np.clip(0.5 * (1.0 - r), 0.0, 1.0))
        err = np.median(np.abs(depth[both] - view.depth[both]))
        terms["depth"] = float(np.clip(err / max(depth_scale, 1e-6), 0.0, 1.0))
    return sum(weights[k] * v for k, v in terms.items()), terms


@dataclass
class Scorer:
    """Mean cost of a world-frame mesh over several photos."""

    V: np.ndarray
    F: np.ndarray
    C: np.ndarray
    views: list[View]
    weights: dict = field(default_factory=lambda: dict(WEIGHTS))
    depth_scale_fraction: float = 0.25
    per_channel: bool = False
    pivot: str = "box"  # "vertices": the vertex mean, the upstream choice; it moves with the triangle density

    def __post_init__(self):
        self.diagonal = float(np.linalg.norm(np.ptp(self.V, axis=0)))
        self.centre = self.V.mean(axis=0) if self.pivot == "vertices" else box_centre(self.V)
        self.views = [v.crop() for v in self.views]
        self.calls = 0

    def __call__(self, T: np.ndarray = np.eye(4)) -> float:
        self.calls += 1
        W, total = move(T, self.V), 0.0
        for v in self.views:
            h, w = v.mask.shape
            colour, depth = rasterize(move(v.T_cw, W), self.F, self.C, v.K, w, h)
            total += score_render(colour, depth, v, self.depth_scale_fraction * self.diagonal, self.weights,
                                  self.per_channel)[0]
        return total / len(self.views)


def still_frames(masks: np.ndarray, count: int = 5, min_iou: float = 0.8) -> list[int]:
    """Frames of a fixed camera in which the object has not moved: its mask still overlaps the first mask.

    masks: (n, h, w) bool. The run stops at the first frame below min_iou; `count` frames spread over it.
    """
    ref, last = masks[0], 0
    for i in range(1, len(masks)):
        union = np.count_nonzero(ref | masks[i])
        if union == 0 or np.count_nonzero(ref & masks[i]) / union < min_iou:
            break
        last = i
    return sorted({int(round(x)) for x in np.linspace(0, last, count)})


# -- which way round ---------------------------------------------------------------------------
def twin_rotations(V: np.ndarray, up: np.ndarray, square_ratio: float = 0.8) -> list[tuple[str, np.ndarray]]:
    """The seed and the turns that a symmetric object is confused by.

    Half turn about up, half turn about each horizontal box axis; quarter turns when the footprint is nearly
    square. The seed comes first, so a tie keeps it.
    """
    import trimesh
    to_box, extents = trimesh.bounds.oriented_bounds(V)
    axes = to_box[:3, :3]  # rows: box axes in the frame of V
    k = int(np.argmax(np.abs(axes @ up)))
    flat = [i for i in range(3) if i != k]
    a = axes[flat[0]] - (axes[flat[0]] @ up) * up
    a = a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-9 else np.array([1.0, 0, 0])
    spans = extents[flat]
    half, flip = turn(up, 180), turn(a, 180)
    out = [("seed", np.eye(3)), ("yaw180", half), ("flip_a", flip), ("flip_b", flip @ half)]
    if spans.min() / max(spans.max(), 1e-9) >= square_ratio:
        for name, deg in (("yaw90", 90), ("yaw270", -90)):
            out += [(name, turn(up, deg)), (f"flip_a_{name}", flip @ turn(up, deg))]
    return out


def choose_twin(scorer: Scorer, up: np.ndarray, finalists: int = 3) -> tuple[str, np.ndarray, dict]:
    """Name and motion of the cheapest twin, and the cost of each one as it stands.

    A small start error can cost more than a wrong twin. So the best `finalists` get a coarse refinement before
    the last comparison. finalists=1 is the upstream order: choose first, refine later.
    """
    motions = {name: about(R, scorer.centre) for name, R in twin_rotations(scorer.V, up)}
    costs = {name: scorer(T) for name, T in motions.items()}
    top = sorted(costs, key=costs.get)[:finalists]  # sorted() is stable: a tie keeps the seed
    if len(top) == 1:
        return top[0], motions[top[0]], costs
    tried = {name: refine(scorer, motions[name], levels=1) for name in top}
    name = min(top, key=lambda k: tried[k][1])
    return name, tried[name][0], costs


def refine(scorer: Scorer, start: np.ndarray, levels: int = 3, max_deg: float = 45.0,
           max_fraction: float = 0.5, step_deg: float = 8.0, step_fraction: float = 0.05) -> tuple[np.ndarray, float]:
    """Pattern search on three turns and three shifts, halving the step `levels` times.

    The caps count from `start`: a refinement that turns the object further than max_deg is a new guess, not a
    refinement.
    """
    c = move(start, scorer.centre[None])[0]
    best, cost = np.eye(4), scorer(start)
    for _ in range(levels):
        moves = [about(turn(a, s * step_deg), c) for a in np.eye(3) for s in (1, -1)]
        moves += [shift(s * step_fraction * scorer.diagonal * a) for a in np.eye(3) for s in (1, -1)]
        improved = True
        while improved:
            improved = False
            for m in moves:
                trial = m @ best
                moved = np.linalg.norm(move(trial, c[None])[0] - c)
                if rotation_angle_deg(trial[:3, :3]) > max_deg or moved > max_fraction * scorer.diagonal:
                    continue
                q = scorer(trial @ start)
                if q < cost - 1e-6:
                    best, cost, improved = trial, q, True
        step_deg, step_fraction = step_deg / 2, step_fraction / 2
    return best @ start, cost


# -- how it rests ------------------------------------------------------------------------------
def support_normal_box(V: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Outward normal of the oriented-box face that looks down most (the upstream rule)."""
    import trimesh
    axes = trimesh.bounds.oriented_bounds(V)[0][:3, :3]
    return min((s * a for a in axes for s in (1.0, -1.0)), key=lambda n: float(n @ up))


def support_normal_hull(V: np.ndarray, up: np.ndarray, group_deg: float = 4.0,
                        min_share: float = 0.03) -> np.ndarray | None:
    """Outward normal of the convex-hull face the object can stand on that looks down most.

    A face counts when faces within group_deg of it hold min_share of the hull area, and when the centre of mass
    lies above it (the object does not tip over). None: no such face lies within 60 degrees of down.
    """
    import trimesh
    from scipy.spatial import ConvexHull, QhullError
    hull = trimesh.convex.convex_hull(V)
    N, A = hull.face_normals, hull.area_faces
    com = hull.center_mass
    near = np.cos(np.radians(group_deg))
    order = np.argsort(N @ up)  # most downward first
    for i in order:
        if N[i] @ up > -0.5:  # more than 60 degrees from down
            return None
        group = N @ N[i] > near
        if A[group].sum() < min_share * A.sum():
            continue
        n = (N[group] * A[group, None]).sum(0)
        n /= np.linalg.norm(n)
        a = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        a /= np.linalg.norm(a)
        B = np.stack([a, np.cross(n, a)], 1)
        P = hull.vertices[np.unique(hull.faces[group])] @ B
        try:
            eq = ConvexHull(P).equations
        except QhullError:
            continue
        if np.all(eq[:, :2] @ (com @ B) + eq[:, 2] < 0):
            return n
    return None


def rest_on_plane(V: np.ndarray, height: float, up: np.ndarray = np.array([0.0, 0.0, 1.0]), *,
                  max_turn_deg: float = 45.0, max_gap_fraction: float = 0.2, max_gap_m: float = 0.0,
                  clearance: float = 0.0, support: str = "hull") -> tuple[np.ndarray, dict]:
    """Motion that puts an object flat on the plane up . x = height, and a report.

    The gap decides first. An object that starts more than max_gap_fraction of its height above the plane stands
    on something else, and it stays. The test comes before the turn, because a turn changes the lowest point.
    An object below the plane is always lifted: nothing rests inside a table. max_gap_m allows a larger gap in
    metres, for a caller that knows that nothing else lies under the object.
    """
    along = V @ up
    gap, tall = float(along.min() - height), float(np.ptp(along))
    rep = {"gap_m": gap, "height_m": tall, "turn_deg": 0.0, "face_angle_deg": None, "action": "left"}
    if gap > max(max_gap_fraction * tall, max_gap_m):
        return np.eye(4), rep
    n = support_normal_hull(V, up) if support == "hull" else None
    if n is None:
        n = support_normal_box(V, up)
    angle = float(np.degrees(np.arccos(np.clip(-(n @ up), -1, 1))))
    rep["face_angle_deg"] = angle
    T = np.eye(4)
    if angle <= max_turn_deg:
        T = about(rotation_between(n, -up), V.mean(axis=0))
        rep["turn_deg"] = angle
    T = shift((height + clearance - (move(T, V) @ up).min()) * up) @ T
    rep["action"] = "rested" if angle <= max_turn_deg else "dropped"
    return T, rep
