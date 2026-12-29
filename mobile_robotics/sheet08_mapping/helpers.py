"""Sheet 08, mapping with known poses: code that is not a task (ours).

Constants of the sheet, the grid geometry of the 2D extension, a 2D world with a laser simulator, map scores, plots.
exercise.py and solution.py load this module with course.sibling(__file__, "helpers") and re-export GridGeometry.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------- constants of the sheet (sheet08.pdf p1)
#: Ex 1: four cells c0..c3, readings z_t0..z_t2 (cell index of the beam end), beliefs after z_t3.
COUNTING_CELLS = 4
COUNTING_FIRST_READINGS = (1, 2, 3)
COUNTING_BELIEFS = np.array([0.0, 1.0 / 4.0, 2.0 / 3.0, 1.0])
#: Ex 2: cell coordinates 0 to 200 cm (both ends) in steps of 10 cm; the ten readings [cm]; the model; the prior.
CELLS_CM = np.arange(0.0, 201.0, 10.0)
READINGS_CM = np.array([101.0, 82.0, 91.0, 112.0, 99.0, 151.0, 96.0, 85.0, 99.0, 105.0])
P_FREE, P_OCC, BEHIND_CM, PRIOR = 0.3, 0.6, 20.0, 0.5
#: Ex 4 (ours, 2D): inverse sensor model of a laser beam (deck 12 p44 shape). Log odds -0.41 and +0.85.
P_FREE_2D, P_OCC_2D = 0.4, 0.7


# ---------------------------------------------------------------- grid geometry (2D extension)
@dataclass(frozen=True)
class GridGeometry:
    """A square-cell grid in the plane. Cell (row, col) covers
    x in [x0 + col * res, x0 + (col + 1) * res) and y in [y0 + row * res, y0 + (row + 1) * res).

    origin: world (x0, y0) of the outer corner of cell (0, 0). resolution: cell edge [m]. shape: (rows, cols).
    The row index grows with y and the column index with x, so array[row, col] plots with origin="lower".
    Many maps can share one geometry: a map is just a float array of this shape (one per particle in lecture 15).
    """

    origin: tuple[float, float]
    resolution: float
    shape: tuple[int, int]

    @classmethod
    def from_bounds(cls, x_min: float, x_max: float, y_min: float, y_max: float, resolution: float) -> "GridGeometry":
        cols = int(round((x_max - x_min) / resolution))
        rows = int(round((y_max - y_min) / resolution))
        return cls((float(x_min), float(y_min)), float(resolution), (rows, cols))

    def world_to_cell(self, xy) -> np.ndarray:
        """(..., 2) world points (x, y) -> (..., 2) integer cells (row, col). Points outside give cells outside."""
        xy = np.asarray(xy, dtype=float)
        col = np.floor((xy[..., 0] - self.origin[0]) / self.resolution).astype(int)
        row = np.floor((xy[..., 1] - self.origin[1]) / self.resolution).astype(int)
        return np.stack([row, col], axis=-1)

    def cell_centers(self, cells) -> np.ndarray:
        """(..., 2) cells (row, col) -> (..., 2) world centers (x, y)."""
        cells = np.asarray(cells)
        return np.stack([self.origin[0] + (cells[..., 1] + 0.5) * self.resolution,
                         self.origin[1] + (cells[..., 0] + 0.5) * self.resolution], axis=-1)

    def inside(self, cells) -> np.ndarray:
        cells = np.asarray(cells)
        return (cells[..., 0] >= 0) & (cells[..., 0] < self.shape[0]) & (cells[..., 1] >= 0) & (cells[..., 1] < self.shape[1])

    def extent(self) -> tuple[float, float, float, float]:
        """(x_min, x_max, y_min, y_max) for matplotlib imshow."""
        x0, y0 = self.origin
        return x0, x0 + self.shape[1] * self.resolution, y0, y0 + self.shape[0] * self.resolution


def empty_logodds(geometry: GridGeometry, prior: float = PRIOR) -> np.ndarray:
    """A new map: every cell holds the log odds of the prior (0 for p = 0.5)."""
    return np.full(geometry.shape, np.log(prior / (1.0 - prior)))


def unique_cells(cells) -> np.ndarray:
    """Rows of an (n, 2) integer cell array without repeats, sorted. Always shape (m, 2)."""
    cells = np.asarray(cells, dtype=int).reshape(-1, 2)
    return np.unique(cells, axis=0) if len(cells) else cells


# ---------------------------------------------------------------- a 2D world with a laser (ours)
#: A 6 m x 5 m room and two boxes, as wall segments (x1, y1, x2, y2).
ROOM = (0.0, 6.0, 0.0, 5.0)
BOXES = ((1.6, 2.4, 1.8, 2.6), (3.8, 4.6, 2.8, 3.4))      # (x_min, x_max, y_min, y_max)
LASER_MAX_RANGE = 3.5          # m, as the TurtleBot3 laser of isaac-sim/lime_lab/constants.py:85
LASER_BEAMS = 360


def room_segments(room=ROOM, boxes=BOXES) -> np.ndarray:
    """Walls of the room and the outlines of the boxes as segments, shape (S, 4)."""
    segs = []
    for x0, x1, y0, y1 in (room, *boxes):
        segs += [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]
    return np.array(segs, dtype=float)


def simulate_scan(pose, segments: np.ndarray, angles: np.ndarray, max_range: float = LASER_MAX_RANGE,
                  noise_std: float = 0.01, rng: np.random.Generator | None = None) -> np.ndarray:
    """Ranges of a laser at `pose` (x, y, theta): the nearest segment along each beam, plus Gaussian noise.

    A beam that hits nothing closer than max_range returns max_range (a max-range reading).
    """
    x, y, th = (float(v) for v in pose)
    a = th + np.asarray(angles, dtype=float)
    d = np.stack([np.cos(a), np.sin(a)], axis=1)                        # (K, 2) beam directions
    p, q = segments[:, :2], segments[:, 2:] - segments[:, :2]          # segment start and direction (S, 2)
    w = p - np.array([x, y])                                            # (S, 2)
    den = d[:, None, 0] * q[None, :, 1] - d[:, None, 1] * q[None, :, 0]  # cross(d, q), (K, S)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[None, :, 0] * q[None, :, 1] - w[None, :, 1] * q[None, :, 0]) / den   # distance along the beam
        s = (w[None, :, 0] * d[:, None, 1] - w[None, :, 1] * d[:, None, 0]) / den   # position on the segment
    ok = (np.abs(den) > 1e-12) & (t > 1e-9) & (s >= 0.0) & (s <= 1.0)
    r = np.where(ok, t, np.inf).min(axis=1)
    if rng is not None and noise_std > 0:
        r = r + rng.normal(0.0, noise_std, size=r.shape)
    return np.where(r < max_range, r, max_range)


def loop_poses(n: int = 80, room=ROOM, margin: float = 1.0) -> np.ndarray:
    """n poses on a rectangle `margin` inside the room walls, heading along the path."""
    x0, x1, y0, y1 = room[0] + margin, room[1] - margin, room[2] + margin, room[3] - margin
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])
    seg = np.diff(corners, axis=0)
    length = np.hypot(seg[:, 0], seg[:, 1])
    s = np.linspace(0.0, length.sum(), n, endpoint=False)
    k = np.searchsorted(np.cumsum(length), s, side="right")
    frac = (s - np.concatenate([[0.0], np.cumsum(length)])[k]) / length[k]
    xy = corners[k] + frac[:, None] * seg[k]
    return np.column_stack([xy, np.arctan2(seg[k, 1], seg[k, 0])])


def truth_occupancy(geometry: GridGeometry, segments: np.ndarray) -> np.ndarray:
    """True occupied cells: every cell that a wall segment passes through (dense samples along each segment)."""
    occ = np.zeros(geometry.shape, dtype=bool)
    for x1, y1, x2, y2 in segments:
        n = int(np.ceil(np.hypot(x2 - x1, y2 - y1) / (0.25 * geometry.resolution))) + 1
        t = np.linspace(0.0, 1.0, n)
        cells = geometry.world_to_cell(np.column_stack([x1 + t * (x2 - x1), y1 + t * (y2 - y1)]))
        cells = cells[geometry.inside(cells)]
        occ[cells[:, 0], cells[:, 1]] = True
    return occ


def dilate(mask: np.ndarray, cells: int = 1) -> np.ndarray:
    """Grow a boolean mask by `cells` cells (8-neighbourhood), without wrap-around at the border."""
    out = mask.copy()
    rows, cols = mask.shape
    for dr in range(-cells, cells + 1):
        for dc in range(-cells, cells + 1):
            src = mask[max(0, -dr):rows - max(0, dr), max(0, -dc):cols - max(0, dc)]
            out[max(0, dr):rows - max(0, -dr), max(0, dc):cols - max(0, -dc)] |= src
    return out


def map_scores(logodds: np.ndarray, truth_occ: np.ndarray, occ_threshold: float = 0.0, free_threshold: float = 0.0) -> dict:
    """Scores of a map against the truth, with a tolerance of one cell (ours).

    occupied precision: share of map-occupied cells (l > occ_threshold) within one cell of a true wall.
    wall recall: share of the visible true wall cells (next to a map-free cell) with a map-occupied cell within one cell.
    free error: share of map-free cells (l < free_threshold) that are true wall cells.
    """
    occ, free = logodds > occ_threshold, logodds < free_threshold
    visible_wall = truth_occ & dilate(free, 1)
    return {
        "occupied_cells": int(occ.sum()), "free_cells": int(free.sum()), "unknown_cells": int((~occ & ~free).sum()),
        "occupied_precision": float(dilate(truth_occ, 1)[occ].mean()) if occ.any() else float("nan"),
        "wall_recall": float(dilate(occ, 1)[visible_wall].mean()) if visible_wall.any() else float("nan"),
        "free_error": float(truth_occ[free].mean()) if free.any() else float("nan"),
    }


# ---------------------------------------------------------------- plots
def plot_1d(path, cells, curves: dict, readings, title: str = "") -> None:
    """Occupancy probability per cell for each curve (label -> probabilities), with the readings as ticks."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from fundamentals.landmark_slam.plots import BLUE, ORANGE, TEXT2

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for (label, p), c, ls in zip(curves.items(), (BLUE, ORANGE), ("-", "--")):
        ax.plot(cells, p, color=c, ls=ls, marker="o", ms=3.5, lw=1.6, label=label)
    for z in readings:
        ax.axvline(z, color=TEXT2, lw=0.6, alpha=0.5)
    ax.axhline(0.5, color=TEXT2, lw=0.8, ls=":")
    ax.set_xlabel("cell coordinate [cm] (grey lines: the 10 readings)")
    ax.set_ylabel("p(occupied)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_2d(path, geometry: GridGeometry, panels: list, segments: np.ndarray, poses: np.ndarray) -> None:
    """One panel per (title, probability map). Walls in black, robot path in blue."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from fundamentals.landmark_slam.plots import BLUE

    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.2), squeeze=False)
    for ax, (title, prob) in zip(axes[0], panels):
        im = ax.imshow(prob, origin="lower", extent=geometry.extent(), cmap="gray_r", vmin=0.0, vmax=1.0)
        for x1, y1, x2, y2 in segments:
            ax.plot([x1, x2], [y1, y2], color="#d62728", lw=0.6, alpha=0.7)
        ax.plot(poses[:, 0], poses[:, 1], color=BLUE, lw=1.0)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_aspect("equal")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="p(occupied)")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
