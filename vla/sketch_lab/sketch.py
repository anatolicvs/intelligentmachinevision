"""A sketch between language and action: grid tokens, strokes, a Bezier curve, waypoints, an action chunk.

After SketchVLM (Collins et al., arXiv 2604.22875). There, a vision-language model writes strokes as
grid tokens such as 'x12y7', with one t value for each point (paper Sec. 3 and the output example in
its appendix). This module is our own NumPy code for that format. It calls no model.

The upstream repository has no license file. Thus no upstream file is copied here. The tests use the
upstream code as an oracle when the submodule third_party/sketchvlm is present.

Frames. A token 'xAyB' counts columns from the left and rows from the bottom, from 1 (the default of
upstream, `--prompt-origin bottom_left`). A pixel has x to the right and y down, like an image.
"""

import re
from dataclasses import dataclass
from math import comb

import numpy as np

_STROKE = re.compile(r"<s(\d*)>(.*?)</s\1>", re.S | re.I)
_TOKEN = re.compile(r"x(\d+)y(\d+)", re.I)
_NUMBER = re.compile(r"[-+]?\d*\.?\d+")


@dataclass(frozen=True)
class Grid:
    """A grid of cols x rows cells over an image of width x height pixels."""

    width: float
    height: float
    cols: int
    rows: int

    @property
    def cell(self):
        """(cell width, cell height) in pixels."""
        return np.array([self.width / self.cols, self.height / self.rows])

    def center(self, tokens):
        """Pixel at the center of each cell. tokens: (..., 2) integers (column, row)."""
        g = np.asarray(tokens, dtype=float)
        cw, ch = self.cell
        return np.stack([(g[..., 0] - 0.5) * cw, (self.rows - g[..., 1] + 0.5) * ch], axis=-1)

    def token(self, pixels):
        """The cell (column, row) that holds each pixel. Pixels outside the image go to the edge cell."""
        p = np.asarray(pixels, dtype=float)
        cw, ch = self.cell
        gx = np.clip(np.floor(p[..., 0] / cw) + 1, 1, self.cols)
        gy = np.clip(self.rows - np.floor(p[..., 1] / ch), 1, self.rows)
        return np.stack([gx, gy], axis=-1).astype(int)

    def floor_rms(self):
        """RMS distance between a random point and the center of its cell, in pixels.

        Each axis is uniform over one cell: variance = side^2 / 12. Two axes add.
        """
        cw, ch = self.cell
        return float(np.sqrt((cw**2 + ch**2) / 12.0))


def parse_strokes(text):
    """Reads the stroke text of a model. Returns (strokes, final_answer).

    Each stroke is a dict: points (n, 2) integers, t (n,), id (str), text (str or None).
    A stroke without a valid point is dropped. If the count of t values is wrong, t becomes
    an even schedule from 0 to 1 (the rule of upstream utils.py:595).
    """
    strokes = []
    for _number, inner in _STROKE.findall(text):
        block = re.search(r"<points>(.*?)</points>", inner, re.S | re.I)
        points = np.array([(int(a), int(b)) for a, b in _TOKEN.findall(block.group(1))] if block else [], dtype=int)
        points = points.reshape(-1, 2)
        if len(points) == 0:
            continue
        block_t = re.search(r"<t_values>(.*?)</t_values>", inner, re.S | re.I)
        t = np.array([float(v) for v in _NUMBER.findall(block_t.group(1))]) if block_t else np.zeros(0)
        if len(t) != len(points):
            t = np.linspace(0.0, 1.0, len(points)) if len(points) > 1 else np.zeros(1)
        name = re.search(r"<id>(.*?)</id>", inner, re.S | re.I)
        label = re.search(r"<text[^>]*>\s*'([^']*)'\s*</text>", inner, re.S | re.I)
        strokes.append({"points": points, "t": t, "id": name.group(1).strip() if name else "",
                        "text": label.group(1) if label else None})
    answer = re.search(r"<final_answer>(.*?)</final_answer>", text, re.S | re.I)
    return strokes, (answer.group(1).strip() if answer else None)


def bernstein(t, degree):
    """Bernstein basis: (n, degree + 1). Row i holds the weights of the control points at t[i]."""
    t = np.asarray(t, dtype=float)[:, None]
    k = np.arange(degree + 1)[None, :]
    binom = np.array([comb(degree, int(j)) for j in k[0]], dtype=float)[None, :]
    return binom * t**k * (1.0 - t) ** (degree - k)


def bezier_fit(points, t):
    """Control points of one Bezier curve of degree min(3, n - 1), by least squares. points: (n, 2).

    2 points give a line, 3 points a quadratic curve, 4 or more points a cubic curve (paper Sec. 3).
    With more than 4 points the curve does not pass through each point.
    """
    p = np.asarray(points, dtype=float)
    if len(p) <= 2:
        return np.repeat(p, 2, axis=0) if len(p) == 1 else p.copy()
    return np.linalg.lstsq(bernstein(t, min(3, len(p) - 1)), p, rcond=None)[0]


def bezier_eval(control, s):
    """Points of the curve at the parameters s. control: (degree + 1, 2)."""
    return bernstein(s, len(control) - 1) @ np.asarray(control, dtype=float)


def bezier_fit_split(points, t, tolerance=5.0):
    """Like `bezier_fit`, but a long stroke with a bad fit becomes two curves.

    The rule of upstream utils.py:226: if the stroke has 7 or more points and the mean distance
    between the points and the curve is above `tolerance` pixels, split it at the middle point.
    """
    p, t = np.asarray(points, dtype=float), np.asarray(t, dtype=float)
    control = bezier_fit(p, t)
    if len(p) < 7 or np.mean(np.linalg.norm(bezier_eval(control, t) - p, axis=1)) <= tolerance:
        return [control]
    mid = len(p) // 2
    halves = []
    for part_p, part_t in ((p[: mid + 1], t[: mid + 1]), (p[mid:], t[mid:])):
        span = part_t[-1] - part_t[0]
        local = (part_t - part_t[0]) / span if span > 0 else np.linspace(0.0, 1.0, len(part_t))
        halves.append(bezier_fit(part_p, local))
    halves[1][0] = halves[0][-1]  # the two curves meet
    return halves


def resample(path, n=None, step=None):
    """Points at equal distance along a polyline. Give the count `n` or the largest distance `step`."""
    path = np.asarray(path, dtype=float)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-12])
    path = path[keep]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    if n is None:
        n = max(2, int(np.ceil(s[-1] / step)) + 1)
    q = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(q, s, path[:, 0]), np.interp(q, s, path[:, 1])], axis=1)


def strokes_to_path(strokes, grid, samples=64, split=True):
    """The pixel polyline that the strokes draw, in stroke order. Text strokes are skipped."""
    parts = []
    for stroke in strokes:
        if stroke["text"] is not None:
            continue
        pixels = grid.center(stroke["points"])
        curves = bezier_fit_split(pixels, stroke["t"]) if split else [bezier_fit(pixels, stroke["t"])]
        parts += [bezier_eval(c, np.linspace(0.0, 1.0, samples)) for c in curves]
    return np.concatenate(parts)


def path_to_chunks(path_px, m_per_px, speed, dt, horizon):
    """Turns a pixel path into action chunks for a point robot.

    One action is a displacement (dx, dy) in meters for one control step of `dt` seconds.
    The steps have equal length, at most speed * dt. The last chunk is filled with zeros.
    Returns (chunks (n, horizon, 2), mask (n, horizon) True for real steps, waypoints (T + 1, 2) in meters).
    """
    way = resample(np.asarray(path_px, dtype=float) * m_per_px, step=speed * dt)
    actions = np.diff(way, axis=0)
    n_chunks = int(np.ceil(len(actions) / horizon))
    chunks = np.zeros((n_chunks * horizon, 2))
    mask = np.zeros(n_chunks * horizon, dtype=bool)
    chunks[: len(actions)] = actions
    mask[: len(actions)] = True
    return chunks.reshape(n_chunks, horizon, 2), mask.reshape(n_chunks, horizon), way


def rollout(start, chunks, mask):
    """The positions of a point robot that executes each real action. Returns (T + 1, 2)."""
    actions = chunks.reshape(-1, 2)[mask.reshape(-1)]
    return np.concatenate([[np.asarray(start, dtype=float)], start + np.cumsum(actions, axis=0)])


def path_distance(a, b):
    """For each point of a: the distance to the nearest point of b. Returns (mean, RMS).

    The rule of upstream analysis/line_visualizations/compare_lines.py:300 (it returns the mean and the mean square).
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2).min(axis=1)
    return float(d.mean()), float(np.sqrt(np.mean(d**2)))


def ideal_sketch(path_px, grid, points_per_stroke=4, n_strokes=3):
    """The stroke text of a model with perfect sight: points on the true path, each named by its cell.

    It stands in for the vision-language model. The only error that it makes is the size of a cell.
    Strokes share their end points. t is the fraction of the stroke length, with 2 decimals.
    """
    step = points_per_stroke - 1
    points = resample(path_px, n=n_strokes * step + 1)
    blocks = []
    for k in range(n_strokes):
        part = points[k * step: k * step + points_per_stroke]
        length = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(part, axis=0), axis=1))])
        tokens = ",".join(f"'x{gx}y{gy}'" for gx, gy in grid.token(part))
        t_values = ",".join(f"{v:.2f}" for v in length / length[-1])
        blocks.append(f"<s{k + 1}><points>{tokens}</points><t_values>{t_values}</t_values><id>path_{k + 1}</id></s{k + 1}>")
    return "<answer><strokes>" + "".join(blocks) + "</strokes></answer>"
