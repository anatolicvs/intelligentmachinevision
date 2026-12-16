"""A wall, a moving camera and a map of flat splats: the idea of ReMemSplat in 150 lines of NumPy.

The wall is the line z = 0 with a colour c(x). Chunk after chunk, a camera sees a window of the wall and estimates a
layer of opaque splats. The colours are right for its own views, but each patch has a small depth error e. A ray of
slope t that meets the wall at x crosses a layer at height e at the place x + e t. The nearest layer hides the others.

    python -m perception.rememsplat.flatland --out perception/rememsplat/results/flatland.json

Three maps compete:
* `chunks`: each chunk adds a layer for its whole window,
* `spatial`: each chunk adds a layer only where the old map is empty or shows the wrong colour (memory.need),
* `refined`: as `spatial`, then every splat with weight in the new views moves to the height that fits the pictures best.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from perception.rememsplat import memory

CELL, PATCH = 0.01, 16  # metres for one splat, splats for one patch
EMPTY = -np.inf


def wall_colour(seed: int, length: float, finest: float = 0.04):
    """A smooth random colour along the wall, between 0 and 1."""
    rng = np.random.default_rng(seed)
    knots = np.arange(-2, length + 2, finest)
    c = rng.random(len(knots))
    return lambda x: np.interp(x, knots, c)


@dataclass
class Map:
    """Layers of splats. Row l, column i: the splat of layer l at the place (i + 0.5) * CELL."""
    cells: int
    height: list = field(default_factory=list)  # each (cells,), EMPTY where the layer has no splat
    colour: list = field(default_factory=list)
    added: list = field(default_factory=list)  # number of splats that each chunk added

    @property
    def splats(self) -> int:
        return sum(self.added)

    def render(self, x: np.ndarray, slope: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Colour, coverage and index of the visible layer for rays that meet the wall at x."""
        if not self.height:
            return np.zeros_like(x), np.zeros_like(x), np.full(len(x), -1)
        best, shown, layer = np.full(len(x), EMPTY), np.zeros_like(x), np.full(len(x), -1)
        for k, (h, c) in enumerate(zip(self.height, self.colour)):
            i = np.clip((x / CELL).astype(int), 0, self.cells - 1)
            for _ in range(3):  # the place on the layer depends on its height: a short fixed-point iteration
                e = np.where(np.isfinite(h[i]), h[i], 0.0)
                i = np.clip(((x + e * slope) / CELL).astype(int), 0, self.cells - 1)
            front = h[i] > best
            best, shown, layer = np.where(front, h[i], best), np.where(front, c[i], shown), np.where(front, k, layer)
        return shown, (layer >= 0).astype(float), layer


def window(start: float, width: float) -> np.ndarray:
    return (np.arange(round(start / CELL), round((start + width) / CELL)) + 0.5) * CELL


def refine(m: Map, wall, views: list[tuple[np.ndarray, float]], now: list[tuple[np.ndarray, float]], step: float) -> None:
    """Repair the patches that the new views `now` can see. Each tries 9 heights and keeps the one on which all the
    views agree best about the colour (analysis by synthesis). Then it takes the mean of these colours."""
    seen = np.zeros((len(m.height), m.cells), bool)
    for x, t in now:
        layer = m.render(x, t)[2]
        e = np.array([m.height[k][int(v / CELL)] if k >= 0 else 0.0 for k, v in zip(layer, x)])
        i = np.clip(((x + np.where(np.isfinite(e), e, 0) * t) / CELL).astype(int), 0, m.cells - 1)
        seen[layer[layer >= 0], i[layer >= 0]] = True
    place = (np.arange(m.cells) + 0.5) * CELL
    for k in range(len(m.height)):
        for p in np.unique(np.nonzero(seen[k])[0] // PATCH):
            i = np.arange(p * PATCH, min((p + 1) * PATCH, m.cells))
            i = i[np.isfinite(m.height[k][i])]
            if not len(i):
                continue
            best = None
            for e in m.height[k][i].mean() + step * np.arange(-4, 5):
                hit = [(place[i] - e * t, x[0] - CELL / 2, x[-1] + CELL / 2) for x, t in views]
                colours = np.stack([np.where((q >= lo) & (q <= hi), wall(q), np.nan) for q, lo, hi in hit])
                n = np.isfinite(colours).sum(0)
                if (n < 2).any():
                    continue
                cost = np.nanvar(colours, 0).mean()
                if best is None or cost < best[0]:
                    best = cost, e, np.nanmean(colours, 0)
            if best is not None:
                m.height[k][i], m.colour[k][i] = best[1], best[2]


def run(variant: str, seed: int = 0, chunks: int = 10, views: int = 6, width: float = 3.2, advance: float = 0.64,
        sigma: float = 0.02) -> dict:
    """Stream `chunks` windows over the wall and score held-out views after each chunk."""
    rng = np.random.default_rng(seed)
    length = width + advance * (chunks - 1)
    wall, m = wall_colour(seed, length), Map(round(length / CELL))
    slopes = rng.uniform(-0.6, 0.6, chunks)
    history, first, psnr_first, psnr_all = [], None, [], []
    held = []
    for c in range(chunks):
        x = window(c * advance, width)
        now = [(x, slopes[c] + d) for d in np.linspace(-0.15, 0.15, views)]
        held += [(x, slopes[c] + d) for d in (-0.1, 0.02, 0.11)]
        first = first or list(held)
        open_ = np.ones(len(x) // PATCH, bool)
        if variant != "chunks" and m.height:
            drawn = [m.render(x, t) for x, t in now]
            error = np.mean([np.abs(d[0] - wall(x)) for d in drawn], 0).reshape(-1, PATCH).mean(1)
            alpha = np.mean([d[1] for d in drawn], 0).reshape(-1, PATCH).mean(1)
            open_ = memory.selection_score(memory.need(alpha, error)) > 0.5
        height, colour = np.full(m.cells, EMPTY), np.zeros(m.cells)
        i = (x / CELL).astype(int)
        e = np.repeat(rng.normal(0, sigma, len(open_)), PATCH)
        on = np.repeat(open_, PATCH)
        height[i[on]] = e[on]
        colour[i[on]] = wall(x[on] - e[on] * slopes[c])  # what the middle view of the chunk sees through this place
        m.height.append(height), m.colour.append(colour), m.added.append(int(on.sum()))
        history += now
        if variant == "refined":
            refine(m, wall, history, now, sigma / 4)
        for store, group in ((psnr_first, first), (psnr_all, held)):
            mse = np.mean([np.mean((m.render(x, t)[0] - wall(x)) ** 2) for x, t in group])
            store.append(float(-10 * np.log10(mse)))
    return {"variant": variant, "seed": seed, "splats": m.splats, "added": m.added, "psnr_first_chunk": psnr_first,
            "psnr_all": psnr_all}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.01, 0.02, 0.04, 0.08], help="depth error in metres")
    a = ap.parse_args()
    rows = []
    for sigma in a.sigmas:
        for v in ("chunks", "spatial", "refined"):
            runs = [run(v, s, sigma=sigma) for s in range(a.seeds)]
            rows.append({"variant": v, "sigma_m": sigma, "seeds": a.seeds} |
                        {k: np.mean([r[k] for r in runs], 0).round(3).tolist()
                         for k in ("splats", "added", "psnr_first_chunk", "psnr_all")})
            r = rows[-1]
            print(f"depth error {sigma:.2f} m  {v:8s} {r['splats']:6.0f} splats  first chunk {r['psnr_first_chunk'][0]:.1f}"
                  f" -> {r['psnr_first_chunk'][-1]:.1f} dB  all views {r['psnr_all'][-1]:.1f} dB")
    a.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
