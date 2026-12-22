# SPDX-License-Identifier: Apache-2.0
"""Layout checks on a rendered tile figure: overlapping text, clipped text, arrows through tiles.

The check reads the SVG text, not the spec, so it sees what a reader sees. Text widths come from the
font DejaVu Sans (the font that rsvg-convert uses when Verdana is missing) through Pillow; without
Pillow or the font, an estimate of 0.62 em for each character is used.
"""
from __future__ import annotations

import functools
import re
import xml.etree.ElementTree as ET

from tools.readme_figures.core import ff

NS = "{http://www.w3.org/2000/svg}"
TILE_COLORS = set(ff.COLORS.values())
FONT_FILES = {
    (False, False): "DejaVuSans.ttf", (True, False): "DejaVuSans-Bold.ttf",
    (False, True): "DejaVuSans-Oblique.ttf", (True, True): "DejaVuSans-BoldOblique.ttf",
}
FONT_DIRS = ["/usr/share/fonts/dejavu-sans-fonts", "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu",
             "/Library/Fonts", "/usr/local/share/fonts"]


@functools.lru_cache(maxsize=None)
def _font(size: float, bold: bool, italic: bool):
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    import os
    name = FONT_FILES[(bold, italic)]
    for d in FONT_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return ImageFont.truetype(p, size=max(1, round(size)))
    return None


def text_width(text: str, size: float, bold: bool = False, italic: bool = False) -> float:
    f = _font(size, bold, italic)
    if f is None:
        return len(text) * size * (0.68 if bold else 0.62)
    return float(f.getlength(text)) * size / max(1, round(size))


class Box:
    def __init__(self, x0, y0, x1, y1, what):
        self.x0, self.y0, self.x1, self.y1, self.what = x0, y0, x1, y1, what

    def shrink(self, d):
        return Box(self.x0 + d, self.y0 + d, self.x1 - d, self.y1 - d, self.what)

    def overlaps(self, o) -> bool:
        return self.x0 < o.x1 and o.x0 < self.x1 and self.y0 < o.y1 and o.y0 < self.y1

    def near(self, x, y, d) -> bool:
        return self.x0 - d <= x <= self.x1 + d and self.y0 - d <= y <= self.y1 + d


def _num(v) -> float:
    return float(str(v).rstrip("px"))


def _path_points(d: str) -> list[list[tuple[float, float]]]:
    """Polylines of an SVG path with M, L, H, V, Q and Z commands (curves sampled)."""
    toks = re.findall(r"[MLHVQZmlhvqz]|-?[\d.]+(?:e-?\d+)?", d)
    out, cur, i, cmd = [], None, 0, None
    x = y = 0.0
    while i < len(toks):
        t = toks[i]
        if t.isalpha():
            cmd = t
            i += 1
            if cmd in "Zz":
                if cur:
                    cur.append(cur[0])
                continue
        if cmd == "M":
            x, y = float(toks[i]), float(toks[i + 1]); i += 2
            cur = [(x, y)]; out.append(cur); cmd = "L"
        elif cmd == "L":
            x, y = float(toks[i]), float(toks[i + 1]); i += 2; cur.append((x, y))
        elif cmd == "H":
            x = float(toks[i]); i += 1; cur.append((x, y))
        elif cmd == "V":
            y = float(toks[i]); i += 1; cur.append((x, y))
        elif cmd == "Q":
            cx, cy, ex, ey = (float(v) for v in toks[i:i + 4]); i += 4
            for k in (1, 2, 3, 4):
                s = k / 4
                cur.append(((1 - s) ** 2 * x + 2 * (1 - s) * s * cx + s * s * ex,
                            (1 - s) ** 2 * y + 2 * (1 - s) * s * cy + s * s * ey))
            x, y = ex, ey
        else:
            i += 1
    return out


def _seg_hits_box(p, q, b: Box) -> bool:
    """Liang-Barsky: does the segment p-q enter the open box b?"""
    (x0, y0), (x1, y1) = p, q
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, x0 - b.x0), (dx, b.x1 - x0), (-dy, y0 - b.y0), (dy, b.y1 - y0)):
        if pp == 0:
            if qq <= 0:
                return False
        else:
            r = qq / pp
            if pp < 0:
                t0 = max(t0, r)
            else:
                t1 = min(t1, r)
            if t0 >= t1:
                return False
    return True


def parse(svg: str) -> dict:
    root = ET.fromstring(svg)
    w, h = (float(v) for v in root.get("viewBox").split()[2:])
    tiles, texts, edges, frames = [], [], [], []
    last_edge = None
    pending_box = False
    for el in root:
        tag = el.tag.replace(NS, "")
        if tag == "rect":
            if el.get("width") == "100%":
                continue
            x, y = _num(el.get("x", 0)), _num(el.get("y", 0))
            bw, bh = _num(el.get("width")), _num(el.get("height"))
            fill = el.get("fill", "")
            if fill in TILE_COLORS:
                tiles.append(Box(x, y, x + bw, y + bh, f"tile at {x + bw / 2:.0f},{y + bh / 2:.0f}"))
            elif fill == "none" and el.get("stroke-dasharray"):
                frames.append(Box(x, y, x + bw, y + bh, "group frame"))
            elif fill in ("#ffffff", "#fff"):
                pending_box = True
        elif tag == "text":
            size = float(el.get("font-size", 16))
            bold = el.get("font-weight", "400") in ("700", "bold")
            italic = el.get("font-style") == "italic"
            s = "".join(el.itertext())
            tw = text_width(s, size, bold, italic)
            x, y = float(el.get("x")), float(el.get("y"))
            anchor = el.get("text-anchor", "start")
            x0 = x - tw / 2 if anchor == "middle" else (x - tw if anchor == "end" else x)
            box = Box(x0, y - 0.76 * size, x0 + tw, y + 0.22 * size, f"text {s!r}")
            box.owner = last_edge if pending_box else None
            texts.append(box)
            pending_box = False
        elif tag in ("path", "line"):
            if tag == "line":
                pts = [[(float(el.get("x1")), float(el.get("y1"))), (float(el.get("x2")), float(el.get("y2")))]]
            else:
                pts = _path_points(el.get("d", ""))
            last_edge = len(edges)
            edges.append(pts)
            pending_box = False
        elif tag == "g":
            tr = el.get("transform", "")
            m = re.match(r"translate\(([-\d.]+) ([-\d.]+)\)(?: scale\(([\d.]+)\))?", tr)
            if not m:
                continue
            gx, gy = float(m.group(1)), float(m.group(2))
            if m.group(3) is None and el.get("stroke") in TILE_COLORS:      # the robot arm of a target
                tiles.append(Box(gx, gy, gx + 140, gy + 135, "robot"))
            elif m.group(3) is not None and el.find(f"{NS}text") is not None:  # a GPU badge
                k = float(m.group(3))
                texts.append(Box(gx, gy, gx + 44 * k, gy + 44 * k, "GPU badge"))
                texts[-1].owner = None
    return {"w": w, "h": h, "tiles": tiles, "texts": texts, "edges": edges, "frames": frames}


def _segments(polys):
    for poly in polys:
        for a, b in zip(poly, poly[1:]):
            if abs(a[1] - b[1]) < 0.5 and abs(a[0] - b[0]) > 0.5:
                yield ("h", a[1], a[0], b[0])
            elif abs(a[0] - b[0]) < 0.5 and abs(a[1] - b[1]) > 0.5:
                yield ("v", a[0], a[1], b[1])


def _edge_overlaps(edges) -> list[str]:
    """Two arrows on one line: allowed only when they share their start (fan-out) or their end (fan-in)."""
    probs = []
    for i, ei in enumerate(edges):
        for j in range(i + 1, len(edges)):
            ej = edges[j]
            if not ei or not ej or not ei[0] or not ej[0]:
                continue
            same_start = abs(ei[0][0][0] - ej[0][0][0]) < 2 and abs(ei[0][0][1] - ej[0][0][1]) < 2
            same_end = abs(ei[-1][-1][0] - ej[-1][-1][0]) < 2 and abs(ei[-1][-1][1] - ej[-1][-1][1]) < 2
            for ki, ci, a0, a1 in _segments(ei):
                for kj, cj, b0, b1 in _segments(ej):
                    if ki != kj or abs(ci - cj) > 3:
                        continue
                    lo, hi = max(min(a0, a1), min(b0, b1)), min(max(a0, a1), max(b0, b1))
                    if hi - lo <= 4:
                        continue
                    opposite = (a1 - a0) * (b1 - b0) < 0
                    if opposite or not (same_start or same_end):
                        probs.append(f"two arrows on one line near {('y' if ki == 'h' else 'x')}={ci:.0f}")
    return probs


def check(svg: str) -> list[str]:
    """Problems of one rendered figure; an empty list means the layout is clean."""
    p = parse(svg)
    probs = []
    texts, tiles = p["texts"], p["tiles"]
    for t in texts:
        if t.x0 < 2 or t.y0 < 0 or t.x1 > p["w"] - 2 or t.y1 > p["h"]:
            probs.append(f"clipped: {t.what} ({t.x0:.0f}..{t.x1:.0f} of {p['w']:.0f})")
    for i, a in enumerate(texts):
        for b in texts[i + 1:]:
            if a.shrink(1).overlaps(b.shrink(1)):
                probs.append(f"overlap: {a.what} and {b.what}")
        for tb in tiles:
            if a.what != "GPU badge" and a.shrink(1).overlaps(tb):
                probs.append(f"text on a tile: {a.what} on {tb.what}")
    for k, polys in enumerate(p["edges"]):
        for poly in polys:
            if any(x < 3 or x > p["w"] - 3 or y < 0 or y > p["h"] for x, y in poly):
                probs.append("arrow outside the picture (widen the margin)")
            for s0, s1 in zip(poly, poly[1:]):
                for tb in tiles:
                    if _seg_hits_box(s0, s1, tb.shrink(3)):
                        probs.append(f"arrow through {tb.what}")
                for t in texts:
                    if getattr(t, "owner", None) == k:
                        continue
                    if _seg_hits_box(s0, s1, t.shrink(1.5)):
                        probs.append(f"arrow through {t.what}")
        last = polys[-1] if polys else []
        if len(last) >= 2:
            (px, py), (ex, ey) = last[-2], last[-1]
            if abs(px - ex) < 0.5 and py > ey:      # an arrow that points up into the labels of a tile
                ok = any(b.x0 - 2 <= ex <= b.x1 + 2 and -2 <= ey - b.y1 <= 70 for b in tiles + texts)
            else:
                ok = any(b.near(ex, ey, 9) for b in tiles + texts)
            if not ok:
                probs.append(f"arrow ends in the open at {ex:.0f},{ey:.0f}")
    probs += _edge_overlaps(p["edges"])
    for fr in p["frames"]:
        sides = [((fr.x0, fr.y0), (fr.x1, fr.y0)), ((fr.x1, fr.y0), (fr.x1, fr.y1)),
                 ((fr.x1, fr.y1), (fr.x0, fr.y1)), ((fr.x0, fr.y1), (fr.x0, fr.y0))]
        for s0, s1 in sides:
            for b in tiles + texts:
                if _seg_hits_box(s0, s1, b.shrink(1)):
                    probs.append(f"group frame through {b.what}")
        for kind, c, a0, a1 in (("v", fr.x0, fr.y0, fr.y1), ("v", fr.x1, fr.y0, fr.y1),
                                ("h", fr.y0, fr.x0, fr.x1), ("h", fr.y1, fr.x0, fr.x1)):
            for polys in p["edges"]:
                for k2, c2, b0, b1 in _segments(polys):
                    lo, hi = max(a0, min(b0, b1)), min(a1, max(b0, b1))
                    if k2 == kind and abs(c - c2) < 6 and hi - lo > 20:
                        probs.append(f"arrow runs along a group frame near {'x' if kind == 'v' else 'y'}={c:.0f}")
        if fr.x0 < 6 or fr.x1 > p["w"] - 6 or fr.y0 < 2 or fr.y1 > p["h"] - 2:
            probs.append("group frame at the edge of the picture (widen the margin)")
    return sorted(set(probs))


def check_spec(fig, loops=()) -> list[str]:
    """Problems of a spec that the picture alone does not show."""
    probs = []
    keys = [s.key for s in fig.stages]
    if len(set(keys)) != len(keys):
        probs.append("a stage key is used twice")
    cells = {}
    for s in fig.stages:
        if fig.edges is not None:
            if (s.row, s.col) in cells:
                probs.append(f"stages {cells[(s.row, s.col)]} and {s.key} share one cell")
            cells[(s.row, s.col)] = s.key
        if s.kind not in ff.COLORS:
            probs.append(f"stage {s.key}: unknown kind {s.kind!r}")
        if s.kind != "target" and s.icon not in ff.ICONS:
            probs.append(f"stage {s.key}: unknown icon {s.icon!r}")
        for text in (*s.label, s.sub, s.sub2):
            if "\u2014" in text:
                probs.append(f"stage {s.key}: em dash")
    known = set(keys)
    for e in list(fig.edges or ()) + list(loops):
        if e.src not in known or e.dst not in known:
            probs.append(f"edge {e.src} -> {e.dst}: unknown stage")
    for g in getattr(fig, "groups", ()):
        members = [s for s in fig.stages if s.key in g.keys]
        if len(members) != len(g.keys):
            probs.append(f"group {g.title!r}: unknown stage")
            continue
        r0, r1 = min(m.row for m in members), max(m.row for m in members)
        c0, c1 = min(m.col for m in members), max(m.col for m in members)
        for s in fig.stages:
            if s.key not in g.keys and r0 <= s.row <= r1 and c0 <= s.col <= c1:
                probs.append(f"group {g.title!r} frames stage {s.key}, which is not a member")
    return probs
