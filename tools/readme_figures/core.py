# SPDX-License-Identifier: Apache-2.0
"""The figure registry: one Entry for each flow chart of a Markdown document.

An Entry joins a tile figure (tools/flow_figure.py) to the document that shows it. The figure files go
next to the document: `<folder of the document>/assets/flow_<slug>.svg` and `.png`. The guides in
third_party/ keep their figures in `assets/guides/`, because git ignores new folders in third_party/.
"""
from __future__ import annotations

import dataclasses
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import flow_figure as ff  # noqa: E402

PNG_SCALE = 2.0         # PNG pixels for each SVG unit, as in flow_figure.py
DISPLAY = 0.61          # width in a document for each SVG unit (the practice loop: 1510 units at 920 px)
MAX_WIDTH = 920         # widest picture in a document, in px


@dataclasses.dataclass(frozen=True)
class Entry:
    """One flow chart of one document."""
    doc: str                 # path of the Markdown document, relative to the repository root
    fig: "ff.Figure"
    caption: str             # one line under the picture: how to read it
    out: str = ""            # path of the figure files without suffix; default: next to the document
    note: str = ""           # what the figure replaced, for the record (for example "Mermaid block 2")
    loops: tuple = ()        # render.Loop arrows under a row (grid figures only)

    @property
    def slug(self) -> str:
        return self.fig.slug

    @property
    def base(self) -> pathlib.Path:
        """The path of the figure files without suffix."""
        if self.out:
            return ROOT / self.out
        doc = pathlib.PurePosixPath(self.doc)
        if doc.parts[0] == "third_party" and len(doc.parts) == 2:
            return ROOT / "assets" / "guides" / f"flow_{self.slug}"
        return ROOT / doc.parent / "assets" / f"flow_{self.slug}"

    def rel_png(self) -> str:
        """The link from the document to the PNG file."""
        import os
        return os.path.relpath(self.base.with_suffix(".png"), (ROOT / self.doc).parent).replace(os.sep, "/")


def S(key: str, label: str, kind: str = "step", icon: str = "gear", sub: str = "", *, gpu: bool = False,
      planned: bool = False, col: float = 0.0, row: int = 0, sub2: str = "") -> "ff.Stage":
    """A stage. A newline in `label` starts a second line of the name."""
    return ff.Stage(key, tuple(label.split("\n")), kind, icon, sub, gpu, planned, col, row, sub2)


def E(src: str, dst: str, label: str = "", *, dashed: bool = False, bend: str = "dst",
      side: str = "right") -> "ff.Edge":
    """A grid-mode edge."""
    return ff.Edge(src, dst, label, dashed, bend, side)


def G(keys: str | tuple[str, ...], title: str, align: str = "middle") -> "ff.Group":
    """A grid-mode group. `keys` may be one string with the keys separated by spaces."""
    if isinstance(keys, str):
        keys = tuple(keys.split())
    return ff.Group(tuple(keys), title, align)


def row(slug: str, title: str, desc: str, *stages: "ff.Stage", group: tuple[str, str, str] | None = None,
        feedback: tuple[str, str, str] | None = None, **kw) -> "ff.Figure":
    """A row-mode figure: stages from left to right, at most one group and one return arrow."""
    return ff.Figure(slug=slug, title=title, desc=desc, stages=tuple(stages), group=group, feedback=feedback, **kw)


def grid(slug: str, title: str, desc: str, stages, edges, groups=(), **kw) -> "ff.Figure":
    """A grid-mode figure: each stage has a column and a row; edges and groups are listed."""
    return ff.Figure(slug=slug, title=title, desc=desc, stages=tuple(stages), edges=tuple(edges),
                     groups=tuple(groups), **kw)


def svg_size(svg: str) -> tuple[float, float]:
    import re
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
    return float(m.group(1)), float(m.group(2))


def display_width(svg: str) -> int:
    w, _ = svg_size(svg)
    return int(min(MAX_WIDTH, round(w * DISPLAY / 10) * 10))


def snippet(entry: Entry, svg: str, indent: str = "") -> str:
    """The Markdown that shows the figure: the centred PNG with alt text, then the caption line."""
    from xml.sax.saxutils import quoteattr
    lines = [
        '<p align="center">',
        f'  <img src="{entry.rel_png()}" alt={quoteattr(entry.fig.desc)} width="{display_width(svg)}">',
        "</p>",
        "",
        f"*{entry.caption}*",
    ]
    return "\n".join(indent + line if line else "" for line in lines)
