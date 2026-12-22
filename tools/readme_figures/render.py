# SPDX-License-Identifier: Apache-2.0
"""Render an Entry: its figure plus its loops, through tools/flow_figure.py.

The lanes (`Loop`, via="below" or via="above") live in tools/flow_figure.py since 2026-12-18. An Entry
keeps its loops apart from its figure, so this module puts them into the figure before rendering.
"""
from __future__ import annotations

import dataclasses

from tools.readme_figures.core import ff

Loop = ff.Loop
LANE, LANE_GAP, LANE_PAD = ff.LANE, ff.LANE_GAP, ff.LANE_PAD


def render(fig: "ff.Figure", loops: tuple = ()) -> str:
    """The SVG text of a figure; the loops of an Entry go into a grid figure first."""
    if not loops:
        return ff.render(fig)
    if fig.edges is None:
        raise ValueError(f"{fig.slug}: loops need a grid figure (edges=...)")
    return ff.render(dataclasses.replace(fig, loops=tuple(loops)))
