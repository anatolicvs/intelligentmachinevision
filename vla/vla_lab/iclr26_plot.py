"""One plot style for the figures of the ICLR 2026 VLA lessons (vla/figures/iclr26/).

Categorical colors in a fixed order (blue, orange, aqua, yellow). Checked with the palette validator of the
dataviz skill on 2026-11-28: lightness band, chroma floor, colorblind separation and normal-vision floor pass.
Three of the four colors have less than 3:1 contrast on white, so every figure has a legend and its numbers are also
in a JSON file and in a table of third_party/_digests/iclr26_vla.md.
"""

from __future__ import annotations

import os

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def pyplot():
    """Return matplotlib.pyplot with the Agg backend and the lesson style."""
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "mpl_iclr26"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "xtick.labelcolor": TEXT_2, "ytick.labelcolor": TEXT_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "lines.linewidth": 2.0, "lines.markersize": 8.0, "lines.markeredgecolor": SURFACE, "lines.markeredgewidth": 1.5,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "legend.fontsize": 9, "figure.dpi": 130, "savefig.dpi": 130,
    })
    return plt
