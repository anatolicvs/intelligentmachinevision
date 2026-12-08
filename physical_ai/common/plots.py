"""Plot helpers of physical_ai/ (ours): role colors, one save function, a GIF writer.

The module imports only the standard library at import time. Matplotlib, NumPy and Pillow load inside the
functions; every lesson environment (pora, newton, ros, pai) has them.
The role colors are the colors of the formula cards (tools/formula_style.md), so a figure and its formula agree.
"""

from __future__ import annotations

import pathlib
from typing import Any, Iterable

COLORS = {
    "state": "#3078db",          # estimated or controlled quantity
    "uncertainty": "#bd601c",    # error, noise, variance
    "data": "#168874",           # measurement, observation, sample
    "weight": "#c05192",         # gain, step size, probability
    "model": "#7d6cc4",          # structural constant: threshold, length, horizon
}
OK, BAD, NONE = "#e6f4ea", "#f4c7c3", "#f2f2f2"     # table cells: passes, fails, not present
DPI = 130


def figure(width: float = 6.4, height: float = 3.6, **kwargs: Any):
    """A new Matplotlib figure and axes with the Agg backend (no display needed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt.subplots(figsize=(width, height), **kwargs)


def save(fig, path: str | pathlib.Path) -> pathlib.Path:
    """Save a figure as PNG with the course resolution, trim the margins and close the figure."""
    import matplotlib.pyplot as plt
    path = pathlib.Path(path)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def gif(frames: Iterable[Any], path: str | pathlib.Path, fps: float = 20.0) -> pathlib.Path:
    """Write RGB frames (H x W x 3, uint8, or float in [0, 1]) as a looping GIF. Returns the path."""
    import numpy as np
    from PIL import Image
    images = []
    for frame in frames:
        a = np.asarray(frame)
        if a.dtype != np.uint8:
            a = (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        images.append(Image.fromarray(a[..., :3]))
    if not images:
        raise ValueError("gif() needs at least one frame")
    path = pathlib.Path(path)
    images[0].save(path, save_all=True, append_images=images[1:], duration=max(1, round(1000.0 / fps)), loop=0)
    return path


def frame_of(fig) -> Any:
    """The RGB pixels of a Matplotlib figure as an H x W x 3 uint8 array (one GIF frame). Closes the figure."""
    import matplotlib.pyplot as plt
    import numpy as np
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return rgb
