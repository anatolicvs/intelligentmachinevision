"""Gridworld plots of the Offline RL Colab (cell 4), drawn into a given matplotlib axis instead of plt.show().

plot_sa_values: one triangle per action (up, down, left, right) and a small square for NOOP, colored by value.
plot_s_values: one square per state. Ours: axis argument, `closed=True` keyword (newer matplotlib needs it).
"""

from __future__ import annotations

import itertools

import matplotlib.cm as cm
import numpy as np
from matplotlib.patches import Polygon, Rectangle

PLT_NOOP = np.array([[-0.1, 0.1], [-0.1, -0.1], [0.1, -0.1], [0.1, 0.1]])
PLT_UP = np.array([[0, 0], [0.5, 0.5], [-0.5, 0.5]])
PLT_LEFT = np.array([[0, 0], [-0.5, 0.5], [-0.5, -0.5]])
PLT_RIGHT = np.array([[0, 0], [0.5, 0.5], [0.5, -0.5]])
PLT_DOWN = np.array([[0, 0], [0.5, -0.5], [-0.5, -0.5]])
ACT_PATCH = [PLT_NOOP, PLT_UP, PLT_DOWN, PLT_LEFT, PLT_RIGHT]  # action order of gridworld.ACT_DICT
CMAP = cm.RdYlBu


def _normalize(v):
    v = v - np.min(v)
    m = np.max(v)
    return v / m if m > 0 else v


def plot_sa_values(ax, env, q_values, title=None, text=False):
    w, h = env.gs.width, env.gs.height
    norm = _normalize(q_values)
    for x, y in itertools.product(range(w), range(h)):
        s = env.gs.xy_to_idx((x, y))
        yy = h - y - 1
        for a in range(4, -1, -1):
            ax.add_patch(Polygon(np.array([[x, yy]]) + ACT_PATCH[a], closed=True, color=CMAP(norm[s, a])))
            if text and a == 0:
                ax.text(x - 0.25, yy - 0.08, f"{np.max(q_values[s]):.1f}", size=6)
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(-0.5, h - 0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def plot_s_values(ax, env, v_values, title=None):
    w, h = env.gs.width, env.gs.height
    norm = _normalize(v_values)
    for x, y in itertools.product(range(w), range(h)):
        s = env.gs.xy_to_idx((x, y))
        ax.add_patch(Rectangle((x - 0.5, h - y - 1 - 0.5), 1, 1, color=CMAP(norm[s])))
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(-0.5, h - 0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)
