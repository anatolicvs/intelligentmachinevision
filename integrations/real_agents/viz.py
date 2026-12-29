# SPDX-License-Identifier: Apache-2.0
"""Figures of the lesson. Each function returns a matplotlib figure."""
from __future__ import annotations

import statistics as st

import matplotlib.pyplot as plt

from .paper_data import N, count, wilson
from .tasks import FAMILIES

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
LONG = {"FDP": "FDP: similar\nfurniture", "FODP": "FODP: similar\nobjects", "FDO": "FDO: doors",
        "SUL": "SUL: vague\ninstruction"}


def _style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def scripted(results: dict):
    """Success of four habits, by family."""
    names = ["never ask, fixed plan", "never ask, check", "ask, fixed plan", "ask + check"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.6), sharey=True, layout="constrained")
    for ax, fam in zip(axes, FAMILIES):
        v = [100 * results[n][fam]["success"] / results[n][fam]["n"] for n in names]
        ax.barh(names, v, color=BLUE, height=0.6)
        for y, x in enumerate(v):
            ax.text(x - 2, y, f"{x:.0f}", va="center", ha="right", color="white", fontsize=9)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.grid(axis="x", color=GRID)
        _style(ax, LONG[fam])
    fig.supxlabel("success, % of episodes", fontsize=9, color=MUTED)
    return fig


def reward_steps(rows: dict[str, tuple[list[float], list[float]]], labels: list[str]):
    """Cumulative reward of the right and the wrong object. rows: panel title -> (right, wrong)."""
    fig, axes = plt.subplots(1, len(rows), figsize=(9.5, 3), sharey=True, layout="constrained")
    for ax, (title, (right, wrong)) in zip(axes, rows.items()):
        x = range(len(right))
        ax.plot(x, right, color=BLUE, lw=5, alpha=0.45, solid_capstyle="round", label="right object")
        ax.plot(x, wrong, color=ORANGE, lw=2, marker="o", ms=6, label="wrong object")
        ax.set_xticks(list(x), labels)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.grid(axis="y", color=GRID)
        _style(ax, title)
        ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    axes[0].set_ylabel("sum of rewards", color=MUTED)
    return fig


def curves(histories: dict[str, list[dict]]):
    """Training curves: success and questions for each episode."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3), layout="constrained")
    for ax, key, title in zip(axes, ("success", "asks"), ("Success of the training episodes", "Questions for each episode")):
        for (name, h), color in zip(histories.items(), (BLUE, ORANGE)):
            v = [r[key] for r in h]
            ax.plot([st.mean(v[max(0, i - 4):i + 1]) for i in range(len(v))], color=color, lw=2, label=name)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("update (mean of the last 5)", color=MUTED)
        ax.grid(axis="y", color=GRID)
        _style(ax, title)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK)
    return fig


def sweep(runs: list[dict], variants: list[str]):
    """One dot for each seed, a bar for the mean."""
    fig, axes = plt.subplots(1, 4, figsize=(11, 0.42 * len(variants) + 1.3), sharey=True, layout="constrained")
    for ax, fam in zip(axes, FAMILIES):
        for y, name in enumerate(reversed(variants)):
            v = [100 * r["eval"][fam]["success"] / r["eval"][fam]["n"] for r in runs if r["variant"] == name]
            ax.scatter(v, [y] * len(v), s=36, color=BLUE, alpha=0.35, linewidths=0)
            ax.plot([st.mean(v)] * 2, [y - 0.32, y + 0.32], color=INK, lw=2)
        ax.set_yticks(range(len(variants)), list(reversed(variants)))
        ax.set_xlim(-4, 104)
        ax.set_xticks([0, 50, 100])
        ax.grid(axis="x", color=GRID)
        _style(ax, LONG[fam])
    fig.supxlabel("success on the released episodes, %. Dot: one seed. Line: mean.", fontsize=9, color=MUTED)
    return fig


def paper(models: list[str]):
    """Published success rates with 95 % Wilson intervals."""
    fig, axes = plt.subplots(1, 4, figsize=(11, 0.4 * len(models) + 1.2), sharey=True, layout="constrained")
    for ax, fam in zip(axes, FAMILIES):
        for y, m in enumerate(reversed(models)):
            k = count(m, fam)
            lo, hi = wilson(k, N[fam])
            color = BLUE if m.startswith("REAL") else GRAY
            ax.plot([100 * lo, 100 * hi], [y, y], color=color, lw=2)
            ax.scatter(100 * k / N[fam], y, s=50, color=color, zorder=3)
        ax.set_yticks(range(len(models)), list(reversed(models)))
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.grid(axis="x", color=GRID)
        _style(ax, f"{fam}, n = {N[fam]}")
    fig.supxlabel("published success rate, % (dot) and 95 % interval (line). Blue: the model of the paper.",
                  fontsize=9, color=MUTED)
    return fig
