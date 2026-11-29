"""Sheet 03, Bayes rule: code that is not a task (ours).

exercise.py and solution.py load this module with course.sibling(__file__, "helpers").
Contents: the numbers of the sheet and of lecture 05, the numbers of the official solution for the comparison, plots.
"""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# ---------------------------------------------------------------- Ex 1, taxi witness (sheet03.pdf p1)
RELIABILITY = 0.75          # the witness names the right colour with probability 0.75, for blue and for green
PRIOR_BLUE_A = 0.1          # (a): 9 of 10 taxis are green
PRIOR_BLUE_B = 0.3          # (b): 7 of 10 taxis are green
RELIABILITY_2 = 0.5         # (c): the second witness (colour blind) is right with probability 0.5; he says "green"

# ---------------------------------------------------------------- Ex 2, vacuum robot (sheet03.pdf p1-2)
P_CLEANED = 0.7             # p(x1 = clean | x0 = dirty, u = vacuum-clean)
P_ZC_DIRTY = 0.3            # p(z = clean | x = dirty)
P_ZC_CLEAN = 0.9            # p(z = clean | x = clean)
# The sheet does not say what cleaning does to a clean floor. We assume, as solution 03 p5 does, that it stays clean.

# ---------------------------------------------------------------- the official solution (solution 03 p2, p6)
OFFICIAL = {"1a": 0.25, "1b": 0.5626, "1c": 0.5626, "2a_q0.5": 0.0556, "2a_q0": 0.125, "2b_q1": 0.0}

# ---------------------------------------------------------------- lecture 05 examples (05-prob-intro)
DOOR_P_Z_OPEN, DOOR_P_Z_CLOSED, DOOR_PRIOR_OPEN = 0.6, 0.3, 0.5      # p20: P(open | z) = 0.67
DOOR_P_Z2_OPEN, DOOR_P_Z2_CLOSED = 0.25, 0.3                          # p23: P(open | z1, z2) = 0.625
PITFALL_PRIOR_X1, PITFALL_P_Z_X1, PITFALL_P_Z_X2 = 0.99, 0.07, 0.09   # p24: the same z integrated again and again

# ---------------------------------------------------------------- Monte Carlo study (run.py)
MC_DRAWS = 1_000_000
MC_SEEDS = tuple(range(10))


def standard_error(p: float, n: int) -> float:
    """Standard error of a fraction p estimated from n cases: sqrt(p (1 - p) / n)."""
    return math.sqrt(max(p * (1.0 - p), 0.0) / n)


# ---------------------------------------------------------------- plots
def plot_base_rate(priors, curves: dict, marks: dict, path) -> None:
    """Posterior P(blue | the witness says blue) against the share of blue taxis, for several reliabilities."""
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    for label, (post, color) in curves.items():
        ax.plot(priors, post, color=color, lw=2, label=label)
    ax.axhline(RELIABILITY, color="tab:red", ls="--", lw=1.2, label="answer that ignores the base rate: 0.75")
    for label, (x, y) in marks.items():
        ax.plot(x, y, "o", color="k", ms=7)
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(8, -14), fontsize=9)
    ax.set_xlabel("share of blue taxis (the prior)")
    ax.set_ylabel("P(blue | the witness says blue)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Base rate: the same witness, different towns", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_natural_frequencies(rows: dict, path) -> None:
    """Of 1000 taxis: the statements "blue", split into really blue and really green taxis."""
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    names = list(rows)
    blue = np.array([rows[k]["blue_says_blue"] for k in names])
    green = np.array([rows[k]["green_says_blue"] for k in names])
    y = np.arange(len(names))
    ax.barh(y, blue, color="tab:blue", label="taxi is blue")
    ax.barh(y, green, left=blue, color="tab:green", label="taxi is green")
    for k, (b, g) in enumerate(zip(blue, green)):
        ax.text(b + g + 5, k, f"{b} of {b + g} are blue: {b / (b + g):.4f}", va="center", fontsize=9)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 640)
    ax.set_xlabel("number of taxis, out of 1000, that the witness calls blue")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Natural frequencies: count the cases instead of the formula", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_vacuum(q, posterior, mc_points: dict, path) -> None:
    """Ex 2: P(dirty | clean reading after cleaning) against the prior P(clean) before cleaning."""
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    ax.plot(q, posterior, color="tab:brown", lw=2, label="exact: 0.09 (1 - q) / (0.72 + 0.18 q)")
    for label, (x, mean, low, high) in mc_points.items():
        ax.errorbar([x], [mean], yerr=[[mean - low], [high - mean]], fmt="s", color="k", ms=5, capsize=4)
        ax.annotate(label, (x, mean), textcoords="offset points", xytext=(8, 6), fontsize=9)
    ax.set_xlabel("prior q = P(floor clean before cleaning)")
    ax.set_ylabel("P(floor still dirty | sensor says clean)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.005, 0.135)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Ex 2: posterior against the prior; squares: Monte Carlo, 10 seeds", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_repeated(posterior_x2: np.ndarray, path) -> None:
    """05-prob-intro p24: P(x1) and P(x2) after n integrations of the same measurement."""
    n = np.arange(len(posterior_x2))
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(n, 1.0 - posterior_x2, color="tab:blue", lw=2, label="P(x1 | z, ..., z)")
    ax.plot(n, posterior_x2, color="tab:red", lw=2, label="P(x2 | z, ..., z)")
    ax.axhline(0.5, color="0.6", lw=0.8)
    ax.set_xlabel("number of times the same measurement z is integrated")
    ax.set_ylabel("probability")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="center right")
    ax.set_title("05-prob-intro p24: one weak measurement, counted again and again", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
