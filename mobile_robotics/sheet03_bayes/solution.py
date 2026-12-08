"""Sheet 03, Bayes rule: our reference solution.

Tasks in our words (sheet03.pdf p1-2, private copy):
  Ex 1   A witness says that the taxi of a hit-and-run accident was blue. In dim light the witness names the right
         colour in 75 % of the cases. (a) P(blue | "blue") when 1 of 10 taxis is blue. (b) The same when 3 of 10 are
         blue. (c) A second witness, right in only 50 % of the cases, says "green". How does (b) change?
  Ex 2   A vacuum robot cleans a dirty floor with probability 0.7. Its sensor says "clean" with probability 0.3 on a
         dirty floor and 0.9 on a clean floor. Nothing is known about the floor before cleaning. After cleaning,
         the sensor says "clean". (a) P(floor still dirty): choose a prior and justify it.
         (b) The prior for the lower bound.
  Our additions: each posterior again by Monte Carlo counting, and the repeated-measurement pitfall
  of 05-prob-intro p24.

Try exercise.py first. Compare with this file after your tests pass or when you are stuck.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

_REPO = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from mobile_robotics import course  # noqa: E402

helpers = course.sibling(__file__, "helpers")


# --- Bayes rule (05-prob-intro p14-15) -------------------------------------------------------------------

def bayes_rule(prior, likelihood) -> np.ndarray:
    """P(x | z) = eta P(z | x) P(x) over all states x. eta makes the result sum to 1 (05-prob-intro p15)."""
    unnormalized = np.asarray(likelihood, dtype=float) * np.asarray(prior, dtype=float)
    return unnormalized / unnormalized.sum()


# --- Ex 1: the taxi witness --------------------------------------------------------------------------------

def natural_frequencies(prior_blue: float, reliability: float, n_taxis: int = 1000) -> dict:
    """Ex 1a: expected counts among n_taxis accidents: real colour and the colour that the witness names."""
    blue, green = n_taxis * prior_blue, n_taxis * (1.0 - prior_blue)
    return {"blue_says_blue": blue * reliability, "blue_says_green": blue * (1.0 - reliability),
            "green_says_blue": green * (1.0 - reliability), "green_says_green": green * reliability}


def taxi_posterior(prior_blue: float, statements) -> float:
    """Ex 1a-c: P(blue | all statements). statements: a list of (reliability, says) with says "blue" or "green".

    States in the order (blue, green). A statement "blue" has the likelihood (r, 1 - r), "green" has (1 - r, r).
    The witnesses are independent given the colour, so the statements enter one after the other (05-prob-intro p22).
    """
    belief = np.array([prior_blue, 1.0 - prior_blue])
    for r, says in statements:
        if says not in ("blue", "green"):
            raise ValueError(f"says must be 'blue' or 'green', not {says!r}")
        likelihood = [r, 1.0 - r] if says == "blue" else [1.0 - r, r]
        belief = bayes_rule(belief, likelihood)
    return float(belief[0])


def monte_carlo_taxi(prior_blue: float, statements, n: int, seed: int) -> tuple[float, int]:
    """Ex 1 check: draw n accidents and the statements of each witness. Return (share of blue taxis among the
    accidents where every witness said what `statements` says, number of such accidents)."""
    rng = np.random.default_rng(seed)
    blue = rng.random(n) < prior_blue
    keep = np.ones(n, dtype=bool)
    for r, says in statements:
        right = rng.random(n) < r
        says_blue = blue == right              # a right witness names the real colour, a wrong one the other colour
        keep &= says_blue if says == "blue" else ~says_blue
    return float(blue[keep].mean()), int(keep.sum())


# --- Ex 2: the vacuum robot ---------------------------------------------------------------------------------

def vacuum_posterior_dirty(prior_clean, p_cleaned: float = 0.7, p_zc_dirty: float = 0.3, p_zc_clean: float = 0.9):
    """Ex 2a: P(x1 = dirty | z = clean, u = vacuum-clean) for the prior q = P(x0 = clean). Works on arrays of q.

    Prediction (05-prob-intro p30): bel(dirty) = (1 - p_cleaned)(1 - q), bel(clean) = p_cleaned (1 - q) + q.
    A clean floor stays clean. Correction (Bayes rule): weigh each by P(z = clean | x1), then normalize.
    """
    q = np.asarray(prior_clean, dtype=float)
    dirty = p_zc_dirty * (1.0 - p_cleaned) * (1.0 - q)
    clean = p_zc_clean * (p_cleaned * (1.0 - q) + q)
    return dirty / (dirty + clean)


def monte_carlo_vacuum(prior_clean: float, n: int, seed: int, p_cleaned: float = 0.7, p_zc_dirty: float = 0.3,
                       p_zc_clean: float = 0.9) -> tuple[float, int]:
    """Ex 2 check: draw n floors, clean them, read the sensor. Return (share of dirty floors among the floors with
    the reading "clean", number of such floors)."""
    rng = np.random.default_rng(seed)
    clean_before = rng.random(n) < prior_clean
    clean_after = clean_before | (rng.random(n) < p_cleaned)
    reads_clean = rng.random(n) < np.where(clean_after, p_zc_clean, p_zc_dirty)
    return float((~clean_after)[reads_clean].mean()), int(reads_clean.sum())


# --- Lecture extension (05-prob-intro p24): the same measurement again and again ------------------------------

def repeated_measurements(prior_x1: float, p_z_x1: float, p_z_x2: float, n: int) -> np.ndarray:
    """P(x2 | z, ..., z) after 0, 1, ..., n integrations of one and the same measurement z. Shape (n + 1,)."""
    belief = np.array([prior_x1, 1.0 - prior_x1])
    out = [belief[1]]
    for _ in range(n):
        belief = bayes_rule(belief, [p_z_x1, p_z_x2])
        out.append(belief[1])
    return np.array(out)
