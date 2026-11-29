"""Sheet 03, Bayes rule: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 03
Read README.md of this folder first. The functions match solution.py one to one.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np  # noqa: F401

_REPO = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from mobile_robotics import course  # noqa: E402

helpers = course.sibling(__file__, "helpers")


# --- Bayes rule (05-prob-intro p14-15) -------------------------------------------------------------------

def bayes_rule(prior, likelihood) -> np.ndarray:
    """Return P(x | z) for all states x: likelihood times prior, divided by its sum. Both inputs are arrays."""
    raise NotImplementedError("sheet 03, Bayes rule: likelihood times prior, normalized")


# --- Ex 1: the taxi witness --------------------------------------------------------------------------------

def natural_frequencies(prior_blue: float, reliability: float, n_taxis: int = 1000) -> dict:
    """Ex 1a: return the expected counts among n_taxis accidents as a dict with the keys
    "blue_says_blue", "blue_says_green", "green_says_blue", "green_says_green"."""
    raise NotImplementedError("sheet 03, Ex 1a: natural frequencies of colour and statement")


def taxi_posterior(prior_blue: float, statements) -> float:
    """Ex 1a-c: return P(blue | all statements). statements: a list of (reliability, says), says "blue" or "green".

    Use bayes_rule once for each statement. Trap: a statement "green" has the likelihood (1 - r, r) over (blue, green).
    """
    raise NotImplementedError("sheet 03, Ex 1a-c: posterior of the taxi colour")


def monte_carlo_taxi(prior_blue: float, statements, n: int, seed: int) -> tuple[float, int]:
    """Ex 1 check: draw n accidents with np.random.default_rng(seed). Draw the colour, then each witness statement.

    Keep the accidents where every witness said what `statements` says.
    Return (share of blue taxis among them, their number).
    """
    raise NotImplementedError("sheet 03, Ex 1 check: Monte Carlo count of the taxi posterior")


# --- Ex 2: the vacuum robot ---------------------------------------------------------------------------------

def vacuum_posterior_dirty(prior_clean, p_cleaned: float = 0.7, p_zc_dirty: float = 0.3, p_zc_clean: float = 0.9):
    """Ex 2a: return P(floor dirty after cleaning | sensor says clean) for the prior q = P(clean before cleaning).

    First predict with the action (a clean floor stays clean), then correct with the reading. q can be an array.
    """
    raise NotImplementedError("sheet 03, Ex 2a: posterior that the floor is still dirty")


def monte_carlo_vacuum(prior_clean: float, n: int, seed: int, p_cleaned: float = 0.7, p_zc_dirty: float = 0.3,
                       p_zc_clean: float = 0.9) -> tuple[float, int]:
    """Ex 2 check: draw n floors, clean them, read the sensor (np.random.default_rng(seed)).

    Return (share of dirty floors among the floors that read "clean", the number of floors that read "clean").
    """
    raise NotImplementedError("sheet 03, Ex 2 check: Monte Carlo count of the vacuum posterior")


# --- Lecture extension (05-prob-intro p24): the same measurement again and again ------------------------------

def repeated_measurements(prior_x1: float, p_z_x1: float, p_z_x2: float, n: int) -> np.ndarray:
    """Return P(x2 | z, ..., z) after 0, 1, ..., n integrations of the same measurement z, shape (n + 1,)."""
    raise NotImplementedError("sheet 03, deck 05 p24: one measurement integrated n times")
