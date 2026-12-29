# SPDX-License-Identifier: Apache-2.0
"""Numbers typed from the paper (arXiv 2607.13653, Table "Main results on REAL-Bench"), and their intervals."""
from __future__ import annotations

import math

N = {"FDP": 72, "FODP": 56, "FDO": 48, "SUL": 65}
PERCENT = {
    "gemini-3-pro-preview": (81.9, 39.3, 50.0, 53.8),
    "gemini-2.5-pro": (66.7, 41.1, 43.8, 49.2),
    "gpt-5": (68.1, 30.4, 47.9, 52.3),
    "gpt-4o": (30.6, 28.6, 27.1, 40.0),
    "claude-haiku-4-5": (45.8, 16.1, 52.1, 47.7),
    "Qwen3-VL-235B": (22.2, 14.3, 14.6, 18.5),
    "Qwen3-VL-8B": (0.0, 0.0, 0.0, 1.5),
    "REAL 8B, SFT 1 epoch": (45.8, 30.4, 35.4, 36.9),
    "REAL 8B, SFT 2 epochs": (65.3, 28.6, 43.8, 50.8),
    "REAL 8B, SFT + RL": (58.3, 33.9, 41.7, 56.9),
}


def count(model: str, family: str) -> int:
    """Successes, from the rounded percentage. Each value of the table matches one whole number."""
    p = PERCENT[model][list(N).index(family)]
    k = round(p / 100 * N[family])
    assert abs(100 * k / N[family] - p) < 0.051, (model, family)
    return k


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % interval of a success rate."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def fisher(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided exact test: how often chance alone gives a gap at least this unlikely."""
    k, n = k1 + k2, n1 + n2
    prob = lambda i: math.comb(n1, i) * math.comb(n2, k - i) / math.comb(n, k)
    seen = prob(k1)
    return min(1.0, sum(p for i in range(max(0, k - n2), min(k, n1) + 1) if (p := prob(i)) <= seen * (1 + 1e-9)))
