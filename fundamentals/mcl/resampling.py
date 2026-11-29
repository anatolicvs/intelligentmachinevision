"""Stage 5: resampling and the number of effective particles (L09 p23-25, L15 p31-36; sheet 06 Ex 2c).

Plain words. After the weighting, some particles are good and some are bad. Resampling draws n new
particles from the old ones, each with a chance equal to its weight. Good particles get copies, bad ones die.
Every scheme below is unbiased: the expected number of copies of particle i is n w_i.
The schemes differ in the randomness of that number (its variance):

    multinomial  n independent draws (the roulette wheel of L09 p24; the PoRA ch13 notebook uses it)
    stratified   one uniform draw in each of the n strata ((j-1)/n, j/n]
    systematic   ONE uniform draw u_1 in (0, 1/n], then u_j = u_1 + (j-1)/n (L09 p25,
                 "stochastic universal sampling", sheet 06 Ex 2c)
    residual     floor(n w_i) copies for sure, the rest by multinomial draws (Liu and Chen 1998)

Each function returns the indices of the chosen particles (length n) and uses uniform numbers only.
`count_variance` gives the exact variance of the number of copies of each particle, for each scheme.

n_eff = 1 / sum_i w_i^2 (L15 p34). It is n for equal weights and 1 when one particle has all weight.
Selective resampling: resample only when n_eff < n / 2 (L15 p35).
"""

from __future__ import annotations

import numpy as np


def normalize(w) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    return w / w.sum()


def n_eff(w) -> float:
    """Number of effective particles for normalized weights (L15 p34)."""
    w = np.asarray(w, dtype=float)
    return float(1.0 / np.sum(w * w))


def _floor(nw: np.ndarray) -> np.ndarray:
    """floor(n w) that forgives round-off: 1000 weights of 1/1000 give n w = 0.9999999999999994, floor 1."""
    return np.floor(nw + 1e-9).astype(np.int64)


def _cdf(w: np.ndarray) -> np.ndarray:
    c = np.cumsum(w)
    c[-1] = 1.0  # guard against round-off: the last pointer must land in the last interval
    return c


def _pick(c: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Index i with c_{i-1} < u <= c_i: the `while (u_j > c_i) i = i + 1` loop of L09 p25."""
    return np.minimum(np.searchsorted(c, u, side="left"), len(c) - 1)


def multinomial(rng: np.random.Generator, w, n: int | None = None) -> np.ndarray:
    w = normalize(w)
    n = len(w) if n is None else n
    return _pick(_cdf(w), 1.0 - rng.random(n))  # u in (0, 1]


def stratified(rng: np.random.Generator, w, n: int | None = None) -> np.ndarray:
    w = normalize(w)
    n = len(w) if n is None else n
    u = (np.arange(n) + 1.0 - rng.random(n)) / n  # one u in each stratum ((j-1)/n, j/n]
    return _pick(_cdf(w), u)


def systematic(rng: np.random.Generator, w, n: int | None = None) -> np.ndarray:
    """L09 p25: u_1 ~ U(0, 1/n], u_{j+1} = u_j + 1/n."""
    w = normalize(w)
    n = len(w) if n is None else n
    u = (np.arange(n) + 1.0 - rng.random()) / n
    return _pick(_cdf(w), u)


def residual(rng: np.random.Generator, w, n: int | None = None) -> np.ndarray:
    w = normalize(w)
    n = len(w) if n is None else n
    nw = n * w
    det = _floor(nw)
    idx = np.repeat(np.arange(len(w)), det)
    rest = n - int(det.sum())
    if rest > 0:
        frac = np.clip(nw - det, 0.0, None)
        idx = np.concatenate([idx, multinomial(rng, frac, rest)])
    return idx[:n]


def systematic_loop(rng: np.random.Generator, w) -> np.ndarray:
    """L09 p25 line by line (pure Python). Same result as `systematic` for the same random number."""
    w = normalize(w)
    n = len(w)
    c = _cdf(w)
    u = (1.0 - rng.random()) / n
    i, out = 0, []
    for _ in range(n):
        while u > c[i]:
            i += 1
        out.append(i)
        u += 1.0 / n
    return np.array(out)


RESAMPLERS = {"multinomial": multinomial, "stratified": stratified, "systematic": systematic, "residual": residual}


def counts(idx, n_particles: int) -> np.ndarray:
    """Number of copies of each old particle."""
    return np.bincount(idx, minlength=n_particles)


def count_variance(w, scheme: str, n: int | None = None) -> np.ndarray:
    """Exact Var(N_i), the variance of the number of copies of particle i, for normalized weights w.

    multinomial  n w_i (1 - w_i)
    systematic   f_i (1 - f_i) with f_i = frac(n w_i): N_i is floor(n w_i) or that plus 1.
                 This is the smallest variance of any integer count with mean n w_i.
    stratified   sum_j p_ij (1 - p_ij), p_ij = n * length of (interval i) cut with (stratum j)
    residual     R wbar_i (1 - wbar_i), R = n - sum floor(n w_k), wbar_i = frac(n w_i) / R
    Consequence (a test checks it): systematic <= stratified <= multinomial and systematic <= residual <=
    multinomial, for each particle. Stratified versus residual has no fixed order.
    """
    w = normalize(w)
    n = len(w) if n is None else n
    nw = n * w
    frac = np.clip(nw - _floor(nw), 0.0, None)
    if scheme == "multinomial":
        return n * w * (1.0 - w)
    if scheme == "systematic":
        return frac * (1.0 - frac)
    if scheme == "residual":
        r = n - _floor(nw).sum()
        return np.zeros_like(w) if r < 0.5 else r * (frac / r) * (1.0 - frac / r)
    if scheme == "stratified":
        # Interval i is (a, b] in stratum units. Full strata inside it add p = 1, variance 0.
        # Only the first and the last cut stratum add variance.
        c = np.cumsum(w)
        b = c * n
        a = np.concatenate([[0.0], b[:-1]])
        j0, j1 = np.floor(a), np.ceil(b) - 1.0
        same = j1 <= j0
        p_first = np.where(same, b - a, j0 + 1.0 - a)
        p_last = np.where(same, 0.0, b - j1)
        return p_first * (1.0 - p_first) + p_last * (1.0 - p_last)
    raise ValueError(scheme)


def count_variance_stratified_bruteforce(w, n: int | None = None) -> np.ndarray:
    """The stratified formula with the full (particles x strata) overlap matrix. For tests only."""
    w = normalize(w)
    n = len(w) if n is None else n
    c = np.cumsum(w)
    lo = np.concatenate([[0.0], c[:-1]])
    j = np.arange(n)
    p = n * np.clip(np.minimum(c[:, None], (j + 1) / n) - np.maximum(lo[:, None], j / n), 0.0, None)
    return (p * (1.0 - p)).sum(axis=1)
