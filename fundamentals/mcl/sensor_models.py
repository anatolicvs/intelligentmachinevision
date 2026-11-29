"""Stage 4: two models of p(z | x, m) for a laser scan (L07).

Plain words. A particle is a guess of the pose. The sensor model answers: "if the robot stood at this guess,
how likely is the scan that we got?" The scan has K beams. Both models treat the beams as independent
(L07 p5-6): p(z | x, m) = prod_k p(z_k | x, m). We add logarithms instead of multiplying.

Beam model (L07 p9-11). Cast the beam in the map to get the expected range z_exp. Then mix four causes:
    hit     Gaussian around z_exp (measurement noise)
    short   exponential below z_exp (an unexpected obstacle, for example a person)
    max     a point mass at z_max (no echo)
    rand    uniform on [0, z_max) (crosstalk, random readings)

Likelihood-field (endpoint) model (L07 p24-30). Do not follow the beam. Put the end point of the beam in the
map and read the distance d to the nearest obstacle from a precomputed table (the distance field).
p = z_hit N(d; 0, sigma^2) + z_rand / z_max. Max-range readings get a constant (L07 p25 "small uniform").

Pitfall: on L07 p9 the symbol `b` in P_hit is a variance. On L06 p15 the same symbol is a standard deviation.
Here every `sigma` is a standard deviation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr  # standard normal CDF

from fundamentals.mcl import world as W

LOG_FLOOR = 1e-300


@dataclass(frozen=True)
class BeamModel:
    z_hit: float = 0.80
    z_short: float = 0.10
    z_max: float = 0.05
    z_rand: float = 0.05
    sigma_hit: float = 0.20  # wider than the scanner noise (0.05 m): see the README on overconfidence (L07 p23)
    lambda_short: float = 0.5  # 1/m
    max_range: float = 8.0

    @property
    def weights(self) -> np.ndarray:
        return np.array([self.z_hit, self.z_short, self.z_max, self.z_rand])

    def components(self, z, z_exp) -> np.ndarray:
        """The four densities [p_hit, p_short, p_max, p_rand] at readings z, stacked on the last axis."""
        z, z_exp = np.broadcast_arrays(np.asarray(z, float), np.asarray(z_exp, float))
        zm, s, lam = self.max_range, self.sigma_hit, self.lambda_short
        is_max = z >= zm
        # p_hit: Gaussian truncated to [0, z_max], normalized by eta (L07 p9)
        eta_hit = 1.0 / np.maximum(ndtr((zm - z_exp) / s) - ndtr(-z_exp / s), 1e-12)
        p_hit = eta_hit * np.exp(-0.5 * ((z - z_exp) / s) ** 2) / (np.sqrt(2.0 * np.pi) * s)
        p_hit = np.where(z <= zm, p_hit, 0.0)
        # p_short: lambda exp(-lambda z) on [0, z_exp), normalized by eta = 1 / (1 - exp(-lambda z_exp)) (L07 p9)
        eta_short = 1.0 / np.maximum(-np.expm1(-lam * z_exp), 1e-12)
        p_short = np.where(z < z_exp, eta_short * lam * np.exp(-lam * z), 0.0)
        p_max = is_max.astype(float)  # L07 p10
        p_rand = np.where(is_max, 0.0, 1.0 / zm)  # L07 p10
        return np.stack([p_hit, p_short, p_max, p_rand], axis=-1)

    def prob(self, z, z_exp) -> np.ndarray:
        """L07 p11: alpha^T [p_hit, p_short, p_max, p_rand]."""
        return self.components(z, z_exp) @ self.weights

    def log_likelihood(self, grid: W.Grid, particles: np.ndarray, z: np.ndarray, angles: np.ndarray) -> np.ndarray:
        """Sum over beams of log p(z_k | x, m) for each particle. particles (N, 3), z and angles (K,)."""
        p = np.atleast_2d(particles)
        z_exp = W.cast_rays(grid, p[:, :1], p[:, 1:2], p[:, 2:3] + angles[None, :], self.max_range)
        return np.log(np.maximum(self.prob(z[None, :], z_exp), LOG_FLOOR)).sum(axis=1)

    def sample(self, rng: np.random.Generator, z_exp: np.ndarray) -> np.ndarray:
        """Draw readings from the mixture for given expected ranges (for tests of the EM fit)."""
        z_exp = np.asarray(z_exp, float)
        n = z_exp.size
        k = rng.choice(4, size=n, p=self.weights / self.weights.sum())
        out = np.empty(n)
        hit = k == 0
        while True:  # truncated Gaussian by rejection
            draw = z_exp[hit] + self.sigma_hit * rng.standard_normal(int(hit.sum()))
            good = (draw >= 0) & (draw <= self.max_range)
            idx = np.nonzero(hit)[0]
            out[idx[good]] = draw[good]
            hit[idx[good]] = False
            if not hit.any():
                break
        short = np.nonzero(k == 1)[0]
        u = rng.random(short.size)  # inverse CDF of the exponential truncated to [0, z_exp)
        out[short] = -np.log1p(-u * -np.expm1(-self.lambda_short * z_exp[short])) / self.lambda_short
        out[k == 2] = self.max_range
        out[k == 3] = rng.uniform(0.0, self.max_range, int((k == 3).sum()))
        return out


@dataclass(frozen=True)
class LikelihoodFieldModel:
    # z_hit 0.5, z_rand 0.5, sigma_hit 0.2 m: the Nav2 AMCL values of the Lime robot,
    # third_party/turtlebot3-lime-isaac-sim/ros2_ws/src/lime_isaac_bringup/config/nav2_params.yaml:38-45
    z_hit: float = 0.50
    z_rand: float = 0.50
    sigma_hit: float = 0.20
    max_range: float = 8.0
    p_max_reading: float = 0.05  # the constant for a max-range reading (L07 p25)
    outside_distance: float = 2.0  # distance used for an end point off the grid

    def prob_from_distance(self, d) -> np.ndarray:
        d = np.asarray(d, float)
        return self.z_hit * np.exp(-0.5 * (d / self.sigma_hit) ** 2) / (np.sqrt(2 * np.pi) * self.sigma_hit) \
            + self.z_rand / self.max_range

    def log_likelihood(self, grid: W.Grid, particles: np.ndarray, z: np.ndarray, angles: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(particles)
        valid = z < self.max_range
        zv, av = z[valid], angles[valid]
        heading = p[:, 2:3] + av[None, :]
        ex = p[:, :1] + zv[None, :] * np.cos(heading)
        ey = p[:, 1:2] + zv[None, :] * np.sin(heading)
        d = grid.lookup_distance(ex, ey, outside=self.outside_distance)
        ll = np.log(self.prob_from_distance(d)).sum(axis=1)
        return ll + (~valid).sum() * np.log(self.p_max_reading)


def fit_beam_model(z: np.ndarray, z_exp: np.ndarray, init: BeamModel, n_iter: int = 200,
                   tol: float = 1e-9) -> tuple[BeamModel, list[float]]:
    """Fit the beam-model mixture to readings with known expected ranges by EM (L07 p12-15).

    The course asks for "maximize the log likelihood of the data" (L07 p13). EM is one way to do it
    (Thrun, Burgard, Fox, Probabilistic Robotics, Table 6.2). Returns the fitted model and the
    log likelihood after each iteration. The log likelihood must never fall (a test checks it).

    Ours: the book's closed-form updates of sigma and lambda ignore the truncation constants eta.
    We maximize the exact expected log likelihood of each component in 1D instead. Then EM is monotone.
    """
    from scipy.optimize import minimize_scalar  # noqa: PLC0415

    m = init
    history: list[float] = []
    z, z_exp = np.asarray(z, float).ravel(), np.asarray(z_exp, float).ravel()
    zm = m.max_range
    for _ in range(n_iter):
        comp = m.components(z, z_exp) * m.weights
        total = np.maximum(comp.sum(axis=1, keepdims=True), LOG_FLOOR)
        history.append(float(np.log(total).sum()))
        e = comp / total  # responsibilities
        alpha = e.mean(axis=0)
        e_hit, e_short = e[:, 0], e[:, 1]

        def neg_q_hit(log_s):
            s = np.exp(log_s)
            norm = np.maximum(ndtr((zm - z_exp) / s) - ndtr(-z_exp / s), 1e-300)
            return -(e_hit * (-log_s - 0.5 * ((z - z_exp) / s) ** 2 - np.log(norm))).sum()

        def neg_q_short(log_lam):
            lam = np.exp(log_lam)
            inside = z < z_exp
            return -(e_short * inside * (log_lam - lam * z - np.log(np.maximum(-np.expm1(-lam * z_exp), 1e-300)))).sum()

        sigma = float(np.exp(minimize_scalar(neg_q_hit, bounds=(np.log(1e-4), np.log(zm)), method="bounded",
                                             options={"xatol": 1e-10}).x)) if e_hit.sum() > 0 else m.sigma_hit
        lam = float(np.exp(minimize_scalar(neg_q_short, bounds=(np.log(1e-3), np.log(1e3)), method="bounded",
                                           options={"xatol": 1e-10}).x)) if e_short.sum() > 0 else m.lambda_short
        m = BeamModel(*alpha, sigma_hit=sigma, lambda_short=lam, max_range=zm)
        if len(history) > 1 and abs(history[-1] - history[-2]) < tol * abs(history[-1]):
            break
    return m, history


SENSOR_MODELS = {"beam": BeamModel, "lf": LikelihoodFieldModel}
