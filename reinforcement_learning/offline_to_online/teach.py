"""Small exact computations behind the sliders of the presentation notebook (CPU, NumPy only).

Each function is one idea of the lesson on a 1-D action a in [-1, 1]; tests/test_teach.py checks them.
"""
import numpy as np

A = np.linspace(-1.0, 1.0, 401)  # action grid


# ----------------------------------------------------------------------------------------------------------------------
# 1. Offline data and extrapolation error
# ----------------------------------------------------------------------------------------------------------------------

def behavior_pdf(a, centers=(-0.5, 0.2), width=0.12):
    """Density of the dataset actions: two narrow modes (the demonstrations)."""
    p = sum(np.exp(-0.5 * ((a - c) / width) ** 2) for c in centers)
    return p / np.trapezoid(p, a)


def true_q(a):
    """Return of each action: best at a = 0.3, inside the second mode."""
    return 1.0 - 2.0 * (a - 0.3) ** 2


def learned_q(a, bump=1.5, at=0.85):
    """A critic fit on the dataset: exact where data is dense, a false bump where no data is (extrapolation error)."""
    support = behavior_pdf(a) / behavior_pdf(a).max()
    error = bump * np.exp(-0.5 * ((a - at) / 0.08) ** 2)
    return true_q(a) + (1.0 - np.clip(4 * support, 0, 1)) * error


def bc_regularized_action(alpha, a_data=0.2, q=learned_q, grid=A):
    """argmax_a Q(a) - alpha * (a - a_data)^2: the actor objective of SAC+BC and FQL (Eqs. 3 and 9) on a grid."""
    return grid[np.argmax(q(grid) - alpha * (grid - a_data) ** 2)]


# ----------------------------------------------------------------------------------------------------------------------
# 2. What the online batch contains
# ----------------------------------------------------------------------------------------------------------------------

def offline_share_retained(k, t):
    """Section 4.1: K offline transitions copied into the buffer, then one online transition per step.
    A uniform draw at online step t is offline with probability K / (K + t)."""
    return k / (k + np.asarray(t, dtype=float))


def offline_share_symmetric(ratio, t):
    """Symmetric sampling (RLPD): a fixed share of every batch comes from the offline data set."""
    return np.full_like(np.asarray(t, dtype=float), ratio)


def updates_done(t, wsrl_steps, utd=1):
    """Section 4.2 (WSRL): no update in the first W online steps, then `utd` updates per step."""
    return utd * np.maximum(np.asarray(t) - wsrl_steps, 0)


# ----------------------------------------------------------------------------------------------------------------------
# 3. IFQL: expectile value and best-of-N
# ----------------------------------------------------------------------------------------------------------------------

def expectile(values, tau, weights=None, iters=80):
    """The minimizer v of E[|tau - 1(x < v)| (x - v)^2] (Eq. of the IFQL value loss), by bisection."""
    x = np.asarray(values, dtype=float)
    w = np.ones_like(x) if weights is None else np.asarray(weights, dtype=float)
    lo, hi = x.min(), x.max()
    for _ in range(iters):
        v = 0.5 * (lo + hi)
        grad = np.sum(w * np.where(x < v, 1 - tau, tau) * (v - x))  # derivative / 2 of the loss at v
        lo, hi = (lo, v) if grad > 0 else (v, hi)
    return 0.5 * (lo + hi)


def best_of_n_pmf(p, q, n):
    """Exact distribution of argmax_i Q(a_i) of N independent draws a_i ~ p on a grid.

    Sort the actions by Q; with S(a) = P(Q(a') <= Q(a)), P(best = a) = S(a)^N - S(a-)^N. As N grows, the mass
    moves to the action with the highest Q among the actions that the data covers (p > 0).
    """
    p = np.asarray(p, dtype=float) / np.sum(p)
    order = np.argsort(q, kind="stable")
    s = np.cumsum(p[order])
    s_prev = np.concatenate([[0.0], s[:-1]])
    out = np.empty_like(p)
    out[order] = s ** n - s_prev ** n
    return out


# ----------------------------------------------------------------------------------------------------------------------
# 4. DSRL: steer the noise of a fixed flow
# ----------------------------------------------------------------------------------------------------------------------

def flow_map(z, grid=A):
    """The BC flow of a 1-D behavior: noise z ~ N(0, 1) to action, a = F^-1(Phi(z)) (the monotone transport map)."""
    from math import erf, sqrt
    cdf = np.cumsum(behavior_pdf(grid))
    cdf = cdf / cdf[-1]
    u = 0.5 * (1 + np.vectorize(erf)(np.asarray(z, dtype=float) / sqrt(2)))
    return np.interp(u, cdf, grid)


def dsrl_reachable(noise_scale, n=401):
    """Actions the noise policy can reach: the flow image of the box |z| <= noise_scale (tanh output * scale)."""
    z = np.linspace(-noise_scale, noise_scale, n)
    return flow_map(z)


# ----------------------------------------------------------------------------------------------------------------------
# 5. QSM: a policy whose score follows the critic
# ----------------------------------------------------------------------------------------------------------------------

def boltzmann(q, eta, grid=A):
    """pi(a) proportional to exp(eta * Q(a)): its score d/da log pi = eta * dQ/da is the QSM target."""
    w = np.exp(eta * (q - q.max()))
    return w / np.trapezoid(w, grid)


# ----------------------------------------------------------------------------------------------------------------------
# 6. Action chunks
# ----------------------------------------------------------------------------------------------------------------------

def backups_to_propagate(horizon_steps, chunk_length):
    """Critic backups that carry a reward back over `horizon_steps` environment steps with chunks of h steps."""
    return int(np.ceil(horizon_steps / chunk_length))


def chunk_reward(rewards, dones, gamma):
    """R = sum_k gamma^k alive_k r_k over one chunk, with alive_k = 0 after the task ended (chunk_buffer.py)."""
    total, alive = 0.0, 1.0
    for k, (r, d) in enumerate(zip(rewards, dones)):
        total += gamma ** k * alive * r
        alive *= 1.0 - d
    return total
