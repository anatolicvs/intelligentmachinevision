"""Two algorithms of the GR00T track in NumPy, each next to the upstream line that it copies.

1. Flow matching of the GR00T N1.7 action head (Isaac-GR00T 23ace64, gr00t/model/gr00t_n1d7/gr00t_n1d7.py):
   training picks a time t, mixes noise and the true action chunk, and the network learns the velocity
   (actions - noise). Inference starts at noise and takes 4 Euler steps along the predicted velocity.
2. The release-timing rule of urdf2vla's data gate (src/urdf2vla/gr00t/episodes.py, gripper_timing): the last
   gripper change of an episode must fall into the first execution_horizon steps of at least one training sample,
   or the model never learns to open the gripper as an executed action.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

# values of config.json of nvidia/GR00T-N1.7-DROID (revision 113eb58)
NOISE_BETA_ALPHA = 1.5
NOISE_BETA_BETA = 1.0
NOISE_S = 0.999
NUM_TIMESTEP_BUCKETS = 1000
NUM_INFERENCE_TIMESTEPS = 4


def sample_time(rng: np.random.Generator, n: int, alpha: float = NOISE_BETA_ALPHA, beta: float = NOISE_BETA_BETA,
                s: float = NOISE_S) -> np.ndarray:
    """gr00t_n1d7.py:156-159. t = 0 is pure noise, t = 1 is the true chunk. Beta(1.5, 1) puts more samples near t = 0."""
    return (1.0 - rng.beta(alpha, beta, n)) * s


def training_pair(actions: np.ndarray, noise: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """gr00t_n1d7.py:220-221: the network input (noisy chunk) and the regression target (velocity)."""
    tt = t[:, None, None]
    return (1.0 - tt) * noise + tt * actions, actions - noise


def time_bucket(t: np.ndarray, buckets: int = NUM_TIMESTEP_BUCKETS) -> np.ndarray:
    """gr00t_n1d7.py:224: the action encoder gets t as an integer 0..buckets-1."""
    return (t * buckets).astype(np.int64)


def euler_sample(velocity: Callable[[np.ndarray, float], np.ndarray], noise: np.ndarray,
                 steps: int = NUM_INFERENCE_TIMESTEPS) -> np.ndarray:
    """gr00t_n1d7.py:341-421 without the model: x <- x + dt * v(x, t) for t = 0, 1/N, ..., (N-1)/N."""
    x, dt = noise.copy(), 1.0 / steps
    for k in range(steps):
        x = x + dt * velocity(x, k / steps)
    return x


def last_change(values: np.ndarray, threshold: float = 0.5) -> int | None:
    """Step of the last open/close switch of a gripper command (episodes.py:19-23)."""
    v = np.asarray(values, dtype=np.float64).reshape(-1) >= threshold
    idx = np.nonzero(v[1:] != v[:-1])[0]
    return int(idx[-1] + 1) if len(idx) else None


def release_learnable(n: int, change: int, horizon: int, padded: bool, execution_horizon: int = 16) -> bool:
    """True when some training sample starts at most execution_horizon - 1 steps before the change.

    Isaac-GR00T takes samples only where a full chunk of `horizon` steps fits. Without padding the last sample starts
    at n - horizon. hold_tail adds horizon - 1 copies of the last frame, so the last sample starts at n - 1.
    """
    last_start = n + (horizon - 1 if padded else 0) - horizon
    return change - last_start < execution_horizon
