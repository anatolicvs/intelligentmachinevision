"""Open-loop action prediction: compare the action chunk of a policy with the actions a human recorded.

Plain words. A robot dataset stores, for each frame, what the cameras saw and what the operator did next.
Open-loop evaluation gives one stored frame to the policy and compares its answer with the stored actions.
The robot never moves. So the number is a prediction error, not a success rate: a small error does not prove
that the policy solves the task, because on a real robot each small error changes the next image.

This module holds the parts that need no model and no GPU, so the tests run in the default pixi environment:
  frame sampling, the two trivial baselines, the wrong-instruction control, the idle rule of openpi,
  the error tables, and a confidence interval over episodes.

Sources:
  Action space of the DROID policies: 7 joint velocities and 1 gripper position at 15 Hz
    (third_party/openpi/docs/norm_stats.md:69, third_party/openpi/examples/droid/main.py:79-80).
  Idle rule: third_party/openpi/examples/droid/compute_droid_nonidle_ranges.py:1-14 (the text) and :56-98 (the code).
    `droid_nonidle_mask` is our NumPy version of that rule. openpi uses it to pick the training frames.
  Percentile bootstrap: B. Efron and R. Tibshirani (1993), "An Introduction to the Bootstrap", chapter 13.
Ours: everything else, including the choice to resample episodes (not frames), because frames of one episode are alike.
"""

from __future__ import annotations

import numpy as np

JOINTS = slice(0, 7)   # action dimensions 0-6: joint velocities
GRIPPER = 7            # action dimension 7: gripper position, 0 = open, 1 = closed


def sample_frames(n_frames: int, horizon: int, per_episode: int) -> list[int]:
    """Evenly spaced frame indices t with 1 <= t <= n_frames - horizon.

    t >= 1: the baseline "repeat the last recorded action" needs action t - 1.
    t + horizon <= n_frames: the full recorded chunk exists, so no padding enters the error.
    """
    first, last = 1, n_frames - horizon
    if per_episode < 1 or last < first:
        return []
    count = min(per_episode, last - first + 1)
    return sorted({int(round(x)) for x in np.linspace(first, last, count)})


def recorded_chunk(actions: np.ndarray, t: int, horizon: int) -> np.ndarray:
    """The actions that the operator sent at steps t .. t + horizon - 1. Shape (horizon, dim)."""
    if t < 0 or t + horizon > len(actions):
        raise ValueError("the chunk leaves the episode")
    return np.asarray(actions[t:t + horizon], dtype=np.float64)


def baseline_zero(horizon: int, dim: int) -> np.ndarray:
    """Trivial baseline 1: do nothing. Zero joint velocity, gripper at 0 (open)."""
    return np.zeros((horizon, dim))


def baseline_repeat_last(actions: np.ndarray, t: int, horizon: int) -> np.ndarray:
    """Trivial baseline 2: repeat the last action that was recorded before frame t for the whole chunk."""
    if t < 1:
        raise ValueError("no action before frame 0")
    return np.repeat(np.asarray(actions[t - 1], dtype=np.float64)[None], horizon, axis=0)


def wrong_instruction_index(instructions: list[str]) -> list[int]:
    """For each episode i, the index of the next episode (cyclic) whose instruction text differs.

    The control "wrong instruction" gives episode i the instruction of episode result[i].
    """
    key = [" ".join(s.lower().split()) for s in instructions]
    out = []
    for i in range(len(key)):
        for step in range(1, len(key)):
            j = (i + step) % len(key)
            if key[j] != key[i]:
                out.append(j)
                break
        else:
            raise ValueError("all instructions are equal: no wrong instruction exists")
    return out


def droid_nonidle_mask(joint_velocity: np.ndarray, min_idle_len: int = 7, min_non_idle_len: int = 16,
                       filter_last_n: int = 10) -> np.ndarray:
    """Frames that openpi's DROID training recipe samples. True = kept.

    Rule (openpi, compute_droid_nonidle_ranges.py): a step is idle if no joint velocity differs from the step
    before by 1e-3 or more. Drop each run of at least `min_idle_len` idle steps. Of what is left, keep each run
    of at least `min_non_idle_len` steps and cut its last `filter_last_n` steps.
    """
    v = np.asarray(joint_velocity, dtype=np.float64)
    n = len(v)
    if n == 0:
        return np.zeros(0, dtype=bool)
    idle = np.concatenate([[False], np.all(np.abs(v[1:] - v[:-1]) < 1e-3, axis=1)])

    def runs(flag: np.ndarray) -> list[tuple[int, int]]:
        edge = np.diff(np.concatenate([[False], flag, [False]]).astype(int))
        return list(zip(np.where(edge == 1)[0].tolist(), np.where(edge == -1)[0].tolist()))

    keep = np.ones(n, dtype=bool)
    for start, end in runs(idle):
        if end - start >= min_idle_len:
            keep[start:end] = False
    out = np.zeros(n, dtype=bool)
    for start, end in runs(keep):
        if end - start >= min_non_idle_len:
            out[start:max(start, end - filter_last_n)] = True
    return out


def abs_error(predicted: np.ndarray, recorded: np.ndarray) -> np.ndarray:
    """Absolute error for each step and dimension. Both inputs have the shape (horizon, dim)."""
    predicted, recorded = np.asarray(predicted, dtype=np.float64), np.asarray(recorded, dtype=np.float64)
    if predicted.shape != recorded.shape:
        raise ValueError(f"shape mismatch: {predicted.shape} against {recorded.shape}")
    return np.abs(predicted - recorded)


def gripper_agreement(predicted: np.ndarray, recorded: np.ndarray, threshold: float = 0.5) -> float:
    """Share of steps where the predicted and the recorded gripper command are on the same side of the threshold.

    openpi's DROID client makes the gripper command binary at 0.5 (examples/droid/main.py:140-146).
    """
    return float(np.mean((np.asarray(predicted)[:, GRIPPER] > threshold) == (np.asarray(recorded)[:, GRIPPER] > threshold)))


def episode_means(values: np.ndarray, episode: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average the rows of `values` (frames x ...) within each episode. Returns (episode ids, means)."""
    values, episode = np.asarray(values, dtype=np.float64), np.asarray(episode)
    ids = np.unique(episode)
    return ids, np.stack([values[episode == e].mean(axis=0) for e in ids])


def bootstrap_ci(per_episode: np.ndarray, confidence: float = 0.95, resamples: int = 10_000, seed: int = 0) -> dict:
    """Mean over episodes with a percentile-bootstrap interval. Episodes are the resampling unit.

    `per_episode` has one row for each episode; further axes (for example action dimensions) are kept.
    Returns {"mean", "low", "high", "episodes"} with arrays of the row shape (floats for 1-D input).
    """
    x = np.asarray(per_episode, dtype=np.float64)
    n = len(x)
    if n < 2:
        raise ValueError("need at least 2 episodes")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, n, (resamples, n))].mean(axis=1)  # (resamples, ...): one mean for each resample
    tail = 100.0 * (1.0 - confidence) / 2.0
    low, high = np.percentile(means, [tail, 100.0 - tail], axis=0)
    mean = x.mean(axis=0)

    def plain(a):
        return float(a) if np.ndim(a) == 0 else np.asarray(a).tolist()

    return {"mean": plain(mean), "low": plain(low), "high": plain(high), "episodes": int(n)}


def paired_difference(a: np.ndarray, b: np.ndarray, **kwargs) -> dict:
    """Interval of mean(a - b) over episodes; both arrays hold one value for each episode, in the same order.

    "distinguishable" is True when the interval excludes 0. This is the same decision rule as in lesson A.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("need two 1-D arrays of the same length")
    out = bootstrap_ci(a - b, **kwargs)
    out["distinguishable"] = bool(out["low"] > 0.0 or out["high"] < 0.0)
    return out
