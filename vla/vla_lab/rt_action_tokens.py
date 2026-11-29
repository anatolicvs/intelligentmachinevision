"""RT-1 / RT-2 action tokens in NumPy: continuous robot actions <-> 256 integer bins <-> a text string.

Plain words. A language model can only write tokens. RT-2 writes a robot action as 8 integers:
terminate, dx, dy, dz, droll, dpitch, dyaw, gripper. Each continuous value is cut into 256 equal bins.

Sources:
  RT-1 code (Apache-2.0): third_party/robotics_transformer/tokenizers/action_tokenizer.py
    tokenize   lines 119-123: clip to [min, max], scale to [0, 1], multiply by (vocab_size - 1), cast to int32 (floor).
    detokenize lines 151-153: token / (vocab_size - 1) * (max - min) + min.
  RT-2 paper (research/rt2_2307.15818.pdf, Sec. 3.2, p. 5-6): 8 integers, 256 bins for the 7 continuous
    dimensions; the action string "terminate dx dy dz drx dry drz gripper"; decoding is restricted to action tokens.
Ours: NumPy port, the string format helpers, per-dimension bounds from dataset percentiles (RT-1 uses fixed specs).
"""

from __future__ import annotations

import numpy as np

VOCAB = 256  # RT-1 tokenizer default vocab_size in configs; RT-2 p. 5: 256 bins


def tokenize(action: np.ndarray, low: np.ndarray, high: np.ndarray, vocab: int = VOCAB) -> np.ndarray:
    """RT-1 action_tokenizer.py:119-123. Values outside [low, high] are clipped. Floor, not round (tf.cast)."""
    a = np.clip(np.asarray(action, dtype=np.float64), low, high)
    unit = (a - low) / (high - low)
    return (unit * (vocab - 1)).astype(np.int64)


def detokenize(tokens: np.ndarray, low: np.ndarray, high: np.ndarray, vocab: int = VOCAB) -> np.ndarray:
    """RT-1 action_tokenizer.py:151-153."""
    return np.asarray(tokens, dtype=np.float64) / (vocab - 1) * (high - low) + low


def max_round_trip_error(low: np.ndarray, high: np.ndarray, vocab: int = VOCAB) -> np.ndarray:
    """Floor quantization loses up to one bin width per dimension: (high - low) / (vocab - 1)."""
    return (np.asarray(high) - np.asarray(low)) / (vocab - 1)


def to_text(terminate: int, tokens: np.ndarray) -> str:
    """RT-2 p. 5-6: "terminate dx dy dz drx dry drz gripper", space separated integers."""
    return " ".join(str(int(v)) for v in [terminate, *np.asarray(tokens).tolist()])


def from_text(text: str, n_dims: int = 7, vocab: int = VOCAB):
    """Parse an action string. Like RT-2's restricted decoding, reject anything that is not a valid action."""
    parts = text.strip().split()
    if len(parts) != n_dims + 1 or not all(p.isdigit() for p in parts):
        raise ValueError(f"not an action string: {text!r}")
    vals = [int(p) for p in parts]
    if vals[0] not in (0, 1) or any(v >= vocab for v in vals[1:]):
        raise ValueError(f"token out of range: {text!r}")
    return vals[0], np.array(vals[1:], dtype=np.int64)


def bounds_from_data(actions: np.ndarray, q: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Per-dimension bounds from the q and 100-q percentiles of a dataset (ours; OpenVLA-style practice)."""
    a = np.asarray(actions, dtype=np.float64)
    low, high = np.percentile(a, q, axis=0), np.percentile(a, 100 - q, axis=0)
    return low, np.where(high > low, high, low + 1e-6)
