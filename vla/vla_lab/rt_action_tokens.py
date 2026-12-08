"""RT-1 / RT-2 action tokens in NumPy: continuous robot actions <-> 256 integer bins <-> a text string.

A language model can only write tokens. RT-2 writes a robot action as 8 integers:
terminate, dx, dy, dz, droll, dpitch, dyaw, gripper. Each continuous value is cut into 256 equal bins.
RT-1 writes one robot step as 11 tokens: 1 mode token, 7 arm and gripper tokens, 3 base tokens.

Sources:
  RT-1 code (Apache-2.0, Copyright 2022 Google LLC): third_party/robotics_transformer/tokenizers/action_tokenizer.py
    tokenize   lines 119-123: clip to [min, max], scale to [0, 1], multiply by (vocab_size - 1), cast to int32 (floor).
    detokenize lines 151-153: token / (vocab_size - 1) * (max - min) + min.
    int32 actions (the RT-1 mode): lines 109-117 (one-hot -> argmax), lines 137-146 (token >= classes -> class 0).
  RT-1 checkpoint spec: third_party/robotics_transformer/trained_checkpoints/rt1main/policy_specs.pbtxt:233-395.
  RT-1 mode meaning: third_party/open_x_embodiment/models/rt1.py:265-269 (0 terminate, 1 arm + gripper, 2 base).
  RT-2 paper (arXiv 2307.15818, Sec. 3.2, p. 5-6): 8 integers, 256 bins for the 7 continuous dimensions; the action
    string "terminate dx dy dz drx dry drz gripper"; decoding is restricted to action tokens.
Ours: NumPy port, the string format helpers, per-dimension bounds from dataset percentiles (RT-1 uses fixed specs).

Arithmetic. The RT-1 code computes in float32, and so does this port. Two modes give the two results of TensorFlow:
  mode="eager"  the formula as written. Equal to the RT-1 tokenizer in eager TensorFlow, for any bounds.
  mode="graph"  the formula that TensorFlow runs inside tf.function and inside the released SavedModels. Grappler
                constant folding changes x / c into x * (1 / c) and merges constant factors. Near a bin edge, this
                can give the neighbor token (one lower or one higher), and a decoded value can differ by one float32
                step of (high - low).
Limit of mode="graph": it equals tf.function for scalar bounds (the released RT-1 spec) and for bounds with up to
7 entries. For 8 or more entries, TensorFlow 2.11.1 computes 1 / c on the CPU with a vector kernel that is not exact,
and its result depends on the CPU. This port computes 1 / c exactly, so a few tokens next to a bin edge can differ.
integrations/robotics_transformer/tests/test_action_tokens_parity.py checks both modes bit for bit against the RT-1
code in TensorFlow 2.11.1, and it checks this limit. integrations/robotics_transformer/checkpoint_infer.py checks
mode="graph" against the actions of the released checkpoints.
"""

from __future__ import annotations

import numpy as np

VOCAB = 256  # RT-1: TransformerNetwork default (transformer_network.py:40) and configs/transformer_mixin.gin:16; RT-2 p. 5
MODES = ("eager", "graph")

# RT-1 checkpoint action spec (policy_specs.pbtxt:233-395, the same file in the three checkpoint folders).
# name: (size, low, high). low and high are None for the int32 one-hot mode.
RT1_ACTION_SPEC = {
    "terminate_episode": (3, None, None),
    "world_vector": (3, -1.0, 1.0),
    "rotation_delta": (3, -1.5707964, 1.5707964),
    "gripper_closedness_action": (1, -1.0, 1.0),
    "base_displacement_vertical_rotation": (1, -3.1415927, 3.1415927),
    "base_displacement_vector": (2, -1.0, 1.0),
}
# Token order of the released checkpoints. The repository does not record it (configs/transformer_mixin.gin:20 uses
# the undefined macro %ACTION_ORDER). This order reproduces the SavedModel actions exactly:
# integrations/robotics_transformer/results/infer_*.json, key token_parity.
RT1_ACTION_ORDER = (
    "terminate_episode",
    "world_vector",
    "rotation_delta",
    "gripper_closedness_action",
    "base_displacement_vertical_rotation",
    "base_displacement_vector",
)
RT1_TOKENS_PER_STEP = 11  # 1 mode + 3 + 3 + 1 + 1 + 2
RT1_MODE_TERMINATE, RT1_MODE_ARM, RT1_MODE_BASE = 0, 1, 2


def _f32(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def _check_mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")


def tokenize(action: np.ndarray, low, high, vocab: int = VOCAB, mode: str = "eager") -> np.ndarray:
    """RT-1 action_tokenizer.py:119-123 in float32. Values outside [low, high] are clipped. Floor, not round (tf.cast).

    high must be greater than low after the cast to float32. Otherwise the formula divides by zero (ValueError).
    """
    _check_mode(mode)
    lo, hi = _f32(low), _f32(high)
    if np.any(hi <= lo):
        raise ValueError(f"high must be greater than low in float32, got low={lo.tolist()}, high={hi.tolist()}")
    a = np.clip(_f32(action), lo, hi)
    if mode == "eager":
        scaled = ((a - lo) / (hi - lo)) * np.float32(vocab - 1)
    else:  # tf.function: (a - lo) * (1 / (hi - lo)) * 255, with the two constants folded into one
        scaled = (a - lo) * ((np.float32(1) / (hi - lo)) * np.float32(vocab - 1))
    return scaled.astype(np.int32)


def detokenize(tokens: np.ndarray, low, high, vocab: int = VOCAB, mode: str = "eager") -> np.ndarray:
    """RT-1 action_tokenizer.py:151-153 in float32: token / (vocab - 1) * (high - low) + low."""
    _check_mode(mode)
    lo, hi = _f32(low), _f32(high)
    t = np.asarray(tokens).astype(np.float32)
    if mode == "eager":
        return (t / np.float32(vocab - 1)) * (hi - lo) + lo
    # tf.function: t * (1 / 255) * (hi - lo) + lo, with the two constants folded into one
    return t * ((np.float32(1) / np.float32(vocab - 1)) * (hi - lo)) + lo


def max_round_trip_error(low: np.ndarray, high: np.ndarray, vocab: int = VOCAB) -> np.ndarray:
    """Floor quantization loses up to one bin width per dimension: (high - low) / (vocab - 1)."""
    return (np.asarray(high) - np.asarray(low)) / (vocab - 1)


def onehot_tokenize(onehot: np.ndarray) -> np.ndarray:
    """An int32 action (one-hot) -> one token, its argmax (action_tokenizer.py:112-117). The entries must sum to 1."""
    a = np.asarray(onehot)
    if not np.all(a.sum(axis=-1) == 1):
        raise ValueError(f"a one-hot action must sum to 1, got {a.tolist()}")
    return np.argmax(a, axis=-1)[..., None].astype(np.int32)


def onehot_detokenize(token: np.ndarray, classes: int) -> np.ndarray:
    """One token -> a one-hot int32 action (action_tokenizer.py:137-146). A token >= classes gives class 0."""
    t = np.asarray(token)
    t = np.where(t >= classes, 0, t)  # "A poor model may output tokens outside the allowed range"
    return (t[..., None] == np.arange(classes)).astype(np.int32)  # tf.one_hot: a negative token gives all zeros


def rt1_tokenize(action: dict, vocab: int = VOCAB, mode: str = "eager") -> np.ndarray:
    """One RT-1 action dict -> [..., 11] int32 tokens in RT1_ACTION_ORDER (action_tokenizer.py:103-127)."""
    tokens = []
    for name in RT1_ACTION_ORDER:
        size, low, high = RT1_ACTION_SPEC[name]
        a = np.asarray(action[name])
        if a.shape[-1] != size:
            raise ValueError(f"{name}: last axis must have size {size}, got shape {a.shape}")
        tokens.append(onehot_tokenize(a) if low is None else tokenize(a, low, high, vocab, mode))
    return np.concatenate(tokens, axis=-1)


def rt1_detokenize(tokens: np.ndarray, vocab: int = VOCAB, mode: str = "eager") -> dict:
    """[..., 11] RT-1 tokens -> action dict (action_tokenizer.py:129-157). A mode token >= 3 decodes to class 0."""
    tokens = np.asarray(tokens)
    if tokens.shape[-1] != RT1_TOKENS_PER_STEP:
        raise ValueError(f"RT-1 uses {RT1_TOKENS_PER_STEP} tokens for each step, got shape {tokens.shape}")
    action, i = {}, 0
    for name in RT1_ACTION_ORDER:
        size, low, high = RT1_ACTION_SPEC[name]
        if low is None:
            action[name] = onehot_detokenize(tokens[..., i], size)
            i += 1
        else:
            action[name] = detokenize(tokens[..., i : i + size], low, high, vocab, mode)
            i += size
    return action


def to_text(terminate: int, tokens: np.ndarray) -> str:
    """RT-2 p. 5-6: "terminate dx dy dz drx dry drz gripper", space separated integers.

    The terminate flag is our convention for RT-2 strings: 0 = continue, 1 = terminate. RT-2 does not define the values.
    It is not the RT-1 mode token, where 0 = terminate (RT1_MODE_TERMINATE).
    """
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
    """Per-dimension bounds from the q and 100-q percentiles of a dataset (ours; OpenVLA-style practice).

    A dimension with one value (or a range that float32 cannot hold) gets a small range above low. tokenize() computes
    in float32, so the padding is at least 4 float32 steps of low. A padding of 1e-6 alone is lost for |low| >= 32.
    """
    a = np.asarray(actions, dtype=np.float64)
    low, high = np.percentile(a, q, axis=0), np.percentile(a, 100 - q, axis=0)
    pad = np.maximum(1e-6, 4 * np.abs(np.spacing(np.abs(low).astype(np.float32))).astype(np.float64))
    return low, np.where(high.astype(np.float32) > low.astype(np.float32), high, low + pad)
