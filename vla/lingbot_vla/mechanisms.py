"""The mechanisms of LingBot-VLA in NumPy, one function for each, small enough to read.

Each function names the upstream lines that it re-implements. Upstream: third_party/lingbot-vla, commit 4eb34b7,
Apache-2.0 (Robbyant Team). We wrote these functions from the upstream code and the paper (arXiv 2601.18692);
no upstream file is copied. The tests compare them with the upstream functions where those import without a GPU.

Paths in the citations:
    M   lingbotvla/models/vla/pi0/modeling_lingbot_vla.py
    U   lingbotvla/models/vla/pi0/utils.py
    T   lingbotvla/data/vla_data/transform.py
    D   lingbotvla/data/vla_data/utils.py

Time convention of the code (M:1691-1692): time 1 is noise, time 0 is the action chunk.
The paper (section 4.1, eq. 3-4) counts the other way: s = 1 - time.
"""

from __future__ import annotations

import math

import numpy as np

# ------------------------------------------------------------------------------------------------ sizes

QWEN_PATCH = 14          # Qwen2.5-VL vision patch (M:966)
QWEN_MERGE = 2           # 2 x 2 patches become one token (M:967)
IMAGE_SIZE = 224         # resize_imgs_with_padding (configs, lingbotvla_cli.yaml)
TOKENIZER_MAX_LENGTH = 72
CHUNK = 50               # chunk_size and n_action_steps (checkpoint config.json)
MAX_DIM = 75             # max_action_dim and max_state_dim (checkpoint config.json)
DEPTH_QUERIES = 8        # num_task_tokens of the depth config (configs/vla/robotwin_load20000h_depth.yaml)


def vision_tokens(height: int = IMAGE_SIZE, width: int = IMAGE_SIZE, patch: int = QWEN_PATCH,
                  merge: int = QWEN_MERGE) -> dict:
    """Patches and tokens of one camera image. 224 x 224 gives 16 x 16 patches and 8 x 8 = 64 tokens (M:1197, 1202-1206)."""
    if height % (patch * merge) or width % (patch * merge):
        raise ValueError("height and width must be multiples of patch * merge")
    grid_h, grid_w = height // patch, width // patch
    return {"patches": grid_h * grid_w, "tokens": (grid_h // merge) * (grid_w // merge),
            "patch_values": 3 * 2 * patch * patch}  # 3 colors x 2 frames x 14 x 14 = 1176 numbers for each patch


def sequence_layout(views: int = 3, text: int = TOKENIZER_MAX_LENGTH, chunk: int = CHUNK, depth_queries: int = 0,
                    tokens_per_view: int | None = None) -> dict:
    """Token counts of one call: prefix [images, depth queries, text], suffix [state, actions] (M:1588-1593, 1651)."""
    per_view = vision_tokens()["tokens"] if tokens_per_view is None else tokens_per_view
    prefix = views * per_view + views * depth_queries + text
    return {"image": views * per_view, "queries": views * depth_queries, "text": text, "prefix": prefix,
            "suffix": 1 + chunk, "total": prefix + 1 + chunk}


# ------------------------------------------------------------------------------------------------ masks

def make_att_2d_masks(pad_masks: np.ndarray, att_masks: np.ndarray) -> np.ndarray:
    """allowed[b, i, j]: token i can read token j (U:65-95, from big_vision).

    att_masks marks with 1 the tokens that start a new block. A token reads every real token whose block number,
    the cumulative sum of att_masks, is not larger than its own.
    """
    pad_masks = np.asarray(pad_masks, dtype=bool)
    att_masks = np.asarray(att_masks)
    if pad_masks.ndim != 2 or att_masks.ndim != 2:
        raise ValueError("pad_masks and att_masks must be [batch, tokens]")
    block = np.cumsum(att_masks.astype(np.int64), axis=1)
    allowed = block[:, None, :] <= block[:, :, None]
    real = pad_masks[:, None, :] & pad_masks[:, :, None]
    return allowed & real


def block_flags(prefix: int, chunk: int, vlm_causal: bool = False) -> np.ndarray:
    """att_masks of one call: the prefix is one block (M:1595-1605), the state starts a block, the first action
    starts the next block (M:1660-1662). So three blocks: [images, text], [state], [actions]."""
    flags = np.zeros(prefix + 1 + chunk, dtype=np.int64)
    if vlm_causal:
        flags[:prefix] = 1
    flags[prefix] = 1
    flags[prefix + 1] = 1
    return flags


def depth_query_mask(allowed: np.ndarray, image_tokens_per_view: int, queries_per_view: int, prefix: int,
                     view_present: np.ndarray, views: int = 3) -> np.ndarray:
    """Mask rules of the depth queries (M:1830-1849). allowed [B, N, N] comes from make_att_2d_masks.

    Images and text cannot read the queries. A query reads only the image tokens of its own view and the queries
    of its own view. The rows of the suffix are not changed: state and action tokens read all queries.
    """
    out = np.array(allowed, dtype=bool, copy=True)
    view_present = np.asarray(view_present, dtype=bool).reshape(out.shape[0], views)
    q0 = views * image_tokens_per_view
    q1 = q0 + views * queries_per_view
    out[:, :q0, q0:q1] = False          # image tokens do not read queries
    out[:, q1:prefix, q0:q1] = False    # text tokens do not read queries
    out[:, q0:q1, :] = False            # queries: start from nothing
    for v in range(views):
        rows = slice(q0 + v * queries_per_view, q0 + (v + 1) * queries_per_view)
        own_image = slice(v * image_tokens_per_view, (v + 1) * image_tokens_per_view)
        for b in np.flatnonzero(view_present[:, v]):
            out[b, rows, own_image] = True
            out[b, rows, rows] = True
    return out


def positions(pad_masks: np.ndarray) -> np.ndarray:
    """Rotary positions: cumsum(pad) - 1 over the joint sequence (M:1709). Padded text does not move the actions."""
    return np.cumsum(np.asarray(pad_masks, dtype=np.int64), axis=1) - 1


def apply_rope(x: np.ndarray, pos: np.ndarray, max_wavelength: float = 10_000.0) -> np.ndarray:
    """Rotary embedding of x [B, L, H, D] at the positions pos [B, L] (U:177-206). One 1D rotation, base 10,000.

    The first half and the second half of each head turn as one pair: x1 cos - x2 sin, x2 cos + x1 sin.
    """
    x = np.asarray(x, dtype=np.float64)
    half = x.shape[-1] // 2
    timescale = max_wavelength ** ((2.0 / x.shape[-1]) * np.arange(half))
    radians = np.asarray(pos, dtype=np.float64)[..., None] / timescale      # [B, L, half]
    sin, cos = np.sin(radians)[..., None, :], np.cos(radians)[..., None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


# ------------------------------------------------------------------------------------------------ time

def sinusoidal_time(time: np.ndarray, dim: int, min_period: float = 4e-3, max_period: float = 4.0) -> np.ndarray:
    """Sine and cosine features of the flow time (U:33-56, called at M:1624-1630)."""
    if dim % 2:
        raise ValueError("dim must be even")
    time = np.atleast_1d(np.asarray(time, dtype=np.float64))
    fraction = np.linspace(0.0, 1.0, dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    angle = 2.0 * math.pi / period[None, :] * time[:, None]
    return np.concatenate([np.sin(angle), np.cos(angle)], axis=1)


def sample_beta_upstream(alpha: float, beta: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """The draw of U:59-62: U**(1/alpha) / (U**(1/alpha) + V**(1/beta)). Joehnk's method without its rejection step.

    It is not Beta(alpha, beta). For alpha 1.5 and beta 1 the mean is about 0.558, not 0.6 (tests and results).
    """
    g1 = rng.random(n) ** (1.0 / alpha)
    g2 = rng.random(n) ** (1.0 / beta)
    return g1 / (g1 + g2)


def sample_beta_joehnk(alpha: float, beta: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Joehnk's method with the rejection step: keep a pair only when g1 + g2 <= 1. This is Beta(alpha, beta)."""
    out = np.empty(0)
    while out.size < n:
        g1 = rng.random(2 * n) ** (1.0 / alpha)
        g2 = rng.random(2 * n) ** (1.0 / beta)
        keep = g1 + g2 <= 1.0
        out = np.concatenate([out, g1[keep] / (g1[keep] + g2[keep])])
    return out[:n]


def training_time(n: int, rng: np.random.Generator, exact_beta: bool = False) -> np.ndarray:
    """Flow time of a training sample: beta * 0.999 + 0.001 (M:1544-1547). Time 1 is noise."""
    draw = sample_beta_joehnk if exact_beta else sample_beta_upstream
    return draw(1.5, 1.0, n, rng) * 0.999 + 0.001


# ------------------------------------------------------------------------------------------------ flow matching

def noisy_chunk(actions: np.ndarray, noise: np.ndarray, time) -> np.ndarray:
    """x_t = time * noise + (1 - time) * actions (M:1691). time has one value for each sample."""
    t = np.asarray(time, dtype=np.float64).reshape(-1, *([1] * (np.ndim(actions) - 1)))
    return t * noise + (1.0 - t) * actions


def flow_target(actions: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """u_t = noise - actions (M:1692): the direction from the chunk to the noise. The paper writes A - eps."""
    return noise - actions


def flow_loss(velocity: np.ndarray, target: np.ndarray, joint_mask: np.ndarray | None = None,
              kind: str = "L1_fm") -> float:
    """Loss of the action expert (M:1737-1740 and the mask of M:1425-1431).

    kind 'fm' is the squared error of the paper (eq. 4) and the default of the code; 'L1_fm' is the absolute
    error that the RoboTwin configs set (loss_type: L1_fm). joint_mask [B, D] keeps only the real numbers of
    each robot.
    """
    diff = np.asarray(velocity, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    per = diff**2 if kind == "fm" else np.abs(diff) if kind == "L1_fm" else None
    if per is None:
        raise ValueError("kind must be 'fm' or 'L1_fm'")
    if joint_mask is None:
        return float(per.mean())
    keep = np.broadcast_to(np.asarray(joint_mask, dtype=bool)[:, None, :], per.shape)
    return float(per[keep].mean())


def euler_sample(velocity_fn, noise: np.ndarray, num_steps: int = 10, return_path: bool = False):
    """From noise at time 1 to a chunk at time 0 (M:1779-1793): x <- x + dt v, dt = -1 / num_steps."""
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1")
    dt = -1.0 / num_steps
    x, t = np.array(noise, dtype=np.float64), 1.0
    path, times = [x.copy()], [t]
    while t >= -dt / 2:
        x = x + dt * velocity_fn(x, t)
        t = t + dt
        path.append(x.copy())
        times.append(t)
    if return_path:
        return x, np.stack(path), np.array(times)
    return x


def ideal_velocity(x: np.ndarray, time: float, demos: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """The velocity that the flow loss with squared error learns for a finite set of demonstration chunks.

    E[noise - A | x_t = x] with x_t = t noise + (1 - t) A: a softmax over the demos. Same field as section 7 of
    fundamentals/flow_matching, in the time of the code. x [D] or [B, D]; demos [K, D].
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    t = float(np.clip(time, 1e-4, 1.0))
    demos = np.asarray(demos, dtype=np.float64)
    logw = -np.sum((x[:, None, :] - (1.0 - t) * demos[None]) ** 2, axis=-1) / (2.0 * t * t)
    if weights is not None:
        logw = logw + np.log(np.asarray(weights, dtype=np.float64))[None]
    logw -= logw.max(axis=1, keepdims=True)
    w = np.exp(logw)
    w /= w.sum(axis=1, keepdims=True)
    mean_action = w @ demos
    return (x - mean_action) / t     # noise = (x - (1 - t) A) / t, so noise - A = (x - A) / t


# ------------------------------------------------------------------------------------------------ norms

def rms_norm(h: np.ndarray, weight: np.ndarray | None = None, eps: float = 1e-6) -> np.ndarray:
    """RMSNorm of Qwen2 (M:227-243)."""
    h = np.asarray(h, dtype=np.float64)
    out = h / np.sqrt(np.mean(h**2, axis=-1, keepdims=True) + eps)
    return out if weight is None else out * weight


def ada_rms_norm(h: np.ndarray, cond: np.ndarray, weight: np.ndarray, gamma_w: np.ndarray, gamma_b: np.ndarray,
                 beta_w: np.ndarray, beta_b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """AdaRMSNorm, RMSNorm with a time-dependent scale and shift (M:1043-1076):

        (1 + gamma(cond)) * weight * rms(h) + beta(cond),  gamma and beta linear layers.

    h [B, L, W], cond [B, C], gamma_w and beta_w [C, W]. With the zero start of M:1055-1058 it is RMSNorm.
    """
    gamma = (np.asarray(cond) @ gamma_w + gamma_b)[:, None, :]
    beta = (np.asarray(cond) @ beta_w + beta_b)[:, None, :]
    return (1.0 + gamma) * rms_norm(h, weight, eps) + beta


# ------------------------------------------------------------------------------------------------ data

def normalize(value: np.ndarray, stats: dict, kind: str) -> np.ndarray:
    """Normalizer.normalize (T:41-70): 'bounds_99' maps q01..q99 to -1..1, 'meanstd' gives z-scores."""
    value = np.asarray(value, dtype=np.float64)
    if kind == "bounds_99":
        low, high = np.asarray(stats["q01"]), np.asarray(stats["q99"])
        return (value - low) / (high - low + 1e-6) * 2.0 - 1.0
    if kind == "meanstd":
        return (value - np.asarray(stats["mean"])) / (np.asarray(stats["std"]) + 1e-6)
    if kind == "minmax":
        low, high = np.asarray(stats["min"]), np.asarray(stats["max"])
        return (value - low) / (high - low + 1e-6) * 2.0 - 1.0
    if kind == "identity":
        return value
    raise ValueError(kind)


def unnormalize(value: np.ndarray, stats: dict, kind: str) -> np.ndarray:
    """Normalizer.unnormalize (T:72-110), the way back to robot units."""
    value = np.asarray(value, dtype=np.float64)
    if kind == "bounds_99":
        low, high = np.asarray(stats["q01"]), np.asarray(stats["q99"])
        return (value + 1.0) / 2.0 * (high - low + 1e-6) + low
    if kind == "meanstd":
        return value * (np.asarray(stats["std"]) + 1e-6) + np.asarray(stats["mean"])
    if kind == "minmax":
        low, high = np.asarray(stats["min"]), np.asarray(stats["max"])
        return (value + 1.0) / 2.0 * (high - low + 1e-6) + low
    if kind == "identity":
        return value
    raise ValueError(kind)


def pack_unified(groups: dict, joints_max_dim: dict, max_dim: int = MAX_DIM, chunk: int | None = None):
    """The unified action space (D:306-348 and T:209-235).

    joints_max_dim lists the named joint groups in a fixed order with the slot size of each, for example
    {'arm.position': 14, 'effector.position': 2}. groups holds the values of this robot, by group name.
    Each group is padded to its slot; the slots follow each other; the whole vector is padded to max_dim.
    A missing group gives a slot of zeros. joint_mask marks the real numbers. Returns (vector, joint_mask).
    """
    parts, mask_parts = [], []
    lead = None
    for name, slot in joints_max_dim.items():
        if name in groups:
            value = np.asarray(groups[name], dtype=np.float64)
            if value.shape[-1] > slot:
                raise ValueError(f"{name} has {value.shape[-1]} numbers, slot {slot}")
            lead = value.shape[:-1]
            parts.append(np.concatenate([value, np.zeros(value.shape[:-1] + (slot - value.shape[-1],))], axis=-1))
            mask_parts.append(np.r_[np.ones(value.shape[-1], bool), np.zeros(slot - value.shape[-1], bool)])
        else:
            parts.append(None)
            mask_parts.append(np.zeros(slot, bool))
    lead = (chunk,) if lead is None and chunk else (lead or ())
    parts = [np.zeros(lead + (slot,)) if p is None else p for p, slot in zip(parts, joints_max_dim.values())]
    vector = np.concatenate(parts, axis=-1)
    mask = np.concatenate(mask_parts)
    if vector.shape[-1] > max_dim:
        raise ValueError("slots exceed max_dim")
    pad = max_dim - vector.shape[-1]
    return (np.concatenate([vector, np.zeros(vector.shape[:-1] + (pad,))], axis=-1),
            np.concatenate([mask, np.zeros(pad, bool)]))


def unpack_unified(vector: np.ndarray, joint_mask: np.ndarray, group_dims: dict) -> dict:
    """reverse_pad_and_concat (D:282-304): keep the real numbers, then cut them into the named groups."""
    real = np.asarray(vector)[..., np.asarray(joint_mask, dtype=bool)]
    out, start = {}, 0
    for name, dim in group_dims.items():
        out[name] = real[..., start:start + dim]
        start += dim
    return out


def format_prompt(task: str) -> str:
    """prepare_language (T:265-266): '<bos>' in front, a line break at the end, then 72 tokens with padding.

    The Qwen tokenizer has no '<bos>' token. It reads the five characters as three ordinary tokens
    (results/real_model.json).
    """
    task = task if task.startswith("<bos>") else f"<bos>{task}"
    return task if task.endswith("\n") else f"{task}\n"


# ------------------------------------------------------------------------------------------------ depth

def smooth_l1(pred: np.ndarray, target: np.ndarray, beta: float = 1.0) -> float:
    """Depth loss of the query mode (M:1896-1898): smooth L1 (Huber with beta 1), mean over all numbers."""
    d = np.abs(np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64))
    return float(np.mean(np.where(d < beta, 0.5 * d * d / beta, d - 0.5 * beta)))


def query_tokens(depth_align_embs: np.ndarray, num_task_tokens: int) -> np.ndarray:
    """The 8 queries of one view from the 256 learned rows (M:1579-1583): the mean of each group of 32 rows."""
    rows, width = depth_align_embs.shape
    if rows % num_task_tokens:
        raise ValueError("rows must be a multiple of num_task_tokens")
    return depth_align_embs.reshape(num_task_tokens, rows // num_task_tokens, width).mean(axis=1)


# ------------------------------------------------------------------------------------------------ sizes of the experts

def qwen2_layer_params(hidden: int, heads: int, kv_heads: int, head_dim: int, intermediate: int,
                       ada_norm: bool = False) -> int:
    """Weights of one Qwen2 decoder layer: q, k, v with bias, o without bias, gated MLP, two norms.

    With ada_norm each of the two norms also has gamma and beta layers from hidden to hidden (M:1051-1052).
    """
    attn = hidden * heads * head_dim + heads * head_dim            # q_proj with bias
    attn += 2 * (hidden * kv_heads * head_dim + kv_heads * head_dim)  # k_proj, v_proj with bias
    attn += heads * head_dim * hidden                               # o_proj
    mlp = 3 * hidden * intermediate
    norms = 2 * hidden + (2 * 2 * (hidden * hidden + hidden) if ada_norm else 0)
    return attn + mlp + norms


def action_expert_params(layers: int = 36, hidden: int = 768, heads: int = 16, kv_heads: int = 2, head_dim: int = 128,
                         intermediate: int = 2752, ada_norm: bool = True) -> int:
    """The action expert of M:996-1021 without its token embedding (deleted at M:1116), with the final norm."""
    return layers * qwen2_layer_params(hidden, heads, kv_heads, head_dim, intermediate, ada_norm) + hidden
