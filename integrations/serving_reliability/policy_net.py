"""The actor of the SO-101 vision policy as a NumPy forward pass.

The network is the actor that `slurms/playground_rl.sh` trained for SO101PickCubeVision
(rsl_rl CNNModel). Source of the layout: mujoco_playground env_rl_config.py (two
convolutions 16 and 32 channels, kernels 5 and 3, stride 2, ELU; MLP 256, 256, 128)
and rsl_rl models/cnn_model.py `get_latent` (normalized state first, then the image code).

One observation is a flat float32 vector of length OBS_DIM:
  [0:33]    robot and task state, the group "policy"
  [33:801]  camera image 3 x 16 x 16 in channel, row, column order, the group "camera"
One action has 6 values: 5 arm joints and the gripper.

This file needs only NumPy. The server uses it on a CPU without PyTorch, and the
tests use it as the independent reference for the PyTorch module.
"""

import math

import numpy as np

STATE_DIM = 33
IMAGE_SHAPE = (3, 16, 16)
IMAGE_DIM = int(np.prod(IMAGE_SHAPE))
OBS_DIM = STATE_DIM + IMAGE_DIM
ACTION_DIM = 6
CONVS = ((16, 5, 2), (32, 3, 2))  # (output channels, kernel, stride)
HIDDEN = (256, 256, 128)
NORM_EPS = 1e-2  # rsl_rl EmpiricalNormalization: (x - mean) / (std + eps)


def conv_padding(size, kernel, stride):
    """The padding that rsl_rl picks for padding="zeros" (modules/cnn.py `_compute_padding`)."""
    return math.ceil((stride * math.floor(size / stride) - size - stride + (kernel - 1) + 1) / 2)


def elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


def conv2d(x, weight, bias, stride, pad):
    """x (B, C, H, W), weight (O, C, k, k). Zero padding, cross-correlation as in torch.nn.Conv2d."""
    k = weight.shape[-1]
    x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    windows = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(2, 3))[:, :, ::stride, ::stride]
    return np.einsum("bchwij,ocij->bohw", windows, weight, optimize=True) + bias[None, :, None, None]


def layer_names():
    """Names and shapes of the arrays in a weight file."""
    shapes = {"norm_mean": (STATE_DIM,), "norm_std": (STATE_DIM,)}
    channels, size = IMAGE_SHAPE[0], IMAGE_SHAPE[1]
    for i, (out, k, s) in enumerate(CONVS):
        shapes[f"conv{i}_w"], shapes[f"conv{i}_b"] = (out, channels, k, k), (out,)
        size = (size + 2 * conv_padding(size, k, s) - k) // s + 1
        channels = out
    width = STATE_DIM + channels * size * size
    for i, out in enumerate(HIDDEN + (ACTION_DIM,)):
        shapes[f"fc{i}_w"], shapes[f"fc{i}_b"] = (out, width), (out,)
        width = out
    return shapes


def forward(weights, obs):
    """obs (B, OBS_DIM) float32 -> actions (B, ACTION_DIM) float32."""
    obs = np.asarray(obs, dtype=np.float32)
    if obs.ndim != 2 or obs.shape[1] != OBS_DIM:
        raise ValueError(f"expected shape (B, {OBS_DIM}), got {obs.shape}")
    state = (obs[:, :STATE_DIM] - weights["norm_mean"]) / (weights["norm_std"] + NORM_EPS)
    x = obs[:, STATE_DIM:].reshape(-1, *IMAGE_SHAPE)
    for i, (_, k, s) in enumerate(CONVS):
        x = elu(conv2d(x, weights[f"conv{i}_w"], weights[f"conv{i}_b"], s, conv_padding(x.shape[-1], k, s)))
    x = np.concatenate((state, x.reshape(len(x), -1)), axis=1)
    last = len(HIDDEN)
    for i in range(last + 1):
        x = x @ weights[f"fc{i}_w"].T + weights[f"fc{i}_b"]
        if i < last:
            x = elu(x)
    return x.astype(np.float32)


def random_weights(seed=0):
    """Weights with the right shapes and a sensible scale. For tests and for runs without the checkpoint."""
    rng = np.random.default_rng(seed)
    weights = {}
    for name, shape in layer_names().items():
        if name == "norm_mean":
            weights[name] = rng.normal(0.0, 0.5, shape)
        elif name == "norm_std":
            weights[name] = rng.uniform(0.2, 1.5, shape)
        elif name.endswith("_w"):
            fan_in = int(np.prod(shape[1:]))
            weights[name] = rng.normal(0.0, 1.0 / math.sqrt(fan_in), shape)
        else:
            weights[name] = rng.normal(0.0, 0.05, shape)
    return {k: v.astype(np.float32) for k, v in weights.items()}


def parameter_count(weights):
    return int(sum(v.size for k, v in weights.items() if not k.startswith("norm_")))


def save_weights(path, weights):
    np.savez(path, **weights)


def load_weights(path):
    with np.load(path, allow_pickle=False) as data:
        weights = {k: data[k].astype(np.float32) for k in data.files}
    for name, shape in layer_names().items():
        if name not in weights or weights[name].shape != shape:
            raise ValueError(f"{path}: array {name} must have shape {shape}")
    return weights


def sample_observations(weights, count, seed=0):
    """Synthetic observations: state from the normalizer statistics, image values in 0 to 1."""
    rng = np.random.default_rng(seed)
    state = weights["norm_mean"] + weights["norm_std"] * rng.normal(size=(count, STATE_DIM))
    image = rng.uniform(0.0, 1.0, size=(count, IMAGE_DIM))
    return np.concatenate((state, image), axis=1).astype(np.float32)
