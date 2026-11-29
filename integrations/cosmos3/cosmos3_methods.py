"""The action methods of Cosmos 3 in plain numpy, each one checked against cosmos-framework (ours).

Plain words: Cosmos 3 turns a robot action into a short row of numbers, mixes it with noise and
learns to remove the noise. This file holds the small steps of that path as functions that you can
read and call. ``tests/test_cosmos3_methods.py`` runs each function against the code of the
framework, so the functions say what the framework does, not what we think it does.

| Step | Function here | Code in third_party/cosmos-framework |
|---|---|---|
| What is given, what is generated | ``sequence_plan`` | ``cosmos_framework/data/generator/action/utils/transforms.py:286-414`` |
| Rotation as 6 numbers | ``matrix_to_rot6d``, ``rot6d_to_matrix`` | ``.../action/utils/pose_utils.py:189-199, 219-220`` |
| LIBERO action, 7 numbers to 10 | ``libero_action_to_model`` | ``.../action/datasets/libero_lerobot_dataset.py:298-306`` |
| Model action back to the simulator | ``model_action_to_libero`` | ``cosmos_framework/simulation/libero/closed_loop_eval.py:507-533, 580-602`` |
| Six statistics of an action set | ``action_stats`` | ``tools/compute_action_stats.py:32-95`` |
| Scale an action into -1 to 1 | ``normalize_action``, ``denormalize_action`` | ``.../action/utils/action_processing.py:85-104, 237-275`` |
| 10 numbers in 64 slots | ``pad_action`` | ``cosmos_framework/model/generator/omni_mot_model.py:2811-2813`` |
| One projection for each robot type | ``domain_aware_linear`` | ``cosmos_framework/model/generator/mot/domain_aware_linear.py:77-82`` |
| Mix data and noise | ``flow_interpolate`` | ``cosmos_framework/model/generator/diffusion/rectified_flow.py:205-210`` |
| Noise levels of the sampler | ``shift_sigma``, ``sigma_schedule`` | ``.../diffusion/samplers/fm_solvers_unipc.py:99-105`` |
| Picture size inside the model | ``closest_canvas``, ``fit_into_canvas`` | ``.../action/utils/transforms.py:94-132, 135-236`` |

Shapes are in the comments: T = steps of an action chunk, D = numbers in one action.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------- 1. modes

MODE_SENTENCE = {   # transforms.py:49-54: the description of each mode in the framework
    "policy": "Predict future action given the image.",
    "forward_dynamics": "Predict the future video given the image and action.",
    "inverse_dynamics": "Predict the underlying action given the video.",
    "wam": "Predict the future video and action given the image.",
}


def sequence_plan(mode: str, video_length: int, action_length: int, temporal_downsample: int = 4) -> dict:
    """Which video frames and which action steps are given ("clean"), for one action mode.

    Plain words: the model always sees one sequence: text, video frames, action steps. A mode is
    only a choice of which parts are real data and which parts start as noise. The model removes
    the noise from the noisy parts. That is the whole difference between a policy, a forward
    dynamics model and an inverse dynamics model.

    ``video_length`` counts camera frames and includes the first frame. The video tokenizer joins 4
    frames into 1 latent frame, so the plan counts latent frames for the video.
    This function covers the case without action history (the released recipes).
    """
    if mode not in MODE_SENTENCE:
        raise ValueError(f"mode must be one of {sorted(MODE_SENTENCE)}, got {mode!r}")
    if mode == "inverse_dynamics":
        clean_video = list(range((video_length - 1) // temporal_downsample + 1))   # all latent frames
    else:
        clean_video = [0]                                                           # the first frame only
    if mode == "forward_dynamics":
        clean_action = list(range(action_length))                                   # all actions are given
    elif mode == "policy" or action_length == video_length - 1:
        clean_action = []                                                           # all actions are generated
    elif action_length == video_length:
        clean_action = [0]                                                          # one extra first action holds the robot state
    else:
        has_state = video_length > 1 and (action_length - 1) % (video_length - 1) == 0
        clean_action = [0] if has_state else []
    return {"clean_video_latent_frames": clean_video, "clean_action_steps": clean_action}


# ---------------------------------------------------------------------------- 2. rotations

def rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    """Axis-angle vectors [...,3] to rotation matrices [...,3,3] (Rodrigues formula).

    Plain words: the direction of the vector is the rotation axis, its length is the angle in radians.
    """
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = np.linalg.norm(rotvec, axis=-1)[..., None, None]                # [...,1,1]
    x, y, z = rotvec[..., 0], rotvec[..., 1], rotvec[..., 2]
    zero = np.zeros_like(x)
    skew = np.stack([np.stack([zero, -z, y], -1), np.stack([z, zero, -x], -1), np.stack([-y, x, zero], -1)], -2)  # [...,3,3]
    small = angle < 1e-8
    safe = np.where(small, 1.0, angle)
    a = np.where(small, 1.0 - angle**2 / 6.0, np.sin(safe) / safe)          # sin(angle) / angle
    b = np.where(small, 0.5 - angle**2 / 24.0, (1.0 - np.cos(safe)) / safe**2)
    return np.eye(3) + a * skew + b * (skew @ skew)


def matrix_to_rotvec(matrix: np.ndarray) -> np.ndarray:
    """Rotation matrices [...,3,3] to axis-angle vectors [...,3]. For angles below 180 degrees."""
    matrix = np.asarray(matrix, dtype=np.float64)
    cos = np.clip((np.trace(matrix, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos)
    axis = np.stack([matrix[..., 2, 1] - matrix[..., 1, 2], matrix[..., 0, 2] - matrix[..., 2, 0], matrix[..., 1, 0] - matrix[..., 0, 1]], -1)
    scale = np.where(angle < 1e-8, 0.5, angle / (2.0 * np.sin(np.where(angle < 1e-8, 1.0, angle))))
    return axis * scale[..., None]


def matrix_to_rot6d(matrix: np.ndarray) -> np.ndarray:
    """Rotation matrices [...,3,3] to 6 numbers [...,6]: the first column, then the second column.

    Plain words: a rotation matrix has 9 numbers but only 3 degrees of freedom. The first two
    columns are enough: the third column is their cross product. A network predicts these 6
    numbers more easily than angles, because they have no jump at 180 degrees.
    """
    matrix = np.asarray(matrix)
    return np.concatenate([matrix[..., :, 0], matrix[..., :, 1]], axis=-1)


def rot6d_to_matrix(rot6d: np.ndarray, project: bool = True) -> np.ndarray:
    """6 numbers [...,6] back to rotation matrices [...,3,3].

    A network output is not exactly a rotation. ``project=True`` moves the matrix to the nearest
    rotation with a singular value decomposition, as the framework does (pose_utils.py:70-107).
    """
    rot6d = np.asarray(rot6d, dtype=np.float64)
    col0, col1 = rot6d[..., :3], rot6d[..., 3:]
    matrix = np.stack([col0, col1, np.cross(col0, col1)], axis=-1)          # columns
    if not project:
        return matrix
    u, _, vt = np.linalg.svd(matrix)
    rotation = u @ vt
    flip = np.linalg.det(rotation) < 0                                       # a reflection: flip the last axis
    u = np.where(flip[..., None, None], u * np.array([1.0, 1.0, -1.0]), u)
    return u @ vt


# ---------------------------------------------------------------------------- 3. LIBERO action layout

def libero_action_to_model(raw: np.ndarray) -> np.ndarray:
    """Stored LIBERO actions [T,7] to model actions [T,10].

    Stored: position change (3), rotation change as axis-angle (3), gripper (1).
    Model:  position change (3), rotation change as 6 numbers (6), gripper (1).
    """
    raw = np.asarray(raw, dtype=np.float64)
    return np.concatenate([raw[:, 0:3], matrix_to_rot6d(rotvec_to_matrix(raw[:, 3:6])), raw[:, 6:7]], axis=-1)


def gripper_to_simulator(gripper: np.ndarray) -> np.ndarray:
    """Gripper value of the data (0 to 1) to the command of the simulator (-1 to 1, negative = open).

    The code is ``clip(2 g - 1, -1, 1) * -1``, which is ``1 - 2 g`` (closed_loop_eval.py:525-526).
    Note: the text above that line says "binarizes to -1 or +1". The code does not: g = 0.5 gives 0.
    """
    return -np.clip(2.0 * np.asarray(gripper, dtype=np.float64) - 1.0, -1.0, 1.0)


def model_action_to_libero(action: np.ndarray) -> np.ndarray:
    """Model actions [T,10] to simulator commands [T,7]: position change, axis-angle, gripper command."""
    action = np.asarray(action, dtype=np.float64)
    rotvec = matrix_to_rotvec(rot6d_to_matrix(action[:, 3:9], project=True))
    return np.concatenate([action[:, 0:3], rotvec, gripper_to_simulator(action[:, 9:10])], axis=-1)


# ---------------------------------------------------------------------------- 4. statistics and scaling

def action_stats(rows: np.ndarray) -> dict[str, np.ndarray]:
    """The six statistics that the action normalizers read, for actions [N,D].

    q01 and q99 are the values below which 1 % and 99 % of the data lie.
    The upstream tool keeps a random sample of 50,000 rows for the two quantiles; here all rows count.
    """
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[0] == 0:
        raise ValueError(f"need actions of shape [N,D] with N > 0, got {rows.shape}")
    q01, q99 = np.quantile(rows, [0.01, 0.99], axis=0)
    return {"q01": q01, "q99": q99, "mean": rows.mean(axis=0), "std": rows.std(axis=0), "min": rows.min(axis=0), "max": rows.max(axis=0)}


def normalize_action(action: np.ndarray, q01: np.ndarray, q99: np.ndarray, clamp: bool = True) -> np.ndarray:
    """Scale each action number so that q01 becomes -1 and q99 becomes +1.

    Plain words: a position change is a few millimetres, a gripper value is 0 or 1. The network
    wants all numbers in one range. ``clamp`` cuts the rare values outside the range, so the scaling
    loses these values on purpose.
    """
    q01, q99 = np.asarray(q01, dtype=np.float64), np.asarray(q99, dtype=np.float64)
    offset, scale = (q99 + q01) / 2.0, np.maximum(q99 - q01, 1e-8) / 2.0
    normalized = (np.asarray(action, dtype=np.float64) - offset) / scale
    return np.clip(normalized, -1.0, 1.0) if clamp else normalized


def denormalize_action(normalized: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    """The inverse of ``normalize_action`` (without the clamp): model numbers back to robot numbers."""
    q01, q99 = np.asarray(q01, dtype=np.float64), np.asarray(q99, dtype=np.float64)
    offset, scale = (q99 + q01) / 2.0, np.maximum(q99 - q01, 1e-8) / 2.0
    return np.asarray(normalized, dtype=np.float64) * scale + offset


def pad_action(action: np.ndarray, max_action_dim: int = 64) -> tuple[np.ndarray, int]:
    """Put actions [T,D] into the first D of ``max_action_dim`` slots. Return the padded array and D.

    Plain words: one model serves robots with 7, 10 or 59 action numbers. Each action goes into a
    row of 64 slots. The unused slots are 0, and the model sets them to 0 again after it adds noise.
    """
    action = np.asarray(action, dtype=np.float64)
    if action.shape[-1] > max_action_dim:
        raise ValueError(f"an action has {action.shape[-1]} numbers, the model has {max_action_dim} slots")
    padded = np.zeros((*action.shape[:-1], max_action_dim))
    padded[..., : action.shape[-1]] = action
    return padded, action.shape[-1]


# ---------------------------------------------------------------------------- 5. the action head

def domain_aware_linear(x: np.ndarray, domain_id: np.ndarray, weight_table: np.ndarray, bias_table: np.ndarray) -> np.ndarray:
    """A linear layer with one weight matrix for each robot type ("domain").

    x:            [B,T,I] action slots (I = 64) or hidden vectors
    domain_id:    [B]     one integer for each sample, for example the id of "libero"
    weight_table: [N,I*O] one flat weight matrix for each of the N domains
    bias_table:   [N,O]
    returns       [B,T,O]

    Plain words: slot 3 is "rotation number 1" for LIBERO and "joint 4" for a DROID robot. So the
    model keeps a separate table row for each robot type and picks the row by the domain id.
    The matrix of a domain has the shape [I,O] and the output is ``x @ W + b``.
    """
    x = np.asarray(x, dtype=np.float64)
    input_size, output_size = x.shape[-1], bias_table.shape[-1]
    weight = np.asarray(weight_table)[np.asarray(domain_id)].reshape(-1, input_size, output_size)   # [B,I,O]
    bias = np.asarray(bias_table)[np.asarray(domain_id)]                                              # [B,O]
    return x @ weight + bias[:, None, :]


# ---------------------------------------------------------------------------- 6. noise and sampling

def flow_interpolate(data: np.ndarray, noise: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Mix data and noise at noise level ``sigma`` (0 = data, 1 = noise). Return the mix and the training target.

    mix = sigma * noise + (1 - sigma) * data. The target is the "velocity" noise - data.
    Plain words: the network sees the mix and must say in which direction the noise lies.
    """
    return sigma * noise + (1.0 - sigma) * data, noise - data


def shift_sigma(sigma: np.ndarray, shift: float) -> np.ndarray:
    """Move noise levels toward 1: ``shift * sigma / (1 + (shift - 1) * sigma)``.

    Plain words: with shift 5 the sampler spends more of its steps at high noise, where the coarse
    content of a picture or of a motion is decided. shift 1 changes nothing.
    """
    sigma = np.asarray(sigma, dtype=np.float64)
    return shift * sigma / (1.0 + (shift - 1.0) * sigma)


def sigma_schedule(num_steps: int, shift: float, num_train_timesteps: int = 1000) -> np.ndarray:
    """``num_steps + 1`` noise levels from the highest level down to 0.

    The levels before the shift are evenly spaced, from the highest training level 0.999 down to 0
    (fm_solvers_unipc.py:181-188, 198-199). The last entry 0 is the clean result.
    """
    sigma_max = 1.0 - 1.0 / num_train_timesteps          # 0.999: the highest noise level of training
    levels = np.linspace(sigma_max, 0.0, num_steps + 1)
    return shift_sigma(levels, shift)


def euler_sample(velocity, noise: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    """Remove the noise in steps: ``x <- x + (sigma_next - sigma) * velocity(x, sigma)``.

    ``velocity(x, sigma)`` is the network: it returns its estimate of noise - data.
    The framework uses the UniPC solver, which needs fewer steps for the same error. The idea is the same.
    """
    x = np.array(noise, dtype=np.float64)
    for sigma, sigma_next in zip(sigmas[:-1], sigmas[1:]):
        x = x + (sigma_next - sigma) * velocity(x, sigma)
    return x


# ---------------------------------------------------------------------------- 7. picture size

# Width and height of the model canvas for each aspect ratio of the 256 tier (cosmos_framework/data/generator/utils.py:45-51).
CANVAS_256 = {"1,1": (256, 256), "4,3": (320, 256), "3,4": (256, 320), "16,9": (320, 192), "9,16": (192, 320)}


def closest_canvas(height: int, width: int, canvases: dict[str, tuple[int, int]] = CANVAS_256) -> tuple[int, int]:
    """The canvas (width, height) whose height / width ratio is closest to the ratio of the picture."""
    ratio = height / width
    return min(canvases.values(), key=lambda size: abs(ratio - size[1] / size[0]))


def fit_into_canvas(height: int, width: int, canvas: tuple[int, int]) -> tuple[int, int]:
    """Size (height, width) of the picture after the resize that keeps its shape and fits the canvas.

    The rest of the canvas, at the bottom or at the right, is filled with a mirror image of the picture.
    """
    canvas_w, canvas_h = canvas
    scale = min(canvas_w / width, canvas_h / height, 1.0)     # 1.0: a small picture is not made larger
    return int(scale * height + 0.5), int(scale * width + 0.5)


def vision_token_count(canvas: tuple[int, int], frames: int, spatial: int = 16, temporal: int = 4, patch: int = 2) -> int:
    """Number of video tokens: the tokenizer shrinks 16 x in space and 4 x in time, then 2 x 2 latents make one token."""
    canvas_w, canvas_h = canvas
    return (canvas_h // spatial // patch) * (canvas_w // spatial // patch) * (1 + (frames - 1) // temporal)
