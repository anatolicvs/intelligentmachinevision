"""Errors of a predicted CompVLA action chunk against the chunk of a demonstration (ours). NumPy only.

An action of the CompVLA data set has 26 numbers (third_party/CompVLA/datasets_convert/features.yaml):
  0-5   TCP twist: angular velocity (rad/s), linear velocity (m/s)
  6     gripper command: 1 = open, 0 = closed
  7-9   rotation stiffness in the compliance frame (Nm/rad); only number 7 changes in the labels
  10-12 translation stiffness (N/m); only number 10 changes in the labels
  13-15 rotation part of the virtual displacement (rad)
  16-18 translation part of the virtual displacement (m)
  19-25 joint angles: a training target only, not part of the command

The robot does not move in this test. So each number is a prediction error, not a success rate.
The most physical number is the force error. With the TCP on the reference pose, the controller of the paper
commands the force k_low * d (App. A.2; test_controller_reproduces_the_demonstrated_wrench_at_the_reference_pose
in vla/tests/test_compvla_methods.py). For a label, this force is the force of the demonstration.
"""

from __future__ import annotations

import numpy as np

ANGULAR = slice(0, 3)
LINEAR = slice(3, 6)
GRIPPER = 6
K_ROTATION = 7      # stiffness along the torque direction
K_TRANSLATION = 10  # stiffness along the force direction
D_ROTATION = slice(13, 16)
D_TRANSLATION = slice(16, 19)
ACTION_SIZE = 26
CONTACT_SHIFT = 0.001  # m. A label is 0 without contact and at least 0.002 m with contact (1 N / 500 N/m).

ERROR_UNITS = {
    "angular_velocity": "rad/s", "linear_velocity": "m/s", "gripper_wrong": "share",
    "stiffness_translation": "N/m", "stiffness_rotation": "Nm/rad",
    "displacement": "m", "rotation_displacement": "rad", "force": "N", "torque": "Nm",
}


def commanded_force(actions: np.ndarray) -> np.ndarray:
    """Force that the controller commands on the reference pose, (..., 3): contact stiffness times displacement."""
    return actions[..., K_TRANSLATION, None] * actions[..., D_TRANSLATION]


def commanded_torque(actions: np.ndarray) -> np.ndarray:
    """Torque that the controller commands on the reference pose, (..., 3)."""
    return actions[..., K_ROTATION, None] * actions[..., D_ROTATION]


def masked_mean(values: np.ndarray, pad: np.ndarray) -> np.ndarray:
    """Mean over the steps of a chunk that are inside the episode. values, pad: (N, T) -> (N,)."""
    valid = ~pad
    return (values * valid).sum(axis=1) / np.maximum(valid.sum(axis=1), 1)


def chunk_errors(predicted: np.ndarray, recorded: np.ndarray, pad: np.ndarray) -> dict[str, np.ndarray]:
    """Errors of each chunk, averaged over its valid steps.

    predicted, recorded: (N, T, 26) in physical units. pad: (N, T), True for a step after the end of the episode.
    Returns name -> (N,). Units: ERROR_UNITS. Each error is the length of a difference vector or an absolute difference.
    """
    predicted, recorded = np.asarray(predicted, dtype=float), np.asarray(recorded, dtype=float)
    if predicted.shape != recorded.shape or predicted.shape[-1] != ACTION_SIZE:
        raise ValueError(f"need two arrays (N, T, {ACTION_SIZE}), got {predicted.shape} and {recorded.shape}")
    difference = predicted - recorded

    def length(part) -> np.ndarray:
        return np.linalg.norm(difference[..., part], axis=-1)

    per_step = {
        "angular_velocity": length(ANGULAR),
        "linear_velocity": length(LINEAR),
        "gripper_wrong": ((predicted[..., GRIPPER] >= 0.5) != (recorded[..., GRIPPER] >= 0.5)).astype(float),
        "stiffness_translation": np.abs(difference[..., K_TRANSLATION]),
        "stiffness_rotation": np.abs(difference[..., K_ROTATION]),
        "displacement": length(D_TRANSLATION),
        "rotation_displacement": length(D_ROTATION),
        "force": np.linalg.norm(commanded_force(predicted) - commanded_force(recorded), axis=-1),
        "torque": np.linalg.norm(commanded_torque(predicted) - commanded_torque(recorded), axis=-1),
    }
    return {name: masked_mean(values, pad) for name, values in per_step.items()}


def contact_counts(predicted: np.ndarray, recorded: np.ndarray, pad: np.ndarray, threshold: float = CONTACT_SHIFT) -> dict:
    """Does the policy predict contact where the label has contact? Counts over all valid steps.

    Contact of a label: a translation displacement above 0. Contact of a prediction: a displacement above ``threshold``.
    """
    valid = ~pad
    label = (np.linalg.norm(recorded[..., D_TRANSLATION], axis=-1) > 0.0) & valid
    guess = (np.linalg.norm(predicted[..., D_TRANSLATION], axis=-1) > threshold) & valid
    hit, miss, false_alarm = int((label & guess).sum()), int((label & ~guess).sum()), int((~label & guess & valid).sum())
    return {
        "steps": int(valid.sum()), "label_contact_steps": int(label.sum()), "hit": hit, "miss": miss, "false_alarm": false_alarm,
        "recall": hit / (hit + miss) if hit + miss else None,
        "precision": hit / (hit + false_alarm) if hit + false_alarm else None,
    }


def no_contact_baseline(recorded: np.ndarray, k_translation: float = 500.0, k_rotation: float = 30.0) -> np.ndarray:
    """A chunk that copies the recorded motion and always says "no contact": full stiffness and no displacement.

    This is what a position-only policy with a perfect motion commands. Its force error is the demonstrated force.
    """
    baseline = np.array(recorded, dtype=float)
    baseline[..., 7:10] = k_rotation
    baseline[..., 10:13] = k_translation
    baseline[..., 13:19] = 0.0
    return baseline


def mean_action_baseline(recorded: np.ndarray, mean_action: np.ndarray) -> np.ndarray:
    """A chunk that repeats the mean action of the training set. A policy that ignores its input predicts this."""
    return np.broadcast_to(np.asarray(mean_action, dtype=float), np.shape(recorded)).copy()
