"""CompVLA (Kim et al., CoRL 2026, arXiv 2609.23614) as plain NumPy code.

CompVLA is a vision-language-action model that predicts, for each step of a motion chunk, the reference TCP twist,
the gripper command, a diagonal stiffness k (6 numbers) and a virtual displacement d (6 numbers).
The authors released the model, the training code and the label code. They released no trained checkpoint and no
controller (checked 2026-11-30). The parts below need no checkpoint:

1. ``compliance_labels``: stiffness and virtual displacement from a demonstrated wrench (paper Sec. 4.1, App. B.2).
2. ``task_stiffness`` / ``virtual_target`` / ``impedance_wrench``: the spring-damper control law (App. A.2).
3. ``body_twists`` / ``integrate_twists`` / ``trajectory_condition``: the input of the Compliance Expert (App. A.1).
4. ``noisy_target`` / ``flow_target`` / ``euler_denoise``: the flow-matching convention of both experts (App. A.1).
5. ``press_rollout``: a point mass that presses on a wall under this control law (ours, not in the paper).

Source PDF: research/compvla_2609.23614.pdf. Official code: third_party/CompVLA. Digest: third_party/_digests/compvla.md.
Vectors hold the rotation part first, then the translation part, as in the paper and in the official code.
Choices that the paper does not state are marked "ours" in the docstrings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------------------------------------------------
# 0. Rotations: exponential and logarithm on SO(3)
# ---------------------------------------------------------------------------------------------------------------------


def hat(w) -> np.ndarray:
    """3-vector -> skew-symmetric matrix, so that hat(a) @ b = a x b."""
    x, y, z = np.asarray(w, dtype=float)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def so3_exp(w) -> np.ndarray:
    """Rotation vector (axis times angle, rad) -> rotation matrix (Rodrigues' formula)."""
    w = np.asarray(w, dtype=float)
    angle = float(np.linalg.norm(w))
    if angle < 1e-12:
        return np.eye(3) + hat(w)
    axis = hat(w / angle)
    return np.eye(3) + np.sin(angle) * axis + (1.0 - np.cos(angle)) * axis @ axis


def so3_log(rotation) -> np.ndarray:
    """Rotation matrix -> rotation vector with an angle in [0, pi]."""
    rotation = np.asarray(rotation, dtype=float)
    angle = float(np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)))
    vee = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
    if angle < 1e-9:
        return 0.5 * vee
    if np.pi - angle < 1e-6:  # near pi the antisymmetric part vanishes: read the axis from R + I = 2 n n^T
        outer = (rotation + np.eye(3)) / 2.0
        column = int(np.argmax(np.diag(outer)))
        axis = outer[:, column] / np.sqrt(outer[column, column])
        if axis @ vee < 0.0:
            axis = -axis
        return angle * axis / np.linalg.norm(axis)
    return angle / (2.0 * np.sin(angle)) * vee


# ---------------------------------------------------------------------------------------------------------------------
# 1. Labels from a demonstration: stiffness k and virtual displacement d (Sec. 4.1, App. B.2)
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LabelRule:
    """The four numbers of the stiffness rule for one space (App. B.2)."""

    k_max: float  # stiffness without contact, and on the two axes across the contact direction
    k_min: float  # lowest stiffness along the contact direction
    f_min: float  # below this magnitude the sample counts as "no contact"
    f_max: float  # above this magnitude the stiffness stays at k_min


# App. B.2: (500 N/m, 200 N/m, 1 N, 15 N) for translation and (30 Nm/rad, 10 Nm/rad, 0.1 Nm, 2.5 Nm) for rotation.
# The same numbers are in third_party/CompVLA/datasets_convert/utils.py:432-435 (K_PARAMS).
LABEL_RULES = {"torque": LabelRule(30.0, 10.0, 0.1, 2.5), "force": LabelRule(500.0, 200.0, 1.0, 15.0)}


def low_stiffness(magnitude, kind: str) -> np.ndarray:
    """Stiffness along the contact direction for a force (kind "force") or torque (kind "torque") magnitude.

    App. B.2: k_max below f_min, k_min above f_max, a straight line between them.
    """
    rule = LABEL_RULES[kind]
    magnitude = np.asarray(magnitude, dtype=float)
    line = rule.k_max - (rule.k_max - rule.k_min) * (magnitude - rule.f_min) / (rule.f_max - rule.f_min)
    return np.where(magnitude < rule.f_min, rule.k_max, np.where(magnitude > rule.f_max, rule.k_min, line))


def compliance_labels(wrench) -> tuple[np.ndarray, np.ndarray]:
    """Stiffness k (N, 6) and virtual displacement d (N, 6) from a wrench (N, 6) = [torque, force] in the TCP frame.

    The wrench is the one that the robot applies to the environment. The official code flips the sign of the
    sensor reading for this (utils.py:423).
    k: the first entry of each space is ``low_stiffness`` of the magnitude; the other two entries are k_max.
       The entries belong to the compliance frame, whose first axis points along the torque or the force.
    d: the torque or force divided by that first stiffness entry, in TCP axes (rad and m). Zero below f_min.
       So the spring k_low * |d| gives back the demonstrated magnitude (Sec. 4.1, "Force Modulation").
    """
    wrench = np.atleast_2d(np.asarray(wrench, dtype=float))
    k = np.empty_like(wrench)
    d = np.zeros_like(wrench)
    for kind, first in (("torque", 0), ("force", 3)):
        rule = LABEL_RULES[kind]
        part = wrench[:, first:first + 3]
        magnitude = np.linalg.norm(part, axis=1)
        k[:, first:first + 3] = rule.k_max
        k[:, first] = low_stiffness(magnitude, kind)
        contact = magnitude >= rule.f_min
        d[contact, first:first + 3] = part[contact] / k[contact, first][:, None]
    return k, d


def force_reference(k, d) -> np.ndarray:
    """Torque and force that the labels command, shape (N, 2): k_low * |d| for each space (the "kd" of Fig. 6b)."""
    k = np.atleast_2d(np.asarray(k, dtype=float))
    d = np.atleast_2d(np.asarray(d, dtype=float))
    return np.stack([k[:, 0] * np.linalg.norm(d[:, :3], axis=1), k[:, 3] * np.linalg.norm(d[:, 3:], axis=1)], axis=1)


# ---------------------------------------------------------------------------------------------------------------------
# 2. The controller: compliance frame, stiffness matrix, virtual target, spring-damper wrench (App. A.2)
# ---------------------------------------------------------------------------------------------------------------------


def compliance_frame(direction, eps: float = 1e-9) -> np.ndarray:
    """Rotation whose first column points along ``direction`` and that is the closest such rotation to the identity.

    Sec. 4.1: the first axis follows the contact direction; the free turn about it is fixed by "the orientation
    closest to the TCP frame along the shortest geodesic path". That is the turn about e_x x u by the angle
    between e_x and u. No direction (|direction| < eps) gives the identity.
    Ours: for u = -e_x every axis across e_x is equally close; we turn about z.
    """
    direction = np.asarray(direction, dtype=float)
    length = float(np.linalg.norm(direction))
    if length < eps:
        return np.eye(3)
    unit = direction / length
    axis = np.cross([1.0, 0.0, 0.0], unit)
    sine = float(np.linalg.norm(axis))
    if sine < 1e-12:
        return np.eye(3) if unit[0] > 0.0 else np.diag([-1.0, -1.0, 1.0])
    return so3_exp(axis / sine * np.arctan2(sine, unit[0]))


def rotated_diagonal(values, frame) -> np.ndarray:
    """frame @ diag(values) @ frame.T: diagonal gains of the compliance frame written in TCP axes."""
    frame = np.asarray(frame, dtype=float)
    return frame @ np.diag(np.asarray(values, dtype=float)) @ frame.T


def task_stiffness(k, d) -> np.ndarray:
    """6 x 6 stiffness K_d in the TCP frame from the predicted k (6) and d (6). App. A.2, block-diagonal equation.

    The direction of d sets the compliance frame of each space. This is what makes the compliance directional.
    """
    k = np.asarray(k, dtype=float)
    d = np.asarray(d, dtype=float)
    stiffness = np.zeros((6, 6))
    stiffness[:3, :3] = rotated_diagonal(k[:3], compliance_frame(d[:3]))
    stiffness[3:, 3:] = rotated_diagonal(k[3:], compliance_frame(d[3:]))
    return stiffness


def task_damping(k, d) -> np.ndarray:
    """6 x 6 damping D_d: the same frames with c_i = 2 sqrt(k_i), critical damping of a unit inertia (App. A.2)."""
    return task_stiffness(2.0 * np.sqrt(np.asarray(k, dtype=float)), d)


def virtual_target(reference_rotation, reference_position, d) -> tuple[np.ndarray, np.ndarray]:
    """Virtual target pose: R_v = R_d Exp(d_R), p_v = p_d + R_d d_p (App. A.2). d lives in the reference TCP frame."""
    reference_rotation = np.asarray(reference_rotation, dtype=float)
    d = np.asarray(d, dtype=float)
    return reference_rotation @ so3_exp(d[:3]), np.asarray(reference_position, dtype=float) + reference_rotation @ d[3:]


def pose_error(rotation, position, target_rotation, target_position) -> np.ndarray:
    """Decoupled pose error in the TCP frame: [Log(R_v^T R), R^T (p - p_v)] (App. A.2)."""
    rotation = np.asarray(rotation, dtype=float)
    offset = np.asarray(position, dtype=float) - np.asarray(target_position, dtype=float)
    return np.concatenate([so3_log(np.asarray(target_rotation, dtype=float).T @ rotation), rotation.T @ offset])


def impedance_wrench(k, d, rotation, position, reference_rotation, reference_position, twist_error=None) -> np.ndarray:
    """Task wrench F = -K_d X_e - D_d V_e in the TCP frame (App. A.2). The joint torque is J^T F.

    X_e is the pose error to the virtual target. twist_error is V_e (6,), zero if the caller gives none.
    """
    target_rotation, target_position = virtual_target(reference_rotation, reference_position, d)
    error = pose_error(rotation, position, target_rotation, target_position)
    velocity = np.zeros(6) if twist_error is None else np.asarray(twist_error, dtype=float)
    return -task_stiffness(k, d) @ error - task_damping(k, d) @ velocity


# ---------------------------------------------------------------------------------------------------------------------
# 3. The trajectory condition of the Compliance Expert (App. A.1)
# ---------------------------------------------------------------------------------------------------------------------


def body_twists(rotations, positions, dt: float) -> np.ndarray:
    """Body-frame TCP twists [w, v] between consecutive poses: (N, 3, 3), (N, 3) -> (N - 1, 6).

    w = Log(R_i^T R_{i+1}) / dt and v = R_i^T (p_{i+1} - p_i) / dt, as in the official conversion (utils.py:229-235).
    """
    rotations = np.asarray(rotations, dtype=float)
    positions = np.asarray(positions, dtype=float)
    twists = np.empty((len(rotations) - 1, 6))
    for i in range(len(rotations) - 1):
        twists[i, :3] = so3_log(rotations[i].T @ rotations[i + 1]) / dt
        twists[i, 3:] = rotations[i].T @ (positions[i + 1] - positions[i]) / dt
    return twists


def integrate_twists(twists, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Poses relative to the first pose: (T, 6) -> (T, 3, 3), (T, 3). The first pose is the identity.

    R_{i+1} = R_i Exp(w_i dt) and p_{i+1} = p_i + R_i v_i dt (official code: pytorch_compvla.py:581-582).
    The last twist of the chunk is not used: T twists give T poses.
    """
    twists = np.asarray(twists, dtype=float)
    rotations = np.tile(np.eye(3), (len(twists), 1, 1))
    positions = np.zeros((len(twists), 3))
    for i in range(len(twists) - 1):
        rotations[i + 1] = rotations[i] @ so3_exp(twists[i, :3] * dt)
        positions[i + 1] = positions[i] + rotations[i] @ twists[i, 3:] * dt
    return rotations, positions


CONDITION_SIZE = 13  # 3 x 4 pose rows + gripper (official config: traj_dim)
COMPLIANCE_SIZE = 12  # stiffness 6 + virtual displacement 6 (official config: cp_dim)
JOINT_SIZE = 7  # auxiliary joint targets (official config: joint_dim)
EXPERT_INPUT_SIZE = 32  # pi0 action width (official config: max_action_dim)


def trajectory_condition(twists, gripper, dt: float = 0.1) -> np.ndarray:
    """The 13 numbers per step that tell the Compliance Expert where the arm will go. (T, 6), (T,) -> (T, 13).

    Each row is the top 3 x 4 block [R | p] of the relative pose, row by row, then the gripper command.
    dt = 0.1 s is the 10 Hz of the data set. Layout as in the official code (pytorch_compvla.py:584-585).
    """
    rotations, positions = integrate_twists(twists, dt)
    block = np.concatenate([rotations, positions[:, :, None]], axis=2).reshape(len(rotations), 12)
    return np.concatenate([block, np.asarray(gripper, dtype=float).reshape(-1, 1)], axis=1)


def pack_compliance_input(noisy_compliance, condition, noisy_joints=None) -> np.ndarray:
    """Input rows of the Compliance Expert, (T, 32): [12 noisy k and d | 13 condition | 7 noisy joints].

    The condition sits in channels that pi0 leaves as padding (App. A.1; official code: utils_compvla.py:120-128).
    """
    rows = np.zeros((len(condition), EXPERT_INPUT_SIZE))
    rows[:, :COMPLIANCE_SIZE] = noisy_compliance
    rows[:, COMPLIANCE_SIZE:COMPLIANCE_SIZE + CONDITION_SIZE] = condition
    if noisy_joints is not None:
        rows[:, COMPLIANCE_SIZE + CONDITION_SIZE:] = noisy_joints
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# 4. Flow matching as CompVLA and pi0 write it: tau = 1 is noise, tau = 0 is data (App. A.1)
# ---------------------------------------------------------------------------------------------------------------------


def noisy_target(target, noise, tau) -> np.ndarray:
    """Point on the straight path between data and noise: tau * noise + (1 - tau) * target."""
    return tau * np.asarray(noise, dtype=float) + (1.0 - tau) * np.asarray(target, dtype=float)


def flow_target(target, noise) -> np.ndarray:
    """Velocity that the expert must predict: noise - target. It does not depend on tau."""
    return np.asarray(noise, dtype=float) - np.asarray(target, dtype=float)


def euler_denoise(velocity, noise, steps: int = 10, fixed=None) -> np.ndarray:
    """Integrate from tau = 1 (noise) to tau = 0 (data) with ``steps`` Euler steps. The paper uses 10 steps.

    velocity(x, tau) -> array like x. fixed = (index, values): channels that are set again after each step.
    The official sampler holds the trajectory condition fixed in this way (pytorch_compvla.py:496 and 516).
    """
    x = np.array(noise, dtype=float)
    if fixed is not None:
        x[fixed[0]] = fixed[1]
    step = -1.0 / steps
    for i in range(steps):
        x = x + step * velocity(x, 1.0 + i * step)
        if fixed is not None:
            x[fixed[0]] = fixed[1]
    return x


# ---------------------------------------------------------------------------------------------------------------------
# 5. Ours: a point mass presses on a wall under the control law of part 2
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class PressResult:
    """Outcome of ``press_rollout``. Forces in N, lengths in m, steady values are means over the last 0.5 s."""

    normal_force: float  # steady force on the wall
    in_contact: bool  # True if the steady force is above 0.01 N
    tangential_lag: float  # steady distance behind the moving reference, along the sliding direction
    peak_force: float  # largest force during the rollout
    time: np.ndarray
    force: np.ndarray  # (steps,) normal force history
    position: np.ndarray  # (steps, 3)


def press_rollout(k, d, height_error: float = 0.0, speed: float = 0.0, friction: float = 0.0, duration: float = 4.0,
                  dt: float = 5e-4, mass: float = 1.0, wall_stiffness: float = 5.0e4, start_height: float = 0.01) -> PressResult:
    """A 1 kg point mass above a flat wall at z = 0. The reference slides along x at ``height_error`` above the wall.

    Ours, to see the control law work. It is not a robot: no joints, no rotation, TCP axes equal world axes.
    k, d: the translation parts (3,) of stiffness and virtual displacement. The wall pushes back along +z.
    height_error > 0: the reference is above the wall. height_error < 0: it is inside the wall.
    mass = 1 kg matches the unit inertia that the damping rule c = 2 sqrt(k) assumes (App. A.2).
    Wall: a spring of ``wall_stiffness`` with critical damping. Friction: Coulomb, smoothed below 1 mm/s.
    Integration: semi-implicit Euler.
    """
    k = np.asarray(k, dtype=float)
    d = np.asarray(d, dtype=float)
    frame = compliance_frame(d)
    stiffness = rotated_diagonal(k, frame)
    damping = rotated_diagonal(2.0 * np.sqrt(k), frame)
    wall_damping = 2.0 * np.sqrt(wall_stiffness * mass)
    steps = int(round(duration / dt))
    position = np.array([0.0, 0.0, start_height])
    velocity = np.zeros(3)
    reference_velocity = np.array([speed, 0.0, 0.0])
    time = np.arange(steps) * dt
    forces = np.empty(steps)
    positions = np.empty((steps, 3))
    for i in range(steps):
        reference = np.array([speed * time[i], 0.0, height_error])
        control = -stiffness @ (position - (reference + d)) - damping @ (velocity - reference_velocity)
        normal = 0.0
        if position[2] < 0.0:
            normal = max(0.0, -wall_stiffness * position[2] - wall_damping * velocity[2])
        slide = velocity[:2]
        rub = -friction * normal * slide / np.sqrt(slide @ slide + 1e-6)
        contact = np.array([rub[0], rub[1], normal])
        velocity = velocity + dt * (control + contact) / mass
        position = position + dt * velocity
        forces[i] = normal
        positions[i] = position
    tail = time >= duration - 0.5
    steady = float(forces[tail].mean())
    lag = float(np.mean(speed * time[tail] - positions[tail, 0]))
    return PressResult(steady, steady > 0.01, lag, float(forces.max()), time, forces, positions)
