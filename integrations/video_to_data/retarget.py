"""Stage 3: retargeting. Give the motion of a human hand to a robot hand with a different shape.

The human hand of the demonstration has three round fingertips. The robot has a gripper with two flat pads.
Retargeting finds, for each frame, joint values of the robot that put its pads where the fingertips were.

Upstream does this with differential inverse kinematics: a quadratic program for each small step, solved with
pink and daqp (hand_kinematics.py:30-39 and :333-401). This file keeps the loop and its numbers: at most 200
small steps for each frame, a solver rate of 200 Hz, a stop when the error changes by less than 1e-6. The small
step itself is a damped least-squares solve, then a clip to the speed limit and the joint limit. A quadratic
program keeps the limits inside the solve; for a gripper with six joints the clip gives the same answer here.
"""

from __future__ import annotations

import numpy as np

from . import scene

MAX_ITERATIONS = 200  # hand_kinematics.py:36
SOLVER_RATE = 200.0  # Hz, hand_kinematics.py:37
CONVERGED = 1e-6  # hand_kinematics.py:38
LM_DAMPING = 1.0  # hand_kinematics.py:295-311: the damping grows with the squared error
# Which point of the robot follows which point of the human, and how much it counts.
TASKS = (("tip_pad_l", "thumb", 1.0), ("tip_pad_r", "fingers", 1.0), ("wrist", "wrist", 0.1))


class GripperKinematics:
    """Positions of the gripper points for given joint values, and how they move when a joint moves."""

    def __init__(self):
        import mujoco

        self._mj = mujoco
        self.model, self.data = scene.load(scene.robot_xml())
        joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in scene.GRIPPER_JOINTS]
        self.qpos_index = self.model.jnt_qposadr[joint_ids]
        self.dof_index = self.model.jnt_dofadr[joint_ids]
        self.site = {name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name) for name, _, _ in TASKS}

    def forward(self, q) -> dict[str, np.ndarray]:
        self.data.qpos[self.qpos_index] = q
        self._mj.mj_kinematics(self.model, self.data)
        self._mj.mj_comPos(self.model, self.data)
        return {name: self.data.site_xpos[i].copy() for name, i in self.site.items()}

    def jacobian(self, name: str) -> np.ndarray:
        """The 3 x 6 matrix that maps joint speeds to the velocity of one point. Call forward first."""
        jac = np.zeros((3, self.model.nv))
        self._mj.mj_jacSite(self.model, self.data, jac, None, self.site[name])
        return jac[:, self.dof_index]


def human_targets(tips: np.ndarray, wrist: np.ndarray) -> dict[str, np.ndarray]:
    """Targets for the robot points. tips: (T, 3 fingers, 3) as thumb, index, middle. wrist: (T, 3)."""
    return {"thumb": tips[:, 0], "fingers": tips[:, 1:].mean(axis=1), "wrist": wrist}


def solve_frame(kin: GripperKinematics, q, targets: dict[str, np.ndarray]):
    """Differential inverse kinematics for one frame. Returns (q, error of each task in meters, steps used)."""
    q = np.array(q, dtype=float)
    step_limit = scene.GRIPPER_MAX_SPEED / SOLVER_RATE
    previous = np.inf
    for iteration in range(1, MAX_ITERATIONS + 1):
        points = kin.forward(q)
        errors = [weight * (targets[human] - points[robot]) for robot, human, weight in TASKS]
        jacobians = [weight * kin.jacobian(robot) for robot, _, weight in TASKS]
        e, jac = np.concatenate(errors), np.vstack(jacobians)
        cost = float(e @ e)
        if abs(previous - cost) < CONVERGED**2:
            break
        previous = cost
        dq = np.linalg.solve(jac.T @ jac + (LM_DAMPING * cost + 1e-12) * np.eye(len(q)), jac.T @ e)
        q = np.clip(q + np.clip(dq, -step_limit, step_limit), scene.GRIPPER_LOWER, scene.GRIPPER_UPPER)
    points = kin.forward(q)
    residual = {robot: float(np.linalg.norm(targets[human] - points[robot])) for robot, human, _ in TASKS}
    return q, residual, iteration


def retarget(tips: np.ndarray, wrist: np.ndarray, kin: GripperKinematics | None = None) -> dict:
    """Retarget a whole clip. Returns the joint path (T, 6), the error of each task and the steps of each frame."""
    kin = kin or GripperKinematics()
    targets = human_targets(tips, wrist)
    q = np.array([0.0, 0.0, 0.08, 0.0, 0.0, 0.0])
    path, residuals, iterations = [], {robot: [] for robot, _, _ in TASKS}, []
    for t in range(len(tips)):
        q, residual, used = solve_frame(kin, q, {k: v[t] for k, v in targets.items()})
        path.append(q.copy())
        iterations.append(used)
        for robot, value in residual.items():
            residuals[robot].append(value)
    return {"q": np.array(path), "residual": {k: np.array(v) for k, v in residuals.items()},
            "iterations": np.array(iterations), "joints": scene.GRIPPER_JOINTS}


def resample(values: np.ndarray, times: np.ndarray, new_times: np.ndarray) -> np.ndarray:
    """Linear interpolation over time (axis 0). The video has 10 frames each second, the robot 20 commands."""
    values = np.asarray(values, dtype=float)
    flat = values.reshape(len(values), -1)
    out = np.stack([np.interp(new_times, times, flat[:, i]) for i in range(flat.shape[1])], axis=1)
    return out.reshape((len(new_times),) + values.shape[1:])
