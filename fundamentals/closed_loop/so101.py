"""The chapter algorithms on the SO-101 arm model: PD, PID and LQR joint control.

The real SO-101 servo takes a position target; the PD loop is inside the servo.
This module switches the position actuators of the MuJoCo model off and applies
joint torques directly. Thus the feedback loop is in your own code and you can
see what each term does.

Model: third_party/mujoco_menagerie/robotstudio_so101/scene.xml
  state x = [6 joint angles in rad, 6 joint speeds in rad/s]
  input u = 6 joint torques in N m, limited to +-2.94 N m (the model's forcerange)

Run (from the repository root):
  pixi run -e pora python -m fundamentals.closed_loop.so101
"""

import pathlib

import mujoco
import numpy as np

from fundamentals.closed_loop import lqr, systems
from fundamentals.closed_loop.pid import PID

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCENE = ROOT / "third_party" / "mujoco_menagerie" / "robotstudio_so101" / "scene.xml"

# Hover pose of the pick task, in rad.
# Source: mujoco_playground/robots/so101/real/constant.py:101-103.
HOVER = np.array([-0.192, -0.262, 0.253, 1.13, 0.0793, 0.80])
TORQUE_LIMIT = 2.94   # N m. Source: robotstudio_so101/so101.xml:38 (forcerange).
CONTROL_DT = 0.02     # s. 50 Hz, the control rate of the SO101PickCube task.


class So101Torque:
    """The SO-101 model with direct joint torque input."""

    def __init__(self, payload_kg: float = 0.0):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        # Switch the built-in position actuators off. We apply torques ourselves.
        self.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
        if payload_kg:
            body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
            self.model.body_mass[body] += payload_kg
        self.data = mujoco.MjData(self.model)
        self.substeps = round(CONTROL_DT / self.model.opt.timestep)
        self.nq = self.model.nq

    def set_state(self, x: np.ndarray) -> None:
        self.data.qpos[:] = x[: self.nq]
        self.data.qvel[:] = x[self.nq:]
        mujoco.mj_forward(self.model, self.data)

    def state(self) -> np.ndarray:
        return np.concatenate([self.data.qpos, self.data.qvel])

    def step(self, torque: np.ndarray) -> np.ndarray:
        """Applies the torque for one control period. Returns the new state."""
        self.data.qfrc_applied[:] = np.clip(torque, -TORQUE_LIMIT, TORQUE_LIMIT)
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        return self.state()

    def discrete_dynamics(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """x_next = f(x, u) for one control period, without the torque limit."""
        self.set_state(x)
        self.data.qfrc_applied[:] = u
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        return self.state()

    def gravity_torque(self, q: np.ndarray) -> np.ndarray:
        """The torque that holds the arm still at pose q. This is the feedforward term."""
        self.set_state(np.concatenate([q, np.zeros(self.nq)]))
        return self.data.qfrc_bias.copy()


def design_lqr(arm: So101Torque, q_ref=HOVER, q_weight=400.0, v_weight=1.0, r_weight=1.0):
    """Linearizes the arm at the pose q_ref and solves the discrete LQR problem.

    Returns (K, u_ref, x_ref, closed-loop eigenvalue magnitudes).
    Law:  u = u_ref - K (x - x_ref)     (section 3.2.2)
    """
    x_ref = np.concatenate([q_ref, np.zeros(arm.nq)])
    u_ref = arm.gravity_torque(q_ref)
    A, B = systems.linearize(arm.discrete_dynamics, x_ref, u_ref, eps=1e-4)
    Q = np.diag([q_weight] * arm.nq + [v_weight] * arm.nq)
    R = r_weight * np.eye(arm.nq)
    K, _, _ = lqr.lqr_discrete_infinite(A, B, Q, R, tol=1e-8, max_iters=100000)
    return K, u_ref, x_ref, np.abs(np.linalg.eigvals(A - B @ K))


def run(controller: str, payload_kg: float = 0.0, seconds: float = 6.0, kp=20.0, ki=40.0, kd=1.0):
    """Holds the hover pose, with a push at t = 2 s. Returns a result dict.

    controller: "pd", "pid" or "lqr".
    payload_kg: mass that the controller does not know about, added to the gripper.
    The push is 1.5 N m on the shoulder_lift joint for 0.2 s.
    """
    arm = So101Torque(payload_kg)
    design_arm = So101Torque(0.0)   # the controller knows only the model without payload
    if controller == "lqr":
        K, u_ref, x_ref, _ = design_lqr(design_arm)
    else:
        pids = [PID(kp, ki if controller == "pid" else 0.0, kd, CONTROL_DT) for _ in range(arm.nq)]

    start = HOVER + 0.1   # start 0.1 rad away from the target on each joint
    arm.set_state(np.concatenate([start, np.zeros(arm.nq)]))
    steps = round(seconds / CONTROL_DT)
    errors = np.zeros((steps, arm.nq))
    for k in range(steps):
        x = arm.state()
        if controller == "lqr":
            u = u_ref - K @ (x - x_ref)
        else:
            u = np.array([pid.step(HOVER[j], x[j]) for j, pid in enumerate(pids)])
        if 2.0 <= k * CONTROL_DT < 2.2:
            u = u.copy()
            u[1] += 1.5   # the push
        arm.step(u)
        errors[k] = arm.data.qpos - HOVER
    size = np.abs(errors).max(axis=1)
    return {
        "controller": controller,
        "payload_kg": payload_kg,
        "error_before_push": float(size[round(1.9 / CONTROL_DT)]),
        "peak_error_after_push": float(size[round(2.0 / CONTROL_DT):].max()),
        "final_error": float(size[-1]),
        "errors": errors,
    }


def main() -> None:
    print("Hold the SO-101 hover pose. Largest joint error in rad.")
    print(f"{'controller':<10} {'payload':>8} {'at 1.9 s':>9} {'peak after push':>16} {'at 6 s':>8}")
    for payload in (0.0, 0.1):
        for controller in ("pd", "pid", "lqr"):
            r = run(controller, payload)
            print(f"{controller:<10} {payload:>6.1f}kg {r['error_before_push']:>9.4f} "
                  f"{r['peak_error_after_push']:>16.4f} {r['final_error']:>8.4f}")


if __name__ == "__main__":
    main()
