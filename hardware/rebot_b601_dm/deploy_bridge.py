"""Safety supervisor and observation dictionaries for the reBot-Arm B601-DM.

The supervisor returns MIT command records. Nothing here writes to the CAN bus.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hardware.rebot_b601_dm.kinematics_and_twin import B601_ACTUATOR_SPECS, B601_HOME_Q, ReBotB601Twin


@dataclass(frozen=True)
class DamiaoMITCommand:
    """One MIT command for a Damiao motor: tau = kp*(q_des - q) + kd*(dq_des - dq) + tau_ff.

    Arm joints are in rad. For the gripper, `q_des` is the finger opening in m.
    """

    can_id: int
    joint_name: str
    q_des: float
    dq_des: float
    kp: float
    kd: float
    tau_ff: float


@dataclass
class B601HardwareConfig:
    port: str = "/dev/ttyACM0"
    can_adapter: str = "damiao"  # "damiao" USB-CAN bridge or "socketcan" (can0)
    control_hz: float = 50.0
    max_step_rad: float = 0.06  # max per-step target jump (3.0 rad/s at 50 Hz)
    max_vel_rads: float = 2.5
    stale_timeout_s: float = 0.15  # an older observation latches the damped gravity hold
    damping_only_kd_scale: float = 1.5
    park_pose: np.ndarray = field(default_factory=lambda: B601_HOME_Q.copy())


class B601SafetySupervisor:
    """Limits each target step and the joint range. A fault latches a damped gravity hold until `reset`.

    Faults: non-finite input, a stale observation, or a joint speed above 2.5 times `max_vel_rads`.
    """

    def __init__(self, twin: ReBotB601Twin, cfg: B601HardwareConfig | None = None) -> None:
        self.twin = twin
        self.cfg = cfg or B601HardwareConfig()
        self.lower = twin.lower.copy()
        self.upper = twin.upper.copy()
        self.peak_tau = twin.peak_torques.copy()
        self.kp = np.array([s.default_kp for s in B601_ACTUATOR_SPECS[:6]], dtype=np.float64)
        self.kd = np.array([s.default_kd for s in B601_ACTUATOR_SPECS[:6]], dtype=np.float64)
        self.last_q_cmd = self.cfg.park_pose.copy()
        self.fault_latched: str | None = None

    def reset(self, q_current: np.ndarray) -> None:
        self.last_q_cmd = np.clip(np.asarray(q_current, dtype=np.float64), self.lower, self.upper)
        self.fault_latched = None

    def compute_safe_mit_commands(
        self,
        q_target_raw: np.ndarray,
        q_current: np.ndarray,
        dq_current: np.ndarray,
        gripper_open_m: float = 0.04,
        obs_age_s: float = 0.0,
        payload_kg: float = 0.0,
    ) -> tuple[list[DamiaoMITCommand], dict[str, Any]]:
        """Check the policy target; return 7 commands (6 arm joints, 1 gripper) and a status dictionary."""
        q_cur = np.asarray(q_current, dtype=np.float64)
        dq_cur = np.asarray(dq_current, dtype=np.float64)
        q_raw = np.asarray(q_target_raw, dtype=np.float64)

        if not (np.all(np.isfinite(q_raw)) and np.all(np.isfinite(q_cur)) and np.all(np.isfinite(dq_cur))):
            self.fault_latched = "non_finite_state_or_action"
        elif obs_age_s > self.cfg.stale_timeout_s:
            self.fault_latched = f"stale_observation_{obs_age_s:.3f}s"
        elif float(np.max(np.abs(dq_cur))) > self.cfg.max_vel_rads * 2.5:
            self.fault_latched = "overspeed_guard"

        tau_ff = self.twin.gravity_and_payload_torque(
            q_cur if np.all(np.isfinite(q_cur)) else self.last_q_cmd,
            payload_kg=payload_kg,
        )
        tau_ff = np.clip(tau_ff, -0.85 * self.peak_tau, 0.85 * self.peak_tau)

        if self.fault_latched is not None:
            # Damped gravity hold: no position gain, more damping, gravity torque as feed-forward.
            cmds = [
                DamiaoMITCommand(
                    can_id=B601_ACTUATOR_SPECS[i].can_cmd_id,
                    joint_name=B601_ACTUATOR_SPECS[i].joint_name,
                    q_des=float(self.last_q_cmd[i]),
                    dq_des=0.0,
                    kp=0.0,
                    kd=float(self.kd[i] * self.cfg.damping_only_kd_scale),
                    tau_ff=float(tau_ff[i]),
                )
                for i in range(6)
            ]
            cmds.append(DamiaoMITCommand(0x07, "finger_left", float(np.clip(gripper_open_m, 0.0, 0.05)), 0.0, 0.0, 1.5, 0.0))
            return cmds, {"safe": False, "fault": self.fault_latched, "mode": "damped_gravity_hold"}

        # Limit the step, then stay 0.01 rad inside the joint limits.
        delta = np.clip(q_raw - self.last_q_cmd, -self.cfg.max_step_rad, self.cfg.max_step_rad)
        q_cmd = np.clip(self.last_q_cmd + delta, self.lower + 0.01, self.upper - 0.01)
        self.last_q_cmd = q_cmd.copy()

        cmds = [
            DamiaoMITCommand(
                can_id=B601_ACTUATOR_SPECS[i].can_cmd_id,
                joint_name=B601_ACTUATOR_SPECS[i].joint_name,
                q_des=float(q_cmd[i]),
                dq_des=0.0,
                kp=float(self.kp[i]),
                kd=float(self.kd[i]),
                tau_ff=float(tau_ff[i]),
            )
            for i in range(6)
        ]
        g_clamped = float(np.clip(gripper_open_m, 0.0, 0.05))
        cmds.append(DamiaoMITCommand(0x07, "finger_left", g_clamped, 0.0, 30.0, 1.0, 0.0))
        return cmds, {"safe": True, "fault": None, "mode": "mit_impedance", "max_delta_rad": float(np.max(np.abs(delta)))}

    def plan_park_ramp(self, q_start: np.ndarray, duration_s: float = 2.0) -> np.ndarray:
        """Return a minimum-jerk (quintic) joint path to the park pose, one row per control step."""
        steps = max(int(round(duration_s * self.cfg.control_hz)), 2)
        s = np.linspace(0.0, 1.0, steps)[:, None]
        tau = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
        q0 = np.asarray(q_start, dtype=np.float64)[None, :]
        qf = self.cfg.park_pose[None, :]
        return q0 + tau * (qf - q0)


class ReBotB601PolicyBridge:
    """Packs the joint state into RoboDojo and LeRobot observation dictionaries. It converts no actions."""

    LEROBOT_STATE_KEYS = (
        "shoulder_pan.pos",
        "shoulder_lift.pos",
        "elbow_flex.pos",
        "wrist_flex.pos",
        "wrist_yaw.pos",
        "wrist_roll.pos",
        "gripper.pos",
    )

    def __init__(self, twin: ReBotB601Twin | None = None, cfg: B601HardwareConfig | None = None) -> None:
        self.twin = twin or ReBotB601Twin()
        self.supervisor = B601SafetySupervisor(self.twin, cfg=cfg)

    def pack_robodojo_obs(
        self,
        q_arm: np.ndarray,
        gripper_open_m: float,
        wrist_rgb: np.ndarray | None = None,
        overhead_rgb: np.ndarray | None = None,
        instruction: str = "pick up the target object and place it in the bin",
    ) -> dict[str, Any]:
        """Return a RoboDojo-style observation: arm in rad, gripper opening from 0 to 1.

        Images go to `images/cam_high` and `images/cam_wrist`. XPolicyLab reads `vision/<camera>/color` instead.
        """
        obs: dict[str, Any] = {
            "instruction": instruction,
            "state": {
                "arm_joint_state": np.asarray(q_arm, dtype=np.float32),
                "ee_joint_state": np.array([gripper_open_m / 0.05], dtype=np.float32),
            },
            "additional_info": {
                "robot_model": "seeed_rebot_b601_dm",
                "frequency": int(self.supervisor.cfg.control_hz),
                "data_format_version": "v1.0",
            },
        }
        if wrist_rgb is not None or overhead_rgb is not None:
            obs["images"] = {}
            if overhead_rgb is not None:
                obs["images"]["cam_high"] = np.asarray(overhead_rgb, dtype=np.uint8)
            if wrist_rgb is not None:
                obs["images"]["cam_wrist"] = np.asarray(wrist_rgb, dtype=np.uint8)
        return obs

    def pack_lerobot_obs(self, q_arm: np.ndarray, gripper_open_m: float) -> dict[str, float]:
        """Return the joint state under the key names of the `lerobot-robot-seeed-b601` plugin.

        The arm values are in rad and the gripper value is in m. The plugin uses degrees.
        """
        vals = list(np.asarray(q_arm, dtype=np.float64)) + [float(gripper_open_m)]
        return {k: float(v) for k, v in zip(self.LEROBOT_STATE_KEYS, vals)}
