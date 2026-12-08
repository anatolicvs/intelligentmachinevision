"""Safety supervisor, Damiao MIT CAN command packer, and LeRobot / RoboDojo deployment bridge for B601-DM."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hardware.rebot_b601_dm.kinematics_and_twin import B601_ACTUATOR_SPECS, B601_HOME_Q, ReBotB601Twin


@dataclass(frozen=True)
class DamiaoMITCommand:
    """One Damiao MIT impedance frame: tau = kp*(q_des - q) + kd*(dq_des - dq) + tau_ff."""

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
    stale_timeout_s: float = 0.15  # switch to damped gravity-hold if camera/state freezes
    damping_only_kd_scale: float = 1.5
    park_pose: np.ndarray = field(default_factory=lambda: B601_HOME_Q.copy())


class B601SafetySupervisor:
    """Hardware-grade safety interlock layer modeled after ml-halo & rebotarm_monitor_ros2 patterns."""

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
        """Validate policy target and emit 7 Damiao MIT CAN commands (6 arm + 1 gripper)."""
        q_cur = np.asarray(q_current, dtype=np.float64)
        dq_cur = np.asarray(dq_current, dtype=np.float64)
        q_raw = np.asarray(q_target_raw, dtype=np.float64)

        # 1. Fault checks: non-finite input, stale telemetry, or runaway velocity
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
            # Safe gravity-compensated damping mode (kp=0, kd boosted, arm neither drops nor snaps!)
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

        # 2. Slew-rate limit per control step + hard URDF joint limits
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
        """Minimum-jerk quintic ramp back to park pose for clack-free shutdown."""
        steps = max(int(round(duration_s * self.cfg.control_hz)), 2)
        s = np.linspace(0.0, 1.0, steps)[:, None]
        tau = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
        q0 = np.asarray(q_start, dtype=np.float64)[None, :]
        qf = self.cfg.park_pose[None, :]
        return q0 + tau * (qf - q0)


class ReBotB601PolicyBridge:
    """Translates between RoboDojo / LeRobot / VLA action chunks and B601-DM hardware observations."""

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
        """Format physical/twin B601-DM state into the standardized RoboDojo XPolicyLab wire contract."""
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
        """Format joint state matching `lerobot-robot-seeed-b601` (`seeed_b601_dm_follower`)."""
        vals = list(np.asarray(q_arm, dtype=np.float64)) + [float(gripper_open_m)]
        return {k: float(v) for k, v in zip(self.LEROBOT_STATE_KEYS, vals)}
