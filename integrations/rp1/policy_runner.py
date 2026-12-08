"""Run an RP1 ONNX policy in plain CPU MuJoCo (ours): the sim-to-sim path that upstream does not ship.

The loop follows the deploy node of roboparty_inference. We wrote this code from its behavior,
we copied no line of it. The line numbers below name the rule that each part follows.

  observation fields   roboparty_inference/src/obs_manager.cpp:190-246
  stacking of frames   roboparty_inference/src/inference_node.cpp:35-62
  action to target     roboparty_inference/src/inference_node.cpp:523-528
  target low-pass      roboparty_inference/src/inference_node.cpp:354-356
  fall rule            roboparty_inference/src/obs_manager.cpp:203-207

Needs: mujoco, numpy, onnxruntime, pyyaml.
"""

from __future__ import annotations

import dataclasses
import pathlib

import mujoco
import numpy as np

import rp1_common as rc


class ObservationStack:
    """History of the last `frames` policy frames, laid out as the deploy node does.

    obs_major:   field 1 of all frames (oldest first), then field 2 of all frames, ...
    frame_major: all fields of the oldest frame, ..., all fields of the newest frame.
    The first frame after a reset fills the whole history.
    """

    def __init__(self, layout: list[tuple[str, int]], frames: int, order: str) -> None:
        if order not in ("obs_major", "frame_major"):
            raise ValueError(f"unsupported stack order: {order}")
        self.layout, self.frames, self.order = layout, frames, order
        self.frame_size = sum(size for _, size in layout)
        self._history = np.zeros((frames, self.frame_size), dtype=np.float32)
        self._empty = True

    def reset(self) -> None:
        self._history[:] = 0.0
        self._empty = True

    def push(self, frame: np.ndarray) -> np.ndarray:
        """Add the newest frame and return the flat policy input."""
        if frame.shape != (self.frame_size,):
            raise ValueError(f"frame has shape {frame.shape}, expected ({self.frame_size},)")
        if self._empty:
            self._history[:] = frame
            self._empty = False
        else:
            self._history[:-1] = self._history[1:]
            self._history[-1] = frame
        if self.order == "frame_major":
            return self._history.reshape(-1).copy()
        parts, offset = [], 0
        for _, size in self.layout:
            parts.append(self._history[:, offset:offset + size].reshape(-1))
            offset += size
        return np.concatenate(parts)

    def layout_table(self) -> list[dict]:
        """One row for each block of the flat policy input: field, frame, first and last index."""
        rows, index = [], 0
        if self.order == "obs_major":
            for name, size in self.layout:
                for frame in range(self.frames):
                    rows.append({"field": name, "frame": frame - self.frames + 1, "start": index,
                                 "stop": index + size - 1, "size": size})
                    index += size
        else:
            for frame in range(self.frames):
                for name, size in self.layout:
                    rows.append({"field": name, "frame": frame - self.frames + 1, "start": index,
                                 "stop": index + size - 1, "size": size})
                    index += size
        return rows


class OnnxPolicy:
    """One ONNX file with one input [1, obs] and one output [1, actions]."""

    def __init__(self, path: pathlib.Path, obs_size: int, action_size: int) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.path = pathlib.Path(path)
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1:
            raise ValueError(f"{path}: {len(inputs)} inputs; this runner supports one")
        self.input_name, self.output_name = inputs[0].name, outputs[0].name
        self.input_shape, self.output_shape = inputs[0].shape, outputs[0].shape
        if self.input_shape[-1] != obs_size:
            raise ValueError(f"{path}: input size {self.input_shape[-1]}, the config gives {obs_size}")
        if self.output_shape[-1] != action_size:
            raise ValueError(f"{path}: output size {self.output_shape[-1]}, the config gives {action_size}")

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.session.run([self.output_name], {self.input_name: obs[None].astype(np.float32)})[0][0]


@dataclasses.dataclass
class Timing:
    """Timing of the loop. `deploy` reads it from the deploy config. `train` uses the upstream task."""

    name: str
    timestep: float      # physics step and control period [s]
    decimation: int      # control periods for each policy step
    alpha: float         # low-pass factor of the joint target for each control period

    @staticmethod
    def deploy(cfg: rc.DeployConfig) -> "Timing":
        return Timing("deploy", cfg.dt, cfg.decimation, cfg.act_alpha)

    @staticmethod
    def train() -> "Timing":
        # robolab/robolab/tasks/direct/base/base_config.py:257-259: decimation 4, physics dt 0.005 s.
        return Timing("train", 0.005, 4, 1.0)

    @property
    def policy_dt(self) -> float:
        return self.timestep * self.decimation


class Rp1Simulation:
    """RP1 in MuJoCo with the deploy control loop around an ONNX policy."""

    def __init__(self, variant: rc.Variant, cfg: rc.DeployConfig, policy, timing: Timing | None = None) -> None:
        self.variant, self.cfg, self.policy = variant, cfg, policy
        self.timing = timing or Timing.deploy(cfg)
        self.model = rc.load_mjcf(variant, floor=True)
        self.model.opt.timestep = self.timing.timestep
        self.data = mujoco.MjData(self.model)
        self.joints = rc.joint_map(self.model)
        if self.joints.actuator.size != cfg.joint_num:
            raise ValueError(f"model has {self.joints.actuator.size} torque motors, config has {cfg.joint_num}")
        if not np.array_equal(np.sort(cfg.usd2urdf), np.arange(cfg.joint_num)):
            raise ValueError("usd2urdf is not a permutation")
        self.qadr, self.vadr = rc.free_joint_addresses(self.model)
        self.stack = ObservationStack(cfg.obs_layout, cfg.frame_stack, cfg.stack_order)
        limits = rc.urdf_joint_limits(variant.urdf_path)
        self.velocity_limit = np.array([limits[name]["velocity"] for name in self.joints.names])
        self.command = np.zeros(3)
        self.last_output = np.zeros(cfg.joint_num, dtype=np.float32)
        self.target = cfg.default_angle.copy()
        self.filtered_target = cfg.default_angle.copy()
        self.torque = np.zeros(cfg.joint_num)

    # ------------------------------------------------------------------ state
    @property
    def joint_pos(self) -> np.ndarray:
        return self.data.qpos[self.joints.qpos]

    @property
    def joint_vel(self) -> np.ndarray:
        return self.data.qvel[self.joints.dof]

    @property
    def base_quat(self) -> np.ndarray:
        return self.data.qpos[self.qadr + 3:self.qadr + 7]

    @property
    def base_ang_vel(self) -> np.ndarray:
        """Angular velocity of the base in the base frame (MuJoCo free joint convention)."""
        return self.data.qvel[self.vadr + 3:self.vadr + 6]

    def base_lin_vel_yaw_frame(self) -> np.ndarray:
        """Linear velocity of the base in the frame that has the base yaw and a vertical z axis."""
        w, x, y, z = self.base_quat
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        vx, vy = self.data.qvel[self.vadr:self.vadr + 2]
        return np.array([np.cos(yaw) * vx + np.sin(yaw) * vy, -np.sin(yaw) * vx + np.cos(yaw) * vy])

    def gravity_b(self) -> np.ndarray:
        return rc.projected_gravity(self.base_quat)

    def fallen(self) -> bool:
        return bool(self.gravity_b()[2] > self.cfg.gravity_z_upper)

    # ------------------------------------------------------------------ loop
    def reset(self, rng: np.random.Generator | None = None, joint_noise: float = 0.0, yaw: float = 0.0) -> None:
        """Default pose on the floor. Optional uniform joint noise [rad] and base yaw [rad]."""
        angles = self.cfg.default_angle.copy()
        if rng is not None and joint_noise > 0.0:
            angles += rng.uniform(-joint_noise, joint_noise, size=angles.shape)
        rc.set_pose(self.model, self.data, self.joints, angles, clearance=0.001)
        self.data.qpos[self.qadr + 3:self.qadr + 7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
        mujoco.mj_forward(self.model, self.data)
        self.stack.reset()
        self.command[:] = 0.0
        self.last_output[:] = 0.0
        self.target = self.cfg.default_angle.copy()
        self.filtered_target = self.cfg.default_angle.copy()
        self.torque[:] = 0.0

    def set_command(self, command) -> None:
        """Velocity command (vx, vy, yaw rate), clipped to the range of the deploy config."""
        self.command = np.clip(np.asarray(command, dtype=np.float64), self.cfg.clip_cmd[:, 0], self.cfg.clip_cmd[:, 1])

    def frame(self) -> np.ndarray:
        """One policy frame in the order of the config layout."""
        cfg, scale, order = self.cfg, self.cfg.obs_scales, self.cfg.usd2urdf
        fields = {
            "ang_vel": self.base_ang_vel * scale["ang_vel"],
            "gravity_b": self.gravity_b() * scale["gravity_b"],
            "cmd_vel": self.command * np.array([scale["lin_vel"], scale["lin_vel"], scale["ang_vel"]]),
            "dof_pos": (self.joint_pos[order] - cfg.default_angle[order]) * scale["dof_pos"],
            "dof_vel": self.joint_vel[order] * scale["dof_vel"],
            "last_action": self.last_output,
            "interrupt": np.zeros(1),
        }
        parts = []
        for name, size in cfg.obs_layout:
            if name not in fields:
                raise ValueError(f"observation field '{name}' is not supported by this runner")
            if fields[name].shape != (size,):
                raise ValueError(f"field {name}: size {fields[name].shape[0]}, the layout gives {size}")
            parts.append(fields[name])
        frame = np.concatenate(parts).astype(np.float32)
        return np.clip(frame, -cfg.clip_observations, cfg.clip_observations)

    def policy_step(self) -> np.ndarray:
        """Build the observation, run the policy, set the new joint target. Returns the policy input."""
        cfg = self.cfg
        obs = self.stack.push(self.frame())
        output = np.asarray(self.policy(obs), dtype=np.float32)
        self.last_output = cfg.action_rescale * np.clip(output, -cfg.clip_actions, cfg.clip_actions)
        self.target[cfg.usd2urdf] = self.last_output * cfg.action_scale[cfg.usd2urdf] + cfg.default_angle[cfg.usd2urdf]
        return obs

    def control_step(self) -> None:
        """One control period: filter the target, compute the PD torque, step the physics."""
        cfg, alpha = self.cfg, self.timing.alpha
        self.filtered_target = alpha * self.target + (1.0 - alpha) * self.filtered_target
        torque = cfg.kp * (self.filtered_target - self.joint_pos) - cfg.kd * self.joint_vel
        self.torque = np.clip(torque, -self.joints.torque_limit, self.joints.torque_limit)
        self.data.ctrl[:] = 0.0
        self.data.ctrl[self.joints.actuator] = self.torque
        mujoco.mj_step(self.model, self.data)

    def step(self) -> np.ndarray:
        """One policy period: one policy step and `decimation` control steps."""
        obs = self.policy_step()
        for _ in range(self.timing.decimation):
            self.control_step()
        return obs
