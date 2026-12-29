"""CPU MuJoCo player of the G1 walking policy: ONNX drives legs and waist, the caller drives arms and hands.

The player steps the G1 with hands (model.build_model, 43 actuators) with the MuJoCo C engine.
At 50 Hz it reads the observation (layout.OBS_FIELDS), runs the ONNX policy and writes ctrl:
15 leg and waist targets from the policy, 14 arm and 14 finger targets from the caller
(for example the pi0.5 policy). Then it runs 10 physics steps of 2 ms. The state changes only
through mj_step: qpos is written once, in reset().

  from real2sim2real.robots.g1_loco.player import G1LocoPlayer
  p = G1LocoPlayer()                       # policy: $R2S_G1_LOCO/policy.onnx
  p.reset()
  for _ in range(500):
      p.step(command=(0.4, 0.0, 0.0), arm_targets=None)   # None keeps the default arm pose

The policy file comes from the environment variable R2S_G1_LOCO (a folder with policy.onnx),
default $IMV_DATA/real2sim2real/g1_loco.
"""
from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np

from . import layout as L
from . import model as M

FALL_HEIGHT = 0.4      # pelvis height below this: fallen (as the training termination)
FALL_TORSO_UP = 0.3    # z of the torso up axis below this: fallen


def policy_dir() -> Path:
    if "R2S_G1_LOCO" in os.environ:
        return Path(os.environ["R2S_G1_LOCO"])
    return Path(os.environ.get("IMV_DATA", Path.home() / "imv_data")) / "real2sim2real" / "g1_loco"


def default_onnx() -> Path:
    return policy_dir() / "policy.onnx"


def observation_from_data(model: mujoco.MjModel, data: mujoco.MjData, ix: M.Index, command, phase,
                          last_action) -> np.ndarray:
    """The policy observation of a physics state (NumPy twin of env.G1LocoEnv._get_obs without noise)."""
    gyro = data.sensor("gyro_pelvis").data
    linvel = data.sensor("local_linvel_pelvis").data
    gravity = data.site_xmat[ix.pelvis_imu].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
    phase = np.asarray(phase, dtype=np.float64)
    return L.pack_obs({
        "local_linvel": linvel, "gyro": gyro, "gravity": gravity, "command": command,
        "q_policy": data.qpos[ix.q_pol] - ix.default_pol, "dq_policy": data.qvel[ix.v_pol],
        "q_arm": data.qpos[ix.q_arm] - ix.default_arm, "dq_arm": data.qvel[ix.v_arm],
        "last_action": last_action, "phase": np.concatenate([np.cos(phase), np.sin(phase)]),
    })


def crosscheck_from_npz(path: Path) -> float:
    """Largest difference between training observations (saved by export.py) and observation_from_data."""
    z = np.load(path)
    model = M.build_model()
    ix = M.Index(model)
    d = mujoco.MjData(model)
    worst = 0.0
    for t in range(z["obs"].shape[0]):
        d.qpos[:], d.qvel[:] = z["qpos"][t], z["qvel"][t]
        d.sensordata[:] = z["sensordata"][t]
        d.site_xmat[:] = z["site_xmat"][t]
        o = observation_from_data(model, d, ix, z["command"][t], z["phase"][t], z["last_action"][t])
        worst = max(worst, float(np.max(np.abs(o - z["obs"][t]))))
    return worst


class G1LocoPlayer:
    def __init__(self, onnx_path: str | Path | None = None, payload: tuple[str, float] | None = None,
                 gait_freq: float = L.PLAYER_GAIT_FREQ, model: mujoco.MjModel | None = None):
        import onnxruntime as ort
        self.model = model if model is not None else M.build_model(payload)
        self.data = mujoco.MjData(self.model)
        self.ix = M.Index(self.model)
        from real2sim2real.tools import weights
        path = weights.find(onnx_path if onnx_path is not None else default_onnx())
        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.phase_dt = 2 * np.pi * L.CTRL_DT * gait_freq
        self.key_id = self.model.key("knees_bent").id
        self.torso_up_adr = self.model.sensor_adr[self.model.sensor("upvector_torso").id] + 2
        self.reset()

    # The only place that writes qpos.
    def reset(self, base_xy: tuple[float, float] = (0.0, 0.0), yaw: float = 0.0, command=(0.0, 0.0, 0.0),
              arm_pose: np.ndarray | None = None) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key_id)
        self.data.qpos[0:2] = base_xy
        self.data.qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        self.arm_targets = self.ix.default_arm.copy() if arm_pose is None else np.asarray(arm_pose, float).copy()
        self.data.qpos[self.ix.q_arm] = self.arm_targets
        self.hand_targets = self.ix.default_hand.copy()
        self.data.ctrl[self.ix.a_arm] = self.arm_targets
        mujoco.mj_forward(self.model, self.data)
        self.command = np.asarray(command, dtype=np.float64)
        self.phase = L.initial_phase(self.command)
        self.last_action = np.zeros(len(L.POLICY_JOINTS), dtype=np.float32)
        self.steps = 0

    def observation(self) -> np.ndarray:
        return observation_from_data(self.model, self.data, self.ix, self.command, self.phase, self.last_action)

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.session.run(None, {"obs": obs.reshape(1, -1)})[0][0]

    def step(self, command=None, arm_targets=None, hand_targets=None) -> np.ndarray:
        """One 20 ms control step. Returns the policy action (15 values in [-1, 1])."""
        if command is not None:
            self.command = np.asarray(command, dtype=np.float64)
        if arm_targets is not None:
            self.arm_targets = np.asarray(arm_targets, dtype=np.float64)
        if hand_targets is not None:
            self.hand_targets = np.asarray(hand_targets, dtype=np.float64)
        action = self.act(self.observation())
        d = self.data
        d.ctrl[self.ix.a_pol] = self.ix.default_pol + L.ACTION_SCALE * action
        d.ctrl[self.ix.a_arm] = self.arm_targets
        d.ctrl[self.ix.a_hand] = self.hand_targets
        self._physics()
        self.phase = L.advance_phase(self.phase, self.command, self.phase_dt)
        self.last_action = action.astype(np.float32)
        self.steps += 1
        return action

    def _physics(self) -> None:
        """N_SUBSTEPS physics steps with the current ctrl. A subclass may route them through a guard."""
        for _ in range(L.N_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)

    def base_velocity(self) -> np.ndarray:
        """(vx, vy) in the pelvis IMU frame and the yaw rate: the quantities the command asks for."""
        v = self.data.sensor("local_linvel_pelvis").data
        w = self.data.sensor("gyro_pelvis").data
        return np.array([v[0], v[1], w[2]])

    def fallen(self) -> bool:
        return bool(self.data.qpos[2] < FALL_HEIGHT or self.data.sensordata[self.torso_up_adr] < FALL_TORSO_UP)
