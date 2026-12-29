"""RoboDojo (XPolicyLab) policy adapter for a MuJoCo Playground PPO checkpoint.

The class has the XPolicyLab policy contract (XPolicyLab/model_template.py):
update_obs, update_obs_batch, get_action, get_action_batch, reset. A RoboDojo
policy server calls these methods for each WebSocket request.

Observation schema (single arm, RoboDojo keys plus one extension):
  state.arm_joint_state      5 values, SO-101 arm joints (rad, offset from the home pose)
  state.ee_joint_state       1 value, gripper joint (rad, offset from the home pose)
  additional_info.policy_obs dict: observation group name -> flat float32 array.
                             This is the actor input of the training environment.
The model reads only policy_obs. The extension is necessary: the state policy
reads the cube position, and the RoboDojo schema has no key for object state.

Action schema: get_action returns a chunk (list) of length 1 with
  arm_joint_state  5 values
  ee_joint_state   1 value
The values are the raw policy output, not joint targets in rad. The task
converts them (pick_cube/so101/task.py):
  SO101PickCube        target = hover pose + scale * action   (TransformActions, line 129)
  SO101PickCubeVision  target += smooth(scale * clip(action, -1, 1))   (DeltaActions, line 319)
"""

import copy
import dataclasses
import pathlib

import numpy as np
import tensordict
import torch

from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl.rsl_rl import checkpoint as checkpoint_lib
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper
from rsl_rl import runners

ARM_DIM = 5


class Model:
    def __init__(self, model_cfg: dict):
        self.cfg = model_cfg
        self.env_name = model_cfg.get("task_name") or "SO101PickCube"
        self.device = model_cfg.get("device") or "cpu"
        run = pathlib.Path(model_cfg["ckpt_name"])

        entry = env_registry.get(self.env_name)
        runner_cfg = copy.deepcopy(entry.runner_cfg)
        runner_cfg.nworld = 1
        # rsl_rl takes the observation shapes of the actor from an environment. One CPU world is enough.
        shape_env = vecenv_wrapper.RslRlVecEnvWrapper(
            entry.env_builder(nworld=1, device=self.device, impl="cpp"),
            cfg=runner_cfg.vecenv_wrapper_cfg,
        )
        runner = runners.OnPolicyRunner(shape_env, dataclasses.asdict(runner_cfg), device=self.device)
        path = str(run)
        if run.is_dir():
            path = checkpoint_lib.get_latest_checkpoint(path)
            if path is None:
                raise FileNotFoundError(f"no model_*.pt in {run}")
        runner.load(path, load_cfg={"actor": True}, map_location=self.device)
        self.actor = runner.get_inference_policy(device=self.device)
        shape_env.close()
        self.checkpoint = path
        self._obs = None
        print(f"[PlaygroundPPO] env={self.env_name} checkpoint={path} device={self.device}")

    def update_obs(self, obs: dict) -> None:
        groups = obs["additional_info"]["policy_obs"]
        self._obs = tensordict.TensorDict(
            # The WebSocket codec gives read-only arrays; copy before torch wraps them.
            {k: torch.as_tensor(np.array(v, dtype=np.float32), device=self.device).reshape(1, -1)
             for k, v in groups.items()},
            batch_size=[1],
        )

    def update_obs_batch(self, obs_list: list) -> None:
        if len(obs_list) != 1:
            raise NotImplementedError("PlaygroundPPO serves one environment (eval_batch: false)")
        self.update_obs(obs_list[0])

    def get_action(self) -> list:
        if self._obs is None:
            raise RuntimeError("get_action before update_obs")
        with torch.inference_mode():
            action = self.actor(self._obs)[0].cpu().numpy().astype(np.float32)
        return [{"arm_joint_state": action[:ARM_DIM], "ee_joint_state": action[ARM_DIM:]}]

    def get_action_batch(self, env_idx_list=None) -> list:
        return [self.get_action()]

    def reset(self) -> None:
        self._obs = None
        if hasattr(self.actor, "reset"):
            self.actor.reset()
