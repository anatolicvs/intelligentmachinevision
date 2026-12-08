"""SO-101 pick-cube with a word goal as a gymnasium environment (ours), for RLlib.

The world is `vla.nemotron_vla.so101_sim.Scene` (read only, not changed): SO101PickCube of MuJoCo Playground in CPU
MuJoCo, one fixed robot (build seed 0), goals "left" and "right" from `vla.nemotron_vla.pins.SO101_GOALS`.

Observation (26 float32 values):
  [0:24]  the policy observation of the task, as the rsl_rl expert sees it (pins.py:99-101):
          joint positions (6), joint velocities (6), gripper -> cube (3), cube -> goal (3), last action (6)
  [24:26] the word goal as a one-hot vector: [1, 0] = "left", [0, 1] = "right"
Action (6 float32 values): offsets of the joint targets from the hover pose, as the expert (task.py:124-136 of the
  Playground). The box is [-ACTION_LIMIT, ACTION_LIMIT]; RLlib clips the actions to it.
Reward: the reward of the task (the same terms and weights as for the expert).
Episode: 300 control steps of 0.02 s (pins.SO101_EVAL_SECONDS = 6 s), then `truncated`. The task can also end an
  episode early (NaN state or its own time limit): then `terminated` or `truncated` as the task reports it.
"""

from __future__ import annotations

import contextlib
import os

import gymnasium as gym
import numpy as np

GOALS = ("left", "right")
OBS_DIM = 26
ACT_DIM = 6
ACTION_LIMIT = 15.0          # the expert's actions reach |a| = 13 (largest of 5,000 demonstration steps)
EPISODE_STEPS = 300          # pins.SO101_EVAL_SECONDS / control step 0.02 s
OBS_LAYOUT = {"joint_pos": [0, 6], "joint_vel": [6, 12], "gripper_to_cube": [12, 15], "cube_to_goal": [15, 18],
              "last_action": [18, 24], "goal_one_hot": [24, 26]}


def goal_one_hot(goal: str) -> np.ndarray:
    v = np.zeros(len(GOALS), np.float32)
    v[GOALS.index(goal)] = 1.0
    return v


def make_obs(policy_obs: np.ndarray, goal: str) -> np.ndarray:
    """The 26-value observation from the 24-value task observation and the word goal."""
    return np.concatenate([np.asarray(policy_obs, np.float32).reshape(-1), goal_one_hot(goal)])


@contextlib.contextmanager
def _no_renderer(mujoco_module):
    """Scene() builds an offscreen renderer for its cameras. A state policy needs no images, and 100 EGL contexts
    on one GPU waste memory. This replaces mujoco.Renderer during the build only."""
    original = mujoco_module.Renderer
    mujoco_module.Renderer = lambda *args, **kwargs: None
    try:
        yield
    finally:
        mujoco_module.Renderer = original


def build_scene():
    """A Scene of so101_sim without a renderer. One torch thread: many env runners share the node."""
    os.environ.setdefault("MKL_CBWR", "COMPATIBLE")
    os.environ.setdefault("ATEN_CPU_CAPABILITY", "default")
    import torch
    torch.set_num_threads(1)
    from vla.nemotron_vla import so101_sim
    with _no_renderer(so101_sim.mujoco):
        return so101_sim.Scene()


class SO101WordGoalEnv(gym.Env):
    """Gymnasium API around so101_sim.Scene. env_config keys: "goals" (default both), "seed" (default 0)."""

    metadata = {"render_modes": []}

    def __init__(self, config: dict | None = None):
        worker = int(getattr(config, "worker_index", 0)) * 1000 + int(getattr(config, "vector_index", 0))
        config = dict(config or {})
        self.goals = tuple(config.get("goals", GOALS))
        self.episode_steps = int(config.get("episode_steps", EPISODE_STEPS))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-ACTION_LIMIT, ACTION_LIMIT, (ACT_DIM,), np.float32)
        self._rng = np.random.default_rng([int(config.get("seed", 0)), worker])
        self.scene = None
        self.goal = self.goals[0]
        self.t = 0

    def _obs(self, task_obs) -> np.ndarray:
        return make_obs(task_obs["policy"][0].numpy(), self.goal)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if self.scene is None:
            self.scene = build_scene()
        options = options or {}
        self.goal = options.get("goal") or self.goals[int(self._rng.integers(len(self.goals)))]
        episode_seed = int(options.get("episode_seed", self._rng.integers(2**31 - 1)))
        task_obs = self.scene.reset(self.goal, episode_seed)
        self.t = 0
        return self._obs(task_obs), {"goal": self.goal, "episode_seed": episode_seed}

    def step(self, action):
        import torch
        a = torch.as_tensor(np.asarray(action, np.float32).reshape(1, ACT_DIM))
        task_obs, reward, dones, extras = self.scene.wrapped.step(a)
        self.t += 1
        task_done = bool(dones.any())
        time_out = bool(extras.get("time_outs", torch.zeros(1)).any()) if task_done else False
        terminated = task_done and not time_out
        truncated = (task_done and time_out) or self.t >= self.episode_steps
        info = {}
        if terminated or truncated:
            info = self.scene.outcome()
        return self._obs(task_obs), float(reward.reshape(-1)[0]), terminated, truncated, info


def success_callback():
    """An RLlib callback class: logs the success of each finished episode as the metric `so101_success`."""
    from ray.rllib.callbacks.callbacks import RLlibCallback

    class SuccessCallback(RLlibCallback):
        def on_episode_end(self, *, episode, metrics_logger=None, **kwargs):
            info = episode.get_infos(-1) if episode.is_done else {}
            if metrics_logger is not None and isinstance(info, dict) and "success" in info:
                metrics_logger.log_value("so101_success", float(info["success"]), window=200)

    return SuccessCallback


def register(name: str = "SO101WordGoal-v0") -> str:
    """Registers the environment with Ray Tune under `name` (needed in every process that builds a config)."""
    from ray.tune.registry import register_env
    register_env(name, lambda cfg: SO101WordGoalEnv(cfg))
    return name
