"""Lesson 10 helpers (ours): the batch cart-pole, the managers of a toy RL environment, scripted rewards, plots.

Nothing here is a task. exercise.py and solution.py call these pieces in their own order.

Sources of the numbers (open code, not the NVIDIA pages):
  Isaac Lab 3.0.0 (BSD-3-Clause), isaaclab_tasks/core/cartpole/cartpole_manager_env_cfg.py: the reward terms and
    weights, the terminations, the reset ranges, the action scale 100, dt 1/120, decimation 2, episode 5 s.
  Isaac Lab 3.0.0, isaaclab_assets/robots/cartpole.py: cart damping 10 N s/m, effort limit 400 N.
  Newton (Apache-2.0), newton/examples/assets/cartpole_single_pendulum.usda: cart 1 kg, pole 1 kg, pole centre of
    mass 0.47 m above the hinge, pole box 0.04 x 0.06 x 1.0 m.
  Isaac Lab 3.0.0, isaaclab/managers/reward_manager.py: the reward is the weighted sum times the step duration; the
    log divides each episodic sum by the maximum episode length in seconds.
  rsl_rl 5.5.1 (BSD-3-Clause; the RoboParty fork in the Isaac Lab venv of integrations/rp1/), rsl_rl/algorithms/ppo.py:
    the time-out bootstrap with the value before the step.
The cart-pole model and the SO-101 reward sequences are ours.
"""

from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from physical_ai import course
from physical_ai.common import plots

HERE = pathlib.Path(__file__).resolve().parent

# ----------------------------------------------------------------------------------------------- the cart-pole


@dataclass(frozen=True)
class Cartpole:
    """A cart on a rail and a pole on a hinge. State s = (x, theta, x_dot, theta_dot); theta = 0 is upright.

    A positive theta tilts the pole towards +x. The cart damper acts as an explicit force -damping * x_dot.
    """

    cart_mass: float = 1.0          # kg, cartpole_single_pendulum.usda
    pole_mass: float = 1.0          # kg, same file
    com: float = 0.47               # m, hinge to the pole centre of mass, same file
    pole_inertia: float = 1.0 * (0.06 ** 2 + 1.0 ** 2) / 12.0   # kg m^2 about the centre of mass (box 0.06 x 1.0)
    damping: float = 10.0           # N s/m on the cart, Isaac Lab cartpole asset
    effort_limit: float = 400.0     # N, same asset
    g: float = 9.81                 # m/s^2


CARTPOLE = Cartpole()


def accelerations(state: np.ndarray, force: np.ndarray, p: Cartpole = CARTPOLE) -> np.ndarray:
    """(x_dd, theta_dd) of each cart-pole from the Lagrange equations. state (..., 4), force (...) in N.

        (M + m) x_dd + m l cos(th) th_dd = F + m l sin(th) th_d^2
        m l cos(th) x_dd + (I + m l^2) th_dd = m g l sin(th)
    """
    s = np.asarray(state, dtype=np.float64)
    big, m, l, inertia = p.cart_mass, p.pole_mass, p.com, p.pole_inertia
    sin, cos = np.sin(s[..., 1]), np.cos(s[..., 1])
    a11, a12, a22 = big + m, m * l * cos, inertia + m * l * l
    b1 = np.asarray(force, dtype=np.float64) + m * l * sin * s[..., 3] ** 2
    b2 = m * p.g * l * sin
    det = a11 * a22 - a12 * a12
    return np.stack([(a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det], axis=-1)


def physics_step(state: np.ndarray, effort: np.ndarray, dt: float, p: Cartpole = CARTPOLE) -> np.ndarray:
    """One semi-implicit Euler step (speeds first, then positions with the new speeds), as MuJoCo's Euler.

    effort is the actuator force before the damper and the limit. Returns the new state; the input stays unchanged.
    """
    s = np.asarray(state, dtype=np.float64)
    force = np.clip(effort, -p.effort_limit, p.effort_limit) - p.damping * s[..., 2]
    acc = accelerations(s, force, p)
    vel = s[..., 2:] + dt * acc
    pos = s[..., :2] + dt * vel
    return np.concatenate([pos, vel], axis=-1)


def cartpole_mjcf(p: Cartpole = CARTPOLE, dt: float = 1.0 / 120.0) -> str:
    """The same cart-pole as a MuJoCo model (Euler integrator, no joint damping: the test applies the damper)."""
    return f"""
<mujoco model="cartpole">
  <option timestep="{dt!r}" integrator="Euler" gravity="0 0 {-p.g!r}"/>
  <worldbody>
    <body name="cart">
      <joint name="slider" type="slide" axis="1 0 0" limited="false"/>
      <inertial pos="0 0 0" mass="{p.cart_mass!r}" diaginertia="0.01 0.01 0.01"/>
      <body name="pole">
        <joint name="hinge" type="hinge" axis="0 1 0" limited="false"/>
        <inertial pos="0 0 {p.com!r}" mass="{p.pole_mass!r}"
                  diaginertia="{p.pole_inertia!r} {p.pole_inertia!r} {p.pole_inertia!r}"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="slider" gear="1" ctrllimited="false"/></actuator>
</mujoco>"""


def lqr_gain(p: Cartpole = CARTPOLE, dt: float = 1.0 / 60.0) -> np.ndarray:
    """A discrete LQR gain K for the upright cart-pole (force = -K s). Only the scripted balancer uses it."""
    big, m, l, inertia, g = p.cart_mass, p.pole_mass, p.com, p.pole_inertia, p.g
    det = (big + m) * (inertia + m * l * l) - (m * l) ** 2
    a = np.zeros((4, 4))
    a[0, 2] = a[1, 3] = 1.0
    a[2, 1] = -(m * l) * (m * g * l) / det
    a[3, 1] = (big + m) * (m * g * l) / det
    a[2, 2] = -p.damping * (inertia + m * l * l) / det
    a[3, 2] = p.damping * (m * l) / det
    b = np.array([0.0, 0.0, (inertia + m * l * l) / det, -(m * l) / det])
    ad, bd = np.eye(4) + dt * a, dt * b[:, None]
    q, r = np.diag([1.0, 10.0, 0.5, 0.5]), np.array([[1e-3]])
    x = q.copy()
    for _ in range(5000):
        k = np.linalg.solve(r + bd.T @ x @ bd, bd.T @ x @ ad)
        x = q + ad.T @ x @ (ad - bd @ k)
    return k[0]


# ----------------------------------------------------------------------------------------------- reward and ending terms
# Each term gets the environment and returns one value per cart-pole, as an Isaac Lab term function does.


def wrap_to_pi(a: np.ndarray) -> np.ndarray:
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def term_alive(env: "ToyEnv") -> np.ndarray:
    """1 while the episode did not end by a task ending (a time-out still counts as alive), as mdp.is_alive."""
    return (~env.terminated).astype(np.float64)


def term_terminating(env: "ToyEnv") -> np.ndarray:
    """1 at a task ending (not at a time-out), as mdp.is_terminated."""
    return env.terminated.astype(np.float64)


def term_pole_pos(env: "ToyEnv") -> np.ndarray:
    return wrap_to_pi(env.state[:, 1]) ** 2


def term_cart_vel(env: "ToyEnv") -> np.ndarray:
    return np.abs(env.state[:, 2])


def term_pole_vel(env: "ToyEnv") -> np.ndarray:
    return np.abs(env.state[:, 3])


def end_time_out(env: "ToyEnv") -> np.ndarray:
    return env.episode_length >= env.max_episode_length


def end_cart_out_of_bounds(env: "ToyEnv") -> np.ndarray:
    return np.abs(env.state[:, 0]) > env.cart_bound


REWARDS: dict[str, tuple[Callable, float]] = {
    "alive": (term_alive, 1.0),
    "terminating": (term_terminating, -2.0),
    "pole_pos": (term_pole_pos, -1.0),
    "cart_vel": (term_cart_vel, -0.01),
    "pole_vel": (term_pole_vel, -0.005),
}
ENDINGS: dict[str, tuple[Callable, bool]] = {       # name: (function, is a time-out)
    "time_out": (end_time_out, True),
    "cart_out_of_bounds": (end_cart_out_of_bounds, False),
}
RESET_RANGE = np.array([1.0, 0.25 * np.pi, 0.5, 0.25 * np.pi])   # +- range of x, theta, x_dot, theta_dot


# ----------------------------------------------------------------------------------------------- the managers


@dataclass
class ToyEnv:
    """N cart-poles with the managers of a manager-based RL environment. The order of the calls is the task.

    Each manager method writes one entry into `calls`, so a test can read the order of one step.
    """

    num_envs: int = 8
    seed: int = 0
    physics_dt: float = 1.0 / 120.0
    decimation: int = 2
    episode_length_s: float = 5.0
    action_scale: float = 100.0
    cart_bound: float = 3.0
    model: Cartpole = CARTPOLE
    rewards: dict = field(default_factory=lambda: dict(REWARDS))
    endings: dict = field(default_factory=lambda: dict(ENDINGS))

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        n = self.num_envs
        self.state = np.zeros((n, 4))
        self.effort = np.zeros(n)
        self.processed = np.zeros(n)
        self.episode_length = np.zeros(n, dtype=np.int64)
        self.terminated = np.zeros(n, dtype=bool)
        self.time_outs = np.zeros(n, dtype=bool)
        self.reset_buf = np.zeros(n, dtype=bool)
        self.reward_buf = np.zeros(n)
        self.term_names = list(self.rewards)
        self.step_reward = np.zeros((n, len(self.term_names)))
        self.episode_sums = np.zeros((n, len(self.term_names)))
        self.extras: dict[str, Any] = {}
        self.calls: list[str] = []
        self.counts = {"process_action": 0, "apply_action": 0, "physics_step": 0}
        self.reset_idx(np.arange(n))
        self.calls.clear()

    @property
    def step_dt(self) -> float:
        """The control interval: physics time step times decimation."""
        return self.physics_dt * self.decimation

    @property
    def max_episode_length(self) -> int:
        """Control steps of one episode, as Isaac Lab: ceil(episode_length_s / step_dt)."""
        return int(math.ceil(round(self.episode_length_s / self.step_dt, 9)))

    # -- action manager
    def process_action(self, actions: np.ndarray) -> None:
        """Once per control step: scale the raw action into a cart effort [N]."""
        a = np.asarray(actions, dtype=np.float64).reshape(self.num_envs, -1)[:, 0]
        self.processed = self.action_scale * a
        self.counts["process_action"] += 1
        self.calls.append("process_action")

    def apply_action(self) -> None:
        """Before each physics step: write the processed action to the actuator."""
        self.effort = self.processed.copy()
        self.counts["apply_action"] += 1
        self.calls.append("apply_action")

    # -- physics
    def physics_step_once(self) -> None:
        self.state = physics_step(self.state, self.effort, self.physics_dt, self.model)
        self.counts["physics_step"] += 1
        self.calls.append("physics_step")

    # -- counters
    def count_step(self) -> None:
        self.episode_length += 1
        self.calls.append("count_step")

    # -- termination manager
    def compute_endings(self) -> np.ndarray:
        """terminated (task endings) and time_outs (truncations), combined with OR into reset_buf."""
        self.terminated = np.zeros(self.num_envs, dtype=bool)
        self.time_outs = np.zeros(self.num_envs, dtype=bool)
        for func, is_time_out in self.endings.values():
            value = np.asarray(func(self), dtype=bool)
            if is_time_out:
                self.time_outs |= value
            else:
                self.terminated |= value
        self.reset_buf = self.terminated | self.time_outs
        self.calls.append("compute_endings")
        return self.reset_buf

    # -- reward manager
    def compute_rewards(self, dt: float) -> np.ndarray:
        """Sum of weight * term over the terms, times dt. Keeps the episodic sum of each term."""
        for i, name in enumerate(self.term_names):
            func, weight = self.rewards[name]
            self.step_reward[:, i] = 0.0 if weight == 0.0 else weight * np.asarray(func(self), dtype=np.float64)
        self.reward_buf = self.step_reward.sum(axis=1) * dt
        self.episode_sums += self.step_reward * dt
        self.calls.append("compute_rewards")
        return self.reward_buf

    # -- reset
    def reset_idx(self, env_ids: np.ndarray) -> None:
        """New start states for the listed environments only. Logs their episodic sums as Isaac Lab does."""
        ids = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        if ids.size == 0:
            return
        sums = self.episode_sums[ids].mean(axis=0) / self.episode_length_s
        self.extras["log"] = {f"Episode_Reward/{k}": float(v) for k, v in zip(self.term_names, sums)}
        self.extras["episode_length"] = self.episode_length[ids].copy()
        self.state[ids] = self.rng.uniform(-RESET_RANGE, RESET_RANGE, size=(ids.size, 4))
        self.episode_length[ids] = 0
        self.episode_sums[ids] = 0.0
        self.effort[ids] = 0.0
        self.calls.append("reset_idx")

    # -- observation manager
    def observe(self) -> np.ndarray:
        """The policy observation: joint positions and velocities relative to the default (zero) state."""
        self.calls.append("observe")
        return self.state.copy()


def isaac_lab_order(decimation: int = 2) -> list[str]:
    """The order of ManagerBasedRLEnv.step in Isaac Lab 3.0.0 (isaaclab/envs/manager_based_rl_env.py), in the
    names of ToyEnv. A reset entry appears only when an environment ends in this step."""
    return (["process_action"] + ["apply_action", "physics_step"] * decimation
            + ["count_step", "compute_endings", "compute_rewards", "reset_idx", "observe"])


# Isaac Lab method names -> ToyEnv names, for the oracle test that reads the Isaac Lab source.
ISAAC_LAB_CALLS = {
    "self.action_manager.process_action": "process_action",
    "self.action_manager.apply_action": "apply_action",
    "self.sim.step": "physics_step",
    "self.termination_manager.compute": "compute_endings",
    "self.reward_manager.compute": "compute_rewards",
    "self._reset_idx": "reset_idx",
    "self.observation_manager.compute": "observe",
}


def scripted_balancer(env: ToyEnv) -> np.ndarray:
    """Actions of the LQR balancer for the current states, clipped to the effort limit."""
    k = lqr_gain(env.model, env.step_dt)
    force = -(env.state @ k)
    return np.clip(force / env.action_scale, -4.0, 4.0)[:, None]


# ----------------------------------------------------------------------------------------------- the SO-101 ledger
# The teacher reward of the SO-101 vial task: names and weights of LAB train-a-robot-arm/05 (section "Giving the
# Teacher Feedback"). The episode has 600 control steps of 1/30 s (LAB train-a-robot-arm/04). The raw values of
# each behavior below are ours: a script of one episode, not a simulation.

SO101_WEIGHTS = {"approach_progress": 1.0, "held_goal": 0.1, "milestones": 10.0, "success": 200.0,
                 "vial_lost": -50.0, "action_rate": -0.002, "joint_velocity": -0.0002, "joint_limits": -1.0}
SO101_STEP_DT = 1.0 / 30.0
SO101_STEPS = 600


def so101_behaviors(steps: int = SO101_STEPS) -> dict[str, dict[str, np.ndarray]]:
    """Raw term values per control step for four scripted behaviors of one episode (ours).

    place   approaches in 90 steps, grasps (milestone 1), lifts (2), inserts (4); the vial is seated for 10 steps
            and the success term pays once: the episode ends at step 250.
    hover   the same approach, grasp and lift, then holds the vial near the goal until the time-out (600 steps).
    drop    the same approach, grasp and lift, then loses the vial at step 200: the episode ends.
    idle    stays at home until the time-out.
    """
    def base(n):
        return {k: np.zeros(n) for k in SO101_WEIGHTS}

    def approach(r, start=0, n=90, gap=0.15):
        # approach_progress: decrease of the pad-to-cap distance / 0.01 m, clamped to [-1, 1], per step
        d = np.linspace(gap, 0.0, n + 1)
        r["approach_progress"][start + 1:start + n + 1] = np.clip((d[:-1] - d[1:]) / 0.01, -1.0, 1.0)

    def moving(r, a, b, speed=0.6):
        r["joint_velocity"][a:b] = 6 * speed ** 2 / 6          # sum of six squared joint speeds [rad/s]^2
        r["action_rate"][a:b] = 0.02

    out = {}
    r = base(250)
    approach(r)
    moving(r, 0, 230)
    r["milestones"][100] = 1.0      # grasp
    r["milestones"][130] = 2.0      # lift
    r["milestones"][230] = 4.0      # insertion
    r["held_goal"][100:230] = np.exp(-np.linspace(0.08, 0.0, 130) / 0.05)
    r["success"][249] = 1.0          # seated, upright, released and still for 10 steps: the episode ends
    out["place"] = r
    r = base(steps)
    approach(r)
    moving(r, 0, 180)
    r["milestones"][100] = 1.0
    r["milestones"][130] = 2.0
    r["held_goal"][100:steps] = np.exp(-np.concatenate([np.linspace(0.08, 0.01, 80), np.full(steps - 180, 0.01)])
                                       / 0.05)
    out["hover"] = r
    r = base(201)
    approach(r)
    moving(r, 0, 201)
    r["milestones"][100] = 1.0
    r["milestones"][130] = 2.0
    r["held_goal"][100:200] = np.exp(-np.linspace(0.08, 0.04, 100) / 0.05)
    r["vial_lost"][200] = 1.0
    out["drop"] = r
    out["idle"] = base(steps)
    return out


# ----------------------------------------------------------------------------------------------- a constant chain


def chain_rollout(steps: int, episode_len: int, reward: float = 1.0) -> dict[str, np.ndarray]:
    """One environment that pays `reward` every step and ends only by a time-out after `episode_len` steps.

    The state does not change and the observation has no clock, so the true value is reward / (1 - gamma).
    Returns rewards, terminated, truncated and the step index k inside the episode, each of length `steps`.
    """
    k = np.arange(steps) % episode_len
    return {"rewards": np.full(steps, float(reward)), "terminated": np.zeros(steps, dtype=bool),
            "truncated": k == episode_len - 1, "k": k}


# ----------------------------------------------------------------------------------------------- oracles
# Code for the Isaac Lab interpreter (course.ORACLES["isaaclab"]: Isaac Lab 3.0.0 with rsl_rl 5.5.1, no Kit).
# Each snippet prints one JSON line. The tests call them through course.run_json("isaaclab", ...).

_RSL_RL_RETURNS = r"""
import json, types
import torch
from tensordict import TensorDict
from rsl_rl.algorithms.ppo import PPO
from rsl_rl.storage import RolloutStorage
d = json.loads(%r)
rew, val, done, tout = (torch.tensor(d[k], dtype=torch.float32) for k in ("rewards", "values", "dones", "time_outs"))
last = torch.tensor(d["last_values"], dtype=torch.float32)
T, N = rew.shape
obs = TensorDict({"policy": torch.zeros(N, 1)}, batch_size=[N])
storage = RolloutStorage("rl", N, T, obs, [1], "cpu")
class Net:
    def __init__(self, out=None): self.out = out
    def reset(self, dones=None, hidden_state=None): pass
    def get_hidden_state(self): return None
    def __call__(self, o): return self.out
fake = types.SimpleNamespace(transition=RolloutStorage.Transition(), storage=storage, gamma=d["gamma"], lam=d["lam"],
                             rnd=None, actor=Net(), critic=Net(last.view(N, 1)), normalize_advantage_per_mini_batch=True,
                             device="cpu")
for t in range(T):
    tr = fake.transition
    tr.observations, tr.actions = obs, torch.zeros(N, 1)
    tr.values, tr.actions_log_prob = val[t].view(N, 1), torch.zeros(N)
    tr.distribution_params = (torch.zeros(N, 1), torch.ones(N, 1))
    PPO.process_env_step(fake, obs, rew[t], done[t], {"time_outs": tout[t]})
PPO.compute_returns(fake, obs)
print(json.dumps({"returns": storage.returns[..., 0].tolist(), "advantages": storage.advantages[..., 0].tolist()}))
"""

_RSL_RL_CHECKPOINTS = r"""
import json, os, tempfile
import torch
from tensordict import TensorDict
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner
class Env(VecEnv):
    def __init__(self):
        self.num_envs, self.num_actions, self.max_episode_length = 2, 1, 10
        self.episode_length_buf = torch.zeros(2, dtype=torch.long)
        self.device, self.cfg = "cpu", {}
    def get_observations(self):
        return TensorDict({"policy": torch.zeros(2, 3)}, batch_size=[2])
    def step(self, actions):
        return self.get_observations(), torch.zeros(2), torch.zeros(2), {"time_outs": torch.zeros(2)}
cfg = {"num_steps_per_env": 2, "save_interval": %d, "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
       "algorithm": {"class_name": "PPO", "num_learning_epochs": 1, "num_mini_batches": 1},
       "actor": {"class_name": "MLPModel", "hidden_dims": [4], "activation": "elu",
                 "distribution_cfg": {"class_name": "GaussianDistribution"}},
       "critic": {"class_name": "MLPModel", "hidden_dims": [4], "activation": "elu"}}
torch.manual_seed(0)
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:   # the event writer may still hold a file
    runner = OnPolicyRunner(Env(), cfg, log_dir=d, device="cpu")
    runner.learn(num_learning_iterations=%d)
    names = [f for f in os.listdir(d) if f.startswith("model_") and f.endswith(".pt")]
print(json.dumps(sorted(names, key=lambda s: int(s[6:-3]))))
"""

_ISAAC_LAB_STEP_FILE = r"""
import importlib.util, json
print(json.dumps(importlib.util.find_spec("isaaclab.envs.manager_based_rl_env").origin))
"""


def rsl_rl_returns(rewards, values, dones, time_outs, last_values, gamma: float, lam: float) -> dict:
    """Returns and advantages of rsl_rl 5.5.1 (PPO.process_env_step, then PPO.compute_returns) for one rollout."""
    import json
    data = {"rewards": np.asarray(rewards, float).tolist(), "values": np.asarray(values, float).tolist(),
            "dones": np.asarray(dones, float).tolist(), "time_outs": np.asarray(time_outs, float).tolist(),
            "last_values": np.asarray(last_values, float).tolist(), "gamma": gamma, "lam": lam}
    out = course.run_json("isaaclab", _RSL_RL_RETURNS % json.dumps(data), timeout=900)
    return {k: np.asarray(v) for k, v in out.items()}


def rsl_rl_checkpoint_files(iterations: int, interval: int) -> list[str]:
    """The checkpoint files that rsl_rl's OnPolicyRunner writes in a short run on a dummy environment."""
    return course.run_json("isaaclab", _RSL_RL_CHECKPOINTS % (interval, iterations), timeout=900)


def isaac_lab_step_order(decimation: int = 1) -> list[str]:
    """The manager calls of ManagerBasedRLEnv.step, read from the Isaac Lab source with ast, in ToyEnv names.

    The method computes observations up to three times: two of them only for recorders or for a final observation.
    The order keeps the first line of each call and the last line of the observation call.
    """
    import ast
    path = pathlib.Path(course.run_json("isaaclab", _ISAAC_LAB_STEP_FILE, timeout=900))
    tree = ast.parse(path.read_text(encoding="utf-8"))
    step = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "step"
                and any(isinstance(p, ast.ClassDef) and p.name == "ManagerBasedRLEnv" and n in p.body
                        for p in ast.walk(tree)))
    first: dict[str, int] = {}
    last: dict[str, int] = {}
    for node in ast.walk(step):
        name = None
        if isinstance(node, ast.Call):
            parts, f = [], node.func
            while isinstance(f, ast.Attribute):
                parts.append(f.attr)
                f = f.value
            if isinstance(f, ast.Name):
                parts.append(f.id)
            dotted = ".".join(reversed(parts))
            name = ISAAC_LAB_CALLS.get(dotted)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Attribute) \
                and node.target.attr == "episode_length_buf":
            name = "count_step"
        if name:
            first.setdefault(name, node.lineno)
            first[name] = min(first[name], node.lineno)
            last[name] = max(last.get(name, 0), node.lineno)
    lines = {k: (last[k] if k == "observe" else v) for k, v in first.items()}
    order = sorted(lines, key=lines.get)
    loop = ["apply_action", "physics_step"]
    out = []
    for name in order:
        if name in loop:
            if name == "apply_action":
                out += loop * decimation
            continue
        out.append(name)
    return out


# ----------------------------------------------------------------------------------------------- PPO (extension)


def train_ppo(weights: dict[str, float] | None = None, iterations: int = 150, num_envs: int = 64, seed: int = 42,
              steps_per_env: int = 16, timeout_mode: str = "pre_step", m=None) -> dict[str, Any]:
    """A small PPO of our own on the batch cart-pole, with the hyper-parameters of the Isaac Lab cart-pole agent
    (isaaclab_tasks/core/cartpole/agents/rsl_rl_ppo_cfg.py): 16 steps per environment, actor and critic 32-32 ELU,
    init std 1.0, clip 0.2, value loss 1.0, entropy 0.005, 5 epochs, 4 mini-batches, learning rate 1e-3 adaptive
    with desired KL 0.01, gamma 0.99, lambda 0.95, gradient norm 1.0. CPU only.

    `m` is the lesson module that provides env_step and advantages (solution.py or exercise.py).
    Returns per-iteration curves: mean episode return, mean episode length, and the final policy evaluation.
    """
    import torch
    from torch import nn

    torch.manual_seed(seed)
    device = torch.device("cpu")
    env = ToyEnv(num_envs=num_envs, seed=seed)
    if weights is not None:
        env.rewards = {k: (f, weights.get(k, w)) for k, (f, w) in env.rewards.items()}

    def mlp(out):
        return nn.Sequential(nn.Linear(4, 32), nn.ELU(), nn.Linear(32, 32), nn.ELU(), nn.Linear(32, out))

    actor, critic = mlp(1), mlp(1)
    log_std = nn.Parameter(torch.zeros(1))
    params = list(actor.parameters()) + list(critic.parameters()) + [log_std]
    opt = torch.optim.Adam(params, lr=1e-3)
    lr = 1e-3
    obs = torch.as_tensor(env.observe(), dtype=torch.float32)
    ep_ret, ep_len = np.zeros(num_envs), np.zeros(num_envs, dtype=np.int64)
    finished_ret, finished_len, curve = [], [], []
    for it in range(iterations):
        buf = {k: [] for k in ("obs", "act", "logp", "val", "rew", "term", "trunc", "mu")}
        with torch.no_grad():
            for _ in range(steps_per_env):
                mu = actor(obs)
                std = log_std.exp().expand_as(mu)
                act = mu + std * torch.randn_like(mu)
                logp = torch.distributions.Normal(mu, std).log_prob(act).sum(-1)
                val = critic(obs).squeeze(-1)
                clipped = act.clamp(-1.0, 1.0).numpy()       # the runner clips actions to [-1, 1]
                o, r, term, trunc, _ = m.env_step(env, clipped)
                ep_ret += r
                ep_len += 1
                done = term | trunc
                finished_ret += ep_ret[done].tolist()
                finished_len += ep_len[done].tolist()
                ep_ret[done], ep_len[done] = 0.0, 0
                for k, v in (("obs", obs), ("act", act), ("logp", logp), ("val", val), ("mu", mu)):
                    buf[k].append(v)
                buf["rew"].append(torch.as_tensor(r, dtype=torch.float32))
                buf["term"].append(torch.as_tensor(term))
                buf["trunc"].append(torch.as_tensor(trunc))
                obs = torch.as_tensor(o, dtype=torch.float32)
            last_val = critic(obs).squeeze(-1)
        vals = torch.stack(buf["val"]).numpy()
        adv, ret = m.advantages(torch.stack(buf["rew"]).numpy(), vals, torch.stack(buf["term"]).numpy(),
                                torch.stack(buf["trunc"]).numpy(), last_val.numpy(), 0.99, 0.95, timeout_mode)
        adv_t = torch.as_tensor(adv, dtype=torch.float32).reshape(-1)
        ret_t = torch.as_tensor(ret, dtype=torch.float32).reshape(-1)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        o_all = torch.stack(buf["obs"]).reshape(-1, 4)
        a_all = torch.stack(buf["act"]).reshape(-1, 1)
        lp_all = torch.stack(buf["logp"]).reshape(-1)
        v_all = torch.stack(buf["val"]).reshape(-1)
        mu_old = torch.stack(buf["mu"]).reshape(-1, 1)
        std_old = log_std.detach().exp()
        n = o_all.shape[0]
        for _ in range(5):
            perm = torch.randperm(n)
            for mb in perm.chunk(4):
                mu = actor(o_all[mb])
                std = log_std.exp().expand_as(mu)
                dist = torch.distributions.Normal(mu, std)
                logp = dist.log_prob(a_all[mb]).sum(-1)
                with torch.no_grad():       # adaptive learning rate, as rsl_rl's "adaptive" schedule
                    kl = (torch.log(std / std_old) + (std_old ** 2 + (mu_old[mb] - mu) ** 2) / (2 * std ** 2)
                          - 0.5).sum(-1).mean().item()
                    if kl > 0.02:
                        lr = max(1e-5, lr / 1.5)
                    elif 0.0 < kl < 0.005:
                        lr = min(1e-2, lr * 1.5)
                    for group in opt.param_groups:
                        group["lr"] = lr
                ratio = torch.exp(logp - lp_all[mb])
                surr = -torch.min(ratio * adv_t[mb], ratio.clamp(0.8, 1.2) * adv_t[mb]).mean()
                v = critic(o_all[mb]).squeeze(-1)
                v_clip = v_all[mb] + (v - v_all[mb]).clamp(-0.2, 0.2)
                v_loss = torch.max((v - ret_t[mb]) ** 2, (v_clip - ret_t[mb]) ** 2).mean()
                loss = surr + 1.0 * v_loss - 0.005 * dist.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
        recent = slice(-100, None)
        curve.append({"iteration": it, "mean_return": float(np.mean(finished_ret[recent])) if finished_ret else None,
                      "mean_length": float(np.mean(finished_len[recent])) if finished_len else None,
                      "std": float(log_std.exp().item())})

    def evaluate(episodes: int = 64, seed_eval: int = 7) -> dict[str, float]:
        e = ToyEnv(num_envs=episodes, seed=seed_eval)
        e.rewards = env.rewards
        o = e.observe()
        total, length, done_once = np.zeros(episodes), np.zeros(episodes, dtype=int), np.zeros(episodes, dtype=bool)
        for _ in range(e.max_episode_length):
            with torch.no_grad():
                a = actor(torch.as_tensor(o, dtype=torch.float32)).clamp(-1, 1).numpy()
            o, r, term, trunc, _ = m.env_step(e, a)
            total[~done_once] += r[~done_once]
            length[~done_once] += 1
            done_once |= term | trunc
            if done_once.all():
                break
        return {"mean_return": float(total.mean()), "mean_length": float(length.mean())}

    return {"curve": curve, "eval": evaluate(), "weights": {k: w for k, (_, w) in env.rewards.items()}}


def random_policy_return(episodes: int = 64, seed: int = 7, m=None, weights: dict[str, float] | None = None
                         ) -> dict[str, float]:
    """Mean return and length of uniform random actions in [-1, 1]: the baseline of the PPO extension."""
    e = ToyEnv(num_envs=episodes, seed=seed)
    if weights is not None:
        e.rewards = {k: (f, weights.get(k, w)) for k, (f, w) in e.rewards.items()}
    rng = np.random.default_rng(seed)
    total, length, done_once = np.zeros(episodes), np.zeros(episodes, dtype=int), np.zeros(episodes, dtype=bool)
    for _ in range(e.max_episode_length):
        o, r, term, trunc, _ = m.env_step(e, rng.uniform(-1, 1, size=(episodes, 1)))
        total[~done_once] += r[~done_once]
        length[~done_once] += 1
        done_once |= term | trunc
        if done_once.all():
            break
    return {"mean_return": float(total.mean()), "mean_length": float(length.mean())}


# ----------------------------------------------------------------------------------------------- plots


def plot_step_order(calls: list[str], path: pathlib.Path, title: str) -> pathlib.Path:
    """One control step as a row of coloured boxes in call order."""
    colors = {"process_action": plots.COLORS["state"], "apply_action": plots.COLORS["state"],
              "physics_step": plots.COLORS["model"], "count_step": "#888888",
              "compute_endings": plots.COLORS["uncertainty"], "compute_rewards": plots.COLORS["data"],
              "reset_idx": plots.COLORS["weight"], "observe": plots.COLORS["data"]}
    fig, ax = plots.figure(9.6, 2.4)
    for i, name in enumerate(calls):
        ax.add_patch(__import__("matplotlib.patches", fromlist=["FancyBboxPatch"]).FancyBboxPatch(
            (i + 0.06, 0.15), 0.88, 0.7, boxstyle="round,pad=0.02", color=colors.get(name, "#999999"), alpha=0.9))
        ax.text(i + 0.5, 0.5, name.replace("_", "\n"), ha="center", va="center", fontsize=7.5, color="white",
                fontweight="bold")
    ax.set_xlim(0, len(calls))
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(title, fontsize=10)
    return plots.save(fig, path)


def plot_ledger(table: dict[str, dict[str, float]], path: pathlib.Path, title: str) -> pathlib.Path:
    """Stacked bars: the return of each behavior split into its terms (positive up, negative down)."""
    behaviors = list(table)
    terms = [t for t in SO101_WEIGHTS if any(abs(table[b].get(t, 0.0)) > 1e-12 for b in behaviors)]
    palette = ["#3078db", "#168874", "#7d6cc4", "#c05192", "#bd601c", "#888888", "#444444", "#b38f00"]
    fig, ax = plots.figure(7.2, 3.8)
    pos_base = np.zeros(len(behaviors))
    neg_base = np.zeros(len(behaviors))
    for j, t in enumerate(terms):
        vals = np.array([table[b].get(t, 0.0) for b in behaviors])
        up, down = np.clip(vals, 0, None), np.clip(vals, None, 0)
        ax.bar(behaviors, up, bottom=pos_base, color=palette[j % len(palette)], label=t)
        ax.bar(behaviors, down, bottom=neg_base, color=palette[j % len(palette)])
        pos_base += up
        neg_base += down
    for i, b in enumerate(behaviors):
        ax.plot([i - 0.4, i + 0.4], [table[b]["total"]] * 2, color="black", lw=2)
        ax.text(i, max(pos_base[i], table[b]["total"]) + 0.2, f"{table[b]['total']:.2f}", ha="center", fontsize=9)
    ax.axhline(0, color="black", lw=0.8)
    top = max(float(pos_base.max()), max(table[b]["total"] for b in behaviors))
    ax.set_ylim(min(float(neg_base.min()), 0.0) * 1.15 - 0.2, top * 1.15 + 0.5)
    ax.set_ylabel("episode return (weight x value x dt, summed)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    return plots.save(fig, path)


def plot_timeouts(curves: dict[str, np.ndarray], k: np.ndarray, true_value: float, path: pathlib.Path,
                  title: str) -> pathlib.Path:
    fig, ax = plots.figure(6.8, 3.6)
    styles = {"terminal": (plots.COLORS["uncertainty"], "-"), "final": (plots.COLORS["state"], "-"),
              "pre_step": (plots.COLORS["weight"], "--")}
    for name, y in curves.items():
        c, ls = styles.get(name, ("#444444", "-"))
        ax.plot(k, y, color=c, ls=ls, lw=2, label=name)
    ax.axhline(true_value, color="black", lw=0.8, ls=":", label=f"r / (1 - gamma) = {true_value:g}")
    ax.set_xlabel("step k inside the episode")
    ax.set_ylabel("return target")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    return plots.save(fig, path)


def plot_ppo(runs: dict[str, dict[str, Any]], path: pathlib.Path) -> pathlib.Path:
    fig, axes = plots.figure(9.6, 3.4, ncols=2)
    colors = [plots.COLORS["state"], plots.COLORS["uncertainty"], plots.COLORS["data"]]
    for (name, run), c in zip(runs.items(), colors):
        it = [p["iteration"] for p in run["curve"] if p["mean_return"] is not None]
        axes[0].plot(it, [p["mean_return"] for p in run["curve"] if p["mean_return"] is not None], color=c,
                     label=name)
        axes[1].plot(it, [p["mean_length"] for p in run["curve"] if p["mean_length"] is not None], color=c,
                     label=name)
    axes[0].set_xlabel("PPO iteration")
    axes[0].set_ylabel("mean episode return")
    axes[1].set_xlabel("PPO iteration")
    axes[1].set_ylabel("mean episode length [steps]")
    axes[0].legend(fontsize=8)
    return plots.save(fig, path)


def course_dir() -> pathlib.Path:
    return course.lesson_dir(HERE)
