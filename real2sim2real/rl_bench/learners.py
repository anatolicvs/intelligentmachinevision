"""Four learners with one interface. PPO, PPO with a KL stop and SAC are the agents of reinforcement_learning/; TD3 is here.

    learner.act(obs)      -> action with exploration, in [-1, 1]
    learner.observe(...)  -> stores one step of all worlds and trains when it is time
    learner.policy()      -> the module for the test: raw observation in, action without exploration out

Every learner gets the 61 numbers of the policy, also for its critic. So no learner knows friction or mass.

The PPO and SAC agents build on the files of a course without a license, so a public copy of this repository does not
hold them. This command gets the course files and completes them. Only the training needs them, not the test of a policy:

    python -c "from reinforcement_learning.kaggle.course_fill import build_lab; build_lab('rl_lab')"
    export RL_LAB=$PWD/rl_lab/reinforcement_learning
"""
from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

import torch
from torch import nn

LAB = Path(__file__).resolve().parents[2] / "reinforcement_learning"
for folder in (str(LAB), os.environ.get("RL_LAB")):
    if folder and folder not in sys.path:
        sys.path.insert(0, folder)
try:
    from algorithms.ppo_kl_stop import PPOKLStopAgent
    from exercises.ex3_ppo import PPOAgent
    from exercises.ex4_sac import SACAgent
    from rl.buffers import ReplayBatch, RolloutBatch
    from rl.networks import DoubleQNet, build_mlp
    MISSING = None
except ModuleNotFoundError as error:
    MISSING = error.name

HIDDEN = [512, 256, 128]
GAMMA = 0.98            # the discount of real2sim2real/rl


class Normalizer(nn.Module):
    """Running mean and spread of the observation. Its numbers travel with the policy."""

    def __init__(self, n: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("var", torch.ones(n))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        mean, var, n = x.mean(0), x.var(0, unbiased=False), len(x)
        delta, total = mean - self.mean, self.count + n
        self.var.copy_((self.var * self.count + var * n + delta ** 2 * self.count * n / total) / total)
        self.mean += delta * n / total
        self.count.copy_(total)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / (self.var + 1e-6).sqrt()).clamp(-10, 10)


class Policy(nn.Module):
    """What the robot needs: normalizer, network, limit of the action."""

    def __init__(self, norm: Normalizer, net: nn.Module, squash: str):
        super().__init__()
        self.norm, self.net, self.squash = copy.deepcopy(norm), copy.deepcopy(net), squash

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.net(self.norm(obs))
        return torch.tanh(x) if self.squash == "tanh" else x.clamp(-1, 1)


class OnPolicy:
    """PPO: collect 24 steps of every world, learn from them, throw them away."""
    num_envs, horizon, reward_scale = 8192, 24, 0.01

    def __init__(self, obs_dim: int, act_dim: int, device: str, kl_stop: bool = False):
        size = self.num_envs * self.horizon
        agent = PPOKLStopAgent if kl_stop else PPOAgent
        self.a = agent(obs_dim, act_dim, HIDDEN, n_steps=size, mini_batch_size=size // 12, n_epochs=5, gamma=GAMMA, gae_lambda=0.95,
                       entropy_coeff=0.002, learning_rate=3e-4, target_kl=0.01, max_grad_norm=1.0, device=torch.device(device))
        with torch.no_grad():
            self.a.actor.log_std.fill_(-0.5)
        self.norm, self.rows, self.updates = Normalizer(obs_dim).to(device), [], 0

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        self.norm.update(obs)
        x = self.norm(obs)
        action, clipped, value, logp, mu, std = self.a.select_action(x)
        self.last = (x, action, logp, mu, std, value)
        return clipped

    def observe(self, obs, action, reward, next_obs, done) -> None:
        self.rows.append((*self.last, reward * self.reward_scale, done.float()))
        if len(self.rows) < self.horizon:
            return
        x, act, logp, mu, std, val, rew, end = (torch.stack(c).clone() for c in zip(*self.rows))
        self.rows = []
        with torch.no_grad():
            following, adv, run = self.a.critic(self.norm(next_obs)), torch.zeros_like(rew), torch.zeros_like(rew[0])
            for t in reversed(range(self.horizon)):         # generalized advantage estimate, one row per world
                delta = rew[t] + GAMMA * following * (1 - end[t]) - val[t]
                run = delta + GAMMA * self.a.gae_lambda * (1 - end[t]) * run
                adv[t], following = run, val[t]
        flat = lambda v: v.reshape(-1, *v.shape[2:])
        ret = adv + val
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        self.a.update(RolloutBatch(obs=flat(x), act=flat(act), logp=flat(logp), mu=flat(mu), std=flat(std), val=flat(val),
                                   ret=flat(ret), adv=flat(adv)))
        self.updates += 1

    def policy(self) -> Policy:
        return Policy(self.norm, self.a.actor.mu_net, "clamp")


class Replay:
    """The last steps of all worlds on the GPU, as raw observations."""

    def __init__(self, obs_dim: int, act_dim: int, num_envs: int, size: int, device: str):
        self.rows, self.n, self.at, self.full = size // num_envs, num_envs, 0, False
        z = lambda *s: torch.zeros((self.rows, num_envs, *s), device=device)
        self.obs, self.act, self.rew, self.nxt, self.end = z(obs_dim), z(act_dim), z(), z(obs_dim), z()

    def store(self, *row) -> None:
        for buf, v in zip((self.obs, self.act, self.rew, self.nxt, self.end), row):
            buf[self.at] = v
        self.at = (self.at + 1) % self.rows
        self.full |= self.at == 0

    def sample(self, n: int, norm: Normalizer) -> ReplayBatch:
        dev = self.obs.device
        i, j = torch.randint(0, self.rows if self.full else self.at, (n,), device=dev), torch.randint(0, self.n, (n,), device=dev)
        return ReplayBatch(obs=norm(self.obs[i, j]), act=self.act[i, j], rew=self.rew[i, j], next_obs=norm(self.nxt[i, j]), done=self.end[i, j])


class OffPolicy:
    """SAC and TD3: keep old steps, and learn several times from each new one."""
    num_envs, reward_scale, warmup, batch, gradient_steps = 1024, 0.1, 10, 8192, 8

    def __init__(self, obs_dim: int, act_dim: int, device: str):
        self.norm, self.buf = Normalizer(obs_dim).to(device), Replay(obs_dim, act_dim, self.num_envs, 2_000_000, device)
        self.act_dim, self.device, self.steps, self.updates = act_dim, device, 0, 0

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        self.norm.update(obs)
        if self.steps < self.warmup:
            return 2 * torch.rand((len(obs), self.act_dim), device=self.device) - 1
        return self.explore(self.norm(obs))

    def observe(self, obs, action, reward, next_obs, done) -> None:
        self.buf.store(obs, action, reward * self.reward_scale, next_obs, done.float())
        self.steps += 1
        if self.steps >= self.warmup:
            for _ in range(self.gradient_steps):
                self.learn(self.buf.sample(self.batch, self.norm))
                self.updates += 1


class SAC(OffPolicy):
    def __init__(self, obs_dim: int, act_dim: int, device: str):
        super().__init__(obs_dim, act_dim, device)
        self.a = SACAgent(obs_dim, act_dim, HIDDEN, actor_lr=3e-4, critic_lr=3e-4, alpha_lr=3e-4, gamma=GAMMA, tau=0.005, init_alpha=0.1,
                          target_entropy=None, device=torch.device(device))

    def explore(self, x):
        return self.a.sample_action(x)

    def learn(self, batch) -> None:
        self.a.update(batch)

    def policy(self) -> Policy:
        return Policy(self.norm, nn.Sequential(self.a.actor.net, self.a.actor.mu_layer), "tanh")


class TD3(OffPolicy):
    """Fujimoto et al., 2018: two critics, a slower actor, noise on the target action. Each world explores with its own noise."""

    def __init__(self, obs_dim: int, act_dim: int, device: str):
        super().__init__(obs_dim, act_dim, device)
        self.pi = build_mlp(obs_dim, HIDDEN, act_dim, output_activation=nn.Tanh).to(device)
        self.q = DoubleQNet(obs_dim, act_dim, HIDDEN).to(device)
        self.pi_slow, self.q_slow = copy.deepcopy(self.pi), copy.deepcopy(self.q)
        self.pi_opt, self.q_opt = torch.optim.Adam(self.pi.parameters(), 3e-4), torch.optim.Adam(self.q.parameters(), 3e-4)
        self.noise = torch.linspace(0.05, 0.5, self.num_envs, device=device)[:, None]

    @torch.no_grad()
    def explore(self, x):
        a = self.pi(x)
        return (a + self.noise * torch.randn_like(a)).clamp(-1, 1)

    def target(self, b: ReplayBatch) -> torch.Tensor:
        with torch.no_grad():
            a = self.pi_slow(b.next_obs)
            a = (a + (0.2 * torch.randn_like(a)).clamp(-0.5, 0.5)).clamp(-1, 1)
            return b.rew + GAMMA * (1 - b.done) * torch.min(*self.q_slow(b.next_obs, a))

    def learn(self, b) -> None:
        y = self.target(b)
        q1, q2 = self.q(b.obs, b.act)
        loss = 0.5 * ((q1 - y) ** 2 + (q2 - y) ** 2).mean()
        self.q_opt.zero_grad(set_to_none=True), loss.backward(), self.q_opt.step()
        if self.updates % 2 == 0:
            loss = -self.q.q1(b.obs, self.pi(b.obs)).mean()
            self.pi_opt.zero_grad(set_to_none=True), loss.backward(), self.pi_opt.step()
            with torch.no_grad():
                for slow, fast in ((self.pi_slow, self.pi), (self.q_slow, self.q)):
                    torch._foreach_lerp_(list(slow.parameters()), list(fast.parameters()), 0.01)

    def policy(self) -> Policy:
        return Policy(self.norm, self.pi[:-1], "tanh")


LEARNERS = {"ppo": OnPolicy, "ppo_kl_stop": lambda *a: OnPolicy(*a, kl_stop=True), "sac": SAC, "td3": TD3}
NUM_ENVS = {"ppo": OnPolicy.num_envs, "ppo_kl_stop": OnPolicy.num_envs, "sac": OffPolicy.num_envs, "td3": OffPolicy.num_envs}
