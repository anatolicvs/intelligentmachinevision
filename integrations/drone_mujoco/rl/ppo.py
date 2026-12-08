"""PPO for the X2 gate course: our own PyTorch code, CPU only, one learner and many simulation workers.

Why our own PPO and not a library: the environment steps a batch of MuJoCo vehicles inside each worker
(BatchX2GateEnv), so one worker process returns a whole rollout segment at once. A worker holds a copy
of the actor, so the only messages per iteration are the actor weights (about 90 kB) out and the
segment back. The PPO update follows Schulman et al. 2017 (arXiv:1707.06347) with GAE
(Schulman et al. 2015, arXiv:1506.02438). Network: 2 x 128 units, LeakyReLU 0.2, Adam 3e-4, as in
Kaufmann et al. 2023 (Nature 620:982, Methods).

Truncated episodes (time limit) bootstrap with gamma * V(final observation); crashes and the finish
end the episode (no bootstrap).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np

HIDDEN = 128


@dataclass
class PPOConfig:
    total_steps: int = 20_000_000
    n_workers: int = 8
    envs_per_worker: int = 16
    horizon: int = 64  # steps per env per iteration
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 3e-4
    epochs: int = 4
    minibatches: int = 4
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    init_log_std: float = -0.7
    target_kl: float = 0.01  # adaptive learning rate: lr / 1.5 above 2x target, lr * 1.5 below target / 2
    lr_min: float = 1e-5
    lr_max: float = 1e-3
    seed: int = 0
    learner_threads: int = 2
    save_every_steps: int = 5_000_000
    # Pipelining: workers collect the next segment with the current weights while the learner updates.
    # The data is then one update old; the PPO ratio uses the logged behaviour log-probabilities.
    pipeline: bool = True
    extra: dict = field(default_factory=dict)


def _torch():
    import torch

    return torch


def build_actor_critic(obs_dim: int, act_dim: int, init_log_std: float):
    torch = _torch()
    nn = torch.nn

    def mlp(out_dim, gain):
        net = nn.Sequential(
            nn.Linear(obs_dim, HIDDEN), nn.LeakyReLU(0.2), nn.Linear(HIDDEN, HIDDEN), nn.LeakyReLU(0.2), nn.Linear(HIDDEN, out_dim)
        )
        for m in net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(net[-1].weight, gain=gain)
        return net

    class ActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = mlp(act_dim, 0.01)
            self.critic = mlp(1, 1.0)
            self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

        def dist(self, x):
            mean = self.actor(x)
            return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))

    return ActorCritic()


class RunningNorm:
    """Running mean and variance of observations (parallel Welford merge), clipped to +-10 sigma."""

    def __init__(self, dim: int):
        self.mean = np.zeros(dim)
        self.var = np.ones(dim)
        self.count = 1e-4

    def update(self, mean: np.ndarray, var: np.ndarray, count: float) -> None:
        delta = mean - self.mean
        tot = self.count + count
        self.mean = self.mean + delta * count / tot
        m2 = self.var * self.count + var * count + delta**2 * self.count * count / tot
        self.var = m2 / tot
        self.count = tot

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0)

    def state(self) -> dict:
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": float(self.count)}

    @staticmethod
    def from_state(s: dict) -> RunningNorm:
        r = RunningNorm(len(s["mean"]))
        r.mean, r.var, r.count = np.array(s["mean"]), np.array(s["var"]), float(s["count"])
        return r


# ---------------- worker ----------------


def _worker(conn, wid: int, env_cfg_dict: dict, n_envs: int, horizon: int, seed: int, obs_dim: int, act_dim: int):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch = _torch()
    torch.set_num_threads(1)
    from integrations.drone_mujoco.rl.x2_gate_env import BatchX2GateEnv, EnvConfig

    cfg = EnvConfig(**env_cfg_dict)
    env = BatchX2GateEnv(n_envs, cfg, seed=seed)
    obs = env.reset(seed=seed)
    rng = np.random.default_rng(seed + 7)
    actor = build_actor_critic(obs_dim, act_dim, 0.0)
    while True:
        msg = conn.recv()
        if msg is None:
            break
        actor.load_state_dict({k: torch.as_tensor(v) for k, v in msg["weights"].items()}, strict=False)
        norm = RunningNorm.from_state(msg["norm"])
        std = np.exp(msg["weights"]["log_std"])
        T, N = horizon, n_envs
        b_obs = np.zeros((T, N, obs_dim))
        b_act = np.zeros((T, N, act_dim))
        b_logp = np.zeros((T, N))
        b_rew = np.zeros((T, N))
        b_term = np.zeros((T, N), dtype=bool)
        b_trunc = np.zeros((T, N), dtype=bool)
        trunc_obs = {}
        episodes = []
        t0 = time.perf_counter()
        for t in range(T):
            b_obs[t] = obs
            with torch.no_grad():
                mean = actor.actor(torch.as_tensor(norm(obs), dtype=torch.float32)).numpy()
            act = mean + std * rng.standard_normal(mean.shape)
            logp = -0.5 * (((act - mean) / std) ** 2).sum(1) - np.log(std).sum() - 0.5 * act_dim * np.log(2 * np.pi)
            obs, rew, term, trunc, info = env.step(act)
            b_act[t], b_logp[t], b_rew[t], b_term[t], b_trunc[t] = act, logp, rew, term, trunc
            for i in np.flatnonzero(trunc):
                trunc_obs[(t, int(i))] = info["final_obs"][i].copy()
            for i in np.flatnonzero(term | trunc):
                episodes.append(
                    {
                        "return": float(info["episode_return"][i]),
                        "length": float(info["time_s"][i]),
                        "success": bool(info["success"][i]),
                        "gates": int(info["gates"][i]),
                        "crash": str(info["crash_kind"][i]),
                    }
                )
        flat = b_obs.reshape(-1, obs_dim)
        conn.send(
            {
                "obs": b_obs.astype(np.float32),
                "act": b_act.astype(np.float32),
                "logp": b_logp.astype(np.float32),
                "rew": b_rew.astype(np.float32),
                "term": b_term,
                "trunc": b_trunc,
                "trunc_obs": trunc_obs,
                "last_obs": obs.astype(np.float32),
                "episodes": episodes,
                "obs_stats": (flat.mean(0), flat.var(0), len(flat)),
                "sim_s": time.perf_counter() - t0,
            }
        )
    conn.close()


# ---------------- learner ----------------


class PPOTrainer:
    def __init__(self, env_cfg, cfg: PPOConfig, run_dir: str, init_from: str | None = None):
        torch = _torch()
        torch.manual_seed(cfg.seed)
        torch.set_num_threads(cfg.learner_threads)
        from integrations.drone_mujoco.rl.x2_gate_env import ACT_DIM, OBS_DIM

        self.torch, self.cfg, self.env_cfg, self.run_dir = torch, cfg, env_cfg, run_dir
        self.obs_dim, self.act_dim = OBS_DIM, ACT_DIM
        os.makedirs(run_dir, exist_ok=True)
        self.net = build_actor_critic(OBS_DIM, ACT_DIM, cfg.init_log_std)
        self.norm = RunningNorm(OBS_DIM)
        self.steps_done = 0
        if init_from:
            ck = torch.load(init_from, map_location="cpu", weights_only=False)
            self.net.load_state_dict(ck["model"])
            self.norm = RunningNorm.from_state(ck["norm"])
            self.init_info = {"init_from": init_from, "init_steps": ck.get("steps", 0)}
        else:
            self.init_info = {}
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)
        self.log_path = os.path.join(run_dir, "train_log.jsonl")

    def _weights(self) -> dict:
        sd = self.net.state_dict()
        return {k: v.numpy().copy() for k, v in sd.items() if k.startswith("actor.") or k == "log_std"}

    def save(self, name: str) -> str:
        path = os.path.join(self.run_dir, name)
        tmp = path + ".tmp"
        self.torch.save(
            {
                "model": self.net.state_dict(),
                "norm": self.norm.state(),
                "steps": self.steps_done,
                "ppo": asdict(self.cfg),
                "env": self.env_cfg.to_dict(),
                **self.init_info,
            },
            tmp,
        )
        os.replace(tmp, path)
        return path

    def train(self) -> None:
        cfg = self.cfg
        ctx = mp.get_context("spawn")
        pipes, procs = [], []
        for w in range(cfg.n_workers):
            a, b = ctx.Pipe()
            p = ctx.Process(
                target=_worker,
                args=(b, w, self.env_cfg.to_dict(), cfg.envs_per_worker, cfg.horizon, cfg.seed * 1000 + w, self.obs_dim, self.act_dim),
                daemon=True,
            )
            p.start()
            pipes.append(a)
            procs.append(p)
        per_iter = cfg.n_workers * cfg.envs_per_worker * cfg.horizon
        next_save = cfg.save_every_steps
        it = 0
        t_start = time.time()
        try:
            msg = {"weights": self._weights(), "norm": self.norm.state()}
            for p in pipes:
                p.send(msg)
            while self.steps_done < cfg.total_steps:
                t0 = time.time()
                batches = [p.recv() for p in pipes]
                t_roll = time.time() - t0
                last_iter = self.steps_done + per_iter >= cfg.total_steps
                if cfg.pipeline and not last_iter:
                    for p in pipes:  # start the next segment now, with the weights before this update
                        p.send(msg)
                stats = self._update(batches)
                for b in batches:
                    self.norm.update(*b["obs_stats"])
                self.steps_done += per_iter
                it += 1
                msg = {"weights": self._weights(), "norm": self.norm.state()}
                if not cfg.pipeline and self.steps_done < cfg.total_steps:
                    for p in pipes:
                        p.send(msg)
                eps = [e for b in batches for e in b["episodes"]]
                rec = {
                    "iter": it,
                    "steps": self.steps_done,
                    "wall_s": round(time.time() - t_start, 1),
                    "rollout_s": round(t_roll, 3),
                    "update_s": round(time.time() - t0 - t_roll, 3),
                    "sim_s_mean": round(float(np.mean([b["sim_s"] for b in batches])), 3),
                    "sps": round(per_iter / (time.time() - t0)),
                    "episodes": len(eps),
                    "ep_return": float(np.mean([e["return"] for e in eps])) if eps else None,
                    "success": float(np.mean([e["success"] for e in eps])) if eps else None,
                    "gates": float(np.mean([e["gates"] for e in eps])) if eps else None,
                    "crash": float(np.mean([e["crash"] != "" for e in eps])) if eps else None,
                    "ep_len_s": float(np.mean([e["length"] for e in eps])) if eps else None,
                    **stats,
                }
                with open(self.log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                if self.steps_done >= next_save:
                    self.save(f"ckpt_{self.steps_done // 1_000_000:04d}M.pt")
                    next_save += cfg.save_every_steps
            self.save("final.pt")
        finally:
            for p in pipes:
                try:
                    p.send(None)
                except (BrokenPipeError, OSError):
                    pass
            for p in procs:
                p.join(timeout=10)

    def _update(self, batches: list) -> dict:
        torch, cfg = self.torch, self.cfg
        obs = np.concatenate([b["obs"] for b in batches], axis=1)  # (T, N, obs)
        act = np.concatenate([b["act"] for b in batches], axis=1)
        logp = np.concatenate([b["logp"] for b in batches], axis=1)
        rew = np.concatenate([b["rew"] for b in batches], axis=1).astype(np.float64)
        term = np.concatenate([b["term"] for b in batches], axis=1)
        trunc = np.concatenate([b["trunc"] for b in batches], axis=1)
        last = np.concatenate([b["last_obs"] for b in batches], axis=0)
        T, N = rew.shape
        with torch.no_grad():
            v = self.net.critic(torch.as_tensor(self.norm(obs.reshape(T * N, -1)), dtype=torch.float32)).numpy().reshape(T, N)
            v_last = self.net.critic(torch.as_tensor(self.norm(last), dtype=torch.float32)).numpy()[:, 0]
            offset = 0
            for b in batches:
                n_b = b["obs"].shape[1]
                if b["trunc_obs"]:
                    keys = list(b["trunc_obs"].keys())
                    fo = np.stack([b["trunc_obs"][k] for k in keys])
                    vf = self.net.critic(torch.as_tensor(self.norm(fo), dtype=torch.float32)).numpy()[:, 0]
                    for (t, i), val in zip(keys, vf):
                        rew[t, offset + i] += cfg.gamma * val
                offset += n_b
        done = term | trunc
        adv = np.zeros((T, N))
        gae = np.zeros(N)
        for t in reversed(range(T)):
            v_next = v_last if t == T - 1 else v[t + 1]
            nonterm = 1.0 - done[t]
            delta = rew[t] + cfg.gamma * v_next * nonterm - v[t]
            gae = delta + cfg.gamma * cfg.lam * nonterm * gae
            adv[t] = gae
        ret = adv + v
        o = torch.as_tensor(self.norm(obs.reshape(T * N, -1)), dtype=torch.float32)
        a = torch.as_tensor(act.reshape(T * N, -1))
        lp_old = torch.as_tensor(logp.reshape(-1))
        A = torch.as_tensor(adv.reshape(-1), dtype=torch.float32)
        A = (A - A.mean()) / (A.std() + 1e-8)
        R = torch.as_tensor(ret.reshape(-1), dtype=torch.float32)
        n = T * N
        mb = n // cfg.minibatches
        clipfrac, kl, pl, vl = [], [], [], []
        for _ in range(cfg.epochs):
            perm = torch.randperm(n)
            for s in range(0, n - mb + 1, mb):
                idx = perm[s : s + mb]
                dist = self.net.dist(o[idx])
                lp = dist.log_prob(a[idx]).sum(-1)
                ratio = (lp - lp_old[idx]).exp()
                s1, s2 = ratio * A[idx], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * A[idx]
                loss_pi = -torch.min(s1, s2).mean()
                loss_v = 0.5 * (self.net.critic(o[idx]).squeeze(-1) - R[idx]).pow(2).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = loss_pi + cfg.vf_coef * loss_v - cfg.ent_coef * ent
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    clipfrac.append(((ratio - 1).abs() > cfg.clip).float().mean().item())
                    kl.append((lp_old[idx] - lp).mean().item())
                pl.append(loss_pi.item())
                vl.append(loss_v.item())
        mean_kl = float(np.mean(kl))
        lr = self.opt.param_groups[0]["lr"]
        if cfg.target_kl > 0:
            if mean_kl > 2.0 * cfg.target_kl:
                lr = max(cfg.lr_min, lr / 1.5)
            elif mean_kl < 0.5 * cfg.target_kl:
                lr = min(cfg.lr_max, lr * 1.5)
            for g in self.opt.param_groups:
                g["lr"] = lr
        return {
            "lr": lr,
            "loss_pi": float(np.mean(pl)),
            "loss_v": float(np.mean(vl)),
            "approx_kl": float(np.mean(kl)),
            "clipfrac": float(np.mean(clipfrac)),
            "std": self.net.log_std.exp().detach().numpy().round(4).tolist(),
        }


def load_policy(path: str):
    """Deterministic policy from a checkpoint: returns (act_fn(obs (n, 46)) -> (n, 4), checkpoint dict)."""
    torch = _torch()
    from integrations.drone_mujoco.rl.x2_gate_env import ACT_DIM, OBS_DIM

    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = build_actor_critic(OBS_DIM, ACT_DIM, 0.0)
    net.load_state_dict(ck["model"])
    net.eval()
    norm = RunningNorm.from_state(ck["norm"])

    def act(obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            x = torch.as_tensor(norm(np.atleast_2d(obs)), dtype=torch.float32)
            return np.clip(net.actor(x).numpy(), -1.0, 1.0)

    return act, ck
