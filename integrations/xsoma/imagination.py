"""Learning through imagination, in small: the training loop of XSoma on the cart task of toy_task.py.

One iteration has the three parts of upstream xsoma/train.py (its docstring, lines 4-12):
  1. collect: each cart takes one step. Half of the carts add noise to the action.
  2. fit the world model: it predicts windows of recorded steps from the first state of each window.
  3. update the policy: start at recorded states, let the policy act `horizon` steps inside the world model,
     score each imagined step with the exact reward and the exact fall rule of the task,
     and follow the gradient of that score back through the imagined steps. There is no critic.

Written from the equations of the paper (arXiv 2611.20452, equation 1 and section II-C) and the upstream docstrings.
This file holds no upstream file. Four small functions follow the structure of upstream functions (MIT license):
`fall_flag`, `discounted_return` with `survival`, `norm_update` and `clip_by_global_norm` (README, section 1.3).
The functions are small on purpose; tests/test_xsoma.py checks each one.
"""

from __future__ import annotations

import dataclasses
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import toy_task as task

# Weight of the new speed in the drift of a position: (n + 1) / (2 n) for n semi-implicit substeps.
# Upstream uses the same constant (nets.py line 106); `drift_weight` derives it.
DRIFT_W = (task.DECIMATION + 1) / (2 * task.DECIMATION)


@dataclasses.dataclass(frozen=True)
class Config:
    """The options of one training run. The names follow upstream xsoma/train.py, `Config` (lines 41-100)."""

    num_envs: int = 256
    iterations: int = 1500
    buffer_steps: int = 200  # replay buffer length in steps of all carts
    warmup_steps: int = 32  # steps collected before the first iteration
    wm_only_iters: int = 100  # first iterations: they fit only the world model
    hidden: int = 64  # width of the two hidden layers of each network
    wm_window: int = 8  # steps of one training window of the world model
    wm_batches: int = 3  # world-model gradient steps for each iteration
    wm_batch: int = 256  # windows for each gradient step
    wm_lr: float = 1e-3
    horizon: int = 48  # imagined steps of one policy update (0.96 s)
    pi_batch: int = 256  # imagined rollouts of one policy update
    pi_updates: int = 2  # policy updates for each iteration
    pi_lr: float = 1e-3  # upstream: 3e-4 (train.py, line 73), for a much larger network
    pi_clip: float = 1.0  # gradient-norm clip
    pi_ema: float = 0.995  # the evaluated policy is a moving average of the trained one
    gamma: float = 0.99
    action_noise: float = 0.3
    det_share: float = 0.5  # share of carts that collect without noise
    cmd_fresh: float = 0.5  # share of imagined rollouts that start with a new command
    term_tau: float = 0.05  # rad, width of the sigmoid that gives a fall its gradient
    fall_gradient: str = "straight_through"  # "straight_through" | "none" | "soft"
    upright_weight: float = task.WEIGHTS["upright"]  # 0 removes the dense penalty on the pole angle in imagination
    stale_learners: int = 1  # more than 1: that many gradients come from the same policy, applied one after another
    ckpt_iters: int = 50  # iterations between two checkpoints


# ------------------------------------------------------------------ small tools
def mlp_init(key, sizes, last_scale=1.0):
    """Layers with uniform weights in +-1/sqrt(inputs), as torch.nn.Linear. `last_scale` shrinks the last layer."""
    layers = []
    for i, (k, n_in, n_out) in enumerate(zip(jax.random.split(key, len(sizes) - 1), sizes[:-1], sizes[1:])):
        bound = 1.0 / np.sqrt(n_in)
        scale = last_scale if i == len(sizes) - 2 else 1.0
        layers.append({"w": scale * jax.random.uniform(k, (n_in, n_out), minval=-bound, maxval=bound), "b": jnp.zeros(n_out)})
    return layers


def mlp_apply(layers, x, act):
    for layer in layers[:-1]:
        x = act(x @ layer["w"] + layer["b"])
    return x @ layers[-1]["w"] + layers[-1]["b"]


def policy_action(pi, obs):
    """The raw action of the policy for an observation."""
    return mlp_apply(pi, obs, jax.nn.elu)[..., 0]


def norm_init(dim):
    return {"mean": jnp.zeros(dim), "var": jnp.ones(dim), "count": jnp.zeros(())}


def norm_update(st, x):
    """Merges the mean and the variance of the batch x into the running values (as upstream nets.rn_update)."""
    x = x.reshape(-1, x.shape[-1])
    n = x.shape[0]
    m, v = x.mean(0), x.var(0)
    total = st["count"] + n
    delta = m - st["mean"]
    mean = st["mean"] + delta * n / total
    var = (st["var"] * st["count"] + v * n + delta**2 * st["count"] * n / total) / total
    return {"mean": mean, "var": var, "count": total}


def norm_std(st, eps):
    return jnp.sqrt(st["var"] + eps**2)


def adam_init(params):
    zeros = jax.tree.map(jnp.zeros_like, params)
    return {"m": zeros, "v": zeros, "t": jnp.zeros((), jnp.int32)}


def adam_step(params, grads, state, lr, b1=0.9, b2=0.999, eps=1e-8):
    """One Adam step (Kingma and Ba, 2015, algorithm 1)."""
    t = state["t"] + 1
    m = jax.tree.map(lambda m_, g: b1 * m_ + (1 - b1) * g, state["m"], grads)
    v = jax.tree.map(lambda v_, g: b2 * v_ + (1 - b2) * g * g, state["v"], grads)
    c1, c2 = 1 - b1 ** t.astype(jnp.float32), 1 - b2 ** t.astype(jnp.float32)
    new = jax.tree.map(lambda p, m_, v_: p - lr * (m_ / c1) / (jnp.sqrt(v_ / c2) + eps), params, m, v)
    return new, {"m": m, "v": v, "t": t}


def clip_by_global_norm(grads, max_norm):
    """Scales the gradient so that its norm is at most `max_norm`. Returns the gradient and the norm before."""
    norm = jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree.leaves(grads)))
    return jax.tree.map(lambda g: g * jnp.minimum(max_norm / (norm + 1e-6), 1.0), grads), norm


# ------------------------------------------------------------------ world model
def drift_weight(substeps):
    """The weight w with: displacement = dt * ((1 - w) * old speed + w * new speed), exact for a constant acceleration.

    n semi-implicit substeps of length h with the acceleration a give the speeds v0 + k h a, k = 1..n.
    The position moves by h * sum_k (v0 + k h a) = n h v0 + h^2 a n (n + 1) / 2.
    With dt = n h and new speed v0 + n h a, this equals dt * ((1 - w) v0 + w v_new) for w = (n + 1) / (2 n).
    """
    return (substeps + 1) / (2 * substeps)


def wm_inputs(state, action, xi):
    """What the world model sees. The cart position is not part of it, so the model works at each place."""
    v, theta, omega = state
    return jnp.concatenate([jnp.stack([v, jnp.sin(theta), jnp.cos(theta), omega, jnp.clip(action, -1.0, 1.0)], -1), xi], -1)


def wm_targets(state, new_state, w=DRIFT_W):
    """What the network learns: the change of both speeds, and the part of the angle change that the drift does not explain."""
    v, theta, omega = state
    v1, theta1, omega1 = new_state
    return jnp.stack([v1 - v, theta1 - theta - task.DT * ((1 - w) * omega + w * omega1), omega1 - omega], -1)


def wm_integrate(state, out, w=DRIFT_W):
    """The next state from the network output: the inverse of `wm_targets`."""
    v, theta, omega = state
    omega1 = omega + out[..., 2]
    return v + out[..., 0], theta + task.DT * ((1 - w) * omega + w * omega1) + out[..., 1], omega1


def wm_step(wm, norm, state, action, xi):
    """One imagined step: normalize the input, run the network, undo the output normalization, integrate."""
    x = (wm_inputs(state, action, xi) - norm["in"]["mean"]) / norm_std(norm["in"], 1e-2)
    y = mlp_apply(wm, x, jax.nn.silu) * norm_std(norm["out"], 1e-4) + norm["out"]["mean"]
    return wm_integrate(state, y)


def wm_rollout(wm, norm, state, actions, xi):
    """Open loop: the model starts at `state` and then feeds on its own predictions. actions: (B, K)."""
    def step(s, a):
        s1 = wm_step(wm, norm, s, a, xi)
        return s1, s1

    _, states = jax.lax.scan(step, state, jnp.swapaxes(actions, 0, 1))
    return tuple(jnp.swapaxes(x, 0, 1) for x in states)  # each (B, K)


def wm_loss(wm, norm, window):
    """Squared open-loop error of each window, in units of the usual one-step change (paper, section II).

    window: s (3, B) first state, a (B, K), s1 (3, B, K) true next states, xi (B, 3), mask (B, K).
    """
    pred = jnp.stack(wm_rollout(wm, norm, tuple(window["s"]), window["a"], window["xi"]), -1)  # (B, K, 3)
    true = jnp.moveaxis(window["s1"], 0, -1)
    err = ((pred - true) / norm_std(norm["inc"], 1e-3)) ** 2
    return (err.mean(-1) * window["mask"]).sum() / window["mask"].shape[0]


# ------------------------------------------------------------------ imagination
def fall_flag(clearance, tau, gradient="straight_through"):
    """The fall flag d of an imagined state.

    straight_through  value: the exact 0 or 1. gradient: that of a sigmoid of the clearance (paper, section II-C).
    none              value: the exact 0 or 1. gradient: 0.
    soft              value and gradient of the sigmoid (the choice of XMimic, same section).
    """
    hard = (clearance < 0.0).astype(clearance.dtype)
    soft = jax.nn.sigmoid(-clearance / tau)
    if gradient == "none":
        return hard
    if gradient == "soft":
        return soft
    # The brackets matter: (hard + soft) - soft is 0.99999994 for some values in 32-bit numbers, and not 1.
    return hard + (soft - jax.lax.stop_gradient(soft))


def survival(falls):
    """c_t for t = 0..H-1: 1 while no earlier imagined state was a fall. falls: (H, B), the flags d_1..d_H."""
    alive = jnp.cumprod(1.0 - falls, 0)
    return jnp.concatenate([jnp.ones_like(alive[:1]), alive[:-1]], 0)


def discounted_return(rewards, falls, gamma):
    """G = sum_t gamma^t c_t r_t with c_0 = 1 and c_{t+1} = c_t (1 - d_{t+1}) (paper, equation 1, without the critic).

    rewards, falls: (H, B). The reward r_t and the flag d_{t+1} both belong to the state after step t.
    So the step that ends in a fall still counts, and each later step counts 0.
    """
    discount = gamma ** jnp.arange(rewards.shape[0], dtype=rewards.dtype)[:, None]
    return (discount * survival(falls) * rewards).sum(0)


def model_dynamics(wm, norm):
    """The learned world model as a function (state, action, xi) -> next state."""
    return lambda state, action, xi: wm_step(wm, norm, state, action, xi)


def physics_dynamics(state, action, xi):
    """The true physics of toy_task.py in JAX. Training never uses it: it is the reference of the experiments."""
    length, m_pole, gain = task.unscale_context(xi, xp=jnp)
    return task.physics(state, task.motor_force(action, gain, xp=jnp), length, m_pole, xp=jnp)


def imagine(pi, dynamics, start, noise, cfg: Config, action_noise=None, sigma=0.0, pathwise=True):
    """`cfg.horizon` imagined steps from each start state. Returns the return G (B,) and the parts of it.

    noise         observation noise, (H, 2, B), uniform in -1..1
    action_noise  (H, B) standard normal numbers, or None. The action is the policy output plus sigma times this noise.
                  Training uses none; the gradient experiment does.
    pathwise      True: the gradient goes through the dynamics, the reward and the fall flag (what XSoma does).
                  False: the states are constants, as a simulator without derivatives gives them. `logp` then carries
                  the only path from the policy weights: the log-probability of each action that was taken.
    """
    block = (lambda x: x) if pathwise else jax.lax.stop_gradient

    def step(carry, x):
        state, a_last, cmd = carry
        obs_noise, eps = x
        mean = policy_action(pi, task.observation(block(state), block(a_last), cmd, obs_noise, xp=jnp))
        a = block(mean) + sigma * eps
        new = jax.tree.map(block, dynamics(state, a, start["xi"]))
        r = task.reward(task.reward_terms(new, a, a_last, cmd, xp=jnp), {"upright": cfg.upright_weight})
        d = fall_flag(task.clearance(new, xp=jnp), cfg.term_tau, cfg.fall_gradient)
        logp = -((jax.lax.stop_gradient(a) - mean) ** 2) / (2.0 * max(sigma, 1e-6) ** 2)
        return (new, a, cmd), (r, d, logp)

    eps = jnp.zeros(noise.shape[:1] + noise.shape[2:]) if action_noise is None else action_noise
    _, (r, d, logp) = jax.lax.scan(step, (tuple(start["s"]), start["a_last"], start["cmd"]), (noise, eps))
    return discounted_return(r, d, cfg.gamma), {"r": r, "d": d, "logp": logp, "alive_before": survival(d)}


def policy_loss(pi, wm, norm, start, noise, cfg: Config):
    """The loss of the policy update: minus the mean imagined return."""
    g, parts = imagine(pi, model_dynamics(wm, norm), start, noise, cfg)
    return -g.mean(), {"G": g.mean(), "survive": jnp.prod(1.0 - jax.lax.stop_gradient(parts["d"]), 0).mean()}


def pathwise_gradient(pi, dynamics, start, noise, action_noise, cfg: Config, sigma):
    """The gradient of the mean return through the dynamics, with the same action noise as the estimate below."""
    return jax.grad(lambda p: imagine(p, dynamics, start, noise, cfg, action_noise, sigma)[0].mean())(pi)


def score_function_gradient(pi, dynamics, start, noise, action_noise, cfg: Config, sigma):
    """The gradient estimate that needs no derivative of the dynamics (Williams, 1992, REINFORCE, with a baseline).

    g = mean over rollouts of (G - mean G) * sum_t c_t grad log pi(a_t | o_t). Steps after a fall have c_t = 0:
    their actions cannot change the return.
    """
    def surrogate(p):
        g, parts = imagine(p, dynamics, start, noise, cfg, action_noise, sigma, pathwise=False)
        g = jax.lax.stop_gradient(g)
        return ((g - g.mean()) * (jax.lax.stop_gradient(parts["alive_before"]) * parts["logp"]).sum(0)).mean()

    return jax.grad(surrogate)(pi)


# ------------------------------------------------------------------ replay buffer (NumPy, on the host)
class Buffer:
    """The last `steps` steps of all carts, laid out (time, cart)."""

    KEYS = {"s": (3,), "s1": (3,), "a": (), "a_last": (), "cmd": (), "t": (), "xi": (3,), "cut": ()}

    def __init__(self, steps, n):
        self.steps, self.n, self.size, self.ptr = steps, n, 0, 0
        self.data = {k: np.zeros((steps, n) + shape, np.float32) for k, shape in self.KEYS.items()}

    def add(self, rec):
        for k in self.KEYS:
            x = np.asarray(rec[k], np.float32)
            self.data[k][self.ptr] = x.T if k in ("s", "s1") else x
        self.ptr, self.size = (self.ptr + 1) % self.steps, min(self.size + 1, self.steps)

    def _rows(self, age):
        return (self.ptr - self.size + age) % self.steps

    def sample_windows(self, rng, batch, k):
        """`batch` windows of k steps of one cart each. mask: a step counts while no earlier step of the window was cut."""
        age = rng.integers(0, self.size - k + 1, batch)
        env = rng.integers(0, self.n, batch)
        rows = self._rows(age[:, None] + np.arange(k))
        get = lambda key: self.data[key][rows, env[:, None]]  # noqa: E731
        cut = get("cut")
        mask = np.cumprod(np.concatenate([np.ones((batch, 1), np.float32), 1.0 - cut[:, :-1]], 1), 1)
        return {"s": get("s")[:, 0].T, "a": get("a"), "s1": np.moveaxis(get("s1"), -1, 0), "xi": get("xi")[:, 0], "mask": mask}

    def sample_starts(self, rng, batch, cmd_fresh):
        """Start states for imagination. A share `cmd_fresh` gets a new command (upstream train.py lines 258-270)."""
        rows = self._rows(rng.integers(0, self.size, batch))
        env = rng.integers(0, self.n, batch)
        get = lambda key: self.data[key][rows, env]  # noqa: E731
        cmd = np.where(rng.uniform(size=batch) < cmd_fresh, task.sample_commands(rng, batch), get("cmd"))
        return {"s": get("s").T, "a_last": get("a_last"), "cmd": cmd.astype(np.float32), "t": get("t"), "xi": get("xi")}


# ------------------------------------------------------------------ the training loop
class Learner:
    """Holds the networks and the compiled update functions of one run."""

    def __init__(self, cfg: Config, seed: int):
        self.cfg = cfg
        k_pi, k_wm = jax.random.split(jax.random.PRNGKey(seed))
        h = cfg.hidden
        self.pi = mlp_init(k_pi, [task.OBS_DIM, h, h, 1], last_scale=0.01)
        self.avg = jax.tree.map(jnp.copy, self.pi)
        self.wm = mlp_init(k_wm, [5 + task.XI_DIM, h, h, 3], last_scale=0.0)  # starts at the mean change of the data
        self.norm = {"in": norm_init(5 + task.XI_DIM), "out": norm_init(3), "inc": norm_init(3)}
        self.opt_pi, self.opt_wm = adam_init(self.pi), adam_init(self.wm)

        def ingest(norm, s, a, s1, xi):
            return {"in": norm_update(norm["in"], wm_inputs(tuple(s), a, xi)),
                    "out": norm_update(norm["out"], wm_targets(tuple(s), tuple(s1))),
                    "inc": norm_update(norm["inc"], jnp.stack(s1, -1) - jnp.stack(s, -1))}

        def wm_update(wm, opt, norm, window):
            loss, grads = jax.value_and_grad(wm_loss)(wm, norm, window)
            grads, _ = clip_by_global_norm(grads, 1.0)
            wm, opt = adam_step(wm, grads, opt, cfg.wm_lr)
            return wm, opt, loss / cfg.wm_window

        def pi_grad(pi, wm, norm, start, noise):
            (_, aux), grads = jax.value_and_grad(policy_loss, has_aux=True)(pi, wm, norm, start, noise, cfg)
            return grads, aux

        def pi_apply(pi, opt, avg, grads, first):
            grads, norm_before = clip_by_global_norm(grads, cfg.pi_clip)
            ok = jnp.isfinite(norm_before)
            grads = jax.tree.map(lambda g: jnp.where(ok, g, 0.0), grads)
            new, new_opt = adam_step(pi, grads, opt, cfg.pi_lr, b2=0.95)
            pi = jax.tree.map(lambda a, b: jnp.where(ok, a, b), new, pi)
            opt = jax.tree.map(lambda a, b: jnp.where(ok, a, b), new_opt, opt)
            avg = jax.tree.map(lambda a, p: jnp.where(first, p, a + (1 - cfg.pi_ema) * (p - a)), avg, pi)
            return pi, opt, avg, norm_before

        self._ingest, self._wm_update = jax.jit(ingest), jax.jit(wm_update)
        self._pi_grad, self._pi_apply = jax.jit(pi_grad), jax.jit(pi_apply)
        self._act = jax.jit(policy_action)

    def act(self, params, obs):
        return np.asarray(self._act(params, jnp.asarray(obs, jnp.float32)))

    def update_world_model(self, buffer, rng):
        loss = 0.0
        for _ in range(self.cfg.wm_batches):
            window = buffer.sample_windows(rng, self.cfg.wm_batch, self.cfg.wm_window)
            self.wm, self.opt_wm, loss = self._wm_update(self.wm, self.opt_wm, self.norm, window)
        return float(loss)

    def update_policy(self, buffer, rng, first):
        """`pi_updates` policy updates. With `stale_learners` L > 1, each round takes L gradients from the same policy
        and applies them one after another, as the learners of upstream multi_gpu.py do (its lines 9-12)."""
        cfg, stats, done = self.cfg, {}, 0
        while done < cfg.pi_updates:
            grads = []
            for _ in range(min(cfg.stale_learners, cfg.pi_updates - done)):
                start = buffer.sample_starts(rng, cfg.pi_batch, cfg.cmd_fresh)
                noise = rng.uniform(-1.0, 1.0, (cfg.horizon, 2, cfg.pi_batch)).astype(np.float32)
                g, stats = self._pi_grad(self.pi, self.wm, self.norm, start, noise)
                grads.append(g)
            for g in grads:
                self.pi, self.opt_pi, self.avg, gn = self._pi_apply(self.pi, self.opt_pi, self.avg, g, first and done == 0)
                done += 1
        return {"G": float(stats["G"]), "survive": float(stats["survive"]), "grad_norm": float(gn)}


def train(cfg: Config = Config(), seed: int = 0, log=None):
    """Trains one policy. Returns the checkpoints (averaged policy, env steps, training seconds) and the learner.

    The clock starts after the first calls of the compiled functions, as upstream excludes compilation (README, line 86).
    """
    rng = np.random.default_rng(seed)
    sim = task.ToySim(cfg.num_envs, seed + 1000)
    learner, buffer = Learner(cfg, seed), Buffer(cfg.buffer_steps, cfg.num_envs)
    noisy = (np.arange(cfg.num_envs) * cfg.det_share) % 1.0 >= cfg.det_share  # upstream train.py line 196

    def collect():
        a = learner.act(learner.pi, sim.observe()) + np.where(noisy, cfg.action_noise, 0.0) * rng.standard_normal(cfg.num_envs)
        rec = sim.step(a)
        buffer.add(rec)
        learner.norm = learner._ingest(learner.norm, rec["s"].astype(np.float32), rec["a"].astype(np.float32),
                                       rec["s1"].astype(np.float32), rec["xi"].astype(np.float32))

    for _ in range(cfg.warmup_steps):
        collect()
    # Compile outside the clock: run each function once on copies and drop the results.
    saved = (learner.pi, learner.avg, learner.wm, learner.opt_pi, learner.opt_wm)
    learner.update_world_model(buffer, np.random.default_rng(0))
    learner.update_policy(buffer, np.random.default_rng(0), True)
    learner.pi, learner.avg, learner.wm, learner.opt_pi, learner.opt_wm = saved
    checkpoints, t0, env_steps = [], time.perf_counter(), cfg.warmup_steps * cfg.num_envs
    for it in range(1, cfg.iterations + 1):
        collect()
        env_steps += cfg.num_envs
        wm_value = learner.update_world_model(buffer, rng)
        stats = {}
        if it > cfg.wm_only_iters:
            stats = learner.update_policy(buffer, rng, first=it == cfg.wm_only_iters + 1)
        if it % cfg.ckpt_iters == 0:
            checkpoints.append({"it": it, "env_steps": env_steps, "train_s": time.perf_counter() - t0,
                                "policy": jax.tree.map(np.asarray, learner.avg if it > cfg.wm_only_iters else learner.pi),
                                "wm_loss": wm_value, **stats})
            if log:
                log(f"it {it} steps {env_steps} wm {wm_value:.4f} " + " ".join(f"{k} {v:.3f}" for k, v in stats.items()))
    return checkpoints, learner, buffer


def evaluate_checkpoints(checkpoints, learner, n=512, seed=1):
    """The upstream protocol: each checkpoint drives the same n episodes after the training (README, lines 81-85)."""
    rows = []
    for c in checkpoints:
        res = task.evaluate(lambda obs, p=c["policy"]: learner.act(p, obs), n=n, seed=seed)
        rows.append({k: v for k, v in c.items() if k != "policy"} | res)
    return rows


def main(argv=None):
    """Trains one policy on the CPU and prints the evaluation of each checkpoint."""
    import argparse

    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--seed", type=int, default=0)
    for field in dataclasses.fields(Config):  # each option of Config is a flag of the same name
        p.add_argument(f"--{field.name}", type=type(field.default), default=field.default)
    a = vars(p.parse_args(argv))
    seed = a.pop("seed")
    cfg = Config(**a)
    checkpoints, learner, _ = train(cfg, seed, log=print)
    print(f"training: {checkpoints[-1]['train_s']:.0f} s for {checkpoints[-1]['env_steps']} environment steps")
    print("   it  env steps  tracking  no fall  speed error (m/s)")
    for r in evaluate_checkpoints(checkpoints, learner):
        print(f"{r['it']:5d}  {r['env_steps']:9d}  {r['tracking']:8.3f}  {r['success']:7.3f}  {r['err_v']:8.3f}")


if __name__ == "__main__":
    main()
