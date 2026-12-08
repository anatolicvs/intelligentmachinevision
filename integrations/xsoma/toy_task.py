"""A small task with the shape of Holosoma's task: follow a speed command and do not fall.

A cart balances a pole. The policy pushes the cart. A command gives the cart speed to hold.
The pole stands for the robot body: when it leans too far, the episode ends in a fall.

The file has two users, as upstream xsoma/task.py has (its line 2):
  - `ToySim`, the simulator, calls the functions with NumPy arrays.
  - imagination.py calls the same functions with JAX arrays on states that a learned model predicts.
So the reward and the fall rule are never learned. Each function takes the array module `xp`.

State    s = (v, theta, omega): cart speed (m/s), pole angle from upright (rad), pole angular speed (rad/s).
Action   a: one number. The motor force is F_MAX * gain * clip(a, -1, 1).
Context  xi = (pole half-length, pole mass, motor gain) of one cart, each mapped to -1..1. Fixed for each cart.
"""

from __future__ import annotations

import numpy as np

# ------------------------------------------------------------------ time and limits (upstream task.py lines 50-52)
SIM_DT, DECIMATION = 0.005, 4  # physics step (s) and physics steps for each policy step
DT = SIM_DT * DECIMATION  # 50 Hz policy, as Holosoma
MAX_EPISODE = 500  # policy steps of one episode without a fall (10 s)
THETA_MAX = 0.6  # rad: a pole angle above this is a fall
F_MAX = 15.0  # N
M_CART, GRAVITY = 1.0, 9.81

# ------------------------------------------------------------------ commands and pushes (upstream task.py lines 83-85, 268-269)
CMD_RANGE = 1.0  # m/s: the command is uniform in -1..1
STAND_PROB = 0.2  # share of commands that are 0
RESAMPLE = 250  # steps between two commands (5 s)
PUSH_INTERVAL = (2.0, 4.0)  # s between two pushes of one cart
PUSH_VEL = 0.5  # m/s: a push changes the cart speed by at most this value

# ------------------------------------------------------------------ randomization, drawn once for each cart
LENGTH = (0.4, 0.6)  # m, half-length of the pole
M_POLE = (0.08, 0.15)  # kg
GAIN = (0.8, 1.2)  # factor on the motor force

# ------------------------------------------------------------------ reward: r = DT * sum_i w_i r_i (upstream task.py lines 168-224)
SIGMA_TRACK = 0.25  # (m/s)^2, as Holosoma's tracking_sigma
WEIGHTS = {"tracking": 2.0, "alive": 1.0, "upright": -10.0, "action_rate": -0.1}  # -10: Holosoma's orientation weight
TERMS = tuple(WEIGHTS)
OBS_DIM, STATE_DIM, XI_DIM = 5, 3, 3
OBS_NOISE = (0.05, 0.1)  # uniform noise on the speed and on the angular speed that the policy sees


def accelerations(v, theta, omega, force, length, m_pole, xp=np):
    """Cart acceleration and pole angular acceleration (the pole is a uniform rod of length 2 * length).

    Source: R. Florian, "Correct equations for the dynamics of the cart-pole system" (2007), equations 23 and 24,
    without friction. tests/test_xsoma.py checks them with the energy, which they must keep.
    """
    total = M_CART + m_pole
    sin, cos = xp.sin(theta), xp.cos(theta)
    temp = (force + m_pole * length * omega**2 * sin) / total
    alpha = (GRAVITY * sin - cos * temp) / (length * (4.0 / 3.0 - m_pole * cos**2 / total))
    return temp - m_pole * length * alpha * cos / total, alpha


def physics(state, force, length, m_pole, substeps=DECIMATION, h=SIM_DT, xp=np):
    """`substeps` semi-implicit Euler steps: first the speeds, then the angle with the new angular speed."""
    v, theta, omega = state
    for _ in range(substeps):
        acc, alpha = accelerations(v, theta, omega, force, length, m_pole, xp)
        v = v + h * acc
        omega = omega + h * alpha
        theta = theta + h * omega
    return v, theta, omega


def energy(state, length, m_pole):
    """Kinetic plus potential energy (J). Without motor force the true motion keeps it constant."""
    v, theta, omega = state
    vx = v + length * omega * np.cos(theta)  # speed of the pole center
    vy = -length * omega * np.sin(theta)
    spin = m_pole * length**2 / 3.0 * omega**2 / 2.0  # a rod turns about its center with I = m (2 l)^2 / 12
    return M_CART * v**2 / 2.0 + m_pole * (vx**2 + vy**2) / 2.0 + spin + m_pole * GRAVITY * length * np.cos(theta)


def motor_force(action, gain, xp=np):
    """The force of a raw action: the action is cut to -1..1 first."""
    return F_MAX * gain * xp.clip(action, -1.0, 1.0)


def reward_terms(state, action, action_before, command, xp=np):
    """The unweighted reward terms of one step, read on the state after the physics."""
    v, theta, _ = state
    return {
        "tracking": xp.exp(-((command - v) ** 2) / SIGMA_TRACK),
        "alive": xp.ones_like(v),
        "upright": theta**2,
        "action_rate": (action - action_before) ** 2,
    }


def reward(terms, weights=None):
    """r = DT * sum_i w_i r_i. `weights` replaces single entries of WEIGHTS."""
    w = WEIGHTS | (weights or {})
    return DT * sum(w[k] * terms[k] for k in TERMS)


def clearance(state, xp=np):
    """How far the pole is from a fall (rad). Negative means that the pole fell."""
    return THETA_MAX - xp.abs(state[1])


def observation(state, action_before, command, noise=None, xp=np):
    """What the policy sees: last action, command, cart speed, 5 x pole angle, angular speed.

    `noise` is a pair of arrays in -1..1 for the speed and the angular speed, or None.
    """
    v, theta, omega = state
    if noise is not None:
        v = v + OBS_NOISE[0] * noise[0]
        omega = omega + OBS_NOISE[1] * noise[1]
    return xp.stack([action_before, command, v, 5.0 * theta, omega], -1)


def scale_context(length, m_pole, gain, xp=np):
    """The context xi: each randomized value mapped to -1..1."""
    def unit(x, lo_hi):
        return 2.0 * (x - lo_hi[0]) / (lo_hi[1] - lo_hi[0]) - 1.0

    return xp.stack([unit(length, LENGTH), unit(m_pole, M_POLE), unit(gain, GAIN)], -1)


def unscale_context(xi, xp=np):
    """The inverse of `scale_context`: (pole half-length, pole mass, motor gain)."""
    def value(x, lo_hi):
        return lo_hi[0] + (x + 1.0) * (lo_hi[1] - lo_hi[0]) / 2.0

    return value(xi[..., 0], LENGTH), value(xi[..., 1], M_POLE), value(xi[..., 2], GAIN)


def hand_controller(obs, k_theta=1.2, k_omega=1.0, lean=0.15):
    """A controller written by hand, as a reference: lean the pole toward the speed error, then balance it.

    obs: the observation of `observation`. It holds 5 x angle, so `k_theta` 1.2 is a gain of 6 on the angle.
    """
    _, cmd, v, theta5, omega = np.moveaxis(np.asarray(obs), -1, 0)
    return k_theta * (theta5 - 5.0 * lean * np.clip(cmd - v, -1.0, 1.0)) + k_omega * omega


def sample_commands(rng, n):
    """n commands: uniform in -CMD_RANGE..CMD_RANGE, and 0 with the probability STAND_PROB."""
    cmd = rng.uniform(-CMD_RANGE, CMD_RANGE, n)
    return np.where(rng.uniform(size=n) <= STAND_PROB, 0.0, cmd)


class ToySim:
    """N carts in NumPy. The learner sees it as a black box: it gets numbers, no gradients.

    One step, in the order of upstream xsoma/sim.py (its docstring, steps 1 to 6):
      1. cut the action, 2. physics, 3. count the step, find falls and time-outs, give the reward of the new state,
      4. start finished carts again, 5. give new commands every RESAMPLE steps, 6. push some carts, then observe.
    """

    def __init__(self, n, seed, random_start=True, pushes=True):
        self.n, self.rng, self.pushes = n, np.random.default_rng(seed), pushes
        r = self.rng
        self.length = r.uniform(*LENGTH, n)
        self.m_pole = r.uniform(*M_POLE, n)
        self.gain = r.uniform(*GAIN, n)
        self.xi = scale_context(self.length, self.m_pole, self.gain)
        self.state = np.zeros((3, n))
        self.t = np.zeros(n, dtype=np.int64)
        self.a_last = np.zeros(n)
        self.cmd = np.zeros(n)
        self.next_push = np.zeros(n, dtype=np.int64)
        self._reset(np.ones(n, dtype=bool))
        if random_start:  # episodes end at different times, as upstream `random_start` (train.py line 53)
            self.t = r.integers(0, MAX_EPISODE, n)

    def _reset(self, mask):
        k, r = int(mask.sum()), self.rng
        if k == 0:
            return
        self.state[:, mask] = np.stack([r.uniform(-0.5, 0.5, k), r.uniform(-0.1, 0.1, k), r.uniform(-0.2, 0.2, k)])
        self.t[mask] = 0
        self.a_last[mask] = 0.0
        self.cmd[mask] = sample_commands(r, k)
        self.next_push[mask] = (r.uniform(*PUSH_INTERVAL, k) / DT).astype(np.int64)

    def observe(self, noisy=True):
        noise = self.rng.uniform(-1.0, 1.0, (2, self.n)) if noisy else None
        return observation(self.state, self.a_last, self.cmd, noise)

    def step(self, action):
        """Applies one action for each cart. Returns the record of the step (arrays of length N)."""
        action = np.asarray(action, dtype=float)
        before = {"state": self.state.copy(), "a_last": self.a_last.copy(), "cmd": self.cmd.copy(), "t": self.t.copy()}
        new = np.stack(physics(self.state, motor_force(action, self.gain), self.length, self.m_pole))
        self.t = self.t + 1
        terms = reward_terms(new, action, self.a_last, self.cmd)
        terminated = clearance(new) < 0.0
        truncated = (self.t > MAX_EPISODE) & ~terminated
        done = terminated | truncated
        self.state, self.a_last = new.copy(), action.copy()
        self._reset(done)
        fresh = (self.t % RESAMPLE == 0) & ~done & (self.t > 0)
        self.cmd[fresh] = sample_commands(self.rng, int(fresh.sum()))
        pushed = np.zeros(self.n, dtype=bool)
        if self.pushes:
            pushed = (self.t >= self.next_push) & ~done
            k = int(pushed.sum())
            self.state[0, pushed] += self.rng.uniform(-PUSH_VEL, PUSH_VEL, k)
            self.next_push[pushed] = self.t[pushed] + (self.rng.uniform(*PUSH_INTERVAL, k) / DT).astype(np.int64)
        return {
            "s": before["state"], "a": action, "s1": new, "a_last": before["a_last"], "cmd": before["cmd"],
            "t": before["t"], "xi": self.xi, "reward": reward(terms), "terms": terms,
            "terminated": terminated, "done": done,
            "cut": done | pushed,  # the next state of this cart does not start where this step ended
        }


def evaluate(act, n=512, seed=1, pushes=True):
    """One full episode for each of n carts with the action `act(observation)` and no exploration noise.

    The protocol and the three numbers follow upstream xsoma/evaluate.py (lines 33-61 and 144-147):
      tracking  the weighted tracking term, summed over the episode and divided by the full episode time,
                averaged over the carts (at most WEIGHTS["tracking"]); a fall loses the rest of the episode
      success   the share of carts that reach the time-out without a fall
      err_v     the mean distance between the command and the cart speed while the cart is in its first episode
    """
    sim = ToySim(n, seed, random_start=False, pushes=pushes)
    ended = np.zeros(n, dtype=bool)
    fell = np.zeros(n, dtype=bool)
    track, err, alive_steps, length = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for _ in range(MAX_EPISODE + 2):
        cmd = sim.cmd.copy()
        rec = sim.step(act(sim.observe(noisy=True)))
        live = ~ended
        track += np.where(live, DT * WEIGHTS["tracking"] * rec["terms"]["tracking"], 0.0)
        err += np.where(live, np.abs(cmd - rec["s1"][0]), 0.0)
        alive_steps += live
        end = rec["done"] & live
        length = np.where(end, rec["t"] + 1, length)
        fell |= rec["terminated"] & live
        ended |= end
    return {
        "tracking": float(np.mean(track / (MAX_EPISODE * DT))),
        "success": float(1.0 - fell.mean()),
        "err_v": float(np.mean(err / np.maximum(alive_steps, 1))),
        "len": float(length.mean()),
    }
