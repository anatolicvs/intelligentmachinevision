"""The task of the lesson: shove the puck so that it stops at a target distance. Programs, demonstrations, a policy.

Paper: Gu et al., "Real2Worlds2Real", arXiv 2611.31098, section "Agent-Orchestrated Policy Development".
The paper develops task programs with simulated execution feedback, collects demonstrations in the worlds and
trains imitation policies on them. This file does the same for one small task:

  1. `solve_speed` is the task program. It searches the release speed in a world by simulated execution.
  2. `make_demos` runs the program in many worlds and records observation and action.
  3. `Policy` is a small network. `fit_policy` trains it on the demonstrations (behavior cloning).
  4. `evaluate` runs a policy or a program in worlds that it did not see.
"""

from __future__ import annotations

import numpy as np

from integrations.real2worlds2real import worlds
from integrations.real2worlds2real.worlds import G

TARGET_RANGE = (0.15, 0.45)      # m
PROBE_SPEED_RANGE = (0.6, 1.2)   # m/s
TOLERANCE = 0.02                 # m: a shove succeeds when the puck stops this near to the target
TRACK_NOISE = 0.001              # m


def solve_speed(model, distance, tolerance=0.0005, max_rollouts=8):
    """The release speed for which the puck stops at `distance` in this world. Each step is one rollout."""
    friction = worlds.effective_friction(model)
    speed = float(np.sqrt(2.0 * friction * G * distance))          # start value: v^2 = 2 mu g d
    for _ in range(max_rollouts):
        reached = worlds.stop_distance(model, speed)
        if abs(reached - distance) <= tolerance:
            break
        speed *= float(np.sqrt(distance / max(reached, 1e-6)))     # the distance grows with the speed squared
    return speed


def program_error(twin_friction, real_model, distance):
    """Plan the shove in a twin with `twin_friction`, do it in the real world, return the miss in metres."""
    twin = worlds.slide_model(worlds.SlideSpec(friction=twin_friction))
    return worlds.stop_distance(real_model, solve_speed(twin, distance)) - distance


def probe(model, rng):
    """One test shove with a random speed. The policy sees the speed and the distance that the puck went."""
    speed = float(rng.uniform(*PROBE_SPEED_RANGE))
    reached = worlds.stop_distance(model, speed) + float(rng.normal(0.0, TRACK_NOISE))
    return speed, reached


def make_demos(specs, total, rng):
    """`total` demonstrations, shared evenly between the worlds in `specs`. Returns observations and actions."""
    counts = np.full(len(specs), total // len(specs))
    counts[: total % len(specs)] += 1
    observations, actions = [], []
    for spec, count in zip(specs, counts):
        model = worlds.slide_model(spec)
        for _ in range(int(count)):
            target = float(rng.uniform(*TARGET_RANGE))
            probe_speed, probe_distance = probe(model, rng)
            observations.append([target, probe_speed, probe_distance])
            actions.append(solve_speed(model, target))
    return np.array(observations), np.array(actions)


class Policy:
    """A network with two hidden layers: observation (target, probe speed, probe distance) -> release speed."""

    def __init__(self, hidden=64, seed=0):
        rng = np.random.default_rng(seed)
        sizes = [3, hidden, hidden, 1]
        self.weights = [rng.normal(0.0, np.sqrt(1.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.biases = [np.zeros(b) for b in sizes[1:]]
        self.in_mean, self.in_std, self.out_mean, self.out_std = np.zeros(3), np.ones(3), 0.0, 1.0

    def _forward(self, z):
        activations = [z]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = z @ w + b
            if i < len(self.weights) - 1:
                z = np.tanh(z)
            activations.append(z)
        return activations

    def act(self, observations):
        z = (np.atleast_2d(observations) - self.in_mean) / self.in_std
        return self._forward(z)[-1][:, 0] * self.out_std + self.out_mean


def fit_policy(observations, actions, steps=4000, rate=3e-3, seed=0) -> Policy:
    """Behavior cloning: least squares on the demonstrations with the Adam optimizer, full batch."""
    policy = Policy(seed=seed)
    policy.in_mean, policy.in_std = observations.mean(0), observations.std(0) + 1e-6
    policy.out_mean, policy.out_std = float(actions.mean()), float(actions.std() + 1e-6)
    z = (observations - policy.in_mean) / policy.in_std
    y = ((actions - policy.out_mean) / policy.out_std)[:, None]
    params = policy.weights + policy.biases
    first, second = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    layers = len(policy.weights)
    for step in range(1, steps + 1):
        acts = policy._forward(z)
        delta = 2.0 * (acts[-1] - y) / len(z)
        grads_w, grads_b = [None] * layers, [None] * layers
        for i in reversed(range(layers)):
            grads_w[i], grads_b[i] = acts[i].T @ delta, delta.sum(0)
            if i:
                delta = (delta @ policy.weights[i].T) * (1.0 - acts[i] ** 2)
        for p, g, m, v in zip(params, grads_w + grads_b, first, second):
            m[:] = 0.9 * m + 0.1 * g
            v[:] = 0.999 * v + 0.001 * g**2
            p -= rate * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    return policy


def evaluate(policy: Policy, specs, episodes, rng):
    """Run the policy in each world. Returns the miss of each shove in metres."""
    misses = []
    for spec in specs:
        model = worlds.slide_model(spec)
        for _ in range(episodes):
            target = float(rng.uniform(*TARGET_RANGE))
            probe_speed, probe_distance = probe(model, rng)
            speed = float(policy.act([target, probe_speed, probe_distance])[0])
            misses.append(worlds.stop_distance(model, max(speed, 0.0)) - target)
    return np.array(misses)


def success_rate(misses):
    return float(np.mean(np.abs(misses) <= TOLERANCE))
