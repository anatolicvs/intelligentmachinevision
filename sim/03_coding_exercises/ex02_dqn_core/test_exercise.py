"""
Tests for Exercise 2: DQN core building blocks.

Run as a script:
    python test_exercise.py                  # tests solution.py
    SIM_IMPL=exercise python test_exercise.py  # tests your exercise.py attempt

Also runnable under pytest:
    pytest test_exercise.py
    SIM_IMPL=exercise pytest test_exercise.py

By default this imports the reference implementation from `solution`. Set the
environment variable SIM_IMPL=exercise before running to instead import the
candidate-facing `exercise` module (useful to confirm the stub genuinely
raises NotImplementedError, or to test your own completed attempt).
"""

from __future__ import annotations

import importlib
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# Module under test
# --------------------------------------------------------------------------- #
IMPL_NAME = os.environ.get("SIM_IMPL", "solution")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
impl = importlib.import_module(IMPL_NAME)

ReplayBuffer = impl.ReplayBuffer
QNet = impl.QNet
take_action = impl.take_action
compute_td_target = impl.compute_td_target
compute_double_dqn_target = impl.compute_double_dqn_target

DEVICE = torch.device("cpu")


# --------------------------------------------------------------------------- #
# Toy MDP: 1-D line world, not part of the graded API.
#
#   positions:  0 - 1 - 2 - 3 - 4     (n_positions = 5)
#               ^start          ^goal
#
# Action 0 = step left (clipped at 0), action 1 = step right (clipped at
# n_positions - 1). Reward is -1 per step, 0 on reaching the goal (terminal).
# The optimal policy always goes right: from position 0 that is 4 steps,
# rewards (-1, -1, -1, 0), optimal return -3.
# --------------------------------------------------------------------------- #
class LineWorld:
    def __init__(self, n_positions: int = 5, max_steps: int = 20) -> None:
        self.n_positions = n_positions
        self.max_steps = max_steps
        self.goal = n_positions - 1
        self.pos = 0
        self.t = 0

    def reset(self) -> np.ndarray:
        self.pos = 0
        self.t = 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        return np.array([self.pos / (self.n_positions - 1)], dtype=np.float32)

    def step(self, action: int):
        if action == 1:
            self.pos = min(self.pos + 1, self.n_positions - 1)
        else:
            self.pos = max(self.pos - 1, 0)
        self.t += 1
        done = self.pos == self.goal
        reward = 0.0 if done else -1.0
        truncated = self.t >= self.max_steps
        return self._obs(), reward, done, truncated


def greedy_return(q_net: QNet, env: LineWorld, device: torch.device) -> float:
    state = env.reset()
    total = 0.0
    done = False
    truncated = False
    while not done and not truncated:
        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            action = int(q_net(state_t).argmax(dim=1).item())
        state, reward, done, truncated = env.step(action)
        total += reward
    return total


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_replay_buffer_fifo_and_shapes():
    buffer = ReplayBuffer(capacity=5)
    state_dim = 3
    for i in range(7):
        state = np.full(state_dim, float(i), dtype=np.float32)
        next_state = np.full(state_dim, float(i + 1), dtype=np.float32)
        buffer.add(state, i % 2, float(i), next_state, done=(i == 6))

    # FIFO eviction: capacity 5, added 7 -> only transitions 2..6 remain
    assert buffer.size() == 5
    stored_first_state_values = sorted(t[0][0] for t in buffer.buffer)
    assert stored_first_state_values == [2.0, 3.0, 4.0, 5.0, 6.0]

    batch_size = 4
    states, actions, rewards, next_states, dones = buffer.sample(batch_size)
    assert isinstance(states, np.ndarray)
    assert states.shape == (batch_size, state_dim)
    assert states.dtype == np.float32
    assert isinstance(next_states, np.ndarray)
    assert next_states.shape == (batch_size, state_dim)
    assert next_states.dtype == np.float32
    assert len(actions) == batch_size
    assert len(rewards) == batch_size
    assert len(dones) == batch_size


def test_qnet_forward_shape_and_relu_nonlinearity():
    torch.manual_seed(0)
    state_dim, hidden_dim, action_dim = 4, 16, 3
    q_net = QNet(state_dim, hidden_dim, action_dim)
    x = torch.randn(8, state_dim)
    out = q_net(x)
    assert out.shape == (8, action_dim)
    assert out.dtype == torch.float32
    # Sanity: the network is not a no-op / constant function.
    assert not torch.allclose(out, torch.zeros_like(out))
    assert out.std().item() > 1e-6


def test_take_action_epsilon_zero_is_greedy():
    torch.manual_seed(1)
    state_dim, hidden_dim, action_dim = 2, 8, 4
    q_net = QNet(state_dim, hidden_dim, action_dim)
    state = np.array([0.3, -0.7], dtype=np.float32)

    with torch.no_grad():
        expected = int(
            q_net(torch.tensor(state).unsqueeze(0)).argmax(dim=1).item()
        )

    np.random.seed(42)
    for _ in range(50):
        action = take_action(q_net, state, epsilon=0.0, action_dim=action_dim, device=DEVICE)
        assert action == expected


def test_take_action_epsilon_one_is_uniform():
    torch.manual_seed(2)
    state_dim, hidden_dim, action_dim = 2, 8, 4
    q_net = QNet(state_dim, hidden_dim, action_dim)
    state = np.array([1.0, 1.0], dtype=np.float32)

    np.random.seed(7)
    n_trials = 4000
    counts = np.zeros(action_dim)
    for _ in range(n_trials):
        action = take_action(q_net, state, epsilon=1.0, action_dim=action_dim, device=DEVICE)
        counts[action] += 1

    expected = n_trials / action_dim
    # Loose statistical bound: each action within 25% of the uniform share.
    for c in counts:
        assert abs(c - expected) < 0.25 * expected, f"counts={counts}"


def test_td_target_hand_computed():
    q_net = QNet(state_dim=1, hidden_dim=1, action_dim=2)
    with torch.no_grad():
        q_net.fc1.weight.copy_(torch.tensor([[2.0]]))
        q_net.fc1.bias.copy_(torch.tensor([0.0]))
        q_net.fc2.weight.copy_(torch.tensor([[1.0], [3.0]]))
        q_net.fc2.bias.copy_(torch.tensor([0.0, 1.0]))

    # x=1.0  -> h=relu(2)=2 -> q=[1*2+0, 3*2+1]=[2, 7]        -> max=7
    # x=-1.0 -> h=relu(-2)=0 -> q=[1*0+0, 3*0+1]=[0, 1]        -> max=1
    next_states = np.array([[1.0], [-1.0]], dtype=np.float32)
    rewards = np.array([1.0, 2.0], dtype=np.float32)
    dones = np.array([0.0, 1.0], dtype=np.float32)
    gamma = 0.9

    target = compute_td_target(q_net, rewards, next_states, dones, gamma, DEVICE)
    expected = np.array([[1.0 + 0.9 * 1.0 * 7.0], [2.0 + 0.9 * 0.0 * 1.0]], dtype=np.float32)

    assert target.shape == (2, 1)
    assert torch.allclose(target, torch.tensor(expected), atol=1e-5)
    # No gradient should flow through the target.
    assert not target.requires_grad


def test_double_dqn_target_uses_online_argmax_target_eval():
    online_net = QNet(state_dim=1, hidden_dim=1, action_dim=2)
    with torch.no_grad():
        online_net.fc1.weight.copy_(torch.tensor([[1.0]]))
        online_net.fc1.bias.copy_(torch.tensor([0.0]))
        online_net.fc2.weight.copy_(torch.tensor([[5.0], [1.0]]))
        online_net.fc2.bias.copy_(torch.tensor([0.0, 0.0]))
    # x=1.0 -> h=relu(1)=1 -> q=[5*1, 1*1]=[5, 1] -> argmax = action 0

    target_net = QNet(state_dim=1, hidden_dim=1, action_dim=2)
    with torch.no_grad():
        target_net.fc1.weight.copy_(torch.tensor([[2.0]]))
        target_net.fc1.bias.copy_(torch.tensor([0.0]))
        target_net.fc2.weight.copy_(torch.tensor([[1.0], [3.0]]))
        target_net.fc2.bias.copy_(torch.tensor([0.0, 1.0]))
    # x=1.0 -> h=relu(2)=2 -> q=[1*2+0, 3*2+1]=[2, 7] -> argmax would be
    # action 1 if evaluated alone, but Double DQN must evaluate the action
    # chosen by the ONLINE net (action 0), i.e. use q_target[0] = 2, not the
    # target net's own max (7).

    next_states = np.array([[1.0]], dtype=np.float32)
    rewards = np.array([1.0], dtype=np.float32)
    dones = np.array([0.0], dtype=np.float32)
    gamma = 0.9

    double_target = compute_double_dqn_target(
        online_net, target_net, rewards, next_states, dones, gamma, DEVICE
    )
    vanilla_target = compute_td_target(target_net, rewards, next_states, dones, gamma, DEVICE)

    expected_double = 1.0 + 0.9 * 2.0   # uses target_net's Q for action 0 (online's argmax)
    expected_vanilla = 1.0 + 0.9 * 7.0  # uses target_net's own max (action 1)

    assert double_target.shape == (1, 1)
    assert torch.allclose(double_target, torch.tensor([[expected_double]]), atol=1e-5)
    assert torch.allclose(vanilla_target, torch.tensor([[expected_vanilla]]), atol=1e-5)
    assert double_target.item() < vanilla_target.item()


def test_double_dqn_leq_vanilla_in_expectation():
    """
    Overestimation demo: with two independently-initialized (i.e. noisy,
    uncorrelated) networks, letting the online net's argmax choose the
    action to evaluate on the target net removes the positive bias of a
    plain max over noisy Q-values. Averaged over many independent trials,
    the Double DQN target must be <= the vanilla DQN target.
    """
    state_dim, hidden_dim, action_dim = 3, 16, 8
    n_trials = 300
    vanilla_values = []
    double_values = []

    for i in range(n_trials):
        torch.manual_seed(1000 + i)
        online_net = QNet(state_dim, hidden_dim, action_dim)
        torch.manual_seed(5000 + i)
        target_net = QNet(state_dim, hidden_dim, action_dim)

        rng = np.random.default_rng(i)
        state = rng.normal(size=(1, state_dim)).astype(np.float32)
        rewards = np.array([0.0], dtype=np.float32)
        dones = np.array([0.0], dtype=np.float32)
        gamma = 1.0

        vanilla = compute_td_target(target_net, rewards, state, dones, gamma, DEVICE)
        double = compute_double_dqn_target(
            online_net, target_net, rewards, state, dones, gamma, DEVICE
        )
        vanilla_values.append(vanilla.item())
        double_values.append(double.item())

    mean_vanilla = float(np.mean(vanilla_values))
    mean_double = float(np.mean(double_values))
    assert mean_double < mean_vanilla, (
        f"expected Double DQN target to be less biased upward: "
        f"mean_double={mean_double:.4f}, mean_vanilla={mean_vanilla:.4f}"
    )


def test_training_improves_greedy_return():
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)

    env = LineWorld(n_positions=5, max_steps=20)
    state_dim, hidden_dim, action_dim = 1, 32, 2
    gamma = 0.95

    q_net = QNet(state_dim, hidden_dim, action_dim).to(DEVICE)
    target_net = QNet(state_dim, hidden_dim, action_dim).to(DEVICE)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=1e-2)

    buffer = ReplayBuffer(capacity=2000)
    initial_return = greedy_return(q_net, env, DEVICE)

    epsilon = 0.5
    state = env.reset()
    for _ in range(500):
        action = take_action(q_net, state, epsilon, action_dim, DEVICE)
        next_state, reward, done, truncated = env.step(action)
        buffer.add(state, action, reward, next_state, float(done))
        state = next_state if not (done or truncated) else env.reset()

    batch_size = 32
    target_update = 10
    for step in range(300):
        action = take_action(q_net, state, epsilon, action_dim, DEVICE)
        next_state, reward, done, truncated = env.step(action)
        buffer.add(state, action, reward, next_state, float(done))
        state = next_state if not (done or truncated) else env.reset()

        states, actions, rewards, next_states, dones = buffer.sample(batch_size)
        states_t = torch.tensor(states, dtype=torch.float32).to(DEVICE)
        actions_t = torch.tensor(actions, dtype=torch.long).view(-1, 1).to(DEVICE)

        q_values = q_net(states_t).gather(1, actions_t)
        td_target = compute_td_target(
            target_net,
            np.array(rewards, dtype=np.float32),
            next_states,
            np.array(dones, dtype=np.float32),
            gamma,
            DEVICE,
        )
        loss = F.mse_loss(q_values, td_target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % target_update == 0:
            target_net.load_state_dict(q_net.state_dict())

    final_return = greedy_return(q_net, env, DEVICE)

    # Optimal greedy return from position 0 to the goal is -3 (4 steps:
    # -1, -1, -1, 0). Worst case (never reaching the goal within max_steps)
    # is -20. After 300 updates the greedy policy should be close to optimal
    # and clearly better than an untrained / random-walk baseline.
    assert final_return >= -5.0, f"final greedy return not near-optimal: {final_return}"
    assert final_return > initial_return or initial_return <= -5.0, (
        f"training did not improve on an already-poor initial policy: "
        f"initial={initial_return}, final={final_return}"
    )


# --------------------------------------------------------------------------- #
# __main__ test runner: discover and run every test_* function, print
# PASS/FAIL per test, exit non-zero on any failure. Also runnable via pytest.
# --------------------------------------------------------------------------- #
def _discover_tests():
    module = sys.modules[__name__]
    return [
        (name, obj)
        for name, obj in sorted(vars(module).items())
        if name.startswith("test_") and callable(obj)
    ]


if __name__ == "__main__":
    tests = _discover_tests()
    n_pass = 0
    n_fail = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - report every failure
            n_fail += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            n_pass += 1
            print(f"PASS {name}")

    print(f"\n{n_pass} passed, {n_fail} failed (impl={IMPL_NAME})")
    sys.exit(0 if n_fail == 0 else 1)
