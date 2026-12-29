"""Each loss and target of the three agents against a hand computation on tiny tensors (ours, Apache-2.0).

Stubs with known weights replace the networks. So each expected value follows from the equations of the
assignment PDF (Eqs. 1 to 3, 5 to 8, 13 to 17) in NumPy, independent of the agent code. Two tests use numbers
worked out by hand in the comments. Random numbers of an update (FQL noise and flow times) are replayed with the
same seed. torch.compile is off (conftest.py).
"""

import math

import numpy as np
import pytest
import torch
from torch import nn

import configs
from agents import agents
from agents.fql_agent import FQLAgent
from agents.iql_agent import IQLAgent
from agents.sacbc_agent import SACBCAgent
from infrastructure.distributions import make_multi_normal
from networks.rl_networks import LogParam

# A batch of B = 3 transitions with 2-D states and 2-D actions.
S = np.array([[0.5, -1.0], [1.0, 0.0], [-0.5, 2.0]])
A = np.array([[0.2, -0.4], [0.9, 0.1], [-0.6, 0.5]])
R = np.array([-1.0, 0.0, -1.0])
S2 = np.array([[0.0, 1.0], [1.5, -0.5], [-1.0, 1.0]])
D = np.array([0.0, 1.0, 0.0])
GAMMA, TAU = 0.99, 0.005

# Two linear critics Q_i(s, a) = w_i . [s, a] + b_i, and two target critics with other weights.
W_Q, B_Q = [[0.5, -1.0, 2.0, 0.3], [-0.2, 0.4, 1.0, -1.5]], [0.1, -0.3]
W_T, B_T = [[0.4, -0.8, 1.5, 0.2], [0.1, 0.3, 0.7, -1.0]], [0.0, 0.2]
K, C = np.array([[0.8, -0.3], [0.2, 0.5]]), np.array([0.1, -0.2])  # actor: a = tanh(K s + C)


def tt(x):
    return torch.tensor(np.asarray(x), dtype=torch.float32)


def batch():
    return tt(S), tt(A), tt(R), tt(S2), tt(D)


def q_np(w, b, s, a):
    """Q of each critic for each sample, shape (n, B)."""
    return np.asarray(w) @ np.concatenate([s, a], -1).T + np.asarray(b)[:, None]


def sgd0(params):
    return torch.optim.SGD(params, lr=0.0)  # the weights stay fixed, so one agent serves several checks


class LinearCritic(nn.Module):
    """Q_i(s, a) = w_i . [s, a] + b_i. Output (n, B), like EnsembleCritic."""

    def __init__(self, w, b):
        super().__init__()
        self.w, self.b = nn.Parameter(tt(w)), nn.Parameter(tt(b))

    def forward(self, obs, acs):
        return self.w @ torch.cat([obs, acs], -1).T + self.b[:, None]


class LinearValue(nn.Module):
    def __init__(self, u, u0):
        super().__init__()
        self.u, self.u0 = nn.Parameter(tt(u)), nn.Parameter(tt(u0))

    def forward(self, obs):
        return obs @ self.u + self.u0


class FixedDist:
    """A deterministic action with a known log-probability -||a||^2 / 2, so the SAC+BC terms are exact."""

    def __init__(self, actions):
        self.actions = actions

    def sample(self):
        return self.actions.detach()

    def rsample(self):
        return self.actions

    def log_prob(self, x):
        return -0.5 * (x ** 2).sum(-1)


class TanhLinearPolicy(nn.Module):
    def __init__(self, k, c):
        super().__init__()
        self.k, self.c = nn.Parameter(tt(k)), nn.Parameter(tt(c))

    def forward(self, obs):
        return FixedDist(torch.tanh(obs @ self.k.T + self.c))


class GaussPolicy(nn.Module):
    """N(K s + C, I): the IQL policy class with a fixed standard deviation of 1."""

    def __init__(self, k, c):
        super().__init__()
        self.k, self.c = nn.Parameter(tt(k)), nn.Parameter(tt(c))

    def forward(self, obs):
        return make_multi_normal(obs @ self.k.T + self.c, 1.0)


class LinearMap(nn.Module):
    """out = P [obs, x, (t)] + p0, with the call signature of VectorFieldPolicy: (obs, acs, times=None)."""

    def __init__(self, p, p0):
        super().__init__()
        self.p, self.p0 = nn.Parameter(tt(p)), nn.Parameter(tt(p0))

    def forward(self, obs, acs, times=None):
        parts = [obs, acs] if times is None else [obs, acs, times]
        return torch.cat(parts, -1) @ self.p.T + self.p0


class StraightField(nn.Module):
    """v(s, x, t) = (a*(s) - x) / (1 - t): the exact flow when the data holds one action a*(s) = tanh(G s)."""

    def __init__(self, g):
        super().__init__()
        self.g = nn.Parameter(tt(g))

    def forward(self, obs, acs, times):
        return (torch.tanh(obs @ self.g.T) - acs) / (1.0 - times)


def sacbc_agent(alpha=3.0):
    agent = SACBCAgent(
        (2,), 2,
        make_actor=lambda o, a: TanhLinearPolicy(K, C), make_actor_optimizer=sgd0,
        make_critic=lambda o, a: LinearCritic(W_Q, B_Q), make_critic_optimizer=sgd0,
        make_beta=LogParam, make_beta_optimizer=sgd0,
        discount=GAMMA, target_update_rate=TAU, alpha=alpha,
    )
    agent.target_critic.load_state_dict(LinearCritic(W_T, B_T).state_dict())
    return agent


U, U0 = np.array([0.2, 0.5]), np.array(-0.8)  # IQL value: V(s) = U . s + U0
K2, C2 = np.array([[0.3, 0.1], [-0.2, 0.4]]), np.array([0.0, 0.1])


def iql_agent(alpha=10.0, expectile=0.9):
    agent = IQLAgent(
        (2,), 2,
        make_actor=lambda o, a: GaussPolicy(K2, C2), make_actor_optimizer=sgd0,
        make_critic=lambda o, a: LinearCritic(W_Q, B_Q), make_critic_optimizer=sgd0,
        make_value=lambda o: LinearValue(U, U0), make_value_optimizer=sgd0,
        discount=GAMMA, target_update_rate=TAU, alpha=alpha, expectile=expectile,
    )
    agent.target_critic.load_state_dict(LinearCritic(W_T, B_T).state_dict())
    return agent


P1, P10 = np.array([[1.2, -0.8, 1.5, 0.3], [0.4, 1.1, -0.6, 1.4]]), np.array([0.3, -0.2])  # one-step: P [s, z]
G = np.array([[0.7, -0.4], [0.3, 0.9]])


def fql_agent(alpha=10.0, bc_actor=None):
    agent = FQLAgent(
        (2,), 2,
        make_bc_actor=lambda o, a: bc_actor if bc_actor is not None else StraightField(G),
        make_bc_actor_optimizer=sgd0,
        make_onestep_actor=lambda o, a: LinearMap(P1, P10), make_onestep_actor_optimizer=sgd0,
        make_critic=lambda o, a: LinearCritic(W_Q, B_Q), make_critic_optimizer=sgd0,
        discount=GAMMA, target_update_rate=TAU, flow_steps=10, alpha=alpha,
    )
    agent.target_critic.load_state_dict(LinearCritic(W_T, B_T).state_dict())
    return agent


def onestep_np(s, z):
    return np.concatenate([s, z], -1) @ P1.T + P10


# SAC+BC ---------------------------------------------------------------------------------------------------------
def test_bellman_target_by_hand():
    # Constant critics: every target critic says (-50, -52), every critic says (-50, -52).
    # y = r + 0.99 (1 - d) (-51): rows 1 and 3 give -1 - 50.49 = -51.49; row 2 is terminal, y = 0.
    # Critic 1: errors (1.49, -50, 1.49), mean square (2.2201 + 2500 + 2.2201) / 3 = 834.8134.
    # Critic 2: errors (-0.51, -52, -0.51), mean square (0.2601 + 2704 + 0.2601) / 3 = 901.5067333.
    # Eq. 1 adds the two critics: 1736.3201333.
    agent = sacbc_agent()
    const = LinearCritic(np.zeros((2, 4)), [-50.0, -52.0]).state_dict()
    agent.critic.load_state_dict(const)
    agent.target_critic.load_state_dict(const)
    m = agent.update_q(*batch())
    assert m["q_loss"].item() == pytest.approx(1736.3201333, rel=1e-6)
    assert m["q_mean"].item() == pytest.approx(-51.0)


def test_sacbc_critic_loss():
    m = sacbc_agent().update_q(*batch())
    a2 = np.tanh(S2 @ K.T + C)                                     # a' from the actor, no gradient
    y = R + GAMMA * (1 - D) * q_np(W_T, B_T, S2, a2).mean(0)       # Eq. 2: mean of the two target critics
    q = q_np(W_Q, B_Q, S, A)
    expected = sum(np.mean((q[i] - y) ** 2) for i in range(2))     # Eq. 1: sum over the critics
    assert m["q_loss"].item() == pytest.approx(expected, rel=1e-5)
    assert m["q_max"].item() == pytest.approx(q.max(), rel=1e-5)


def test_sacbc_actor_loss_terms():
    alpha = 3.0
    m = sacbc_agent(alpha).update_actor(tt(S), tt(A))
    a_pi = np.tanh(S @ K.T + C)
    q_term = -q_np(W_Q, B_Q, S, a_pi).mean(0).mean()               # -(1/2) sum_i Q_i(s, a_pi)
    mse = ((a_pi - A) ** 2).mean(-1)                                # (1/|A|) ||a - a_pi||^2
    entropy = (1.0 * -0.5 * (a_pi ** 2).sum(-1)).mean()             # beta starts at 1 (LogParam)
    assert m["q_loss"].item() == pytest.approx(q_term, rel=1e-5)
    assert m["bc_loss"].item() == pytest.approx(alpha * mse.mean(), rel=1e-5)
    assert m["mse"].item() == pytest.approx(mse.mean(), rel=1e-5)
    assert m["entropy_loss"].item() == pytest.approx(entropy, rel=1e-5)
    assert m["total_loss"].item() == pytest.approx(q_term + alpha * mse.mean() + entropy, rel=1e-5)


def test_sacbc_actor_gradient_reaches_the_actor_through_q():
    agent = sacbc_agent(alpha=0.0)
    agent.update_actor(tt(S), tt(A))
    # With alpha = 0 the actor gradient comes from -Q and the entropy term; a finite difference checks it.
    def loss(c):
        a = np.tanh(S @ K.T + c)
        return -q_np(W_Q, B_Q, S, a).mean(0).mean() + (-0.5 * (a ** 2).sum(-1)).mean()
    h = 1e-4
    fd = [(loss(C + h * e) - loss(C - h * e)) / (2 * h) for e in np.eye(2)]
    assert agent.actor.c.grad.numpy() == pytest.approx(np.array(fd), rel=1e-3, abs=1e-5)


# IQL ------------------------------------------------------------------------------------------------------------
def test_expectile_loss_by_hand():
    # adv = Q - V = (2, -1, 0.5), tau = 0.9: weights (0.9, 0.1, 0.9), losses (3.6, 0.1, 0.225), mean 1.3083333.
    loss = IQLAgent.iql_expectile_loss(tt([2.0, -1.0, 0.5]), 0.9)
    assert loss.item() == pytest.approx(3.925 / 3, rel=1e-6)


@pytest.mark.parametrize("tau", [0.5, 0.7, 0.9, 0.99])
def test_expectile_loss_minimizer_is_the_tau_expectile(tau):
    y = np.array([0.0, 1.0, 2.0, 3.0, 10.0])
    # The tau-expectile m solves tau * sum_{y > m} (y - m) = (1 - tau) * sum_{y < m} (m - y). Bisection:
    lo, hi = y.min(), y.max()
    for _ in range(200):
        m = 0.5 * (lo + hi)
        g = tau * np.clip(y - m, 0, None).sum() - (1 - tau) * np.clip(m - y, 0, None).sum()
        lo, hi = (m, hi) if g > 0 else (lo, m)
    loss = lambda v: IQLAgent.iql_expectile_loss(tt(y) - v, tau).item()  # noqa: E731
    assert loss(m) < loss(m - 0.01) and loss(m) < loss(m + 0.01)
    if tau == 0.5:
        assert m == pytest.approx(y.mean())                       # tau = 0.5 gives the mean (the SARSA value)
    assert m >= y.mean() - 1e-9                                    # tau > 0.5 moves V up, toward the max


def test_iql_value_loss():
    m = iql_agent().update_v(tt(S), tt(A))
    q = q_np(W_T, B_T, S, A).min(0)                                 # Eq. 6: min of the target critics
    v = S @ U + U0
    adv = q - v
    w = np.where(adv > 0, 0.9, 0.1)
    assert m["v_loss"].item() == pytest.approx(np.mean(w * adv ** 2), rel=1e-5)
    assert set(np.sign(adv)) == {-1.0, 1.0}                         # both branches of the weight are used


def test_iql_critic_loss():
    m = iql_agent().update_q(*batch())
    y = R + GAMMA * (1 - D) * (S2 @ U + U0)                         # Eq. 5: V(s') replaces max_a' Q(s', a')
    q = q_np(W_Q, B_Q, S, A)
    assert m["q_loss"].item() == pytest.approx(sum(np.mean((q[i] - y) ** 2) for i in range(2)), rel=1e-5)


def test_iql_awr_weights_and_actor_loss():
    alpha = 4.0  # advantages (1.2, 0.85, -3.3): weights min(exp(4.8), 100) = 100, exp(3.4) = 29.96, exp(-13.2)
    m = iql_agent(alpha=alpha).update_actor(tt(S), tt(A))
    adv = q_np(W_Q, B_Q, S, A).min(0) - (S @ U + U0)                # Eq. 8
    w = np.minimum(np.exp(alpha * adv), 100.0)                       # Eq. 7, M = 100
    mu = S @ K2.T + C2
    logp = -0.5 * ((A - mu) ** 2).sum(-1) - math.log(2 * math.pi)    # N(mu, I) in 2-D
    assert m["actor_loss"].item() == pytest.approx(-(w * logp).mean(), rel=1e-5)
    assert (np.exp(alpha * adv) > 100).any() and (np.exp(alpha * adv) < 100).any()  # the clip acts on one row
    assert m["mse"].item() == pytest.approx(((mu - A) ** 2).mean(), rel=1e-5)


def test_iql_alpha_zero_is_behavior_cloning():
    m = iql_agent(alpha=0.0).update_actor(tt(S), tt(A))
    mu = S @ K2.T + C2
    logp = -0.5 * ((A - mu) ** 2).sum(-1) - math.log(2 * math.pi)
    assert m["actor_loss"].item() == pytest.approx(-logp.mean(), rel=1e-5)  # all weights exp(0) = 1


# FQL ------------------------------------------------------------------------------------------------------------
def test_euler_flow_reaches_the_single_data_action():
    # The straight field (a* - x) / (1 - t) moves x to a* in the last step for any start noise z.
    agent = fql_agent()
    z = torch.randn(3, 2, generator=torch.Generator().manual_seed(3)) * 3
    out = agent.get_bc_action(tt(S), z).detach().numpy()
    assert out == pytest.approx(np.tanh(S @ G.T), abs=1e-5)


def test_euler_flow_with_a_constant_field_and_the_clip():
    agent = fql_agent(bc_actor=LinearMap(np.zeros((2, 5)), [0.05, -0.08]))  # v = (0.05, -0.08) everywhere
    z = tt([[0.1, 0.2], [0.98, -0.95], [-2.0, 1.5]])
    out = agent.get_bc_action(tt(S), z).detach().numpy()
    assert out == pytest.approx(np.clip(z.numpy() + [0.05, -0.08], -1, 1), abs=1e-6)  # 10 steps of size 1/10


def test_fql_flow_matching_loss():
    field = LinearMap([[0.2, -0.1, 0.5, 0.3, -0.7], [0.4, 0.2, -0.3, 0.6, 0.9]], [0.05, -0.1])
    gen_seed = 11
    torch.manual_seed(gen_seed)
    z, t = torch.randn(3, 2).numpy(), torch.rand(3, 1).numpy()      # the draws of update_bc_actor, in order
    torch.manual_seed(gen_seed)
    m = fql_agent(bc_actor=field).update_bc_actor(tt(S), tt(A))
    x_t = (1 - t) * z + t * A                                       # Eq. 14
    v = np.concatenate([S, x_t, t], -1) @ field.p.detach().numpy().T + field.p0.detach().numpy()
    expected = (((v - (A - z)) ** 2).mean(-1)).mean()              # Eq. 13
    assert m["loss"].item() == pytest.approx(expected, rel=1e-5)


def test_fql_critic_loss_uses_the_clipped_onestep_action():
    torch.manual_seed(5)
    z = torch.randn(3, 2).numpy()
    torch.manual_seed(5)
    m = fql_agent().update_q(*batch())
    raw = onestep_np(S2, z)
    a2 = np.clip(raw, -1, 1)
    assert (np.abs(raw) > 1).any()                                  # the clip changes at least one action
    y = R + GAMMA * (1 - D) * q_np(W_T, B_T, S2, a2).mean(0)        # Eq. 16: one-step policy, mean of 2 targets
    q = q_np(W_Q, B_Q, S, A)
    assert m["q_loss"].item() == pytest.approx(sum(np.mean((q[i] - y) ** 2) for i in range(2)), rel=1e-5)


def test_fql_onestep_distillation_and_q_terms():
    alpha = 10.0
    torch.manual_seed(9)
    z = torch.randn(3, 2).numpy()
    torch.manual_seed(9)
    m = fql_agent(alpha=alpha).update_onestep_actor(tt(S), tt(A))
    a_w = onestep_np(S, z)                                          # not clipped in the distillation term
    target = np.clip(np.tanh(S @ G.T), -1, 1)                       # pi_v(s, z) of the straight field
    distill = alpha * (((a_w - target) ** 2).mean(-1)).mean()       # Eq. 17, second term
    clipped = np.clip(a_w, -1, 1)
    q_term = -q_np(W_Q, B_Q, S, clipped).mean(0).mean()             # Eq. 17, first term, on clipped actions
    assert (np.abs(a_w) > 1).any()
    assert m["distill_loss"].item() == pytest.approx(distill, rel=1e-5)
    assert m["distill_loss"].item() != pytest.approx(alpha * (((clipped - target) ** 2).mean(-1)).mean(), rel=1e-3)
    assert m["q_loss"].item() == pytest.approx(q_term, rel=1e-5)
    assert m["total_loss"].item() == pytest.approx(distill + q_term, rel=1e-5)
    assert m["mse"].item() == pytest.approx(((clipped - A) ** 2).mean(), rel=1e-5)


def test_fql_flow_target_gets_no_gradient():
    agent = fql_agent(bc_actor=LinearMap(np.full((2, 5), 0.1), [0.0, 0.0]))
    agent.update_onestep_actor(tt(S), tt(A))
    assert agent.bc_actor.p.grad is None                            # the distillation target is fixed
    assert agent.onestep_actor.p.grad is not None


# All agents -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("make", [sacbc_agent, iql_agent, fql_agent])
def test_polyak_update(make):
    agent = make()
    before = {k: v.clone() for k, v in agent.target_critic.state_dict().items()}
    online = agent.critic.state_dict()
    agent.update_target_critic()
    for k, v in agent.target_critic.state_dict().items():
        assert v.numpy() == pytest.approx(((1 - TAU) * before[k] + TAU * online[k]).numpy(), rel=1e-6)


def test_evaluation_actions():
    obs = np.array([0.5, -1.0], dtype=np.float32)
    fql = fql_agent()
    a1, a2 = fql.get_action(obs), fql.get_action(obs)
    assert a1.shape == (2,) and np.all(np.abs(a1) <= 1) and not np.allclose(a1, a2)  # sampled: new noise each call
    iql = iql_agent()
    assert iql.get_action(obs) == pytest.approx(np.clip(obs @ K2.T + C2, -1, 1), abs=1e-6)  # the mean, clipped


@pytest.mark.parametrize("name", ["sacbc", "iql", "fql"])
def test_full_update_with_the_course_networks(name):
    # The networks of the course configs (4 x 256 MLPs), 3 updates on a random batch: all metrics are finite.
    torch.manual_seed(0)
    cfg = configs.configs[name]("cube-single-play-singletask-task1-v0")
    agent = agents[name]((28,), 5, **cfg["agent_kwargs"])
    rng = np.random.default_rng(0)
    for step in range(3):
        b = [tt(rng.normal(size=(8, 28))), tt(rng.uniform(-1, 1, size=(8, 5))), tt(-rng.integers(0, 2, 8)),
             tt(rng.normal(size=(8, 28))), tt(rng.integers(0, 2, 8))]
        metrics = agent.update(*b, step=step)
    assert metrics and all(np.isfinite(v) for v in metrics.values())
