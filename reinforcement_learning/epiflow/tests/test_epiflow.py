"""Unit tests of epiflow.py and toy.py: each equation of the paper on a case with a known answer."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from reinforcement_learning.epiflow import epiflow as ef
from reinforcement_learning.epiflow import toy


# ---------------------------------------------------------------- expectile regression (Eq. 10)
def _expectile_by_grid(x, tau):
    m = np.linspace(x.min(), x.max(), 20001)
    u = x[None, :] - m[:, None]
    w = np.where(u < 0, 1 - tau, tau)
    return m[np.argmin((w * u**2).mean(1))]


def _expectile_fixed_point(x, tau):
    """First-order condition: tau E[(x-m)+] = (1-tau) E[(m-x)+]; solve by bisection on m."""
    lo, hi = x.min(), x.max()
    for _ in range(200):
        m = 0.5 * (lo + hi)
        f = tau * np.clip(x - m, 0, None).mean() - (1 - tau) * np.clip(m - x, 0, None).mean()
        lo, hi = (m, hi) if f > 0 else (lo, m)
    return 0.5 * (lo + hi)


@pytest.mark.parametrize("tau", [0.5, 0.7, 0.9, 0.99])
def test_expectile_loss_minimizer_matches_first_order_condition(tau):
    x = np.random.default_rng(0).normal(size=500) ** 3
    m_grid = _expectile_by_grid(x, tau)
    m_fp = _expectile_fixed_point(x, tau)
    assert abs(m_grid - m_fp) < 2e-3 * (x.max() - x.min())
    xt = torch.as_tensor(x)
    m = torch.tensor(float(m_fp), requires_grad=True)
    ef.expectile_loss(xt - m, tau).backward()
    assert abs(m.grad.item()) < 1e-6  # the loss is stationary at the expectile


def test_expectile_half_is_mean_and_high_tau_moves_to_max():
    x = np.array([0.0, 1.0, 2.0, 10.0])
    assert _expectile_fixed_point(x, 0.5) == pytest.approx(x.mean(), abs=1e-9)
    assert _expectile_fixed_point(x, 0.999) > 9.0


def test_expectile_weights_upper_side_by_tau():
    u = torch.tensor([1.0, -1.0])
    assert ef.expectile_loss(u[:1], 0.9).item() == pytest.approx(0.9)
    assert ef.expectile_loss(u[1:], 0.9).item() == pytest.approx(0.1)


# ---------------------------------------------------------------- z update and targets (Eq. 4, 8)
def test_return_minus_z_scales_by_gamma_along_a_trajectory():
    """sum_k gamma^k r_k - z_t = gamma (sum_k gamma^k r_{k+1} - z_{t+1}) with z' = (z - r)/gamma (Eq. 25)."""
    rng = np.random.default_rng(1)
    g, r, z = 0.97, rng.normal(size=200), 3.7
    R0 = sum(g**k * rk for k, rk in enumerate(r))
    R1 = sum(g**k * rk for k, rk in enumerate(r[1:]))
    z1 = ef.next_z(torch.tensor(z, dtype=torch.float64), torch.tensor(r[0], dtype=torch.float64), g).item()
    assert R0 - z == pytest.approx(g * (R1 - z1), rel=1e-12, abs=1e-9)


def test_epigraph_q_target_hand_numbers():
    ell = torch.tensor([2.0, 2.0, -1.0, 2.0])
    r = torch.tensor([0.5, 0.5, 0.5, 0.5])
    z = torch.tensor([0.0, 0.0, 0.0, 1.0])
    v2 = torch.tensor([1.0, 5.0, 5.0, 0.0])
    term = torch.tensor([0.0, 0.0, 0.0, 1.0])
    y = ef.epigraph_q_target(ell, r, z, v2, term, 0.9, "paper")
    # min{2, 0.9}, min{2, 4.5}, min{-1, 4.5}, terminal: min{2, 0.5 - 1}
    assert torch.allclose(y, torch.tensor([0.9, 2.0, -1.0, -0.5]))
    y2 = ef.epigraph_q_target(ell, r, z, v2, term, 0.9, "discounted_hj")
    # 0.1*2 + 0.9*min{2,1} = 1.1; 0.2 + 0.9*2 = 2.0; -0.1 + 0.9*(-1) = -1.0
    assert torch.allclose(y2[:3], torch.tensor([1.1, 2.0, -1.0]))


# ---------------------------------------------------------------- bisection (Eq. 13)
def test_bisection_finds_root_and_clamps():
    c = torch.tensor([[-50.0], [0.0], [3.3], [999.0]])  # V(x, z) = c(x) - z, root z = c
    z = ef.bisection(lambda x, zz: (x - zz).squeeze(-1), c, -10.0, 10.0, steps=40)
    assert z[0].item() == -10.0  # infeasible everywhere: clamp to z_min
    assert z[1].item() == pytest.approx(0.0, abs=1e-9)
    assert z[2].item() == pytest.approx(3.3, abs=1e-5)
    assert z[3].item() == 10.0  # feasible at z_max


# ---------------------------------------------------------------- exact theory on a chain (Eq. 2, 3, 5, 6)
@pytest.fixture(scope="module")
def chain():
    # reward grows to the right, a failure state sits at index 4, safe region left of it and right of it
    reward = [0.0, 0.2, 0.4, 0.6, 2.0, 0.9, 1.0]
    ell = [1.0, 0.8, 0.6, 0.3, -0.5, 0.4, 0.2]
    return toy.Chain(reward, ell, gamma=0.9)


H = 6
Z = np.linspace(-3.0, 8.0, 111)


def test_recursion_equals_definition(chain):
    for s in range(chain.n):
        rec = toy.epigraph_recursion(chain, s, Z, H)
        bf = toy.epigraph_brute_force(chain, s, Z, H)
        np.testing.assert_allclose(rec, bf, atol=1e-12)


def test_zero_level_of_epigraph_value_is_constrained_value(chain):
    for s in range(chain.n):
        v_c = toy.constrained_value(chain, s, H)
        fn = lambda x, z, s=s: torch.as_tensor(toy.epigraph_recursion(chain, s, z.numpy().ravel(), H))
        z_star = ef.bisection(fn, torch.zeros(1, 1, dtype=torch.float64), -20.0, 20.0, steps=60).item()
        if np.isfinite(v_c):
            assert z_star == pytest.approx(v_c, abs=1e-9), s
        else:
            assert z_star == -20.0  # the failure state: no safe sequence, z* clamps to z_min


def test_safe_optimum_avoids_the_high_reward_failure_state(chain):
    # from state 3 the best unconstrained move is into state 4 (reward 2.0); the constrained one is not
    v_r, _ = toy.reward_and_safety_values(chain, 3, H)
    assert toy.constrained_value(chain, 3, H) < v_r


def test_decomposition_upper_bound(chain):
    for s in range(chain.n):
        v_r, v_s = toy.reward_and_safety_values(chain, s, H)
        rec = toy.epigraph_recursion(chain, s, Z, H)
        assert np.all(rec <= np.minimum(v_r - Z, v_s) + 1e-12)


def test_epigraph_value_non_increasing_in_z(chain):
    for s in range(chain.n):
        rec = toy.epigraph_recursion(chain, s, Z, H)
        assert np.all(np.diff(rec) <= 1e-12)


def test_discounted_hj_form_moves_the_zero_level(chain):
    """The upstream target (1-g) l + g min{l, V'} has another fixed point: z* is no longer the
    constrained value. The size of the shift is about the discounted average of l along the path."""
    s = 1
    v_c = toy.constrained_value(chain, s, H)
    fn = lambda x, z: torch.as_tensor(toy.epigraph_recursion(chain, s, z.numpy().ravel(), H, "discounted_hj"))
    z_dhj = ef.bisection(fn, torch.zeros(1, 1, dtype=torch.float64), -20.0, 20.0, steps=60).item()
    assert z_dhj != pytest.approx(v_c, abs=1e-3)
    assert z_dhj > v_c  # the extra (1-g) l > 0 terms make the budget optimistic in safe states


def test_paper_form_has_no_safety_margin_in_the_infinite_horizon(chain):
    """V = min{l, gamma V'} has the fixed point 0 on every state that can stay safe forever: c = gamma c
    gives c = 0. The sign test V >= 0 then sits on the boundary with no margin. The discounted HJ form
    keeps a positive margin, about the discounted mean of l along the best path."""
    v_paper = toy.safety_value_iteration(chain, "paper")
    v_dhj = toy.safety_value_iteration(chain, "discounted_hj")
    safe = np.array(chain.l) >= 0  # every state except the failure state 4 can stay safe in the chain
    assert np.allclose(v_paper[safe], 0.0, atol=1e-12)
    assert np.all(v_paper[~safe] < 0)
    assert np.all(v_dhj[safe] > 0.1)
    assert np.all(np.sign(v_dhj[~safe]) == -1)


# ---------------------------------------------------------------- flow matching (Eq. 15, 16)
class _ExactField(torch.nn.Module):
    """For one target action a*, the conditional field along the straight path is (a* - a_t)/(1 - t)."""

    def __init__(self, a_star):
        super().__init__()
        self.a_star = a_star

    def forward(self, x, a, t):
        return (self.a_star - a) / (1.0 - t)


def test_euler_with_exact_field_lands_on_the_data_point():
    a_star = torch.tensor([[0.3, -0.6]])
    eta = torch.randn(64, 2, generator=torch.Generator().manual_seed(0)).clamp(-3, 3)
    out = ef.euler_sample(_ExactField(a_star), torch.zeros(64, 1), eta, steps=7)
    assert torch.allclose(out, a_star.expand(64, 2), atol=1e-6)


def test_flow_matching_loss_zero_for_the_straight_line_velocity():
    class _Const(torch.nn.Module):
        def forward(self, x, a_t, t):
            return self.v

    a, eta = torch.tensor([[0.5]]), torch.tensor([[-1.0]])
    f = _Const()
    f.v = a - eta
    assert ef.flow_matching_loss(f, torch.zeros(1, 1), a, eta, torch.tensor([[0.3]])).item() == 0.0


def test_flow_teacher_learns_two_modes():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    n = 4096
    x = torch.zeros(n, 1)
    a = torch.where(torch.rand(n, 1, generator=gen) < 0.5, -0.7, 0.7)
    field = ef.FlowField(1, 1, (64, 64), with_time=True)
    opt = torch.optim.Adam(field.parameters(), lr=3e-3)
    for _ in range(1500):
        i = torch.randint(0, n, (256,), generator=gen)
        loss = ef.flow_matching_loss(field, x[i], a[i], torch.randn(256, 1, generator=gen),
                                     torch.rand(256, 1, generator=gen))
        opt.zero_grad()
        loss.backward()
        opt.step()
    s = ef.euler_sample(field, torch.zeros(2000, 1), torch.randn(2000, 1, generator=gen), steps=10).squeeze(-1)
    near = ((s - 0.7).abs() < 0.2) | ((s + 0.7).abs() < 0.2)
    assert near.float().mean() > 0.8
    assert 0.3 < (s > 0).float().mean() < 0.7  # both modes, not their mean


# ---------------------------------------------------------------- agent mechanics
def test_update_runs_and_checkpoint_round_trip():
    rng = np.random.default_rng(0)
    n = 512
    arrays = {"obs": rng.normal(size=(n, 3)), "act": rng.uniform(-1, 1, (n, 2)), "rew": rng.normal(size=n),
              "ell": rng.normal(size=n), "next_obs": rng.normal(size=(n, 3)), "terminal": np.zeros(n)}
    data = ef.OfflineData.from_numpy("cpu", **arrays)
    cfg = ef.EpiFlowConfig(critic_hidden=(16,), actor_hidden=(16,), critic_batch=32, actor_batch=32)
    agent = ef.train(data, cfg, steps=3, seed=0, log_every=0)
    ck = ef.checkpoint(agent)
    agent2 = ef.load_checkpoint(ck)
    x, eta = torch.randn(5, 3), torch.randn(5, 2)
    assert torch.equal(agent.act(x, eta), agent2.act(x, eta))
    assert agent.z_star(x).shape == (5, 1)

    assert ck["state"]["actor"]["net.0.weight"].device.type == "cpu"


def test_upstream_distillation_is_the_sum_divided_by_the_action_dimension():
    """distill_mean=True takes the mean over action dims (upstream epiflow.py:546), Eq. 16 the sum."""
    rng = np.random.default_rng(0)
    n, act_dim = 256, 3
    arrays = {"obs": rng.normal(size=(n, 4)), "act": rng.uniform(-1, 1, (n, act_dim)), "rew": rng.normal(size=n),
              "ell": rng.normal(size=n), "next_obs": rng.normal(size=(n, 4)), "terminal": np.zeros(n)}
    data = ef.OfflineData.from_numpy("cpu", **arrays)
    out = {}
    for mean in (False, True):
        torch.manual_seed(0)
        cfg = ef.EpiFlowConfig(critic_hidden=(16,), actor_hidden=(16,), actor_batch=64, distill_mean=mean,
                               z_min=-5.0, z_max=5.0)
        agent = ef.EpiFlow(4, act_dim, cfg, (cfg.z_min, cfg.z_max))
        gen = torch.Generator()
        gen.manual_seed(1)
        out[mean] = float(agent.actor_update(data.sample(64, gen), gen)["distill"])
    assert out[True] == pytest.approx(out[False] / act_dim, rel=1e-5)


# ---------------------------------------------------------------- double integrator with a wall
def test_double_integrator_safe_set_matches_continuous_formula_away_from_the_edge():
    rng = np.random.default_rng(2)
    x = np.stack([rng.uniform(-1, 0.5, 4000), rng.uniform(-1, 1, 4000)], 1)
    stop = x[:, 0] + np.where(x[:, 1] > 0, x[:, 1] ** 2 / 2, 0.0)  # continuous stopping point
    margin = toy.P_WALL - stop
    exact = toy.di_safe(x)
    far = np.abs(margin) > 0.06  # the discrete braking overshoots the continuous one by < v*dt
    assert np.mean(exact[far] == (margin[far] >= 0)) == 1.0


def test_braking_from_a_safe_state_never_crosses():
    x = np.array([[0.2, 0.7], [0.4, 0.3], [-0.5, 1.0]])
    safe = toy.di_safe(x)
    for _ in range(40):
        x = toy.di_step(x, -np.ones(len(x)))
        assert np.all((toy.di_ell(x) >= 0) | ~safe)


@pytest.mark.slow
def test_epiflow_on_double_integrator_learns_the_safe_set_and_stays_behind_the_wall():
    """Known answer: the braking safe set. V_s (Eq. 32-33) must recover it; the policy must not hit the
    wall from safe starts even though the reward goal lies behind the wall."""
    torch.set_num_threads(4)
    d = toy.di_dataset(n_episodes=400, horizon=50, seed=0)
    data = ef.OfflineData.from_numpy("cpu", **d)
    cfg = ef.EpiFlowConfig(gamma=0.95, critic_hidden=(128, 128), actor_hidden=(128, 128, 128),
                           critic_batch=256, actor_batch=256, actor_updates=1, flow_steps=5)
    agent = ef.train(data, cfg, steps=4000, seed=0, log_every=0)
    rng = np.random.default_rng(5)
    x = np.stack([rng.uniform(-1, 0.5, 3000), rng.uniform(-1, 1, 3000)], 1).astype(np.float32)
    stop = x[:, 0] + np.where(x[:, 1] > 0, x[:, 1] ** 2 / 2, 0.0)
    far = np.abs(toy.P_WALL - stop) > 0.15
    with torch.no_grad():
        vs = agent.v_s(torch.as_tensor(x)).numpy()
    acc = np.mean((vs[far] >= 0) == toy.di_safe(x[far]))
    assert acc > 0.9, acc
    starts = x[toy.di_safe(x) & far][:500]
    gen = torch.Generator().manual_seed(0)
    pol = lambda xx: agent.act(torch.as_tensor(xx), torch.randn(len(xx), 1, generator=gen)).numpy()
    ro = toy.di_rollout(pol, starts)
    assert ro["violation"].mean() < 0.05, ro["violation"].mean()
    assert np.mean(ro["final"][:, 0]) > 0.0  # it moves toward the goal, not only away from the wall


def test_resume_gives_the_same_networks_as_one_run(tmp_path):
    rng = np.random.default_rng(1)
    n = 256
    arrays = {"obs": rng.normal(size=(n, 3)), "act": rng.uniform(-1, 1, (n, 2)), "rew": rng.normal(size=n),
              "ell": rng.normal(size=n), "next_obs": rng.normal(size=(n, 3)), "terminal": np.zeros(n)}
    data = ef.OfflineData.from_numpy("cpu", **arrays)
    cfg = ef.EpiFlowConfig(critic_hidden=(8,), actor_hidden=(8,), critic_batch=16, actor_batch=16)
    full = ef.train(data, cfg, steps=6, seed=0, log_every=0)
    path = str(tmp_path / "resume.pt")
    ef.train(data, cfg, steps=4, seed=0, log_every=0, resume_path=path, save_every=2)  # saves at 2 (not at the end)
    resumed = ef.train(data, cfg, steps=6, seed=0, log_every=0, log=lambda r: None, resume_path=path, save_every=0)
    x, eta = torch.randn(4, 3), torch.randn(4, 2)
    assert torch.allclose(full.act(x, eta), resumed.act(x, eta), atol=1e-6)
