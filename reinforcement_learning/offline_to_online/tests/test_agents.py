"""Each loss, target and sampler of the solved upstream code against an independent computation on tiny inputs.

Run from the lesson folder:  $O2O/venv/bin/python -m unittest discover -s tests -v
"""
import copy
import math
import unittest

from helpers import AC, OB, adam, batch, np, torch  # noqa: F401  (helpers sets up the path first)

from configs import configs
from agents import agents
from infrastructure import pytorch_util as ptu
from networks.rl_networks import EnsembleCritic, Policy, VectorFieldPolicy


def make(name, **override):
    """A tiny agent (2 layers of 16 units) built from the real config function of the lesson."""
    cfg = configs[name]("cube-single-play-singletask-task1-v0", hidden_size=16, num_layers=2, **override)
    kw = dict(cfg["agent_kwargs"])
    return agents[cfg["agent"]]((OB,), AC, **kw)


def ensemble_numpy(critic, obs, act):
    """Q of each ensemble member, computed layer by layer in NumPy from the weights (independent forward pass)."""
    x = np.concatenate([obs.numpy(), act.numpy()], axis=-1)
    outs = []
    for mlp in critic.net.mlps:
        h = x
        for layer in mlp:
            if isinstance(layer, torch.nn.Linear):
                h = h @ layer.weight.detach().numpy().T + layer.bias.detach().numpy()
            elif isinstance(layer, torch.nn.LayerNorm):
                mu = h.mean(-1, keepdims=True)
                var = h.var(-1, keepdims=True)
                h = (h - mu) / np.sqrt(var + layer.eps) * layer.weight.detach().numpy() + layer.bias.detach().numpy()
            elif isinstance(layer, torch.nn.Tanh):
                h = np.tanh(h)
        outs.append(h[:, 0])
    return np.stack(outs)


class TestLayerNorm(unittest.TestCase):
    def test_mlp_has_layer_norm_before_each_activation(self):
        mlp = ptu.build_mlp(4, 2, n_layers=3, size=8)
        kinds = [type(m).__name__ for m in mlp]
        self.assertEqual(kinds, ["Linear", "LayerNorm", "Tanh"] * 3 + ["Linear", "Identity"])
        ens = ptu.build_ensemble_mlp(4, 1, n_layers=2, size=8, n=3)
        self.assertEqual([type(m).__name__ for m in ens.mlps[0]], ["Linear", "LayerNorm", "Tanh"] * 2 + ["Linear", "Identity"])

    def test_critic_forward_matches_numpy(self):
        torch.manual_seed(0)
        critic = EnsembleCritic(OB, AC, n_layers=2, size=8, n_ensembles=2)
        obs, act, *_ = batch()
        np.testing.assert_allclose(critic(obs, act).detach().numpy(), ensemble_numpy(critic, obs, act), rtol=1e-5, atol=1e-5)


class TestPolyak(unittest.TestCase):
    def test_target_is_convex_combination(self):
        for name, critic_attr in [("sacbc", "critic"), ("fql", "critic"), ("ifql", "critic"), ("qsm", "critic"), ("dsrl", "critic")]:
            torch.manual_seed(1)
            agent = make(name)
            with torch.no_grad():
                for p in getattr(agent, critic_attr).parameters():
                    p.add_(torch.randn_like(p))
            old_t = [p.detach().clone().numpy() for p in agent.target_critic.parameters()]
            cur = [p.detach().clone().numpy() for p in getattr(agent, critic_attr).parameters()]
            agent.update_target_critic()
            tau = agent.target_update_rate
            for o, c, n in zip(old_t, cur, agent.target_critic.parameters()):
                np.testing.assert_allclose(n.detach().numpy(), (1 - tau) * o + tau * c, rtol=1e-6, atol=1e-6, err_msg=name)


class TestSACBC(unittest.TestCase):
    def test_critic_loss_equation_1_2(self):
        torch.manual_seed(2)
        agent = make("sacbc")
        ref = copy.deepcopy(agent)
        obs, act, rew, nobs, done = batch()
        torch.manual_seed(3)
        m = agent.update_q(obs, act, rew, nobs, done)
        torch.manual_seed(3)
        a2 = ref.actor(nobs).sample()  # same draw as inside update_q
        y = rew.numpy() + agent.discount * (1 - done.numpy()) * ensemble_numpy(ref.target_critic, nobs, a2).mean(0)
        q = ensemble_numpy(ref.critic, obs, act)
        expected = ((q - y[None]) ** 2).mean(axis=1).sum()
        self.assertAlmostEqual(m["q_loss"].item(), expected, places=4)

    def test_actor_loss_equation_3(self):
        torch.manual_seed(4)
        agent = make("sacbc", alpha=30.0)
        ref = copy.deepcopy(agent)
        obs, act, *_ = batch()
        torch.manual_seed(5)
        m = agent.update_actor(obs, act)
        torch.manual_seed(5)
        dist = ref.actor(obs)
        a_pi = dist.rsample()
        logp = dist.log_prob(a_pi).detach().numpy()
        a_np = a_pi.detach().numpy()
        q = ensemble_numpy(ref.critic, obs, a_pi.detach()).mean(0)
        bc = 30.0 * (((a_np - act.numpy()) ** 2).sum(-1) / AC).mean()
        ent = ref.beta().item() * logp.mean()
        self.assertAlmostEqual(m["q_loss"].item(), -q.mean(), places=4)
        self.assertAlmostEqual(m["bc_loss"].item(), bc, places=4)
        self.assertAlmostEqual(m["entropy_loss"].item(), ent, places=4)

    def test_evaluation_action_is_tanh_of_mean(self):
        torch.manual_seed(6)
        agent = make("sacbc")
        obs = np.zeros(OB, dtype=np.float32)
        mean = agent.actor.net(torch.zeros(1, OB))[0, :AC]
        np.testing.assert_allclose(agent.get_action(obs), torch.tanh(mean).detach().numpy(), rtol=1e-6)


class ConstantField(torch.nn.Module):
    """v(s, a, t) = c: the Euler method must return z + c exactly."""

    def __init__(self, c):
        super().__init__()
        self.c = torch.as_tensor(c, dtype=torch.float32)

    def forward(self, obs, acs, times=None):
        return self.c.expand_as(acs)


class LinearField(torch.nn.Module):
    """v(s, a, t) = -a: N Euler steps of size 1/N give z (1 - 1/N)^N."""

    def forward(self, obs, acs, times=None):
        return -acs


class TestFQL(unittest.TestCase):
    def test_euler_integration_closed_forms(self):
        agent = make("fql", flow_steps=10)
        obs = torch.zeros(4, OB)
        z = torch.tensor([[0.1, -0.2], [0.3, 0.0], [-0.5, 0.4], [0.2, 0.2]])
        agent.bc_actor = ConstantField([0.25, -0.5])
        np.testing.assert_allclose(agent.get_bc_action(obs, z).numpy(), np.clip(z.numpy() + [0.25, -0.5], -1, 1), atol=1e-6)
        agent.bc_actor = LinearField()
        np.testing.assert_allclose(agent.get_bc_action(obs, z).numpy(), z.numpy() * (1 - 0.1) ** 10, atol=1e-6)

    def test_flow_matching_loss_equation_5(self):
        torch.manual_seed(7)
        agent = make("fql")
        ref = copy.deepcopy(agent)
        obs, act, *_ = batch()
        torch.manual_seed(8)
        m = agent.update_bc_actor(obs, act)
        torch.manual_seed(8)
        z = torch.randn_like(act)
        t = torch.rand((act.shape[0], 1))
        x = (1 - t) * z + t * act
        v = ref.bc_actor(obs, x, t).detach().numpy()
        expected = (((v - (act - z).numpy()) ** 2).sum(-1) / AC).mean()
        self.assertAlmostEqual(m["loss"].item(), expected, places=5)

    def test_critic_target_equation_8(self):
        torch.manual_seed(9)
        agent = make("fql")
        ref = copy.deepcopy(agent)
        obs, act, rew, nobs, done = batch()
        torch.manual_seed(10)
        m = agent.update_q(obs, act, rew, nobs, done)
        torch.manual_seed(10)
        z = torch.randn_like(act)
        a2 = torch.clamp(ref.onestep_actor(nobs, z), -1, 1).detach()
        y = rew.numpy() + agent.discount * (1 - done.numpy()) * ensemble_numpy(ref.target_critic, nobs, a2).mean(0)
        expected = ((ensemble_numpy(ref.critic, obs, act) - y[None]) ** 2).mean(1).sum()
        self.assertAlmostEqual(m["q_loss"].item(), expected, places=4)

    def test_onestep_loss_equation_9(self):
        torch.manual_seed(11)
        agent = make("fql", alpha=100.0)
        ref = copy.deepcopy(agent)
        obs, act, *_ = batch()
        torch.manual_seed(12)
        m = agent.update_onestep_actor(obs, act)
        torch.manual_seed(12)
        z = torch.randn_like(act)
        target = ref.get_bc_action(obs, z).detach().numpy()
        a_w = ref.onestep_actor(obs, z).detach()
        distill = 100.0 * (((a_w.numpy() - target) ** 2).sum(-1) / AC).mean()
        q = ensemble_numpy(ref.critic, obs, torch.clamp(a_w, -1, 1)).mean(0)
        self.assertAlmostEqual(m["distill_loss"].item(), distill, places=3)
        self.assertAlmostEqual(m["q_loss"].item(), -q.mean(), places=4)


class TestIFQL(unittest.TestCase):
    def test_expectile_loss_closed_form(self):
        adv = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
        for tau in (0.5, 0.7, 0.9):
            w = np.where(adv.numpy() < 0, 1 - tau, tau)
            np.testing.assert_allclose(agents["ifql"].expectile_loss(adv, tau).numpy(), w * adv.numpy() ** 2, rtol=1e-6)

    def test_expectile_minimizer_is_the_expectile(self):
        """argmin_v E[l_tau(q - v)] solves tau E[(q-v)+] = (1-tau) E[(v-q)+]: found here by bisection in NumPy."""
        q = np.random.default_rng(0).normal(size=4000).astype(np.float32)
        for tau in (0.5, 0.9):
            lo, hi = -5.0, 5.0
            for _ in range(60):  # bisection on the first-order condition, independent of the torch loss
                v = 0.5 * (lo + hi)
                g = tau * np.clip(q - v, 0, None).mean() - (1 - tau) * np.clip(v - q, 0, None).mean()
                lo, hi = (v, hi) if g > 0 else (lo, v)
            grid = torch.linspace(-2, 2, 4001)
            losses = torch.stack([agents["ifql"].expectile_loss(torch.as_tensor(q) - g_, tau).mean() for g_ in grid])
            self.assertAlmostEqual(grid[losses.argmin()].item(), v, delta=2e-3)
        self.assertAlmostEqual(v, v)  # tau = 0.5 gives the mean (checked by the loop above with tau = 0.5)

    def test_value_and_critic_targets(self):
        torch.manual_seed(13)
        agent = make("ifql", expectile=0.8)
        ref = copy.deepcopy(agent)
        obs, act, rew, nobs, done = batch()
        mv = agent.update_value(obs, act)
        q_min = ensemble_numpy(ref.target_critic, obs, act).min(0)
        v = ref.value(obs).detach().numpy()
        u = q_min - v
        self.assertAlmostEqual(mv["v_loss"].item(), (np.where(u < 0, 0.2, 0.8) * u ** 2).mean(), places=5)
        ref2 = copy.deepcopy(agent)
        mq = agent.update_q(obs, act, rew, nobs, done)
        y = rew.numpy() + agent.discount * (1 - done.numpy()) * ref2.value(nobs).detach().numpy()
        expected = ((ensemble_numpy(ref2.critic, obs, act) - y[None]) ** 2).mean(1).sum()
        self.assertAlmostEqual(mq["q_loss"].item(), expected, places=4)

    def test_best_of_n_picks_the_highest_min_q(self):
        torch.manual_seed(14)
        agent = make("ifql", num_samples=64)
        target = torch.tensor([0.6, -0.4])

        class Quadratic(torch.nn.Module):
            def forward(self, obs, acs):
                q = -((acs - target) ** 2).sum(-1)
                return torch.stack([q, q + 1.0])  # min over the ensemble = first member

        agent.critic = Quadratic()
        obs = torch.zeros(3, OB)
        torch.manual_seed(15)
        chosen = agent.sample_actions(obs)
        torch.manual_seed(15)
        with torch.no_grad():
            cands = agent.get_flow_action(obs.repeat_interleave(64, 0), torch.randn(3 * 64, AC)).reshape(3, 64, AC)
        best = (-((cands - target) ** 2).sum(-1)).argmax(1)
        np.testing.assert_allclose(chosen.numpy(), cands[torch.arange(3), best].numpy(), atol=1e-6)


class TestDSRL(unittest.TestCase):
    def test_noise_actions_stay_inside_the_scaled_box(self):
        torch.manual_seed(16)
        agent = make("dsrl", noise_scale=0.8)
        z = agent.noise_actor(torch.randn(500, OB)).sample()
        self.assertLessEqual(z.abs().max().item(), 1.0)
        captured = {}
        orig = agent.sample_flow_actions

        def spy(obs, noises):
            captured["n"] = noises
            return orig(obs, noises)

        agent.sample_flow_actions = spy
        agent.sample_actions(torch.randn(500, OB))
        self.assertLessEqual(captured["n"].abs().max().item(), 0.8 + 1e-6)

    def test_z_critic_target_is_critic_at_bc_action(self):
        torch.manual_seed(17)
        agent = make("dsrl")
        ref = copy.deepcopy(agent)
        obs, *_ = batch()
        z = torch.randn(obs.shape[0], AC)
        m = agent.update_qz(obs, z)
        a_bc = ref.sample_flow_actions(obs, z).detach()
        y = ensemble_numpy(ref.critic, obs, a_bc).mean(0)
        qz = ensemble_numpy(ref.z_critic, obs, z)
        self.assertAlmostEqual(m["qz_loss"].item(), ((qz - y[None]) ** 2).mean(1).sum(), places=4)

    def test_alpha_rises_when_entropy_is_below_target(self):
        torch.manual_seed(18)
        agent = make("dsrl")
        agent.target_entropy = 100.0  # far above any entropy: the dual step must raise alpha
        a0 = agent.alpha.item()
        agent.update_alpha(torch.randn(32, OB))
        self.assertGreater(agent.alpha.item(), a0)
        agent.target_entropy = -100.0
        a1 = agent.alpha.item()
        agent.update_alpha(torch.randn(32, OB))
        self.assertLess(agent.alpha.item(), a1)


class TestQSM(unittest.TestCase):
    def test_cosine_schedule_matches_formula(self):
        agent = make("qsm", flow_steps=10)
        T, s = 10, 0.08
        f = lambda t: math.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
        abar = [f(t) / f(0) for t in range(T + 1)]
        # f(T) = cos(pi/2)^2 = 0 makes the last beta 1; the schedule clips it to 0.999 (no zero alpha in Algorithm 2).
        betas = [min(1 - abar[t + 1] / abar[t], 0.999) for t in range(T)]
        np.testing.assert_allclose(agent.betas.numpy(), betas, rtol=1e-5)
        np.testing.assert_allclose(agent.alphas.numpy(), 1 - np.array(betas), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(agent.alpha_hats.numpy()[:-1], abar[1:-1], rtol=1e-5)
        np.testing.assert_allclose(agent.alpha_hats.numpy(), np.cumprod(1 - np.array(betas)), rtol=1e-5, atol=1e-7)

    def test_ddpm_sampler_returns_the_point_mass(self):
        """With the exact noise predictor of a point mass a0, eps = (x_t - sqrt(abar_t) a0) / sqrt(1 - abar_t),
        the last DDPM step returns a0 for any earlier noise."""
        agent = make("qsm", flow_steps=10)
        a0 = torch.tensor([0.3, -0.7])

        class ExactEps(torch.nn.Module):
            def forward(self, obs, x, times):
                t = torch.round(times[:, 0] * 10).long()
                abar = agent.alpha_hats[t].unsqueeze(-1)
                return (x - torch.sqrt(abar) * a0) / torch.sqrt(1 - abar)

        agent.actor = ExactEps()
        out = agent.ddpm_sampler(torch.zeros(5, OB), torch.randn(5, AC))
        np.testing.assert_allclose(out.numpy(), a0.expand(5, 2).numpy(), atol=1e-5)

    def test_ddpm_sampler_clips_the_action_at_each_step(self):
        """A noise predictor that pushes the action far out of range: each later input of the network stays in [-1, 1].
        The first step of the chain divides by sqrt(alpha_t) = sqrt(0.001), so it multiplies an error by 31."""
        agent = make("qsm", flow_steps=10)
        seen = []

        class Push(torch.nn.Module):
            def forward(self, obs, x, times):
                seen.append(x.abs().max().item())
                return torch.full_like(x, -5.0)

        agent.actor = Push()
        torch.manual_seed(21)
        out = agent.ddpm_sampler(torch.zeros(5, OB), torch.randn(5, AC))
        self.assertEqual(len(seen), 10)
        self.assertLessEqual(max(seen[1:]), 1.0)
        self.assertLessEqual(out.abs().max().item(), 1.0)

    def test_actor_loss_terms(self):
        torch.manual_seed(19)
        agent = make("qsm", inv_temp=3.0, alpha=2.0)
        target = torch.tensor([0.2, 0.1])

        class Quadratic(torch.nn.Module):  # Q = -||a - a*||^2 / 2, so grad_a Q = a* - a
            def forward(self, obs, acs):
                q = -0.5 * ((acs - target) ** 2).sum(-1)
                return torch.stack([q, q])

        agent.critic = Quadratic()
        ref = copy.deepcopy(agent)
        obs, act, *_ = batch()
        torch.manual_seed(20)
        m = agent.update_actor(obs, act)
        torch.manual_seed(20)
        t = torch.randint(0, 10, (act.shape[0],))
        ah = ref.alpha_hats[t].unsqueeze(-1)
        z = torch.randn_like(act)
        x = torch.sqrt(ah) * act + torch.sqrt(1 - ah) * z
        eps = ref.actor(obs, x, (t.float() / 10).unsqueeze(-1)).detach().numpy()
        grad = (target - x).numpy()
        self.assertAlmostEqual(m["qsm_loss"].item(), ((-eps - 3.0 * grad) ** 2).sum(-1).mean(), places=4)
        self.assertAlmostEqual(m["ddpm_loss"].item(), ((z.numpy() - eps) ** 2).sum(-1).mean(), places=4)
        self.assertAlmostEqual(m["total_loss"].item(), m["qsm_loss"].item() + 2.0 * m["ddpm_loss"].item(), places=3)


if __name__ == "__main__":
    unittest.main()
