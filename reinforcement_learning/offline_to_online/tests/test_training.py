"""The chunk samplers of Part III and the online loop (Sections 4.1, 4.2) against brute-force computations.

Run from the lesson folder:  $O2O/venv/bin/python -m unittest discover -s tests -v
"""
import argparse
import os
import tempfile
import unittest

from helpers import np, torch  # noqa: F401  (helpers sets up the path first)

import gymnasium

from agents import agents
from infrastructure.chunk_buffer import OfflineChunkSampler, OnlineChunkBuffer, chunk_targets, valid_starts
from infrastructure.log_utils import Logger
from infrastructure.replay_buffer import ReplayBuffer
from scripts import train_offline_online as tr

GAMMA = 0.9


def brute_chunk(rewards, dones, gamma):
    """Discounted reward of one chunk, step by step, and whether the task ended inside it."""
    total, alive = 0.0, 1.0
    for k, (r, d) in enumerate(zip(rewards, dones)):
        total += gamma ** k * alive * r
        alive *= 1.0 - d
    return total, 1.0 - alive


class TestChunks(unittest.TestCase):
    def test_chunk_targets_match_a_loop(self):
        g = np.random.default_rng(0)
        r = -g.integers(0, 3, size=(50, 5)).astype(np.float32)
        d = (g.random((50, 5)) < 0.2).astype(np.float32)
        R, D = chunk_targets(torch.as_tensor(r), torch.as_tensor(d), GAMMA)
        for i in range(50):
            tot, done = brute_chunk(r[i], d[i], GAMMA)
            self.assertAlmostEqual(R[i].item(), tot, places=5)
            self.assertEqual(D[i].item(), done)

    def test_valid_starts_match_a_loop(self):
        ends = np.zeros(40)
        ends[[6, 7, 19, 39]] = 1
        for h in (1, 3, 5):
            brute = [t for t in range(40 - h + 1) if not ends[t:t + h - 1].any()]
            self.assertEqual(valid_starts(ends, h).tolist(), brute)

    def test_h1_is_the_plain_transition(self):
        ds = ReplayBuffer(30)
        g = np.random.default_rng(1)
        ds.size = 30
        ds.observations = g.normal(size=(30, 3)).astype(np.float32)
        ds.next_observations = g.normal(size=(30, 3)).astype(np.float32)
        ds.actions = g.normal(size=(30, 2)).astype(np.float32)
        ds.rewards = -g.integers(0, 2, size=30).astype(np.float32)
        ds.dones = (g.random(30) < 0.3).astype(np.float32)
        ds.terminals = np.zeros(30)
        s = OfflineChunkSampler(ds, 1, GAMMA, "cpu")
        starts = torch.tensor([0, 5, 29])
        b = s.gather(starts)
        np.testing.assert_allclose(b["observations"].numpy(), ds.observations[[0, 5, 29]])
        np.testing.assert_allclose(b["actions"].numpy(), ds.actions[[0, 5, 29]])
        np.testing.assert_allclose(b["rewards"].numpy(), ds.rewards[[0, 5, 29]])
        np.testing.assert_allclose(b["next_observations"].numpy(), ds.next_observations[[0, 5, 29]])
        np.testing.assert_allclose(b["dones"].numpy(), ds.dones[[0, 5, 29]])

    def test_offline_chunk_is_h_consecutive_steps(self):
        n, h = 60, 4
        ds = ReplayBuffer(n)
        ds.size = n
        ds.observations = np.arange(n, dtype=np.float32)[:, None].repeat(3, 1)
        ds.next_observations = ds.observations + 1
        ds.actions = np.arange(n, dtype=np.float32)[:, None].repeat(2, 1)
        ds.rewards = -np.ones(n, dtype=np.float32)
        ds.dones = np.zeros(n, dtype=np.float32)
        ds.terminals = np.zeros(n)
        ds.terminals[[19, 39, 59]] = 1
        s = OfflineChunkSampler(ds, h, GAMMA, "cpu")
        b = s.sample(500)
        t0 = b["observations"][:, 0].long()
        np.testing.assert_allclose(b["actions"][:, ::2].numpy(), (t0[:, None] + torch.arange(h)).numpy())
        np.testing.assert_allclose(b["next_observations"][:, 0].numpy(), (t0 + h).numpy())
        self.assertTrue(all((t // 20) == ((t + h - 1) // 20) for t in t0.tolist()))  # inside one trajectory
        np.testing.assert_allclose(b["rewards"].numpy(), -(1 - GAMMA ** h) / (1 - GAMMA), rtol=1e-6)

    def test_online_buffer_never_crosses_an_episode_end(self):
        h = 3
        buf = OnlineChunkBuffer(200, h, GAMMA)
        g = np.random.default_rng(2)
        ends = g.random(200) < 0.15
        for p in range(200):
            buf.insert(np.full(3, p, np.float32), np.full(2, p, np.float32), -1.0, np.full(3, p + 1, np.float32),
                       False, bool(ends[p]))
        brute = [t for t in range(200 - h + 1) if not ends[t:t + h - 1].any()]
        self.assertEqual(sorted(buf.starts[:buf.num_starts].tolist()), brute)
        b = buf.sample(300, "cpu")
        np.testing.assert_allclose(b["next_observations"][:, 0].numpy(), b["observations"][:, 0].numpy() + h)


# ----------------------------------------------------------------------------------------------------------------------
# The online loop with a fake environment and a counting agent
# ----------------------------------------------------------------------------------------------------------------------

class FakeEnv(gymnasium.Env):
    """Observation = [step, episode, 0]. The task succeeds at step 5 in even episodes; the time limit is 7."""

    def __init__(self):
        self.observation_space = gymnasium.spaces.Box(-1e6, 1e6, (3,), np.float32)
        self.action_space = gymnasium.spaces.Box(-1, 1, (2,), np.float32)
        self.t, self.ep = 0, -1

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t, self.ep = 0, self.ep + 1
        return np.array([self.t, self.ep, 0], np.float32), {}

    def step(self, action):
        self.t += 1
        success = self.ep % 2 == 0 and self.t == 5
        return np.array([self.t, self.ep, 0], np.float32), (0.0 if success else -1.0), success, False, {"success": float(success)}


gymnasium.register(id="O2OFake-v0", entry_point=FakeEnv, max_episode_steps=7)


class CountingAgent(torch.nn.Module):
    def __init__(self, observation_shape, action_dim, **kw):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.batches = []

    def get_action(self, observation):
        return np.zeros(2, np.float32)

    def update(self, observations, actions, rewards, next_observations, dones, step):
        self.batches.append(observations.clone())
        return {"n": 1.0}


agents["counting"] = CountingAgent


def fake_config(n_offline=50, **extra):
    ds = ReplayBuffer(n_offline)
    ds.size = n_offline
    ds.observations = np.full((n_offline, 3), 1000.0, np.float32)  # offline rows carry 1000: easy to count
    ds.next_observations = ds.observations.copy()
    ds.actions = np.zeros((n_offline, 2), np.float32)
    ds.rewards = -np.ones(n_offline, np.float32)
    ds.dones = np.zeros(n_offline, np.float32)

    def make_env_and_dataset():
        return gymnasium.make("O2OFake-v0"), ds

    cfg = {"agent": "counting", "agent_kwargs": {}, "make_env_and_dataset": make_env_and_dataset, "batch_size": 8,
           "online_training_steps": 40, "replay_buffer_capacity": 1000, "env_name": "fake"}
    cfg.update(extra)
    return cfg


def fake_args(save_dir):
    return argparse.Namespace(seed=0, no_gpu=True, which_gpu=0, log_interval=10, eval_interval=1000,
                              num_eval_trajectories=1, final_eval_trajectories=1, save_dir=save_dir, no_tqdm=True)


class TestOnlineLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import wandb
        wandb.init(mode="disabled")  # the upstream Logger also calls wandb.log

    def run_loop(self, cfg):
        captured = {}
        orig_make_agent, orig_eval_env = tr.make_agent, tr.make_eval_env

        def make_agent(config, dataset):
            captured["agent"] = orig_make_agent(config, dataset)
            return captured["agent"]

        tr.make_agent = make_agent
        tr.make_eval_env = lambda config, seed: gymnasium.make("O2OFake-v0")
        try:
            with tempfile.TemporaryDirectory() as d:
                a = fake_args(d)
                tr.run_online_training_loop(cfg, Logger(os.path.join(d, "t.csv")), Logger(os.path.join(d, "e.csv")),
                                            a, agent_path=None, start_step=0)
        finally:
            tr.make_agent, tr.make_eval_env = orig_make_agent, orig_eval_env
        return captured["agent"]

    def test_wsrl_has_no_update_in_the_warmup(self):
        agent = self.run_loop(fake_config(wsrl_steps=15))
        self.assertEqual(len(agent.batches), 40 - 15)

    def test_update_to_data_ratio(self):
        agent = self.run_loop(fake_config(wsrl_steps=10, utd=3))
        self.assertEqual(len(agent.batches), 3 * (40 - 10))

    def test_offline_data_is_copied_into_the_buffer(self):
        agent = self.run_loop(fake_config(n_offline=50, offline_data=30))
        # 30 offline rows (value 1000) first, then one online row per step. At step t a uniform draw from the buffer
        # is offline with probability 30 / (30 + t). 320 draws: standard deviation about 0.027; the bound is 4 of them.
        allrows = torch.cat(agent.batches)
        share = (allrows[:, 0] == 1000.0).float().mean().item()
        expected = np.mean([30 / (30 + t) for t in range(1, 41)])
        self.assertLess(abs(share - expected), 0.11)
        self.assertEqual(len(agent.batches), 40)

    def test_symmetric_batches_hold_the_offline_share(self):
        agent = self.run_loop(fake_config(offline_ratio=0.5))
        for b in agent.batches:
            self.assertEqual(int((b[:, 0] == 1000.0).sum()), 4)  # 0.5 of a batch of 8

    def test_no_offline_data_by_default(self):
        agent = self.run_loop(fake_config())
        self.assertTrue(all(int((b[:, 0] == 1000.0).sum()) == 0 for b in agent.batches))


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
class TestCudaGraph(unittest.TestCase):
    """The graph replay of infrastructure/cuda_graph.py gives the same parameters as the plain update."""

    def test_graph_replay_equals_eager_updates(self):
        from configs import configs
        from infrastructure import pytorch_util as ptu
        from infrastructure.cuda_graph import GraphedUpdate, make_optimizers_capturable

        ptu.init_gpu(True, 0)
        try:
            for name in ("sacbc", "fql", "ifql", "dsrl", "qsm", "qcfql"):
                cfg = configs[name]("cube-double-play-singletask-task1-v0")
                adim = 5 * cfg.get("chunk_length", 1) if cfg.get("chunk_length") else 5
                g = torch.Generator(device="cuda").manual_seed(1)
                batches = [{"observations": torch.randn(64, 37, device="cuda", generator=g),
                            "actions": torch.rand(64, adim, device="cuda", generator=g) * 2 - 1,
                            "rewards": -torch.randint(0, 2, (64,), device="cuda", generator=g).float(),
                            "next_observations": torch.randn(64, 37, device="cuda", generator=g),
                            "dones": torch.zeros(64, device="cuda")} for _ in range(6)]
                agents_ = []
                for _ in range(2):
                    torch.manual_seed(0)
                    agents_.append(agents[cfg["agent"]]((37,), 5, **cfg["agent_kwargs"]))
                eager, graphed = agents_
                make_optimizers_capturable(eager)
                torch.cuda.manual_seed(5)
                for i, b in enumerate(batches):
                    tr.agent_update(eager, b, i)
                torch.cuda.manual_seed(5)
                update = GraphedUpdate(graphed, warmup=2)
                for i, b in enumerate(batches):  # 2 eager steps, 1 recorded + replayed, 3 replays
                    update(b, i)
                torch.cuda.synchronize()
                for pa, pb in zip(eager.parameters(), graphed.parameters()):
                    torch.testing.assert_close(pa, pb, rtol=0, atol=0, msg=name)
        finally:
            ptu.init_gpu(False)


class TestTensorBoard(unittest.TestCase):
    def test_grad_norm_hook_equals_the_norm_of_all_gradients(self):
        from infrastructure.tb_log import attach_grad_norms

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = torch.nn.Linear(3, 2)
                self.net_optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-3)

        m = Tiny()
        norms = attach_grad_norms(m)
        m.net(torch.randn(5, 3)).pow(2).sum().backward()
        expected = torch.sqrt(sum((p.grad ** 2).sum() for p in m.net.parameters()))
        m.net_optimizer.step()
        self.assertAlmostEqual(norms["grad_norm/net"].item(), expected.item(), places=5)

    def test_logger_rows_reach_the_event_file(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        from torch.utils.tensorboard import SummaryWriter

        with tempfile.TemporaryDirectory() as d:
            w = SummaryWriter(d)
            log = Logger(os.path.join(d, "eval.csv"), w, "eval")
            log.log({"eval/success_rate": 0.25}, step=10)
            log.log({"eval/success_rate": 0.75}, step=20)
            w.close()
            acc = EventAccumulator(d)
            acc.Reload()
            vals = [(e.step, e.value) for e in acc.Scalars("eval/success_rate")]
            self.assertEqual(vals, [(10, 0.25), (20, 0.75)])
