"""The model folder for the Hub and the option --deterministic (ours, Apache-2.0).

The tests train or build tiny agents on the CPU. They need no dataset and no trained run.
"""

import json
import types

import gymnasium
import numpy as np
import pytest
import torch
import wandb

import configs
import ogbench_export as ox
import ogbench_policy as op
from agents import agents
from infrastructure import determinism
from infrastructure.log_utils import Logger
from infrastructure.replay_buffer import ReplayBuffer
from scripts import run as run_script

ENV = "cube-single-play-singletask-task1-v0"
OBS, ACT = 6, 2


def tiny(name, **kw):
    """The real config of an agent with two layers of 16 units."""
    cfg = configs.configs[name](ENV, hidden_size=16, num_layers=2, **kw)
    return cfg, agents[name]((OBS,), ACT, **cfg["agent_kwargs"])


def write_run(folder, name):
    """A run folder with the files that run.py leaves: agent.pt, flags.json, eval.csv."""
    torch.manual_seed(3)
    cfg, agent = tiny(name)
    folder.mkdir()
    torch.save(agent.state_dict(), folder / "agent.pt")
    keep = {k: v for k, v in cfg["agent_kwargs"].items() if not callable(v)}
    (folder / "flags.json").write_text(json.dumps({"agent": name, "env_name": ENV, "hidden_size": 16, "num_layers": 2,
                                                   "agent_kwargs": keep}))
    (folder / "eval.csv").write_text("eval/success_rate,step\n0.0,0\n0.5,100\n")
    return folder


@pytest.mark.parametrize("name", ["sacbc", "iql", "fql"])
def test_round_trip(tmp_path, name):
    run, out = write_run(tmp_path / "run", name), tmp_path / "hub"
    entry = ox.write_policy(run, out, f"t/{name}/seed_1", f"t/{name}", "python run.py", 1, {})
    ox.write_manifest(out, [entry], ox.HERE, ["experiments.py"], {})
    cfg = json.loads((out / entry["file"]).with_name("config.json").read_text())
    assert (cfg["observation_dim"], cfg["action_dim"]) == (OBS, ACT)
    assert entry["success_in_training"] == 0.5 and cfg["training"]["success_curve"] == [[0, 0.0], [100, 0.5]]
    result = ox.check_policy(out, entry, run, ox.training_agent(run, OBS, ACT))
    assert result == {"weights_equal": True, "largest_action_difference": 0.0, "final_state_equal": True}
    names = op.load_policy(out, entry["name"])
    assert names.act(np.zeros(OBS)).shape == (ACT,)
    assert not list(out.rglob("*.pt")) and op.verify(out) == []
    with open(out / entry["file"], "r+b") as f:  # one changed byte must show
        f.seek(-1, 2)
        last = f.read(1)
        f.seek(-1, 2)
        f.write(bytes([last[0] ^ 1]))
    assert op.verify(out) == [entry["file"]]


def test_the_digest_reads_each_bit():
    a = {"w": torch.zeros(3, 2), "b": torch.ones(2)}
    b = {"b": torch.ones(2), "w": torch.zeros(3, 2)}
    assert op.state_digest(a) == op.state_digest(b) == determinism.state_digest(a)  # the order does not matter
    b["w"][2, 1] = 1e-45  # the smallest float32 number
    assert op.state_digest(a) != op.state_digest(b)
    assert op.state_digest(a) != op.state_digest({"w": torch.zeros(2, 3), "b": torch.ones(2)})


def test_intervals_by_hand():
    lo, hi = op.wilson(5, 10)  # centre (0.5 + 0.19207) / 1.38414 = 0.5, half width 1.96 * sqrt(0.034604) / 1.38414
    assert (lo, hi) == pytest.approx((0.23659, 0.76341), abs=1e-4)
    assert op.seed_interval([0.4, 0.4, 0.4]) == pytest.approx([0.4, 0.4])


class RandomLengthEnv(gymnasium.Env):
    """Episodes of a random length. Without a seed, Gymnasium takes the seed from the operating system, as OGBench."""

    observation_space = gymnasium.spaces.Box(-1, 1, (OBS,), np.float32)
    action_space = gymnasium.spaces.Box(-1, 1, (ACT,), np.float32)
    spec = types.SimpleNamespace(max_episode_steps=40)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.left = int(self.np_random.integers(2, 40))
        return self.np_random.normal(size=OBS).astype(np.float32), {}

    def step(self, action):
        self.left -= 1
        return self.np_random.normal(size=OBS).astype(np.float32), -1.0, self.left == 0, False, {"success": self.left % 2}


def train_tiny(folder, deterministic):
    """13 training steps of FQL with an evaluation at the steps 0, 5 and 10, through the loop of run.py."""
    folder.mkdir()
    cfg, _ = tiny("fql")
    rng, data = np.random.default_rng(0), ReplayBuffer(64)
    data.size = 64
    data.observations = rng.normal(size=(64, OBS)).astype(np.float32)
    data.next_observations = rng.normal(size=(64, OBS)).astype(np.float32)
    data.actions = rng.uniform(-1, 1, size=(64, ACT)).astype(np.float32)
    data.rewards, data.dones = -np.ones(64, np.float32), np.zeros(64, np.float32)
    cfg.update(make_env_and_dataset=lambda: (RandomLengthEnv(), data), batch_size=8, training_steps=12)
    args = types.SimpleNamespace(seed=7, no_gpu=True, which_gpu=0, save_dir=str(folder), log_interval=5, eval_interval=5,
                                 num_eval_trajectories=3, deterministic=deterministic)
    logs = [Logger(str(folder / f)) for f in ("train.csv", "eval.csv")]
    run_script.run_training_loop(cfg, *logs, args)
    digests = [json.loads(line)["sha256"] for line in open(folder / "digests.jsonl")]
    return torch.load(folder / "agent.pt"), digests, (folder / "eval.csv").read_text()


def test_the_deterministic_option_repeats_a_run(tmp_path):
    wandb.init(mode="disabled")  # the logger of the starter code calls wandb.log
    a, da, ea = train_tiny(tmp_path / "a", True)
    b, db, eb = train_tiny(tmp_path / "b", True)
    assert all(torch.equal(a[k], b[k]) for k in a) and da == db and ea == eb
    # Without the option, the evaluation at step 0 takes a random number of noise samples from the training stream.
    _, dc, _ = train_tiny(tmp_path / "c", False)
    _, dd, _ = train_tiny(tmp_path / "d", False)
    assert dc[0] == dd[0] and dc[1:] != dd[1:]


def test_the_evaluation_gives_the_generators_back():
    env = RandomLengthEnv()
    np.random.seed(0), torch.manual_seed(0)
    expect = np.random.rand(), torch.rand(1).item()
    np.random.seed(0), torch.manual_seed(0)
    with determinism.evaluation_rng(env, 10, 100):
        first = np.random.rand(), torch.rand(1).item(), env.reset()[0].tolist()
    assert (np.random.rand(), torch.rand(1).item()) == expect
    with determinism.evaluation_rng(env, 10, 100):
        assert (np.random.rand(), torch.rand(1).item(), env.reset()[0].tolist()) == first
