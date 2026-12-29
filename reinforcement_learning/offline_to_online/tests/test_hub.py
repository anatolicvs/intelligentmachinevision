"""The released policies (hub.py) against the agent classes of the training, on tiny agents. CPU, no dataset."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from helpers import AC, OB, np, torch  # noqa: F401  (helpers sets up the path first)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import hub  # noqa: E402
from agents import agents  # noqa: E402
from configs import configs  # noqa: E402
from infrastructure import pytorch_util as ptu  # noqa: E402

ENV = "cube-double-play-singletask-task1-v0"
AGENTS = {"sacbc": {}, "fql": {}, "ifql": {}, "dsrl": {"noise_scale": 0.8}, "qsm": {},
          "qcfql": {"chunk_length": 3, "num_critics": 4}}


class TestHub(unittest.TestCase):
    def setUp(self):
        self.device, ptu.device = ptu.device, torch.device("cpu")
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        ptu.device = self.device
        self.tmp.cleanup()

    def write_run(self, name, **kw):
        """A run folder as train_offline_online.py leaves it, for an agent with two layers of 16 units."""
        torch.manual_seed(5)
        cfg = configs[name](ENV, hidden_size=16, num_layers=2, **kw)
        agent = agents[name]((OB,), AC, **cfg["agent_kwargs"])
        run = self.root / f"run_{name}"
        run.mkdir()
        torch.save(agent.state_dict(), run / "agent.pt")
        flags = {k: v for k, v in cfg.items() if not callable(v) and k != "agent_kwargs"}
        flags["agent_kwargs"] = {k: v for k, v in cfg["agent_kwargs"].items() if not callable(v)}
        (run / "flags.json").write_text(json.dumps(flags))
        (run / "eval.csv").write_text("step,eval/success_rate\n500000,0.25\n600000,0.75\n")
        return run

    def test_released_policy_acts_like_the_training_agent(self):
        for name, kw in AGENTS.items():
            with self.subTest(agent=name):
                run, out = self.write_run(name, **kw), self.root / "hub"
                entry = hub.ox.write_policy(run, out, f"t/{name}/seed_2", f"t/{name}", "cmd", 2, {})
                cfg = json.loads((out / entry["file"]).with_name("config.json").read_text())
                self.assertEqual((cfg["observation_dim"], cfg["action_dim"]), (OB, AC))
                r = hub.ox.check_policy(out, entry, run, hub.ox.training_agent(run, OB, AC), rows=8)
                self.assertTrue(r["weights_equal"] and r["final_state_equal"])
                self.assertEqual(r["largest_action_difference"], 0.0)
                self.assertEqual(entry["success_in_training"], 0.75)

    def test_a_chunk_plays_without_a_new_plan_until_the_reset(self):
        run, out = self.write_run("qcfql", **AGENTS["qcfql"]), self.root / "hub"
        e = hub.ox.write_policy(run, out, "t/qcfql/seed_2", "t/qcfql", "cmd", 2, {})
        from ogbench_policy import load_policy
        p = load_policy(out, e["name"])
        obs = np.ones(OB, np.float32)
        p.reset(1)
        first = [p.act(obs) for _ in range(3)]
        p.reset(1)
        again = [p.act(obs if i == 0 else -obs) for i in range(3)]  # the later observations do not enter the chunk
        np.testing.assert_array_equal(first, again)
        self.assertFalse(np.array_equal(p.act(-obs), first[0]))  # the fourth action comes from a new chunk

    def test_rows_are_the_table_of_the_readme(self):
        deploy = json.loads((hub.HERE / "results" / "deploy.json").read_text())
        self.assertEqual(sorted(hub.ROWS.values()), sorted(f"{r['env_name']}_{r['agent']}" for r in deploy))


if __name__ == "__main__":
    unittest.main()
