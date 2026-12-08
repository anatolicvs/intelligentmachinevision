"""Unit tests without a simulator (ours): exploy core exporter + our ONNX Runtime wrapper.

A small environment goes through the exploy exporter. The tests then check that
``ExployOnnxPolicy`` gives the numbers of the PyTorch code.
The environment follows the exploy tutorial (docs/tutorial/exporter/exporter_tutorial.md:44-245).
Run time: about 5 seconds on one CPU core.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from check_cpp_loopback import parse_cpp_log
from digit_export import compare_actor_with_checkpoint
from exploy.exporter.core.actor import make_exportable_actor
from exploy.exporter.core.context_manager import Input, Memory, Output
from exploy.exporter.core.exportable_environment import ExportableEnvironment
from exploy.exporter.core.exporter import export_environment_as_onnx
from onnx_policy import ExployOnnxPolicy, summarize_ms

DECIMATION = 3
SCALE = 0.25
OFFSET = 0.5
LIMIT = 10.0


class ToyEnv(ExportableEnvironment):
    """State (1, 4) and previous action (1, 2) give the observation (1, 6)."""

    def __init__(self):
        super().__init__()
        self.state = torch.tensor([[0.1, -0.2, 0.3, 0.4]])
        self.actions = torch.zeros(1, 2)
        self.processed = torch.zeros(1, 2)
        self.target = torch.zeros(1, 2)

    def compute_observations(self) -> torch.Tensor:
        return torch.cat([2.0 * self.state + 1.0, self.actions], dim=-1)

    def process_actions(self, actions: torch.Tensor):
        self.actions[:] = actions
        self.processed[:] = SCALE * actions + OFFSET

    def apply_actions(self):
        # Keep an expression on the right side. A direct copy ``self.target[:] = self.processed``
        # exports the old memory value: the tracer drops the in-place update (torch warning
        # "Removing mutation from node aten::copy_ on block input").
        self.target[:] = torch.clamp(self.processed, -LIMIT, LIMIT)

    def prepare_export(self):
        pass

    def empty_actor_observations(self) -> torch.Tensor:
        return torch.zeros(1, 6)

    def empty_actions(self) -> torch.Tensor:
        return torch.zeros(1, 2)

    def metadata(self) -> dict[str, str]:
        return {"decimation": str(DECIMATION), "update_rate": "150.0"}

    @property
    def decimation(self) -> int:
        return DECIMATION

    def register_evaluation_hooks(self, update, evaluate_substep):
        raise NotImplementedError

    def step(self, actions):
        raise NotImplementedError

    def get_observation_names(self) -> list[str]:
        return [f"obs_{i}" for i in range(6)]

    def observations_reset(self) -> torch.Tensor:
        return self.compute_observations()


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    torch.manual_seed(7)
    env = ToyEnv()
    network = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.ELU(), torch.nn.Linear(8, 2))
    network.eval()
    context = env.context_manager()
    context.add_components(
        [
            Input(name="state", get_from_env_cb=lambda: env.state),
            Memory(name="actions", get_from_env_cb=lambda: env.actions),
            Memory(name="processed", get_from_env_cb=lambda: env.processed),
            Output(name="target", get_from_env_cb=lambda: env.target, metadata={"unit": "rad"}),
        ]
    )
    folder = tmp_path_factory.mktemp("toy_export")
    export_environment_as_onnx(
        env=env,
        actor=make_exportable_actor(network),
        path=folder,
        filename="toy.onnx",
        model_source={"type": "unit_test"},
    )
    return ExployOnnxPolicy(folder / "toy.onnx"), network


def torch_step(network, state: np.ndarray, previous_action: np.ndarray):
    """The PyTorch reference of one full step."""
    with torch.inference_mode():
        obs = torch.cat(
            [2.0 * torch.from_numpy(state) + 1.0, torch.from_numpy(previous_action)], -1
        )
        action = network(obs)
    return obs.numpy(), action.numpy(), (SCALE * action + OFFSET).numpy()


def test_signature_and_metadata(toy):
    policy, _ = toy
    assert policy.state_input_names == ["state"]
    assert policy.memory_pairs == [
        ("memory.actions.in", "memory.actions.out"),
        ("memory.processed.in", "memory.processed.out"),
    ]
    assert policy.output_names[:2] == ["actions", "obs"]
    assert policy.decimation == DECIMATION
    assert json.loads(policy.metadata["model_source"]) == {"type": "unit_test"}
    assert json.loads(policy.metadata["target"]) == {"unit": "rad"}
    assert policy.input_shape("ctx.step_count") == ()


def test_full_step_equals_pytorch_and_memory_feeds_back(toy):
    policy, network = toy
    policy.reset_memory()
    rng = np.random.default_rng(0)
    previous = np.zeros((1, 2), dtype=np.float32)
    for _ in range(20):
        state = rng.normal(size=(1, 4)).astype(np.float32)
        out = policy.run({"state": state}, step_count=0)
        obs, action, processed = torch_step(network, state, previous)
        np.testing.assert_allclose(out["obs"], obs, atol=1e-6)
        np.testing.assert_allclose(out["actions"], action, atol=1e-6)
        np.testing.assert_allclose(out["target"], processed, atol=1e-6)
        previous = action
    assert np.abs(previous).max() > 0.0


def test_other_step_counts_hold_the_target(toy):
    policy, _ = toy
    policy.reset_memory()
    state = np.full((1, 4), 0.3, dtype=np.float32)
    full = policy.run({"state": state}, step_count=0)
    for step in range(1, DECIMATION):
        sub = policy.run({"state": state + 5.0}, step_count=step)
        np.testing.assert_array_equal(sub["target"], full["target"])
        np.testing.assert_array_equal(sub["memory.actions.out"], full["actions"])
        assert not sub["actions"].any()
        assert not sub["obs"].any()
    again = policy.run({"state": state}, step_count=DECIMATION)
    assert np.abs(again["obs"][0, 4:] - full["actions"][0]).max() < 1e-6


def test_reset_memory_and_keep_memory_flag(toy):
    policy, _ = toy
    state = np.ones((1, 4), dtype=np.float32)
    policy.reset_memory()
    first = policy.run({"state": state}, step_count=0, keep_memory=False)
    second = policy.run({"state": state}, step_count=0, keep_memory=False)
    np.testing.assert_array_equal(first["actions"], second["actions"])
    assert not policy.memory["memory.actions.in"].any()
    policy.run({"state": state}, step_count=0)
    assert policy.memory["memory.actions.in"].any()
    policy.reset_memory({"memory.actions.in": np.full((1, 2), 2.0, dtype=np.float32)})
    assert policy.memory["memory.actions.in"].tolist() == [[2.0, 2.0]]
    assert not policy.memory["memory.processed.in"].any()


def test_action_branch_with_zero_memory_gives_zero_target(toy):
    """A controller that starts at step count 1 sends the zero memory, not the offset."""
    policy, _ = toy
    policy.reset_memory()
    out = policy.run({"state": np.ones((1, 4), dtype=np.float32)}, step_count=1)
    assert not out["target"].any()


def test_time_inference_reports_milliseconds(toy):
    policy, _ = toy
    policy.reset_memory()
    stats = policy.time_inference({"state": np.ones((1, 4), dtype=np.float32)}, runs=50, warmup=5)
    assert stats["runs"] == 50
    assert 0.0 < stats["p50_ms"] <= stats["p99_ms"] <= stats["max_ms"] < 1000.0
    assert summarize_ms(np.array([1.0, 3.0]))["mean_ms"] == 2.0


def test_compare_actor_with_checkpoint(tmp_path):
    actor = torch.nn.Linear(3, 2)
    path = tmp_path / "model_5.pt"
    torch.save({"actor_state_dict": actor.state_dict(), "iter": 5}, path)
    same = compare_actor_with_checkpoint(actor, path)
    assert same["max_abs_diff_actor_vs_checkpoint"] == 0.0
    assert same["tensors_compared"] == 2
    assert same["checkpoint_iteration"] == 5
    assert len(same["checkpoint_sha256"]) == 64
    with torch.no_grad():
        actor.weight += 0.5
    changed = compare_actor_with_checkpoint(actor, path)
    assert changed["max_abs_diff_actor_vs_checkpoint"] == pytest.approx(0.5)


def test_parse_cpp_log(tmp_path):
    log = tmp_path / "loopback.log"
    log.write_text(
        "[viz] memory.actions.in = [0.5000, -1.2500, ... (20 total)]\n"
        "some other line\n"
        "[viz] memory.actions.in = [0.2500, 0.0000]\n"
    )
    values = parse_cpp_log(log)
    assert list(values) == ["memory.actions.in"]
    assert values["memory.actions.in"][0].tolist() == [0.5, -1.25]
    assert values["memory.actions.in"][1].tolist() == [0.25, 0.0]
