"""Tests of the GR00T N1 lesson. CPU tests need the lesson environment (upstream gr00t on the path).
GPU tests run only on a CUDA device of compute capability 8.0 or newer with the weights in the data folder.

    $G/venv/bin/python -m pytest -q vla/gr00t_n1/tests
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from vla.gr00t_n1 import common, fetch, flow_euler, pins

RESULTS = Path(__file__).resolve().parents[1] / "results"
BATCH_TOL = 0.05     # unnormalized action units; bf16 kernels for batch 8 and batch 1 sum in another order


# ---------------------------------------------------------------- the Euler sampler, without upstream code

@pytest.mark.parametrize("num_steps", [1, 2, 4, 5, 8])
def test_euler_follows_a_straight_path_exactly(num_steps):
    """With the true rectified-flow field v = (a - x) / (1 - tau), every Euler step stays on the line from the
    noise to the action, so K steps land on the action. Here 1000 k / K is an integer, so the bucket is exact."""
    g = torch.Generator().manual_seed(0)
    noise = torch.randn(3, 16, 32, generator=g, dtype=torch.float64)
    target = torch.randn(3, 16, 32, generator=g, dtype=torch.float64)

    def v(x, bucket):
        tau = bucket / flow_euler.NUM_BUCKETS
        return (target - x) / (1.0 - tau)

    out = flow_euler.euler_sample(v, noise, num_steps)
    assert torch.allclose(out, target, atol=1e-12)


def test_paper_sign_of_the_velocity_does_not_reach_the_action():
    """Paper eq. 1 writes the target as eps - A. Upstream trains on A - eps (flow_matching_action_head.py:287).
    Euler steps that add eps - A move away from the action: from eps they end at 2 eps - A."""
    g = torch.Generator().manual_seed(1)
    noise = torch.randn(2, 16, 32, generator=g, dtype=torch.float64)
    action = torch.randn(2, 16, 32, generator=g, dtype=torch.float64)
    code_sign = flow_euler.euler_sample(lambda x, b: action - noise, noise, 4)
    paper_sign = flow_euler.euler_sample(lambda x, b: noise - action, noise, 4)
    assert torch.allclose(code_sign, action, atol=1e-12)
    assert torch.allclose(paper_sign, 2 * noise - action, atol=1e-12)


def test_time_bucket_floors_the_flow_time_for_k_16():
    """For K = 16 the networks see bucket 62 for tau = 0.0625: the time input is floored to 1/1000."""
    buckets = [flow_euler.time_bucket(k, 16) for k in range(16)]
    assert buckets[:4] == [0, 62, 125, 187]
    err = [k / 16 - b / 1000 for k, b in enumerate(buckets)]
    assert max(err) == pytest.approx(0.0005) and min(err) == 0.0


def test_integer_time_bucket_equals_the_upstream_float_rule():
    """Upstream: int((t / float(K)) * 1000) (flow_matching_action_head.py:345-346). Ours: (1000 t) // K."""
    for k_total in range(1, 129):
        for k in range(k_total):
            assert flow_euler.time_bucket(k, k_total) == int((k / float(k_total)) * 1000)


# ---------------------------------------------------------------- against the upstream action head (CPU)

def small_head(seed: int = 0):
    from gr00t.model.action_head.flow_matching_action_head import (
        FlowmatchingActionHead,
        FlowmatchingActionHeadConfig,
    )

    torch.manual_seed(seed)
    cfg = FlowmatchingActionHeadConfig(
        action_dim=8, action_horizon=4, add_pos_embed=True, hidden_size=16, input_embedding_dim=16,
        max_state_dim=6, max_num_embodiments=4, num_inference_timesteps=4, noise_beta_alpha=1.5,
        noise_beta_beta=1.0, noise_s=0.999, num_timestep_buckets=1000, tune_projector=True,
        tune_diffusion_model=True,
        diffusion_model_cfg=dict(attention_head_dim=8, num_attention_heads=2, num_layers=4, output_dim=16,
                                 interleave_self_attention=True, norm_type="ada_norm", dropout=0.0,
                                 final_dropout=False, positional_embeddings=None),
    )
    head = FlowmatchingActionHead(cfg).eval()
    # Upstream initializes some output layers at zero; random weights make the comparison non-trivial.
    with torch.no_grad():
        for p in head.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return head


@pytest.mark.parametrize("num_steps", [1, 2, 4, 8, 16])
def test_our_sampler_equals_upstream_get_action(num_steps):
    from transformers.feature_extraction_utils import BatchFeature

    head = small_head()
    head.num_inference_timesteps = num_steps
    g = torch.Generator().manual_seed(2)
    vl = torch.randn(2, 7, 16, generator=g)
    state = torch.randn(2, 1, 6, generator=g)
    emb = torch.tensor([1, 3])
    torch.manual_seed(5)
    ref = head.get_action(BatchFeature({"backbone_features": vl}),
                          BatchFeature({"state": state, "embodiment_id": emb}))["action_pred"]
    with torch.no_grad():
        ours = flow_euler.sample_like_upstream(head, vl, state, emb, num_steps, seed=5)
    assert ref.shape == (2, 4, 8)
    assert torch.equal(ours, ref)


def test_flow_time_distribution_of_training():
    """tau = (s - u) / s with u ~ Beta(1.5, 1) (flow_matching_action_head.py:259-261; paper Sec. 2.1).
    E[u] = 1.5 / 2.5 = 0.6, so E[tau] = (s - 0.6) / s. P(tau < 0.5) = P(u > s / 2) = 1 - (s / 2)^1.5.
    u can exceed s, so tau reaches down to (s - 1) / s = -0.001, with P(tau < 0) = 1 - s^1.5."""
    head = small_head()
    torch.manual_seed(0)
    tau = head.sample_time(400_000, device="cpu", dtype=torch.float64)
    s = 0.999
    assert abs(tau.mean().item() - (s - 0.6) / s) < 2e-3
    assert abs((tau < 0.5).double().mean().item() - (1 - (s / 2) ** 1.5)) < 3e-3
    assert (s - 1) / s <= tau.min().item() < 0.0 and tau.max().item() <= 1.0
    assert abs((tau < 0).double().mean().item() - (1 - s ** 1.5)) < 5e-4


def test_dit_cross_attention_ignores_the_padding_mask():
    """DiT.forward passes encoder_attention_mask=None to every block (cross_attention_dit.py:283-288), so a
    padded vision-language token changes the output."""
    head = small_head()
    dit = head.model
    g = torch.Generator().manual_seed(3)
    x = torch.randn(1, 5, 16, generator=g)
    vl = torch.randn(1, 7, 16, generator=g)
    vl_padded = torch.cat([torch.zeros(1, 2, 16), vl], dim=1)
    mask = torch.cat([torch.zeros(1, 2), torch.ones(1, 7)], dim=1).long()
    t = torch.tensor([250])
    with torch.no_grad():
        a = dit(hidden_states=x, encoder_hidden_states=vl, timestep=t)
        b = dit(hidden_states=x, encoder_hidden_states=vl_padded, timestep=t, encoder_attention_mask=mask)
    assert not torch.allclose(a, b, atol=1e-4)


# ---------------------------------------------------------------- the open-loop protocol

class FakeDataset:
    """Two groups (right_arm 7, right_hand 6), absolute actions, padding with the last step as upstream
    get_state_or_action does for absolute data (dataset.py:713)."""

    def __init__(self, length=53, seed=0):
        rng = np.random.default_rng(seed)
        self.trajectory_ids = np.array([0])
        self.trajectory_lengths = np.array([length])
        self.data = {"right_arm": rng.normal(size=(length, 7)), "right_hand": rng.normal(size=(length, 6))}

    def get_trajectory_index(self, traj_id):
        return 0

    def get_step_data(self, traj_id, t):
        idx = np.minimum(np.arange(t, t + 16), self.trajectory_lengths[0] - 1)
        dp = {}
        for g, arr in self.data.items():
            dp[f"action.{g}"] = arr[idx]
            dp[f"state.{g}"] = arr[[t]]
        dp[pins.LANGUAGE_KEY] = ["task"]
        return dp


class FakePolicy:
    def get_action(self, dp):
        return {k: np.sin(v) + 0.1 for k, v in dp.items() if k.startswith("action.")}


@pytest.mark.parametrize("steps", [16, 50, 53])
def test_chunked_rollout_equals_upstream_calc_mse(steps):
    from gr00t.utils.eval import calc_mse_for_single_trajectory

    ds = FakeDataset()
    ref = calc_mse_for_single_trajectory(FakePolicy(), ds, 0, modality_keys=["right_arm", "right_hand"],
                                         steps=steps, action_horizon=16, plot=False)
    roll = common.chunked_rollout(FakePolicy(), ds, 0, steps=steps, groups=("right_arm", "right_hand"))
    m = common.group_mse(roll)
    assert np.isclose(m["all"], ref, rtol=1e-12)
    assert np.isclose((7 * m["right_arm"] + 6 * m["right_hand"]) / 13, ref, rtol=1e-12)


def test_instruction_override_reaches_the_policy():
    seen = []

    class Recorder(FakePolicy):
        def get_action(self, dp):
            seen.append(dp[pins.LANGUAGE_KEY][0])
            return super().get_action(dp)

    common.chunked_rollout(Recorder(), FakeDataset(), 0, groups=("right_arm",), instruction="")
    assert seen and all(s == "" for s in seen)


def test_batched_rollout_gives_one_result_for_each_noise_sample():
    seen = []

    class Recorder(FakePolicy):
        def get_action(self, dp):
            seen.append((dp["state.right_arm"].shape, list(dp[pins.LANGUAGE_KEY])))
            return super().get_action(dp)

    ds, groups = FakeDataset(), ("right_arm", "right_hand")
    single = common.group_mse(common.chunked_rollout(FakePolicy(), ds, 0, groups=groups))
    cache = {}
    batched = common.group_mse(common.chunked_rollout(Recorder(), ds, 0, groups=groups, n_samples=3, cache=cache,
                                                      instruction="x"))
    assert len(batched) == 3 and all(m == single for m in batched)
    assert seen[0] == ((3, 1, 7), ["x", "x", "x"])
    assert len(cache) == 4                      # 53 steps: chunks at 0, 16, 32, 48
    again = common.group_mse(common.chunked_rollout(FakePolicy(), ds, 0, groups=groups, n_samples=2, cache=cache))
    assert again[0] == single


def test_merge_joins_the_shards_of_one_evaluation(tmp_path):
    from vla.gr00t_n1 import openloop

    def part(name, episodes):
        rows = [{"steps": 4, "mode": "correct", "sample": 0, "episode": e, "n_steps": 16, "n_calls": 1,
                 "mse": {"all": float(e)}} for e in episodes]
        d = {"tag": "t", "dataset": "d", "model": "m", "statistics": "model", "denoising_steps": [4], "samples": 1, "modes": ["correct"],
             "max_steps": None, "episodes": episodes, "instructions": {str(e): "i" for e in episodes},
             "wrong_instructions": {}, "rows": rows, "trace_right_arm": {},
             "work": {"shards": 1, "load_s": 1.0, "wall_s": 2.0, "policy_calls": len(episodes),
                      "chunks": len(episodes), "call_ms_median": 3.0}}
        (tmp_path / name).write_text(json.dumps(d))
        return str(tmp_path / name)

    m = openloop.merge(str(tmp_path / "all.json"), [part("a", [0, 2, 4]), part("b", [1, 3])])
    assert m["episodes"] == [0, 1, 2, 3, 4] and [r["episode"] for r in m["rows"]] == [0, 1, 2, 3, 4]
    assert m["work"]["shards"] == 2 and m["work"]["chunks"] == 5
    with pytest.raises(AssertionError):
        openloop.merge(str(tmp_path / "bad.json"), [part("c", [0, 1]), part("d", [1])])


def test_tensorboard_log_of_a_finished_run(tmp_path):
    """--from-state and --log-eval write the logged training values and the held-out MSE as TensorBoard scalars."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from vla.gr00t_n1 import finetune

    ft = tmp_path / "ft"
    ft.mkdir()
    history = [{"step": 10, "loss": 0.7, "grad_norm": 2.0, "learning_rate": 1e-5, "epoch": 0.1},
               {"step": 20, "loss": 0.2, "grad_norm": 1.0, "learning_rate": 2e-5, "epoch": 0.2},
               {"step": 20, "train_samples_per_second": 150.0}]
    (ft / "trainer_state.json").write_text(json.dumps({"global_step": 20, "log_history": history}))
    (ft / "lesson_finetune.json").write_text(json.dumps({"seed": 0, "max_memory_allocated_gib": 100.0}))
    rows = [{"mode": "correct", "mse": {"all": a}} for a in (0.1, 0.3)] + [{"mode": "empty", "mse": {"all": 9.0}}]
    (tmp_path / "res.json").write_text(json.dumps({"dataset": "cansort_heldout", "rows": rows}))
    logdir = str(tmp_path / "tb")
    finetune.from_state(str(ft), logdir)
    finetune.log_eval(str(ft), str(tmp_path / "res.json"), logdir)
    ea = EventAccumulator(logdir)
    ea.Reload()
    assert [(e.step, round(e.value, 6)) for e in ea.Scalars("train/loss")] == [(10, 0.7), (20, 0.2)]
    assert [e.value for e in ea.Scalars("perf/samples_per_s")] == [150.0]
    assert [(e.step, round(e.value, 6)) for e in ea.Scalars("eval/cansort_heldout_mse_all")] == [(20, 0.2)]


def test_tensorboard_callback_logs_each_logging_step(tmp_path):
    """The callback that finetune.py adds to the upstream trainer: loss, grad norm, learning rate, samples/s."""
    from types import SimpleNamespace

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from vla.gr00t_n1 import finetune

    cb = finetune.make_callback(tmp_path, {"seed": 0})
    args = SimpleNamespace(per_device_train_batch_size=8, gradient_accumulation_steps=2)
    state = SimpleNamespace(global_step=0)
    cb.on_train_begin(args, state, None)
    for step, loss in ((10, 0.5), (20, 0.25)):
        state.global_step = step
        cb.on_log(args, state, None, logs={"loss": loss, "grad_norm": 1.0, "learning_rate": 1e-4, "epoch": 0.1})
    cb.on_train_end(args, state, None)
    ea = EventAccumulator(str(tmp_path))
    ea.Reload()
    assert [(e.step, e.value) for e in ea.Scalars("train/loss")] == [(10, 0.5), (20, 0.25)]
    assert [e.step for e in ea.Scalars("perf/samples_per_s")] == [10, 20]
    assert ea.Tags()["tensors"] == ["settings/text_summary"]


def test_hold_baseline_repeats_the_state_of_step_t():
    from vla.gr00t_n1.baseline import HoldState

    obs = {f"state.{g}": np.full((1, d), float(i)) for i, (g, d) in
           enumerate(zip(pins.ACTION_GROUPS, (7, 7, 6, 6)))}
    act = HoldState().get_action(obs)
    for i, (g, d) in enumerate(zip(pins.ACTION_GROUPS, (7, 7, 6, 6))):
        assert act[f"action.{g}"].shape == (pins.ACTION_HORIZON, d) and (act[f"action.{g}"] == i).all()


def test_result_files_store_portable_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("GR00T_N1_ROOT", str(tmp_path / "g"))
    monkeypatch.setenv("TENSORBOARD_ROOT", str(tmp_path / "tb"))
    assert pins.portable(str(tmp_path / "g" / "runs" / "ft")) == "$GR00T_N1_ROOT/runs/ft"
    assert pins.portable(str(tmp_path / "tb" / "gr00t_n1")) == "$TENSORBOARD_ROOT/gr00t_n1"
    assert pins.portable("--max-steps") == "--max-steps"


def test_bootstrap_interval_contains_the_mean():
    m, lo, hi = common.bootstrap_mean_ci(np.arange(10.0))
    assert lo < m == 4.5 < hi


# ---------------------------------------------------------------- data split

def test_split_is_disjoint_and_ordered():
    train, held = fetch.split_indices(list(range(1000)), 100, 50)
    assert train == list(range(100)) and held == list(range(950, 1000))
    with pytest.raises(ValueError):
        fetch.split_indices(list(range(120)), 100, 50)


@pytest.mark.skipif(not (pins.root() / "MANIFEST.json").exists(), reason="run install_env.sh first")
def test_split_folders_hold_only_their_episodes():
    manifest = json.loads((pins.root() / "MANIFEST.json").read_text())
    for name in ("train", "heldout"):
        lines = (pins.split_dir(name) / "meta" / "episodes.jsonl").read_text().splitlines()
        ids = [json.loads(ln)["episode_index"] for ln in lines]
        assert ids == manifest["split"][name]
        parquet = sorted(p.name for p in (pins.split_dir(name) / "data" / "chunk-000").iterdir())
        assert parquet == [f"episode_{i:06d}.parquet" for i in ids]
    assert not set(manifest["split"]["train"]) & set(manifest["split"]["heldout"])


# ---------------------------------------------------------------- the real model (GPU)

def has_gpu_and_weights() -> bool:
    return (torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (8, 0)
            and (pins.model_dir() / "model.safetensors").exists())


@pytest.mark.skipif(not has_gpu_and_weights(), reason="needs an Ampere or newer GPU and the weights")
def test_real_model_chunk_shapes_and_our_sampler(tmp_path):
    res = flow_euler.check_real_head(str(tmp_path / "check.json"), steps=(1, 4), seeds=(0,))
    assert res["backbone_dim"] == 1536
    assert res["max_abs_diff_all"] == 0.0


@pytest.mark.skipif(not has_gpu_and_weights(), reason="needs an Ampere or newer GPU and the weights")
def test_row_of_a_batched_call_equals_a_single_call():
    """Row 0 of a batch of copies gets the noise of a single call (same seed, first numbers of the same draw)."""
    policy = common.load_policy()
    dp = common.load_dataset(pins.demo_dir(), policy).get_step_data(0, 0)
    common.seed_all(0)
    one = policy.get_action(dict(dp))
    common.seed_all(0)
    many = policy.get_action(common.batch_obs(dp, 8))
    for k, v in one.items():
        assert many[k].shape == (8,) + v.shape
        assert np.abs(many[k][0] - v).max() <= BATCH_TOL


FT_META = pins.root() / "runs" / "main" / "ft" / "seed0" / "experiment_cfg" / "metadata.json"


@pytest.mark.skipif(not FT_META.exists(), reason="no post-trained checkpoint yet")
def test_train_statistics_equal_the_metadata_of_the_post_trained_model():
    """--stats cansort_train gives the base weights exactly the statistics that post-training stores."""
    from vla.gr00t_n1 import openloop

    meta = common.load_dataset(openloop.dataset_path("cansort_train")).metadata.model_dump(mode="json")
    assert meta == json.loads(FT_META.read_text())[pins.EMBODIMENT_TAG]


# ---------------------------------------------------------------- results files

@pytest.mark.skipif(not (RESULTS / "summary.json").exists(), reason="no results yet")
def test_summary_is_recomputed_from_the_raw_results():
    from vla.gr00t_n1 import report

    stored = json.loads((RESULTS / "summary.json").read_text())
    fresh = report.summarize(RESULTS)
    assert json.dumps(stored, sort_keys=True) == json.dumps(fresh, sort_keys=True)
