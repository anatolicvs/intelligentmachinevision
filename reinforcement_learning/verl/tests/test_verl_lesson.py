"""Tests of the verl lesson (ours). CPU only, no network.

Three groups:
  1. hand values: the GRPO, RLOO and PPO-clip numbers of the toy batch, computed again by hand in plain torch;
  2. upstream text: the toy takes verl's functions from the source text at the pinned commit (the clone
     third_party/verl or $VERL_ROOT/src). These tests skip without that text;
  3. the installed verl package: the toy against the real import, the GDPO fix, the scorers. These skip
     without verl (they run in the verl environment of the lesson).

Run from the repository root:

    pixi run --frozen -e pora python -m pytest -q reinforcement_learning/verl/tests
    $IMV_DATA/verl/venv/bin/python -m pytest -q reinforcement_learning/verl/tests     # all groups
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from reinforcement_learning.verl import gsm8k_eval, gsm8k_rewards, serve_bench, toy_core_algos as toy

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
PATCH = HERE / "env" / "gdpo_v1_reward_keys.patch"
HAS_VERL = importlib.util.find_spec("verl") is not None and importlib.util.find_spec("tensordict") is not None
needs_verl = pytest.mark.skipif(not HAS_VERL, reason="needs the verl environment of the lesson")


def upstream_text(rel: str) -> str | None:
    """A file of verl at the pinned commit: from the clone (git show) or from $VERL_ROOT/src."""
    clone = REPO / "third_party" / "verl"
    if (clone / ".git").exists():
        out = subprocess.run(["git", "-C", str(clone), "show", f"{toy.VERL_COMMIT}:{rel}"], capture_output=True,
                             text=True)
        if out.returncode == 0:
            return out.stdout
    root = Path(os.environ.get("VERL_ROOT", Path(os.environ.get("IMV_DATA", Path.home() / "imv_data")) / "verl"))
    src = root / "src"
    if (src / ".commit").is_file() and (src / ".commit").read_text().strip() == toy.VERL_COMMIT:
        return (src / rel).read_text()
    return None


SOURCES = {k: upstream_text(v) for k, v in toy.FILES.items()}
needs_upstream = pytest.mark.skipif(any(v is None for v in SOURCES.values()),
                                    reason="needs verl at the pinned commit (third_party/verl or $VERL_ROOT/src)")


@pytest.fixture(scope="module")
def fn():
    return toy.load(SOURCES)


# --- 1. hand values ----------------------------------------------------------------------------------------
def test_hand_batch_shapes_and_masks():
    b = toy.hand_batch()
    assert b["mask"].shape == (8, 5)
    assert b["mask"].sum(1).tolist() == [3, 5, 2, 4, 4, 4, 3, 5]
    # the reward sits on the last answer token
    assert b["token_rewards"].sum(1).tolist() == b["rewards"].tolist()
    assert b["token_rewards"][1, 4] == 0 and b["token_rewards"][0, 2] == 1


def hand_grpo(rewards, groups=2, eps=1e-6):
    r = rewards.view(groups, -1)
    return ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + eps)).flatten()


def hand_pg_token_mean(old, new, adv, mask, clip=0.2, clip_c=3.0):
    """PPO clip with dual clip (Ye et al. 2019), token mean over the batch, written out from the formulas."""
    ratio = torch.exp(new - old)
    a = adv[:, None].expand_as(ratio)
    surr = torch.maximum(-a * ratio, -a * ratio.clamp(1 - clip, 1 + clip))
    surr = torch.where(a < 0, torch.minimum(surr, -a * clip_c), surr)
    return float((surr * mask).sum() / mask.sum())


# --- 2. upstream text --------------------------------------------------------------------------------------
@needs_upstream
def test_extracted_functions_have_no_decorators_and_run(fn):
    for name in toy.FUNCTIONS["core_algos"] + toy.FUNCTIONS["rollout_corr"]:
        assert callable(getattr(fn, name)), name


@needs_upstream
def test_grpo_advantage_hand_values(fn):
    b = toy.hand_batch()
    adv, ret = fn.compute_grpo_outcome_advantage(b["token_rewards"], b["mask"], b["index"])
    s3 = 1 / np.sqrt(1 / 3)                       # group p0: mean 0.5, sample std sqrt(1/3)
    want = [0.5 * s3, -0.5 * s3, -0.5 * s3, 0.5 * s3, 0.5, 0.5, 0.5, -1.5]
    np.testing.assert_allclose(adv[:, 0].numpy(), want, atol=1e-5)
    np.testing.assert_allclose(adv[:, 0].numpy(), hand_grpo(b["rewards"]).numpy(), atol=1e-6)
    # the advantage is the same on every answer token and 0 on padding
    assert torch.equal(adv, ret)
    assert torch.all(adv * (1 - b["mask"]) == 0)
    assert torch.allclose(adv[3, :4], adv[3, 0].expand(4))


@needs_upstream
def test_dr_grpo_and_rloo_hand_values(fn):
    b = toy.hand_batch()
    dr, _ = fn.compute_grpo_outcome_advantage(b["token_rewards"], b["mask"], b["index"], norm_adv_by_std_in_grpo=False)
    np.testing.assert_allclose(dr[:, 0].numpy(), [0.5, -0.5, -0.5, 0.5, 0.25, 0.25, 0.25, -0.75], atol=1e-6)
    rloo, _ = fn.compute_rloo_outcome_advantage(b["token_rewards"], b["mask"], b["index"])
    # RLOO: own reward minus the mean of the other three answers
    want = [1 - 1 / 3, 0 - 2 / 3, 0 - 2 / 3, 1 - 1 / 3, 1 - 2 / 3, 1 - 2 / 3, 1 - 2 / 3, 0 - 1]
    np.testing.assert_allclose(rloo[:, 0].numpy(), want, atol=1e-6)


@needs_upstream
def test_policy_loss_equals_the_formula(fn):
    b = toy.hand_batch()
    adv, _ = fn.compute_grpo_outcome_advantage(b["token_rewards"], b["mask"], b["index"])
    loss, metrics = fn.compute_policy_loss_vanilla(b["old"], b["new"], adv, b["mask"], loss_agg_mode="token-mean",
                                                   config=toy.ActorStub(clip_ratio=0.2, clip_ratio_c=3.0))
    assert float(loss) == pytest.approx(hand_pg_token_mean(b["old"], b["new"], adv[:, 0], b["mask"]), abs=1e-6)
    # 4 tokens at position 2 (ratio 1.35) and 3 tokens at position 4 (ratio 4.48) of 30 tokens leave the clip range
    # with the sign that clips; tokens with ratio 4.48 and a negative advantage hit the dual-clip bound 3.
    assert 0 < metrics["actor/pg_clipfrac"] < 1
    assert metrics["actor/pg_clipfrac_lower"] == pytest.approx(2 / 30, abs=1e-6)


@needs_upstream
def test_loss_aggregation_modes_differ_by_length_weighting(fn):
    out = toy.run_toy(fn)
    a, b, c = (out[f"pg_loss[{m}]"] for m in ("token-mean", "seq-mean-token-mean", "seq-mean-token-sum-norm"))
    assert len({round(a, 6), round(b, 6), round(c, 6)}) == 3


@needs_upstream
def test_k3_kl_and_tis_weights_by_hand(fn):
    b = toy.hand_batch()
    m = b["mask"]
    d = b["ref"] - b["new"]
    k3 = (torch.exp(d) - d - 1) * m
    assert float(fn.verl_F.masked_mean(fn.kl_penalty(b["new"], b["ref"], "low_var_kl"), m)) == pytest.approx(
        float(k3.sum() / m.sum()), abs=1e-6)
    w, metrics = fn.compute_rollout_correction_weights(b["old"] - b["rollout"], m, rollout_is="token",
                                                       rollout_is_threshold=2.0)
    want = torch.exp(b["old"] - b["rollout"]).clamp(max=2.0) * m
    assert torch.allclose(w, want, atol=1e-6)
    assert metrics["rollout_is_max"] == pytest.approx(2.0)


def apply_patch(tmp_path: Path) -> Path | None:
    """The upstream files with env/gdpo_v1_reward_keys.patch applied, in tmp_path."""
    rels = ["verl/trainer/ppo/core_algos.py", "verl/trainer/ppo/v1/trainer_base.py"]
    texts = [upstream_text(r) for r in rels]
    if any(t is None for t in texts) or shutil.which("patch") is None:
        return None
    for rel, text in zip(rels, texts):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    out = subprocess.run(["patch", "-p1", "--quiet", "-i", str(PATCH)], cwd=tmp_path, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    return tmp_path


def gdpo_inputs():
    b = toy.hand_batch()
    acc = np.array([1, 0, 0, 1, 1, 1, 1, 0], np.float32)
    fmt = np.array([1, 1, 0, 0, 1, 1, 1, 1], np.float32)
    cfg = {"gdpo_reward_keys": ["accuracy_reward", "format_reward"]}
    non_tensor = {"uid": b["index"], "accuracy_reward": acc, "format_reward": fmt}
    batch = {"response_mask": b["mask"]}           # V1 trainer: no "prompts", no "attention_mask"
    return b, acc, fmt, cfg, non_tensor, batch


class Batch(dict):
    def keys(self):
        return list(super().keys())


@needs_upstream
def test_upstream_gdpo_fails_on_a_v1_batch(fn):
    """The bug that env/gdpo_v1_reward_keys.patch fixes: GDPO indexes batch["prompts"], which V1 never fetches."""
    b, _, _, cfg, non_tensor, batch = gdpo_inputs()
    with pytest.raises(KeyError, match="prompts"):
        fn.compute_gdpo_outcome_advantage(b["token_rewards"], b["mask"], b["index"], config=cfg,
                                          non_tensor_batch=non_tensor, batch=Batch(batch))


@needs_upstream
def test_patched_gdpo_equals_the_definition(tmp_path):
    root = apply_patch(tmp_path)
    if root is None:
        pytest.skip("needs the upstream text and the patch tool")
    sources = dict(SOURCES, core_algos=(root / "verl/trainer/ppo/core_algos.py").read_text())
    fn = toy.load(sources)
    b, acc, fmt, cfg, non_tensor, batch = gdpo_inputs()
    adv, _ = fn.compute_gdpo_outcome_advantage(b["token_rewards"], b["mask"], b["index"], config=cfg,
                                               non_tensor_batch=non_tensor, batch=Batch(batch))
    # GDPO: normalize each reward in its group, add, whiten over all answer tokens (masked_whiten)
    per = sum(hand_grpo(torch.tensor(r)) for r in (acc, fmt))
    tok = per[:, None] * b["mask"]
    mean = tok.sum() / b["mask"].sum()
    var = (((tok - mean) ** 2) * b["mask"]).sum() / b["mask"].sum() * b["mask"].sum() / (b["mask"].sum() - 1)
    want = (tok - mean) / torch.sqrt(var + 1e-8) * b["mask"]
    assert torch.allclose(adv, want, atol=1e-5)
    # the patched trainer reads the reward keys from extra_fields["reward_extra_info"]
    text = (root / "verl/trainer/ppo/v1/trainer_base.py").read_text()
    assert 'select_fields=["extra_fields"]' in text and "reward_extra_info" in text


# --- 3. the installed verl package -------------------------------------------------------------------------
@needs_verl
@needs_upstream
def test_toy_equals_the_installed_verl(fn):
    from verl.trainer.ppo import core_algos
    from verl.utils.tensor import torch_functional as verl_F

    b = toy.hand_batch()
    a1, _ = fn.compute_grpo_outcome_advantage(b["token_rewards"], b["mask"], b["index"])
    a2, _ = core_algos.compute_grpo_outcome_advantage(b["token_rewards"], b["mask"], b["index"])
    assert torch.equal(a1, a2)
    gen = torch.Generator().manual_seed(0)
    x, m = torch.randn(6, 9, generator=gen), (torch.rand(6, 9, generator=gen) > 0.3).float()
    assert torch.equal(fn.verl_F.masked_whiten(x, m), verl_F.masked_whiten(x, m))
    for mode in ("token-mean", "seq-mean-token-mean", "seq-mean-token-sum-norm"):
        assert torch.equal(fn.agg_loss(x, m, mode), core_algos.agg_loss(x, m, mode))


@needs_verl
def test_two_rewards_split_correctness_and_format():
    ok = "Step 1: 3 + 4 = 7.\n#### 7"
    late = "#### 7\nSo the answer is 7."
    wrong = "The answer is 8.\n#### 8"
    assert gsm8k_rewards.compute_score("openai/gsm8k", ok, "7") == {"score": 2.0, "accuracy_reward": 1.0,
                                                                   "format_reward": 1.0}
    assert gsm8k_rewards.compute_score("openai/gsm8k", late, "7")["format_reward"] == 0.0
    assert gsm8k_rewards.compute_score("openai/gsm8k", late, "7")["accuracy_reward"] == 1.0
    assert gsm8k_rewards.compute_score("openai/gsm8k", wrong, "7")["score"] == 1.0


@needs_verl
def test_eval_scores_use_verl_scorer():
    s = gsm8k_eval.score_texts(["so #### 1,234", "it is 12", "#### 5", "#### 7\nSo it is 7."], ["1234", "12", "6", "7"])
    # verl's flexible score compares the raw last number: "1,234" and "7." do not equal the reference text
    assert s == {"strict": [1, 0, 0, 1], "flexible": [0, 1, 0, 0], "last_number": [1, 1, 0, 1], "format": [1, 0, 1, 0]}


def test_normalize_number():
    n = gsm8k_rewards.normalize_number
    assert n("1,234.") == "1234" and n("$5") == "5" and n("-3.5") == "-3.5" and n(".") is None and n(None) is None


# --- plain helpers -----------------------------------------------------------------------------------------
def test_format_reward_cases():
    f = gsm8k_rewards.format_reward
    assert f("work\n#### 42") == 1.0
    assert f("work\n#### -3.5 ") == 1.0
    assert f("work\n#### 1,000.") == 1.0
    assert f("#### 42 apples") == 0.0
    assert f("The answer is 42") == 0.0
    assert gsm8k_rewards.REWARD_KEYS == ("accuracy_reward", "format_reward")


def test_eval_helpers_keep_paths_out():
    assert gsm8k_eval.public_model_name("Qwen/Qwen2.5-1.5B-Instruct") == "Qwen/Qwen2.5-1.5B-Instruct"
    assert gsm8k_eval.public_model_name("/a/b/runs/main/hf/grpo/") == "local:hf/grpo"
    ci = gsm8k_eval.mean_ci([1.0, 0.0, 1.0, 1.0])
    assert ci["mean"] == 0.75 and ci["n"] == 4 and ci["ci95_normal"][0] < 0.75 < ci["ci95_normal"][1]


def test_prometheus_parser_sums_labels():
    text = "\n".join([
        "# HELP vllm:prompt_tokens_total Number of prefill tokens processed.",
        'vllm:prompt_tokens_total{engine="0",model_name="m"} 100.0',
        'vllm:prompt_tokens_total{engine="1",model_name="m"} 50.0',
        'vllm:prefix_cache_hits_total{engine="0",model_name="m"} 30.0',
        'vllm:time_to_first_token_seconds_bucket{le="0.1",model_name="m"} 3.0',
        'vllm:time_to_first_token_seconds_sum{model_name="m"} 1.5',
        "python_gc_objects_collected_total 9",
    ])
    got = serve_bench.parse_metrics(text)
    assert got == {"vllm:prompt_tokens_total": 150.0, "vllm:prefix_cache_hits_total": 30.0,
                   "vllm:time_to_first_token_seconds_sum": 1.5}


def test_slurm_script_is_public_and_valid():
    script = REPO / "slurms" / "verl_gsm8k.sh"
    text = script.read_text()
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    # an absolute data path would start at a line start, a space, a quote, "=" or ":"; $VAR/data/ is fine
    assert not re.search(r"""(^|[\s'"=:])/data/|module load""", text, flags=re.I | re.M)
    assert "ray start --head" in text and "srun --overlap" in text
    # a bare `wait` also waits for the GPU sampler of the job, which never ends
    assert not re.search(r"^\s*wait\s*(;|$)", text, flags=re.M)
    assert "impl_backend=triton" in text


def test_patch_touches_only_two_files():
    files = re.findall(r"^\+\+\+ b/(\S+)", PATCH.read_text(), flags=re.M)
    assert files == ["verl/trainer/ppo/core_algos.py", "verl/trainer/ppo/v1/trainer_base.py"]


def test_pins_file_matches_the_commit():
    pins = json.loads((HERE / "env" / "pins.json").read_text())
    assert pins["verl_commit"] == toy.VERL_COMMIT
    assert pins["packages"]["vllm"] == "0.34.0" and pins["packages"]["torch"].startswith("2.14.0")
