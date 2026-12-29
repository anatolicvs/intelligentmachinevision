"""The functions of the seven interactive notebooks against PyTorch autograd, this lesson's losses and the cookbook."""

import importlib.util
import math
import pathlib
import sys

import numpy as np
import pytest
import torch

import losses
from post_training_cookbook.dpo.loss import make_dpo_loss
from post_training_cookbook.grpo.samples import compute_group_advantages
from post_training_cookbook.mopd.distill import Completion
from post_training_cookbook.mopd.distill import token_advantages as cookbook_token_advantages
from post_training_cookbook.overlong import compute_overlong_penalty
from post_training_cookbook.samples import build_cross_entropy_sample

FOLDER = pathlib.Path(__file__).resolve().parents[3] / "interactive_math" / "post_training"


def notebook(stem: str):
    """Import the module-level functions of a marimo notebook. No cell runs."""
    pytest.importorskip("marimo")
    name = "nb_" + stem
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, FOLDER / f"{stem}.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def test_slots_equal_the_payload_of_the_cookbook():
    nb = notebook("01_sft_masked_cross_entropy")
    tokens = list(range(100, 107))
    sample = build_cross_entropy_sample(tokens, [0.0] * 3 + [1.0] * 4)
    rows = sample["loss_fn_inputs"]
    for (source, target, weight), x, y, w in zip(nb.slots(3, 4), tokens[:-1], rows["target_tokens"]["data"], rows["weights"]["data"]):
        assert (tokens[source], tokens[target], weight) == (x, y, w)


def test_cross_entropy_gradient():
    nb, logits = notebook("01_sft_masked_cross_entropy"), torch.tensor([0.3, -1.2, 2.0, 0.1], dtype=torch.float64, requires_grad=True)
    (-0.7 * logits.log_softmax(0)[1]).backward()
    assert np.allclose(nb.ce_grad(logits.detach().numpy(), 1, 0.7), logits.grad.numpy())


def test_first_lora_step():
    nb, rng = notebook("02_lora"), np.random.default_rng(0)
    G, A = torch.tensor(rng.normal(size=(5, 7))), torch.tensor(rng.normal(size=(2, 7)), requires_grad=True)
    B, eta, scale = torch.zeros(5, 2, dtype=torch.float64, requires_grad=True), 0.1, 1.5
    (G * (scale * B @ A)).sum().backward()                       # a loss with dL/dW' = G
    with torch.no_grad():
        delta = scale * (B - eta * B.grad) @ (A - eta * A.grad)
    assert np.allclose(nb.first_step_delta(G.numpy(), A.detach().numpy(), eta, scale), delta.numpy())


def test_dpo_against_the_cookbook():
    nb = notebook("03_dpo_preference_margin")
    for chosen, rejected, beta, eps in ((1.0, -2.0, 0.1, 0.0), (-3.0, 1.5, 0.5, 0.1)):
        leaves = [torch.tensor([v], requires_grad=True) for v in (chosen, rejected)]
        loss = make_dpo_loss([0.0, 0.0], [[1.0], [1.0]], beta=beta, label_smoothing=eps)(leaves)
        loss.backward()
        assert nb.dpo_loss(chosen, rejected, beta, eps) == pytest.approx(float(loss), abs=1e-6)
        assert nb.dpo_grads(chosen, rejected, beta, eps) == pytest.approx([float(x.grad) for x in leaves], abs=1e-6)


def test_group_advantages_and_length_penalty():
    nb = notebook("04_grpo_group_advantage")
    rewards = [1.0, 0.0, 0.0, 1.0, 0.4]
    assert np.allclose(nb.group_advantages(rewards), compute_group_advantages(rewards).values)
    for length in (100, 600, 700, 768):
        assert nb.overlong_penalty(length, 768, 96, 1.0) == pytest.approx(compute_overlong_penalty(length, 768, 96, 1.0))
    assert nb.p_no_signal(0.3, 8) == pytest.approx(0.3**8 + 0.7**8)


@pytest.mark.parametrize("name,kind,params", [
    ("is", "LOSS_TYPE_IMPORTANCE_SAMPLING", {}), ("ppo", "LOSS_TYPE_PPO", {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2}),
    ("cispo", "LOSS_TYPE_CISPO", {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2}), ("dro", "LOSS_TYPE_DRO", {"beta": 0.05}),
    ("dppo", "LOSS_TYPE_DPPO", {"delta_low": 0.15, "delta_high": 0.15})])
def test_push_of_every_policy_loss(name, kind, params):
    nb = notebook("05_policy_loss_variants")
    for p, old, adv in ((0.5, 0.3, 0.6), (0.2, 0.3, 0.6), (0.2, 0.5, -0.4), (0.33, 0.3, -0.4), (0.12, 0.01, 1.0)):
        logp = torch.tensor([[p]], dtype=torch.float64).log().requires_grad_()
        batch = {"mask": torch.ones(1, 1, dtype=torch.float64), "old": torch.tensor([[old]], dtype=torch.float64).log(),
                 "adv": torch.tensor([[adv]], dtype=torch.float64)}
        key = kind.removeprefix("LOSS_TYPE_").lower() + "_params"
        losses.policy_loss({"type": kind, key: params}, logp, batch)[0].backward()
        assert nb.push(name, p, old, adv, 0.8, 1.2, 0.05, 0.15) == pytest.approx(-float(logp.grad), abs=1e-9)


def test_weight_of_one_token():
    nb, lengths, padded = notebook("05_policy_loss_variants"), [3, 9], 12
    mask = torch.zeros(2, padded)
    for row, n in enumerate(lengths):
        mask[row, :n] = 1
    for kind in ("FIXED_HORIZON", "TOKEN_MEAN", "SEQUENCE_MEAN"):
        per_token = torch.ones(2, padded, requires_grad=True)
        losses.aggregate(per_token, mask, losses.AGG + kind).backward()
        assert nb.token_weight(kind, lengths, padded) == pytest.approx([float(per_token.grad[0, 0]), float(per_token.grad[1, 0])])


def test_distillation_signal_and_gradient():
    nb = notebook("06_distillation_kl")
    student, teacher = [-0.2, -3.0, -9.0], [-0.5, -1.0, -1.0]
    expected = cookbook_token_advantages(Completion("d", [1], [2, 3, 4], student, teacher), kl_coef=1.0, clip=5.0)
    assert np.allclose(nb.token_advantages(student, teacher, 1.0, 5.0), expected)
    logits, q = torch.tensor([0.4, -0.3, 1.1], dtype=torch.float64, requires_grad=True), torch.tensor([0.6, 0.3, 0.1], dtype=torch.float64)
    logp = logits.log_softmax(0)
    (logp.exp() * (logp - q.log())).sum().backward()
    assert np.allclose(nb.reverse_kl_grad(logits.detach().numpy(), q.numpy()), logits.grad.numpy())


def test_sequence_ratio_moments():
    nb, T, sigma = notebook("07_multi_turn_stale_policies"), 20, 0.4
    torch.manual_seed(0)
    logs = sigma * torch.randn(200_000, T, dtype=torch.float64) - sigma**2 / 2      # E[r] = 1 for each token
    ratio = losses.importance_ratio(logs, torch.zeros_like(logs), torch.ones_like(logs), sequence=True)[:, 0].log()
    mean, variance = nb.gspo_log_ratio_moments(T, sigma)
    assert mean == pytest.approx(float(ratio.mean()), abs=6 * math.sqrt(variance / 200_000))      # six standard errors
    assert variance == pytest.approx(float(ratio.var()), rel=0.02)
