"""The losses against independent computations: finite differences, hand-made cases and the cookbook's own code."""

import math

import pytest
import torch

import losses

OLD = torch.tensor([[0.2, 0.5, 0.05]], dtype=torch.float64).log()
ADV = torch.tensor([[0.7, -0.4, 1.0]], dtype=torch.float64)
MASK = torch.ones(1, 3, dtype=torch.float64)


@pytest.fixture(autouse=True)
def double_precision():
    """Finite differences need float64. The old default comes back for the other test files."""
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


def value(kind, logp, **params):
    loss = {"type": kind, kind.removeprefix("LOSS_TYPE_").lower() + "_params": params}
    return losses.policy_loss(loss, logp, {"mask": MASK, "old": OLD, "adv": ADV, "ref": OLD})[0]


def push(kind, prob, **params):
    """-dL/dlogp by autograd."""
    logp = torch.tensor([prob]).log().requires_grad_()
    value(kind, logp, **params).backward()
    return -logp.grad[0]


CASES = [("LOSS_TYPE_GRPO", {}), ("LOSS_TYPE_GRPO", {"beta": 0.3}), ("LOSS_TYPE_PPO", {}), ("LOSS_TYPE_DRO", {"beta": 0.5}),
         ("LOSS_TYPE_IMPORTANCE_SAMPLING", {}), ("LOSS_TYPE_DPPO", {}),
         ("LOSS_TYPE_GRPO", {"ratio_type": losses.RATIO_SEQUENCE})]


@pytest.mark.parametrize("kind,params", CASES)
def test_gradient_matches_finite_differences(kind, params):
    prob, h = [0.21, 0.48, 0.055], 1e-6
    auto = push(kind, prob, **params)
    for i in range(3):
        up, down = torch.tensor([prob]).log(), torch.tensor([prob]).log()
        up[0, i] += h
        down[0, i] -= h
        assert -(value(kind, up, **params) - value(kind, down, **params)) / (2 * h) == pytest.approx(float(auto[i]), abs=1e-6)


def test_on_policy_every_loss_gives_the_advantage():
    # At r = 1 all six policy losses push each token with its advantage. GRPO divides by B x T = 3 (fixed horizon).
    prob = OLD.exp()[0].tolist()
    for kind, params, scale in (("GRPO", {}, 1 / 3), ("PPO", {}, 1), ("CISPO", {}, 1), ("DRO", {"beta": 0.5}, 1),
                                ("IMPORTANCE_SAMPLING", {}, 1), ("DPPO", {}, 1)):
        got = push("LOSS_TYPE_" + kind, prob, **params)
        assert torch.allclose(got, ADV[0] * scale, atol=1e-12), kind


def test_clipping_stops_only_the_direction_of_the_advantage():
    # token 0: A > 0 and r = 2 -> stopped. token 1: A < 0 and r = 1.6 -> the push stays, it brings the token back.
    got = push("LOSS_TYPE_PPO", [0.4, 0.8, 0.05])
    assert got[0] == 0 and got[1] == pytest.approx(1.6 * -0.4) and got[2] == pytest.approx(1.0)
    low = push("LOSS_TYPE_PPO", [0.1, 0.3, 0.05])        # r = 0.5 with A > 0 keeps its push; r = 0.6 with A < 0 stops
    assert low[0] == pytest.approx(0.5 * 0.7) and low[1] == 0


def test_cispo_keeps_a_gradient_where_ppo_has_none():
    got = push("LOSS_TYPE_CISPO", [0.9, 0.5, 0.05], clip_high_threshold=2.0)
    assert got[0] == pytest.approx(2.0 * 0.7)


def test_dppo_measures_the_move_in_probability():
    # token 2: 0.05 -> 0.19 is r = 3.8 but a move of 0.14 < 0.15: it still trains. token 0: 0.2 -> 0.36 moved 0.16: dropped.
    got = push("LOSS_TYPE_DPPO", [0.36, 0.5, 0.19])
    assert got[0] == 0 and got[2] == pytest.approx(3.8)


def test_aggregations_on_two_lengths():
    per_token = torch.ones(2, 6)
    mask = torch.tensor([[1.0] * 2 + [0.0] * 4, [1.0] * 6])
    per_token[0] = 3.0
    get = lambda kind: float(losses.aggregate(per_token, mask, losses.AGG + kind))  # noqa: E731
    assert get("FIXED_HORIZON") == pytest.approx((3 * 2 + 6) / 12)
    assert get("TOKEN_MEAN") == pytest.approx((3 * 2 + 6) / 8)
    assert get("SEQUENCE_MEAN") == pytest.approx((3 + 1) / 2)


@pytest.mark.parametrize("kind", ["FIXED_HORIZON", "TOKEN_MEAN", "SEQUENCE_MEAN"])
def test_micro_batches_add_up(kind):
    torch.manual_seed(0)
    per_token, mask = torch.rand(5, 7), (torch.rand(5, 7) > 0.4).double()
    mask[:, 0] = 1
    totals = losses.Totals.of(mask)
    whole = losses.aggregate(per_token, mask, losses.AGG + kind)
    parts = sum(losses.aggregate(per_token[i:i + 2], mask[i:i + 2], losses.AGG + kind, totals) for i in range(0, 5, 2))
    assert float(parts) == pytest.approx(float(whole))


def test_sequence_ratio_is_the_geometric_mean():
    logp = torch.tensor([[0.1, 0.6, 0.2]]).log()
    ratio = losses.importance_ratio(logp, OLD, MASK, sequence=True)
    product = (0.1 / 0.2) * (0.6 / 0.5) * (0.2 / 0.05)
    assert torch.allclose(ratio, torch.full((1, 3), product ** (1 / 3)))


def test_metrics_count_the_stopped_tokens():
    logp = torch.tensor([[0.4, 0.3, 0.05]]).log()
    _, metrics = losses.policy_loss({"type": "LOSS_TYPE_PPO"}, logp, {"mask": MASK, "old": OLD, "adv": ADV})
    assert metrics["loss/clip/high_fraction"] == pytest.approx(1 / 3)
    assert metrics["loss/clip/low_fraction"] == pytest.approx(1 / 3)
    assert metrics["loss/ratio/mean"] == pytest.approx((2.0 + 0.6 + 1.0) / 3)


def test_reference_kl_is_an_unbiased_kl():
    # E_{x ~ p}[exp(d) - d - 1] = KL(p || q) for d = log q - log p, summed over a small vocabulary.
    p, q = torch.tensor([0.5, 0.3, 0.2]), torch.tensor([0.2, 0.2, 0.6])
    estimate = float((p * losses.kl_reference(p.log(), q.log())).sum())
    assert estimate == pytest.approx(sum(a * math.log(a / b) for a, b in zip(p.tolist(), q.tolist())))
