"""reference.py (ours, plain PyTorch) against the OpenRLHF functions of commit 83b31ec, on hand-made batches.

Needs torch and a local OpenRLHF source (third_party/OpenRLHF or $OPENRLHF_ROOT/src). Run with the lesson venv:
    $OPENRLHF_ROOT/venv/bin/python -m pytest -q reinforcement_learning/openrlhf/tests
"""

import pytest

torch = pytest.importorskip("torch")

import reference as ref  # noqa: E402
import upstream as up  # noqa: E402
from conftest import upstream_source  # noqa: E402

SRC = upstream_source()
pytestmark = pytest.mark.skipif(SRC is None, reason="no local OpenRLHF source")


@pytest.fixture(scope="module")
def U():
    return up.load(SRC)


@pytest.fixture
def batch():
    """4 answers of 2 prompts (n = 2), right padded to 5 tokens, with policy and reference log-probs."""
    g = torch.Generator().manual_seed(0)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.float32)
    logp = -torch.rand(4, 5, generator=g) * 3
    logp_ref = logp + 0.3 * torch.randn(4, 5, generator=g)
    r = torch.tensor([1.0, -0.5, 2.0, 0.25])
    values = torch.randn(4, 5, generator=g)
    return mask, logp, logp_ref, r, values


def test_bradley_terry_and_logexp(U):
    c, r = torch.tensor([2.0, 0.1, -1.0]), torch.tensor([1.0, 0.3, -3.0])
    assert torch.allclose(ref.bradley_terry_loss(c, r), U["PairWiseLoss"]()(c, r))
    m = torch.tensor([0.5, 0.0, 1.0])
    assert torch.allclose(ref.bradley_terry_loss(c, r, m), U["PairWiseLoss"]()(c, r, m))
    # log(1 + exp(r_r - r_c)) is the same function: -log sigma(x) = log(1 + exp(-x))
    assert torch.allclose(U["LogExpLoss"]()(c, r), U["PairWiseLoss"]()(c, r))
    # by hand: -log sigma(1) = 0.31326
    assert ref.bradley_terry_loss(torch.tensor([1.0]), torch.tensor([0.0])).item() == pytest.approx(0.313262, abs=1e-6)


@pytest.mark.parametrize("ls,ipo", [(0.0, False), (0.1, False), (0.0, True)])
def test_dpo_cdpo_ipo(U, ls, ipo):
    pc, pr = torch.tensor([-10.0, -20.0]), torch.tensor([-12.0, -19.0])
    rc, rr = torch.tensor([-11.0, -20.5]), torch.tensor([-11.5, -19.2])
    ours = ref.dpo_loss(pc, pr, rc, rr, beta=0.1, label_smoothing=ls, ipo=ipo)
    theirs = U["DPOLoss"](beta=0.1, label_smoothing=ls, ipo=ipo)(pc, pr, rc, rr)
    for a, b in zip(ours, theirs):
        assert torch.allclose(a, b)


def test_dpo_by_hand():
    # h = (-1 - -2) - (-1.5 - -1.5) = 1, beta = 0.5: loss = -log sigma(0.5) = 0.474077
    loss, cr, rr = ref.dpo_loss(torch.tensor([-1.0]), torch.tensor([-2.0]), torch.tensor([-1.5]), torch.tensor([-1.5]), 0.5)
    assert loss.item() == pytest.approx(0.474077, abs=1e-6)
    assert cr.item() == pytest.approx(0.25) and rr.item() == pytest.approx(-0.25)


@pytest.mark.parametrize("name", ["k1", "k2", "k3"])
def test_kl_estimators(U, batch, name):
    _, logp, logp_ref, _, _ = batch
    ours = getattr(ref, f"kl_{name}")(logp, logp_ref)
    assert torch.allclose(ours, U["compute_approx_kl"](logp, logp_ref, kl_estimator=name))


def test_kl_estimators_unbiased_for_sampled_tokens():
    # Two categorical distributions; sample from p: E[k1] = E[k3] = KL(p || q); k2 is biased but close.
    torch.manual_seed(0)
    p = torch.tensor([0.5, 0.3, 0.2])
    q = torch.tensor([0.4, 0.4, 0.2])
    kl = float((p * (p / q).log()).sum())
    x = torch.multinomial(p, 400000, replacement=True)
    lp, lq = p.log()[x], q.log()[x]
    assert ref.kl_k1(lp, lq).mean().item() == pytest.approx(kl, rel=0.05)
    assert ref.kl_k3(lp, lq).mean().item() == pytest.approx(kl, rel=0.05)
    assert (ref.kl_k3(lp, lq) >= 0).all() and (ref.kl_k2(lp, lq) >= 0).all()


def test_token_rewards_match_compute_reward(U, batch):
    mask, logp, logp_ref, r, _ = batch
    kl = ref.kl_k1(logp, logp_ref)
    ours = ref.token_rewards(r, kl, 0.05, mask)
    theirs = U["compute_reward"](r, 0.05, kl, action_mask=mask)
    assert torch.allclose(ours, theirs)
    # the sequence reward sits on the last answer token only
    assert torch.allclose(ours[0, 2], r[0] - 0.05 * kl[0, 2])


@pytest.mark.parametrize("kind,n", [("reinforce", 1), ("reinforce", 2), ("reinforce_baseline", 2), ("rloo", 2),
                                    ("group_norm", 2), ("dr_grpo", 2)])
def test_advantages_match_experience_maker(U, batch, kind, n):
    mask, logp, logp_ref, r, _ = batch
    kl = ref.kl_k1(logp, logp_ref)
    # two micro-batches of 2 answers, as the experience maker splits a rollout across actor ranks
    exps = [up.make_experience(r[:2].clone(), kl[:2].clone(), mask[:2], [0, 1]),
            up.make_experience(r[2:].clone(), kl[2:].clone(), mask[2:], [2, 3])]
    U["compute_advantages_and_returns_bound"](exps, up.make_args(kind, n), kl_coef=0.05)
    theirs = torch.cat([e.advantages for e in exps])
    ours = ref.reinforce_pp_advantages(r, logp, logp_ref, mask, kl_coef=0.05, n=n, kind=kind)
    assert torch.allclose(ours * mask, theirs * mask, atol=1e-5)


def test_reinforce_pp_normalizes_over_the_global_batch(batch):
    mask, logp, logp_ref, r, _ = batch
    adv = ref.reinforce_pp_advantages(r, logp, logp_ref, mask, kl_coef=0.05)
    m = mask.bool()
    assert adv[m].mean().item() == pytest.approx(0.0, abs=1e-6)
    assert adv[m].pow(2).mean().item() == pytest.approx(1.0, abs=1e-5)


def test_gae_matches_experience_maker(U, batch):
    mask, logp, logp_ref, r, values = batch
    kl = ref.kl_k1(logp, logp_ref)
    exps = [up.make_experience(r.clone(), kl.clone(), mask, [0, 1, 2, 3], values=values * mask)]
    U["compute_advantages_and_returns_bound"](exps, up.make_args("gae", 1, gamma=1.0, lambd=0.95), kl_coef=0.05)
    rewards = ref.token_rewards(r, kl, 0.05, mask)
    adv, ret = ref.gae(values * mask, rewards, mask, gamma=1.0, lambd=0.95)
    assert torch.allclose(ret, exps[0].returns, atol=1e-5)
    assert torch.allclose(ref.whiten(adv, mask) * mask, exps[0].advantages * mask, atol=1e-5)


def test_ppo_clip_loss(U, batch):
    mask, logp, logp_ref, _, _ = batch
    adv = torch.randn(4, 5, generator=torch.Generator().manual_seed(3))
    ours = ref.ppo_clip_loss(logp, logp_ref, adv, mask)
    theirs = U["PolicyLoss"]()(logp, logp_ref, adv, action_mask=mask)[0]
    assert torch.allclose(ours, theirs)
