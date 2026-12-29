"""The local session against the contract of the SDK, on a tiny random model (CPU)."""

import asyncio
import concurrent.futures
import math
import queue
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from local_session import VllmEngine
from post_training_cookbook.custom_loss import compute_custom_forward_backward, compute_logprobs
from post_training_cookbook.dpo.loss import make_dpo_loss
from post_training_cookbook.grpo.samples import build_policy_sample, compute_group_advantages
from post_training_cookbook.mopd.distill import Completion, build_distillation_sample
from post_training_cookbook.mopd.teachers import score_with_generator
from post_training_cookbook.samples import build_cross_entropy_sample, extract_loss_mask, make_prompt

CE = {"type": "LOSS_TYPE_CROSS_ENTROPY"}
RUNS = [[5, 9, 12, 7, 3, 22, 1], [8, 8, 2, 40, 1], [11, 30, 4, 17, 50, 6, 9, 10, 1]]


def session_of(resources, **lora):
    return resources.create_session(lora_config={"rank": 4, "alpha": 8, **lora})


def samples_of(runs, prompt=2):
    return [build_cross_entropy_sample(r, [0.0] * prompt + [1.0] * (len(r) - prompt)) for r in runs]


def grads(session):
    return {i: p.grad.clone() for i, p in enumerate(session.params) if p.grad is not None}


def randomize_b(session, seed=3):
    """Give B a nonzero value: with B = 0 the gradient of A is zero, and a test could pass by accident."""
    generator = torch.Generator().manual_seed(seed)
    for name, p in session.resources.model.named_parameters():
        if f"lora_B.{session.adapter}." in name:
            p.data = 0.05 * torch.randn(p.shape, generator=generator)


def test_forward_returns_the_logprob_of_each_trained_target(resources):
    session = session_of(resources)
    rows = compute_logprobs(session, samples_of(RUNS))
    for run, row in zip(RUNS, rows):
        logits = resources.base(input_ids=torch.tensor([run[:-1]])).logits[0].log_softmax(-1)
        assert len(row) == len(run) - 1 and row[0] == 0.0
        for slot in range(1, len(run) - 1):
            assert row[slot] == pytest.approx(float(logits[slot, run[slot + 1]]), abs=2e-4)


def test_micro_batches_do_not_change_the_gradient(resources):
    session = session_of(resources)
    randomize_b(session)
    samples = samples_of(RUNS)
    results = []
    for budget in (6, 1000):
        resources.max_batch_tokens = budget
        loss = session.trainer.forward_backward(samples=samples, loss=CE).loss
        results.append((loss, grads(session)))
        session.optimizer.zero_grad(set_to_none=True)
    assert results[0][0] == pytest.approx(results[1][0], rel=1e-5)
    for i, g in results[0][1].items():
        assert torch.allclose(g, results[1][1][i], atol=1e-4, rtol=1e-3)


def test_custom_loss_equals_the_built_in_loss(resources):
    session = session_of(resources)
    randomize_b(session)
    samples = samples_of(RUNS)
    built_in = session.trainer.forward_backward(samples=samples, loss=CE).loss
    direct = grads(session)
    session.optimizer.zero_grad(set_to_none=True)
    masks = [torch.tensor(extract_loss_mask(s)) for s in samples]
    result = compute_custom_forward_backward(session, samples, lambda lp: -sum((a * m).sum() for a, m in zip(lp, masks)))
    assert result.loss == pytest.approx(built_in, rel=1e-5)
    for i, g in grads(session).items():
        assert torch.allclose(g, direct[i], atol=1e-5)


def test_first_generated_batch_has_ratio_one_and_drifts_after_a_step(resources):
    session = session_of(resources)
    result = session.generator.sample(make_prompt([5, 9, 12]), 4, {"max_tokens": 6, "temperature": 0.7})
    policy = []
    for k, sequence in enumerate(result.sequences):
        n = len(sequence.tokens)
        policy.append(build_policy_sample(tokens=[5, 9, 12] + sequence.tokens, logprobs=[0.0] * 3 + sequence.logprobs,
                                          loss_mask=[0.0] * 3 + [1.0] * n, advantage=0.5 if k % 2 else -0.5))
    first = session.trainer.forward_backward(samples=policy, loss={"type": "LOSS_TYPE_GRPO"})
    assert first.metrics["loss/ratio/mean"] == pytest.approx(1.0, abs=1e-3)
    assert first.metrics["loss/kl_policy/k3/mean"] < 1e-5
    session.trainer.optim_step(adam_params={"learning_rate": 1e-2})
    second = session.trainer.forward_backward(samples=policy, loss={"type": "LOSS_TYPE_GRPO"})
    assert second.metrics["loss/kl_policy/k3/mean"] > 1e-5


def test_the_generator_changes_only_after_a_sync(resources):
    session = session_of(resources)
    prompt, completion = [5, 9, 12], [7, 3, 1]
    score = lambda: score_with_generator(session, [prompt], [completion])[0]  # noqa: E731
    before = score()
    session.trainer.forward_backward(samples=samples_of(RUNS), loss=CE)
    session.trainer.optim_step(adam_params={"learning_rate": 1e-2})
    assert score() == pytest.approx(before)
    session.trainer.weights_sync()
    after = score()
    trainer = compute_logprobs(session, samples_of([prompt + completion], prompt=3))[0][2:]
    assert after != pytest.approx(before, abs=1e-4) and after == pytest.approx(trainer, abs=2e-4)
    assert session.retrieve().policy_state.applied_weights_version == "1"


def test_training_checkpoint_continues_bit_for_bit(resources):
    session = session_of(resources)
    samples = samples_of(RUNS)

    def step(s):
        loss = s.trainer.forward_backward(samples=samples, loss=CE).loss
        s.trainer.optim_step(adam_params={"learning_rate": 5e-3, "weight_decay": 0.1})
        return loss

    step(session)
    ref = session.create_training_checkpoint().id
    expected = [step(session) for _ in range(2)]
    resumed = resources.create_session(lora_config={"rank": 4, "alpha": 8}, resume_from_checkpoint_id=ref)
    assert resumed.step == 1 and [step(resumed) for _ in range(2)] == pytest.approx(expected, rel=1e-6)
    fresh = resources.create_session(lora_config={"rank": 4, "alpha": 8}, resume_from_checkpoint_id=ref, load_optimizer=False)
    assert fresh.step == 0 and step(fresh) == pytest.approx(expected[0], rel=1e-6)
    with pytest.raises(ValueError, match="rank"):
        resources.create_session(lora_config={"rank": 8}, resume_from_checkpoint_id=ref)


def test_sessions_on_one_base_do_not_touch_each_other(resources):
    one, two = session_of(resources), session_of(resources)
    samples = samples_of(RUNS)
    before = compute_logprobs(two, samples)
    one.trainer.forward_backward(samples=samples, loss=CE)
    one.trainer.optim_step(adam_params={"learning_rate": 1e-2})
    assert compute_logprobs(two, samples) == before
    assert compute_logprobs(one, samples) != before
    one.stop()
    assert compute_logprobs(two, samples) == before
    with pytest.raises(RuntimeError, match="not active"):
        one.trainer.forward(samples=samples)


def test_alpha_scales_the_first_sgd_like_update(resources):
    # With B = 0 the gradient of B is proportional to alpha/r, and the weight change to (alpha/r)^2 under plain SGD.
    norms = []
    for alpha in (4, 8):
        session = session_of(resources, alpha=alpha)
        torch.manual_seed(0)
        for name, p in resources.model.named_parameters():
            if f"lora_A.{session.adapter}." in name:
                p.data = torch.randn(p.shape, generator=torch.Generator().manual_seed(len(name)))
        session.trainer.forward_backward(samples=samples_of(RUNS), loss=CE)
        norms.append(math.sqrt(sum(float(g.pow(2).sum()) for g in grads(session).values())))
        session.stop()
    assert norms[1] / norms[0] == pytest.approx(2.0, rel=1e-3)


def test_dpo_moves_the_margin(resources):
    session = session_of(resources)
    pair = samples_of([[5, 9, 12, 7, 1], [5, 9, 40, 33, 1]])
    masks = [extract_loss_mask(s) for s in pair]
    total = lambda: [float(np.dot(r, m)) for r, m in zip(compute_logprobs(session, pair), masks)]  # noqa: E731
    ref = total()
    for step in range(8):
        result = compute_custom_forward_backward(session, pair, make_dpo_loss(ref, masks, beta=0.5))
        if step == 0:
            assert result.loss == pytest.approx(math.log(2), abs=1e-4)      # margin 0 -> -log sigmoid(0)
        session.trainer.optim_step(adam_params={"learning_rate": 5e-3})
    now = total()
    assert (now[0] - ref[0]) - (now[1] - ref[1]) > 0.1 and result.loss < math.log(2)


def test_grpo_raises_the_rewarded_token(resources):
    session = session_of(resources)
    prompt, good = [5, 9, 12], 7
    probability = lambda: math.exp(score_with_generator(session, [prompt], [[good]])[0][0])  # noqa: E731
    before = probability()
    torch.manual_seed(1)
    for _ in range(12):
        sequences = session.generator.sample(make_prompt(prompt), 24, {"max_tokens": 1}).sequences
        advantages = compute_group_advantages([float(s.tokens[0] == good) for s in sequences]).values
        if advantages is None:
            continue
        batch = [build_policy_sample(tokens=prompt + s.tokens, logprobs=[0.0] * 3 + s.logprobs, loss_mask=[0, 0, 0, 1],
                                     advantage=a) for s, a in zip(sequences, advantages)]
        session.trainer.forward_backward(samples=batch, loss={"type": "LOSS_TYPE_GRPO"})
        session.trainer.optim_step(adam_params={"learning_rate": 1e-2})
        session.trainer.weights_sync()
    assert probability() > 2 * before


def test_on_policy_distillation_lowers_the_reverse_kl(resources):
    teacher, student = session_of(resources), session_of(resources)
    for _ in range(10):
        teacher.trainer.forward_backward(samples=samples_of(RUNS), loss=CE)
        teacher.trainer.optim_step(adam_params={"learning_rate": 1e-2})
    teacher.trainer.weights_sync()
    prompt = [5, 9]

    def exact_kl():
        table = []
        for s in (student, teacher):
            with resources.sampling(s), torch.no_grad():
                table.append(resources.model(input_ids=torch.tensor([prompt])).logits[0, -1].log_softmax(-1))
        return float((table[0].exp() * (table[0] - table[1])).sum())

    before = exact_kl()
    torch.manual_seed(2)
    for _ in range(15):
        sampled = student.generator.sample(make_prompt(prompt), 32, {"max_tokens": 1}).sequences
        scores = score_with_generator(teacher, [prompt] * 32, [s.tokens for s in sampled])
        batch = [build_distillation_sample(Completion("d", prompt, s.tokens, s.logprobs, t), advantage_clip=5.0)
                 for s, t in zip(sampled, scores)]
        student.trainer.forward_backward(samples=batch, loss={"type": "LOSS_TYPE_IMPORTANCE_SAMPLING"})
        student.trainer.optim_step(adam_params={"learning_rate": 5e-3})
        student.trainer.weights_sync()
    assert exact_kl() < 0.5 * before


def test_misaligned_rows_raise(resources):
    session = session_of(resources)
    sample = samples_of(RUNS[:1])[0]
    sample["loss_fn_inputs"]["weights"]["data"] = [1.0]
    with pytest.raises(ValueError, match="weights holds 1"):
        session.trainer.forward(samples=[sample])


def test_async_surface_runs_on_the_session_loop(resources):
    session = session_of(resources)

    async def work():
        results = await asyncio.gather(*(session.generator.sample_async(make_prompt([5, 9, t]), 1, {"max_tokens": 2})
                                         for t in (3, 4)))
        await session.trainer.weights_sync_async()
        return len(results), (await session.retrieve_async()).policy_state.applied_weights_version

    assert session.run(work()) == (2, "1")


def test_sync_every_keeps_the_generator_stale(tmp_path):
    from conftest import tiny_model
    from local_session import LocalResources

    with LocalResources("tiny", with_generator=True, generator="torch", device="cpu", checkpoint_dir=tmp_path,
                        model=tiny_model(), sync_every=3) as resources:
        session = session_of(resources)
        score = lambda: score_with_generator(session, [[5, 9, 12]], [[7, 3]])[0]  # noqa: E731
        start, versions = score(), []
        for _ in range(3):
            session.trainer.forward_backward(samples=samples_of(RUNS), loss=CE)
            session.trainer.optim_step(adam_params={"learning_rate": 1e-2})
            session.trainer.weights_sync()
            versions.append(score() == pytest.approx(start, abs=1e-6))
        assert versions == [True, True, False]


class FakeEngine:
    """The four calls of vLLM that the engine thread uses. A request finishes at the second step after it was added."""

    def __init__(self):
        self.age, self.aborted = {}, []

    def step(self):
        done = [r for r, age in self.age.items() if age >= 1]
        self.age = {r: age + 1 for r, age in self.age.items() if r not in done}
        return [SimpleNamespace(request_id=r, finished=True) for r in done]

    def abort_request(self, names):
        self.aborted += names
        for name in names:
            self.age.pop(name, None)


def test_a_cancelled_request_does_not_stop_the_engine_thread(monkeypatch):
    """The async loop of the cookbook cancels its open samples before each validation."""
    engine = object.__new__(VllmEngine)
    engine.engine, engine.requests, engine.stopping = FakeEngine(), queue.Queue(), False

    def add(item, pending):
        engine.engine.age[item[1]] = 0
        pending[item[1]] = item[0]

    monkeypatch.setattr(engine, "_add", add)
    monkeypatch.setattr(engine, "_result", lambda output: output.request_id)
    futures = {name: concurrent.futures.Future() for name in ("gone 1", "kept", "gone 2", "late")}
    futures["gone 1"].cancel()
    futures["gone 2"].cancel()
    for name in ("gone 1", "kept", "gone 2"):
        engine.requests.put((futures[name], name))
    thread = threading.Thread(target=engine._serve, daemon=True)
    thread.start()
    assert futures["kept"].result(timeout=5) == "kept"
    engine.requests.put((futures["late"], "late"))          # the thread still serves
    assert futures["late"].result(timeout=5) == "late"
    assert engine.engine.aborted == ["gone 1", "gone 2"]           # and the GPU does not finish text that nobody reads
    engine.stopping = True
    thread.join(timeout=5)
    assert not thread.is_alive()
