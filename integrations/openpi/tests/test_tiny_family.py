"""Tests of the small pi0-FAST and the small pi0.5 (tiny_family.py) and of their training script (train_family.py).

PyTorch, NumPy and SciPy only. Two tests call the functions of openpi and skip without its Python environment.
Run from the repository root:

    pixi run --frozen -e pora python -m pytest integrations/openpi/tests/test_tiny_family.py -q
"""

import json
import math
import pathlib

import numpy as np
import pytest
import torch
from scipy.fft import dct

from integrations.openpi import tiny_family, tiny_pi, toy_task, train_family

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"
torch.set_num_threads(1)


@pytest.fixture(scope="module")
def text():
    return tiny_family.ActionText.fit(toy_task.scenes(2000, np.random.default_rng(0))["actions"])


def batch(text, count=6, seed=3):
    rng = np.random.default_rng(seed)
    scene = toy_task.scenes(count, rng)
    obs = {k: torch.as_tensor(v) for k, v in tiny_family.with_state_text(toy_task.model_inputs(scene)).items()}
    ids, mask = text.encode(scene["actions"])
    noise = torch.as_tensor(rng.standard_normal((count, toy_task.HORIZON, 2)), dtype=torch.float32)
    actions = torch.as_tensor(scene["actions"] / 0.064, dtype=torch.float32)
    t = torch.as_tensor(rng.uniform(0.05, 1, count), dtype=torch.float32)
    return scene, obs, torch.as_tensor(ids), torch.as_tensor(mask), actions, noise, t


def fast_model(text, seed=0):
    torch.manual_seed(seed)
    return tiny_family.TinyPiFast(tiny_family.family_config(text), text.max_tokens, text.end).eval()


def pi05_model(text, seed=0, open_gates=True):
    """`open_gates` gives the adaptive norms random weights. At the true start each gate is 0 and the expert reads nothing."""
    torch.manual_seed(seed)
    model = tiny_family.TinyPi05(tiny_family.family_config(text), text.max_tokens, text.end).eval()
    if open_gates:
        for module in model.modules():
            if isinstance(module, tiny_family.AdaptiveRMSNorm):
                torch.nn.init.normal_(module.modulation.weight, std=0.3)
                torch.nn.init.normal_(module.modulation.bias, std=0.3)
    return model


# ------------------------------------------------------------------------------------------------------ text form


def test_action_text_round_trip_loses_only_the_rounding(text):
    scene = toy_task.scenes(500, np.random.default_rng(1))
    ids, mask = text.encode(scene["actions"])
    back, good = text.decode(ids)
    assert good.all() and ids.shape[1] <= text.max_tokens
    # Rounding moves a coefficient by at most 0.5 / scale. The cosine transform keeps lengths (Parseval).
    unit = 2.0 / (text.high - text.low)
    error = np.linalg.norm((back - scene["actions"]) * unit, axis=1)
    assert error.max() <= 0.5 / text.fast.scale * math.sqrt(toy_task.HORIZON) + 1e-9
    # Independent path: the integers of the text are round(scale * DCT) with the low frequencies of all numbers first.
    x = (scene["actions"][0] - text.low) * unit - 1.0
    row = ids[0][mask[0]][:-1] - text.first
    np.testing.assert_array_equal(text.fast.bpe.decode(row) + text.fast.min_symbol,
                                  np.rint(10.0 * dct(x, axis=0, norm="ortho")).astype(int).ravel())
    # A second trip changes nothing: the decoded chunk lies on the grid of the tokenizer.
    again, _ = text.encode(back)
    np.testing.assert_array_equal(again, ids)


def test_action_text_is_shorter_than_one_token_for_each_number_and_ends_with_the_end_token(text):
    scene = toy_task.scenes(300, np.random.default_rng(2))
    ids, mask = text.encode(scene["actions"])
    lengths = mask.sum(axis=1)
    numbers = toy_task.HORIZON * 2
    assert lengths.mean() - 1 < 0.65 * numbers
    # a larger vocabulary merges more, and no merge at all gives one token for each number
    actions = toy_task.scenes(2000, np.random.default_rng(0))["actions"]
    large, none = (tiny_family.ActionText.fit(actions, vocab_size=size) for size in (256, 1))
    assert large.encode(scene["actions"])[1].sum(axis=1).mean() < lengths.mean()
    assert (none.encode(scene["actions"])[1].sum(axis=1) == numbers + 1).all()
    assert (ids[np.arange(len(ids)), lengths - 1] == text.end).all()
    real = ids[mask]
    assert real.min() >= text.first and real.max() == text.end == text.vocab_size - 1


def test_a_broken_text_decodes_to_the_zero_chunk(text):
    ids, _ = text.encode(toy_task.scenes(4, np.random.default_rng(5))["actions"])
    no_end = np.where(ids[:1] == text.end, text.first, ids[:1])
    word = ids[1:2].copy()
    word[0, 0] = 3
    short = np.array([[text.first, text.end]])
    middle = 0.5 * (text.low + text.high)
    for broken in (no_end, word, short):
        chunk, good = text.decode(broken)
        assert not good[0]
        np.testing.assert_allclose(chunk[0], np.tile(middle, (toy_task.HORIZON, 1)))


def test_state_bins_are_256_equal_bins_and_the_state_moves_into_the_prompt():
    state = np.array([[-1.0, 1.0], [0.0, 0.999], [-0.5, 0.003]])
    expected = np.clip(np.floor((state + 1) / 2 * 256), 0, 255).astype(int)
    np.testing.assert_array_equal(tiny_family.state_bins(state), expected)
    inputs = toy_task.model_inputs(toy_task.scenes(7, np.random.default_rng(6)))
    out = tiny_family.with_state_text(inputs)
    assert "state" not in out and out["prompt"].shape == (7, toy_task.MAX_PROMPT + 2) and out["prompt_mask"][:, -2:].all()
    centers = (out["prompt"][:, -2:] - tiny_family.WORDS + 0.5) / 256 * 2 - 1
    assert np.abs(centers - inputs["state"]).max() <= 1 / 256 + 1e-6


# ------------------------------------------------------------------------------------------------------- pi0-FAST


def test_fast_shapes_and_loss_of_a_uniform_guess(text):
    model = fast_model(text)
    _, obs, tokens, mask, *_ = batch(text)
    hidden, prefix_mask, cache = model.read(obs, tokens[:, :-1], mask[:, :-1])
    p = model.config.prefix_tokens
    assert p == 4 + 5 + 2 and prefix_mask.shape == (6, p)
    assert hidden.shape == (6, p + tokens.shape[1] - 1, 64) and len(cache) == model.config.depth
    assert model.compute_loss(obs, tokens, mask).shape == (6,)
    torch.nn.init.zeros_(model.to_logits.weight)
    torch.nn.init.zeros_(model.to_logits.bias)
    torch.testing.assert_close(model.compute_loss(obs, tokens, mask), torch.full((6,), math.log(text.vocab_size)))


def test_fast_prefix_ignores_the_actions_and_an_action_token_ignores_later_tokens(text):
    model = fast_model(text)
    _, obs, tokens, _, *_ = batch(text)
    mask = torch.ones_like(tokens, dtype=torch.bool)
    p, place = model.config.prefix_tokens, 2
    changed = tokens.clone()
    changed[:, place] = text.first + (changed[:, place] - text.first + 1) % 200
    a, _, _ = model.read(obs, tokens, mask)
    b, _, _ = model.read(obs, changed, mask)
    torch.testing.assert_close(a[:, :p + place], b[:, :p + place])
    assert float((a[:, p + place:] - b[:, p + place:]).abs().amax(dim=(0, 2)).min()) > 1e-4
    first = dict(obs, prompt=obs["prompt"].clone())  # the prefix reads in both directions: the last state token moves all
    first["prompt"][:, -1] = tiny_family.WORDS + 7
    c, _, _ = model.read(first, tokens, mask)
    assert float((a[:, 0] - c[:, 0]).abs().max()) > 1e-4


def test_fast_loss_is_the_next_token_loss_on_the_action_tokens_only(text):
    model = fast_model(text)
    _, obs, tokens, mask, *_ = batch(text)
    ours = model.compute_loss(obs, tokens, mask)
    for b in range(len(tokens)):  # one sample at a time, token by token, without padding
        one = {k: v[b:b + 1] for k, v in obs.items()}
        row = tokens[b][mask[b]]
        total = 0.0
        for i, target in enumerate(row):
            hidden, _, _ = model.read(one, row[None, :i], torch.ones(1, i, dtype=torch.bool))
            total -= float(torch.log_softmax(model.logits(hidden[:, -1]), -1)[0, target])
        assert abs(total / len(row) - float(ours[b])) < 1e-4


def test_fast_cache_gives_the_same_tokens_as_no_cache(text):
    model = fast_model(text)
    torch.nn.init.normal_(model.action_position)  # large values: a wrong place in the text then changes the tokens
    _, obs, *_ = batch(text)
    for temperature in (0.0, 1.0):
        pair = [model.sample_tokens(obs, temperature, torch.Generator().manual_seed(4), use_cache=c) for c in (True, False)]
        assert torch.equal(*pair)
    assert pair[0].shape[1] <= text.max_tokens
    # the hidden states agree also, not only the best token
    tokens = pair[0]
    full, _, _ = model.read(obs, tokens, torch.ones_like(tokens, dtype=torch.bool))
    _, prefix_mask, cache = model.read(obs)
    for i in range(tokens.shape[1]):
        x = model.word_embed(tokens[:, i:i + 1]) + model.action_position[i]
        allowed = torch.cat([prefix_mask, torch.ones(len(tokens), i + 1, dtype=torch.bool)], dim=1)[:, None]
        for j, block in enumerate(model.blocks):
            (x, _), cache[j] = block([x, None], allowed, cache=cache[j])
        torch.testing.assert_close(x[:, 0], full[:, model.config.prefix_tokens + i], atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------------------------------------- pi0.5


def test_pi05_time_enters_only_through_the_norms_and_the_gates_start_closed(text):
    _, obs, _, _, _, noise, t = batch(text)
    closed = pi05_model(text, open_gates=False)
    _, prefix_mask, cache = closed.vlm.read(obs)
    at_start = closed.velocity(noise, t, prefix_mask, cache)
    torch.testing.assert_close(at_start, closed.velocity(noise, 0.5 * t, prefix_mask, cache))
    # each block is the identity: the output is the input projection, the plain norm and the output projection
    x = closed.action_in_proj(noise) + closed.suffix_position
    x = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(at_start, closed.action_out_proj(x))
    opened = pi05_model(text)
    _, prefix_mask, cache = opened.vlm.read(obs)
    difference = opened.velocity(noise, t, prefix_mask, cache) - opened.velocity(noise, 0.5 * t, prefix_mask, cache)
    assert float(difference.abs().max()) > 1e-3


def test_adaptive_norm_is_scale_shift_and_gate_of_the_condition():
    torch.manual_seed(1)
    norm = tiny_family.AdaptiveRMSNorm(4)
    torch.nn.init.normal_(norm.modulation.weight)
    torch.nn.init.normal_(norm.modulation.bias)
    x, condition = torch.randn(2, 3, 4), torch.randn(2, 4)
    out, gate = norm(x, condition)
    m = condition @ norm.modulation.weight.T + norm.modulation.bias
    for b in range(2):
        for i in range(3):
            plain = x[b, i] / math.sqrt(float((x[b, i] ** 2).mean()) + 1e-6)
            torch.testing.assert_close(out[b, i], plain * (1 + m[b, :4]) + m[b, 4:8])
        torch.testing.assert_close(gate[b, 0], m[b, 8:])


def test_pi05_has_no_state_token_and_reads_the_state_from_the_prompt(text):
    model = pi05_model(text)
    _, obs, _, _, _, noise, _ = batch(text)
    chunk = model.sample_actions(obs, noise, 4)
    assert chunk.shape == noise.shape and model.suffix_position.shape[0] == toy_task.HORIZON
    other = dict(obs, prompt=obs["prompt"].clone())
    other["prompt"][:, -2:] = tiny_family.WORDS + 9
    assert float((model.sample_actions(other, noise, 4) - chunk).abs().max()) > 1e-4
    hidden = dict(obs, prompt=torch.where(obs["prompt_mask"], obs["prompt"], torch.full_like(obs["prompt"], 5)))
    torch.testing.assert_close(model.sample_actions(hidden, noise, 4), chunk)  # padding changes nothing


def joint_reference(model, obs, tokens, token_mask, x_t, t):
    """All tokens of pi0.5 in one attention for each layer, with the mask of the pi0.5 paper, appendix E.

    Order: prefix, action text, noisy actions. Written with loops over heads, from the weights of the model.
    """
    vlm, c = model.vlm, model.config
    x, prefix_mask, _ = vlm.embed_prefix(obs["image"], obs["prompt"], obs["prompt_mask"])
    x = torch.cat([x, vlm.word_embed(tokens) + vlm.action_position[:tokens.shape[1]]], dim=1)
    y = model.action_in_proj(x_t) + model.suffix_position
    p, s, h = c.prefix_tokens, tokens.shape[1], c.horizon
    real = torch.cat([prefix_mask, token_mask, torch.ones(len(y), h, dtype=torch.bool)], dim=1)
    allowed = torch.zeros(p + s + h, p + s + h, dtype=torch.bool)
    allowed[:, :p] = True                                                        # everything reads the prefix
    allowed[p:p + s, p:p + s] = torch.tril(torch.ones(s, s, dtype=torch.bool))   # the text reads backward
    allowed[p + s:, p + s:] = True                                               # the actions read the actions
    allowed = allowed & real[:, None, :]
    condition = model.time_mlp(tiny_pi.time_embedding(t, c.width_action))
    for left, right in zip(vlm.blocks, model.blocks):
        a, (b, gate) = left.norm_attention[0](x), right.norm_attention(y, condition)
        q, k, v = (torch.cat([getattr(left, n)[0](a), getattr(right, n)(b)], dim=1) for n in "qkv")
        heads = []
        for head in range(c.heads):
            part = slice(head * c.head_dim, (head + 1) * c.head_dim)
            logits = q[..., part] @ k[..., part].transpose(1, 2) / math.sqrt(c.head_dim)
            heads.append(torch.softmax(logits.masked_fill(~allowed, -1e30), -1) @ v[..., part])
        mixed = torch.cat(heads, dim=-1)
        x = x + left.out[0](mixed[:, :p + s])
        x = x + left.mlp[0](left.norm_mlp[0](x))
        y = y + gate * right.out(mixed[:, p + s:])
        b, gate = right.norm_mlp(y, condition)
        y = y + gate * right.mlp(b)
    return x, model.action_out_proj(model.final_norm(y, condition)[0])


def test_pi05_two_passes_equal_one_joint_pass(text):
    model = pi05_model(text)
    _, obs, tokens, mask, actions, noise, t = batch(text)
    x_t = tiny_pi.noisy_actions(noise, actions, t)
    with torch.no_grad():
        hidden, velocity = joint_reference(model, obs, tokens[:, :-1], mask[:, :-1], x_t, t)
        losses = model.losses(obs, actions, noise, t, tokens, mask)
        torch.testing.assert_close(tiny_pi.flow_loss(velocity, noise, actions), losses["flow"], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(model.vlm.token_loss(hidden, tokens, mask), losses["token"], atol=1e-5, rtol=1e-4)


def gradients(model, loss):
    model.zero_grad(set_to_none=True)
    loss.backward()
    return {name: None if p.grad is None else p.grad.clone() for name, p in model.named_parameters()}


def test_the_gradient_stop_gives_the_vlm_part_exactly_no_flow_gradient(text):
    model = pi05_model(text)
    _, obs, tokens, mask, actions, noise, t = batch(text)
    stopped = gradients(model, model.losses(obs, actions, noise, t, tokens, mask, stop_gradient=True)["flow"].mean())
    for name, grad in stopped.items():
        if name.startswith("vlm."):
            assert grad is None, name  # no path at all, not only a small number
        else:
            assert float(grad.abs().max()) > 0, name
    # without the stop the same loss does reach the keys and values of the VLM part
    free = gradients(model, model.losses(obs, actions, noise, t, tokens, mask)["flow"].mean())
    assert float(free["vlm.blocks.0.k.0.weight"].abs().max()) > 1e-6
    assert float(free["vlm.patch_embed.weight"].abs().max()) > 1e-6
    for name, grad in stopped.items():  # the stop changes nothing for the action expert and nothing in the forward pass
        if not name.startswith("vlm."):
            torch.testing.assert_close(grad, free[name])


def test_with_the_stop_the_vlm_gradient_does_not_depend_on_the_flow_weight(text):
    model = pi05_model(text)
    _, obs, tokens, mask, actions, noise, t = batch(text)

    def vlm_gradient(alpha, stop):
        losses = model.losses(obs, actions, noise, t, tokens, mask, stop_gradient=stop)
        grads = gradients(model, losses["token"].mean() + alpha * losses["flow"].mean())
        return grads["vlm.blocks.0.v.0.weight"]
    torch.testing.assert_close(vlm_gradient(0.0, True), vlm_gradient(10.0, True))
    assert float((vlm_gradient(0.0, False) - vlm_gradient(10.0, False)).abs().max()) > 1e-5
    token_only = gradients(model, model.vlm.compute_loss(obs, tokens, mask).mean())["vlm.blocks.0.v.0.weight"]
    torch.testing.assert_close(vlm_gradient(10.0, True), token_only)  # the VLM part trains as the small pi0-FAST


# ------------------------------------------------------------------------------------------------ training script


@pytest.mark.parametrize("arm", list(train_family.ARMS))
def test_each_arm_trains_and_answers(arm):
    run = train_family.train(arm, seed=0, steps=12, batch=16, checkpoints=(12,), curve_scenes=8)
    assert len(run["loss"]) == 12 and np.isfinite(run["loss"]).all()
    assert [point["updates"] for point in run["curve"]] == [12]
    scene = toy_task.scenes(5, np.random.default_rng(0))
    chunks, extra = train_family.answer(run["model"], train_family.kit(), scene, draws=3, rng=np.random.default_rng(1))
    assert chunks.shape == (3, 5, toy_task.HORIZON, 2)
    assert ("tokens_mean" in extra) == (arm == "pi0_fast")
    final = train_family.evaluate(run, scenes_count=20, draws=2)
    assert ("token_head_success" in final) == (arm in ("pi05_joint", "pi05_insulated"))
    assert ("greedy_success" in final) == (arm == "pi0_fast")


def test_all_arms_see_the_same_scenes():
    seen = [train_family.scene_stream(seed=4, steps=3, batch=5) for _ in range(2)]
    for a, b in zip(*seen):
        np.testing.assert_array_equal(a["actions"], b["actions"])
    other = next(iter(train_family.scene_stream(seed=5, steps=1, batch=5)))
    assert not np.array_equal(other["actions"], next(iter(train_family.scene_stream(4, 1, 5)))["actions"])


def test_judge_gives_zero_error_to_both_good_chunks_and_a_large_one_to_their_mean():
    scene = toy_task.scenes(400, np.random.default_rng(7))
    unit = np.array([0.064, 0.064])
    left, right = (np.diff(toy_task.path_points(scene["hand"], scene["goal"], np.full(400, s)), axis=1) for s in (1.0, -1.0))
    good = train_family.judge(scene, np.stack([left, right]), unit)
    assert good["chunk_error"] < 1e-12 and good["success"] == 1.0 and good["both_sides"] == 1.0
    assert abs(good["bend"] - 1.0) < 1e-12 and good["left_share"] == 0.5
    mean = train_family.judge(scene, 0.5 * np.stack([left + right, left + right]), unit)
    assert mean["success"] == 1.0 and mean["both_sides"] == 0.0 and mean["bend"] < 1e-12
    assert mean["chunk_error"] > 0.3


def test_updates_to_half_is_the_first_test_with_half_of_the_chunks():
    curve = [{"updates": u, "success": v} for u, v in ((250, 0.1), (500, 0.5), (750, 0.4), (1000, 0.9))]
    assert train_family.updates_to_half(curve) == 500
    assert train_family.updates_to_half(curve[:1]) is None


def test_the_three_models_start_with_the_same_spread_of_positions_and_the_same_picture_tokens():
    models = [train_family.make_model(arm, train_family.kit()) for arm in ("pi0", "pi0_fast", "pi05")]
    parts = [models[0], models[1], models[2].vlm]
    assert {part.config.image_tokens for part in parts} == {4} and {part.patch_embed.in_features for part in parts} == {192}
    for part in parts:
        assert 0.4 < float(part.prefix_position.std()) < 0.6
    for positions in (models[0].suffix_position, models[1].action_position, models[2].suffix_position):
        assert 0.4 < float(positions.std()) < 0.6


def test_interval_is_the_student_interval_of_the_seeds():
    values = [0.2, 0.4, 0.9, 0.5, 0.6]
    out = train_family.interval(values)
    half = 2.7764451 * np.std(values, ddof=1) / math.sqrt(5)  # t quantile 0.975 with 4 degrees of freedom
    assert abs(out["mean"] - 0.52) < 1e-12
    np.testing.assert_allclose(out["ci95"], [0.52 - half, 0.52 + half], atol=1e-6)


# ------------------------------------------------------------------------------------------------- against openpi


def openpi():
    try:
        import jax
        from openpi.models import gemma, pi0_fast
    except ImportError as error:
        pytest.skip(f"needs the Python environment of openpi: {error}")
    return jax, gemma, pi0_fast


def test_our_adaptive_norm_is_the_rmsnorm_of_openpi():
    jax, gemma, _ = openpi()
    torch.manual_seed(2)
    ours = tiny_family.AdaptiveRMSNorm(6)
    torch.nn.init.normal_(ours.modulation.weight)
    torch.nn.init.normal_(ours.modulation.bias)
    x, condition = torch.randn(2, 5, 6), torch.randn(2, 6)
    params = {"params": {"Dense_0": {"kernel": ours.modulation.weight.detach().numpy().T,
                                     "bias": ours.modulation.bias.detach().numpy()}}}
    theirs, gate = gemma.RMSNorm().apply(params, jax.numpy.asarray(x.numpy()), jax.numpy.asarray(condition.numpy()))
    out, our_gate = ours(x, condition)
    np.testing.assert_allclose(out.detach().numpy(), np.asarray(theirs), atol=1e-5)
    np.testing.assert_allclose(our_gate.detach().numpy(), np.asarray(gate), atol=1e-6)


def test_our_token_mask_is_the_mask_of_pi0_fast():
    jax, _, pi0_fast = openpi()
    real = np.array([[1, 1, 1, 0, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=bool)
    ar = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=bool)
    theirs = np.asarray(pi0_fast.make_attn_mask(jax.numpy.asarray(real), jax.numpy.asarray(ar)))
    np.testing.assert_array_equal(tiny_pi.make_attention_mask(torch.as_tensor(real), torch.as_tensor(ar)).numpy(), theirs)


# ------------------------------------------------------------------------------------------------ stored results


def test_stored_results_have_all_arms_and_no_path():
    path = RESULTS / "tiny_family.json"
    if not path.exists():
        pytest.skip("tiny_family.json is not there yet: train_family writes it")
    data = json.loads(path.read_text())
    assert len(data["meta"]["seeds"]) >= 5
    for budget in data["budgets"].values():
        assert set(budget["arms"]) == set(train_family.ARMS)
        for arm in budget["arms"].values():
            assert len(arm["seeds"]) == len(arm["updates_to_half_of_each_seed"]) == len(data["meta"]["seeds"])
            for name, value in arm["summary"].items():
                values = [seed[name] for seed in arm["seeds"]]
                assert abs(value["mean"] - np.mean(values)) < 1e-3, name
                assert value["min"] <= value["mean"] <= value["max"], name
    text = path.read_text()
    assert "/data" not in text and "/home" not in text and "://" not in text
