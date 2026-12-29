"""Tests of the openpi model lesson.

Three groups:
  1. the small model and the toy task: PyTorch and NumPy only;
  2. our functions against the functions of openpi, called directly: these need the Python environment
     of openpi (JAX and the openpi package) and skip without it. They need no weights and no GPU;
  3. the opened call against the upstream sampler with the real weights: needs the checkpoint and a GPU.
     slurms/openpi_lesson.sh runs it.

Run from the repository root:

    pixi run --frozen -e pora python -m pytest integrations/openpi/tests -q
"""

import json
import os
import pathlib
import re
import types

import numpy as np
import pytest
import torch

from fundamentals.flow_matching import fields as fm_fields
from fundamentals.flow_matching import kv_cache as fm_cache
from integrations.openpi import real_model, tiny_pi, toy_task, train_tiny

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"
torch.set_num_threads(1)


def upstream():
    """The modules of openpi, or a skip with the reason."""
    try:
        import jax
        from openpi.models import model as model_lib
        from openpi.models import pi0
    except ImportError as error:
        pytest.skip(f"needs the Python environment of openpi (JAX and the openpi package): {error}")
    return jax, pi0, model_lib


def small_model(seed=0):
    torch.manual_seed(seed)
    config = tiny_pi.TinyPiConfig(vocab=len(toy_task.VOCAB), max_prompt=toy_task.MAX_PROMPT, horizon=toy_task.HORIZON)
    return tiny_pi.TinyPi(config).eval()


def toy_batch(count=5, seed=0):
    rng = np.random.default_rng(seed)
    scene = toy_task.scenes(count, rng)
    obs = train_tiny.tensors(toy_task.model_inputs(scene))
    noise = torch.as_tensor(rng.standard_normal((count, toy_task.HORIZON, 2)), dtype=torch.float32)
    return scene, obs, noise


# ----------------------------------------------------------------------------------------- 1. small model


def test_mask_lets_the_actions_read_all_and_hides_them_from_the_prefix():
    model = small_model()
    _, obs, noise = toy_batch()
    _, prefix_mask, prefix_ar = model.embed_prefix(obs["image"], obs["prompt"], obs["prompt_mask"])
    _, suffix_mask, suffix_ar = model.embed_suffix(obs["state"], noise, torch.full((5,), 0.5))
    mask = tiny_pi.make_attention_mask(torch.cat([prefix_mask, suffix_mask], 1), torch.cat([prefix_ar, suffix_ar]))
    p, real = model.config.prefix_tokens, torch.cat([prefix_mask, suffix_mask], 1)
    assert mask.shape == (5, p + 9, p + 9)
    assert not mask[:, :p, p:].any()                      # image and prompt never read state or actions
    assert not mask[:, p, p + 1:].any()                   # the state token never reads an action token
    assert (mask[:, p + 1:, :] == real[:, None, :]).all()  # an action token reads each real token
    assert (mask[:, p + 1:, p + 1:]).all()                 # the actions read each other in both directions


def test_mask_is_the_block_mask_of_the_flow_matching_lesson_with_padding():
    rng = np.random.default_rng(1)
    ar = rng.random(12) < 0.3
    real = rng.random((3, 12)) < 0.8
    ours = tiny_pi.make_attention_mask(torch.as_tensor(real), torch.as_tensor(ar)).numpy()
    blocks = fm_cache.block_mask(np.cumsum(ar))
    for b in range(3):
        np.testing.assert_array_equal(ours[b], blocks & real[b][None, :] & real[b][:, None])
        np.testing.assert_array_equal(ours[b], real_model.attention_rule(real[b], ar))


def test_time_convention_one_is_noise_and_zero_is_the_action():
    noise, actions = torch.randn(4, 8, 2), torch.randn(4, 8, 2)
    assert torch.equal(tiny_pi.noisy_actions(noise, actions, torch.ones(4)), noise)
    assert torch.equal(tiny_pi.noisy_actions(noise, actions, torch.zeros(4)), actions)
    # one exact Euler step along the target from the noise gives the action: x_0 = x_1 - 1 * (noise - action)
    torch.testing.assert_close(noise - tiny_pi.flow_target(noise, actions), actions)
    perfect = tiny_pi.flow_target(noise, actions)
    assert float(tiny_pi.flow_loss(perfect, noise, actions).abs().max()) == 0.0
    assert tiny_pi.flow_loss(perfect + 1.0, noise, actions).shape == (4, 8)


def test_training_times_are_in_the_range_of_openpi_and_prefer_noise():
    t = tiny_pi.sample_time(20000, np.random.default_rng(0)).numpy()
    assert t.min() >= 0.001 and t.max() <= 1.0
    assert 0.59 < t.mean() < 0.61            # mean of Beta(1.5, 1) is 0.6
    assert np.mean(t > 0.5) > 0.6            # more than half of the draws are on the noisy side


def test_time_embedding_has_sine_then_cosine_and_the_periods_of_openpi():
    t = torch.tensor([0.0, 0.25, 1.0])
    emb = tiny_pi.time_embedding(t, 8)
    assert emb.shape == (3, 8)
    torch.testing.assert_close(emb[0], torch.tensor([0.0] * 4 + [1.0] * 4))
    period = torch.tensor([4e-3 * 1000 ** (i / 3) for i in range(4)], dtype=torch.float64)
    torch.testing.assert_close(emb[1, :4].double(), torch.sin(0.25 / period * 2 * torch.pi), atol=1e-6, rtol=0)
    assert float(period[0]) == 4e-3 and abs(float(period[-1]) - 4.0) < 1e-12


def test_euler_sampler_is_the_euler_method_from_time_one_to_time_zero():
    start = np.random.default_rng(2).standard_normal((3, 8, 2))
    ours = tiny_pi.euler_sample(lambda x, t: 0.5 * x + t, torch.as_tensor(start), 10).numpy()
    reference = fm_fields.euler(lambda x, t: 0.5 * x + t, start, 10, t0=1.0, t1=0.0)
    np.testing.assert_allclose(ours, reference, atol=1e-12)
    calls = []
    tiny_pi.euler_sample(lambda x, t: calls.append(t) or torch.zeros_like(x), torch.zeros(1, 8, 2), 10)
    np.testing.assert_allclose(calls, np.linspace(1.0, 0.1, 10), atol=1e-9)  # never evaluated at time 0


def test_prefix_cache_gives_the_same_chunk_as_the_full_pass():
    model = small_model()
    _, obs, noise = toy_batch()
    with_cache = model.sample_actions(obs, noise, 10, use_cache=True)
    without = model.sample_actions(obs, noise, 10, use_cache=False)
    assert float((with_cache - without).abs().max()) < 1e-5
    assert float((with_cache - noise).abs().max()) > 1e-2  # the chunk moved away from the noise


def test_prefix_keys_and_values_do_not_depend_on_the_actions():
    model = small_model()
    _, obs, noise = toy_batch()
    prefix, prefix_mask, prefix_ar = model.embed_prefix(obs["image"], obs["prompt"], obs["prompt_mask"])
    _, cache = model.prefix_pass(obs)
    suffix, suffix_mask, suffix_ar = model.embed_suffix(obs["state"], noise, torch.full((5,), 0.3))
    mask = tiny_pi.make_attention_mask(torch.cat([prefix_mask, suffix_mask], 1), torch.cat([prefix_ar, suffix_ar]))
    tokens, p = [prefix, suffix], model.config.prefix_tokens
    for block, (keys, values) in zip(model.blocks, cache):
        tokens, (joint_keys, joint_values) = block(tokens, mask)
        torch.testing.assert_close(joint_keys[:, :p], keys, atol=1e-6, rtol=0)
        torch.testing.assert_close(joint_values[:, :p], values, atol=1e-6, rtol=0)


def test_padding_tokens_of_the_prompt_change_nothing():
    model = small_model()
    _, obs, noise = toy_batch()
    changed = dict(obs)
    changed["prompt"] = torch.where(obs["prompt_mask"], obs["prompt"], torch.full_like(obs["prompt"], 7))
    assert not torch.equal(changed["prompt"], obs["prompt"])
    torch.testing.assert_close(model.sample_actions(changed, noise, 4), model.sample_actions(obs, noise, 4),
                               atol=1e-6, rtol=0)


def test_two_experts_have_separate_weights_and_the_action_expert_is_smaller():
    model = small_model()
    counts = tiny_pi.count_parameters(model)
    assert counts["total"] == sum(p.numel() for p in model.parameters())
    assert counts["action expert and its projections"] < counts["VLM expert and its embeddings"]
    block = model.blocks[0]
    assert block.q[0].weight.shape == (64, 64) and block.q[1].weight.shape == (64, 32)


def test_toy_demonstrations_reach_the_named_block_on_both_sides():
    scene = toy_task.scenes(2000, np.random.default_rng(3))
    verdict = toy_task.judge(scene, scene["actions"])
    assert verdict["error"].max() < 1e-12
    np.testing.assert_allclose(verdict["bend"], scene["side"], atol=1e-12)
    assert verdict["error_other"].min() >= toy_task.MIN_DISTANCE - 1e-12
    assert 0.45 < np.mean(scene["side"] > 0) < 0.55
    stats = toy_task.fit_stats(np.random.default_rng(4), 2000)
    np.testing.assert_allclose(stats.unnormalize(stats.normalize(scene["actions"])), scene["actions"], atol=1e-12)


def test_toy_prompt_uses_the_mask_for_short_sentences():
    ids, mask = toy_task.tokenize(toy_task.prompt_for("green", 0))
    assert [toy_task.VOCAB[i] for i in ids[mask]] == ["reach", "green"] and mask.sum() == 2
    ids, mask = toy_task.tokenize(toy_task.prompt_for("red", 2))
    assert mask.all() and toy_task.VOCAB[ids[3]] == "red"


def test_short_training_lowers_the_loss():
    model, _, record = train_tiny.train(steps=150, batch=64, seed=0, log=lambda _: None)
    assert record["loss_last_tenth_mean"] < 0.6 * record["loss_first_tenth_mean"]
    assert not model.training


def test_real_model_helpers_token_parts_and_block_table():
    keys = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    valid = {"base_0_rgb": True, "left_wrist_0_rgb": True, "right_wrist_0_rgb": False}
    parts = real_model.token_segments(keys, valid, 48, 21, True, 50)
    assert [p["name"] for p in parts] == [*keys, "prompt", "state", "noisy actions"]
    assert parts[-1]["end"] == 3 * 256 + 48 + 1 + 50 == 867
    real = np.zeros(867, dtype=bool)
    for part in parts:
        real[part["start"]:part["start"] + part["valid"]] = True
    ar = np.zeros(867, dtype=bool)
    ar[[816, 817]] = True  # the state token and the first action token start a block
    table = real_model.block_table(real_model.attention_rule(real, ar), real, parts)
    names = [p["name"] for p in parts]
    row = dict(zip(names, table[names.index("prompt")]))
    assert row["base_0_rgb"] == 1.0 and row["right_wrist_0_rgb"] is None and row["state"] == 0.0
    assert dict(zip(names, table[names.index("state")]))["noisy actions"] == 0.0
    assert all(v in (1.0, None) for v in table[names.index("noisy actions")])


def test_real_model_helpers_frames_and_parameter_groups():
    episodes = [{"episode_index": i, "length": 100 + i} for i in range(50)]
    picks = real_model.pick_frames(episodes, 8, 10, seed=0)
    assert picks == real_model.pick_frames(episodes, 8, 10, seed=0) and len({e for e, _ in picks}) == 8
    assert all(10 <= frame < 100 + episode - 10 for episode, frame in picks)
    counts = real_model.count_parameters({
        "PaliGemma/img/Transformer/encoderblock/MlpBlock/Dense_0/kernel": (27, 1152, 4304),
        "PaliGemma/llm/embedder/input_embedding": (257152, 2048),
        "PaliGemma/llm/layers/attn/q_einsum/w": (18, 8, 2048, 256),
        "PaliGemma/llm/layers/attn/q_einsum_1/w": (18, 8, 1024, 256),
        "PaliGemma/llm/layers/attn/q_einsum_1/lora_a": (18, 8, 1024, 32),
        "action_out_proj/kernel": (1024, 32)})
    assert counts["groups"]["action expert (Gemma layout, width 1024)"] == 18 * 8 * 1024 * (256 + 32)
    assert counts["lora"] == 18 * 8 * 1024 * 32 and counts["groups"]["action and time projections"] == 1024 * 32


# ----------------------------------------------------------------------------------------- stored results


def stored(name):
    path = RESULTS / name
    if not path.exists():
        pytest.skip(f"{name} is not there yet: slurms/openpi_lesson.sh or train_tiny writes it")
    return json.loads(path.read_text())


def strings(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, str):
        yield value


@pytest.mark.parametrize(
    "name", ["real_model.json", "data_path.json", "finetune_probe.json", "tiny_pi.json", "tiny_pi_batch64.json"]
)
def test_result_files_hold_no_path_and_no_host_name(name):
    data = stored(name)
    for text in strings(data):
        assert not text.startswith(("/", "~")), text
        assert "://" not in text, text
    node = data.get("meta", {}).get("node")
    assert node is None or re.fullmatch(r"node-[0-9a-z]+", node), node


def test_stored_real_call_agrees_with_the_claims_of_the_readme():
    data = stored("real_model.json")
    structure, call, timing = data["structure"], data["one_call"], data["timing"]
    assert structure["prefix_tokens"] == 3 * structure["image_tokens_each"] + structure["prompt_slots"] == 968
    assert structure["suffix_tokens"] == structure["action_horizon"] == 10
    names = [p["name"] for p in structure["parts"]]
    table = structure["block_table"]
    assert table[names.index("prompt")][names.index("noisy actions")] == 0.0
    assert table[names.index("noisy actions")][names.index("base_0_rgb")] == 1.0
    assert call["steps_against_upstream_sampler_max_abs"] < 0.02      # bfloat16 keeps about 3 digits
    assert call["steps_against_policy_infer_max_abs"] < 0.02
    assert [s["distance_to_final_rms"] for s in call["steps"]] == sorted(
        (s["distance_to_final_rms"] for s in call["steps"]), reverse=True)
    assert timing["one_suffix_step_ms"] < timing["prefix_pass_ms"] < timing["one_joint_pass_ms"] * 1.05
    assert timing["ten_steps_with_cache_ms"] < timing["ten_steps_without_cache_ms"]
    variants = data["experiments"]["variants"]
    assert variants["random state"]["to_reference_rms"]["max"] == 0.0  # pi05_libero does not read the state
    assert variants["wrist camera black"]["to_reference_rms"]["mean"] > variants["wrong prompt"]["to_reference_rms"]["mean"]
    if "loss" in data:
        assert data["loss"]["against_upstream_compute_loss"]["max_abs_difference"] < 0.02


def test_stored_data_path_returns_the_actions_of_the_dataset():
    data = stored("data_path.json")
    for config in data["configs"].values():
        assert config["round_trip_max_abs_error"] < 1e-5
        assert config["inputs"][-1]["data"]["actions"]["shape"] == [config["action_horizon"], 32]
    assert "DeltaActions" not in data["configs"]["pi05_libero"]["input_transforms"]


def test_stored_small_model_agrees_with_the_claims_of_the_readme():
    data = stored("tiny_pi.json")
    assert data["cache"]["max_abs_difference"] < 1e-4
    assert data["steps"]["10"]["success"] > 0.9
    assert data["variants"]["wrong prompt"]["success"] < 0.1 < 0.9 < data["variants"]["wrong prompt"]["reaches_other_block"]
    assert data["steps"]["1"]["bend_abs_mean"] < 0.5 * data["steps"]["10"]["bend_abs_mean"]


# ----------------------------------------------------------------------------------------- 2. against openpi


def test_our_mask_is_make_attn_mask_of_openpi():
    jax, pi0, _ = upstream()
    rng = np.random.default_rng(5)
    for count in (12, 61):
        real = rng.random((4, count)) < 0.8
        for ar in (rng.random(count) < 0.2, np.array([False] * (count - 9) + [True, True] + [False] * 7)):
            theirs = np.asarray(pi0.make_attn_mask(jax.numpy.asarray(real), jax.numpy.asarray(ar)))
            ours = tiny_pi.make_attention_mask(torch.as_tensor(real), torch.as_tensor(ar)).numpy()
            np.testing.assert_array_equal(ours, theirs)
            np.testing.assert_array_equal(real_model.attention_rule(real[0], ar), theirs[0])


def test_our_time_embedding_is_posemb_sincos_of_openpi():
    jax, pi0, _ = upstream()
    t = np.array([0.001, 0.1, 0.5, 0.9, 1.0], dtype=np.float32)
    for width in (32, 1024):
        theirs = np.asarray(pi0.posemb_sincos(jax.numpy.asarray(t), width, min_period=4e-3, max_period=4.0))
        ours = tiny_pi.time_embedding(torch.as_tensor(t), width).numpy()
        # upstream computes the angle in float32. The largest angle is 2 pi * 250 = 1,571 rad, where one
        # float32 step is 1.2e-4. So the sine can differ in the fourth digit.
        np.testing.assert_allclose(ours, theirs, atol=1e-3)


def stub_pi0(jnp, horizon, dim, field):
    """An object with the attribute names of `Pi0` and a known velocity in place of the network.

    The loss and the sampler of openpi are methods. We call them on this object, so the lines of
    openpi run (noise, time, x_t, target, mask, loop) and only the network is ours.
    """
    def embed_prefix(obs):
        batch = obs.state.shape[0]
        return jnp.zeros((batch, 3, dim)), jnp.ones((batch, 3), dtype=bool), jnp.zeros(3, dtype=bool)

    def embed_suffix(obs, x_t, time):
        tokens = field(x_t, time)
        return tokens, jnp.ones(tokens.shape[:2], dtype=bool), jnp.array([True] + [False] * (horizon - 1)), None

    def llm(tokens, mask=None, positions=None, kv_cache=None, adarms_cond=None):
        return (tokens[0], tokens[1]), jnp.zeros(())

    return types.SimpleNamespace(embed_prefix=embed_prefix, embed_suffix=embed_suffix, action_out_proj=lambda x: x,
                                 PaliGemma=types.SimpleNamespace(llm=llm), action_horizon=horizon, action_dim=dim,
                                 pi05=False)


def fake_observation(jnp, model_lib, batch, dim):
    images = {key: jnp.zeros((batch, *model_lib.IMAGE_RESOLUTION, 3)) for key in model_lib.IMAGE_KEYS}
    masks = {key: jnp.ones(batch, dtype=bool) for key in model_lib.IMAGE_KEYS}
    return model_lib.Observation(images=images, image_masks=masks, state=jnp.zeros((batch, dim)))


def field(x, t):
    return 0.5 * x + t[:, None, None]


def test_compute_loss_of_openpi_uses_our_noisy_actions_and_our_target():
    jax, pi0, model_lib = upstream()
    jnp = jax.numpy
    batch, horizon, dim = 6, 5, 4
    actions = np.random.default_rng(6).standard_normal((batch, horizon, dim)).astype(np.float32)
    key = jax.random.key(11)
    stub = stub_pi0(jnp, horizon, dim, field)
    theirs = np.asarray(pi0.Pi0.compute_loss(stub, key, fake_observation(jnp, model_lib, batch, dim),
                                             jnp.asarray(actions)))
    _, noise_key, time_key = jax.random.split(key, 3)                         # pi0.py:192
    noise = torch.as_tensor(np.asarray(jax.random.normal(noise_key, actions.shape)))
    t = torch.as_tensor(np.asarray(jax.random.beta(time_key, 1.5, 1, (batch,)) * 0.999 + 0.001))  # pi0.py:197
    actions = torch.as_tensor(actions)
    ours = tiny_pi.flow_loss(field(tiny_pi.noisy_actions(noise, actions, t), t), noise, actions).numpy()
    np.testing.assert_allclose(ours, theirs, atol=1e-5)
    # the other convention (time 0 is noise) gives a different number: the test can tell them apart
    other = tiny_pi.flow_loss(field(tiny_pi.noisy_actions(actions, noise, t), t), noise, actions).numpy()
    assert np.abs(other - theirs).max() > 0.1


def test_sample_actions_of_openpi_is_our_euler_sampler():
    jax, pi0, model_lib = upstream()
    jnp = jax.numpy
    batch, horizon, dim = 3, 5, 4
    noise = np.random.default_rng(7).standard_normal((batch, horizon, dim)).astype(np.float32)
    stub = stub_pi0(jnp, horizon, dim, field)
    for steps in (1, 3, 10):
        theirs = np.asarray(pi0.Pi0.sample_actions(stub, jax.random.key(0), fake_observation(jnp, model_lib, batch, dim),
                                                   num_steps=steps, noise=jnp.asarray(noise)))
        ours = tiny_pi.euler_sample(lambda x, t: field(x, torch.full((batch,), t)), torch.as_tensor(noise), steps)
        np.testing.assert_allclose(ours.numpy(), theirs, atol=1e-5)


# ----------------------------------------------------------------------------------------- 3. real weights


def test_opened_call_is_the_upstream_sampler_with_the_real_weights():
    checkpoint, dataset = os.environ.get("IMV_OPENPI_CHECKPOINT"), os.environ.get("IMV_OPENPI_DATASET")
    if not checkpoint or not dataset:
        pytest.skip("needs the checkpoint pi05_libero, the LIBERO frames and a GPU: slurms/openpi_lesson.sh sets "
                    "IMV_OPENPI_CHECKPOINT and IMV_OPENPI_DATASET")
    upstream()
    om = real_model.OpenedModel("pi05_libero", pathlib.Path(checkpoint))
    frame = real_model.load_frame(pathlib.Path(dataset), 3, 40, om.horizon)
    structure = real_model.stage_structure(om, frame)
    assert structure["prefix_tokens"] == 968 and structure["suffix_tokens"] == 10
    noise = np.random.default_rng(0).standard_normal((1, om.horizon, om.action_dim)).astype(np.float32)
    call = real_model.stage_one_call(om, frame, noise)
    assert call["steps_against_upstream_sampler_max_abs"] < 0.02
    assert call["steps_against_policy_infer_max_abs"] < 0.02
    inputs = om.inputs(frame)
    other = om.inputs(frame, state=np.zeros_like(frame["state"]))
    same = om.sample(om.observation(inputs), noise) - om.sample(om.observation(other), noise)
    assert float(np.abs(same).max()) == 0.0  # pi05_libero: the state is not an input of the network
