"""CPU tests of the ModelOpt inference path. They use small models with random weights.

No test needs a checkpoint or a GPU. The tests of the ModelOpt steps skip when
`modelopt` is not installed. The other tests need only PyTorch and NumPy.
"""

import copy
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from integrations.modelopt_inference import checks, measure, policies, runtime  # noqa: E402

SEED = 3


def tiny_mlp(hidden=16):
    return policies.MlpActor(obs_dim=8, hidden=(hidden, hidden), action_dim=3).eval()


def tiny_vision():
    return policies.VisionActor(state_dim=5, image_shape=(3, 16, 16), convs=((4, 5, 2), (8, 3, 2)),
                                hidden=(16, 16), action_dim=2).eval()


def trained(model, seed=SEED):
    """Gives the model fixed weights and normalizer statistics, as a training run would."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            fan_in = parameter[0].numel() if parameter.dim() > 1 else 100
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * (1.5 / fan_in**0.5))
        model.obs_normalizer._mean.copy_(torch.randn(model.obs_normalizer._mean.shape, generator=generator))
        model.obs_normalizer._std.copy_(torch.rand(model.obs_normalizer._std.shape, generator=generator) + 0.5)
    return model


def observations(model, count=256, seed=SEED):
    return torch.rand((count, model.obs_dim), generator=torch.Generator().manual_seed(seed + 1)) * 2.0 - 0.5


CASES = {"mlp": tiny_mlp, "vision": tiny_vision}


# ---- the policy modules (no ModelOpt) ----

@pytest.fixture(scope="module")
def policy_net():
    """The NumPy forward pass of the vision actor in integrations/serving_reliability: an independent reference."""
    return pytest.importorskip("integrations.serving_reliability.policy_net")


def test_conv_padding_is_the_rule_of_the_serving_reference(policy_net):
    for size, kernel, stride in ((16, 5, 2), (8, 3, 2), (64, 8, 4), (21, 4, 2)):
        assert policies.conv_padding(size, kernel, stride) == policy_net.conv_padding(size, kernel, stride)


def test_vision_actor_equals_the_numpy_reference(policy_net):
    spec = policies.SPECS["so101_vision"]
    model = trained(spec.build())
    state = model.state_dict()
    weights = {"norm_mean": state["obs_normalizer._mean"][0], "norm_std": state["obs_normalizer._std"][0]}
    for i, index in enumerate((0, 2)):
        weights[f"conv{i}_w"], weights[f"conv{i}_b"] = state[f"cnns.camera.{index}.weight"], state[f"cnns.camera.{index}.bias"]
    for i, index in enumerate((0, 2, 4, 6)):
        weights[f"fc{i}_w"], weights[f"fc{i}_b"] = state[f"mlp.{index}.weight"], state[f"mlp.{index}.bias"]
    weights = {k: v.numpy() for k, v in weights.items()}
    obs = observations(model, 32)
    assert model.obs_dim == policy_net.OBS_DIM and model.action_dim == policy_net.ACTION_DIM
    np.testing.assert_allclose(checks.run(model, obs).numpy(), policy_net.forward(weights, obs.numpy()),
                               rtol=0, atol=1e-4)


def test_mlp_actor_is_normalize_then_layers():
    model = trained(tiny_mlp())
    obs = observations(model, 16)
    state = {k: v.numpy().astype(np.float64) for k, v in model.state_dict().items()}
    x = (obs.numpy() - state["obs_normalizer._mean"]) / (state["obs_normalizer._std"] + policies.NORM_EPS)
    for index in (0, 2, 4):
        x = x @ state[f"mlp.{index}.weight"].T + state[f"mlp.{index}.bias"]
        if index < 4:
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))
    np.testing.assert_allclose(checks.run(model, obs).numpy(), x, rtol=0, atol=1e-5)


def test_training_checkpoint_loads_strictly_without_the_noise_parameter(tmp_path, monkeypatch):
    source = trained(tiny_mlp())
    actor = {**source.state_dict(), "distribution.std_param": torch.ones(3)}
    torch.save({"actor_state_dict": actor, "critic_state_dict": {}, "iter": 5}, tmp_path / "model_5.pt")
    spec = policies.Spec(name="tiny", kind="mlp", title="tiny", build_args=dict(obs_dim=8, hidden=(16, 16), action_dim=3),
                         checkpoint_env="TINY_CHECKPOINT", checkpoint_default=str(tmp_path / "model_5.pt"), training="-")
    obs = observations(source, 8)
    assert torch.equal(checks.run(policies.load_baseline(spec), obs), checks.run(source, obs))
    monkeypatch.setitem(policies.SPECS, "tiny", spec)
    policy = runtime.load(tmp_path / "model_5.pt", model="tiny")
    assert policy.kind == "torch"
    np.testing.assert_array_equal(policy.predict(obs.numpy()), checks.run(source, obs).numpy())


def test_real_specs_have_the_layer_sizes_of_the_checkpoints():
    rp1, so101 = policies.SPECS["rp1_flat"].build(), policies.SPECS["so101_vision"].build()
    assert policies.parameter_count(rp1) == 292248  # 243-512-256-128-24 with biases
    assert policies.parameter_count(so101) == 245094  # two convolutions and 545-256-256-128-6
    assert so101.mlp[0].in_features == 33 + 32 * 4 * 4


def test_predict_accepts_one_observation_or_a_batch():
    model = trained(tiny_mlp())
    policy = runtime.TorchPolicy(model)
    obs = observations(model, 4).numpy()
    assert policy.predict(obs).shape == (4, 3) and policy.predict(obs[0]).shape == (3,)
    np.testing.assert_allclose(policy.predict(obs)[0], policy.predict(obs[0]), rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="size 8"):
        policy.predict(np.zeros((2, 9), dtype=np.float32))


def test_error_stats_on_known_numbers():
    stats = checks.error_stats(np.array([[1.0, 2.0], [3.0, 8.0]]), np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert stats["max_abs"] == 4.0 and stats["mean_abs"] == 1.0 and stats["rmse"] == 2.0
    assert stats["rmse_relative_to_action_std"] == pytest.approx(2.0 / np.std([1.0, 2.0, 3.0, 4.0], ddof=1))


def test_latency_reports_ordered_percentiles():
    model = trained(tiny_mlp())
    row = measure.latency(runtime.TorchPolicy(model), observations(model, 64).numpy(), batch=4, calls=40, warmup=5)
    assert row["min_ms"] <= row["p50_ms"] <= row["p95_ms"] <= row["p99_ms"]
    assert row["throughput_obs_per_s"] == pytest.approx(4e3 / row["mean_ms"])


# ---- the ModelOpt steps ----

@pytest.fixture(scope="module")
def mo():
    pytest.importorskip("modelopt", reason="nvidia-modelopt is not installed in this environment")
    from integrations.modelopt_inference import optimize

    return optimize


@pytest.fixture(scope="module", params=sorted(CASES))
def case(request, mo, tmp_path_factory):
    build = CASES[request.param]
    baseline = trained(build())
    obs = observations(baseline)
    quantized = mo.quantize(copy.deepcopy(baseline), obs[:128].numpy())
    workdir = tmp_path_factory.mktemp(request.param)
    other = (lambda: tiny_mlp(24)) if request.param == "mlp" else None
    report = checks.round_trip_report(build, baseline, quantized, obs, workdir, other_build=other)
    return {"kind": request.param, "build": build, "baseline": baseline, "quantized": quantized, "obs": obs,
            "dir": workdir, "report": report}


def layers(model):
    return [m for m in model.modules() if isinstance(m, (torch.nn.Linear, torch.nn.Conv2d))]


def test_quantize_adds_two_quantizers_for_each_layer_and_keeps_the_weights(case, mo):
    assert mo.quantizer_count(case["quantized"]) == 2 * len(layers(case["baseline"]))
    for name, value in case["baseline"].state_dict().items():
        assert torch.equal(case["quantized"].state_dict()[name], value), name
    assert not case["report"]["quantized_vs_baseline"]["bitwise_equal"]


def test_input_scale_is_the_largest_calibration_value(mo):
    baseline = trained(tiny_mlp())
    obs = observations(baseline)
    quantized = mo.quantize(copy.deepcopy(baseline), obs.numpy())
    expected = baseline.obs_normalizer(obs).abs().max()
    assert quantized.state_dict()["mlp.0.input_quantizer._amax"].item() == pytest.approx(expected.item(), rel=1e-6)


def test_full_save_restores_bitwise(case):
    assert case["report"]["cases"]["full_restore"] == {"bitwise_equal": True, "max_abs_diff": 0.0}


def test_split_save_restores_bitwise(case):
    assert case["report"]["cases"]["split_restore"] == {"bitwise_equal": True, "max_abs_diff": 0.0}


def test_modelopt_state_holds_the_recipe_and_no_weights(case):
    import modelopt.torch.opt as mto

    state = mto.modelopt_state(case["quantized"])
    assert [mode for mode, _ in state["modelopt_state_dict"]] == ["quantize", "max_calibrate"]
    saved = torch.load(case["dir"] / "policy.modelopt.pth", map_location="cpu", weights_only=False)
    assert set(saved) == {"modelopt_state", "model_state_dict"}
    scales = [k for k in saved["model_state_dict"] if k.endswith("_amax")]
    assert len(scales) == 2 * len(layers(case["baseline"]))
    assert case["report"]["state_dict_keys"]["quantized"] == case["report"]["state_dict_keys"]["baseline"] + len(scales)


def test_weights_without_the_state_fail_loudly_with_a_strict_load(case):
    outcome = case["report"]["cases"]["weights_only_strict"]
    assert "Unexpected key(s)" in outcome["raised"] and "_quantizer._amax" in outcome["raised"]


def test_weights_without_the_state_give_the_unquantized_model_with_strict_false(case):
    outcome = case["report"]["cases"]["weights_only_not_strict"]
    assert outcome["ignored_keys"] == 2 * len(layers(case["baseline"]))
    assert outcome["vs_baseline"]["bitwise_equal"] and not outcome["vs_quantized"]["bitwise_equal"]


@pytest.mark.parametrize("name", ["state_with_old_weights", "weights_before_state"])
def test_state_without_the_scales_is_not_the_optimized_model(case, name):
    outcome = case["report"]["cases"][name]
    assert "raised" in outcome or not outcome["vs_quantized"]["bitwise_equal"]


def test_restore_into_another_layer_size_raises(case):
    if case["kind"] != "mlp":
        pytest.skip("the size mismatch case uses the MLP")
    assert "size mismatch" in case["report"]["cases"]["other_architecture"]["raised"]


def test_restore_into_a_converted_model_raises(case, mo):
    with pytest.raises(AssertionError, match="already has modelopt state"):
        mo.restore_full(copy.deepcopy(case["quantized"]), case["dir"] / "policy.modelopt.pth")


def test_recipes_change_the_number_of_quantizers(mo):
    baseline = trained(tiny_mlp())
    obs = observations(baseline).numpy()
    counts = {recipe: mo.quantizer_count(mo.quantize(copy.deepcopy(baseline), obs, recipe)) for recipe in mo.RECIPES}
    assert counts == {"int8": 6, "int8_fp_first_input": 5, "int8_weights_only": 3}
    assert mo.first_quantized_layer(tiny_mlp()) == "mlp.0" and mo.first_quantized_layer(tiny_vision()) == "cnns.camera.0"
    with pytest.raises(ValueError):
        mo.recipe_config("int4")


def test_onnx_export_has_qdq_nodes_and_int8_weights(case, mo):
    onnxruntime = pytest.importorskip("onnxruntime")
    count = len(layers(case["baseline"]))
    path = mo.export_onnx(case["quantized"], case["obs"], case["dir"] / "policy_int8.onnx", int8_weights=True)
    summary = mo.onnx_summary(path)
    assert summary["nodes"]["DequantizeLinear"] == 2 * count and summary["nodes"]["QuantizeLinear"] == count
    assert summary["initializer_types"]["INT8"] == count
    plain = mo.onnx_summary(mo.export_onnx(case["baseline"], case["obs"], case["dir"] / "policy_fp32.onnx"))
    assert "QuantizeLinear" not in plain["nodes"]
    # Without graph optimization ONNX Runtime keeps the Q/DQ nodes, so it must give the PyTorch numbers.
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    actions = session.run(None, {"obs": case["obs"].numpy()[:7]})[0]  # another batch size than the export
    np.testing.assert_allclose(actions, checks.run(case["quantized"], case["obs"][:7]).numpy(), rtol=0, atol=1e-4)


def test_load_and_predict_from_each_file_kind(case, mo, monkeypatch, capsys):
    pytest.importorskip("onnxruntime")
    args = (dict(obs_dim=8, hidden=(16, 16), action_dim=3) if case["kind"] == "mlp" else
            dict(state_dim=5, image_shape=(3, 16, 16), convs=((4, 5, 2), (8, 3, 2)), hidden=(16, 16), action_dim=2))
    spec = policies.Spec(name="tiny", kind=case["kind"], title="tiny", build_args=args, checkpoint_env="TINY_CHECKPOINT",
                         checkpoint_default="unused", training="-")
    monkeypatch.setitem(policies.SPECS, "tiny", spec)
    obs = case["obs"].numpy()[:5]
    expected = checks.run(case["quantized"], case["obs"][:5]).numpy()

    with pytest.raises(ValueError, match="model name"):
        runtime.load(case["dir"] / "policy.modelopt.pth")
    (case["dir"] / runtime.MANIFEST).write_text(json.dumps({"model": "tiny"}))
    restored = runtime.load(case["dir"] / "policy.modelopt.pth")  # the name comes from manifest.json
    np.testing.assert_array_equal(restored.predict(obs), expected)
    split = runtime.load_split(case["dir"] / "modelopt_state.pth", case["dir"] / "weights.pth", model="tiny")
    np.testing.assert_array_equal(split.predict(obs), expected)

    path = mo.export_onnx(case["quantized"], case["obs"], case["dir"] / "cli_int8.onnx", int8_weights=True)
    exported = runtime.load(path)
    assert (exported.kind, exported.obs_dim, exported.action_dim) == ("onnxruntime", restored.obs_dim, restored.action_dim)
    scale = float(np.abs(expected).max())
    assert np.abs(exported.predict(obs) - expected).max() < 0.2 * scale  # integer kernels round differently

    np.save(case["dir"] / "obs.npy", obs)
    assert runtime.main([str(path), "--obs", str(case["dir"] / "obs.npy"), "--rows", "2"]) == 0
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["runtime"] == "onnxruntime" and line["rows"] == 2 and len(line["actions"][0]) == restored.action_dim


def test_huggingface_checkpoint_keeps_the_state_beside_the_weights(mo, tmp_path):
    """The Hugging Face path of the guide, with a small random BERT. No download."""
    transformers = pytest.importorskip("transformers", reason="transformers is not installed in this environment")
    import modelopt.torch.opt as mto
    import modelopt.torch.quantization as mtq

    mto.enable_huggingface_checkpointing()
    torch.manual_seed(SEED)
    config = transformers.BertConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                                     vocab_size=100, max_position_embeddings=32)
    baseline = transformers.BertModel(config).eval()
    ids = torch.randint(0, 100, (8, 16))

    def run(model):
        with torch.inference_mode():
            return model(input_ids=ids).last_hidden_state

    quantized = mtq.quantize(copy.deepcopy(baseline), copy.deepcopy(mtq.INT8_DEFAULT_CFG), lambda m: m(input_ids=ids))
    assert not torch.equal(run(quantized), run(baseline))

    quantized.save_pretrained(tmp_path / "with_state")
    assert (tmp_path / "with_state" / "modelopt_state.pth").exists()
    restored = transformers.BertModel.from_pretrained(tmp_path / "with_state").eval()
    assert torch.equal(run(restored), run(quantized))

    quantized.save_pretrained(tmp_path / "without_state", save_modelopt_state=False)
    assert not (tmp_path / "without_state" / "modelopt_state.pth").exists()
    plain = transformers.BertModel.from_pretrained(tmp_path / "without_state").eval()
    assert torch.equal(run(plain), run(baseline))  # the quantization is gone, with no error
