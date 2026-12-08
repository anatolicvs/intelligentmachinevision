"""Export of a policy (safetensors, ONNX dynamic and batch 1) and its parity with the PyTorch checkpoint.

    python -m pytest -q integrations/drone_mujoco/rl/tests/test_export.py
"""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    from integrations.drone_mujoco.rl.export import export
    from integrations.drone_mujoco.rl.ppo import RunningNorm, build_actor_critic
    from integrations.drone_mujoco.rl.x2_gate_env import ACT_DIM, OBS_DIM, stage_config

    torch.manual_seed(0)
    net = build_actor_critic(OBS_DIM, ACT_DIM, -0.7)
    for p in net.actor.parameters():  # larger weights than the init, so the actions are not all near 0
        p.data.normal_(0.0, 0.3)
    norm = RunningNorm(OBS_DIM)
    rng = np.random.default_rng(0)
    norm.update(rng.normal(size=OBS_DIM), rng.uniform(0.5, 2.0, OBS_DIM), 1000.0)
    d = tmp_path_factory.mktemp("export")
    ck = d / "ckpt.pt"
    torch.save({"model": net.state_dict(), "norm": norm.state(), "steps": 123, "env": stage_config("nominal").to_dict()}, ck)
    parity = export(str(ck), str(d / "out"), n_parity=256)
    return d / "out", parity


def test_parity_passes(exported):
    out, parity = exported
    assert parity["pass"], parity
    for name in ("model.safetensors", "config.json", "policy.onnx", "policy_b1.onnx", "io_spec.json", "parity.json"):
        assert (out / name).exists()


def test_onnx_shapes(exported):
    import onnxruntime as ort

    out, _ = exported
    dyn = ort.InferenceSession(str(out / "policy.onnx"), providers=["CPUExecutionProvider"])
    b1 = ort.InferenceSession(str(out / "policy_b1.onnx"), providers=["CPUExecutionProvider"])
    assert dyn.get_inputs()[0].name == "obs" and dyn.get_outputs()[0].name == "action"
    assert isinstance(dyn.get_inputs()[0].shape[0], str) and b1.get_inputs()[0].shape == [1, 46]
    x = np.random.default_rng(1).normal(size=(5, 46)).astype(np.float32)
    a = dyn.run(None, {"obs": x})[0]
    assert a.shape == (5, 4) and np.all(np.abs(a) <= 1.0)
    io = json.loads((out / "io_spec.json").read_text())
    assert io["policy.onnx"]["opset"] == 17 and io["policy_b1.onnx"]["inputs"][0]["shape"] == [1, 46]


def test_config_has_no_absolute_paths(exported):
    out, _ = exported
    text = (out / "config.json").read_text()
    assert "/data" not in text and "/home" not in text
