"""The NumPy forward pass against direct loops, and against PyTorch where PyTorch exists."""

import numpy as np
import pytest

from integrations.serving_reliability import backends, policy_net


def test_layout_matches_the_trained_actor():
    shapes = policy_net.layer_names()
    assert policy_net.OBS_DIM == 801 and policy_net.ACTION_DIM == 6
    assert shapes["fc0_w"] == (256, 545)  # 33 state values + 32 x 4 x 4 image code
    assert shapes["conv0_w"] == (16, 3, 5, 5) and shapes["conv1_w"] == (32, 16, 3, 3)
    assert policy_net.parameter_count(policy_net.random_weights()) == 245_094


def test_padding_rule():
    assert policy_net.conv_padding(16, 5, 2) == 2  # 16 -> 8
    assert policy_net.conv_padding(8, 3, 2) == 1  # 8 -> 4


def test_conv2d_against_loops():
    rng = np.random.default_rng(0)
    x, w, b = rng.normal(size=(2, 3, 7, 7)), rng.normal(size=(4, 3, 3, 3)), rng.normal(size=4)
    stride, pad = 2, 1
    fast = policy_net.conv2d(x, w, b, stride, pad)
    padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    size = (7 + 2 * pad - 3) // stride + 1
    slow = np.zeros((2, 4, size, size))
    for n in range(2):
        for o in range(4):
            for i in range(size):
                for j in range(size):
                    patch = padded[n, :, i * stride:i * stride + 3, j * stride:j * stride + 3]
                    slow[n, o, i, j] = (patch * w[o]).sum() + b[o]
    assert fast.shape == slow.shape
    np.testing.assert_allclose(fast, slow, atol=1e-12)


def test_forward_shape_and_batch_independence():
    weights = policy_net.random_weights(1)
    obs = policy_net.sample_observations(weights, 9, seed=2)
    together = policy_net.forward(weights, obs)
    assert together.shape == (9, 6) and together.dtype == np.float32
    alone = np.concatenate([policy_net.forward(weights, obs[i:i + 1]) for i in range(9)])
    np.testing.assert_allclose(together, alone, atol=1e-5)  # a batch must not change an answer
    with pytest.raises(ValueError):
        policy_net.forward(weights, obs[:, :-1])


def test_weight_file_round_trip(tmp_path):
    weights = policy_net.random_weights(3)
    path = tmp_path / "actor.npz"
    policy_net.save_weights(path, weights)
    loaded = policy_net.load_weights(path)
    assert all(np.array_equal(weights[k], loaded[k]) for k in weights)
    broken = dict(weights, fc0_w=weights["fc0_w"][:, :-1])
    policy_net.save_weights(path, broken)
    with pytest.raises(ValueError):
        policy_net.load_weights(path)


def test_numpy_backend_decodes_and_answers():
    backend = backends.NumpyPolicyBackend(seed=4)
    backend.load()
    backend.warmup()
    obs = policy_net.sample_observations(backend.weights, 3)
    answers = backend.infer([backend.decode(row.tobytes()) for row in obs])
    got = np.stack([np.frombuffer(a, dtype="<f4") for a in answers])
    np.testing.assert_array_equal(got, policy_net.forward(backend.weights, obs))
    with pytest.raises(ValueError):
        backend.decode(b"too short")


def test_torch_module_matches_numpy():
    torch = pytest.importorskip("torch")
    weights = policy_net.random_weights(5)
    obs = policy_net.sample_observations(weights, 32, seed=6)
    with torch.inference_mode():
        got = backends.build_torch_actor(weights)(torch.from_numpy(obs)).numpy()
    np.testing.assert_allclose(got, policy_net.forward(weights, obs), atol=1e-4)
