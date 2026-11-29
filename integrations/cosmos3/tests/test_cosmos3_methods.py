"""Tests of integrations/cosmos3/cosmos3_methods.py (ours).

Two groups:
  1. plain checks, which need numpy only,
  2. parity checks: each function against the code of third_party/cosmos-framework.
     They need the cosmos environment and are skipped without it.

Run from the repository root:
    source integrations/cosmos3/env.sh
    CUDA_VISIBLE_DEVICES="" $COSMOS_PY -m pytest -q -p no:cacheprovider integrations/cosmos3/tests/test_cosmos3_methods.py
CUDA_VISIBLE_DEVICES="": the framework stops at import on a V100 login node; the tests need no GPU.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cosmos3_methods as m  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
SUBMODULE = REPO / "third_party/cosmos-framework"
STATS_FILE = SUBMODULE / "cosmos_framework/data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json"
RNG = np.random.default_rng(0)


def random_rotvecs(count: int, max_angle: float = 2.5) -> np.ndarray:
    axis = RNG.normal(size=(count, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    return axis * RNG.uniform(0.0, max_angle, size=(count, 1))


# ---------------------------------------------------------------------------- plain checks

def test_mode_table_has_the_four_action_modes():
    assert sorted(m.MODE_SENTENCE) == ["forward_dynamics", "inverse_dynamics", "policy", "wam"]
    with pytest.raises(ValueError):
        m.sequence_plan("text2video", 17, 16)


def test_sequence_plan_says_what_is_given():
    """17 frames and 16 actions, the layout of the LIBERO and Bridge samples."""
    assert m.sequence_plan("forward_dynamics", 17, 16) == {"clean_video_latent_frames": [0], "clean_action_steps": list(range(16))}
    assert m.sequence_plan("inverse_dynamics", 17, 16) == {"clean_video_latent_frames": [0, 1, 2, 3, 4], "clean_action_steps": []}
    assert m.sequence_plan("wam", 17, 16) == {"clean_video_latent_frames": [0], "clean_action_steps": []}
    assert m.sequence_plan("policy", 17, 16) == {"clean_video_latent_frames": [0], "clean_action_steps": []}
    assert m.sequence_plan("wam", 17, 17)["clean_action_steps"] == [0]          # the first action holds the robot state


def test_rotation_round_trips():
    rotvecs = random_rotvecs(200)
    matrices = m.rotvec_to_matrix(rotvecs)
    assert np.allclose(matrices @ np.swapaxes(matrices, -1, -2), np.eye(3), atol=1e-12)     # a rotation
    assert np.allclose(np.linalg.det(matrices), 1.0, atol=1e-12)
    assert np.allclose(m.matrix_to_rotvec(matrices), rotvecs, atol=1e-9)
    assert np.allclose(m.rot6d_to_matrix(m.matrix_to_rot6d(matrices)), matrices, atol=1e-12)
    assert np.allclose(m.rotvec_to_matrix(np.zeros(3)), np.eye(3))
    assert np.allclose(m.matrix_to_rot6d(np.eye(3)), [1, 0, 0, 0, 1, 0])                  # "no rotation" as 6 numbers


def test_rot6d_projection_repairs_a_noisy_network_output():
    matrices = m.rotvec_to_matrix(random_rotvecs(50))
    noisy = m.matrix_to_rot6d(matrices) + RNG.normal(scale=0.02, size=(50, 6))
    repaired = m.rot6d_to_matrix(noisy, project=True)
    assert np.allclose(repaired @ np.swapaxes(repaired, -1, -2), np.eye(3), atol=1e-10)
    assert np.allclose(np.linalg.det(repaired), 1.0, atol=1e-10)
    raw = m.rot6d_to_matrix(noisy, project=False)
    assert not np.allclose(raw @ np.swapaxes(raw, -1, -2), np.eye(3), atol=1e-4)            # without the projection it is no rotation
    angle = np.linalg.norm(m.matrix_to_rotvec(repaired @ np.swapaxes(matrices, -1, -2)), axis=-1)
    assert angle.max() < 0.1                                                                # and it stays near the true rotation


def test_libero_action_layout_and_round_trip():
    raw = np.concatenate([RNG.normal(scale=0.3, size=(16, 3)), random_rotvecs(16, 0.3), RNG.integers(0, 2, size=(16, 1))], axis=1)
    model = m.libero_action_to_model(raw)
    assert model.shape == (16, 10)
    assert np.allclose(model[:, :3], raw[:, :3]) and np.allclose(model[:, 9], raw[:, 6])
    back = m.model_action_to_libero(model)
    assert back.shape == (16, 7)
    assert np.allclose(back[:, :6], raw[:, :6], atol=1e-9)
    assert np.allclose(back[:, 6], 1.0 - 2.0 * raw[:, 6])                                   # 0 -> +1 (close), 1 -> -1 (open)


def test_gripper_map_is_continuous_not_binary():
    """The code is 1 - 2 g with a clamp. The text above the upstream line says "binarizes"; 0.5 gives 0."""
    assert np.allclose(m.gripper_to_simulator([0.0, 0.25, 0.5, 1.0, 1.7, -0.4]), [1.0, 0.5, 0.0, -1.0, -1.0, 1.0])


def test_action_stats_and_normalization():
    rows = RNG.normal(loc=[0.0, 5.0, -2.0], scale=[1.0, 0.1, 3.0], size=(5000, 3))
    stats = m.action_stats(rows)
    assert set(stats) == {"q01", "q99", "mean", "std", "min", "max"}
    assert np.allclose(stats["mean"], rows.mean(0)) and np.allclose(stats["q99"], np.quantile(rows, 0.99, axis=0))
    normalized = m.normalize_action(rows, stats["q01"], stats["q99"])
    assert normalized.min() == -1.0 and normalized.max() == 1.0                              # the clamp cuts 2 % of the values
    assert np.allclose(m.normalize_action(stats["q01"], stats["q01"], stats["q99"]), -1.0)
    assert np.allclose(m.normalize_action(stats["q99"], stats["q01"], stats["q99"]), 1.0)
    free = m.normalize_action(rows, stats["q01"], stats["q99"], clamp=False)
    assert np.allclose(m.denormalize_action(free, stats["q01"], stats["q99"]), rows)        # without the clamp the scaling is exact
    inside = np.abs(free).max(axis=1) <= 1.0
    assert 0.9 < inside.mean() < 0.99
    assert np.allclose(m.denormalize_action(normalized[inside], stats["q01"], stats["q99"]), rows[inside])
    with pytest.raises(ValueError):
        m.action_stats(np.zeros((0, 3)))


def test_a_constant_action_number_does_not_divide_by_zero():
    q = np.array([0.5]), np.array([0.5])
    assert np.isfinite(m.normalize_action(np.array([[0.5], [0.6]]), *q, clamp=False)).all()


def test_pad_action():
    padded, raw_dim = m.pad_action(np.ones((16, 10)))
    assert padded.shape == (16, 64) and raw_dim == 10
    assert padded[:, :10].sum() == 160 and padded[:, 10:].sum() == 0
    with pytest.raises(ValueError):
        m.pad_action(np.ones((16, 65)))


def test_domain_aware_linear_uses_one_matrix_for_each_domain():
    weight_table = RNG.normal(size=(4, 6 * 3))
    bias_table = RNG.normal(size=(4, 3))
    x = RNG.normal(size=(2, 5, 6))
    out = m.domain_aware_linear(x, np.array([1, 3]), weight_table, bias_table)
    assert out.shape == (2, 5, 3)
    assert np.allclose(out[0], x[0] @ weight_table[1].reshape(6, 3) + bias_table[1])
    assert np.allclose(out[1], x[1] @ weight_table[3].reshape(6, 3) + bias_table[3])
    same_input = m.domain_aware_linear(np.stack([x[0], x[0]]), np.array([0, 2]), weight_table, bias_table)
    assert not np.allclose(same_input[0], same_input[1])                                     # same action, other robot type, other vector


def test_flow_interpolation_and_exact_sampling():
    data, noise = RNG.normal(size=(16, 10)), RNG.normal(size=(16, 10))
    mix, velocity = m.flow_interpolate(data, noise, 0.3)
    assert np.allclose(mix - 0.3 * velocity, data)                                           # one step along -velocity leads to the data
    assert np.allclose(m.flow_interpolate(data, noise, 0.0)[0], data) and np.allclose(m.flow_interpolate(data, noise, 1.0)[0], noise)

    def exact_velocity(x: np.ndarray, sigma: float) -> np.ndarray:
        return (x - data) / sigma                                                            # the velocity of a perfect network

    for steps in (1, 4, 30):
        sigmas = m.sigma_schedule(steps, shift=5.0)
        start = sigmas[0] * noise + (1.0 - sigmas[0]) * data
        assert np.allclose(m.euler_sample(exact_velocity, start, sigmas), data, atol=1e-9)


def test_shift_moves_the_noise_levels_up():
    levels = np.linspace(0.0, 1.0, 11)
    assert np.allclose(m.shift_sigma(levels, 1.0), levels)
    shifted = m.shift_sigma(levels, 5.0)
    assert shifted[0] == 0.0 and shifted[-1] == 1.0 and (shifted[1:-1] > levels[1:-1]).all()
    assert m.shift_sigma(0.5, 5.0) == pytest.approx(5.0 / 6.0)
    schedule = m.sigma_schedule(30, 5.0)
    assert len(schedule) == 31 and schedule[-1] == 0.0 and (np.diff(schedule) < 0).all()
    assert (schedule[:-1] > 0.5).sum() == 25                                                 # with shift 5: 25 of 30 steps start above noise level 0.5
    assert (m.sigma_schedule(30, 1.0)[:-1] > 0.5).sum() == 15                               # without a shift: 15 of 30


def test_picture_size_of_the_libero_policy():
    """Two 256 x 256 views side by side: the model sees them as 160 x 160 each, in 300 tokens."""
    canvas = m.closest_canvas(256, 512)
    assert canvas == (320, 192)                                                              # width, height
    assert m.fit_into_canvas(256, 512, canvas) == (160, 320)                                 # 32 rows at the bottom are a mirror image
    assert m.vision_token_count(canvas, frames=17) == 6 * 10 * 5 == 300
    assert m.closest_canvas(256, 256) == (256, 256)
    assert m.fit_into_canvas(100, 100, (256, 256)) == (100, 100)                             # no upscaling


# ---------------------------------------------------------------------------- parity with cosmos-framework

@pytest.fixture(scope="module")
def framework(monkeypatch_module):
    monkeypatch_module.setenv("CUDA_VISIBLE_DEVICES", "")
    pytest.importorskip("cosmos_framework")
    pytest.importorskip("torch")
    try:
        from cosmos_framework.data.generator.action.utils import pose_utils, transforms
    except Exception as error:
        pytest.skip(f"cosmos-framework does not import here: {type(error).__name__}: {str(error)[:80]}")
    return types.SimpleNamespace(pose_utils=pose_utils, transforms=transforms)


@pytest.fixture(scope="module")
def monkeypatch_module():
    patch = pytest.MonkeyPatch()
    yield patch
    patch.undo()


@pytest.mark.parametrize("mode", ["forward_dynamics", "inverse_dynamics", "wam", "policy"])
@pytest.mark.parametrize("lengths", [(17, 16), (17, 17), (5, 4), (33, 32), (9, 16), (9, 17), (1, 16)])
def test_parity_sequence_plan(framework, mode, lengths):
    video_length, action_length = lengths
    theirs = framework.transforms.build_sequence_plan_from_mode(mode, video_length, action_length)
    ours = m.sequence_plan(mode, video_length, action_length)
    assert ours["clean_video_latent_frames"] == list(theirs.condition_frame_indexes_vision)
    assert ours["clean_action_steps"] == list(theirs.condition_frame_indexes_action)


def test_parity_mode_sentences(framework):
    assert m.MODE_SENTENCE == framework.transforms.ACTION_MODE_DESCRIPTIONS


def test_parity_rotations(framework):
    convert = framework.pose_utils.convert_rotation
    rotvecs = random_rotvecs(300).astype(np.float32)
    matrices = convert(rotvecs, "axisangle", "matrix")
    assert np.allclose(m.rotvec_to_matrix(rotvecs), matrices, atol=2e-6)
    assert np.allclose(m.matrix_to_rot6d(matrices), convert(matrices, "matrix", "rot6d"), atol=1e-7)
    assert np.allclose(m.matrix_to_rotvec(matrices), convert(matrices, "matrix", "axisangle"), atol=2e-5)
    noisy = (convert(matrices, "matrix", "rot6d") + RNG.normal(scale=0.02, size=(300, 6))).astype(np.float32)
    assert np.allclose(m.rot6d_to_matrix(noisy, project=True), convert(noisy, "rot6d", "matrix", normalize_matrix=True), atol=2e-5)
    assert np.allclose(m.rot6d_to_matrix(noisy, project=False), convert(noisy, "rot6d", "matrix"), atol=1e-6)


def test_parity_libero_action_layout(framework):
    import torch  # noqa: F401
    from cosmos_framework.data.generator.action.datasets.libero_lerobot_dataset import LIBEROLeRobotDataset

    raw = np.concatenate([RNG.normal(scale=0.3, size=(16, 3)), random_rotvecs(16, 0.5), RNG.integers(0, 2, size=(16, 1))], axis=1).astype(np.float32)
    theirs = LIBEROLeRobotDataset._build_frame_wise_action(types.SimpleNamespace(_rotation_space="6d"), raw).numpy()
    assert theirs.shape == (16, 10)
    assert np.allclose(m.libero_action_to_model(raw), theirs, atol=2e-6)


def test_parity_model_action_to_simulator(framework):
    client = pytest.importorskip("cosmos_framework.simulation.libero.closed_loop_eval")
    matrices = m.rotvec_to_matrix(random_rotvecs(32, 0.5))
    actions = np.concatenate([RNG.normal(scale=0.3, size=(32, 3)), m.matrix_to_rot6d(matrices) + RNG.normal(scale=0.01, size=(32, 6)),
                              RNG.uniform(-0.2, 1.2, size=(32, 1))], axis=1).astype(np.float32)
    ours = m.model_action_to_libero(actions)
    for index, action in enumerate(actions):
        delta = client._framewise_action_to_delta(action, "6d")
        theirs = client._remap_gripper(delta.tolist(), "zero_one")
        assert np.allclose(ours[index], theirs, atol=3e-5), index


def test_parity_action_stats(framework):
    spec = importlib.util.spec_from_file_location("upstream_compute_action_stats", SUBMODULE / "tools/compute_action_stats.py")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    rows = RNG.normal(size=(3000, 7))
    theirs = upstream.compute_stats(iter([rows[:1000], rows[1000:]]), reservoir_size=50_000)
    ours = m.action_stats(rows)
    for key in ("q01", "q99", "mean", "std", "min", "max"):
        assert np.allclose(ours[key], theirs[key], atol=1e-9), key


def test_parity_normalization_with_the_bundled_libero_statistics(framework):
    import torch
    from cosmos_framework.data.generator.action.utils.action_processing import resolve_action_normalization

    stats = json.loads(STATS_FILE.read_text())["global_raw"]            # quantile_rot reads this key
    tensors = {key: torch.tensor(value, dtype=torch.float64) for key, value in stats.items()}
    normalizer = resolve_action_normalization("quantile", tensors, apply_forward_clamp=True)
    q01, q99 = np.array(stats["q01"]), np.array(stats["q99"])
    actions = RNG.normal(size=(64, 10)) * (q99 - q01) + (q99 + q01) / 2.0
    assert np.allclose(m.normalize_action(actions, q01, q99), normalizer.normalize_action(torch.from_numpy(actions)).numpy(), atol=1e-9)
    model_values = RNG.uniform(-1, 1, size=(64, 10))
    assert np.allclose(m.denormalize_action(model_values, q01, q99), normalizer.denormalize_action(torch.from_numpy(model_values)).numpy(), atol=1e-9)


def test_parity_domain_aware_linear(framework):
    import torch
    from cosmos_framework.model.generator.mot.domain_aware_linear import DomainAwareLinear

    torch.manual_seed(0)
    layer = DomainAwareLinear(input_size=64, output_size=24, num_domains=32).double()
    layer.bias.weight.data.normal_()
    x = torch.randn(3, 16, 64, dtype=torch.float64)
    domain_id = torch.tensor([0, 7, 31])
    ours = m.domain_aware_linear(x.numpy(), domain_id.numpy(), layer.fc.weight.detach().numpy(), layer.bias.weight.detach().numpy())
    assert np.allclose(ours, layer(x, domain_id).detach().numpy(), atol=1e-10)


def test_parity_flow_interpolation(framework):
    import torch

    # This order matters: rectified_flow and algorithm.loss import each other. Alone, rectified_flow stops with
    # "cannot import name 'RectifiedFlow' from partially initialized module".
    import cosmos_framework.model.generator.algorithm.loss  # noqa: F401
    from cosmos_framework.model.generator.diffusion.rectified_flow import RectifiedFlow

    data, noise = torch.randn(4, 16, 10, dtype=torch.float64), torch.randn(4, 16, 10, dtype=torch.float64)
    mix, velocity = RectifiedFlow.get_interpolation(None, [noise], [data], [torch.tensor(0.3, dtype=torch.float64)])
    ours_mix, ours_velocity = m.flow_interpolate(data.numpy(), noise.numpy(), 0.3)
    assert np.allclose(ours_mix, mix[0].numpy()) and np.allclose(ours_velocity, velocity[0].numpy())


@pytest.mark.parametrize("shift", [1.0, 5.0, 10.0])
@pytest.mark.parametrize("steps", [4, 30])
def test_parity_noise_levels_of_the_sampler(framework, shift, steps):
    from cosmos_framework.model.generator.diffusion.samplers.fm_solvers_unipc import FlowUniPCMultistepScheduler

    scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
    scheduler.set_timesteps(steps, shift=shift)
    assert np.allclose(m.sigma_schedule(steps, shift), scheduler.sigmas.numpy(), atol=1e-6)


def test_parity_picture_size(framework):
    import torch

    assert m.closest_canvas(256, 512) == framework.transforms.find_closest_target_size(256, 512, "256")
    for height, width in ((256, 512), (256, 256), (480, 640), (100, 100)):
        canvas = framework.transforms.find_closest_target_size(height, width, "256")
        assert m.closest_canvas(height, width) == canvas
        data = {"video": torch.zeros(3, 2, height, width, dtype=torch.uint8)}
        framework.transforms.reflection_pad_to_target(data, ["video"], True, canvas[0], canvas[1])
        target_h, target_w, fit_h, fit_w = (int(value) for value in data["image_size"])
        assert (target_w, target_h) == canvas and data["video"].shape[-2:] == (target_h, target_w)
        assert m.fit_into_canvas(height, width, canvas) == (fit_h, fit_w)


def test_parity_vision_token_count(framework):
    import torch
    from cosmos_framework.data.generator.sample_token_counter import SampleTokenCounter

    counter = SampleTokenCounter(tokenizer_spatial_compression_factor=16, tokenizer_temporal_compression_factor=4, patch_spatial=2)
    for (width, height), frames in (((320, 192), 17), ((256, 256), 17), ((832, 480), 33), ((320, 192), 1)):
        sample = {"video": torch.zeros(3, frames, height, width), "action": [torch.zeros(16, 64)]}
        understanding, generation = counter._compute_token_split_per_sample(sample)
        assert understanding == 0
        assert generation == m.vision_token_count((width, height), frames) + 16          # one token for each action step


def test_parity_canvas_table(framework):
    from cosmos_framework.data.generator.utils import VIDEO_RES_SIZE_INFO

    assert m.CANVAS_256 == {key: tuple(value) for key, value in VIDEO_RES_SIZE_INFO["256"].items()}
