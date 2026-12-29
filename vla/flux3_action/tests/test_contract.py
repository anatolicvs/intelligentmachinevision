"""The DROID data contract of FLUX 3 Action, checked against computations that do not use the model code."""

from __future__ import annotations

import json
from fractions import Fraction
from math import floor

import numpy as np
import pytest
import torch

from vla.flux3_action import pins

packing = pytest.importorskip("lerobot.policies.flux3.f3.packing")
positional = pytest.importorskip("lerobot.policies.flux3.f3.positional")


def numpy_canvas(wrist, left, right, canvas_hw=(544, 736)):
    """Wrist on top at full size, exteriors at half size side by side, reflect pad right and bottom, [-1, 1]."""
    def half(img):  # bilinear at scale 1/2 without antialias samples between 2x2 pixels: a box average
        h, w, c = img.shape
        return img.reshape(h // 2, 2, w // 2, 2, c).mean(axis=(1, 3))

    composite = np.concatenate([wrist, np.concatenate([half(left), half(right)], axis=1)], axis=0)
    ph, pw = canvas_hw[0] - composite.shape[0], canvas_hw[1] - composite.shape[1]
    canvas = np.pad(composite, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    return canvas * 2 - 1


def test_canvas_matches_independent_numpy():
    rng = np.random.default_rng(0)
    cams = [rng.random((360, 640, 3)) for _ in range(3)]
    expect = numpy_canvas(*cams)
    t = torch.tensor(np.stack(cams), dtype=torch.float32).permute(0, 3, 1, 2)[:, None]  # (3, T=1, 3, H, W)
    got = packing.compose_canvas(t, "droid", pins.CANVAS_HW)[:, 0].permute(1, 2, 0).numpy()
    assert got.shape == (544, 736, 3)
    np.testing.assert_allclose(got, expect, atol=2e-6)


def test_content_region_and_latent_tokens():
    # 360 + 180 rows, 640 columns of content; the VAE divides by 32 in space and 4 in time (causal first frame).
    assert packing.latent_hw((540, 640)) == (17, 20)
    assert -(-540 // 32) * -(-640 // 32) == 340
    window = pins.CHUNK + 1  # the observed frame and the 32 frames the actions produce
    assert packing.latent_frames(window) == 1 + (window - 1) // 4 == 9
    predicted_video_tokens = 340 * (packing.latent_frames(window) - 1)
    assert predicted_video_tokens == 2720
    # action_loss_weight 50 of the native config balances 32 action tokens against 2720 video tokens
    assert round(32 * 50 / 2720, 3) == 0.588


def test_action_time_ids_on_the_10ms_clock():
    ids = positional.times_to_ids(packing.default_action_times(1, pins.CHUNK, pins.FPS))[0].tolist()
    exact = [floor(Fraction(100 * (k + 1), 15)) for k in range(pins.CHUNK)]  # floor((k + 1) / 15 s / 10 ms)
    assert ids == exact
    assert ids[:4] == [6, 13, 20, 26] and ids[-1] == 213


def test_video_time_ids_share_the_clock():
    ids = packing.video_time_ids(9, 0, 1, fps=pins.FPS)[0].tolist()
    assert ids == [floor(Fraction(400 * i, 15)) for i in range(9)]
    # the last predicted latent frame and the last action land on the same id: frame 32 at 32/15 s
    last_action = positional.times_to_ids(packing.default_action_times(1, pins.CHUNK, pins.FPS))[0, -1].item()
    assert ids[-1] == last_action == 213


def test_action_tokens_scale_and_ids():
    state = torch.randn(1, 1, 8)
    actions = torch.randn(1, pins.CHUNK, 8)
    out = packing.pack_actions(state, actions, packing.default_action_times(1, pins.CHUNK, pins.FPS),
                               "m", scale=2.0)
    torch.testing.assert_close(out["x_m_cond"][0], (state[0] * 2).float())
    torch.testing.assert_close(out["x_m"][0].float(), (actions[0] * 2).bfloat16().float())
    assert out["x_m_cond_ids"][0].tolist() == [[0, 0, 0, 0]]  # (t, h, w, l): the state sits at t = 0
    assert [r[0] for r in out["x_m_ids"][0].tolist()][:3] == [6, 13, 20]


def test_flow_matching_interpolant():
    """Training pairs: x_t = t eps + (1 - t) x0 with the velocity target eps - x0 (one t per sample)."""
    x0 = torch.randn(3, 5, 8)
    t = torch.tensor([0.0, 0.25, 1.0])
    g = torch.Generator().manual_seed(0)
    xt, target = packing.add_noise(x0, t, generator=g)
    eps = torch.randn(x0.shape, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(xt, t.view(-1, 1, 1) * eps + (1 - t.view(-1, 1, 1)) * x0)
    torch.testing.assert_close(target, eps - x0)
    torch.testing.assert_close(xt[0], x0[0])  # t = 0 is the data, t = 1 is pure noise
    torch.testing.assert_close(xt[2], eps[2])


@pytest.mark.skipif(not (pins.HUB_DIR / "config.json").exists(), reason="package not downloaded")
def test_package_config_matches_the_card():
    cfg = json.loads((pins.HUB_DIR / "config.json").read_text())
    assert cfg["camera_layout"] == "droid" and tuple(cfg["canvas_hw"]) == pins.CANVAS_HW
    assert cfg["camera_keys"] == list(pins.CAMERA_KEYS)
    assert cfg["chunk_size"] == cfg["n_action_steps"] == pins.CHUNK and cfg["fps"] == pins.FPS
    assert cfg["input_features"]["observation.state"]["shape"] == [pins.STATE_DIM]
    assert cfg["output_features"]["action"]["shape"] == [pins.STATE_DIM]
    for key in pins.CAMERA_KEYS:
        assert cfg["input_features"][key]["shape"] == [3, *pins.CAMERA_HW]
    assert (cfg["sampler"], cfg["num_inference_steps"], cfg["sampler_shift"]) == ("cosmos_unipc", 4, 5.0)
    assert (cfg["guidance_scale"], cfg["guidance_scale_action"]) == (4.0, 1.0)
    assert set(cfg["normalization_mapping"].values()) == {"IDENTITY"}
    assert cfg["gripper_flip_dims"] == [-1] and cfg["action_scale"] == 2.0
    assert cfg["conditioning"] == "frame" and cfg["action_representation"] == "absolute"


@pytest.mark.skipif(not (pins.HUB_DIR / "config.json").exists(), reason="package not downloaded")
def test_lerobot_parses_the_package_config():
    from lerobot.configs.policies import PreTrainedConfig

    cfg = PreTrainedConfig.from_pretrained(str(pins.HUB_DIR))
    assert cfg.type == "flux3"
    assert cfg.window_frames == pins.CHUNK + 1
    assert tuple(cfg.content_hw) == (540, 640)
    assert cfg.image_observation_delta_indices == list(range(pins.CHUNK + 1))
    assert cfg.action_delta_indices == list(range(pins.CHUNK))


@pytest.mark.skipif(not (pins.HUB_DIR / "variants").exists(), reason="variants not downloaded")
@pytest.mark.parametrize("variant", ["gd", "sd"])
def test_distilled_variants_change_only_the_sampler(variant):
    root = json.loads((pins.HUB_DIR / "config.json").read_text())
    other = json.loads((pins.HUB_DIR / "variants" / variant / "config.json").read_text())
    diff = {k for k in root.keys() | other.keys() if root.get(k) != other.get(k)}
    expect = {"gd": {"guidance_scale"}, "sd": {"guidance_scale", "num_inference_steps"}}[variant]
    assert diff == expect
    assert other["guidance_scale"] == 1.0 and other["guidance_scale_action"] == 1.0
    assert other["num_inference_steps"] == pins.VARIANTS[variant]["steps"]
