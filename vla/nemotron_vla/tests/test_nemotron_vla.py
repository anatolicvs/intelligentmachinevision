"""Tests of the Nemotron-VLA lesson (ours). CPU only; run in the lesson environment from the repository root:

    $NVLA/venv/bin/python -m pytest vla/nemotron_vla/tests -q
"""

from __future__ import annotations

import pickle
import socket
import struct
import subprocess

import numpy as np
import pytest
import torch

from vla.nemotron_vla import data, pins, train, upstream, wire


# ---- wire format ---------------------------------------------------------------------------------------------
def test_wire_round_trip_keeps_meta_dtypes_and_values():
    rng = np.random.default_rng(0)
    arrays = {"images_side": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
              "obs": rng.normal(size=24).astype(np.float32), "ids": np.arange(5, dtype=np.int32)}
    meta, out = wire.decode(wire.encode({"op": "act", "seed": 3}, arrays))
    assert meta == {"op": "act", "seed": 3}
    for k, v in arrays.items():
        assert out[k].dtype == v.dtype and np.array_equal(out[k], v)


def test_wire_refuses_dtypes_outside_the_list_and_wrong_sizes():
    with pytest.raises(TypeError):
        wire.encode({}, {"x": np.zeros(3, np.float16)})
    header = b'{"meta":{},"arrays":[{"name":"x","dtype":"object","shape":[1]}]}'
    with pytest.raises(ValueError):
        wire.decode(struct.pack(">I", len(header)) + header + b"\0" * 8)
    good = wire.encode({}, {"x": np.zeros(4, np.float32)})
    with pytest.raises(ValueError):
        wire.decode(good[:-1])                       # one payload byte missing


def test_wire_over_a_socket_pair():
    a, b = socket.socketpair()
    try:
        wire.send(a, {"op": "hello"}, {"v": np.linspace(0, 1, 1000, dtype=np.float64)})
        meta, arrays = wire.recv(b)
        assert meta["op"] == "hello" and arrays["v"][-1] == 1.0
    finally:
        a.close()
        b.close()


# ---- digests, files, statistics ------------------------------------------------------------------------------
def test_digest_depends_on_content_not_on_key_order():
    x = {"a": np.arange(6, dtype=np.float32).reshape(2, 3), "b": np.ones(2, np.int32)}
    y = {"b": np.ones(2, np.int32), "a": np.arange(6, dtype=np.float32).reshape(2, 3)}
    assert data.digest(x) == data.digest(y)
    z = dict(x, a=x["a"].copy())
    z["a"].view(np.uint32)[0, 0] ^= 1                # flip one bit
    assert data.digest(z) != data.digest(x)
    assert data.digest({"a": x["a"].reshape(3, 2)}) != data.digest({"a": x["a"]})   # the shape counts


def test_save_load_round_trip_and_tamper_check(tmp_path):
    arrays = {"obs": np.random.default_rng(1).normal(size=(10, 4)).astype(np.float32)}
    d = data.save(tmp_path / "f.npz", arrays, {"note": "x"})
    back, meta = data.load(tmp_path / "f.npz")
    assert meta["digest"] == d and np.array_equal(back["obs"], arrays["obs"])
    np.savez_compressed(tmp_path / "g.npz", meta=np.array(f'{{"digest": "{d}"}}'), obs=arrays["obs"] + 1)
    with pytest.raises(ValueError):
        data.load(tmp_path / "g.npz")


@pytest.mark.parametrize("k,n", [(0, 10), (6, 9), (17, 20), (20, 20), (1, 1)])
def test_wilson_interval_solves_the_score_equation(k, n):
    """The Wilson bounds are the roots p of (k/n - p)^2 = z^2 p (1 - p) / n (Wilson 1927)."""
    z = 1.959964
    lo, hi = data.wilson(k, n)
    q = k / n
    roots = np.sort(np.roots([1 + z * z / n, -(2 * q + z * z / n), q * q]).real)
    assert np.allclose([lo, hi], np.clip(roots, 0, 1), atol=1e-12)
    assert lo <= q <= hi


def test_normalize_inverts_and_floor_keeps_constant_columns_finite():
    x = np.random.default_rng(2).normal(3, 2, size=(500, 3)).astype(np.float32)
    x[:, 2] = 7.0
    s = data.stats(x)
    assert s["std"][2] == pytest.approx(1e-3)
    assert np.allclose(data.denormalize(data.normalize(x, s), s), x, atol=1e-5)
    assert np.allclose(data.normalize(x, s)[:, :2].mean(0), 0, atol=1e-5)


def test_episode_plan_alternates_goals_with_distinct_seeds():
    plan = data.episode_plan(100, 3, ["left", "right"])
    assert [g for _, g, _ in plan] == ["left", "right"] * 3
    assert [s for _, _, s in plan] == list(range(100, 106))


# ---- what each policy sees -----------------------------------------------------------------------------------
def test_vla_state_never_contains_the_goal():
    obs = np.arange(24, dtype=np.float32)[None]
    for name, slices in pins.SO101_VARIANTS.items():
        cols = train.select(obs, train.parse_slices(",".join(f"{a}:{b}" for a, b in slices)))[0]
        assert not set(cols.astype(int)) & {15, 16, 17}, name          # cube -> goal
    assert train.select(obs, [(0, 12), (18, 24)]).shape[1] == 18
    assert train.select(obs, [(0, 15), (18, 24)]).shape[1] == 21


# ---- pins ------------------------------------------------------------------------------------------------------
def recorded(path: str) -> str:
    out = subprocess.run(["git", "-C", str(pins.REPO), "ls-tree", "HEAD", path], capture_output=True, text=True)
    if out.returncode or not out.stdout:
        pytest.skip("not a git checkout")
    return out.stdout.split()[2]


def test_pins_match_the_submodule_commits_of_the_repository():
    assert pins.PLAYGROUND_COMMIT == recorded("third_party/mujoco_playground")
    assert pins.UPSTREAM_COMMIT == recorded("third_party/nemotron-vla")


# ---- upstream model: schedule, sampler, repeatable training --------------------------------------------------
@pytest.fixture(scope="module")
def m():
    return upstream.models()


def test_beta_schedule_is_the_linear_ddpm_schedule(m):
    cfg = m.DiffusionConfig(T=20, action_dim=4, cond_dim=8)
    betas, alphas, alpha_bar = [torch.as_tensor(v, dtype=torch.float64) for v in m.make_beta_schedule(cfg)][:3]
    ref = np.linspace(1e-4, 0.02, 20)                # Ho et al. 2020, section 4: linear from 1e-4 to 0.02
    assert np.allclose(betas.numpy(), ref, atol=1e-7)
    assert np.allclose(alpha_bar.numpy(), np.cumprod(1 - ref), atol=1e-6)


def test_sampler_returns_x0_when_the_denoiser_is_an_oracle(m):
    """With the true noise, x0_pred = x0 at every reverse step, so the sample is x0 (upstream sample())."""
    torch.manual_seed(0)
    cfg = m.DiffusionConfig(T=20, action_dim=4, cond_dim=8)
    head = m.DiffusionPolicyHead(cfg)
    x0 = torch.tensor([[0.3, -0.7, 0.1, 0.9]])

    class Oracle(torch.nn.Module):
        def forward(self, x_t, t, cond):
            ab = head.alpha_bar[t].unsqueeze(-1)
            return (x_t - ab.sqrt() * x0) / (1 - ab).sqrt()

    head.denoise_net = Oracle()
    out = head.sample(torch.zeros(1, 8))
    assert torch.allclose(out, x0, atol=1e-5)



def test_upstream_schedule_never_reaches_noise_and_the_reverse_step_is_not_the_ddpm_posterior(m):
    """Two facts of upstream models.py that the README reports (section "Gaps").

    1. T = 20 with linear betas 1e-4..0.02: alpha_bar at the last step is 0.8168. The noisiest training input is
       0.904 x0 + 0.428 eps, but sample() starts from pure noise N(0, I). (Ho et al. 2020 use T = 1000: 4.0e-5.)
    2. sample() steps to sqrt(alpha_t) x0_pred + sqrt(beta_t) z. The DDPM posterior q(x_{t-1} | x_t, x0)
       (Ho et al. 2020, eq. 6 and 7) has another mean and the variance beta_tilde_t.
    """
    head = m.DiffusionPolicyHead(m.DiffusionConfig(T=20, action_dim=1, cond_dim=4))
    ab = head.alpha_bar.double()
    assert abs(ab[-1].item() - 0.81678) < 1e-4
    assert abs(ab[-1].sqrt().item() - 0.90376) < 1e-4 and abs((1 - ab[-1]).sqrt().item() - 0.42805) < 1e-4

    # The first reverse step (t = 19): upstream adds noise of std sqrt(beta_t); the DDPM posterior has std
    # sqrt(beta_tilde_t); the network saw inputs of noise std sqrt(1 - alpha_bar_{t-1}) at t - 1.
    t = 19
    b = head.betas.double()
    beta_tilde = (1 - ab[t - 1]) / (1 - ab[t]) * b[t]
    assert abs(b[t].sqrt().item() - 0.14142) < 1e-4          # upstream step noise
    assert abs(beta_tilde.sqrt().item() - 0.13478) < 1e-4    # DDPM posterior std
    assert abs((1 - ab[t - 1]).sqrt().item() - 0.40810) < 1e-4  # noise level the network was trained on at t-1

def test_q_sample_has_the_closed_form_marginal(m):
    cfg = m.DiffusionConfig(T=20, action_dim=2, cond_dim=4)
    head = m.DiffusionPolicyHead(cfg)
    x0 = torch.tensor([[1.0, -2.0]]).repeat(200_000, 1)
    t = torch.full((200_000,), 12, dtype=torch.long)
    g = torch.Generator().manual_seed(1)
    xt = head.q_sample(x0, t, torch.randn(x0.shape, generator=g))
    ab = float(head.alpha_bar[12])
    # Mean sqrt(ab) x0, variance 1 - ab; 200 000 draws: 6 standard errors.
    assert np.allclose(xt.mean(0).numpy(), np.sqrt(ab) * np.array([1.0, -2.0]), atol=6 * np.sqrt((1 - ab) / 2e5))
    assert np.allclose(xt.var(0).numpy(), 1 - ab, atol=6 * (1 - ab) * np.sqrt(2 / 2e5))


def tiny_features(seed=0):
    rng = np.random.default_rng(seed)
    n = 300
    arrays = {"radio_cam": rng.normal(size=(n, 16)).astype(np.float32),
              "obs": rng.normal(size=(n, 6)).astype(np.float32),
              "actions": rng.uniform(-1, 1, size=(n, 3)).astype(np.float32),
              "instruction_id": rng.integers(0, 2, n).astype(np.int32),
              "text_emb": rng.normal(size=(2, 12)).astype(np.float32)}
    meta = {"radio_dim": 16, "nemotron_dim": 12, "cameras": ["cam"]}
    return arrays, meta


def test_training_twice_from_one_seed_gives_identical_weights():
    arrays, meta = tiny_features()
    cfg = dict(pins.TRAIN, epochs=2, batch_size=64, d_model=32)
    a = train.train_once(arrays, meta, ["cam"], [(0, 4)], True, cfg, "cpu", log=False)
    b = train.train_once(arrays, meta, ["cam"], [(0, 4)], True, cfg, "cpu", log=False)
    c = train.train_once(arrays, meta, ["cam"], [(0, 4)], True, dict(cfg, seed=1), "cpu", log=False)
    assert a["digest"] == b["digest"] and a["losses"] == b["losses"]
    assert c["digest"] != a["digest"]
    torch.use_deterministic_algorithms(False)


# ---- images ----------------------------------------------------------------------------------------------------
def test_prepare_image_is_close_to_the_upstream_pil_path():
    """Upstream: PIL bicubic resize to 224 and centre crop (models.py, extract_radio_features). Ours: torch bicubic
    with antialias on the uint8 tensor, then rounding. The two differ by a few grey levels at most."""
    import torchvision.transforms as T

    from vla.nemotron_vla import encoders

    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:480, 0:480]
    img = np.stack([(xx * 0.5) % 256, (yy * 0.4) % 256, (xx + yy) % 256], -1).astype(np.uint8)
    img = np.clip(img.astype(int) + rng.integers(-3, 4, img.shape), 0, 255).astype(np.uint8)
    ours = encoders.prepare_image(img).astype(int)
    pil = T.Compose([T.ToPILImage(), T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224)])
    ref = np.asarray(pil(img)).astype(int)
    assert ours.shape == (224, 224, 3)
    assert np.abs(ours - ref).mean() < 1.5
    same = encoders.prepare_image(ref.astype(np.uint8))
    assert np.array_equal(same, ref.astype(np.uint8))             # a 224 x 224 frame stays as it is


def test_text_centering_keeps_only_the_difference_of_the_training_instructions():
    """train.py --text-center: two training vectors become +d/2 and -d/2; extra texts get the same shift."""
    from vla.nemotron_vla import train

    rng = np.random.default_rng(0)
    common = rng.normal(size=64)
    d = 0.01 * rng.normal(size=64)
    emb = np.stack([common + d / 2, common - d / 2, common + 0.3 * rng.normal(size=64)]).astype(np.float32)
    centered, mean = train.center_texts(emb, n_train=2)
    np.testing.assert_allclose(centered[0], d / 2, atol=1e-5)
    np.testing.assert_allclose(centered[1], -d / 2, atol=1e-5)
    np.testing.assert_allclose(centered[2], emb[2] - mean, atol=1e-6)
    assert centered.dtype == np.float32
    # cosine of the raw pair is near 1; of the centered pair it is -1
    cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))  # noqa: E731
    assert cos(emb[0], emb[1]) > 0.999 and abs(cos(centered[0], centered[1]) + 1) < 1e-5


class _RunsCode:
    """An object whose pickle creates a file when it loads."""

    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return open, (self.path, "w")


def test_load_refuses_a_checkpoint_that_runs_code(tmp_path):
    pytest.importorskip("safetensors")
    from vla.nemotron_vla import hub

    torch.save({"name": "toy", "text_emb": np.ones(2, np.float32), "extra": _RunsCode(tmp_path / "code_ran")},
               tmp_path / "toy.pt")
    with pytest.raises(pickle.UnpicklingError):
        hub.load(tmp_path / "toy.pt")
    assert not (tmp_path / "code_ran").exists()


def test_hub_folder_holds_the_same_checkpoint_and_gives_the_same_actions(tmp_path):
    """hub.export -> hub.load gives the .pt dictionary back, bit for bit, and the model acts the same."""
    pytest.importorskip("safetensors")
    from vla.nemotron_vla import data, hub, upstream

    m = upstream.models()
    torch.manual_seed(0)
    model = m.NemotronVLA(radio_dim=16, nemotron_dim=12, state_dim=5, action_dim=3, d_model=32, n_heads=4,
                          diffusion_T=20)
    rng = np.random.default_rng(0)
    texts = ["go left", "go right", "move left please"]
    emb = rng.normal(size=(3, 12)).astype(np.float32)
    ck = {"name": "toy", "state_dict": {k: v.clone() for k, v in model.state_dict().items()}, "config": model.config,
          "train": {"seed": 0}, "cameras": ["side"], "state_slices": [(0, 3), (4, 6)],
          "norm": {"state": data.stats(rng.normal(size=(50, 5))), "action": None},
          "texts": texts, "text_emb": emb - emb[:2].mean(0), "text_center": emb[:2].mean(0), "losses": [1.0, 0.5],
          "features_digest": "f" * 64, "upstream_commit": "c" * 40, "upstream_models_sha256": "s" * 64,
          "weights_digest": "w" * 64}
    pt = tmp_path / "toy.pt"
    torch.save(ck, pt)
    hub.export(hub.load(pt), tmp_path / "toy")
    back = hub.load(tmp_path / "toy")
    assert hub.same(hub.load(pt), back) == []
    assert not list(tmp_path.joinpath("toy").glob("*.pt")) and not list(tmp_path.joinpath("toy").glob("*.pkl"))
    acts = []
    for c in (hub.load(pt), back):
        net = m.NemotronVLA(radio_dim=16, nemotron_dim=12, state_dim=5, action_dim=3, d_model=32, n_heads=4,
                            diffusion_T=20)
        net.load_state_dict(c["state_dict"])
        net.eval()
        torch.manual_seed(7)
        with torch.no_grad():
            acts.append(net.act(torch.ones(1, 16), torch.from_numpy(np.asarray(c["text_emb"][:1])),
                                torch.zeros(1, 5)))
    assert torch.equal(acts[0], acts[1])
    # a wrong format is refused
    cfg = tmp_path / "toy" / "config.json"
    cfg.write_text(cfg.read_text().replace(hub.FORMAT, "other/0"))
    with pytest.raises(ValueError):
        hub.load(tmp_path / "toy")
