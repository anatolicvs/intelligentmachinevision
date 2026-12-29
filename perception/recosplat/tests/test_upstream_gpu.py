"""The released model on a GPU: cache size against the count, restored hooks, causality, the probe, the renderer.

These tests need the environment of install_env.sh, the weights and a GPU. Without them, pytest skips the file.
"""

import importlib.util

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from perception.recosplat import kv_cache as C  # noqa: E402
from perception.recosplat import pose_gap as P  # noqa: E402
from perception.recosplat import probe as B  # noqa: E402
from perception.recosplat import upstream as U  # noqa: E402

if not U.WEIGHTS.is_file() or not (U.SRC / "recosplat").is_dir() or importlib.util.find_spec("gsplat") is None:
    pytest.skip("run perception/recosplat/install_env.sh first", allow_module_level=True)

DEV = torch.device("cuda")
K = np.array([[0.9, 0, 0.5], [0, 0.9, 0.5], [0, 0, 1.0]])


@pytest.fixture(scope="module")
def encoder():
    return U.load_model(DEV)


@pytest.fixture(scope="module")
def stream():
    """Windows that slide over one large texture: a camera that moves sideways in front of a wall at z = 2."""
    big = np.stack([P.texture(672, seed=s) for s in range(3)])
    v = 28
    pics = np.stack([big[:, 200:424, 8 * i:8 * i + 224] for i in range(v)])
    T = np.tile(np.eye(4), (v, 1, 1))
    T[:, 0, 3] = np.arange(v) * 8 / (0.9 * 224) * 2.0
    return torch.tensor(pics, dtype=torch.float32, device=DEV), T


@pytest.mark.parametrize("policy", U.POLICIES)
def test_cache_bytes_equal_the_count(encoder, stream, policy):
    U.set_mode(encoder, "unposed_calibrated")
    U.set_policy(encoder, policy)
    r = U.run_stream(encoder, stream[0], K, chunk=6)
    U.set_policy(encoder, "both")
    want = C.cache_bytes(C.Stream(28, chunk=6), next(p for p in C.POLICIES if p.name == policy))
    assert r.cache_used_bytes[-1] == r.cache_allocated_bytes == want
    assert r.chunk_views == [8, 6, 6, 6, 2] and len(r.chunk_seconds) == 5


def test_the_released_policy_is_the_default(encoder):
    kinds = [encoder.backbone.decoder[i].block_layer_type for i in U.GLOBAL_LAYERS]
    U.set_policy(encoder, "both")
    assert kinds == [encoder.backbone.decoder[i].block_layer_type for i in U.GLOBAL_LAYERS]


def test_the_stream_is_causal(encoder, stream):
    """The Gaussians of the first 16 views do not change when later views arrive."""
    U.set_mode(encoder, "unposed_calibrated")
    a, b = U.run_stream(encoder, stream[0][:16], K), U.run_stream(encoder, stream[0], K)
    n = 16 * U.SIDE**2
    assert (a.gaussians.means[0] - b.gaussians.means[0, :n]).abs().max() < 1e-4


def test_first_pose_is_the_identity_and_hooks_are_gone(encoder, stream):
    """Upstream turns on TF32 products (10 bits of mantissa) and composes the poses with them on an Ampere or newer
    GPU. So the first pose is the identity to 1e-3, not to float32 precision."""
    U.set_mode(encoder, "unposed_calibrated")
    r = U.run_stream(encoder, stream[0], K)
    np.testing.assert_allclose(r.T_wc[0], np.eye(4), atol=1e-3)
    assert "forward_inference" not in vars(encoder.backbone)


def test_the_input_unit_does_not_matter(encoder, stream):
    """Posed mode: the first chunk sets the scale, so poses in another unit give the same Gaussians.

    The factor is a power of two, so that the rescaled numbers round in the same way."""
    U.set_mode(encoder, "posed_calibrated")
    T2 = stream[1].copy()
    T2[:, :3, 3] *= 1024
    a, b = (U.run_stream(encoder, stream[0], K, T) for T in (stream[1], T2))
    assert a.scale == pytest.approx(1024 * b.scale, rel=1e-6)
    assert (a.gaussians.means - b.gaussians.means).abs().max() < 1e-5


def test_a_pose_reaches_the_heads_only_through_the_render(encoder, stream):
    """Posed mode, error in the last chunk. Blind: the local points are the same. Compare: they move."""
    U.set_mode(encoder, "posed_calibrated")
    pictures, T = stream[0][:24], stream[1][:24]
    wrong = T.copy()
    wrong[-8:] = wrong[-8:] @ P.perturb(np.eye(4), [0, 1, 0], 2.0, [0, 0, 0])
    moved = {}
    for arm in (True, False):
        pts = []
        for poses in (T, wrong):
            log = []
            with B.blind(encoder, arm), B.local_points(encoder, log):
                U.run_stream(encoder, pictures, K, poses)
            pts.append(log[-1][0])
        moved[arm] = (pts[0] - pts[1]).abs().max().item()
    assert moved[True] == 0.0 and moved[False] > 1e-3


def test_corrected_share_formula():
    x = torch.rand(8, 100, 3, dtype=torch.float64) + torch.tensor([0, 0, 1.0])
    E = P.perturb(np.eye(4), [1, 1, 0], 1.0, [0, 0, 0])
    Ei = torch.tensor(np.linalg.inv(E))
    full = x @ Ei[:3, :3].T + Ei[:3, 3]
    w = torch.ones(8, 100)
    assert B.corrected_share(x, full, E, w) == pytest.approx(1.0)
    assert B.corrected_share(x, x, E, w) == 0.0
    assert B.corrected_share(x, x + 0.3 * (full - x), E, w) == pytest.approx(0.3)


def test_own_render_equals_the_upstream_decoder(encoder, stream):
    from recosplat.model.rendering.splatting_gsplat import DecoderSplattingGSPlat, DecoderSplattingSplatCfg

    U.set_mode(encoder, "unposed_calibrated")
    r = U.run_stream(encoder, stream[0], K)
    T = torch.tensor(r.T_wc[:4], dtype=torch.float32, device=DEV)
    Kt = torch.tensor(K, dtype=torch.float32, device=DEV)
    dec = DecoderSplattingGSPlat(DecoderSplattingSplatCfg("splatting_gsplat", [0.0] * 3, True)).to(DEV)
    one = torch.ones(1, 4, device=DEV)
    a = dec.forward(r.gaussians, T[None], Kt.expand(1, 4, 3, 3), one, one, (224, 224)).color[0]
    b = U.render(U.prune(r.gaussians), T, Kt)[0].clamp(0, 1)
    assert (a - b).abs().max() < 1e-4
