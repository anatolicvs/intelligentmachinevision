"""The functions of mini_vggt.py against the upstream model with the released weights. Needs a GPU and the weights."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from integrations.vggt import mini_vggt as V  # noqa: E402
from real2sim2real.plugins import poses_vggt as P  # noqa: E402

KITCHEN = P.UPSTREAM / "examples/kitchen/images"


@pytest.fixture(scope="module")
def models():
    from huggingface_hub import hf_hub_download
    W = V.load_weights(hf_hub_download(P.HF_REPO, "model.safetensors", revision=P.HF_REVISION))
    return P.load_model(), W


@pytest.fixture(scope="module")
def pictures():
    from PIL import Image
    paths = sorted(KITCHEN.iterdir())[:4]
    return torch.from_numpy(P.network_images([np.asarray(Image.open(p).convert("RGB")) for p in paths])).permute(0, 3, 1, 2).float().cuda() / 255


def relative(a, b):
    return float((a - b).abs().max() / b.abs().max())


def test_every_output_equals_upstream(models, pictures):
    """float32 on both sides. Upstream itself changes a little when PyTorch computes the attention with another kernel.
    Our difference must stay under 0.1 % of the largest value, or under three times this change of upstream."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    up, W = models
    with torch.inference_mode():
        a, b = V.forward(pictures, W, points=True), up(pictures[None])
        kept, _ = up.aggregator(pictures[None])
        with sdpa_kernel(SDPBackend.MATH):
            c = up(pictures[None])
    for r in V.DPT_LAYERS:
        assert relative(a["kept"][r], kept[r][0]) < 1e-3
    for mine, theirs in zip(a["pose_steps"], b["pose_enc_list"]):
        assert relative(mine, theirs[0]) < 1e-3
    for mine, theirs in (("depth", "depth"), ("points", "world_points"), ("depth_conf", "depth_conf")):
        x, y, z = a[mine], b[theirs][0].reshape(a[mine].shape), c[theirs][0].reshape(a[mine].shape)
        assert relative(x, y) < max(1e-3, 3 * relative(z, y)), mine
        assert float((x - y).abs().median() / y.abs().median()) < 1e-4, mine


def test_camera_matrices_equal_upstream(models):
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    pose = torch.randn(5, 9)
    pose[:, 7:] = 0.5 + 0.1 * pose[:, 7:].abs()
    T, K = V.camera_from_pose(pose, (392, 518))
    E, K2 = pose_encoding_to_extri_intri(pose[None], (392, 518))
    assert torch.allclose(T[:, :3], E[0], atol=1e-5) and torch.allclose(K, K2[0], rtol=1e-4)


def test_the_order_of_the_other_pictures_does_not_matter(models, pictures):
    """Only picture 0 is special. A new order of the others gives the same cameras in the new order."""
    _, W = models
    order = [0, 3, 1, 2]
    with torch.inference_mode():
        a = V.forward(pictures, W)["pose_steps"][-1]
        b = V.forward(pictures[order], W)["pose_steps"][-1]
    assert relative(b, a[order]) < 2e-3


def test_without_exchange_a_picture_knows_no_other(models, pictures):
    """mix="frame" cuts the exchange in the backbone: the tokens of picture 1 do not change when picture 2 changes."""
    _, W = models
    changed = pictures.clone()
    changed[2] = 0.5
    with torch.inference_mode():
        cut = [V.backbone(x, W, mix="frame")[23][1] for x in (pictures, changed)]
        joined = [V.backbone(x, W)[23][1] for x in (pictures, changed)]
    assert relative(*cut) < 1e-6 < 1e-2 < relative(*joined)
