"""The NumPy reference renderer (splat_math.py) against gsplat 1.4.0, the rasterizer of AnySplat. Needs CUDA."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
gsplat = pytest.importorskip("gsplat")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

from integrations.anysplat import splat_math as S  # noqa: E402


def scene(seed, n, opacity_max):
    rng = np.random.default_rng(seed)
    means = np.stack([rng.uniform(-0.6, 0.6, n), rng.uniform(-0.5, 0.5, n), rng.uniform(2.0, 5.0, n)], 1)
    quats = rng.normal(size=(n, 4))
    scales = rng.uniform(0.02, 0.15, (n, 3))
    opac = rng.uniform(0.05, opacity_max, n)
    cols = rng.uniform(0, 1, (n, 3))
    return means, quats / np.linalg.norm(quats, axis=1, keepdims=True), scales, opac, cols


@pytest.mark.parametrize("seed,opacity_max,tol", [(0, 0.34, 2e-4), (1, 0.34, 2e-4), (2, 0.95, 2e-2)])
def test_numpy_reference_matches_gsplat(seed, opacity_max, tol):
    w, h = 64, 48
    K = np.array([[60.0, 0, 32.0], [0, 60.0, 24.0], [0, 0, 1]])
    view = np.eye(4)
    means, quats, scales, opac, cols = scene(seed, 40, opacity_max)
    img, dep, alpha = S.rasterize(means, quats, scales, opac, cols, view, K, w, h)
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device="cuda")  # noqa: E731
    out, a, _ = gsplat.rasterization(t(means), t(quats), t(scales), t(opac), t(cols), t(view)[None], t(K)[None],
                                     w, h, packed=False, render_mode="RGB+D", rasterize_mode="classic")
    out = out[0].cpu().numpy()
    # opacity <= 0.34: every pixel beyond the 3-sigma box of gsplat has alpha < 1/255, so both agree closely
    assert np.abs(out[..., :3] - img).max() < tol
    assert np.abs(a[0, ..., 0].cpu().numpy() - alpha).max() < tol
    assert np.abs(out[..., 3] - dep).max() < tol * 10
