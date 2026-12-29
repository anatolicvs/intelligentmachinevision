"""experiment.run_scene with a fake AnySplat that returns the truth in another world (Sim(3)): all errors ~ 0.

This checks the bookkeeping of the experiment (splits, alignment direction, depth scale, K) without a GPU.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

torch = pytest.importorskip("torch")

from integrations.anysplat import experiment as E  # noqa: E402
from integrations.anysplat import geometry as G  # noqa: E402

S, R, T = 0.37, Rotation.from_rotvec([0.3, -0.5, 1.1]).as_matrix(), np.array([0.5, -2.0, 1.0])


def fake_scene(tmp_path, n=40, size=448):
    rng = np.random.default_rng(0)
    T_wc = np.stack([G.look_at_cv([4 * np.cos(a), 4 * np.sin(a), 1.0], [0, 0, 0.5]) for a in np.linspace(0, 5, n)])
    K = np.array([[300.0, 0, size / 2], [0, 300.0, size / 2], [0, 0, 1]])
    depth = rng.uniform(2, 6, (n, size, size)).astype(np.float32)
    depth[:, :10] = 1000.0  # sky
    f = tmp_path / "orbit_tex_s0.npz"
    np.savez(f, rgb=rng.integers(0, 255, (n, size, size, 3), dtype=np.uint8), depth=depth, T_wc=T_wc, K=K,
             path="orbit", textured=True, seed=0, crop=json.dumps(None))
    return f, T_wc, K, depth


class FakeUpstream:
    IMAGE_SIZE = 448

    def __init__(self, T_wc, K, depth):
        self.T_wc, self.K, self.depth = T_wc, K, depth
        self.calls = []

    def _index(self, images):
        return [int(i) for i in images[:, 0, 0, 0].cpu().numpy()]

    def reconstruct(self, model, images):
        idx = self._index(images)
        self.calls.append(idx)
        T_pred = np.stack([G.apply_sim3_to_pose(S, R, T, self.T_wc[i]) for i in idx])
        return SimpleNamespace(gaussians=None, T_wc=T_pred, K=np.repeat(self.K[None], len(idx), 0),
                               depth=self.depth[idx] * S, seconds=0.1, peak_mem_gb=1.0, n_gaussians=10, n_pixels=20)

    def render(self, model, gaussians, T_wc, K, h, w):
        n = len(T_wc)
        return torch.zeros(n, 3, h, w), torch.zeros(n, h, w), torch.ones(n, h, w)

    def predict_extra_poses(self, model, ctx, tgt, T_ctx):
        return T_ctx[: len(tgt)], np.repeat(self.K[None], len(tgt), 0), 1.0


def test_run_scene_zero_error(tmp_path, monkeypatch):
    f, T_wc, K, depth = fake_scene(tmp_path)
    fake = FakeUpstream(T_wc, K, depth)
    monkeypatch.setattr(E, "U", fake)
    monkeypatch.setattr(E, "to_tensor", lambda rgb, dev: torch.arange(len(rgb)).float().view(-1, 1, 1, 1)
                        .expand(len(rgb), 3, 448, 448).clone())
    monkeypatch.setattr(E, "nvs_scores", lambda p, g, lp: {"psnr": [1.0], "ssim": [1.0], "lpips": [0.0]})
    monkeypatch.setattr(E.torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(E.torch.cuda, "empty_cache", lambda *a: None)
    rows = E.run_scene(None, None, f, [2, 8], "cpu", None)
    pool, test = E.split_views(40)
    assert len(pool) == 32 and len(test) == 8 and not set(pool) & set(test)
    assert fake.calls[0] == [pool[0], pool[-1]] and len(fake.calls[1]) == 8
    for r in rows:
        assert r["fx_rel_err"] == pytest.approx(0, abs=1e-12) and r["pp_err_px"] == pytest.approx(0, abs=1e-12)
        assert r["scale"] == pytest.approx(S, rel=1e-9)
        assert r["rot_err_mean_deg"] < 1e-5 and r["ate_rmse_m"] < 1e-9
        assert r["depth_absrel_sim3"] < 1e-6 and r["depth_delta1_sim3"] == 1.0
        assert r["depth_absrel_median"] < 1e-6
        assert r["auc5"] == pytest.approx(1.0)
