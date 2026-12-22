"""PLY to SPZ and back keeps positions (24-bit fixed point, 12 fractional bits) and axes."""
import numpy as np
import pytest

spz = pytest.importorskip("spz")

from real2sim2real.core import splat_io
from real2sim2real.plugins.recon_gsplat import save_ply


def test_spz_round_trip_keeps_metric_z_up(tmp_path):
    rng = np.random.default_rng(0)
    n = 500
    means = rng.uniform([-2, -2, 0], [2, 2, 2.5], size=(n, 3)).astype(np.float32)
    q = rng.normal(size=(n, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    params = {"means": means, "quats": q, "scales": np.log(rng.uniform(0.002, 0.05, (n, 3))).astype(np.float32),
              "opacities": rng.normal(size=n).astype(np.float32), "sh0": rng.uniform(-1, 1, (n, 1, 3)).astype(np.float32),
              "shN": np.zeros((n, 15, 3), np.float32)}
    save_ply(tmp_path / "s.ply", params)
    info = splat_io.ply_to_spz(tmp_path / "s.ply", tmp_path / "s.spz")
    assert info["points"] == n and info["spz_bytes"] < info["ply_bytes"] / 5
    back = splat_io.load_spz_rfu(tmp_path / "s.spz")
    pos = np.asarray(back.positions).reshape(-1, 3)
    assert np.abs(pos - means).max() < 2.5e-4  # one step of 2^-12 m
    assert pos[:, 2].min() > -1e-3  # z stays up: nothing went below the floor
