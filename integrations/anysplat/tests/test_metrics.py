"""Tests of metrics.py: PSNR from its definition, SSIM against scikit-image (the upstream metric)."""

import numpy as np
import pytest

from integrations.anysplat import metrics as M


def test_psnr_closed_form():
    a = np.zeros((8, 8, 3))
    b = np.full((8, 8, 3), 0.1)
    assert M.psnr(a, b) == pytest.approx(20.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ssim_matches_skimage(seed):
    skm = pytest.importorskip("skimage.metrics")
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 1, (40, 52, 3))
    b = np.clip(a + rng.normal(0, 0.1, a.shape), 0, 1)
    ref = skm.structural_similarity(a.transpose(2, 0, 1), b.transpose(2, 0, 1), win_size=11,
                                    gaussian_weights=True, channel_axis=0, data_range=1.0)
    assert M.ssim(a, b) == pytest.approx(ref, abs=1e-6)


def test_ssim_identity():
    a = np.random.default_rng(0).uniform(0, 1, (30, 30, 3))
    assert M.ssim(a, a) == pytest.approx(1.0)
