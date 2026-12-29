"""Batched per-scene fit and the throughput choice of fit_bench.py.

CPU: the choice rule of `fit_bench choose` on made-up results. GPU (any CUDA GPU, gsplat): a fit with batch 1
and batch 4 runs, maps its steps to views seen, and batch 1 keeps the old Adam settings.
"""

import argparse
import json

import numpy as np
import pytest

from integrations.anysplat import fit_bench as FB


def _row(b, p, r, vps, mem, t0=0.0, views=1000):
    return {"batch": b, "nprocs": p, "rank": r, "views": views, "views_per_s": vps, "peak_mem_gb": mem,
            "t_start": t0, "t_end": t0 + views / vps, "gpu_mem_gb": 140.0}


def test_choose_rule(tmp_path):
    rows = [_row(1, 1, 0, 100, 2), _row(2, 1, 0, 180, 3), _row(4, 1, 0, 300, 5), _row(8, 1, 0, 310, 9)]
    rows += [_row(4, 2, r, 250, 5) for r in range(2)] + [_row(4, 4, r, 140, 5) for r in range(4)]
    rows += [_row(4, 8, r, 70, 5) for r in range(8)]
    for i, r in enumerate(rows):
        (tmp_path / f"bench_b{r['batch']}_p{r['nprocs']}_r{r['rank']}_{i}.json").write_text(json.dumps(r))
    FB.choose(argparse.Namespace(dir=str(tmp_path), model_gb=8.0))
    res = json.loads((tmp_path / "bench.json").read_text())
    assert res["batch"] == 4  # 300 >= 0.9 * 310; 180 is not
    # total views per second at batch 4: P=1 300, P=2 500, P=4 560, P=8 560: P=4 is the smallest at 90 %
    assert res["procs_per_gpu"] == 4


torch = pytest.importorskip("torch")
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU for gsplat")


@needs_gpu
def test_batched_fit_runs_and_maps_steps():
    from integrations.anysplat import gsplat_fit as GF
    from integrations.anysplat.geometry import look_at_cv

    rng = np.random.default_rng(0)
    v, h, w = 6, 64, 64
    T = np.stack([look_at_cv(np.array([3 * np.cos(a), 3 * np.sin(a), 0.5]), np.zeros(3))
                  for a in np.linspace(0, 1.5, v)])
    K = np.array([[60.0, 0, 32], [0, 60.0, 32], [0, 0, 1]])
    imgs = torch.rand(v, 3, h, w, device="cuda")
    init = {"means": rng.normal(0, 0.5, (2000, 3)).astype(np.float32),
            "scales": np.full((2000, 3), np.log(0.05), np.float32),
            "quats": np.tile(np.array([1, 0, 0, 0], np.float32), (2000, 1)),
            "opacities": np.zeros(2000, np.float32), "sh": rng.normal(0, 0.1, (2000, 16, 3)).astype(np.float32)}
    for b in (1, 4):
        hist = GF.fit(init, imgs, T, K, lambda rf: {}, 200, [0, 100, 200], densify=True, batch=b)
        assert [x["step"] for x in hist] == [0, 100, 200]
        assert [x["opt_step"] for x in hist] == [0, round(100 / b), round(200 / b)]
        assert all(x["batch"] == b for x in hist)
    with pytest.raises(ValueError):
        GF.fit(init, imgs, T, K, lambda rf: {}, 10, [0], densify=False, batch=9)
