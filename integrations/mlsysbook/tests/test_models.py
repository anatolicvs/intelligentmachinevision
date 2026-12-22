"""CPU tests of models.py: each closed form against an independent computation.

Random tests use fixed seeds; each states its false-failure probability.
"""

import math

import numpy as np
import pytest

from integrations.mlsysbook import models


def test_roofline_has_two_regimes_and_meets_at_the_ridge():
    peak, bw = 312e12, 2.039e12
    ridge = models.ridge_point(peak, bw)
    assert models.roofline_attainable(peak, bw, ridge) == pytest.approx(peak)
    assert models.roofline_attainable(peak, bw, ridge / 4) == pytest.approx(bw * ridge / 4)
    assert models.roofline_attainable(peak, bw, ridge * 4) == pytest.approx(peak)


def test_ridge_point_matches_mlsysim():
    hw = pytest.importorskip("mlsysim").Hardware.Cloud.A100
    ref = hw.ridge_point().to("flop/byte").magnitude
    ours = models.ridge_point(hw.compute.peak_flops.to("flop/s").magnitude, hw.memory.bandwidth.to("byte/s").magnitude)
    assert ours == pytest.approx(ref, rel=1e-9)


def test_gemm_intensity_counts_each_operand_once():
    m, n, k, e = 3, 5, 7, 2
    flops = sum(2 for _ in range(m) for _ in range(n) for _ in range(k))  # one multiply and one add per term
    a, b, c = np.zeros((m, k)), np.zeros((k, n)), np.zeros((m, n))
    nbytes = e * (a.size + b.size + c.size)
    assert models.gemm_intensity(m, n, k, e) == pytest.approx(flops / nbytes)
    # A square GEMM of FP16 values: 2 n^3 / (6 n^2) = n / 3.
    assert models.gemm_intensity(4096, 4096, 4096, 2) == pytest.approx(4096 / 3)


def test_iron_law_overlap_is_the_larger_term():
    t = models.iron_law_time(2e9, 1e12, 2e12, 1e14, 0.5, latency=1e-3)
    assert t == pytest.approx(2e9 / 2e12 + 1e12 / 5e13 + 1e-3)
    t_ov = models.iron_law_time(2e9, 1e12, 2e12, 1e14, 0.5, latency=1e-3, overlap=True)
    assert t_ov == pytest.approx(max(1e-3, 0.02) + 1e-3)


def test_adam_holds_16_bytes_per_parameter():
    # vol1 ch 8: FP32 Adam spends 4 (weights) + 4 (gradients) + 8 (two moments) bytes for each parameter.
    assert models.training_state_bytes(1, "adam", 4) == 16
    assert models.training_state_bytes(10, "sgd", 4) == 80
    assert models.training_state_bytes(10, "momentum", 4) == 120


def test_checkpointing_minimum_is_near_sqrt_layers():
    for layers in (16, 36, 64, 100):
        costs = {s: models.checkpoint_activation_units(layers, s) for s in range(1, layers + 1) if layers % s == 0}
        best = min(costs, key=costs.get)
        assert best == math.isqrt(layers)
        assert costs[best] == pytest.approx(2 * math.sqrt(layers))


def test_rounding_error_is_bounded_and_matches_delta_squared_over_12():
    # 10^6 uniform values: the MSE estimate has a relative standard error of about 0.2 %; a 2 % tolerance fails a
    # correct formula with a probability far below 1e-12.
    rng = np.random.default_rng(0)
    w = rng.uniform(-1, 1, (1000, 1000))
    for bits in (8, 4):
        wq, s = models.fake_quant_symmetric(w, bits, "tensor")
        err = wq.astype(np.float64) - w
        assert np.max(np.abs(err)) <= s / 2 + 1e-6
        assert np.mean(err ** 2) == pytest.approx(float(models.uniform_rounding_mse(s)), rel=0.02)


def test_per_channel_scales_beat_one_scale_when_rows_differ():
    rng = np.random.default_rng(1)
    w = rng.normal(0, 1, (64, 256)) * np.geomspace(0.01, 1.0, 64)[:, None]
    out = {g: models.fake_quant_symmetric(w, 4, g) for g in ("tensor", "channel")}
    mse = {g: np.mean((wq - w) ** 2) for g, (wq, _) in out.items()}
    # With one scale for each row, every row spans its whole grid, and the uniform model step^2 / 12 holds.
    assert mse["channel"] == pytest.approx(float(np.mean(models.uniform_rounding_mse(out["channel"][1]))), rel=0.05)
    # With one scale for the tensor, the small rows lie inside half a step: they round to 0 and lose all their
    # values. Their error is w^2, below step^2 / 12, so the uniform model is only an upper estimate here.
    assert mse["tensor"] < float(models.uniform_rounding_mse(out["tensor"][1]))
    small = np.max(np.abs(w), axis=1) < out["tensor"][1] / 2
    assert small.sum() > 10 and np.all(out["tensor"][0][small] == 0)
    assert mse["channel"] < mse["tensor"] / 3
    wq, s = models.fake_quant_symmetric(w, 4, "group", 64)
    assert s.shape == (64, 4, 1) and np.mean((wq - w) ** 2) <= mse["channel"]


def test_asymmetric_int8_matches_the_tinytorch_docstring_example():
    # tinytorch/src/15_quantization: Tensor([[-1, 0, 2], [0.5, 1.5, -0.5]]) gives scale 0.0118 and zero point -43.
    _, scale, zp, deq = models.asymmetric_int8(np.array([[-1.0, 0.0, 2.0], [0.5, 1.5, -0.5]]))
    assert round(scale, 4) == 0.0118 and zp == -43
    assert np.max(np.abs(deq - np.array([[-1.0, 0.0, 2.0], [0.5, 1.5, -0.5]]))) <= scale / 2 + 1e-12


def test_ring_allreduce_time_equals_a_step_by_step_ring():
    # Reduce-scatter then all-gather on a ring of n ranks: 2 (n - 1) steps, each sends one chunk of S / n bytes.
    n, size, alpha, bw = 8, 1 << 26, 5e-6, 100e9
    steps, t = 0, 0.0
    for _phase in ("reduce-scatter", "all-gather"):
        for _ in range(n - 1):
            steps += 1
            t += alpha + (size / n) / bw
    assert steps == 2 * (n - 1)
    assert models.ring_allreduce_time(n, size, alpha, bw) == pytest.approx(t)


def test_ring_and_tree_cross_where_the_algebra_says():
    n, alpha, bw = 64, 5e-6, 25e9
    sizes = np.geomspace(1e3, 1e10, 4000)
    diff = np.array([models.ring_allreduce_time(n, s, alpha, bw) - models.tree_allreduce_time(n, s, alpha, bw)
                     for s in sizes])
    cross = sizes[np.argmax(diff < 0)]
    # Exact crossover of the two linear forms: S* = alpha B (n - 1 - log2 n) / (log2 n - (n - 1) / n).
    lg = math.log2(n)
    exact = alpha * bw * (n - 1 - lg) / (lg - (n - 1) / n)
    assert cross == pytest.approx(exact, rel=0.01)
    # The book's large-n form n alpha B / log2 n is within 20 % at n = 64.
    assert n * alpha * bw / lg == pytest.approx(exact, rel=0.2)


def lindley(arrivals, services):
    """Departure times of a FIFO single server (Lindley recursion)."""
    dep = np.empty_like(arrivals)
    free = 0.0
    for i, (a, s) in enumerate(zip(arrivals, services)):
        free = max(free, a) + s
        dep[i] = free
    return dep


def test_mm1_mean_and_p99_against_a_simulation():
    # 400,000 customers at rho = 0.7: the mean has a relative standard error near 1 %; a 6 % tolerance fails a correct
    # formula with a probability below 1e-6. The p99 estimate is looser: 10 %.
    rng = np.random.default_rng(2)
    s, rho, n = 1.0, 0.7, 400_000
    arr = np.cumsum(rng.exponential(s / rho, n))
    dep = lindley(arr, rng.exponential(s, n))
    w = (dep - arr)[20_000:]
    assert w.mean() == pytest.approx(models.mm1_time_in_system(s, rho), rel=0.06)
    assert np.percentile(w, 99) == pytest.approx(models.mm1_p99(s, rho), rel=0.10)


def test_md1_wait_against_a_simulation():
    rng = np.random.default_rng(3)
    s, rho, n = 1.0, 0.8, 400_000
    arr = np.cumsum(rng.exponential(s / rho, n))
    dep = lindley(arr, np.full(n, s))
    wq = (dep - arr - s)[20_000:]
    assert wq.mean() == pytest.approx(models.mg1_wait(s, rho, 0.0), rel=0.06)


def test_little_law_is_an_identity_on_any_sample_path():
    rng = np.random.default_rng(4)
    arr = np.cumsum(rng.exponential(1.0, 5000))
    dep = lindley(arr, rng.uniform(0.2, 1.5, 5000))
    occ = models.time_average_occupancy(arr, dep)
    lam = len(arr) / (dep[-1] - arr[0])
    assert occ == pytest.approx(lam * np.mean(dep - arr), rel=1e-9)


def test_batch_model_and_fit():
    b = np.array([1, 2, 4, 8, 16, 32])
    t0, t1 = models.fit_linear(b, models.batch_service_time(b, 1.3, 0.2))
    assert (t0, t1) == pytest.approx((1.3, 0.2))
    assert models.batch_throughput(32, 1.3, 0.2) == pytest.approx(32 / (1.3 + 6.4))
