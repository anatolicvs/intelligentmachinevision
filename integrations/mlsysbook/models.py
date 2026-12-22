"""The analytic models of the book that the measurements test. NumPy only.

Each function names its source in "Machine Learning Systems" (Janapa Reddi, harvard-edge/cs249r_book at the pinned
commit, books/vol1 and books/vol2). The text of the book is CC BY-NC-ND 4.0: this file copies no text, only the
standard formulas, written as own code. The notebooks in interactive_math/mlsys/ hold the same formulas.
"""

import math

import numpy as np


# ---------------------------------------------------------------------------- Iron Law and roofline (vol1 ch 1, 11)
def iron_law_time(data_bytes, ops, bandwidth, peak, efficiency=1.0, latency=0.0, overlap=False):
    """Time of one task: D/B + O/(R eta) + L (vol1 ch 1, section "Iron Law of ML Systems").

    With overlap the two transfer terms run at the same time: max(D/B, O/(R eta)) + L.
    Units: bytes, FLOP, bytes/s, FLOP/s, seconds.
    """
    t_mem = data_bytes / bandwidth
    t_cmp = ops / (peak * efficiency)
    return (max(t_mem, t_cmp) if overlap else t_mem + t_cmp) + latency


def roofline_attainable(peak, bandwidth, intensity):
    """Attainable FLOP/s = min(R, B I) (vol1 ch 11, section "The roofline model")."""
    return np.minimum(peak, bandwidth * np.asarray(intensity, dtype=float))


def ridge_point(peak, bandwidth):
    """Intensity in FLOP/byte where the two roofs meet: R / B (vol1 ch 11, "Hardware ridge points")."""
    return peak / bandwidth


def gemm_intensity(m, n, k, elem_bytes):
    """FLOP per byte of C = A B with one read of A and B and one write of C: 2mnk / (e (mk + kn + mn))."""
    return 2.0 * m * n * k / (elem_bytes * (m * k + k * n + m * n))


# ------------------------------------------------------------------------------- training memory (vol1 ch 5, 8)
OPTIMIZER_STATES = {"sgd": 0, "momentum": 1, "adam": 2}


def training_state_bytes(params, optimizer, bytes_per_value=4):
    """Weights + gradients + optimizer states (vol1 ch 8, "Optimizers and their memory").

    FP32 Adam: 4 + 4 + 8 = 16 bytes for each parameter.
    """
    return params * bytes_per_value * (2 + OPTIMIZER_STATES[optimizer])


def mlp_saved_activation_bytes(batch, width, layers, bytes_per_value=4):
    """New tensors that autograd keeps for backward in L blocks Linear -> ReLU of equal width: L b d e bytes.

    Each Linear keeps its input and each ReLU keeps its output. The ReLU output of one block is the input of the
    next Linear, so the two share one tensor. The input of the first block exists before the step, so the step adds
    one b x d tensor for each block (the last ReLU output is the network output).
    """
    return batch * width * bytes_per_value * layers


def checkpoint_activation_units(layers, segments):
    """Stored activations, in units of one layer, with `segments` checkpoints (Chen et al. 2016).

    The segment boundaries stay in memory, and one segment is recomputed during backward: s + L / s.
    The minimum over s is at s = sqrt(L), where the cost is 2 sqrt(L).
    """
    if segments <= 0:
        return float(layers)
    return segments + layers / segments


# ------------------------------------------------------------------------------------ quantization (vol1 ch 10)
def symmetric_scale(x, bits, axis=None):
    """Scale of symmetric quantization: max|x| / (2^(b-1) - 1) (vol1 ch 10, "Quantization methods")."""
    qmax = 2 ** (bits - 1) - 1
    m = np.max(np.abs(x), axis=axis, keepdims=axis is not None)
    return np.maximum(m, 1e-12) / qmax


def fake_quant_symmetric(w, bits, granularity="tensor", group=None):
    """Round w to the symmetric integer grid and back. Returns (dequantized w, scale array).

    granularity: "tensor" (one scale), "channel" (one scale for each output row), "group" (one scale for each
    `group` consecutive values of a row).
    """
    w = np.asarray(w, dtype=np.float64)
    qmax = 2 ** (bits - 1) - 1
    if granularity == "tensor":
        s = symmetric_scale(w, bits)
    elif granularity == "channel":
        s = symmetric_scale(w, bits, axis=1)
    elif granularity == "group":
        rows, cols = w.shape
        g = w.reshape(rows, cols // group, group)
        s = symmetric_scale(g, bits, axis=2)
        q = np.clip(np.round(g / s), -qmax, qmax) * s
        return q.reshape(rows, cols).astype(np.float32), s
    else:
        raise ValueError(granularity)
    q = np.clip(np.round(w / s), -qmax, qmax) * s
    return q.astype(np.float32), s


def asymmetric_int8(x):
    """Asymmetric (min-max) INT8 quantization with a zero point (vol1 ch 10, "Quantization methods").

    The range is widened to include 0, scale = (max - min) / 255 and zero point = round(-128 - min / scale).
    Codes: clip(round(x / scale + zero point), -128, 127). Returns (codes, scale, zero point, dequantized x).
    The constant tensor needs no range: all codes 0 (the convention of TinyTorch module 15).
    """
    x = np.asarray(x, dtype=np.float64)
    lo, hi = min(float(x.min()), 0.0), max(float(x.max()), 0.0)
    if hi == lo:
        return np.zeros_like(x), 1.0, 0, np.zeros_like(x)
    scale = (hi - lo) / 255.0
    zp = int(np.round(-128 - lo / scale))
    q = np.clip(np.round(x / scale + zp), -128, 127)
    return q, scale, zp, (q - zp) * scale


def uniform_rounding_mse(scale):
    """Mean squared rounding error of a uniform grid with step `scale`: scale^2 / 12 (Widrow's model)."""
    return np.asarray(scale, dtype=float) ** 2 / 12.0


def quantized_weight_bytes(numel, bits, n_scales, scale_bytes=2):
    """Bytes of quantized weights plus their scales (FP16 scales by default)."""
    return numel * bits / 8.0 + n_scales * scale_bytes


# -------------------------------------------------------------------------- collectives (vol2 ch 5, vol1 ch 8)
def ring_allreduce_time(n, size_bytes, alpha, bandwidth):
    """Ring AllReduce: 2 (N-1) alpha + 2 (N-1)/N * S / B (vol2 ch 5, section "Ring AllReduce")."""
    if n <= 1:
        return 0.0
    return 2 * (n - 1) * alpha + 2 * (n - 1) / n * size_bytes / bandwidth


def tree_allreduce_time(n, size_bytes, alpha, bandwidth):
    """Tree AllReduce: 2 log2(N) alpha + 2 log2(N) S / B (vol2 ch 5, section "Tree AllReduce")."""
    if n <= 1:
        return 0.0
    lg = math.log2(n)
    return 2 * lg * alpha + 2 * lg * size_bytes / bandwidth


def bus_bandwidth(n, size_bytes, seconds):
    """The bandwidth that the ring term implies: 2 (N-1)/N * S / t (the NCCL "bus bandwidth")."""
    return 2 * (n - 1) / n * size_bytes / seconds


def data_parallel_step(compute_s, comm_s, overlap_s=0.0, n=1):
    """Step time of data parallelism, weak scaling: T_compute + T_comm(N) - T_overlap (vol2 ch 6, eq. of
    "Why Distribution Is Necessary"; the compute term stays fixed because each device keeps its batch)."""
    return compute_s + (comm_s if n > 1 else 0.0) - (overlap_s if n > 1 else 0.0)


def scaling_efficiency(t1, tn, n, weak=True):
    """Weak scaling: T(1) / T(N). Strong scaling: T(1) / (N T(N)) (vol1 ch 12, "Training metrics")."""
    return t1 / tn if weak else t1 / (n * tn)


# -------------------------------------------------------------------------- serving and queues (vol1 ch 13)
def fit_linear(x, y):
    """Least-squares fit y = a + b x. Returns (a, b)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b)


def batch_service_time(b, t0, t1):
    """T(b) = t0 + b t1 (vol2 ch 10, "Batching physics and efficiency curves")."""
    return t0 + b * t1


def batch_throughput(b, t0, t1):
    """b / T(b): requests per unit time of one replica that always serves full batches of b."""
    return b / batch_service_time(b, t0, t1)


def mm1_time_in_system(service, rho):
    """M/M/1: W = S / (1 - rho) (vol1 ch 13, "The utilization-latency relationship")."""
    return service / (1.0 - rho)


def mg1_wait(service, rho, cs2):
    """Pollaczek-Khinchine mean wait in queue of M/G/1: S rho (1 + cs^2) / (2 (1 - rho)).

    cs2 = squared coefficient of variation of the service time: 1 for M/M/1, 0 for M/D/1.
    The same form appears in vol2 ch 8 ("Fleet Orchestration"), Kingman's formula.
    """
    return service * rho * (1.0 + cs2) / (2.0 * (1.0 - rho))


def mm1_p99(service, rho):
    """p99 of the time in system of M/M/1: W ln(100) = 4.6 S / (1 - rho) (vol1 ch 13, "Tail latency")."""
    return mm1_time_in_system(service, rho) * math.log(100.0)


def time_average_occupancy(arrivals, departures):
    """Time average of the number of requests in the system between the first arrival and the last departure."""
    arrivals, departures = np.asarray(arrivals, float), np.asarray(departures, float)
    events = np.concatenate([np.stack([arrivals, np.ones_like(arrivals)], 1),
                             np.stack([departures, -np.ones_like(departures)], 1)])
    events = events[np.lexsort((events[:, 1], events[:, 0]))]
    t, dn = events[:, 0], events[:, 1]
    count = np.cumsum(dn)
    area = float(np.sum(count[:-1] * np.diff(t)))
    return area / (t[-1] - t[0])
