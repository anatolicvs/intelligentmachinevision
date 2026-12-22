"""TinyTorch as an independent second implementation, and the latency of a small policy on one CPU core.

    python -m integrations.mlsysbook.tinytorch_checks --out results/tinytorch_checks.json

Needs the TinyTorch package after `tito dev export --all` (see slurm_cpu.sh). Part 1 compares four TinyTorch
functions with models.py: INT8 quantization (module 15), parameter and FLOP counts (module 14), optimizer state
memory (module 14) and the roofline regime (module 14). Part 2 times one forward pass of a policy MLP
(64 -> 256 -> 256 -> 16) on one CPU thread in TinyTorch, in NumPy and in PyTorch, at batch 1 and 32.
"""

import argparse
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one core, as a robot controller gets it

import time  # noqa: E402

import numpy as np  # noqa: E402

from . import models  # noqa: E402
from .common import run_meta, write_json  # noqa: E402

SIZES = (64, 256, 256, 16)


def check_quantizer(rng):
    from tinytorch.core.tensor import Tensor
    from tinytorch.perf.quantization import dequantize_int8, quantize_int8

    worst = {"scale_rel": 0.0, "zero_point_abs": 0, "dequant_abs": 0.0, "code_mismatches": 0}
    cases = 0
    for shape, loc, scale in [((256, 256), 0.0, 0.05), ((64, 512), 0.3, 1.0), ((1000,), -2.0, 0.5), ((32, 32), 5.0, 0.01)]:
        for _ in range(25):
            x = rng.normal(loc, scale, shape).astype(np.float32)
            q_tt, s_tt, zp_tt = quantize_int8(Tensor(x))
            deq_tt = dequantize_int8(q_tt, s_tt, zp_tt).data
            q, s, zp, deq = models.asymmetric_int8(x.astype(np.float64))
            worst["scale_rel"] = max(worst["scale_rel"], abs(s_tt - s) / s)
            worst["zero_point_abs"] = max(worst["zero_point_abs"], abs(int(zp_tt) - zp))
            worst["dequant_abs"] = max(worst["dequant_abs"], float(np.max(np.abs(deq_tt - deq))))
            worst["code_mismatches"] += int(np.sum(np.asarray(q_tt.data, dtype=np.float64) != q))
            cases += 1
    worst["cases"] = cases
    return worst


def tinytorch_mlp():
    from tinytorch.core.activations import ReLU
    from tinytorch.core.layers import Linear, Sequential

    layers = []
    for i in range(len(SIZES) - 1):
        layers.append(Linear(SIZES[i], SIZES[i + 1]))
        if i < len(SIZES) - 2:
            layers.append(ReLU())
    return Sequential(*layers)


def check_profiler():
    from tinytorch.perf import profiling

    model = tinytorch_mlp()
    prof = profiling.Profiler()
    params_tt = int(prof.count_parameters(model))
    flops_tt = int(prof.count_flops(model, (1, SIZES[0])))
    params = sum((a + 1) * b for a, b in zip(SIZES[:-1], SIZES[1:]))
    flops = 2 * sum(a * b for a, b in zip(SIZES[:-1], SIZES[1:]))
    relu_outputs = sum(SIZES[1:-1])  # TinyTorch counts one FLOP for each ReLU output as well
    opt_tt = profiling._estimate_optimizer_memory(100.0)
    regimes = [(i, r, profiling.arithmetic_intensity(i * 1e6, 1e6, r)["regime"]) for i in (0.5, 9.0, 10.0, 300.0)
               for r in (9.56, 156.0)]
    regimes_ok = all((reg == "compute") == (i >= r) for i, r, reg in regimes)
    return {"params_tinytorch": params_tt, "params_formula": params, "flops_tinytorch": flops_tt,
            "flops_formula": flops, "relu_outputs": relu_outputs, "adam_state_over_grad_tinytorch": opt_tt["adam"] / 100.0,
            "adam_state_over_grad_formula": models.OPTIMIZER_STATES["adam"],
            "roofline_regime_matches": regimes_ok}


def time_calls(fn, x, calls, warmup=200):
    for _ in range(warmup):
        fn(x)
    t = np.empty(calls)
    for i in range(calls):
        t0 = time.perf_counter_ns()
        fn(x)
        t[i] = (time.perf_counter_ns() - t0) / 1e3
    return {"p50_us": float(np.percentile(t, 50)), "p99_us": float(np.percentile(t, 99)),
            "mean_us": float(t.mean()), "calls": calls}


def latency(calls):
    import torch

    from tinytorch.core.tensor import Tensor

    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    weights = [(rng.normal(0, 1 / np.sqrt(a), (a, b)).astype(np.float32), np.zeros(b, np.float32))
               for a, b in zip(SIZES[:-1], SIZES[1:])]

    def numpy_forward(x):
        for i, (w, b) in enumerate(weights):
            x = x @ w + b
            if i < len(weights) - 1:
                x = np.maximum(x, 0.0)
        return x

    tt = tinytorch_mlp()
    lin = [layer for layer in tt.layers if hasattr(layer, "weight")]
    for layer, (w, b) in zip(lin, weights):
        layer.weight.data[...] = w
        layer.bias.data[...] = b

    tnet = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256), torch.nn.ReLU(),
                               torch.nn.Linear(256, 16)).eval()
    with torch.no_grad():
        for layer, (w, b) in zip([m for m in tnet if isinstance(m, torch.nn.Linear)], weights):
            layer.weight.copy_(torch.from_numpy(w.T.copy()))
            layer.bias.copy_(torch.from_numpy(b))

    rows = []
    for batch in (1, 32):
        x = rng.normal(size=(batch, 64)).astype(np.float32)
        ref = numpy_forward(x)
        out_tt = tt.forward(Tensor(x)).data
        with torch.no_grad():
            out_t = tnet(torch.from_numpy(x)).numpy()
        agree = float(max(np.max(np.abs(out_tt - ref)), np.max(np.abs(out_t - ref))))
        rows.append({"impl": "numpy", "batch": batch, **time_calls(numpy_forward, x, calls)})
        rows.append({"impl": "tinytorch", "batch": batch, **time_calls(lambda z: tt.forward(Tensor(z)), x, calls)})

        def torch_forward(z):
            with torch.no_grad():
                return tnet(torch.from_numpy(z))

        rows.append({"impl": "pytorch", "batch": batch, **time_calls(torch_forward, x, calls)})
        for r in rows[-3:]:
            r["max_abs_output_difference"] = agree
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calls", type=int, default=5000)
    args = ap.parse_args()
    import platform

    import tinytorch

    rng = np.random.default_rng(7)
    out = {"meta": run_meta("tinytorch_checks"), "cpu": platform.processor() or platform.machine(),
           "tinytorch_version": getattr(tinytorch, "__version__", "unknown"),
           "quantizer": check_quantizer(rng), "profiler": check_profiler(), "latency": latency(args.calls),
           "policy_sizes": list(SIZES), "threads": 1}
    for r in out["latency"]:
        print(f"[tinytorch] {r['impl']:9s} batch {r['batch']:2d}: p50 {r['p50_us']:8.1f} us, p99 {r['p99_us']:8.1f} us")
    print(f"[tinytorch] quantizer worst differences: {out['quantizer']}")
    print(f"[tinytorch] profiler: {out['profiler']}")
    write_json(args.out, out)


if __name__ == "__main__":
    main()
