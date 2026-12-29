"""Measure each inference file of each policy: error against the baseline, latency, throughput and size.

    python -m integrations.modelopt_inference.measure --device cuda --results results/latency_gpu.json
    python -m integrations.modelopt_inference.measure --device cpu  --results results/latency_cpu.json

The files come from build.py. Each row of the result is one way to run the policy:

  pytorch_fp32        the training checkpoint in PyTorch: the baseline
  pytorch_fake_int8   the ModelOpt save, restored with mto.restore: INT8 simulated in float32
  onnxruntime_fp32    policy_fp32.onnx in ONNX Runtime
  onnxruntime_int8    policy_int8.onnx (Q/DQ nodes) in ONNX Runtime
  tensorrt_fp32       a TensorRT engine from policy_fp32.onnx                 (GPU only)
  tensorrt_int8       a TensorRT engine from policy_int8.onnx: real INT8 layers (GPU only)

One call is `policy.predict(obs)` with NumPy arrays on the host. So each time includes
the copy to the device and back, as a control loop sees it. The observations are the
held-out observations that the simulation recorded.
"""

import argparse
import json
import os
import pathlib
import platform
import time

import numpy as np

from . import build, checks, policies, runtime

HERE = pathlib.Path(__file__).resolve().parent
LABELS = {
    "pytorch_fp32": "PyTorch, FP32 checkpoint (baseline)",
    "pytorch_fake_int8": "PyTorch, ModelOpt restore (simulated INT8)",
    "onnxruntime_fp32": "ONNX Runtime, FP32",
    "onnxruntime_int8": "ONNX Runtime, INT8 Q/DQ",
    "tensorrt_fp32": "TensorRT, FP32",
    "tensorrt_int8": "TensorRT, INT8 Q/DQ",
}


def latency(policy, obs, batch, calls, warmup, seed=0):
    """Times `calls` calls of predict with `batch` observations each. Returns milliseconds."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(obs) - batch + 1, size=warmup + calls)
    times = np.empty(calls)
    for i, start in enumerate(starts):
        x = obs[start] if batch == 1 else obs[start : start + batch]
        t0 = time.perf_counter_ns()
        policy.predict(x)
        if i >= warmup:
            times[i - warmup] = (time.perf_counter_ns() - t0) / 1e6
    p50, p95, p99 = np.percentile(times, [50, 95, 99])
    return {"batch": batch, "calls": calls, "p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99),
            "mean_ms": float(times.mean()), "min_ms": float(times.min()),
            "throughput_obs_per_s": float(batch * 1e3 / times.mean())}


def predict_all(policy, obs, chunk=1000):
    return np.concatenate([policy.predict(obs[i : i + chunk]) for i in range(0, len(obs), chunk)])


def hardware(device):
    info = {"cpu": "unknown", "cpus_for_this_process": len(os.sched_getaffinity(0)), "device": device}
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    if device == "cuda":
        import torch

        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        info["gpu_memory_gib"] = round(props.total_memory / 2**30, 1)
        info["gpu_compute_capability"] = f"{props.major}.{props.minor}"
        info["gpu_count_visible"] = torch.cuda.device_count()
        info["cuda_of_pytorch"] = torch.version.cuda
    return info


def rows_for(name, artifacts, device):
    """(key, file, loader) for each way to run the policy on `device`."""
    spec, folder = policies.SPECS[name], pathlib.Path(artifacts) / name
    checkpoint = spec.checkpoint()
    rows = [
        ("pytorch_fp32", checkpoint, lambda: runtime.load(checkpoint, model=name, device=device)),
        ("pytorch_fake_int8", folder / "policy.modelopt.pth",
         lambda: runtime.load(folder / "policy.modelopt.pth", device=device)),
        ("onnxruntime_fp32", folder / "policy_fp32.onnx", lambda: runtime.load(folder / "policy_fp32.onnx", device=device)),
        ("onnxruntime_int8", folder / "policy_int8.onnx", lambda: runtime.load(folder / "policy_int8.onnx", device=device)),
    ]
    if device == "cuda":
        for precision in ("fp32", "int8"):
            engine = folder / f"policy_{precision}.engine"
            rows.append((f"tensorrt_{precision}", engine, lambda engine=engine: runtime.load(engine)))
    return rows


def measure_model(name, artifacts, data_dir, device, batches, calls, max_batch):
    import torch

    data = build.load_data(data_dir, name)
    heldout = np.ascontiguousarray(data["heldout_obs"], dtype=np.float32)
    folder = pathlib.Path(artifacts) / name
    manifest = json.loads((folder / runtime.MANIFEST).read_text())
    changed = [f for f, meta in manifest["files"].items() if build.sha256(folder / f) != meta["sha256"]]
    baseline = policies.load_baseline(policies.SPECS[name])
    y_base = checks.run(baseline, torch.from_numpy(heldout)).numpy()
    result = {"title": manifest["title"], "heldout_observations": int(len(heldout)),
              "action_std_heldout": float(y_base.std()), "files_differ_from_manifest": changed,
              "manifest_sha256": build.sha256(folder / runtime.MANIFEST), "engines": {}, "rows": {}}

    if device == "cuda":
        for precision in ("fp32", "int8"):
            try:
                result["engines"][precision] = runtime.build_engine(
                    folder / f"policy_{precision}.onnx", folder / f"policy_{precision}.engine", max_batch)
            except Exception as error:
                result["engines"][precision] = {"error": f"{type(error).__name__}: {str(error)[:400]}"}
            print(f"[measure] {name}: TensorRT engine {precision}: "
                  f"{ {k: v for k, v in result['engines'][precision].items() if k != 'layer_names'} }", flush=True)

    for key, path, loader in rows_for(name, artifacts, device):
        row = {"label": LABELS[key], "file": path.name, "device": device}
        try:
            row["bytes"] = path.stat().st_size
            start = time.perf_counter()
            policy = loader()
            policy.predict(heldout[0])
            row["load_and_first_call_s"] = round(time.perf_counter() - start, 3)
            row["error_vs_baseline"] = checks.error_stats(predict_all(policy, heldout), y_base)
            row["latency"] = [latency(policy, heldout, batch, calls if batch == 1 else max(100, calls // 10),
                                      max(20, calls // 10 if batch == 1 else calls // 100)) for batch in batches]
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {str(error)[:400]}"
        result["rows"][key] = row
        first = row.get("latency", [{}])[0]
        print(f"[measure] {name} {key:18s} {device}: "
              + (f"p50 {first['p50_ms']:.3f} ms, p99 {first['p99_ms']:.3f} ms at batch 1, "
                 f"rmse {row['error_vs_baseline']['rmse']:.5f}" if "latency" in row else row["error"]), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=sorted(policies.SPECS), choices=sorted(policies.SPECS))
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--data", type=pathlib.Path, default=build.DATA_ROOT / "data")
    parser.add_argument("--artifacts", type=pathlib.Path, default=build.DATA_ROOT / "artifacts")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 1024])
    parser.add_argument("--calls", type=int, default=5000, help="timed calls at batch 1; a tenth of it at other sizes")
    parser.add_argument("--results", type=pathlib.Path, default=None)
    parser.add_argument("--slurm-job", default=os.environ.get("SLURM_JOB_ID", "none"))
    args = parser.parse_args(argv)

    import torch

    torch.set_num_threads(1)  # one CPU thread for each CPU row, so the rows compare
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("[measure] no usable GPU for this PyTorch build. Use --device cpu, or a newer GPU.")
    versions = build.versions()
    try:
        import tensorrt

        versions["tensorrt"] = tensorrt.__version__
    except ImportError:
        versions["tensorrt"] = None
    payload = {"generated_by": "integrations/modelopt_inference/measure.py", "host": build.node_alias(),
               "slurm_job": args.slurm_job, "hardware": hardware(args.device), "versions": versions,
               "platform": platform.platform(),
               "protocol": {"call": "policy.predict(numpy array) -> numpy array, with the copies to and from the device",
                            "batches": args.batches, "calls_at_batch_1": args.calls, "cpu_threads": 1,
                            "observations": "held-out observations recorded in simulation"},
               "models": {}}
    for name in args.models:
        payload["models"][name] = measure_model(name, args.artifacts, args.data, args.device, args.batches,
                                                args.calls, max(args.batches))
    out = args.results or HERE / "results" / f"latency_{'gpu' if args.device == 'cuda' else 'cpu'}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"[measure] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
