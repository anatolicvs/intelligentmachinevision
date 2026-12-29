"""Datasheet values from MLSys·im and one summary of all results files of the lesson.

    python -m integrations.mlsysbook.summarize --results integrations/mlsysbook/results
    python -m integrations.mlsysbook.summarize --results integrations/mlsysbook/results --datasheets-only

datasheets_mlsysim.json  peak FLOP/s, memory bandwidth, capacity and power of the devices that the notebooks use,
                         read from the MLSys·im hardware registry (Apache-2.0) with the provenance of each entry.
summary.json             the key numbers of every results file that exists, with the model value next to each one.
"""

import argparse
import json
import pathlib

import numpy as np

from . import models
from .common import run_meta, write_json

DEVICES = [("Cloud", "A100"), ("Cloud", "A100_40GB"), ("Cloud", "H100"), ("Cloud", "H200"),
           ("Edge", "JetsonAGXOrin"), ("Edge", "JetsonOrinNX"), ("Edge", "JetsonOrinNano"),
           ("Tiny", "STM32F4"), ("Tiny", "ESP32_S3")]


def q(x, unit):
    return None if x is None else float(x.to(unit).magnitude)


def datasheets():
    import mlsysim
    from mlsysim import Hardware

    rows = {}
    for group, name in DEVICES:
        h = getattr(getattr(Hardware, group), name)
        prec = {k: q(v, "TFLOP/s") if "FLOP" in str(v.units) else float(v.to("TOPS").magnitude)
                for k, v in (h.compute.precision_flops or {}).items()}
        rows[name] = {
            "name": h.name, "peak_tflops": q(h.compute.peak_flops, "TFLOP/s"), "precision": prec,
            "memory_bandwidth_gb_s": q(h.memory.bandwidth, "GB/s"), "memory_capacity_gib": q(h.memory.capacity, "GiB"),
            "sram_kib": q(h.memory.sram_capacity, "KiB"), "flash_kib": q(h.memory.flash_capacity, "KiB"),
            "nvlink_gb_s_bidirectional": q(h.nvlink.bandwidth, "GB/s") if getattr(h, "nvlink", None) else None,
            "tdp_w": q(h.tdp, "W"), "tdp_min_w": q(h.tdp_min, "W"), "tdp_max_w": q(h.tdp_max, "W"),
            "dispatch_tax_ms": q(h.dispatch_tax, "ms") if getattr(h, "dispatch_tax", None) else None,
            "source": h.metadata.provenance.ref, "url": h.metadata.provenance.url,
        }
    return {"meta": run_meta("datasheets"), "mlsysim": mlsysim.__version__, "devices": rows}


def load(results, name):
    p = pathlib.Path(results) / name
    return json.loads(p.read_text()) if p.exists() else None


def summary(results):
    out = {"meta": run_meta("summary")}
    roof = load(results, "roofline.json")
    if roof:
        m = roof["measured"]
        gem = [r for r in roof["rows"] if r["op"] == "gemm" and r["dtype"] == "fp16"]
        out["roofline"] = {"job": roof["meta"]["job"], "gpu": roof["meta"]["gpu"],
                           "copy_bandwidth_gb_s": m["copy_bandwidth_gb_s"], "peak_tflops": m["peak_tflops"],
                           "ridge_flop_per_byte": m["ridge_flop_per_byte"],
                           "fp16_gemm": [(r["m"], r["intensity_flop_per_byte"], r["tflops"], r["fraction_of_model"])
                                         for r in gem]}
    mem = load(results, "train_memory.json")
    if mem:
        rows = mem["rows"]
        per_opt = {}
        for opt in ("sgd", "momentum", "adam"):
            rs = [r for r in rows if r["optimizer"] == opt]
            per_opt[opt] = {"bytes_per_param": float(np.median([r["persistent_bytes"] / r["params"] for r in rs])),
                            "model_bytes_per_param": models.training_state_bytes(1, opt, 4)}
        adam = [r for r in rows if r["optimizer"] == "adam"]
        b = [r["batch"] for r in adam]
        a0, slope = models.fit_linear(b, [r["activation_peak_bytes"] for r in adam])
        s0, saved = models.fit_linear(b, [r["saved_after_forward_bytes"] for r in adam])
        d, layers = adam[0]["width"], adam[0]["layers"]
        out["train_memory"] = {"job": mem["meta"]["job"], "gpu": mem["meta"]["gpu"], "width": d, "layers": layers,
                               "params": adam[0]["params"], "per_optimizer": per_opt,
                               "saved_bytes_per_sample": saved, "model_saved_bytes_per_sample": layers * d * 4,
                               "peak_activation_bytes_per_sample": slope,
                               "checkpointing": [(r["segments"], r["saved_after_forward_bytes"] / r["tensor_bytes"],
                                                  r["activation_peak_bytes"] / r["tensor_bytes"], r["model_units"],
                                                  r["step_ms"]) for r in mem["checkpointing"]],
                               "adam_tflops_largest_batch": max(r["achieved_tflops"] for r in adam)}
    qz = load(results, "quantization.json")
    if qz:
        out["quantization"] = {"job": qz["meta"]["job"], "fp32_val_loss": qz["fp32_val_loss"],
                               "rows": [(r["bits"], r["granularity"], r["group"], r["val_loss"], r["weight_mse"],
                                         r["uniform_noise_mse"]) for r in qz["rows"]]}
    sv = load(results, "serving.json")
    if sv:
        out["serving"] = {"job": sv["meta"]["job"],
                          "fits_ms": {k: (v["fit_t0_ms"], v["fit_t1_ms"], v["batch_latency"][0]["median_ms"])
                                      for k, v in sv["models"].items()},
                          "queue": [(r["max_batch"], r.get("target_rho", r.get("load_over_batch1_capacity")),
                                     r["utilization"], r["mean_latency_ms"], r["p99_latency_ms"],
                                     r["occupancy_time_avg"], r["little_lambda_w"], r["mean_batch"]) for r in sv["queue"]]}
    ar = load(results, "allreduce.json")
    if ar:
        ddp = ar.get("ddp", [])
        t1 = ddp[0]["overlap_step_ms"] if ddp else None
        out["allreduce"] = {"job": ar["meta"]["job"], "world": ar["world"], "fits": ar.get("fits", {}),
                            "ddp": [(r["world"], r["no_overlap_step_ms"], r["overlap_step_ms"],
                                     models.scaling_efficiency(t1, r["overlap_step_ms"], r["world"])) for r in ddp]}
    for name in ("tinytorch_suite.json", "tinytorch_checks.json"):
        d = load(results, name)
        if d:
            out[name.removesuffix(".json")] = {k: v for k, v in d.items() if k not in ("latency", "files")}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--datasheets-only", action="store_true")
    args = ap.parse_args()
    res = pathlib.Path(args.results)
    write_json(res / "datasheets_mlsysim.json", datasheets())
    if not args.datasheets_only:
        s = summary(res)
        write_json(res / "summary.json", s)
        print(json.dumps({k: v for k, v in s.items() if k != "meta"}, indent=1)[:4000])


if __name__ == "__main__":
    main()
