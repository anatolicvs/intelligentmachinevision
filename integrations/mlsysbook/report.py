"""Write the GPU result tables of README.md from the results files.

    python -m integrations.mlsysbook.report            # rewrites the block between the two gpu-results markers

Every number of the block comes from results/*.json; the block names the job of each file.
"""

import json
import pathlib

from . import models

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE / "results"
README = HERE / "README.md"
START, END = "<!-- gpu-results:start -->", "<!-- gpu-results:end -->"
CPU_START, CPU_END = "<!-- cpu-results:start -->", "<!-- cpu-results:end -->"


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def block():
    parts = []
    sheet = (load("datasheets_mlsysim.json") or {}).get("devices", {})
    roof = load("roofline.json")
    if roof:
        m, meta = roof["measured"], roof["meta"]
        gpu = meta["gpu"]
        key = ("A100_40GB" if "A100" in gpu and "40GB" in gpu else "A100" if "A100" in gpu else
               None if "NVL" in gpu else "H100_PCIe" if "H100" in gpu and "PCIe" in gpu else "H100" if "H100" in gpu else None)
        a = sheet.get(key, {}) if key else {}
        fp16 = a.get("precision", {}).get("fp16_dense", a.get("peak_tflops", 0.0))
        note = (f"The datasheet column is the MLSys·im entry {key}." if a else
                f"The MLSys·im registry has no entry for the {gpu}, so the table shows measured values only.")
        parts.append(f"#### Roofline\n\n{note} Job {meta['job']}, {gpu}, PyTorch {meta['torch']}, no TF32. "
                     "Source: [`results/roofline.json`](results/roofline.json).\n")
        sheet_vals = [f"{a.get('memory_bandwidth_gb_s', 0):,.0f} GB/s", f"{fp16:.0f} TFLOP/s",
                      f"{a.get('precision', {}).get('fp32', 0):.1f} TFLOP/s",
                      f"{fp16 * 1000 / max(a.get('memory_bandwidth_gb_s', 1), 1):.0f} FLOP/byte"] if a else ["no entry"] * 4
        parts.append(table(["Quantity", "Measured", "Datasheet (MLSys·im)"], [
            ["Copy bandwidth", f"{m['copy_bandwidth_gb_s']:,.0f} GB/s", sheet_vals[0]],
            ["FP16 GEMM peak", f"{m['peak_tflops']['fp16']:.1f} TFLOP/s", sheet_vals[1]],
            ["FP32 GEMM peak", f"{m['peak_tflops']['fp32']:.2f} TFLOP/s", sheet_vals[2]],
            ["FP16 ridge point", f"{m['ridge_flop_per_byte']['fp16']:.0f} FLOP/byte", sheet_vals[3]],
        ]))
        rows = [[r["m"], f"{r['intensity_flop_per_byte']:.1f}", f"{r['tflops']:.2f}", f"{100 * r['fraction_of_model']:.0f} %"]
                for r in roof["rows"] if r["op"] == "gemm" and r["dtype"] == "fp16"]
        parts.append("\nFP16 GEMM with $K = N = 8192$; the last column compares with the roofline of the measured peak and bandwidth.\n")
        parts.append(table(["Batch M", "FLOP/byte", "TFLOP/s", "Share of the measured roofline"], rows))
    mem = load("train_memory.json")
    if mem:
        meta = mem["meta"]
        rows = mem["rows"]
        p = rows[0]["params"]
        per = {}
        for opt in ("sgd", "momentum", "adam"):
            rs = [r for r in rows if r["optimizer"] == opt]
            per[opt] = sorted(r["persistent_bytes"] / r["params"] for r in rs)[len(rs) // 2]
        adam = [r for r in rows if r["optimizer"] == "adam"]
        parts.append(f"\n#### Training memory\n\nJob {meta['job']}, {meta['gpu']}: MLP of {rows[0]['layers']} blocks of width "
                     f"{rows[0]['width']}, {p / 1e9:.2f} billion parameters, FP32. "
                     "Source: [`results/train_memory.json`](results/train_memory.json).\n")
        parts.append(table(["Optimizer", "Bytes per parameter, measured", "Model 4 (2 + k)"],
                           [[o, f"{per[o]:.3f}", models.training_state_bytes(1, o, 4)] for o in per]))
        parts.append("\n" + table(["Batch", "Saved after forward (GiB)", "Model b L d 4 (GiB)", "Peak of backward (GiB)", "Step (ms)"],
                                  [[r["batch"], f"{r['saved_after_forward_bytes'] / 2**30:.3f}",
                                    f"{r['model_activation_bytes'] / 2**30:.3f}", f"{r['activation_peak_bytes'] / 2**30:.3f}",
                                    f"{r['step_ms']:.0f}"] for r in adam]))
        ck = mem["checkpointing"]
        parts.append(f"\nCheckpointing, {ck[0]['layers']} blocks, batch {ck[0]['batch']}, in units of one $b \\times d$ tensor:\n")
        parts.append(table(["Segments s", "Saved after forward", "Peak of backward", "Model s + L/s", "Step (ms)"],
                           [[r["segments"] or "none", f"{r['saved_after_forward_bytes'] / r['tensor_bytes']:.2f}",
                             f"{r['activation_peak_bytes'] / r['tensor_bytes']:.2f}",
                             f"{r['model_units']:.1f}", f"{r['step_ms']:.0f}"] for r in ck]))
    qz = load("quantization.json")
    if qz:
        s, meta = qz["settings"], qz["meta"]
        parts.append(f"\n#### Quantization of a trained character transformer\n\nJob {meta['job']}, {meta['gpu']}: "
                     f"{s['params'] / 1e6:.1f} million parameters, up to {s['steps']} steps on tiny Shakespeare "
                     f"({s['train_seconds']:.0f} s). The run keeps step {s.get('best_step', s['steps'])}, where the "
                     f"validation loss was lowest. FP32 validation loss {qz['fp32_val_loss']:.4f} nats per character. "
                     "Only the linear weights are quantized. Source: [`results/quantization.json`](results/quantization.json).\n")
        parts.append(table(["Bits", "Scales", "Validation loss", "Change", "Weight MSE", "Model step^2/12"],
                           [[r["bits"], r["granularity"] if r["group"] is None else f"group of {r['group']}",
                             f"{r['val_loss']:.4f}", f"{r['delta_val_loss']:+.4f}", f"{r['weight_mse']:.3e}",
                             f"{r['uniform_noise_mse']:.3e}"] for r in qz["rows"]]))
    seeds = sorted(RES.glob("quantization_seed*.json"))
    if len(seeds) > 1:
        runs = [json.loads(p.read_text()) for p in seeds]
        names = [(r["bits"], r["granularity"], r["group"]) for r in runs[0]["rows"]]
        rows = [["FP32", "", f"{min(x['fp32_val_loss'] for x in runs):.4f} to {max(x['fp32_val_loss'] for x in runs):.4f}"]]
        for i, (b, g, grp) in enumerate(names):
            vals = [x["rows"][i]["delta_val_loss"] for x in runs]
            rows.append([b, g if grp is None else f"group of {grp}", f"{min(vals):+.4f} to {max(vals):+.4f}"])
        parts.append(f"\nThe same run with {len(runs)} training seeds (one for each GPU): range over the seeds. "
                     f"Kept steps: {', '.join(str(x['settings']['best_step']) for x in runs)}.\n")
        parts.append(table(["Bits", "Scales", "Change of the validation loss (FP32 row: the loss itself)"], rows))
    sv = load("serving.json")
    if sv:
        meta = sv["meta"]
        parts.append(f"\n#### Serving\n\nJob {meta['job']}, {meta['gpu']}. One call: pinned host input, GPU forward, host output. "
                     "Source: [`results/serving.json`](results/serving.json).\n")
        parts.append(table(["Model", "T(1)", "Fit t0", "Fit t1"],
                           [[k, f"{v['batch_latency'][0]['median_ms']:.3f} ms", f"{v['fit_t0_ms']:.3f} ms",
                             f"{v['fit_t1_ms']:.4f} ms"] for k, v in sv["models"].items()]))
        q1 = [r for r in sv["queue"] if r["max_batch"] == 1]
        parts.append("\nReal-time queue of the transformer, Poisson arrivals, one worker, batch 1:\n")
        parts.append(table(["Target load", "Busy share", "Mean (ms)", "p99 (ms)", "Mean count L", "lambda W"],
                           [[r["target_rho"], f"{r['utilization']:.2f}", f"{r['mean_latency_ms']:.2f}",
                             f"{r['p99_latency_ms']:.2f}", f"{r['occupancy_time_avg']:.3f}", f"{r['little_lambda_w']:.3f}"]
                            for r in q1]))
        q32 = [r for r in sv["queue"] if r["max_batch"] == 32]
        parts.append("\nThe same queue with dynamic batching (at most 32 requests per call):\n")
        parts.append(table(["Load over 1/T(1)", "Served per second", "Mean batch", "Mean (ms)", "p99 (ms)"],
                           [[r["load_over_batch1_capacity"], f"{r['throughput_per_s']:.0f}", f"{r['mean_batch']:.1f}",
                             f"{r['mean_latency_ms']:.2f}", f"{r['p99_latency_ms']:.2f}"] for r in q32]))
    ar = load("allreduce.json")
    if ar:
        meta = ar["meta"]
        parts.append(f"\n#### AllReduce and data parallelism\n\nJob {meta['job']}, {ar['world']} x {meta['gpus'][0]}. "
                     "Source: [`results/allreduce.json`](results/allreduce.json).\n")
        if ar.get("fits"):
            parts.append(table(["NCCL algorithm", "alpha (fit)", "B (fit)", "Smallest message (1 KiB)"],
                               [[k, f"{f['alpha_s'] * 1e6:.1f} us", f"{f['bandwidth_gb_s']:.0f} GB/s",
                                 f"{f['smallest_message_ms'] * 1000:.0f} us"] for k, f in ar["fits"].items()]))
        t1 = ar["ddp"][0]["overlap_step_ms"]
        parts.append(f"\nData parallelism with the same batch on each GPU, gradient {ar['ddp_settings']['gradient_bytes'] / 1e9:.2f} GB:\n")
        parts.append(table(["GPUs", "Step, AllReduce after backward (ms)", "Step, DDP overlap (ms)", "Efficiency (DDP)"],
                           [[r["world"], f"{r['no_overlap_step_ms']:.1f}", f"{r['overlap_step_ms']:.1f}",
                             f"{100 * models.scaling_efficiency(t1, r['overlap_step_ms'], r['world']):.0f} %"]
                            for r in ar["ddp"]]))
    if not parts:
        return "The GPU job has not written its results files yet."
    return "\n".join(parts)


def cpu_block():
    suite, checks = load("tinytorch_suite.json"), load("tinytorch_checks.json")
    if not suite or not checks:
        return "The CPU job has not written its results files yet."
    st, su = suite["settings"], suite["suites"]
    parts = [f"Test suites: job {suite['meta']['job']}, one node with {st.get('cpus', '?')} CPUs. Cross-checks and latency: "
             f"job {checks['meta']['job']}, {checks['meta']['node']}. Sources: "
             "[`results/tinytorch_suite.json`](results/tinytorch_suite.json), "
             "[`results/tinytorch_checks.json`](results/tinytorch_checks.json).\n"]

    def row(name, label):
        r = su.get(name, {})
        if r.get("missing"):
            return [label, "not run"]
        return [label, f"{r['passed']:,} passed, {r['failed']} failed, {r['skipped']} skipped in {r['seconds']:.0f} s"]

    q, p = checks["quantizer"], checks["profiler"]
    parts.append(table(["Step", "Result"], [
        ["`tito dev export --all` (20 module sources to the package)",
         f"exit status {st.get('export_status')} in {st.get('export_seconds')} s"],
        row("unit", f"TinyTorch suite without e2e and milestones, {st.get('workers')} workers"),
        row("milestones_smoke", "Milestone smoke tests"),
        row("milestones_slow", "Milestone runs (`-m slow`: perceptron to kernels, real training)"),
        row("mlsysim", "MLSys·im suite"),
        [f"TinyTorch INT8 quantizer against `models.asymmetric_int8`, {q['cases']} random tensors",
         f"{q['code_mismatches']} code mismatches, largest scale difference {q['scale_rel']:.1e}"],
        ["TinyTorch profiler against the formulas",
         f"{p['params_tinytorch']:,} parameters in both; FLOPs {p['flops_tinytorch']:,} against "
         f"{p['flops_formula']:,} plus {p['relu_outputs']} ReLU outputs"],
    ]))
    lat = {(r["impl"], r["batch"]): r for r in checks["latency"]}
    parts.append(f"\nOne forward pass of the policy MLP {'-'.join(str(x) for x in checks['policy_sizes'])} on one CPU thread "
                 f"({checks['latency'][0]['calls']:,} calls):\n")
    parts.append(table(["Implementation", "Batch 1, p50", "Batch 1, p99", "Batch 32, p50"],
                       [[impl, f"{lat[(impl, 1)]['p50_us']:,.1f} us", f"{lat[(impl, 1)]['p99_us']:,.1f} us",
                         f"{lat[(impl, 32)]['p50_us']:,.1f} us"] for impl in ("numpy", "pytorch", "tinytorch")]))
    return "\n".join(parts)


def replace(text, start, end, body):
    a, b = text.index(start) + len(start), text.index(end)
    return text[:a] + "\n" + body + "\n" + text[b:]


def main():
    text = README.read_text()
    text = replace(text, CPU_START, CPU_END, cpu_block())
    text = replace(text, START, END, block())
    README.write_text(text)
    print(f"[report] wrote the CPU and GPU blocks of {README}")


if __name__ == "__main__":
    main()
