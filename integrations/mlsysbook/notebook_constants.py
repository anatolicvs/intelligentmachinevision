"""The measured numbers of the interactive_math/mlsys notebooks, made from the results files of this folder.

    python -m integrations.mlsysbook.notebook_constants --check            # exit 1 if a notebook differs
    python -m integrations.mlsysbook.notebook_constants --write            # rewrite the return value in place

A notebook cannot read files (it also runs in the browser), so each one holds its measured numbers as a literal
in a `measured_*()` or `datasheet_*()` function. This tool builds each literal from results/*.json and compares it
with the notebook, or writes it into the notebook. Only the `return` statement of the function changes.
"""

import argparse
import ast
import json
import pathlib
import pprint
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
NB = REPO / "interactive_math" / "mlsys"


def _load(results, name):
    return json.loads((results / name).read_text())


def r(x, n=3):
    return float(round(float(x), n))


def roofline(res):
    d = _load(res, "roofline.json")
    rows = d["rows"]

    def g(dt):
        return [(r["m"], r_(r["intensity_flop_per_byte"]), r_(r["tflops"])) for r in rows
                if r["op"] == "gemm" and r["dtype"] == dt]

    r_ = lambda x: r(x, 2)  # noqa: E731
    m = d["measured"]
    return {"gpu": d["meta"]["gpu"], "job": d["meta"]["job"], "copy_gb_s": r(m["copy_bandwidth_gb_s"], 1),
            "peak_fp16_tflops": r(m["peak_tflops"]["fp16"], 2), "peak_fp32_tflops": r(m["peak_tflops"]["fp32"], 2),
            "gemm_fp16": g("fp16"), "gemm_fp32": g("fp32")}


def datasheet_a100(res):
    a = _load(res, "datasheets_mlsysim.json")["devices"]["A100"]
    return {"fp16_tflops": a["precision"]["fp16_dense"], "fp32_tflops": a["precision"]["fp32"],
            "bandwidth_gb_s": a["memory_bandwidth_gb_s"], "dispatch_ms": a["dispatch_tax_ms"]}


def memory(res):
    d = _load(res, "train_memory.json")
    rows = d["rows"]
    per = {}
    for opt in ("sgd", "momentum", "adam"):
        rs = [x for x in rows if x["optimizer"] == opt]
        per[opt] = r(sorted(x["persistent_bytes"] / x["params"] for x in rs)[len(rs) // 2], 3)
    adam = [x for x in rows if x["optimizer"] == "adam"]
    ck = d["checkpointing"]
    return {"gpu": d["meta"]["gpu"], "job": d["meta"]["job"], "width": adam[0]["width"], "layers": adam[0]["layers"],
            "params": adam[0]["params"], "bytes_per_param": per,
            "adam_rows": [(x["batch"], r(x["saved_after_forward_bytes"] / 2**30, 4), r(x["activation_peak_bytes"] / 2**30, 4),
                           r(x["step_ms"], 1)) for x in adam],
            "ckpt_layers": ck[0]["layers"], "ckpt_batch": ck[0]["batch"],
            "ckpt_rows": [(x["segments"], r(x["saved_after_forward_bytes"] / x["tensor_bytes"], 2),
                           r(x["activation_peak_bytes"] / x["tensor_bytes"], 2), r(x["step_ms"], 1)) for x in ck]}


def quant(res):
    d = _load(res, "quantization.json")
    s = d["settings"]
    return {"gpu": d["meta"]["gpu"], "job": d["meta"]["job"], "params": s["params"], "steps": s["steps"],
            "best_step": s.get("best_step", s["steps"]),
            "fp32_val_loss": r(d["fp32_val_loss"], 4),
            "rows": [(x["bits"], x["granularity"] if x["group"] is None else f"group {x['group']}",
                      r(x["val_loss"], 4), float(f"{x['weight_mse']:.4g}"), float(f"{x['uniform_noise_mse']:.4g}"))
                     for x in d["rows"]]}


def serving(res):
    d = _load(res, "serving.json")
    mods = d["models"]
    q = d["queue"]
    return {"gpu": d["meta"]["gpu"], "job": d["meta"]["job"],
            "policy_mlp": [(x["batch"], r(x["median_ms"], 4)) for x in mods["policy_mlp"]["batch_latency"]],
            "char_gpt": [(x["batch"], r(x["median_ms"], 3)) for x in mods["char_gpt"]["batch_latency"]],
            "service_ms": r(q[0]["service_ms_batch1"], 3),
            "queue_b1": [(x["target_rho"], r(x["utilization"]), r(x["mean_latency_ms"]), r(x["p99_latency_ms"]),
                          r(x["occupancy_time_avg"], 4), r(x["little_lambda_w"], 4)) for x in q if x["max_batch"] == 1],
            "queue_b32": [(x["load_over_batch1_capacity"], r(x["throughput_per_s"], 1), r(x["mean_latency_ms"]),
                           r(x["p99_latency_ms"]), r(x["mean_batch"], 2)) for x in q if x["max_batch"] == 32]}


def allreduce(res):
    d = _load(res, "allreduce.json")
    out = {"gpu": d["meta"]["gpus"][0], "job": d["meta"]["job"], "world": d["world"]}
    for key in ("Ring", "default"):
        if key in d["sweeps"]:
            out[f"sweep_{key.lower()}"] = [(x["bytes"], r(x["ms"], 4)) for x in d["sweeps"][key]]
            f = d["fits"][key]
            out[f"fit_{key.lower()}"] = {"alpha_us": r(f["alpha_s"] * 1e6, 2), "bandwidth_gb_s": r(f["bandwidth_gb_s"], 1)}
    out["ddp"] = [(x["world"], r(x["no_overlap_step_ms"], 2), r(x["overlap_step_ms"], 2)) for x in d["ddp"]]
    out["grad_bytes"] = d["ddp_settings"]["gradient_bytes"]
    return out


def cpu_latency(res):
    d = _load(res, "tinytorch_checks.json")
    return {"job": d["meta"]["job"], "cpu": d["cpu"],
            "rows": [(x["impl"], x["batch"], r(x["p50_us"], 1), r(x["p99_us"], 1)) for x in d["latency"]]}


def gpu_policy(res):
    d = _load(res, "serving.json")
    first = d["models"]["policy_mlp"]["batch_latency"][0]
    return {"gpu": d["meta"]["gpu"], "job": d["meta"]["job"], "batch1_ms": r(first["median_ms"], 4),
            "batch1_p99_ms": r(first["p99_ms"], 4)}


def devices(res):
    devs = _load(res, "datasheets_mlsysim.json")["devices"]
    keep = ("A100", "JetsonAGXOrin", "JetsonOrinNX", "JetsonOrinNano", "STM32F4")
    return {k: {"name": devs[k]["name"], "tflops": devs[k]["peak_tflops"], "bandwidth_gb_s": devs[k]["memory_bandwidth_gb_s"],
                "memory_gib": devs[k]["memory_capacity_gib"], "tdp_w": devs[k]["tdp_w"], "tdp_min_w": devs[k]["tdp_min_w"]}
            for k in keep}


# notebook file -> function name -> builder
TABLE = {
    "01_iron_law_roofline.py": {"measured_roofline": roofline, "datasheet_a100": datasheet_a100},
    "02_training_memory.py": {"measured_memory": memory},
    "03_quantization.py": {"measured_quant": quant},
    "04_allreduce_data_parallel.py": {"measured_allreduce": allreduce},
    "05_serving_queues.py": {"measured_serving": serving},
    "06_edge_budget.py": {"measured_cpu_latency": cpu_latency, "measured_gpu_policy": gpu_policy,
                          "datasheet_devices": devices},
}


def return_span(src, func):
    """(first line, last line) of the return statement of a top-level function, 1-based, and its indent."""
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name == func:
            ret = [n for n in node.body if isinstance(n, ast.Return)][-1]
            return ret.lineno, ret.end_lineno, ret.col_offset
    raise KeyError(func)


def current_value(src, func):
    a, b, _ = return_span(src, func)
    text = "\n".join(src.splitlines()[a - 1 : b]).strip()
    return ast.literal_eval(text[len("return"):].strip())


def literal(value, indent):
    body = pprint.pformat(value, width=116 - indent, sort_dicts=False)
    lines = body.splitlines()
    pad = " " * indent
    return "\n".join([pad + "return " + lines[0]] + [pad + "       " + ln for ln in lines[1:]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=pathlib.Path, default=HERE / "results")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--only", nargs="*", help="notebook file names")
    args = ap.parse_args()
    bad = 0
    for nb, funcs in TABLE.items():
        if args.only and nb not in args.only:
            continue
        path = NB / nb
        if not path.exists():
            continue
        src = path.read_text()
        for func, build in funcs.items():
            try:
                want = build(args.results)
            except (FileNotFoundError, KeyError) as err:
                print(f"[constants] {nb}:{func}: no results ({err})")
                continue
            have = current_value(src, func)
            if have == want:
                print(f"[constants] {nb}:{func}: up to date")
                continue
            bad += 1
            print(f"[constants] {nb}:{func}: differs from the results")
            if args.write:
                a, b, col = return_span(src, func)
                lines = src.splitlines()
                src = "\n".join(lines[: a - 1] + [literal(want, col)] + lines[b:]) + "\n"
        if args.write:
            path.write_text(src)
    if args.check and bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
