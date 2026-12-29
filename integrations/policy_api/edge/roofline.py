# SPDX-License-Identifier: Apache-2.0
"""Roofline analysis and figures for the Florence-2 DaViT vision encoder on H200 NVL and Jetson Orin.

    bash integrations/policy_api/edge/run.sh roofline

Computes exact Conv + MatMul/Gemm FLOPs and weight byte counts from the exported FP32 ONNX graph
(using static ONNX shape inference with an ONNX Runtime concrete-shape fallback when dynamic Reshape
ops leave unk__* dims), derives arithmetic intensity I(B, precision) = FLOPs / bytes, compares
measured H200 NVL latency.json throughput against the H200 NVL dense roofline, and computes analytical
datasheet projections for Jetson AGX Orin 64GB and Jetson Orin Nano 8GB (explicitly marked not measured).
Writes edge/results/roofline.json and figures in edge/figures/.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import subprocess

import numpy as np

from integrations.policy_api.edge import common

# NVIDIA specifications. tf32, fp16 and int8 are dense: half of the published numbers with 2:4 sparsity.
# fp32 is the published number.
# Sources:
#   H200 NVL: https://www.nvidia.com/en-us/data-center/h200/
#   Jetson AGX Orin 64GB: NVIDIA Jetson AGX Orin Series Technical Brief v1.2 (TB_10749-001_v1.2)
#   Jetson Orin Nano 8GB (Super): https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson/back-to-school/
HARDWARE = {
    "h200_nvl": {
        "name": "NVIDIA H200 NVL",
        "measured": True,
        "memory_gb": 141.0,
        "memory_bw_gb_s": 4800.0,
        "peak_dense_tflops": {"fp32": 60.0, "tf32": 417.8, "fp16": 835.5, "int8": 1670.5},
        "source": "https://www.nvidia.com/en-us/data-center/h200/",
    },
    "jetson_agx_orin_64gb": {
        "name": "NVIDIA Jetson AGX Orin 64GB (GPU only, datasheet)",
        "measured": False,
        "memory_gb": 64.0,
        "memory_bw_gb_s": 204.8,
        "peak_dense_tflops": {"fp32": 5.3, "fp16": 42.5, "int8": 85.0},
        "dla_int8_dense_tops": 52.5,
        "power_w": "15-60",
        "source": "NVIDIA Jetson AGX Orin Series Technical Brief v1.2 (TB_10749-001_v1.2)",
    },
    "jetson_orin_nano_8gb": {
        "name": "NVIDIA Jetson Orin Nano 8GB Super (datasheet)",
        "measured": False,
        "memory_gb": 8.0,
        "memory_bw_gb_s": 102.0,
        "peak_dense_tflops": {"fp32": 2.1, "fp16": 16.75, "int8": 33.5},
        "dla_int8_dense_tops": 0.0,
        "power_w": "7-25",
        "source": "https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson/back-to-school/",
    },
}

BYTES_PER_PARAM = {"fp32": 4, "tf32": 4, "fp16": 2, "int8": 1}


def ridge_point(peak_tflops: float, bw_gb_s: float) -> float:
    """Roofline ridge point I* = Peak (TFLOP/s) / BW (TB/s) in FLOP/byte."""
    return float(peak_tflops / (bw_gb_s / 1e3))


def roofline_ceiling_tflops(intensity: float, peak_tflops: float, bw_gb_s: float) -> float:
    """Achievable TFLOP/s = min(Peak, BW_TB_s * arithmetic_intensity)."""
    return float(min(peak_tflops, (bw_gb_s / 1e3) * intensity))


def _static_shape_of(vi_map: dict, init_shapes: dict, name: str, batch_param: str | None, batch: int = 1) -> list[int] | None:
    if name in init_shapes:
        return list(init_shapes[name])
    vi = vi_map.get(name)
    if vi is None or not vi.type.HasField("tensor_type"):
        return None
    dims = []
    for d in vi.type.tensor_type.shape.dim:
        if d.dim_value > 0:
            dims.append(int(d.dim_value))
        elif d.dim_param and batch_param and d.dim_param == batch_param:
            dims.append(batch)
        else:
            return None
    return dims


def _ort_concrete_shapes(onnx_path: pathlib.Path, need: set[str], init_shapes: dict, batch: int = 1) -> dict[str, list[int]]:
    """Resolve runtime tensor shapes via one CPU ONNX Runtime pass when static shape inference leaves unk__ dims."""
    import onnx
    import onnxruntime as ort

    model = onnx.load(str(onnx_path))
    existing_out = {o.name for o in model.graph.output}
    for name in sorted(need):
        if name not in existing_out:
            vi = onnx.ValueInfoProto()
            vi.name = name
            model.graph.output.append(vi)

    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    feeds = {}
    for inp in sess.get_inputs():
        shape = [batch if (isinstance(d, str) or d is None or d <= 0) else int(d) for d in inp.shape]
        dtype = np.float16 if inp.type == "tensor(float16)" else np.float32
        feeds[inp.name] = np.zeros(shape, dtype=dtype)
    out_names = [o.name for o in sess.get_outputs()]
    outs = sess.run(out_names, feeds)
    shapes = dict(init_shapes)
    for name, arr in zip(out_names, outs):
        shapes[name] = list(arr.shape)
    return shapes


def analyze_onnx_flops(onnx_path: pathlib.Path, batch: int = 1) -> dict:
    """Count Conv, MatMul and Gemm FLOPs (2 * MACs) at the given batch size, and the parameters of an ONNX model."""
    import onnx
    from onnx import shape_inference

    model = onnx.load(str(onnx_path), load_external_data=False)
    batch_param = None
    if model.graph.input and model.graph.input[0].type.HasField("tensor_type"):
        d0 = model.graph.input[0].type.tensor_type.shape.dim[0]
        if d0.dim_param:
            batch_param = d0.dim_param
            d0.ClearField("dim_param")
            d0.dim_value = batch
    model.graph.ClearField("value_info")
    try:
        model = shape_inference.infer_shapes(model)
    except Exception:  # noqa: BLE001
        pass

    init_shapes = {init.name: list(init.dims) for init in model.graph.initializer}
    vi_map = {v.name: v for v in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output)}

    # The values of all FLOAT (1), FLOAT16 (10), BFLOAT16 (16) and INT8 (3) initializers
    param_count = sum(int(math.prod(init.dims)) for init in model.graph.initializer
                      if init.data_type in (1, 10, 16, 3))

    def _tally(get_shape) -> tuple[int, int, int, int]:
        c_f = m_f = g_f = sk = 0
        for node in model.graph.node:
            if node.op_type == "Conv":
                w_shape = get_shape(node.input[1])
                out_shape = get_shape(node.output[0])
                if w_shape and out_shape and len(w_shape) == 4 and len(out_shape) == 4:
                    # w_shape = [C_out, C_in/groups, kH, kW], out_shape = [B, C_out, H_out, W_out]
                    n_out = math.prod(out_shape)
                    macs_per_out = w_shape[1] * w_shape[2] * w_shape[3]
                    c_f += 2 * n_out * macs_per_out
                else:
                    sk += 1
            elif node.op_type == "MatMul":
                a_shape = get_shape(node.input[0])
                b_shape = get_shape(node.input[1])
                out_shape = get_shape(node.output[0])
                if a_shape and b_shape and out_shape and len(a_shape) >= 2 and len(b_shape) >= 2:
                    k = a_shape[-1]
                    m_f += 2 * int(math.prod(out_shape)) * int(k)
                else:
                    sk += 1
            elif node.op_type == "Gemm":
                a_shape = get_shape(node.input[0])
                out_shape = get_shape(node.output[0])
                attrs = {a.name: a.i for a in node.attribute if a.type == 2}
                trans_a = attrs.get("transA", 0)
                if a_shape and out_shape and len(a_shape) == 2 and len(out_shape) == 2:
                    k = a_shape[0] if trans_a else a_shape[1]
                    g_f += 2 * out_shape[0] * out_shape[1] * k
                else:
                    sk += 1
        return c_f, m_f, g_f, sk

    conv_flops, matmul_flops, gemm_flops, skipped = _tally(
        lambda name: _static_shape_of(vi_map, init_shapes, name, batch_param, batch)
    )
    shape_source = "onnx_static"
    if skipped > 0:
        need = {
            x
            for node in model.graph.node
            if node.op_type in ("Conv", "MatMul", "Gemm")
            for x in list(node.input[:2]) + list(node.output[:1])
            if x and x not in init_shapes
        }
        concrete = _ort_concrete_shapes(onnx_path, need, init_shapes, batch=batch)
        conv_flops, matmul_flops, gemm_flops, skipped = _tally(concrete.get)
        shape_source = "onnxruntime_concrete"

    total = conv_flops + matmul_flops + gemm_flops
    return {
        "batch": batch,
        "parameters": int(param_count),
        "conv_flops": int(conv_flops),
        "matmul_flops": int(matmul_flops),
        "gemm_flops": int(gemm_flops),
        "total_flops": int(total),
        "total_gflops": round(total / 1e9, 3),
        "skipped_ops": int(skipped),
        "shape_source": shape_source,
    }


def arithmetic_intensity_table(flops_b1: int, param_count: int, batches=(1, 2, 4, 8, 16, 32),
                               activation_bytes_b1: int | None = None) -> dict:
    """Compute arithmetic intensity (FLOP/byte) across batch sizes and precisions.

    Weight bytes are read once per forward pass (amortized over batch B), while input/output activation
    traffic scales with B. Passing activation_bytes_b1=0 gives the pure weight-reuse upper bound
    I(B, p) = (B * FLOPs_1) / (params * bytes_per_param).
    """
    # Only the input and the output tensor of the network, at FP32: 3*768*768*4 + 577*1024*4 = 9.44 MB.
    # The tensors between the layers are left out, so the intensity is an upper bound.
    if activation_bytes_b1 is None:
        activation_bytes_b1 = (3 * common.IMAGE_SIZE * common.IMAGE_SIZE + common.IMAGE_TOKENS * common.FEATURE_DIM) * 4
    out: dict = {}
    for prec, bpp in BYTES_PER_PARAM.items():
        w_bytes = param_count * bpp
        rows = {}
        for b in batches:
            tot_flops = b * flops_b1
            tot_bytes = w_bytes + b * activation_bytes_b1
            rows[str(b)] = {
                "flops": int(tot_flops),
                "weight_bytes": int(w_bytes),
                "total_bytes": int(tot_bytes),
                "intensity_flop_per_byte": round(tot_flops / tot_bytes, 2),
            }
        out[prec] = rows
    return out


def compute_roofline(onnx_path: pathlib.Path, latency_path: pathlib.Path | None = None) -> dict:
    """Full roofline report combining ONNX FLOPs, hardware ceilings, and measured H200 results if present."""
    op_stats = analyze_onnx_flops(onnx_path, batch=1)
    ai = arithmetic_intensity_table(op_stats["total_flops"], op_stats["parameters"])

    hw_summary = {}
    for key, hw in HARDWARE.items():
        bw = hw["memory_bw_gb_s"]
        ridges = {p: round(ridge_point(pk, bw), 2) for p, pk in hw["peak_dense_tflops"].items()}
        ceilings = {}
        for prec, pk in hw["peak_dense_tflops"].items():
            ceilings[prec] = {}
            for b_str, row in ai[prec].items():
                i_val = row["intensity_flop_per_byte"]
                c_tflops = roofline_ceiling_tflops(i_val, pk, bw)
                t_ms = (row["flops"] / (c_tflops * 1e12)) * 1e3
                ceilings[prec][b_str] = {
                    "ceiling_tflops": round(c_tflops, 2),
                    "regime": "memory_bound" if i_val < ridges[prec] else "compute_bound",
                    "ideal_latency_ms": round(t_ms, 3),
                    "ideal_fps": round(int(b_str) / (t_ms / 1e3), 1),
                }
        hw_summary[key] = {**hw, "ridge_flop_per_byte": ridges, "ceilings": ceilings}

    measured_vs_roofline = {}
    if latency_path is not None and latency_path.exists():
        lat = json.loads(latency_path.read_text())
        h200 = hw_summary["h200_nvl"]
        prec_map = {
            "torch_fp32": "fp32", "trt_fp32": "tf32",
            "torch_fp16": "fp16", "trt_fp16": "fp16",
            "trt_int8_entropy": "int8", "trt_int8_max": "int8",
            "trt_int8_max_fp32hp": "int8", "trt_int8_max_fp16_nomha": "int8",
            "trt_int8_max_fp32hp_nomha": "int8",
        }
        for vname, vdata in lat.get("variants", {}).items():
            prec = prec_map.get(vname, "fp16")
            v_rows = {}
            for b_str, bdata in vdata.get("batches", {}).items():
                fps = bdata["frames_per_s"]
                achieved_tflops = fps * op_stats["total_flops"] / 1e12
                ceil = h200["ceilings"][prec][b_str]["ceiling_tflops"]
                v_rows[b_str] = {
                    "measured_fps": round(fps, 1),
                    "achieved_tflops": round(achieved_tflops, 2),
                    "roofline_ceiling_tflops": ceil,
                    "pct_of_roofline": round(100.0 * achieved_tflops / ceil, 1) if ceil > 0 else 0.0,
                    "regime": h200["ceilings"][prec][b_str]["regime"],
                }
            measured_vs_roofline[vname] = v_rows

    return {
        "model": "Florence-2-large DaViT vision encoder + projector",
        "image_size": common.IMAGE_SIZE,
        "flops_batch1": op_stats,
        "arithmetic_intensity": ai,
        "hardware": hw_summary,
        "h200_measured_vs_roofline": measured_vs_roofline,
    }


def draw_figures(roof: dict, results_dir: pathlib.Path, figures_dir: pathlib.Path) -> list[str]:
    """Generate matplotlib charts and the tile architecture figure in edge/figures/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from shared import flow_figure

    figures_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    # 1. Tile architecture figure (shared/flow_figure.py).
    fig_spec = flow_figure.Figure(
        slug="policy-api-edge",
        title="Edge optimization of the Florence-2 vision encoder",
        desc=("Video frames feed ONNX export in FP32, FP16 and INT8 Q/DQ with train-split calibration. "
              "TensorRT builds strongly typed engines with batch-1 and dynamic profiles. Benchmarks verify "
              "latency, throughput, cosine similarity and end-to-end box IoU."),
        stages=(
            flow_figure.Stage("frames", ("Site frames",), "input", "database", "train calib / test eval"),
            flow_figure.Stage("preproc", ("Preprocess",), "step", "stereo", "H.264, resize, norm", gpu=True),
            flow_figure.Stage("export", ("ONNX + Q/DQ",), "step", "network", "FP32, FP16, INT8"),
            flow_figure.Stage("trt", ("TensorRT 11.5",), "step", "cube_check", "strongly typed engines", gpu=True),
            flow_figure.Stage("bench", ("Bench + IoU",), "step", "chart", "latency, cosine, e2e", gpu=True),
            flow_figure.Stage("results", ("Results",), "data", "database", "JSON, roofline"),
        ),
        group=("export", "bench", "Optimization and verification"),
        feedback=("results", "export", "INT8 failure -> FP32 sensitive ops"),
    )
    svg_path = figures_dir / "edge_pipeline.svg"
    svg_path.write_text(flow_figure.render(fig_spec), encoding="utf-8")
    written.append(str(svg_path))
    rsvg = shutil.which("rsvg-convert")
    if rsvg:
        png_path = figures_dir / "edge_pipeline.png"
        subprocess.run([rsvg, "-z", "2.0", "-o", str(png_path), str(svg_path)], check=True)
        written.append(str(png_path))

    # 2. Latency + throughput + age curve from latency.json
    lat_file = results_dir / "latency.json"
    if lat_file.exists():
        lat = json.loads(lat_file.read_text())
        variants = lat.get("variants", {})
        if variants:
            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.2))
            names = list(variants.keys())
            p50s = [variants[k]["batch1_profile0"]["p50_ms"] for k in names]
            p95s = [variants[k]["batch1_profile0"]["p95_ms"] for k in names]
            x = np.arange(len(names))
            ax1.bar(x - 0.18, p50s, 0.35, label="p50")
            ax1.bar(x + 0.18, p95s, 0.35, label="p95")
            ax1.set_xticks(x)
            ax1.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
            ax1.set_ylabel("GPU latency at batch 1 (ms)")
            ax1.set_title("Batch-1 vision encoder latency (H200 NVL)")
            ax1.grid(axis="y", alpha=0.3)
            ax1.legend(fontsize=8)

            for k in names:
                bs = sorted(int(b) for b in variants[k]["batches"])
                fps = [variants[k]["batches"][str(b)]["frames_per_s"] for b in bs]
                ages = [variants[k]["batches"][str(b)]["oldest_frame_age_ms_at_30fps"] for b in bs]
                ax2.plot(bs, fps, marker="o", label=k)
                ax3.plot(bs, ages, marker="o", label=k)
            ax2.set_xlabel("batch size")
            ax2.set_ylabel("throughput (frames/s)")
            ax2.set_title("Throughput vs batch size")
            ax2.set_xscale("log", base=2)
            ax2.grid(alpha=0.3)
            ax2.legend(fontsize=6.2, ncol=2, loc="center left", bbox_to_anchor=(0.01, 0.25))

            ax3.set_xlabel("batch size")
            ax3.set_ylabel("oldest frame age at 30 fps (ms)")
            ax3.set_title("Batching latency tax: (B-1)/30s + L(B)")
            ax3.set_xscale("log", base=2)
            ax3.axhline(33.33, color="k", linestyle="--", linewidth=1, label="1 frame (33.3 ms)")
            ax3.grid(alpha=0.3)
            ax3.legend(fontsize=7)

            fig.tight_layout()
            p = figures_dir / "latency_throughput.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            written.append(str(p))

    # 3. Roofline plot: H200 NVL measured points + H200 & Orin datasheet ceilings
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    xs = np.logspace(1.0, 5.0, 400)
    h200 = roof["hardware"]["h200_nvl"]
    orin = roof["hardware"]["jetson_agx_orin_64gb"]
    nano = roof["hardware"]["jetson_orin_nano_8gb"]
    for prec, style in (("fp32", ":"), ("tf32", "-."), ("fp16", "-"), ("int8", "--")):
        y_h = np.minimum(h200["peak_dense_tflops"][prec], (h200["memory_bw_gb_s"] / 1e3) * xs)
        ax.plot(xs, y_h, linestyle=style, color="#1f77b4", label=f"H200 NVL {prec.upper()} dense ceiling")
    y_o = np.minimum(orin["peak_dense_tflops"]["fp16"], (orin["memory_bw_gb_s"] / 1e3) * xs)
    ax.plot(xs, y_o, linestyle="-.", color="#d62728", label="AGX Orin 64GB FP16 dense (datasheet, not measured)")
    y_n = np.minimum(nano["peak_dense_tflops"]["fp16"], (nano["memory_bw_gb_s"] / 1e3) * xs)
    ax.plot(xs, y_n, linestyle=":", color="#8c564b", label="Orin Nano 8GB FP16 dense (datasheet, not measured)")

    mvr = roof.get("h200_measured_vs_roofline", {})
    prec_map = {"torch_fp32": "fp32", "trt_fp32": "tf32", "torch_fp16": "fp16", "trt_fp16": "fp16"}
    for vname, vrows in mvr.items():
        if vname not in ("torch_fp32", "trt_fp32", "torch_fp16", "trt_fp16", "trt_int8_max", "trt_int8_max_fp32hp"):
            continue
        prec = prec_map.get(vname, "int8")
        pts_x = [roof["arithmetic_intensity"][prec][b]["intensity_flop_per_byte"] for b in vrows]
        pts_y = [vrows[b]["achieved_tflops"] for b in vrows]
        ax.plot(pts_x, pts_y, marker="o", linewidth=1.2, markersize=4, label=f"measured {vname} (B=1..32)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP / byte)")
    ax.set_ylabel("performance (TFLOP/s or TOP/s)")
    ax.set_title("Roofline: Florence-2 vision encoder (H200 NVL measured vs AGX Orin datasheet)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7, loc="lower right", ncol=2)
    fig.tight_layout()
    rp = figures_dir / "roofline.png"
    fig.savefig(rp, dpi=150)
    plt.close(fig)
    written.append(str(rp))

    # 4. End-to-end preprocessing + detector breakdown if pipeline.json and preprocess_threads1.json exist
    pipe_file = results_dir / "pipeline.json"
    pre_file = results_dir / "preprocess_threads1.json"
    if pipe_file.exists() and pre_file.exists():
        pipe = json.loads(pipe_file.read_text())
        pre = json.loads(pre_file.read_text())
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.2))
        s = pre["steps"]
        cpu_steps = [
            ("H.264 decode", s.get("cpu_h264_decode_1280x720", {}).get("p50_ms", 0)),
            ("YUV->RGB (CPU)", s.get("cpu_yuv420_to_rgb_swscale", {}).get("p50_ms", 0)),
            ("Resize PIL", s.get("cpu_resize_pillow_bicubic", {}).get("p50_ms", 0)),
            ("Resize OpenCV", s.get("cpu_resize_opencv_bicubic", {}).get("p50_ms", 0)),
            ("Norm+CHW", s.get("cpu_normalize_chw_numpy", {}).get("p50_ms", 0)),
            ("GPU upload YUV", s.get("gpu_upload_yuv420_pinned", {}).get("p50_ms", 0)),
            ("GPU full preproc", s.get("gpu_full_path_from_yuv420", {}).get("p50_ms", 0)),
        ]
        ax1.barh([k for k, _ in cpu_steps][::-1], [v for _, v in cpu_steps][::-1], color="#2a7f62")
        ax1.set_xlabel("p50 latency (ms)")
        ax1.set_title("Preprocess steps (1280x720 -> 768x768, 1 CPU thread / H200)")
        ax1.grid(axis="x", alpha=0.3)

        c = pipe["cases"]
        p_steps = [
            ("HF processor (CPU)", c.get("processor_cpu_ms", {}).get("p50_ms", 0)),
            ("Vision encoder (FP16)", c.get("vision_encoder", {}).get("p50_ms", 0)),
            ("Text encoder (FP16)", c.get("text_encoder", {}).get("p50_ms", 0)),
            ("Generate 1p beam1", c.get("generate_1prompt_beam1", {}).get("p50_ms", 0)),
            ("Generate 1p beam3", c.get("generate_1prompt_beam3", {}).get("p50_ms", 0)),
            ("Generate 4p beam1", c.get("generate_4prompts_batched_beam1", {}).get("p50_ms", 0)),
            ("Generate 4p beam3", c.get("generate_4prompts_batched_beam3", {}).get("p50_ms", 0)),
        ]
        ax2.barh([k for k, _ in p_steps][::-1], [v for _, v in p_steps][::-1], color="#db6a2a")
        ax2.axvline(33.33, color="k", linestyle="--", linewidth=1, label="30 fps budget (33.3 ms)")
        ax2.set_xlabel("p50 latency (ms)")
        ax2.set_title("Full Florence-2 detector time budget (PyTorch FP16)")
        ax2.grid(axis="x", alpha=0.3)
        ax2.legend(fontsize=8)

        fig.tight_layout()
        bp = figures_dir / "pipeline_breakdown.png"
        fig.savefig(bp, dpi=150)
        plt.close(fig)
        written.append(str(bp))

    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", type=pathlib.Path, default=common.EDGE_DIR / "vision_fp32.onnx")
    ap.add_argument("--results", type=pathlib.Path, default=common.RESULTS)
    ap.add_argument("--figures", type=pathlib.Path, default=common.FIGURES)
    args = ap.parse_args()
    roof = compute_roofline(args.onnx, args.results / "latency.json")
    common.write_json(args.results / "roofline.json", roof)
    figs = draw_figures(roof, args.results, args.figures)
    print(json.dumps({"roofline_gflops_b1": roof["flops_batch1"]["total_gflops"], "figures": figs}, indent=1))


if __name__ == "__main__":
    main()
