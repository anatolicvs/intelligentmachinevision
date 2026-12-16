# SPDX-License-Identifier: Apache-2.0
"""Export the Florence-2 vision encoder to ONNX in three precisions: FP32, FP16, INT8 (Q/DQ nodes).

    python -m integrations.policy_api.edge.export [--calib 128] [--methods entropy max] [--out DIR]

The vision encoder is the DaViT backbone plus the projector of Florence-2-large: one 768 x 768 image in,
577 tokens of width 1024 out. It runs once for each frame. The rest of Florence-2 (a 12-layer text encoder and a
12-layer decoder that writes the answer token by token with beam search) stays in PyTorch: see README.md.

Steps:
  1  load the model in FP32 with eager attention (plain MatMul and Softmax in the graph)
  2  export ONNX with a dynamic batch axis; check ONNX Runtime against PyTorch on 2 frames
  3  FP16: modelopt.onnx.autocast keeps inputs and outputs in FP32 and the rest in FP16
  4  INT8: modelopt.onnx.quantization puts Q/DQ nodes on the inputs of MatMul, Conv and Gemm; the scales come
     from the calibration frames (train split, never the test frames); other layers run in FP16
Outputs in DIR (default $POLICY_API_ROOT/edge): vision_{fp32,fp16,int8_<method>}.onnx, calib.npy,
export.json; a copy of export.json goes to results/export.json.
"""

from __future__ import annotations

import argparse
import pathlib
import time

from typing import Any

import numpy as np

from integrations.policy_api.edge import common


def load_florence(dtype: str = "float32", attn: str = "eager", adapter: str | None = None):
    """Florence-2-large of pins.MODELS["florence"] from the local model folder, on CUDA if present."""
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    from integrations.policy_api import engine

    md = str(engine.model_path("florence"))
    proc = AutoProcessor.from_pretrained(md)
    model = Florence2ForConditionalGeneration.from_pretrained(
        md, dtype=getattr(torch, dtype), attn_implementation=attn, use_kernels=False).eval()
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload().eval()
    if torch.cuda.is_available():
        model = model.to("cuda")
    return proc, model


def vision_encoder(model):
    """The part of Florence-2 that sees the image: backbone stages, then the projector. Same math as
    Florence2Model.get_image_features, written without its output wrappers so that the exporter sees tensors only."""
    import torch

    side = common.IMAGE_SIZE // 32           # 24: the backbone reduces 768 by 4 x 2 x 2 x 2

    class VisionEncoder(torch.nn.Module):
        """The input is always 768 x 768, so the two position tables of the projector are constants here.
        The projector builds them with torch.arange from the feature map size at each call; as constants the
        ONNX graph has no Range node (an ONNX Runtime pass of the FP16 converter failed on that Range node)."""

        def __init__(self, inner):
            super().__init__()
            self.tower = inner.vision_tower
            p = inner.multi_modal_projector
            self.image_projection, self.image_proj_norm = p.image_projection, p.image_proj_norm
            c = p.image_projection.in_features
            with torch.no_grad():
                dummy = torch.zeros(1, c, side, side, device=p.image_projection.weight.device,
                                    dtype=p.image_projection.weight.dtype)
                self.register_buffer("pos2d", p.image_position_embed(dummy).clone())          # 1 x C x 24 x 24
                self.register_buffer("temporal", p.visual_temporal_embed(dummy.flatten(2).transpose(1, 2)[:, :1])
                                     .reshape(1, 1, c).clone())                               # 1 x 1 x C

        def forward(self, pixel_values):
            h = pixel_values.to(self.tower.convs[0].conv.weight.dtype)
            for conv, block in zip(self.tower.convs, self.tower.blocks):
                h = conv(h)
                for layer in block:
                    h = layer(h)
            # Florence2MultiModalProjector.forward with the constant tables: 1 mean token + 576 spatial tokens.
            tokens = (h + self.pos2d).flatten(2).transpose(1, 2) + self.temporal               # B x 576 x C
            feats = torch.cat([tokens.mean(dim=1, keepdim=True), tokens], dim=1)              # B x 577 x C
            return self.image_proj_norm(self.image_projection(feats))

    inner = model.model if hasattr(model, "model") else model
    return VisionEncoder(inner).eval()


def export_fp32(enc, path: pathlib.Path, sample) -> dict:
    import torch

    t0 = time.time()
    batch = torch.export.Dim("batch", min=1, max=64)
    try:
        torch.onnx.export(enc, (sample,), str(path), input_names=["pixel_values"], output_names=["image_features"],
                          dynamic_shapes={"pixel_values": {0: batch}}, opset_version=18, dynamo=True,
                          external_data=False)
        exporter = "dynamo"
    except Exception as e:  # noqa: BLE001  (fall back to the TorchScript exporter; the error goes to the report)
        print(f"[export] dynamo exporter failed: {type(e).__name__}: {str(e)[:300]}; TorchScript exporter next")
        torch.onnx.export(enc, (sample,), str(path), input_names=["pixel_values"], output_names=["image_features"],
                          dynamic_axes={"pixel_values": {0: "batch"}, "image_features": {0: "batch"}},
                          opset_version=18, dynamo=False)
        exporter = "torchscript"
    return {"exporter": exporter, "seconds": round(time.time() - t0, 1)}


def onnx_summary(path: pathlib.Path) -> dict:
    import onnx

    m = onnx.load(str(path), load_external_data=False)
    ops: dict[str, int] = {}
    for n in m.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    return {"bytes": path.stat().st_size, "nodes": len(m.graph.node), "opset": m.opset_import[0].version,
            "top_ops": dict(sorted(ops.items(), key=lambda kv: -kv[1])[:12]),
            "quantize_linear": ops.get("QuantizeLinear", 0), "dequantize_linear": ops.get("DequantizeLinear", 0)}


def ort_check(path: pathlib.Path, x: np.ndarray, ref: np.ndarray) -> dict:
    """ONNX Runtime on the CPU against the PyTorch output: the export is right before TensorRT sees it."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 16
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    y = s.run(None, {"pixel_values": x})[0]
    cos = common.cosine_rows(y, ref)
    return {"frames": int(x.shape[0]), "cosine_min": float(cos.min()), "cosine_mean": float(cos.mean()),
            "max_abs_diff": float(np.abs(y - ref).max()), "ref_abs_max": float(np.abs(ref).max())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path, default=common.EDGE_DIR)
    ap.add_argument("--calib", type=int, default=128, help="calibration frames from the train split")
    ap.add_argument("--methods", nargs="+", default=["entropy", "max"], help="INT8 calibration methods")
    ap.add_argument("--adapter", help="LoRA adapter folder of florence.py train (merged before export)")
    ap.add_argument("--skip", nargs="*", default=[], choices=["fp32", "fp16", "int8"])
    ap.add_argument("--high-precision-dtype", default="fp16", choices=["fp16", "fp32"],
                    help="precision of non-quantized ops in INT8 ONNX export")
    ap.add_argument("--disable-mha-qdq", action="store_true",
                    help="skip Q/DQ insertion on attention MatMul nodes")
    ap.add_argument("--op-types-to-exclude", nargs="*", default=None,
                    help="ONNX op types excluded from INT8 quantization")
    ap.add_argument("--tag", default="", help="optional suffix for INT8 output filename and report key")
    ap.add_argument("--merge", action="store_true",
                    help="merge new precision entries into existing export.json instead of overwriting")
    ap.add_argument("--out-json", type=pathlib.Path, default=None,
                    help="write report to this JSON file instead of updating results/export.json")
    args = ap.parse_args()
    import json
    import torch

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    res_path = common.RESULTS / "export.json"
    if args.merge and res_path.exists():
        rep: dict[str, Any] = json.loads(res_path.read_text())
    else:
        rep = {"host": common.host_facts(), "versions": common.versions(), "adapter": args.adapter,
               "image_size": common.IMAGE_SIZE}
    proc, model = load_florence("float32", "eager", args.adapter)
    enc = vision_encoder(model)
    n_par = sum(p.numel() for p in enc.parameters())
    rep["vision_encoder_parameters"] = int(n_par)
    rep["florence_parameters"] = int(sum(p.numel() for p in model.parameters()))

    calib_rows = common.frame_rows("train", args.calib)
    calib_file = out / "calib.npy"
    if (args.merge or args.out_json is not None) and calib_file.exists():
        calib = np.load(calib_file)[:args.calib]
    else:
        calib = common.batch_pixels(calib_rows)
        np.save(calib_file, calib)
    rep["calibration"] = {"split": "train", "frames": len(calib_rows),
                          "sources": sorted({r["source"] for r in calib_rows}),
                          "ids_first_last": [calib_rows[0]["id"], calib_rows[-1]["id"]]}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x2 = torch.from_numpy(calib[:2]).to(dev)
    with torch.no_grad():
        ref = model.model.get_image_features(x2).pooler_output.float().cpu().numpy()   # the original code path
        mine = enc(x2).float().cpu().numpy()
    rep["output_shape"] = list(ref.shape)
    rep["wrapper_vs_original_max_abs_diff"] = float(np.abs(mine - ref).max())

    fp32 = out / "vision_fp32.onnx"
    if "fp32" not in args.skip:
        raw = out / "vision_fp32_raw.onnx"
        rep["fp32"] = export_fp32(enc.cpu(), raw, torch.from_numpy(calib[:1]))
        enc.to(dev)
        rep["fp32_raw"] = onnx_summary(raw)
        import onnx
        import onnxslim

        t0 = time.time()
        onnx.save(onnxslim.slim(str(raw)), str(fp32))          # constant folding and shape cleanup
        raw.unlink()
        rep["fp32"].update(slim_s=round(time.time() - t0, 1), **onnx_summary(fp32),
                           ort_cpu_vs_torch=ort_check(fp32, calib[:2], ref))
        print(f"[export] fp32: {rep['fp32']}")
    del model
    if "fp16" not in args.skip:
        import onnx
        from modelopt.onnx.autocast import convert_to_f16, convert_to_mixed_precision

        t0 = time.time()
        try:
            m16 = convert_to_mixed_precision(str(fp32), low_precision_type="fp16", keep_io_types=True)
            tool = "modelopt.onnx.autocast.convert_to_mixed_precision"
        except Exception as e:  # noqa: BLE001  (the plain converter needs no ONNX Runtime pass)
            print(f"[export] convert_to_mixed_precision failed: {type(e).__name__}: {str(e)[:200]}")
            m16 = convert_to_f16(onnx.load(str(fp32)), keep_io_types=True, op_block_list=["LayerNormalization"])
            tool = "modelopt.onnx.autocast.convert_to_f16 (LayerNormalization kept in FP32)"
        p16 = out / "vision_fp16.onnx"
        onnx.save(m16, str(p16))
        rep["fp16"] = {"tool": tool, "keep_io_types": True,
                       "seconds": round(time.time() - t0, 1), **onnx_summary(p16),
                       "ort_cpu_vs_torch": ort_check(p16, calib[:2], ref)}
        print(f"[export] fp16: {rep['fp16']}")
    if "int8" not in args.skip:
        import shutil
        import tempfile
        from modelopt.onnx.quantization import quantize

        suffix = f"_{args.tag}" if args.tag else ""
        for method in args.methods:
            t0 = time.time()
            key = f"int8_{method}{suffix}"
            p8 = out / f"vision_{key}.onnx"
            # modelopt.onnx.quantization.quantize() runs infer_shapes_path in place on onnx_path;
            # copy to a private temp file so parallel runs never race on vision_fp32.onnx.
            with tempfile.TemporaryDirectory(prefix=f"q_{key}_", dir=str(out)) as qtmp:
                src_copy = pathlib.Path(qtmp) / fp32.name
                shutil.copy2(fp32, src_copy)
                qkwargs: dict = dict(
                    onnx_path=str(src_copy), quantize_mode="int8", calibration_data={"pixel_values": calib},
                    calibration_method=method, calibration_shapes="pixel_values:1x3x768x768",
                    calibration_eps=["cuda:0", "cpu"] if dev == "cuda" else ["cpu"],
                    high_precision_dtype=args.high_precision_dtype,
                    disable_mha_qdq=args.disable_mha_qdq,
                    output_path=str(p8), log_level="WARNING",
                )
                if args.op_types_to_exclude:
                    qkwargs["op_types_to_exclude"] = args.op_types_to_exclude
                quantize(**qkwargs)
            rep[key] = {"tool": "modelopt.onnx.quantization.quantize", "calibration_method": method,
                        "high_precision_dtype": args.high_precision_dtype,
                        "disable_mha_qdq": bool(args.disable_mha_qdq),
                        "op_types_to_exclude": args.op_types_to_exclude,
                        "seconds": round(time.time() - t0, 1),
                        **onnx_summary(p8), "ort_cpu_vs_torch": ort_check(p8, calib[:2], ref)}
            print(f"[export] {key}: {rep[key]}", flush=True)
    if args.out_json is not None:
        common.write_json(args.out_json, rep)
    else:
        common.write_json(out / "export.json", rep)
        common.write_json(res_path, rep)


if __name__ == "__main__":
    main()
