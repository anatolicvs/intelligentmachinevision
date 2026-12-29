# SPDX-License-Identifier: Apache-2.0
"""Build TensorRT engines from the ONNX files of export.py, and run them with PyTorch tensors.

    python -m integrations.policy_api.edge.trt_engine build [--precisions fp32 fp16 int8_entropy] [--max-batch 32]

The network is strongly typed: each layer keeps the data type of the ONNX graph. FP16 comes from the FP16 graph,
INT8 from the Q/DQ nodes of the INT8 graph (explicit quantization). TensorRT 11.5 has no FP16 or INT8 builder
flag (build.json records the flag list), so the precision lives in the ONNX file, not in the builder.

Each engine has two optimization profiles: profile 0 holds batch 1 only (the camera case, tuned for latency);
profile 1 covers batch 1 to max-batch, tuned at batch opt-batch (the throughput case).
Outputs: DIR/vision_<precision>.engine and DIR/build_<precision>.json; results/build.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from integrations.policy_api.edge import common

INPUT = "pixel_values"
OUTPUT = "image_features"


def build(onnx_path: pathlib.Path, engine_path: pathlib.Path, max_batch: int = 32, opt_batch: int = 16,
          workspace_gib: float = 32.0) -> dict:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    t0 = time.time()
    if not parser.parse_from_file(str(onnx_path)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"TensorRT cannot parse {onnx_path}: {errs[:3]}")
    parse_s = time.time() - t0
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gib * 2**30))
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    s = (3, common.IMAGE_SIZE, common.IMAGE_SIZE)
    for lo, opt, hi in ((1, 1, 1), (1, opt_batch, max_batch)):
        p = builder.create_optimization_profile()
        p.set_shape(INPUT, (lo, *s), (opt, *s), (hi, *s))
        config.add_optimization_profile(p)
    t1 = time.time()
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError(f"TensorRT built no engine from {onnx_path}")
    build_s = time.time() - t1
    engine_path.write_bytes(bytes(blob))
    rep = {"onnx": onnx_path.name, "engine": engine_path.name, "engine_bytes": engine_path.stat().st_size,
           "onnx_bytes": onnx_path.stat().st_size, "parse_s": round(parse_s, 1), "build_s": round(build_s, 1),
           "profiles": [[1, 1, 1], [1, opt_batch, max_batch]], "workspace_gib": workspace_gib,
           "strongly_typed": True, "tensorrt": trt.__version__,
           "builder_flags_available": sorted(f for f in dir(trt.BuilderFlag) if f.isupper())}
    rep.update(inspect(engine_path))
    return rep


def inspect(engine_path: pathlib.Path) -> dict:
    """Layer count and the data type of each layer's output, from the engine inspector."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.ERROR)
    eng = trt.Runtime(logger).deserialize_cuda_engine(engine_path.read_bytes())
    info = json.loads(eng.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    layers = info.get("Layers", [])
    types: dict[str, int] = {}
    out_dtypes: dict[str, int] = {}
    for L in layers:
        if not isinstance(L, dict):
            continue
        types[L.get("LayerType", "?")] = types.get(L.get("LayerType", "?"), 0) + 1
        for o in L.get("Outputs", []):
            fmt = str(o.get("Format/Datatype") or o.get("Format") or o.get("Datatype") or o.get("Type") or "")
            up = fmt.upper()
            if "INT8" in up:
                key = "int8"
            elif "HALF" in up or "FP16" in up or "FLOAT16" in up:
                key = "fp16"
            elif "BF16" in up or "BFLOAT16" in up:
                key = "bf16"
            elif "INT32" in up or "INT64" in up:
                key = "int32"
            elif "FLOAT" in up or "FP32" in up:
                key = "fp32"
            else:
                key = fmt.split()[0] if fmt else "?"
            out_dtypes[key] = out_dtypes.get(key, 0) + 1
    return {"layers": len(layers), "layer_types": dict(sorted(types.items(), key=lambda kv: -kv[1])),
            "layer_output_dtypes": out_dtypes,
            "device_memory_bytes_profile0": int(eng.get_device_memory_size_for_profile_v2(0)),
            "device_memory_bytes_profile1": int(eng.get_device_memory_size_for_profile_v2(1))}


class Engine:
    """One engine and one execution context. Input and output live on the GPU as torch tensors."""

    def __init__(self, path: pathlib.Path, profile: int = 0):
        import tensorrt as trt
        import torch

        self.logger = trt.Logger(trt.Logger.ERROR)
        self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(pathlib.Path(path).read_bytes())
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.profile = profile
        self.context.set_optimization_profile_async(profile, self.stream.cuda_stream)
        self.stream.synchronize()
        dtype_map = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        self.in_dtype = dtype_map[self.engine.get_tensor_dtype(INPUT)]
        self.out_dtype = dtype_map[self.engine.get_tensor_dtype(OUTPUT)]
        self._out: dict[int, object] = {}

    def __call__(self, x):
        """x: float32 CUDA tensor [B, 3, 768, 768]. Returns [B, 577, 1024] on the GPU (call on self.stream)."""
        import torch

        if x.ndim != 4 or tuple(x.shape[1:]) != (3, common.IMAGE_SIZE, common.IMAGE_SIZE):
            raise ValueError(f"expected [B, 3, {common.IMAGE_SIZE}, {common.IMAGE_SIZE}], got {tuple(x.shape)}")
        if x.dtype != self.in_dtype or not x.is_contiguous():
            x = x.to(self.in_dtype).contiguous()
        cur = torch.cuda.current_stream()
        if cur != self.stream:
            self.stream.wait_stream(cur)
        b = int(x.shape[0])
        if b not in self._out:
            self._out[b] = torch.empty((b, common.IMAGE_TOKENS, common.FEATURE_DIM), dtype=self.out_dtype,
                                       device="cuda")
        out = self._out[b]
        self.context.set_input_shape(INPUT, tuple(x.shape))
        self.context.set_tensor_address(INPUT, x.data_ptr())
        self.context.set_tensor_address(OUTPUT, out.data_ptr())
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT did not run the engine")
        return out


def engine_path(precision: str, root: pathlib.Path = common.EDGE_DIR) -> pathlib.Path:
    return root / f"vision_{precision}.engine"


def merge_build_reports(root: pathlib.Path = common.EDGE_DIR, res: pathlib.Path = common.RESULTS / "build.json") -> dict:
    """Merge per-precision build_<precision>.json files in `root` into one results/build.json."""
    merged = json.loads(res.read_text()) if res.exists() else {}
    for p in sorted(root.glob("build_*.json")):
        key = p.stem[len("build_"):]
        merged[key] = json.loads(p.read_text())
    common.write_json(res, merged)
    return merged


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["build", "merge", "inspect"])
    ap.add_argument("--dir", type=pathlib.Path, default=common.EDGE_DIR)
    ap.add_argument("--precisions", nargs="+", default=["fp32", "fp16", "int8_entropy", "int8_max"])
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--opt-batch", type=int, default=16)
    ap.add_argument("--workspace-gib", type=float, default=32.0)
    ap.add_argument("--no-merge", action="store_true", help="skip updating results/build.json (safe for parallel GPUs)")
    args = ap.parse_args()
    if args.what == "merge":
        merged = merge_build_reports(args.dir)
        print(f"[trt] merged {sorted(merged.keys())} into {common.RESULTS / 'build.json'}", flush=True)
        return
    if args.what == "inspect":
        for p in sorted(args.dir.glob("build_*.json")):
            key = p.stem[len("build_"):]
            eng = engine_path(key, args.dir)
            if not eng.exists():
                continue
            rep = json.loads(p.read_text())
            rep.update(inspect(eng))
            common.write_json(p, rep)
            print(f"[trt] inspected {key}: layers={rep['layers']} dtypes={rep['layer_output_dtypes']}", flush=True)
        merge_build_reports(args.dir)
        return
    out = {}
    for p in args.precisions:
        rep = build(args.dir / f"vision_{p}.onnx", engine_path(p, args.dir), args.max_batch, args.opt_batch,
                    workspace_gib=args.workspace_gib)
        rep["gpu"] = common.gpu_facts()
        rep["host"] = common.host_facts()
        common.write_json(args.dir / f"build_{p}.json", rep)
        out[p] = rep
        print(f"[trt] {p}: engine {rep['engine_bytes'] / 2**20:.1f} MiB, build {rep['build_s']} s, "
              f"layers {rep['layers']}, output dtypes {rep['layer_output_dtypes']}", flush=True)
    if not args.no_merge:
        res = common.RESULTS / "build.json"
        old = json.loads(res.read_text()) if res.exists() else {}
        old.update(out)
        common.write_json(res, old)


if __name__ == "__main__":
    main()
