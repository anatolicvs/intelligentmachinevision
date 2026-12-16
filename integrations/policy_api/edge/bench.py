# SPDX-License-Identifier: Apache-2.0
"""Measure the vision encoder engines: latency, throughput against batch, GPU memory, and accuracy.

    python -m integrations.policy_api.edge.bench latency  [--iters 500]       # needs an idle GPU
    python -m integrations.policy_api.edge.bench accuracy [--frames 128]      # embedding cosine against FP32
    python -m integrations.policy_api.edge.bench e2e      [--frames 64]       # box IoU of the whole detector
    python -m integrations.policy_api.edge.bench pipeline                     # where the time of one frame goes

Variants: torch_fp32 and torch_fp16 (eager PyTorch, the baselines), trt_fp32, trt_fp16, trt_int8_entropy,
trt_int8_max (engines of trt_engine.py). All inputs are already on the GPU, so a latency is GPU work only;
preprocess.py measures the steps before (decode, resize, upload).

latency: CUDA events around one call, one call at a time (the camera case), on profile 0 (batch 1).
throughput: `calls` calls back to back at each batch on profile 1, one sync at the end; frames per second.
memory: free GPU memory before the engine loads, after the context exists, and after the largest batch.
accuracy: cosine of each of the 577 output vectors of each test frame against PyTorch FP32.
e2e: the full Florence-2 detector (florence.py prompts, beam 3) with the vision encoder of each variant and
the rest in PyTorch FP32; IoU of the first box of each object against the all-FP32 answer.
The test frames come from the test split; the INT8 calibration frames come from the train split.
Outputs: results/latency.json, results/accuracy.json, results/e2e.json, results/pipeline.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
import types

import numpy as np

from integrations.policy_api.edge import common, export, trt_engine

TRT_VARIANTS = ("fp32", "fp16", "int8_entropy", "int8_max")
BATCHES = (1, 2, 4, 8, 16, 32)


def _free_gib():
    import torch

    f, t = torch.cuda.mem_get_info()
    return f / 2**30, t / 2**30


def cap_memory(reserve_gib: float = 10.0) -> dict:
    """Cap this process's PyTorch memory to the free memory minus a reserve (a GPU shared with another job)."""
    import torch

    free, total = _free_gib()
    frac = max(0.05, min(0.95, (free - reserve_gib) / total))
    torch.cuda.set_per_process_memory_fraction(frac)
    return {"free_gib_at_start": round(free, 1), "total_gib": round(total, 1), "torch_fraction_cap": round(frac, 3)}


def gpu_util_sample() -> dict:
    """Utilization and memory of every process on the visible GPU, from NVML: proof that the GPU was idle."""
    try:
        import os

        import pynvml

        pynvml.nvmlInit()
        idx = int((os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0])
        h = pynvml.nvmlDeviceGetHandleByIndex(idx)
        u = pynvml.nvmlDeviceGetUtilizationRates(h)
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
        return {"util_gpu_pct": u.gpu, "util_mem_pct": u.memory, "processes": len(procs),
                "used_gib": round(pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**30, 2)}
    except Exception as e:  # noqa: BLE001
        return {"error": type(e).__name__}


def time_calls(fn, x, iters: int, warmup: int, stream) -> list[float]:
    import torch

    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn(x)
        stream.synchronize()
        out = []
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            s.record(stream)
            fn(x)
            e.record(stream)
            e.synchronize()
            out.append(s.elapsed_time(e))
    return out


def throughput(fn, x, calls: int, stream) -> float:
    import torch

    with torch.cuda.stream(stream):
        for _ in range(3):
            fn(x)
        stream.synchronize()
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(x)
        stream.synchronize()
        dt = time.perf_counter() - t0
    return calls * int(x.shape[0]) / dt


def torch_encoder(dtype: str):
    import torch

    _, model = export.load_florence("float32", "sdpa")
    enc = export.vision_encoder(model)
    if dtype == "fp16":
        enc = enc.half()
    del model
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def fn(x):
        with torch.no_grad():
            return enc(x.half() if dtype == "fp16" else x)
    return enc, fn


def test_tensor(n: int):
    import torch

    rows = common.frame_rows("test", n)
    return rows, torch.from_numpy(common.batch_pixels(rows)).cuda()


def run_latency(args) -> dict:
    import torch

    rep = {"host": common.host_facts(), "gpu": common.gpu_facts(), "versions": common.versions(),
           "iters": args.iters, "warmup": args.warmup, "throughput_calls": args.calls, "variants": {},
           "gpu_before": gpu_util_sample()}
    rep["memory_cap"] = cap_memory()
    _, x = test_tensor(max(BATCHES))
    for name in args.variants:
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        free0, _ = _free_gib()
        stream = torch.cuda.Stream()
        if name.startswith("torch_"):
            enc, fn = torch_encoder(name.split("_", 1)[1])
            fns = {0: fn, 1: fn}
            weights = sum(p.numel() * p.element_size() for p in enc.parameters())
        else:
            p = trt_engine.engine_path(name.split("_", 1)[1])
            e0 = trt_engine.Engine(p, profile=0)
            e1 = trt_engine.Engine(p, profile=1)
            fns = {0: e0, 1: e1}
            stream = e0.stream
            weights = p.stat().st_size
        free1, _ = _free_gib()
        r = {"weights_or_engine_bytes": int(weights)}
        lat = time_calls(fns[0], x[:1], args.iters, args.warmup, stream if name.startswith("torch_") else fns[0].stream)
        r["batch1_profile0"] = common.percentiles(lat)
        if not name.startswith("torch_"):
            r["batch1_profile1"] = common.percentiles(time_calls(fns[1], x[:1], args.iters // 2, args.warmup,
                                                                 fns[1].stream))
        tp = {}
        for b in BATCHES:
            st = stream if name.startswith("torch_") else fns[1].stream
            lat_b = common.percentiles(time_calls(fns[1], x[:b], max(20, args.iters // (4 * b)), 5, st))
            tp[b] = {"frames_per_s": throughput(fns[1], x[:b], max(10, args.calls // b), st), "latency": lat_b,
                     "oldest_frame_age_ms_at_30fps": common.frame_age_ms(b, lat_b["p50_ms"])}
        r["batches"] = tp
        torch.cuda.synchronize()
        free2, _ = _free_gib()
        r["gpu_memory_gib"] = {"load_and_context": round(free0 - free1, 3), "after_batch_32": round(free0 - free2, 3),
                               "torch_peak_allocated": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
        r["gpu_during"] = gpu_util_sample()
        rep["variants"][name] = r
        print(f"[bench] {name}: batch 1 p50 {r['batch1_profile0']['p50_ms']:.3f} ms p95 "
              f"{r['batch1_profile0']['p95_ms']:.3f} ms; batch 32 {tp[32]['frames_per_s']:.0f} frames/s; "
              f"memory {r['gpu_memory_gib']}", flush=True)
        del fns
        if name.startswith("torch_"):
            del enc
        torch.cuda.reset_peak_memory_stats()
    rep["gpu_after"] = gpu_util_sample()
    return rep


def reference_features(enc32, x, batch: int = 8) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, x.shape[0], batch):
            out.append(enc32(x[i:i + batch]).float().cpu().numpy())
    return np.concatenate(out)


def run_accuracy(args) -> dict:
    import torch

    rep = {"host": common.host_facts(), "gpu": common.gpu_facts(), "frames": args.frames, "variants": {}}
    rep["memory_cap"] = cap_memory()
    rows, x = test_tensor(args.frames)
    rep["test_ids_first_last"] = [rows[0]["id"], rows[-1]["id"]]
    enc32, _ = torch_encoder("fp32")
    ref = reference_features(enc32, x)
    del enc32
    torch.cuda.empty_cache()
    enc16, _ = torch_encoder("fp16")
    outs = {"torch_fp16": reference_features(lambda t: enc16(t.half()), x)}
    del enc16
    torch.cuda.empty_cache()
    for v in args.variants:
        if v.startswith("torch_"):
            continue
        e = trt_engine.Engine(trt_engine.engine_path(v.split("_", 1)[1]), profile=1)
        res = []
        with torch.cuda.stream(e.stream):
            for i in range(0, x.shape[0], 8):
                res.append(e(x[i:i + 8]).float().cpu().numpy())
        outs[v] = np.concatenate(res)
        del e
    for v, y in outs.items():
        cos = common.cosine_rows(y, ref)
        rel = np.linalg.norm((y - ref).reshape(len(y), -1), axis=1) / np.linalg.norm(ref.reshape(len(ref), -1), axis=1)
        rep["variants"][v] = {"cosine_mean": float(cos.mean()), "cosine_p01": float(np.percentile(cos, 1)),
                              "cosine_min": float(cos.min()), "relative_l2_mean": float(rel.mean()),
                              "relative_l2_max": float(rel.max())}
        print(f"[bench] accuracy {v}: {rep['variants'][v]}", flush=True)
    return rep


def detect(proc, model, rows, size, batch_frames: int = 8, beams: int = 3) -> dict:
    """florence.py prompts (one per object) for each frame; returns {id: {object: box in pixels or None}}."""
    import torch
    from PIL import Image

    from integrations.policy_api import florence, pins

    out: dict = {}
    jobs = [(r, k) for r in rows for k in pins.OBJECTS]
    step = batch_frames * len(pins.OBJECTS)
    dt = next(model.parameters()).dtype
    for i in range(0, len(jobs), step):
        part = jobs[i:i + step]
        ims = [Image.fromarray(common.load_rgb(r, size)) for r, _ in part]
        texts = [florence.TASK + florence.PHRASES[r["machine"]][k] for r, k in part]
        enc = proc(text=texts, images=ims, return_tensors="pt", padding=True).to("cuda")
        enc["pixel_values"] = enc["pixel_values"].to(dt)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=64, num_beams=beams, do_sample=False)
        dec = proc.batch_decode(gen, skip_special_tokens=False)
        for (r, k), text in zip(part, dec):
            res = proc.post_process_generation(text, task=florence.TASK, image_size=size)[florence.TASK]
            b = res.get("bboxes") or []
            out.setdefault(r["id"], {})[k] = [float(v) for v in b[0]] if b else None
    return out


def patch_vision(model, fn):
    """Replace the vision encoder of a loaded Florence-2 by fn(pixel_values) -> [B, 577, 1024] (a TensorRT engine)."""
    def get_image_features(pixel_values, **kwargs):
        y = fn(pixel_values.float().contiguous())
        return types.SimpleNamespace(pooler_output=y.to(next(model.parameters()).dtype).clone())

    model.model.get_image_features = get_image_features


def compare(ref: dict, other: dict) -> dict:
    ious, agree, both = [], 0, 0
    per_obj: dict = {}
    for fid, objs in ref.items():
        for k, a in objs.items():
            b = other[fid][k]
            iou = common.box_iou(a, b)
            ious.append(iou)
            per_obj.setdefault(k, []).append(iou)
            agree += (a is None) == (b is None)
            both += a is not None and b is not None
    x = np.asarray(ious)
    return {"pairs": len(x), "iou_mean": float(x.mean()), "iou_median": float(np.median(x)),
            "iou_ge_0.5": float((x >= 0.5).mean()), "iou_ge_0.9": float((x >= 0.9).mean()),
            "same_box_or_none": float(agree / len(x)), "both_have_box": int(both),
            "per_object_iou_mean": {k: float(np.mean(v)) for k, v in per_obj.items()}}


def run_e2e(args) -> dict:
    import torch

    from integrations.policy_api import florence

    rep = {"host": common.host_facts(), "gpu": common.gpu_facts(), "frames": args.frames, "beams": 3,
           "image_size": list(florence.SIZE), "variants": {}}
    rep["memory_cap"] = cap_memory()
    rows = common.frame_rows("test", args.frames)
    proc, model = export.load_florence("float32", "sdpa", args.adapter)
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    ref = detect(proc, model, rows, florence.SIZE)
    rep["reference_s"] = round(time.time() - t0, 1)
    answers = {"torch_fp32": ref}
    for v in args.variants:
        if v.startswith("torch_"):
            continue
        e = trt_engine.Engine(trt_engine.engine_path(v.split("_", 1)[1]), profile=1)

        def fn(x, e=e):
            y = e(x)
            e.stream.synchronize()
            return y
        patch_vision(model, fn)
        answers[v] = detect(proc, model, rows, florence.SIZE)
        del e
    del model
    torch.cuda.empty_cache()
    proc16, model16 = export.load_florence("float16", "sdpa", args.adapter)
    answers["torch_fp16"] = detect(proc16, model16, rows, florence.SIZE)
    for v, ans in answers.items():
        rep["variants"][v] = compare(ref, ans)
        print(f"[bench] e2e {v}: {rep['variants'][v]}", flush=True)
    rep["boxes_found_reference"] = sum(b is not None for o in ref.values() for b in o.values())
    common.write_json(common.EDGE_DIR / "e2e_answers.json", answers)
    return rep


def run_pipeline(args) -> dict:
    """Where the time of one frame goes in the whole detector (PyTorch FP16, as florence.py runs it)."""
    import torch
    from PIL import Image

    from integrations.policy_api import florence, pins

    rep = {"host": common.host_facts(), "gpu": common.gpu_facts(), "gpu_before": gpu_util_sample(), "cases": {}}
    rep["memory_cap"] = cap_memory()
    proc, model = export.load_florence("float16", "sdpa", args.adapter)
    rows = common.frame_rows("test", 8)
    stream = torch.cuda.current_stream()

    def timed(fn, n=args.repeats):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        return common.percentiles(ts)

    r = rows[0]
    im = Image.fromarray(common.load_rgb(r, florence.SIZE))
    texts = [florence.TASK + florence.PHRASES[r["machine"]][k] for k in pins.OBJECTS]
    enc1 = proc(text=texts[:1], images=[im], return_tensors="pt").to("cuda")
    enc1["pixel_values"] = enc1["pixel_values"].half()
    enc4 = proc(text=texts, images=[im] * 4, return_tensors="pt", padding=True).to("cuda")
    enc4["pixel_values"] = enc4["pixel_values"].half()
    with torch.no_grad():
        rep["cases"]["processor_cpu_ms"] = timed(lambda: proc(text=texts[:1], images=[im], return_tensors="pt"))
        rep["cases"]["vision_encoder"] = timed(lambda: model.model.get_image_features(enc1["pixel_values"]))
        feats = model.model.get_image_features(enc1["pixel_values"]).pooler_output
        emb = model.get_input_embeddings()(enc1["input_ids"])
        mask = model.model.get_placeholder_mask(enc1["input_ids"], emb, feats)
        emb = emb.masked_scatter(mask, feats)
        rep["prompt_tokens"] = int(enc1["input_ids"].shape[1])
        rep["cases"]["text_encoder"] = timed(lambda: model.model.language_model.encoder(
            inputs_embeds=emb, attention_mask=enc1["attention_mask"]))
        for beams in (1, 3):
            g = model.generate(**enc1, max_new_tokens=64, num_beams=beams, do_sample=False)
            rep[f"answer_tokens_beam{beams}"] = int(g.shape[1])
            rep["cases"][f"generate_1prompt_beam{beams}"] = timed(
                lambda b=beams: model.generate(**enc1, max_new_tokens=64, num_beams=b, do_sample=False))
            rep["cases"][f"generate_4prompts_batched_beam{beams}"] = timed(
                lambda b=beams: model.generate(**enc4, max_new_tokens=64, num_beams=b, do_sample=False))
    rep["gpu_after"] = gpu_util_sample()
    for k, v in rep["cases"].items():
        print(f"[bench] pipeline {k}: p50 {v['p50_ms']:.2f} ms", flush=True)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["latency", "accuracy", "e2e", "pipeline"])
    ap.add_argument("--variants", nargs="+",
                    default=["torch_fp32", "torch_fp16"] + [f"trt_{v}" for v in TRT_VARIANTS])
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--calls", type=int, default=512, help="frames for each throughput point")
    ap.add_argument("--frames", type=int)
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--adapter", help="Florence-2 LoRA adapter (florence.py train); default: the base model")
    ap.add_argument("--out")
    args = ap.parse_args()
    args.variants = [v for v in args.variants]
    if args.what == "latency":
        rep = run_latency(args)
    elif args.what == "accuracy":
        args.frames = args.frames or 128
        rep = run_accuracy(args)
    elif args.what == "e2e":
        args.frames = args.frames or 64
        rep = run_e2e(args)
    else:
        rep = run_pipeline(args)
    rep["command"] = "python -m integrations.policy_api.edge.bench " + args.what
    common.write_json(common.RESULTS / (args.out or f"{args.what}.json"), rep)
    print(json.dumps({"wrote": args.out or f"{args.what}.json"}))


if __name__ == "__main__":
    main()
