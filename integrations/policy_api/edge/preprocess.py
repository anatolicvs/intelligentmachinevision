# SPDX-License-Identifier: Apache-2.0
"""Cost of the steps before the model, for one camera frame: decode, color conversion, resize, normalize, upload.

    python -m integrations.policy_api.edge.preprocess [--frames 300] [--threads 1]

CPU steps (one thread unless --threads): H.264 decode of the 1280 x 720 loader video with PyAV (YUV 4:2:0 out),
YUV to RGB with swscale, JPEG decode with Pillow, resize to 768 x 768 (Pillow bicubic, OpenCV bicubic),
normalize and HWC to CHW in NumPy, and the Hugging Face image processor of Florence-2 (the path of florence.py).
GPU steps (CUDA, PyTorch): upload of the uint8 frame, YUV 4:2:0 to RGB as a matrix product, bicubic resize and
normalize, and JPEG decode with nvJPEG (torchvision.io.decode_jpeg on the GPU).
Each step is timed alone, `frames` times; GPU steps end with a stream sync. Output: results/preprocess.json.
"""

from __future__ import annotations

import argparse
import io
import os
import time

import numpy as np

from integrations.policy_api import pins
from integrations.policy_api.edge import common

SIZE = common.IMAGE_SIZE


def _t(fn, n: int, sync=None) -> dict:
    for _ in range(3):
        fn()
    if sync:
        sync()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    return common.percentiles(ts)


def decode_frames(n: int, threads: int):
    """Decode n frames of the loader video; returns the times (ms) and the last YUV planes."""
    import av

    times, frames = [], []
    with av.open(str(pins.VIDEO_DIR / "loader.mp4")) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO" if threads > 1 else "SLICE"
        s.codec_context.thread_count = threads
        it = c.decode(s)
        for _ in range(n):
            t0 = time.perf_counter()
            fr = next(it)
            times.append((time.perf_counter() - t0) * 1e3)
            frames.append(fr)
    return times, frames


def yuv_to_rgb_matrix():
    """BT.601 limited range YUV to RGB, the matrix of the H.264 stream of the videos (no color tags: BT.601)."""
    return np.array([[1.164, 0.0, 1.596], [1.164, -0.392, -0.813], [1.164, 2.017, 0.0]], np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--threads", type=int, default=1, help="CPU threads of each CPU step")
    args = ap.parse_args()
    import cv2
    import torch
    import torch.nn.functional as F
    from PIL import Image

    cv2.setNumThreads(args.threads)
    torch.set_num_threads(args.threads)
    n = args.frames
    rep = {"host": common.host_facts(), "gpu": common.gpu_facts(), "versions": common.versions(), "frames": n,
           "cpu_threads": args.threads, "load_average": os.getloadavg(), "steps": {}}
    st = rep["steps"]
    dec_ms, frames = decode_frames(n, args.threads)
    st["cpu_h264_decode_1280x720"] = common.percentiles(dec_ms[5:])
    fr = frames[-1]
    rep["video_format"] = {"width": fr.width, "height": fr.height, "format": fr.format.name}
    st["cpu_yuv420_to_rgb_swscale"] = _t(lambda: fr.to_ndarray(format="rgb24"), n)
    rgb = fr.to_ndarray(format="rgb24")
    jpg = io.BytesIO()
    Image.fromarray(rgb).save(jpg, format="JPEG", quality=pins.JPEG_QUALITY)
    jpg = jpg.getvalue()
    rep["jpeg_bytes"] = len(jpg)
    st["cpu_jpeg_decode_pillow"] = _t(lambda: np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB")), n)
    pil = Image.fromarray(rgb)
    st["cpu_resize_pillow_bicubic"] = _t(lambda: pil.resize((SIZE, SIZE), Image.BICUBIC), n)
    st["cpu_resize_opencv_bicubic"] = _t(lambda: cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC), n)
    small = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    st["cpu_normalize_chw_numpy"] = _t(lambda: np.ascontiguousarray(
        ((small.astype(np.float32) / 255.0 - common.MEAN) / common.STD).transpose(2, 0, 1)), n)
    st["cpu_full_path_pixel_values"] = _t(lambda: common.pixel_values(rgb), n)
    from transformers import AutoProcessor

    from integrations.policy_api import engine

    proc = AutoProcessor.from_pretrained(str(engine.model_path("florence")))
    st["cpu_hf_image_processor"] = _t(lambda: proc.image_processor(images=[pil], return_tensors="pt"), max(30, n // 5))

    if torch.cuda.is_available():
        sync = torch.cuda.synchronize
        dev = "cuda"
        rgb_pinned = torch.from_numpy(rgb).pin_memory()
        rgb_pageable = torch.from_numpy(rgb.copy())
        st["gpu_upload_rgb_uint8_pinned"] = _t(lambda: rgb_pinned.to(dev, non_blocking=True), n, sync)
        st["gpu_upload_rgb_uint8_pageable"] = _t(lambda: rgb_pageable.to(dev), n, sync)
        f32 = torch.from_numpy(common.pixel_values(rgb)).pin_memory()
        st["gpu_upload_pixel_values_float32_pinned"] = _t(lambda: f32.to(dev, non_blocking=True), n, sync)
        planes = [np.asarray(p) for p in fr.planes]           # Y full size, U and V at half width and height
        y = torch.from_numpy(np.frombuffer(fr.planes[0], np.uint8).reshape(fr.height, -1)[:, :fr.width].copy())
        u = torch.from_numpy(np.frombuffer(fr.planes[1], np.uint8).reshape(fr.height // 2, -1)[:, :fr.width // 2].copy())
        v = torch.from_numpy(np.frombuffer(fr.planes[2], np.uint8).reshape(fr.height // 2, -1)[:, :fr.width // 2].copy())
        rep["yuv420_bytes"] = int(y.numel() + u.numel() + v.numel())
        rep["rgb_bytes"] = int(rgb.nbytes)
        del planes
        yp, up, vp = (t.pin_memory() for t in (y, u, v))
        st["gpu_upload_yuv420_pinned"] = _t(lambda: [t.to(dev, non_blocking=True) for t in (yp, up, vp)], n, sync)
        yg, ug, vg = (t.to(dev) for t in (y, u, v))
        m = torch.from_numpy(yuv_to_rgb_matrix()).to(dev)
        mean = torch.tensor(common.MEAN, device=dev).view(3, 1, 1)
        std = torch.tensor(common.STD, device=dev).view(3, 1, 1)

        def gpu_yuv_to_rgb():
            yy = yg.float() - 16.0
            uu = F.interpolate(ug[None, None].float(), scale_factor=2, mode="nearest")[0, 0] - 128.0
            vv = F.interpolate(vg[None, None].float(), scale_factor=2, mode="nearest")[0, 0] - 128.0
            yuv = torch.stack([yy, uu, vv])                   # 3 x H x W
            return (torch.einsum("ij,jhw->ihw", m, yuv) / 255.0).clamp(0, 1)

        st["gpu_yuv420_to_rgb"] = _t(gpu_yuv_to_rgb, n, sync)
        rgb_f = gpu_yuv_to_rgb()

        def gpu_resize_norm():
            r = F.interpolate(rgb_f[None], size=(SIZE, SIZE), mode="bicubic", align_corners=False)
            return (r - mean) / std

        st["gpu_resize_bicubic_normalize"] = _t(gpu_resize_norm, n, sync)
        st["gpu_full_path_from_yuv420"] = _t(lambda: (lambda r: (r - mean) / std)(
            F.interpolate(gpu_yuv_to_rgb()[None], size=(SIZE, SIZE), mode="bicubic", align_corners=False)), n, sync)
        # The GPU path against the CPU path on the same frame: mean absolute difference of the model input.
        ref = torch.from_numpy(common.pixel_values(rgb)).to(dev)
        rep["gpu_vs_cpu_pixel_values_mean_abs_diff"] = float((gpu_resize_norm()[0] - ref).abs().mean())
        try:
            from torchvision.io import decode_jpeg

            data = torch.frombuffer(bytearray(jpg), dtype=torch.uint8)
            st["gpu_jpeg_decode_nvjpeg"] = _t(lambda: decode_jpeg(data, device=dev), n, sync)
            batch = [data] * 8
            st["gpu_jpeg_decode_nvjpeg_batch8"] = _t(lambda: decode_jpeg(batch, device=dev), max(30, n // 4), sync)
        except Exception as e:  # noqa: BLE001
            rep["nvjpeg_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    rep["budget_30fps_ms"] = 1e3 / common.CAMERA_FPS
    for k, v in st.items():
        print(f"[preprocess] {k}: p50 {v['p50_ms']:.3f} ms", flush=True)
    rep["command"] = f"python -m integrations.policy_api.edge.preprocess --frames {n} --threads {args.threads}"
    common.write_json(common.RESULTS / f"preprocess_threads{args.threads}.json", rep)


if __name__ == "__main__":
    main()
