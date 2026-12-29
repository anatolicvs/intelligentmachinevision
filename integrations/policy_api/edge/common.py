# SPDX-License-Identifier: Apache-2.0
"""Shared code of the edge part (ours): folders, frame sets, Florence-2 input, metrics, host facts.

The edge part takes the perception model of the policy API pipeline, the Florence-2-large detector of
florence.py, and runs its vision encoder through ONNX and TensorRT. Every other file of edge/ reads its folders
and frame sets from here, so one run uses the same frames for calibration and test.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import platform
import subprocess

import numpy as np

from integrations.policy_api import pins

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
# Large files (ONNX, engines, calibration tensors) stay outside the repository.
EDGE_DIR = pathlib.Path(os.environ.get("POLICY_API_EDGE_DIR") or pins.ROOT / "edge")

IMAGE_SIZE = 768                      # Florence-2 input: 768 x 768, from preprocessor_config.json of the model
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
IMAGE_TOKENS = 577                    # 24 x 24 spatial tokens + 1 temporal token, width 1024
FEATURE_DIM = 1024
CAMERA_FPS = pins.REPLAY_FPS          # 30 frames/s, both videos
PRECISIONS = ("fp32", "fp16", "int8")


def frame_rows(split: str, n: int, seed: int = 0) -> list[dict]:
    """`n` rows of frames.jsonl from one split, spread evenly over time in each source (no random pick).

    split "train" gives the calibration set, split "test" the accuracy set. The two never share a frame.
    """
    from integrations.policy_api import frames

    rows = [r for r in frames.load_rows() if r["split"] == split]
    by_src: dict[str, list[dict]] = {}
    for r in rows:
        by_src.setdefault(r["source"], []).append(r)
    total = len(rows)
    out = []
    for src, rs in sorted(by_src.items()):
        k = max(1, round(n * len(rs) / total))
        idx = np.linspace(0, len(rs) - 1, k).round().astype(int)
        out += [rs[i] for i in sorted(set(idx.tolist()))]
    return out[:n]


def load_rgb(row: dict, size: tuple[int, int] | None = None) -> np.ndarray:
    from PIL import Image

    im = Image.open(pins.FRAME_DIR / row["image"]).convert("RGB")
    if size is not None and im.size != tuple(size):
        im = im.resize(size, Image.BICUBIC)
    return np.asarray(im)


def pixel_values(rgb: np.ndarray) -> np.ndarray:
    """Florence-2 input of one RGB uint8 image: resize to 768 x 768 (bicubic), scale to 0..1, normalize, CHW.

    The same steps as the CLIPImageProcessor of the model (resample 3 = bicubic, ImageNet mean and std).
    """
    from PIL import Image

    im = Image.fromarray(rgb)
    if im.size != (IMAGE_SIZE, IMAGE_SIZE):
        im = im.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
    x = np.asarray(im, np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def batch_pixels(rows: list[dict]) -> np.ndarray:
    return np.stack([pixel_values(load_rgb(r)) for r in rows]).astype(np.float32)


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity of each token vector of a and b (shape [..., D]); flattened over all tokens."""
    a = a.reshape(-1, a.shape[-1]).astype(np.float64)
    b = b.reshape(-1, b.shape[-1]).astype(np.float64)
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    return (a * b).sum(1) / np.maximum(na * nb, 1e-30)


def box_iou(a, b) -> float:
    """IoU of two boxes [x0, y0, x1, y1]. Both None: 1 (the same answer: no box). One None: 0."""
    if a is None and b is None:
        return 1.0
    if a is None or b is None:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return float(inter / area) if area > 0 else 0.0


def percentiles(ms) -> dict:
    x = np.asarray(ms, float)
    return {"n": int(x.size), "p50_ms": float(np.percentile(x, 50)), "p95_ms": float(np.percentile(x, 95)),
            "p99_ms": float(np.percentile(x, 99)), "mean_ms": float(x.mean()), "min_ms": float(x.min())}


def frame_age_ms(batch: int, latency_ms: float, fps: float = CAMERA_FPS) -> float:
    """Age of the oldest frame of a batch when its answer is ready: the batch waits for batch - 1 more frames.

    age = (batch - 1) / fps + latency(batch). One camera: batch 1 gives the youngest answer.
    """
    return (batch - 1) * 1e3 / fps + latency_ms


def node_alias() -> str:
    """Pseudonym of this computer. The job scripts set IMV_NODE_ALIAS; a host name never goes into a results file."""
    return os.environ.get("IMV_NODE_ALIAS", "not recorded")


def host_facts() -> dict:
    info = {"node": node_alias(), "python": platform.python_version(), "cpu": "unknown",
            "cpus_for_this_process": len(os.sched_getaffinity(0)), "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "host_job_note": os.environ.get("EDGE_HOST_NOTE")}
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return info


def gpu_facts() -> dict:
    import torch

    if not torch.cuda.is_available():
        return {"gpu": None}
    p = torch.cuda.get_device_properties(0)
    out = {"gpu": p.name, "gpu_memory_gib": round(p.total_memory / 2**30, 1), "compute_capability": f"{p.major}.{p.minor}",
           "sm_count": p.multi_processor_count, "cuda_of_torch": torch.version.cuda,
           "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,clocks.max.sm,clocks.max.mem,power.limit",
                            "--format=csv,noheader", "-i", "0"], capture_output=True, text=True, timeout=20)
        drv, sm, mem, pw = [s.strip() for s in q.stdout.strip().splitlines()[0].split(",")]
        out.update(driver=drv, max_sm_clock=sm, max_mem_clock=mem, power_limit=pw)
    except Exception:  # noqa: BLE001  (no nvidia-smi: the facts above remain)
        pass
    return out


def versions() -> dict:
    out = {}
    for mod in ("torch", "transformers", "tensorrt", "onnx", "onnxruntime", "modelopt", "numpy", "PIL", "cv2", "av",
                "torchvision"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "unknown")
        except Exception:  # noqa: BLE001
            out[mod] = None
    return out


def write_json(path: pathlib.Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_default) + "\n")


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pathlib.Path):
        return str(o)
    raise TypeError(type(o))


def finite(x: float) -> float | None:
    return None if x is None or not math.isfinite(x) else float(x)
