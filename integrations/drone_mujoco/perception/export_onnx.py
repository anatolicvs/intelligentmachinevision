"""Part 7: export of the keypoint network to ONNX, with a parity check against PyTorch.

    python -m integrations.drone_mujoco.perception.export_onnx --checkpoint FILE.pt --data DIR --out DIR

Writes, for the later edge (TensorRT) and ROS 2 stages:
  gate_keypoints_b1.onnx      fixed batch 1, opset 17
  gate_keypoints_dyn.onnx     dynamic batch, opset 17
  gate_keypoints.json         names, shapes, dtypes, normalization, camera K, corner order, parity numbers
The input is the normalized image; the JSON says how to normalize. The output is the 4 corners in pixels of
the 256 x 192 input and a score per corner (the peak of the softmax heatmap).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from integrations.drone_mujoco.perception import keypoint_data as kd
from integrations.drone_mujoco.perception import scenes
from integrations.drone_mujoco.perception.keypoint_net import IMAGENET_MEAN, IMAGENET_STD, KeypointNet, normalize

OPSET = 17


def load(checkpoint: Path) -> tuple[KeypointNet, dict]:
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = KeypointNet(pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["config"]


def export(model: KeypointNet, path: Path, dynamic: bool) -> None:
    x = torch.zeros(1, 3, kd.HEIGHT, kd.WIDTH)
    kw = {}
    if dynamic:
        kw["dynamic_axes"] = {"image": {0: "batch"}, "corners": {0: "batch"}, "score": {0: "batch"}}
    torch.onnx.export(model, (x,), str(path), input_names=["image"], output_names=["corners", "score"],
                      opset_version=OPSET, dynamo=False, do_constant_folding=True, **kw)
    onnx.checker.check_model(onnx.load(str(path)))


def parity(model: KeypointNet, path: Path, images_u8: np.ndarray, batch_sizes) -> dict:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = {}
    for b in batch_sizes:
        x = normalize(torch.from_numpy(images_u8[:b])).contiguous()
        with torch.no_grad():
            c_t, s_t = model(x)
        c_o, s_o = sess.run(None, {"image": x.numpy()})
        out[str(b)] = {"corners_max_abs_px": float(np.abs(c_o - c_t.numpy()).max()),
                       "score_max_abs": float(np.abs(s_o - s_t.numpy()).max())}
    t0 = time.perf_counter()
    x1 = normalize(torch.from_numpy(images_u8[:1])).numpy()
    for _ in range(50):
        sess.run(None, {"image": x1})
    out["ort_cpu_ms_batch1"] = (time.perf_counter() - t0) / 50 * 1000
    return out


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def latency(path: Path, images_u8: np.ndarray, threads: int, runs: int = 100) -> dict:
    """Median and 90th percentile time of one batch-1 call on the CPU, after 10 warm-up calls."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    x1 = normalize(torch.from_numpy(images_u8[:1])).numpy()
    for _ in range(10):
        sess.run(None, {"image": x1})
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"image": x1})
        t.append((time.perf_counter() - t0) * 1000)
    return {"threads": threads, "median_ms": float(np.median(t)), "p90_ms": float(np.percentile(t, 90))}


def accuracy(path: Path, data: Path, splits=("test_iid", "course")) -> dict:
    """The ONNX file itself on the test splits: mean corner error and pose success (ONNX Runtime, CPU)."""
    from integrations.drone_mujoco.perception import train_keypoints as tk

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = {}
    for s in splits:
        d = np.load(sorted(data.glob(f"{s}_[0-9]*_procedural.npz"))[0])
        pred = np.concatenate([sess.run(None, {"image": normalize(torch.from_numpy(d["images"][i:i + 64])).numpy()})[0]
                               for i in range(0, len(d["images"]), 64)])
        e = tk.corner_errors(pred, d["corners"])
        pose = tk.pnp_errors(pred, d["K"], d["R"], d["t"])
        out[s] = {"images": int(len(e)), "corner_err_px_mean": float(e.mean()), "pose_ok_rate": pose["pose_ok_rate"],
                  "pose_ok_ci95": pose["pose_ok_ci95"]}
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True, help="folder of the test split .npz files")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model, cfg = load(args.checkpoint)
    test = np.load(sorted(args.data.glob("test_iid_*.npz"))[0])
    images = test["images"][:64]
    p1 = args.out / "gate_keypoints_b1.onnx"
    pd = args.out / "gate_keypoints_dyn.onnx"
    export(model, p1, dynamic=False)
    export(model, pd, dynamic=True)
    par = {"b1": parity(model, p1, images, [1]), "dynamic": parity(model, pd, images, [1, 7, 32, 64])}
    lat = {"cpu": cpu_model(), "logical_cpus": os.cpu_count(),
           "batch1": [latency(p1, images, t) for t in (1, 4)]}
    acc = accuracy(pd, args.data)
    meta = {
        "model": "gate-corner keypoint network (ResNet-18 trunk, 3 deconvolutions, soft-argmax)",
        "training_config": cfg,
        "opset": OPSET,
        "files": {p1.name: {"batch": 1, "sha256": sha256(p1)}, pd.name: {"batch": "dynamic", "sha256": sha256(pd)}},
        "inputs": [{"name": "image", "dtype": "float32", "shape": ["batch", 3, kd.HEIGHT, kd.WIDTH],
                    "layout": "NCHW, RGB"}],
        "outputs": [
            {"name": "corners", "dtype": "float32", "shape": ["batch", 4, 2],
             "meaning": "pixel (u, v) of the 4 outer gate-face corners in the input image; pixel centres at integers"},
            {"name": "score", "dtype": "float32", "shape": ["batch", 4], "meaning": "peak of each softmax heatmap"},
        ],
        "normalization": {"steps": ["uint8 RGB HWC", "to float, divide by 255", "subtract mean, divide by std",
                                    "transpose to CHW"], "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "corner_order": list(scenes.CORNER_NAMES),
        "corner_points_gate_frame_m": scenes.GATE_CORNERS_LOCAL.tolist(),
        "camera_K_for_input": test["K"].tolist(),
        "camera": "front camera of the X2, fovy 90 deg, rendered at 256 x 192",
        "parity_onnxruntime_cpu_vs_torch_cpu": par,
        "latency_onnxruntime_cpu": lat,
        "accuracy_onnxruntime_cpu": acc,
        "weights_terms": ("ImageNet-pretrained trunk (torchvision ResNet18_Weights.IMAGENET1K_V1): non-commercial "
                          "research and education only" if cfg.get("pretrained") else
                          "trained from random weights on rendered data only"),
        "onnx": onnx.__version__, "onnxruntime": ort.__version__, "torch": torch.__version__,
    }
    (args.out / "gate_keypoints.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({"parity": par, "latency": lat, "accuracy": acc}, indent=1))


if __name__ == "__main__":
    main()
