# SPDX-License-Identifier: Apache-2.0
"""Learned matchers through kornia (ours): DISK features with LightGlue, and the detector-free LoFTR.

    python -m integrations.policy_api.cv.learned --download   # weights into $TORCH_HOME (cv/install_env.sh --weights)

Weights (downloaded at run time, never in the repository):
    DISK "depth" (Tyszkiewicz et al. 2020), LightGlue for DISK (Lindenberger et al. 2023), LoFTR "outdoor"
    (Sun et al. 2021). kornia lists their URLs in kornia/feature/{disk/disk.py, lightglue.py, loftr/loftr.py}.
"""

from __future__ import annotations

import time

import numpy as np

_MODELS: dict = {}


def device():
    """CUDA (compute capability >= 8.0) when present, unless CV_DEVICE is set (for example CV_DEVICE=cpu)."""
    import os

    import torch

    env = os.environ.get("CV_DEVICE")
    if env:
        return torch.device(env)
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return torch.device("cuda")
    return torch.device("cpu")


def _sync():
    import torch

    if device().type == "cuda":
        torch.cuda.synchronize()


def _tensor(rgb: np.ndarray, gray: bool = False):
    import torch

    t = torch.from_numpy(np.array(rgb, copy=True)).to(device()).permute(2, 0, 1).float()[None] / 255.0
    if gray:
        t = (0.299 * t[:, 0:1] + 0.587 * t[:, 1:2] + 0.114 * t[:, 2:3])
    return t


def disk_lightglue(rgb1: np.ndarray, rgb2: np.ndarray, max_kp: int = 4000, mask1=None, mask2=None) -> dict:
    """DISK keypoints on both images, LightGlue matches. Points in pixels of the input images."""
    import kornia.feature as KF
    import torch

    if "disk" not in _MODELS:
        _MODELS["disk"] = KF.DISK.from_pretrained("depth").to(device()).eval()
        _MODELS["lg"] = KF.LightGlueMatcher("disk").to(device()).eval()
    disk, lg = _MODELS["disk"], _MODELS["lg"]
    h, w = rgb1.shape[:2]
    _sync()
    t0 = time.perf_counter()
    with torch.inference_mode():
        feats = disk(torch.cat([_tensor(rgb1), _tensor(rgb2)]), n=max_kp, pad_if_not_divisible=True)
        kps, descs = [], []
        for f, m in zip(feats, (mask1, mask2)):
            kp, de = f.keypoints, f.descriptors
            if m is not None:
                keep = torch.from_numpy(np.asarray(m, bool)).to(kp.device)[kp[:, 1].long().clamp(0, h - 1),
                                                                            kp[:, 0].long().clamp(0, w - 1)]
                kp, de = kp[keep], de[keep]
            kps.append(kp)
            descs.append(de)
        _sync()
        t1 = time.perf_counter()
        if len(kps[0]) == 0 or len(kps[1]) == 0:
            t2 = time.perf_counter()
            return {"pts1": np.zeros((0, 2), np.float64), "pts2": np.zeros((0, 2), np.float64),
                    "n_kp1": len(kps[0]), "n_kp2": len(kps[1]), "t_detect_s": t1 - t0, "t_match_s": t2 - t1}
        lafs = [KF.laf_from_center_scale_ori(k[None], torch.ones(1, len(k), 1, 1, device=k.device)) for k in kps]
        _, idx = lg(descs[0], descs[1], lafs[0], lafs[1], hw1=(h, w), hw2=(h, w))
        _sync()
        t2 = time.perf_counter()
    idx = idx.cpu().numpy()
    k1, k2 = kps[0].cpu().numpy(), kps[1].cpu().numpy()
    if len(idx) == 0:
        return {"pts1": np.zeros((0, 2), np.float64), "pts2": np.zeros((0, 2), np.float64),
                "n_kp1": len(k1), "n_kp2": len(k2), "t_detect_s": t1 - t0, "t_match_s": t2 - t1}
    return {"pts1": k1[idx[:, 0]].astype(np.float64), "pts2": k2[idx[:, 1]].astype(np.float64),
            "n_kp1": len(k1), "n_kp2": len(k2), "t_detect_s": t1 - t0, "t_match_s": t2 - t1}


def loftr(rgb1: np.ndarray, rgb2: np.ndarray, width: int = 640, mask1=None, mask2=None, conf: float = 0.5) -> dict:
    """LoFTR on gray images resized to `width` (a multiple of 8 a side); points scaled back to the input pixels."""
    import cv2
    import kornia.feature as KF
    import torch

    if "loftr" not in _MODELS:
        _MODELS["loftr"] = KF.LoFTR(pretrained="outdoor").to(device()).eval()
    h, w = rgb1.shape[:2]
    ws = width
    hs = int(round(h * width / w / 8.0)) * 8
    a = cv2.resize(rgb1, (ws, hs), interpolation=cv2.INTER_AREA)
    b = cv2.resize(rgb2, (ws, hs), interpolation=cv2.INTER_AREA)
    _sync()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = _MODELS["loftr"]({"image0": _tensor(a, True), "image1": _tensor(b, True)})
    _sync()
    t1 = time.perf_counter()
    keep = out["confidence"].cpu().numpy() > conf
    sx, sy = w / ws, h / hs
    p1 = (out["keypoints0"].cpu().numpy()[keep] + 0.5) * [sx, sy] - 0.5
    p2 = (out["keypoints1"].cpu().numpy()[keep] + 0.5) * [sx, sy] - 0.5
    if mask1 is not None and len(p1):
        ok = np.asarray(mask1, bool)[np.clip(p1[:, 1].astype(int), 0, h - 1), np.clip(p1[:, 0].astype(int), 0, w - 1)]
        p1, p2 = p1[ok], p2[ok]
    if mask2 is not None and len(p2):
        ok = np.asarray(mask2, bool)[np.clip(p2[:, 1].astype(int), 0, h - 1), np.clip(p2[:, 0].astype(int), 0, w - 1)]
        p1, p2 = p1[ok], p2[ok]
    return {"pts1": p1.astype(np.float64), "pts2": p2.astype(np.float64), "n_kp1": len(p1), "n_kp2": len(p2),
            "t_detect_s": 0.0, "t_match_s": t1 - t0, "input_size": [ws, hs]}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    if args.download:
        rng = np.random.default_rng(0)
        img = (rng.random((240, 320, 3)) * 255).astype(np.uint8)
        print("[learned] disk+lightglue matches on noise:", len(disk_lightglue(img, img, 500)["pts1"]))
        print("[learned] loftr matches on noise:", len(loftr(img, img, 320)["pts1"]))


if __name__ == "__main__":
    main()
