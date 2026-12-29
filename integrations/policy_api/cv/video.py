# SPDX-License-Identifier: Apache-2.0
"""The loader video for the vision experiments (ours): frame cache, shots, machine mask, texture, frame pairs.

The video has no license, so no frame and no figure of a frame goes into the repository. The cache is a raw
uint8 array under $POLICY_API_ROOT/cv, filled once from the SHA-256-checked file of ../fetch.py.
"""

from __future__ import annotations

import json
import time

import numpy as np

from integrations.policy_api import frames as fr
from integrations.policy_api import pins
from integrations.policy_api import sources
from integrations.policy_api.cv import common

NAME = "loader"
SHAPE = (720, 1280, 3)


def _source():
    return next(s for s in sources.default_sources() if s.name == NAME)


def frame_cache() -> np.ndarray:
    """All frames of the loader video as a read-only memory map (n, 720, 1280, 3), RGB."""
    path = common.DATA / f"{NAME}_frames.u8"
    meta = common.DATA / f"{NAME}_frames.json"
    if not meta.exists():
        common.DATA.mkdir(parents=True, exist_ok=True)
        n = 0
        with open(path, "wb") as f:
            for _, _, rgb in _source().frames():
                assert rgb.shape == SHAPE, rgb.shape
                f.write(np.ascontiguousarray(rgb).tobytes())
                n += 1
        meta.write_text(json.dumps({"frames": n, "shape": list(SHAPE), "sha256": pins.VIDEOS[NAME]["sha256"]}))
    n = json.loads(meta.read_text())["frames"]
    return np.memmap(path, np.uint8, "r", shape=(n, *SHAPE))


def cuts_and_shots(frames: np.ndarray) -> tuple[list[int], list[int]]:
    """Shot cuts with ../frames.py (detect_cuts on 320 x 180 frames) and the shot number of every frame."""
    import cv2

    small = [cv2.resize(np.asarray(frames[i]), (320, 180), interpolation=cv2.INTER_AREA) for i in range(len(frames))]
    diffs = [0.0] + [fr.frame_difference(small[i - 1], small[i]) for i in range(1, len(small))]
    cuts = fr.detect_cuts(diffs)
    return cuts, fr.shot_ids(len(frames), cuts)


def yellow_mask(rgb: np.ndarray, dilate_px: int = 15) -> np.ndarray:
    """True on the yellow paint of the machines (hue 15..35 of 180, saturation > 110, value > 90), dilated.

    Both machines are yellow. The mask also takes dry plants on the hill and, in shot 1, patches of the ground.
    """
    import cv2

    hsv = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 0] >= 15) & (hsv[..., 0] <= 35) & (hsv[..., 1] > 110) & (hsv[..., 2] > 90)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    if dilate_px > 0:
        m = cv2.dilate(m, np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8))
    return m.astype(bool)


def texture_energy(rgb: np.ndarray) -> float:
    """Mean gradient magnitude of the gray image (Sobel 3 x 3, 8 times the gray levels per pixel): low in dust and sky."""
    import cv2

    g = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(np.mean(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))))


def pair_plan(shots: list[int], cuts: list[int], gaps=(1, 3, 10, 30), step: int = 30) -> list[dict]:
    """Pairs (a, a + gap) inside one shot, starts every `step` frames, plus pairs across each cut."""
    out = []
    n = len(shots)
    for a in range(0, n, step):
        for g in gaps:
            b = a + g
            if b < n and shots[a] == shots[b]:
                out.append({"a": a, "b": b, "gap": g, "shot": shots[a], "kind": "within"})
    for c in cuts:
        for g in (1, 3, 10):
            if c - g >= 0:
                out.append({"a": c - g, "b": c, "gap": g, "shot": shots[c - g], "kind": "across_cut"})
    return out


def shot_focal(shot: int) -> float:
    """Focal length (px) of a shot from results/focal_video.json, else the median of all shots, else the prototype's w / 2."""
    p = common.RESULTS / "focal_video.json"
    if p.exists():
        d = json.loads(p.read_text())
        s = d["shots"].get(str(shot))
        if s and s.get("f_median") is not None:
            return float(s["f_median"])
        if d.get("f_all_median") is not None:
            return float(d["f_all_median"])
    return SHAPE[1] / 2.0


def _eval(args) -> dict:
    import cv2

    from integrations.policy_api.cv import matching

    cv2.setNumThreads(1)
    p, method, masked = args
    frames = frame_cache()
    a, b = np.asarray(frames[p["a"]]), np.asarray(frames[p["b"]])
    ya, yb = yellow_mask(a), yellow_mask(b)
    f = shot_focal(p["shot"])
    K = np.array([[f, 0, SHAPE[1] / 2], [0, f, SHAPE[0] / 2], [0, 0, 1.0]])
    m = matching.match_pair(a, b, method, 0.8, ~ya if masked else None, ~yb if masked else None)
    g = matching.two_view(m["pts1"], m["pts2"], K, ransac_px=1.0)
    row = {**p, "method": method, "masked": masked, "n_kp": (m["n_kp1"] + m["n_kp2"]) / 2,
           "n_matches": g["n_matches"], "h_inliers": g["h_inliers"], "e_inliers": g["e_inliers"],
           "h_inlier_ratio": g.get("h_inlier_ratio"), "e_inlier_ratio": g.get("e_inlier_ratio"),
           "t_detect_s": m["t_detect_s"], "t_match_s": m["t_match_s"],
           "t_ransac_s": g.get("t_ransac_h_s", 0.0) + g.get("t_ransac_e_s", 0.0),
           "texture_a": texture_energy(a), "yellow_frac_a": float(ya.mean()), "f_px": f}
    row["t_total_s"] = row["t_detect_s"] + row["t_match_s"] + row["t_ransac_s"]
    if g["R"] is not None:
        row["rot_deg_est"] = cam_rot(g["R"])
    if g["n_matches"]:
        u = np.clip(m["pts1"][:, 0].astype(int), 0, SHAPE[1] - 1)
        v = np.clip(m["pts1"][:, 1].astype(int), 0, SHAPE[0] - 1)
        on = ya[v, u]
        row["matches_on_yellow"] = float(on.mean())
        if "h_mask" in g and g["h_mask"].any():
            row["h_inliers_on_yellow"] = float(on[g["h_mask"]].mean())
        if "e_mask" in g and g["e_mask"].any():
            row["e_inliers_on_yellow"] = float(on[g["e_mask"]].mean())
    return row


def cam_rot(r) -> float:
    from integrations.policy_api.cv import camera

    return camera.rotation_angle_deg(r)


def run(methods, workers: int = 8, masks=(False, True), step: int = 30) -> dict:
    t0 = time.time()
    frames = frame_cache()
    cuts, shots = cuts_and_shots(frames)
    plan = pair_plan(shots, cuts, step=step)
    jobs = [(p, m, k) for m in methods for k in masks for p in plan]
    learned = any(m in ("disk_lightglue", "loftr") for m in methods)
    rows = common.pool_map(_eval, jobs, 1 if learned else workers)
    from integrations.policy_api.cv import matching

    cells = []
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["method"], r["masked"], r["kind"], r["gap"]), []).append(r)
    keys = ("n_kp", "n_matches", "h_inlier_ratio", "e_inlier_ratio", "h_inliers", "e_inliers", "t_total_s",
            "t_detect_s", "t_match_s", "matches_on_yellow", "h_inliers_on_yellow", "e_inliers_on_yellow",
            "rot_deg_est")
    for (meth, masked, kind, gap), v in sorted(groups.items()):
        cells.append({"method": meth, "masked": masked, "kind": kind, "gap": gap,
                      **{k: common.quantiles([r[k] for r in v if r.get(k) is not None]) for k in keys},
                      "pairs": len(v)})
    return {"video": NAME, "cuts": cuts, "frames": len(frames), "pairs_planned": len(plan), "step": step,
            "ransac_px": 1.0, "ratio": 0.8, "cells": cells, "rows": rows, "seconds": round(time.time() - t0, 1),
            **matching._device_info(methods), **common.provenance()}
