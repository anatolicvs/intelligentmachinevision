"""Splat data of the perception experiment (README section 5), in the format of the perception lesson.

Format (integrations/drone_mujoco/perception/keypoint_data.py): images (N, 192, 256, 3) uint8, corners (N, 4, 2)
in OpenCV pixels (outer frame corners TL, TR, BR, BL of perception/scenes.py), R, t (the gate in the OpenCV
camera, the pose that PnP estimates), K, distance, angle, gate, hue.

  bank     drone views of a splat scene without a gate: the sky-replacement provider providers.SplatBank
  hybrid   one gate, composited by depth into the splat scene (foreground.py); floor and sky come from the splat
  holes    share of pixels without splat (alpha < 0.5) for level views and for the views of the data (JSON)

Views: a camera near a capture camera of the split, at the pitch of that camera +-10 deg, roll +-25 deg
(background.sample_views). A view where more than 10 % of the pixels have splat alpha < 0.5 is dropped: there the
capture saw nothing, and gsplat leaves black. Level views would show such holes (garden: 31 % of the pixels,
results/splat_holes_v100.json).
Hybrid sampling: one such view; one gate
at a log-uniform distance of 1.2 to 5 m that faces the camera within +-60 deg and lies in free space of the scene
(foreground.sample_gate). The gate hue is drawn as in the perception data (train hues skip the cyan band),
by a hue rotation of the gate pixels. The sensor model of the perception data (blur, gamma, noise) follows.

Usage (repository root, mujofil venv):
  python -m integrations.drone_mujoco.splat.perception_data bank --run RUN/garden_30k --scene DATA/m360/garden \
      --split train --n 4000 --out OUT/bank_garden.npy
  python -m integrations.drone_mujoco.splat.perception_data hybrid --run RUN/garden_30k --scene DATA/m360/garden \
      --split train --n 16000 --seed 1 --out OUT/hybrid_garden_train.npz
"""

from __future__ import annotations

import argparse
import colorsys
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from integrations.drone_mujoco.scene.course import GATE_NAMES
from integrations.drone_mujoco.splat import cameras as camlib
from integrations.drone_mujoco.splat.background import SplatScene
from integrations.drone_mujoco.splat.foreground import Foreground, composite, sample_gate

WIDTH, HEIGHT, FOVY = 256, 192, 90.0
PITCH_REL_DEG = (-10.0, 10.0)  # around the pitch of the capture camera
MAX_HOLE = 0.10  # largest share of pixels with splat alpha < 0.5 in a kept view
HELD_OUT_HUE = (150.0, 210.0)  # as perception/keypoint_data.py
GATE_HUE = {"red_gate": 0.0, "green_gate": 120.0, "blue_gate": 240.0}
_D, _W, _H = 0.05, 0.65, 0.70  # perception/scenes.py GATE_CORNERS_LOCAL: face x = +0.05, y +-0.65, z +-0.70
CORNERS_LOCAL = np.array([[_D, -_W, _H], [_D, _W, _H], [_D, _W, -_H], [_D, -_W, -_H]])


def train_hue(rng) -> float:
    lo, hi = HELD_OUT_HUE
    h = rng.uniform(0, 360 - (hi - lo))
    return float(h if h < lo else h + (hi - lo))


def sensor(rng, rgb: np.ndarray) -> np.ndarray:
    """The sensor model of perception/keypoint_data.py GateSampler.render (sensor=True)."""
    img = rgb.astype(np.float32)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.0))
    img = 255.0 * (np.clip(img, 0, 255) / 255.0) ** rng.uniform(0.8, 1.25)
    img += rng.normal(0, rng.uniform(0, 5), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def set_hue(rgb: np.ndarray, mask: np.ndarray, hue_deg: float) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV_FULL)
    hsv[..., 0][mask] = np.uint8(round(hue_deg / 360.0 * 255.0) % 256)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB_FULL)


def yaw_R(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def views(sp: SplatScene, rng: np.random.Generator, n: int, split: str):
    """Camera poses of the data: near a capture camera, pitch of that camera +-10 deg, roll +-25 deg."""
    return sp.sample_views(n, rng, split=split, roll_deg=25.0, pitch_deg=PITCH_REL_DEG, follow_capture_pitch=True)


def hole_fraction(alpha: torch.Tensor) -> np.ndarray:
    """Share of the pixels of each view where the splat is thin (alpha < 0.5): there the capture saw nothing."""
    a = alpha.squeeze(-1) if alpha.dim() == 4 else alpha
    return (a < 0.5).float().mean((1, 2)).cpu().numpy()


def bank(sp: SplatScene, split: str, n: int, seed: int, batch: int = 256) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Kg = camlib.K_gsplat(FOVY, WIDTH, HEIGHT)
    out, kept, tried, passed = [], 0, 0, 0
    while kept < n:
        pos, mats, _ = views(sp, rng, batch, split)
        rgb, _, alp = sp.render(camlib.viewmat_from_mj(pos, mats), Kg, WIDTH, HEIGHT)
        good = np.flatnonzero(hole_fraction(alp) <= MAX_HOLE)
        tried += batch
        passed += len(good)
        good = good[: n - kept]
        kept += len(good)
        out.append((rgb[good] * 255).round().to(torch.uint8).cpu().numpy())
    print(f"[bank] {sp.name} {split}: {n} images, {passed / tried:.2f} of the views pass the hole limit", flush=True)
    return np.concatenate(out)


def hybrid(sp: SplatScene, split: str, n: int, seed: int, batch: int = 256, hue: str = "train") -> dict:
    rng = np.random.default_rng(seed)
    Kg = camlib.K_gsplat(FOVY, WIDTH, HEIGHT)
    Kc = camlib.K_opencv(FOVY, WIDTH, HEIGHT)
    fg = Foreground(batch, WIDTH, HEIGHT)
    keys = ("images", "corners", "R", "t", "hue", "light", "distance", "angle", "gate", "fg_frac", "view")
    out = {k: [] for k in keys}
    tries = placed = seen = 0
    t0 = time.time()
    while len(out["images"]) < n:
        pos, mats, idx = views(sp, rng, batch, split)
        V = camlib.viewmat_from_mj(pos, mats)
        brgb, bdep, balp = sp.render(V, Kg, WIDTH, HEIGHT)
        holes = hole_fraction(balp)
        seen += batch
        free = torch.where(balp < 0.5, torch.full_like(bdep, float("inf")), bdep).cpu().numpy()
        gp = np.tile(np.array([0.0, 0.0, -50.0]), (batch, 3, 1))
        gp[:, 1, 2], gp[:, 2, 2] = -60.0, -70.0
        gy = np.zeros((batch, 3))
        ok, target = np.zeros(batch, bool), np.zeros(batch, int)
        for i in range(batch):
            if holes[i] > MAX_HOLE:
                continue
            tries += 1
            r = sample_gate(rng, pos[i], mats[i], Kc, WIDTH, HEIGHT, bg_depth=free[i])
            if r is None:
                continue
            k = int(rng.integers(3))
            gp[i, k], gy[i, k] = r
            ok[i], target[i] = True, k
        placed += int(ok.sum())
        fg.set_poses(pos, mats, gp, gy)
        frgb, fdep = fg.render()
        img, mask = composite(frgb, fdep, brgb, bdep, balp)
        img = (img * 255).round().to(torch.uint8).cpu().numpy()
        mask = mask.cpu().numpy()
        for i in np.flatnonzero(ok):
            if len(out["images"]) >= n:
                break
            k = target[i]
            h = train_hue(rng) if hue == "train" else GATE_HUE[GATE_NAMES[k]]
            im = set_hue(img[i], mask[i], h) if hue == "train" else img[i]
            R_wg, p_wg = yaw_R(gy[i, k]), gp[i, k]
            R_gc = V[i, :3, :3] @ R_wg
            t_gc = V[i, :3, :3] @ p_wg + V[i, :3, 3]
            uv, _ = camlib.project(Kc, V[i], CORNERS_LOCAL @ R_wg.T + p_wg)
            out["images"].append(sensor(rng, im))
            out["corners"].append(uv.astype(np.float32))
            out["R"].append(R_gc)
            out["t"].append(t_gc)
            out["hue"].append(h)
            out["light"].append(1.0)
            out["distance"].append(float(np.linalg.norm(t_gc)))
            out["angle"].append(float(np.degrees(np.arccos(np.clip(-R_gc[:, 0] @ (t_gc / np.linalg.norm(t_gc)),
                                                                   -1, 1)))))
            out["gate"].append(k)
            out["fg_frac"].append(float(mask[i].mean()))
            out["view"].append(int(idx[i]))
    data = {k: np.array(v) for k, v in out.items()}
    data["K"] = Kc
    data["placement_rate"] = np.array(placed / max(tries, 1))
    data["hole_pass_rate"] = np.array(tries / max(seen, 1))
    print(f"[hybrid] {sp.name} {split}: {n} samples, hole pass rate {tries / max(seen, 1):.2f}, "
          f"placement rate {placed / max(tries, 1):.2f}, "
          f"{time.time() - t0:.0f} s", flush=True)
    return data


def holes(sp: SplatScene, n: int, seed: int) -> dict:
    """Hole share of level views (pitch -12..6 deg) against the views of the data (capture pitch +-10 deg)."""
    Kg = camlib.K_gsplat(FOVY, WIDTH, HEIGHT)
    out = {"scene": sp.name, "views": n, "seed": seed, "n_gaussians": int(len(sp.means)), "max_hole": MAX_HOLE,
           "capture_pitch_deg_p10_p50_p90": np.degrees(np.percentile(sp.capture_pitch, [10, 50, 90])).round(1).tolist()}
    for name, follow in (("level", False), ("capture_pitch", True)):
        rng = np.random.default_rng(seed)
        if follow:
            pos, mats, _ = views(sp, rng, n, "all")
        else:
            pos, mats, _ = sp.sample_views(n, rng, split="all", roll_deg=25.0)
        h = hole_fraction(sp.render(camlib.viewmat_from_mj(pos, mats), Kg, WIDTH, HEIGHT)[2])
        out[name] = {"mean_hole": float(h.mean()), "views_le_5pct": float((h <= 0.05).mean()),
                     "views_le_max_hole": float((h <= MAX_HOLE).mean())}
    print(json.dumps(out), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["bank", "hybrid", "holes"])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--split", choices=["train", "test", "all"], default="train")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hue", choices=["train", "course"], default="train")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sp = SplatScene(a.run, a.scene)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.what == "holes":
        a.out.write_text(json.dumps(holes(sp, a.n, a.seed), indent=1))
        return
    if a.what == "bank":
        np.save(a.out, bank(sp, a.split, a.n, a.seed))
    else:
        tmp = a.out.with_name(a.out.stem + ".tmp.npz")
        np.savez(tmp, **hybrid(sp, a.split, a.n, a.seed, hue=a.hue))
        tmp.rename(a.out)
    sp.save_alignment(a.out.with_name(a.out.stem + "_alignment.json"))


if __name__ == "__main__":
    main()
