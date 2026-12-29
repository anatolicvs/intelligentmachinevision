# SPDX-License-Identifier: Apache-2.0
"""A synthetic site with known camera poses (ours): textured ground, boxes, sky, haze and dust, by ray casting.

Each pixel casts a ray from the camera. The ray meets the ground plane z = 0 or the faces of axis-aligned
boxes; the nearest hit gives the color from a procedural texture fixed in the world, so the same point has the
same color in every frame. Rays that hit nothing show the sky (a smooth gradient: no texture). The renderer
returns the image and the depth, so every match has a true correspondence, and every frame pair has a true
relative pose.

    python -m integrations.policy_api.cv.scene preview    # writes two frames to $POLICY_API_ROOT/cv/preview
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from integrations.policy_api.cv import camera as cam

SIZE = (1280, 720)
INTR = cam.Intrinsics(1000.0, 1000.0, 640.0, 360.0)       # pinhole truth of the synthetic sequences


@dataclasses.dataclass(frozen=True)
class Box:
    lo: tuple            # (x, y, z) min corner, m
    hi: tuple            # (x, y, z) max corner, m
    tint: tuple = (1.0, 0.85, 0.35)   # RGB factor (yellow like the machines by default)


def _noise_texture(rng, size: int, beta: float = 1.6) -> np.ndarray:
    """Gray tileable texture in 0..1: white noise shaped to a 1 / k^beta spectrum, plus small stones.

    The Fourier synthesis makes the texture periodic, so tiles join without a seam.
    """
    import cv2

    k = np.fft.fftfreq(size)
    kk = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    kk[0, 0] = 1.0
    spec = np.fft.fft2(rng.normal(size=(size, size))) / kk ** beta
    spec[0, 0] = 0.0
    acc = np.real(np.fft.ifft2(spec)).astype(np.float32)
    lo, hi = np.percentile(acc, (1, 99))
    acc = np.clip((acc - lo) / max(float(hi - lo), 1e-6), 0, 1)
    for _ in range(size * size // 2500):          # stones away from the tile border keep the tile periodic
        x, y = rng.integers(6, size - 6, 2)
        cv2.circle(acc, (int(x), int(y)), int(rng.integers(1, 5)), float(rng.uniform(0.1, 0.9)), -1)
    return acc


class Texture:
    """A tiled world texture with a pyramid of blurred levels, so far surfaces do not alias."""

    def __init__(self, img: np.ndarray, meters: float, levels: int = 6):
        import cv2

        self.meters = meters
        self.n = img.shape[0]
        self.levels = [img.astype(np.float32)]
        for _ in range(levels - 1):
            self.levels.append(cv2.GaussianBlur(self.levels[-1], (0, 0), 1.0 * 2 ** (len(self.levels) - 1)))

    def sample(self, a: np.ndarray, b: np.ndarray, footprint_m: np.ndarray) -> np.ndarray:
        """Texture values at the world coordinates (a, b) in m; footprint_m is the size of one pixel there."""
        import cv2

        texel = self.meters / self.n
        u = (np.mod(a, self.meters) / texel).astype(np.float32)
        v = (np.mod(b, self.meters) / texel).astype(np.float32)
        lvl = np.clip(np.log2(np.maximum(footprint_m / texel, 1e-6)).round(), 0, len(self.levels) - 1).astype(int)
        out = np.zeros(a.shape, np.float32)
        for k in np.unique(lvl):
            m = lvl == k
            out[m] = _remap_points(self.levels[k], u[m], v[m])
        return out


def _remap_points(img: np.ndarray, u: np.ndarray, v: np.ndarray, width: int = 4096) -> np.ndarray:
    """Bilinear lookup of a wrapped image at many points; cv2.remap needs a 2-D map smaller than 32767 a side."""
    import cv2

    n = u.size
    if n == 0:
        return np.empty(0, np.float32)
    pad = (-n) % width
    uu = np.concatenate([u, np.zeros(pad, np.float32)]).reshape(-1, width)
    vv = np.concatenate([v, np.zeros(pad, np.float32)]).reshape(-1, width)
    out = cv2.remap(img, uu, vv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return out.ravel()[:n]


class Scene:
    """Ground, boxes and sky. contrast scales the texture; 1 is the default, 0.1 is a low-texture site."""

    def __init__(self, boxes=(), seed: int = 0, contrast: float = 1.0):
        rng = np.random.default_rng(seed)
        self.coarse = Texture(_noise_texture(rng, 2048), meters=64.0)
        self.fine = Texture(_noise_texture(rng, 1024), meters=4.0)
        self.box_tex = Texture(_noise_texture(rng, 1024), meters=3.0)
        self.boxes = list(boxes)
        self.contrast = contrast

    def render(self, t_wc: np.ndarray, intr: cam.Intrinsics = INTR, size=SIZE, supersample: int = 2,
               moving: dict | None = None, haze: float = 0.0, dust: float = 0.0, dust_seed: int = 0,
               noise_dn: float = 1.5, rng=None):
        """RGB uint8 image, depth (m, inf for sky) and the mask of `moving` boxes at camera pose t_wc.

        moving: {"box": Box, "offset": (dx, dy)}: one more box, shifted by offset for this frame only.
        haze: extinction per m (fog color mixes in with weight 1 - exp(-haze d)).
        dust: opacity 0..1 of a smooth screen-space dust layer that changes with dust_seed (each frame).
        """
        import cv2

        w, h = size[0] * supersample, size[1] * supersample
        s = supersample
        us, vs = np.meshgrid((np.arange(w, dtype=np.float32) + 0.5) / s - 0.5,
                             (np.arange(h, dtype=np.float32) + 0.5) / s - 0.5)
        d_c = np.stack([(us - intr.cx) / intr.fx, (vs - intr.cy) / intr.fy, np.ones_like(us)], -1)
        r = t_wc[:3, :3].astype(np.float32)
        o = t_wc[:3, 3].astype(np.float32)
        d = d_c @ r.T                                            # ray directions in the world, z of d_c = 1
        depth = np.full((h, w), np.inf, np.float32)               # camera z of the hit
        lam_best = np.full((h, w), np.inf, np.float32)
        kind = np.zeros((h, w), np.int16)                         # 0 sky, 1 ground, 2.. box index + 2
        # Ground plane z = 0.
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = np.where(d[..., 2] < -1e-6, -o[2] / d[..., 2], np.inf)
        m = lam < lam_best
        lam_best[m], kind[m] = lam[m], 1
        boxes = list(self.boxes)
        if moving is not None:
            b = moving["box"]
            dx, dy = moving["offset"]
            boxes.append(Box((b.lo[0] + dx, b.lo[1] + dy, b.lo[2]), (b.hi[0] + dx, b.hi[1] + dy, b.hi[2]), b.tint))
        for i, b in enumerate(boxes):
            lo, hi = np.asarray(b.lo, np.float32), np.asarray(b.hi, np.float32)
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = 1.0 / d
                t1, t2 = (lo - o) * inv, (hi - o) * inv
            tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
            tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
            hit = (tmax >= tmin) & (tmin > 1e-3) & (tmin < lam_best)
            lam_best[hit], kind[hit] = tmin[hit], i + 2
        with np.errstate(invalid="ignore"):
            p = o + lam_best[..., None] * d                       # hit points (inf for sky)
        depth = np.where(np.isfinite(lam_best), lam_best, np.inf)  # d_c has z = 1, so lambda is the camera depth
        foot = depth / intr.fx / s                                # size of one sub-pixel at the hit, m
        rgb = np.zeros((h, w, 3), np.float32)
        g = kind == 1
        if g.any():
            tex = 0.55 * self.coarse.sample(p[g][:, 0], p[g][:, 1], foot[g] * 4) + \
                0.45 * self.fine.sample(p[g][:, 0], p[g][:, 1], foot[g] * 4)
            val = 0.5 + self.contrast * (tex - 0.5)
            rgb[g] = val[:, None] * np.array([190, 160, 125], np.float32)
        sun = np.array([0.4, -0.3, 0.87], np.float32)
        for i, b in enumerate(boxes):
            m = kind == i + 2
            if not m.any():
                continue
            q = p[m]
            lo, hi = np.asarray(b.lo, np.float32), np.asarray(b.hi, np.float32)
            # Face of each hit: the axis where the point lies on the box boundary.
            dist = np.minimum(np.abs(q - lo), np.abs(q - hi))
            ax = np.argmin(dist, axis=1)
            a1 = np.where(ax == 0, q[:, 1], q[:, 0])
            a2 = np.where(ax == 2, q[:, 1], q[:, 2])
            tex = self.box_tex.sample(a1 + 7.0 * i, a2, foot[m] * 4)
            normal = np.zeros_like(q)
            normal[np.arange(len(q)), ax] = np.where(np.abs(q - lo)[np.arange(len(q)), ax] < np.abs(q - hi)[np.arange(len(q)), ax], -1.0, 1.0)
            shade = 0.55 + 0.45 * np.clip(normal @ sun, 0, 1)
            val = 0.5 + self.contrast * (tex - 0.5)
            rgb[m] = (shade * val)[:, None] * 230 * np.asarray(b.tint, np.float32)
        sky = kind == 0
        if sky.any():
            elev = np.clip(d[..., 2][sky] / np.linalg.norm(d[sky], axis=1), -1, 1)
            rgb[sky] = (np.array([200, 215, 235], np.float32) + (elev[:, None] * np.array([-60, -40, 0], np.float32)))
        if haze > 0:
            a = 1.0 - np.exp(-haze * np.where(np.isfinite(depth), depth, 1e4))
            rgb = rgb * (1 - a[..., None]) + a[..., None] * np.array([215, 205, 190], np.float32)
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        depth_out = cv2.resize(np.where(np.isfinite(depth), depth, 1e6).astype(np.float32), size,
                               interpolation=cv2.INTER_NEAREST)
        mask = cv2.resize((kind == len(boxes) + 1).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) \
            if moving is not None else np.zeros(size[::-1], np.uint8)
        if dust > 0:
            drng = np.random.default_rng(dust_seed)
            layer = cv2.resize(drng.random((9, 16)).astype(np.float32), size, interpolation=cv2.INTER_CUBIC)
            layer += 0.5 * cv2.resize(drng.random((36, 64)).astype(np.float32), size, interpolation=cv2.INTER_CUBIC)
            layer = np.clip((layer - layer.min()) / (np.ptp(layer) + 1e-6), 0, 1) * dust
            rgb = rgb * (1 - layer[..., None]) + layer[..., None] * np.array([205, 190, 170], np.float32)
        if noise_dn > 0:
            rgb = rgb + (rng or np.random.default_rng(0)).normal(0, noise_dn, rgb.shape).astype(np.float32)
        return np.clip(rgb, 0, 255).astype(np.uint8), depth_out, mask


def default_boxes() -> list[Box]:
    """Static boxes like piles of material and containers, 8 to 30 m ahead of the start pose."""
    return [Box((10.0, -6.0, 0.0), (14.0, -2.0, 2.5), (0.95, 0.8, 0.6)),
            Box((16.0, 3.0, 0.0), (19.0, 9.0, 3.5), (0.8, 0.8, 0.85)),
            Box((24.0, -10.0, 0.0), (30.0, -4.0, 5.0), (0.9, 0.75, 0.55)),
            Box((28.0, 4.0, 0.0), (31.0, 7.0, 2.0), (0.7, 0.75, 0.7))]


def trajectory(n: int, speed: float = 1.5, yaw_rate_deg: float = 6.0, fps: float = 30.0, height: float = 1.5,
               pitch_deg: float = 5.0, pan_only: bool = False) -> list[np.ndarray]:
    """Camera poses T_WC of a machine that drives forward and turns (or of a camera that only pans)."""
    poses, x, y, yaw = [], 0.0, 0.0, 0.0
    for _ in range(n):
        t_wm = cam.machine_pose(x, y, yaw)
        poses.append(t_wm @ cam.camera_mount(height, math.radians(pitch_deg)))
        yaw += math.radians(yaw_rate_deg) / fps
        if not pan_only:
            x += speed / fps * math.cos(yaw)
            y += speed / fps * math.sin(yaw)
    return poses


def relative_pose(t_wc1: np.ndarray, t_wc2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(R, t) with p_C2 = R p_C1 + t: the convention of cv2.recoverPose for the pair (image 1, image 2)."""
    t21 = cam.se3_inv(t_wc2) @ t_wc1
    return t21[:3, :3], t21[:3, 3]


def main() -> None:
    import argparse

    import cv2

    from integrations.policy_api.cv import common

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("preview",))
    args = ap.parse_args()
    out = common.DATA / "preview"
    out.mkdir(parents=True, exist_ok=True)
    sc = Scene(default_boxes())
    poses = trajectory(31)
    mov = {"box": Box((12.0, 2.0, 0.0), (17.0, 4.5, 3.0)), "offset": (0.0, 0.0)}
    for k in (0, 30):
        img, depth, mask = sc.render(poses[k], moving={**mov, "offset": (0.0, -0.1 * k)}, haze=0.0)
        cv2.imwrite(str(out / f"frame_{k:02d}.png"), img[..., ::-1])
    print(f"[scene] wrote {out}")


if __name__ == "__main__":
    main()
