"""What a wrong assembly pose does to a scene, and what render-and-compare can see of it.

Own NumPy code for perception/recosplat/README.md, sections "Assembly poses" and "Render and compare".

1. Assembly. The network predicts points in the frame of the camera. A pose A puts them into the world: X = A x.
   `pixel_shift` gives the exact shift of the points in the image of a true camera when A carries an error.
   `pixel_shift_bound` gives the first-order value f (angle + |t| / z).
2. Cost. `psnr_of_shift` measures the PSNR of a picture against its own shifted copy.
3. Signal. A render of the scene at the wrong pose is a shifted copy of the picture that the camera took.
   `estimate_shift` reads the shift from the pair (render, picture) with the Lucas-Kanade equation. The pose alone
   holds no such signal: each pose is a legal pose.

    python3 -m perception.recosplat.pose_gap
"""

from __future__ import annotations

import math

import numpy as np


def rotation(axis, degrees: float) -> np.ndarray:
    """Rodrigues formula: the rotation about an axis."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = math.radians(degrees)
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def perturb(T: np.ndarray, axis, degrees: float, shift) -> np.ndarray:
    """Camera-to-world pose with an error in its own camera frame: T E, with E = [R(axis, degrees), shift]."""
    E = np.eye(4)
    E[:3, :3] = rotation(axis, degrees)
    E[:3, 3] = shift
    return T @ E


def project(X: np.ndarray, f: float, size: int) -> np.ndarray:
    """Pinhole projection of camera-frame points, centre at size / 2."""
    return f * X[:, :2] / X[:, 2:] + size / 2


def pixel_shift(T_true: np.ndarray, T_used: np.ndarray, x_local: np.ndarray, f: float, size: int) -> np.ndarray:
    """Shift in pixels of each point, seen by the true camera, when the scene was assembled with T_used."""
    M = np.linalg.inv(T_true) @ T_used
    moved = x_local @ M[:3, :3].T + M[:3, 3]
    return np.linalg.norm(project(moved, f, size) - project(x_local, f, size), axis=1)


def pixel_shift_bound(f: float, degrees: float, shift: float, z: float) -> float:
    """First order at the image centre: a turn moves the picture by f * angle, a sideways step by f * shift / z."""
    return f * (math.radians(degrees) + shift / z)


def texture(size: int = 224, seed: int = 0, power: float = 1.5) -> np.ndarray:
    """A smooth random picture in [0, 1]. Its amplitude falls as 1 / frequency^power, like that of natural pictures.

    A cutoff at 0.2 cycles per pixel removes finer detail."""
    rng = np.random.default_rng(seed)
    fy, fx = np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)[None]
    r = np.hypot(fy, fx)
    r[0, 0] = np.inf
    spec = r**-power * np.exp(2j * np.pi * rng.random(r.shape)) * np.exp(-((r / 0.2) ** 4))
    img = np.fft.irfft2(spec, (size, size))
    lo, hi = np.percentile(img, [1, 99])
    return np.clip((img - lo) / (hi - lo), 0, 1)


def shifted(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """img(x + dx, y + dy) with exact sub-pixel interpolation of a periodic picture (Fourier shift)."""
    h, w = img.shape
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None]
    return np.fft.irfft2(np.fft.rfft2(img) * np.exp(2j * np.pi * (fx * dx + fy * dy)), (h, w))


def psnr_of_shift(img: np.ndarray, d: float) -> float:
    """PSNR between a picture and its copy shifted by d pixels, mean over four directions."""
    out = []
    for a in np.arange(4) * math.pi / 4:
        out.append(-10 * math.log10(np.mean((shifted(img, d * math.cos(a), d * math.sin(a)) - img) ** 2)))
    return float(np.mean(out))


def estimate_shift(render: np.ndarray, picture: np.ndarray, steps: int = 8, blur: float = 4.0) -> np.ndarray:
    """Shift (dx, dy) with render(x) = picture(x + d), from the pair alone.

    One step solves the least-squares problem  grad(picture) . d = render - picture  (2 x 2 normal equations).
    The steps repeat on the moved picture. A Gaussian blur first makes the linear model valid for larger shifts.
    """
    h, w = picture.shape
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None]
    low = np.exp(-2 * (np.pi * blur) ** 2 * (fx**2 + fy**2))
    R, P = (np.fft.irfft2(np.fft.rfft2(z) * low, (h, w)) for z in (render, picture))
    d = np.zeros(2)
    for _ in range(steps):
        Q = shifted(P, *d)
        gy, gx = np.gradient(Q)
        G = np.stack([gx.ravel(), gy.ravel()], 1)
        d = d + np.linalg.solve(G.T @ G, G.T @ (R - Q).ravel())
    return d


def cost_table(shifts=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0), seeds=range(5), noise: float = 0.05) -> list[dict]:
    """Mean PSNR of a shifted picture and mean error of the shift that the pair reveals.

    The render of the pair also carries random colour errors with the standard deviation `noise`."""
    rows = []
    for d in shifts:
        psnr, err = [], []
        for s in seeds:
            img = texture(seed=s)
            psnr.append(psnr_of_shift(img, d))
            true = d * np.array([math.cos(s), math.sin(s)])
            render = shifted(img, *true) + np.random.default_rng(s).normal(0, noise, img.shape)
            err.append(np.linalg.norm(estimate_shift(render, img) - true))
        rows.append({"shift_px": d, "psnr_db": float(np.mean(psnr)), "estimate_error_px": float(np.mean(err))})
    return rows


def main() -> None:
    f = 112 / math.tan(math.radians(30))
    print(f"224 px, field of view 60 degrees: f = {f:.0f} px")
    for deg, t, z in ((0.5, 0.0, 3.0), (1.0, 0.0, 3.0), (2.0, 0.0, 3.0), (1.0, 0.05, 3.0)):
        x = np.array([[0.0, 0.0, z]])
        used = perturb(np.eye(4), [0, 1, 0], deg, [t, 0, 0])
        print(f"  turn {deg:.1f} deg, step {100 * t:.0f} cm, depth {z:.0f} m: "
              f"{pixel_shift(np.eye(4), used, x, f, 224)[0]:.2f} px (first order {pixel_shift_bound(f, deg, t, z):.2f})")
    for r in cost_table():
        print(f"  shift {r['shift_px']:>4} px: PSNR {r['psnr_db']:.1f} dB, "
              f"shift read from the pair with an error of {r['estimate_error_px']:.3f} px")


if __name__ == "__main__":
    main()
