"""The pass rules of the S2 smoke test (ours): free fall, rest, image. NumPy and the standard library only.

smoke.py applies these rules to the Isaac Sim run. The tests apply the same rules to exact closed-form data, to
broken data and to a Newton run of the same USD scene.

Isaac Sim 6.2 ran the smoke test on 2026-12-09 (Slurm 26192267, RTX PRO 6000 Blackwell). Its height samples have
second differences of exactly -g dt^2; the free-fall rule tests that acceleration (see free_fall).
"""

from __future__ import annotations

import math
import struct
import zlib

import numpy as np

FREE_FALL_SHARE = 0.8        # use samples before 0.8 x contact time: far from the speculative contact zone
FLOAT_MARGIN_M = 1e-4        # 800 times the float32 spacing at 1 m
PATCH_RADIUS_PX = 4          # 9 x 9 pixels
RED_MARGIN = 32              # 8-bit levels of R - max(G, B) between the cube patch and the ground patch


ACCEL_TOLERANCE = 0.02       # each per-step acceleration within 2 % of g


def free_fall(samples, spec, dt: float) -> dict:
    """The cube accelerates with g while it falls. Rule on the per-step acceleration, not on the start time.

    Explicit and semi-implicit Euler both give z[n-1] - 2 z[n] + z[n+1] = -g h^2 exactly for samples h apart
    (also for frames of k equal substeps), so the second difference of the height, divided by h^2, must equal
    -g. dt is the physics step; sample spacings must be whole steps. This rule does not depend on when the fall
    started: the first Isaac Sim run (Slurm 26192267) stepped the cube 3 times while the pose reader was set
    up, then the physics view reset its velocity, and the fall began again from 0.984 m. Only triples of
    samples one step apart count, and only above FREE_FALL_SHARE of the drop, far from the contact zone.
    The closed form z0 - g t^2 / 2 on the sample clock stays in the record as information.
    """
    t_contact = math.sqrt(2.0 * (spec.start_height - spec.rest_height) / spec.gravity)
    z_floor = spec.start_height - FREE_FALL_SHARE * (spec.start_height - spec.rest_height)
    rows = sorted((t, z) for t, z in samples if t > 0.0 and z_floor < z < spec.start_height - FLOAT_MARGIN_M)
    accels = []
    for (t0, z0), (t1, z1), (t2, z2) in zip(rows, rows[1:], rows[2:]):
        k = round((t1 - t0) / dt)   # whole physics steps between samples (the record rounds times to 1e-6 s)
        if k >= 1 and round((t2 - t1) / dt) == k and max(abs(t1 - t0 - k * dt), abs(t2 - t1 - k * dt)) < 0.01 * dt:
            accels.append((z0 - 2.0 * z1 + z2) / (k * dt) ** 2)
    closed = [abs(z - (spec.start_height - 0.5 * spec.gravity * t * t)) for t, z in rows]
    record = {"n": len(rows), "triples": len(accels), "t_contact_s": t_contact,
              "closed_form_max_error_m": max(closed) if closed else None,
              "first_sample_z_m": rows[0][1] if rows else None}
    if len(accels) < 3:
        return {**record, "ok": False, "accel_mean_mps2": None, "accel_max_dev_mps2": None,
                "bound_mps2": ACCEL_TOLERANCE * spec.gravity}
    dev = max(abs(a + spec.gravity) for a in accels)
    bound = ACCEL_TOLERANCE * spec.gravity
    return {**record, "ok": dev <= bound, "accel_mean_mps2": float(np.mean(accels)), "accel_max_dev_mps2": dev,
            "bound_mps2": bound}


def rest(final_z: float, spec) -> dict:
    """The cube fell, stays above the ground top (z > 0), and rests within half an edge of its rest height."""
    error = final_z - spec.rest_height
    fell = final_z < spec.start_height - 0.5 * (spec.start_height - spec.rest_height)
    return {"z_m": final_z, "error_m": error, "fell": fell, "above_ground": final_z > 0.0,
            "near_rest": abs(error) < spec.cube_edge / 2}


def patch_mean(image: np.ndarray, col: float, row: float, radius: int = PATCH_RADIUS_PX) -> list[float] | None:
    """Mean RGB of the square patch around pixel (col, row), clipped at the border; None outside the image."""
    h, w = image.shape[:2]
    if not (math.isfinite(col) and math.isfinite(row)):
        return None
    c, r = int(round(col)), int(round(row))
    if not (0 <= c < w and 0 <= r < h):
        return None
    block = image[max(r - radius, 0):r + radius + 1, max(c - radius, 0):c + radius + 1, :3]
    return [float(x) for x in block.reshape(-1, 3).mean(axis=0)]


def redness(rgb) -> float:
    """R - max(G, B): large for the red cube, near 0 for the grey ground."""
    return float(rgb[0] - max(rgb[1], rgb[2]))


def image(img: np.ndarray, cube_px, ground_px) -> dict:
    """The image is not uniform, and the cube patch is redder than the ground patch by RED_MARGIN."""
    rgb = np.asarray(img)[..., :3].astype(np.float64)
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722])
    cube = patch_mean(rgb, *cube_px)
    ground = patch_mean(rgb, *ground_px)
    red = cube is not None and ground is not None and redness(cube) - redness(ground) > RED_MARGIN
    return {"luma_min": float(luma.min()), "luma_max": float(luma.max()),
            "not_uniform": float(luma.max() - luma.min()) > 0.0,
            "cube_px": [float(x) for x in cube_px], "cube_rgb": cube,
            "ground_px": [float(x) for x in ground_px], "ground_rgb": ground, "cube_red": red}


def evaluate(samples, final_z: float, img: np.ndarray, cube_px, ground_px, spec, dt: float) -> dict:
    """All rules in one record; `passed` is True only when every rule holds.

    samples: (t, z) pairs of the cube center; final_z: the cube center height at the end; img: H x W x 3 or 4
    array of 8-bit values; cube_px, ground_px: (column, row) of the cube center and of spec.ground_probe.
    """
    ff = free_fall(samples, spec, dt)
    rs = rest(final_z, spec)
    im = image(img, cube_px, ground_px)
    checks = {"free_fall": ff["ok"], "fell": rs["fell"], "above_ground": rs["above_ground"],
              "near_rest": rs["near_rest"], "image_not_uniform": im["not_uniform"], "cube_red": im["cube_red"]}
    return {"passed": all(checks.values()), "checks": checks, "free_fall": ff, "rest": rs, "image": im}


def write_png(path, image: np.ndarray) -> None:
    """Write an 8-bit RGB or RGBA array as PNG (filter 0 on each row, one IDAT chunk)."""
    img = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
    h, w, channels = img.shape
    color_type = {3: 2, 4: 6}[channels]
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 9))
                + chunk(b"IEND", b""))
