"""The pass rules of the S2 smoke test (ours): free fall, rest, image. NumPy and the standard library only.

smoke.py applies these rules to the Isaac Sim run. The tests apply the same rules to exact closed-form data, to
broken data and to a Newton run of the same USD scene.

The bounds are gross plausibility bounds, because Isaac Sim has not run here yet (no accepted license).
Replace them with measured values after the first run.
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


def free_fall_bound(t: float, gravity: float, dt: float) -> float:
    """Largest allowed |z - z_closed| at time t before contact.

    Explicit and semi-implicit Euler differ from z0 - g t^2/2 by g dt t / 2. A pose read one step late adds
    g dt t. Sum: 1.5 g dt t, plus FLOAT_MARGIN_M.
    """
    return 1.5 * gravity * dt * t + FLOAT_MARGIN_M


def free_fall(samples, spec, dt: float) -> dict:
    """Compare (t, z) samples before contact with the closed form of scene.free_fall_height."""
    t_contact = math.sqrt(2.0 * (spec.start_height - spec.rest_height) / spec.gravity)
    rows = [(t, z) for t, z in samples if 0.0 < t <= FREE_FALL_SHARE * t_contact]
    if not rows:
        return {"n": 0, "ok": False, "max_error_m": None, "bound_m": None, "t_contact_s": t_contact}
    errors = [abs(z - (spec.start_height - 0.5 * spec.gravity * t * t)) for t, z in rows]
    bound = free_fall_bound(max(t for t, _ in rows), spec.gravity, dt)
    worst = max(errors)
    return {"n": len(rows), "ok": worst <= bound, "max_error_m": worst, "bound_m": bound, "t_contact_s": t_contact}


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
