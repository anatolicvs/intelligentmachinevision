"""A camera that looks sharply at one place and coarsely at the rest, like an eye.

The sampling rule comes from the Foveated Camera of Isaac Lab and from FOVI-Dex (arXiv 2612.35975). The code is our own.
A picture has N x N pixels. A normal camera spreads them evenly. Here the distance r from the gaze, in degrees, grows
slowly near the middle and quickly at the edge:

    r(rho) = a * ((1 + r_max / a) ** rho - 1)        rho: distance from the middle of the picture, 0 to 1

A small `a` puts more pixels at the gaze. MuJoCo draws one large picture and we read it along these rays, which is what
FOVI-Dex does on the real robot with a fixed camera. Rays outside the large picture stay black.
"""
from __future__ import annotations

import numpy as np


def eccentricity(rho, a: float, r_max: float):
    """Degrees between the gaze and a pixel at distance rho from the middle."""
    return a * ((1 + r_max / a) ** np.asarray(rho, float) - 1)


def pixels_per_degree(n: int, a: float, r_max: float) -> float:
    """How finely the picture looks at the gaze itself."""
    return n / 2 / (a * np.log(1 + r_max / a))


def rays(n: int, a: float, r_max: float) -> tuple[np.ndarray, np.ndarray]:
    """(n, n, 3) unit rays around the direction (0, 0, 1), x right and y down, and the mask of the round field."""
    c = (np.arange(n) + 0.5) / n * 2 - 1
    x, y = np.meshgrid(c, c)
    rho = np.hypot(x, y)
    r = np.radians(eccentricity(np.minimum(rho, 1), a, r_max))
    s = np.sin(r) / np.maximum(rho, 1e-9)
    return np.stack([x * s, y * s, np.cos(r)], -1), rho <= 1


def turn_to(direction) -> np.ndarray:
    """Rotation that takes (0, 0, 1) to the direction, first sideways, then up or down."""
    x, y, z = np.asarray(direction, float) / np.linalg.norm(direction)
    pan, tilt = np.arctan2(x, z), np.arcsin(-y)
    cp, sp, ct, st = np.cos(pan), np.sin(pan), np.cos(tilt), np.sin(tilt)
    return np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])


def focal(size: int, fovy: float) -> float:
    return size / 2 / np.tan(np.radians(fovy) / 2)


def look(picture: np.ndarray, gaze_px, fovy: float, n: int = 224, a: float = 3.5, r_max: float = 30.0) -> np.ndarray:
    """Read the large square picture along the rays of an eye that looks at the pixel gaze_px = (u, v)."""
    size = picture.shape[0]
    f, mid = focal(size, fovy), size / 2
    d, inside = rays(n, a, r_max)
    d = d @ turn_to([(gaze_px[0] - mid) / f, (gaze_px[1] - mid) / f, 1.0]).T
    z = np.maximum(d[..., 2], 1e-6)
    u, v = f * d[..., 0] / z + mid - 0.5, f * d[..., 1] / z + mid - 0.5
    inside = inside & (d[..., 2] > 1e-6) & (u >= 0) & (v >= 0) & (u <= size - 1) & (v <= size - 1)
    u, v = np.where(inside, u, 0), np.where(inside, v, 0)
    u0, v0 = np.minimum(u.astype(int), size - 2), np.minimum(v.astype(int), size - 2)
    du, dv = (u - u0)[..., None], (v - v0)[..., None]
    p = picture.astype(float)
    out = (p[v0, u0] * (1 - du) + p[v0, u0 + 1] * du) * (1 - dv) + (p[v0 + 1, u0] * (1 - du) + p[v0 + 1, u0 + 1] * du) * dv
    return np.where(inside[..., None], out.round(), 0).astype(np.uint8)


class Eye:
    """Replaces the outside camera of a TidyBot environment. It looks at the color of the target, not at its position.

    task["cameras"]["exterior"]["eye"] = {"a": 3.5, "r_max": 30, "big": 896, "rgb": [r, g, b]}
    The gaze is the middle of all pixels with that color. While the target is hidden, the gaze stays where it was.
    """

    def __init__(self, env, spec: dict, fovy: float):
        import mujoco
        self.env, self.spec, self.fovy = env, spec, fovy
        env.m.vis.global_.offwidth = env.m.vis.global_.offheight = max(spec["big"], env.size)
        self.big = mujoco.Renderer(env.m, spec["big"], spec["big"])
        want = np.asarray(spec["rgb"], float)
        self.hue, self.gaze = want / np.linalg.norm(want), None
        self.plain, env.render = env.render, self.render
        self.reset, env.reset = env.reset, self.forget

    def forget(self, *args, **kw):
        self.gaze = None
        return self.reset(*args, **kw)

    def find(self, picture: np.ndarray):
        p = picture[::2, ::2].astype(float)
        size = np.linalg.norm(p, axis=-1)
        hit = (p @ self.hue > self.spec.get("same", 0.9998) * size) & (size > 40)
        v, u = np.nonzero(hit)
        return (2 * np.median(u), 2 * np.median(v)) if len(u) >= 12 else None

    def render(self):
        _, wrist = self.plain()
        self.big.update_scene(self.env.d, camera="exterior")
        picture = self.big.render()
        self.gaze = self.find(picture) or self.gaze or (self.spec["big"] / 2, self.spec["big"] / 2)
        return look(picture, self.gaze, self.fovy, self.env.size, self.spec["a"], self.spec["r_max"]), wrist


def attach(env):
    """Give the environment an eye, if its task asks for one."""
    cam = env.task.raw["cameras"]["exterior"]
    if cam.get("eye"):
        env.eye = Eye(env, cam["eye"], cam["fovy"])
    return env
