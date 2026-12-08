"""A synthetic video with a known answer for the ViPE lesson.

Own code. A camera moves through a room with two crates. Each keyframe holds a coarse grid of pixels, like the
1/8-resolution disparity maps of ViPE (paper, Section 3.2.1; third_party/vipe/vipe/slam/system.py:167-171).
The scene gives, for each pixel, the true disparity and the true flow to other keyframes. A flow "network" is the
true flow plus noise. A metric depth "network" is the true depth with a scale error and pixel noise. Its output
depends on the focal length that it gets, as for Metric3D: depth grows with the focal length
(third_party/vipe/vipe/slam/components/buffer.py:279-284).
An optional box moves with the camera, as the robot in the upstream sample video DynamicRobot.mp4 does.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from integrations.vipe import camera

ROOM_LO = np.array([-3.0, -2.0, -1.5])
ROOM_HI = np.array([3.0, 1.2, 7.0])
CRATES = (
    (np.array([-1.8, 0.4, 3.0]), np.array([-0.9, 1.2, 3.8])),
    (np.array([0.8, 0.1, 4.5]), np.array([1.9, 1.2, 5.6])),
)


@dataclass
class Config:
    """Settings of one synthetic video."""

    width: int = 160
    height: int = 120
    focal: float = 140.0
    grid_x: int = 20
    grid_y: int = 15
    frames: int = 8
    step: float = 0.22  # sideways motion for each keyframe, meters
    forward: float = 0.08  # forward motion for each keyframe, meters
    yaw_span: float = 0.30  # total turn over the video, radians; 0 gives pure translation
    edge_radius: int = 3  # edges join keyframes i, j with 0 < |i - j| <= edge_radius
    flow_noise: float = 0.3  # pixels
    prior_pixel_noise: float = 0.05  # relative, for each pixel
    prior_frame_scale: float = 0.03  # relative, one draw for each frame
    object_fraction: float = 0.0  # image area that the moving box covers in frame 0
    object_depth: float = 1.6  # meters in front of camera 0
    object_mode: str = "follow"  # "follow": the box moves with the camera; "still": the box stays
    seed: int = 0


@dataclass
class Scene:
    """Truth and measurements of one synthetic video. Poses map world to camera."""

    cfg: Config
    uv: np.ndarray  # (P, 2) pixel grid, the same for each keyframe
    R: np.ndarray  # (N, 3, 3)
    t: np.ndarray  # (N, 3)
    disp: np.ndarray  # (N, P) true disparity
    dynamic: np.ndarray  # (N, P) the pixel sees the moving box
    edges: np.ndarray  # (E, 2) pairs (i, j)
    target: np.ndarray  # (E, P, 2) measured flow target in frame j
    weight: np.ndarray  # (E, P) 1 where the target is inside the image of frame j
    true_target: np.ndarray  # (E, P, 2) noise-free target
    prior_scale: np.ndarray  # (N,) scale error of the depth network for each frame
    prior_noise: np.ndarray = field(repr=False, default=None)  # (N, P) pixel factor of the depth network

    @property
    def cx(self) -> float:
        return self.cfg.width / 2.0

    @property
    def cy(self) -> float:
        return self.cfg.height / 2.0

    @property
    def centers(self) -> np.ndarray:
        """Camera positions in the world, (N, 3)."""
        return np.stack([camera.center(R, t) for R, t in zip(self.R, self.t)])

    def prior_disp(self, focal: float) -> np.ndarray:
        """Disparity of the metric depth network when it gets the focal length `focal`.

        A network that knows the focal length turns image size into distance. A focal length that is
        too large by a factor k makes every depth too large by k, so the disparity falls by k.
        """
        return self.disp * (focal / self.cfg.focal) ** -1 / (self.prior_scale[:, None] * self.prior_noise)


def _ray_box_exit(o: np.ndarray, d: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Distance along rays d (P, 3) from a point o inside the box to the wall that they hit."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t_hi = (hi - o) / d
        t_lo = (lo - o) / d
    t = np.where(d > 0, t_hi, np.where(d < 0, t_lo, np.inf))
    return t.min(axis=1)


def _ray_box_enter(o: np.ndarray, d: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Distance along rays d (P, 3) from o to the first hit of a solid box; inf for a miss (slab test)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - o) / d
        t2 = (hi - o) / d
    t_near = np.nanmax(np.minimum(t1, t2), axis=1)
    t_far = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (t_far >= t_near) & (t_far > 1e-6)
    return np.where(hit & (t_near > 1e-6), t_near, np.inf)


def trajectory(cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """True world-to-camera poses: a sideways move with a slow turn."""
    k = np.arange(cfg.frames)
    centers = np.stack(
        [(k - (cfg.frames - 1) / 2.0) * cfg.step, np.zeros(cfg.frames), k * cfg.forward],
        axis=1,
    )
    yaws = np.linspace(-cfg.yaw_span / 2.0, cfg.yaw_span / 2.0, cfg.frames)
    R = np.stack([camera.look_rotation(y) for y in yaws])
    t = np.stack([-R_k @ c for R_k, c in zip(R, centers)])
    return R, t


def object_box(cfg: Config, R0: np.ndarray, t0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World corners of the moving box in frame 0. It covers cfg.object_fraction of the image of frame 0."""
    a = np.sqrt(cfg.object_fraction) * (cfg.width / 2.0) * cfg.object_depth / cfg.focal
    b = np.sqrt(cfg.object_fraction) * (cfg.height / 2.0) * cfg.object_depth / cfg.focal
    c_cam = np.array([0.0, 0.0, cfg.object_depth + 0.15])
    half = np.array([a, b, 0.15])
    c_world = camera.transform(*camera.invert(R0, t0), c_cam)
    return c_world - half, c_world + half


def make_scene(cfg: Config | None = None) -> Scene:
    """Build the truth, then the noisy measurements."""
    cfg = cfg or Config()
    rng = np.random.default_rng(cfg.seed)
    R, t = trajectory(cfg)
    n = cfg.frames
    xs = (np.arange(cfg.grid_x) + 0.5) * cfg.width / cfg.grid_x
    ys = (np.arange(cfg.grid_y) + 0.5) * cfg.height / cfg.grid_y
    uv = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    cx, cy = cfg.width / 2.0, cfg.height / 2.0
    centers = np.stack([camera.center(Ri, ti) for Ri, ti in zip(R, t)])

    has_object = cfg.object_fraction > 0
    if has_object:
        lo0, hi0 = object_box(cfg, R[0], t[0])
        if cfg.object_mode == "follow":
            shift = centers - centers[0]
        else:
            shift = np.zeros((n, 3))

    disp = np.zeros((n, len(uv)))
    dynamic = np.zeros((n, len(uv)), dtype=bool)
    for k in range(n):
        ray_c = camera.unproject(uv, np.ones(len(uv)), cfg.focal, cx, cy)  # z = 1 in the camera
        ray_w = ray_c @ R[k]  # R^T ray, row form
        o = centers[k]
        depth = _ray_box_exit(o, ray_w, ROOM_LO, ROOM_HI)
        for lo, hi in CRATES:
            depth = np.minimum(depth, _ray_box_enter(o, ray_w, lo, hi))
        if has_object:
            d_obj = _ray_box_enter(o, ray_w, lo0 + shift[k], hi0 + shift[k])
            dynamic[k] = d_obj < depth
            depth = np.minimum(depth, d_obj)
        disp[k] = 1.0 / depth  # the ray has z = 1, so the distance along it is the depth

    edges = np.array([(i, j) for i in range(n) for j in range(n) if i != j and abs(i - j) <= cfg.edge_radius])
    true_target = np.zeros((len(edges), len(uv), 2))
    weight = np.zeros((len(edges), len(uv)))
    for e, (i, j) in enumerate(edges):
        X_w = camera.transform(*camera.invert(R[i], t[i]), camera.unproject(uv, disp[i], cfg.focal, cx, cy))
        if has_object:
            X_w = X_w + dynamic[i][:, None] * (shift[j] - shift[i])
        P_j = camera.transform(R[j], t[j], X_w)
        uv_j = camera.project(P_j, cfg.focal, cx, cy)
        inside = (P_j[:, 2] > 0.05) & (uv_j[:, 0] >= 0) & (uv_j[:, 0] < cfg.width)
        inside &= (uv_j[:, 1] >= 0) & (uv_j[:, 1] < cfg.height)
        true_target[e] = np.where(inside[:, None], uv_j, uv)
        weight[e] = inside.astype(float)
    target = true_target + rng.normal(0.0, cfg.flow_noise, true_target.shape)
    prior_scale = 1.0 + rng.normal(0.0, cfg.prior_frame_scale, n)
    prior_noise = np.exp(rng.normal(0.0, cfg.prior_pixel_noise, disp.shape))
    return Scene(cfg, uv, R, t, disp, dynamic, edges, target, weight, true_target, prior_scale, prior_noise)
