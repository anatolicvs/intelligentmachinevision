"""The small bundle adjustment of the lesson (integrations/vipe/ba.py) on the camera paths of the drone videos.

Own code. ViPE gets pixels and must find the flow itself. Here the lesson BA gets the true flow plus noise, with
the noise model and the settings of Tasks 4 to 6. So this run shows what the camera motion alone allows: the
geometry, without the image content. A gap between this run and ViPE points to the image (texture), not to
the motion.

How the drone scene enters the lesson BA:
  camera      the lesson camera: 160 x 120 pixels. It sees the same rays as the 640 x 480 render, scaled by 1/4,
              so f = 240 / 4 = 60 px, principal point (80, 60) (pixel edges at integers, as in scene.py)
  keyframes   16 frames, evenly spaced over the video. The lesson uses 8; a racing flight moves up to 1 m and
              40 degrees between 8 keyframes, too far for the first guess of the frontend
  grid        20 x 15 pixels; each one is the centre of the render pixel (32 i + 16, 32 j + 16)
  depth       the true depth of that render pixel. A sky pixel (no surface) gets weight 0 in every edge
  flow        true flow to the keyframes 1 to 3 away, plus Gaussian noise of 0.3 px (lesson default). Weight 0 when
              the point leaves the image or another surface hides it (true depth differs by more than 5 %)
  prior       true disparity with 3 % scale error for each frame and 5 % noise for each pixel (scene.Config)
  first focal 20 % too long, as in Task 4
"""

from __future__ import annotations

import numpy as np

from integrations.vipe import ba
from integrations.vipe import metrics as M
from integrations.vipe import scene as S

SCALE = 4  # render pixels for each lesson pixel
GRID_X, GRID_Y = 20, 15
N_KEY = 16
OCCLUSION_TOL = 0.05


def keyframes(n_frames: int, n_key: int = N_KEY) -> np.ndarray:
    return np.round(np.linspace(0, n_frames - 1, n_key)).astype(int)


def w2c(c2w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera R (N, 3, 3) and t (N, 3) of camera-to-world matrices."""
    R = np.transpose(c2w[:, :3, :3], (0, 2, 1))
    t = -np.einsum("nab,nb->na", R, c2w[:, :3, 3])
    return R, t


def build_scene(c2w: np.ndarray, depth: np.ndarray, K: np.ndarray, zfar: float, seed: int = 0,
                n_key: int = N_KEY) -> S.Scene:
    """A lesson Scene from ground truth: c2w (N, 4, 4), depth (N, H, W) of the render, K of the render."""
    rng = np.random.default_rng(seed)
    H, W = depth.shape[1:]
    keys = keyframes(len(c2w), n_key)
    cfg = S.Config(width=W // SCALE, height=H // SCALE, focal=float(K[0]) / SCALE, grid_x=GRID_X, grid_y=GRID_Y,
                   frames=len(keys), seed=seed)
    u_idx = (np.arange(GRID_X) * (W // GRID_X) + W // GRID_X // 2).astype(int)
    v_idx = (np.arange(GRID_Y) * (H // GRID_Y) + H // GRID_Y // 2).astype(int)
    uu, vv = np.meshgrid(u_idx, v_idx)
    u_idx, v_idx = uu.ravel(), vv.ravel()
    uv = np.stack([(u_idx + 0.5) / SCALE, (v_idx + 0.5) / SCALE], axis=-1)  # lesson pixels, edges at integers
    R, t = w2c(c2w[keys])
    d = depth[keys][:, v_idx, u_idx].astype(np.float64)
    surface = d < 0.999 * zfar
    disp = np.where(surface, 1.0 / d, 1.0 / zfar)
    n = len(keys)
    edges = np.array([(i, j) for i in range(n) for j in range(n) if i != j and abs(i - j) <= cfg.edge_radius])
    f, cx, cy = cfg.focal, cfg.width / 2.0, cfg.height / 2.0
    true_target = np.zeros((len(edges), len(uv), 2))
    weight = np.zeros((len(edges), len(uv)))
    from integrations.vipe import camera

    for e, (i, j) in enumerate(edges):
        X_w = camera.transform(*camera.invert(R[i], t[i]), camera.unproject(uv, disp[i], f, cx, cy))
        P_j = camera.transform(R[j], t[j], X_w)
        uv_j = camera.project(P_j, f, cx, cy)
        inside = surface[i] & (P_j[:, 2] > 0.05)
        inside &= (uv_j[:, 0] >= 0) & (uv_j[:, 0] < cfg.width) & (uv_j[:, 1] >= 0) & (uv_j[:, 1] < cfg.height)
        ru = np.clip(np.floor(uv_j[:, 0] * SCALE).astype(int), 0, W - 1)
        rv = np.clip(np.floor(uv_j[:, 1] * SCALE).astype(int), 0, H - 1)
        seen = depth[keys[j]][rv, ru].astype(np.float64)
        visible = np.abs(seen - P_j[:, 2]) < OCCLUSION_TOL * np.maximum(P_j[:, 2], 1e-6)
        ok = inside & visible
        true_target[e] = np.where(ok[:, None], uv_j, uv)
        weight[e] = ok.astype(float)
    target = true_target + rng.normal(0.0, cfg.flow_noise, true_target.shape)
    prior_scale = 1.0 + rng.normal(0.0, cfg.prior_frame_scale, n)
    prior_noise = np.exp(rng.normal(0.0, cfg.prior_pixel_noise, disp.shape))
    dynamic = np.zeros_like(disp, dtype=bool)
    return S.Scene(cfg, uv, R, t, disp, dynamic, edges, target, weight, true_target, prior_scale, prior_noise)


def run(scene: S.Scene, focal_factor: float = 1.2) -> dict:
    """Task 4 protocol: first focal 20 % too long, frontend then backend. Errors against the truth."""
    res = ba.run(scene, focal_init=focal_factor * scene.cfg.focal)
    err = M.pose_errors(res.state.R, res.state.t, scene.R, scene.t)
    scale_ok = err["path_length_true_m"] >= 0.5
    return {
        "focal_err_pct": 100.0 * (res.state.f / scene.cfg.focal - 1.0),
        "ate_se3_m": err["ate_m"],
        "ate_sim3_m": err["ate_sim3_m"] if scale_ok else float("nan"),
        "scale_ratio": 1.0 / err["scale_to_truth"] if scale_ok else float("nan"),
        "rot_err_deg": err["rot_err_deg_mean"],
        "gt_path_m": err["path_length_true_m"],
        "valid_flow_fraction": float(scene.weight.mean()),
        "keyframes": int(scene.cfg.frames),
    }
