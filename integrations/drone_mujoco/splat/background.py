"""A trained splat as the background of the course: batched renders at course-frame camera poses.

SplatScene loads splats.pt (train_splat.py) and the COLMAP model of the same scene, aligns the scene to
the course frame (align.py) and renders C cameras in one gsplat call: RGB, depth in metres, alpha.
sample_views() draws drone-like front-camera poses near the capture cameras, where the splat is sharp.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from integrations.drone_mujoco.splat import cameras as camlib
from integrations.drone_mujoco.splat.align import align_scene, to_course
from integrations.drone_mujoco.splat.colmap_io import read_sparse


class SplatScene:
    def __init__(self, run_dir: Path, scene_dir: Path, device: str = "cuda", camera_height_m: float | None = 1.5):
        run_dir, scene_dir = Path(run_dir), Path(scene_dir)
        ck = torch.load(run_dir / "splats.pt", map_location=device, weights_only=True)
        sp = ck["splats"]
        self.device = device
        self.means = sp["means"].to(device)
        self.quats = torch.nn.functional.normalize(sp["quats"].to(device), dim=-1)
        self.scales = torch.exp(sp["scales"].to(device))
        self.opacities = torch.sigmoid(sp["opacities"].to(device))
        self.colors = torch.cat([sp["sh0"], sp["shN"]], 1).to(device)
        self.sh_degree = int(round(self.colors.shape[1] ** 0.5)) - 1
        self.max_chunk = 1 << 30  # lowered after an out-of-memory error (render_splat_frame)
        # Largest number of visible Gaussians in one view seen so far; the worst case (all) until a render measures it.
        self.pairs_per_view = float(len(self.means))
        m = read_sparse(scene_dir / "sparse" / "0")
        meta = scene_dir / "scene_meta.json"
        if meta.exists() and json.loads(meta.read_text()).get("metric"):
            camera_height_m = None  # metric capture (prepare_vipe.py): keep the scale
        self.al = align_scene(m.R, m.t, m.points, camera_height_m=camera_height_m)
        self.name = scene_dir.name
        self.capture_centers = to_course(self.al, m.centers())  # (n, 3) course frame
        view = m.R[:, 2, :] @ self.al["R_a"].T  # optical axes in the course frame
        self.capture_yaw = np.arctan2(view[:, 1], view[:, 0])
        self.capture_pitch = np.arcsin(np.clip(view[:, 2], -1, 1))
        n = len(m.names)
        self.split_idx = {"train": np.array([i for i in range(n) if i % 8 != 0]),
                          "test": np.array([i for i in range(n) if i % 8 == 0]),
                          "all": np.arange(n)}

    def alignment(self) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.al.items()}

    def save_alignment(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.alignment(), indent=1))

    @torch.no_grad()
    def render(self, V_course: np.ndarray, K: np.ndarray, width: int, height: int, chunk: int = 64):
        """C course-frame viewmats (C, 4, 4) and one K -> rgb (C, H, W, 3) in [0, 1], depth (C, H, W) m, alpha."""
        V = camlib.camera_to_splat_viewmat(np.asarray(V_course), self.al["s"], self.al["R_a"], self.al["t_a"])
        return self.render_splat_frame(torch.as_tensor(V, dtype=torch.float32, device=self.device), K,
                                       width, height, chunk)

    @torch.no_grad()
    def render_splat_frame(self, Vt: torch.Tensor, K, width: int, height: int, chunk: int = 64):
        """Same as render(), with viewmats already in the COLMAP frame (cameras.viewmats_torch)."""
        from gsplat import rasterization

        Kt = torch.as_tensor(K, dtype=torch.float32, device=self.device)
        rgbs, deps, alps = [], [], []
        req = min(chunk, self.max_chunk)
        a = 0
        while a < len(Vt):
            chunk = min(req, self.max_chunk, self.pair_cap())
            v = Vt[a:a + chunk]
            try:
                out, alpha, meta = rasterization(
                    means=self.means, quats=self.quats, scales=self.scales, opacities=self.opacities,
                    colors=self.colors, viewmats=v, Ks=Kt.expand(len(v), 3, 3), width=width, height=height,
                    sh_degree=self.sh_degree, render_mode="RGB+ED", packed=True, near_plane=0.01)
            except torch.OutOfMemoryError:
                # The SH gather of gsplat holds (visible Gaussian-camera pairs, 16, 3) floats: halve the chunk.
                if chunk == 1:
                    raise
                req = self.max_chunk = max(1, chunk // 2)
                torch.cuda.empty_cache()
                continue
            seen = float(torch.bincount(meta["camera_ids"], minlength=len(v)).max())  # pairs of the fullest view
            self.pairs_per_view = max(self.pairs_per_view, seen) if self._measured else seen
            self._measured = True
            rgbs.append(out[..., :3].clamp(0, 1))
            deps.append(out[..., 3] * self.al["s"])
            alps.append(alpha[..., 0])
            a += len(v)
        return torch.cat(rgbs), torch.cat(deps), torch.cat(alps)

    _measured = False
    # The SH kernel of gsplat 1.5.3 indexes coeffs with uint32 (elem_id * K * 3, SphericalHarmonicsCUDA.cu:397).
    # Above 2**32 / (K * 3) visible Gaussian-camera pairs in one call it reads out of bounds: "illegal memory access"
    # on an H200 (job 26188122, garden 7.9 M Gaussians, 256 views). Keep each call at 3/4 of that limit, with 25 %
    # headroom over the largest view seen so far.
    PAIR_LIMIT_FRACTION = 0.75
    PAIR_HEADROOM = 1.25

    def pair_cap(self) -> int:
        """Views per rasterization call that keep the visible pairs below the uint32 limit of the SH kernel."""
        k3 = self.colors.shape[1] * 3
        limit = self.PAIR_LIMIT_FRACTION * (1 << 32) / k3
        return max(1, int(limit // (self.PAIR_HEADROOM * max(self.pairs_per_view, 1.0))))

    def sample_views(self, n: int, rng: np.random.Generator, split: str = "train", yaw_deg: float = 25.0,
                     pitch_deg=(-12.0, 6.0), roll_deg: float = 8.0, dz=(-0.4, 0.2), dxy: float = 0.15,
                     follow_capture_pitch: bool = False):
        """n drone front-camera poses (MuJoCo convention: cam_xpos (n, 3), cam_xmat (n, 3, 3)) in the course frame.

        Each pose starts at a capture camera of the split, keeps its heading within +-yaw_deg,
        flies level within pitch_deg and roll_deg, and moves dxy (m, standard deviation) sideways.
        follow_capture_pitch=True adds pitch_deg to the pitch of the capture camera instead of to level.
        The Mip-NeRF 360 cameras look down (median pitch -27 deg in garden, -24 deg in room). A level camera
        then sees above the captured part: 31 % of the pixels of garden have alpha < 0.5, 9 % with the capture pitch
        (results/splat_holes_v100.json).
        """
        idx = rng.choice(self.split_idx[split], n)
        pos = self.capture_centers[idx].copy()
        pos[:, :2] += rng.normal(0.0, dxy, (n, 2))
        pos[:, 2] = np.maximum(pos[:, 2] + rng.uniform(*dz, n), 0.5)
        yaw = self.capture_yaw[idx] + np.radians(rng.uniform(-yaw_deg, yaw_deg, n))
        pitch = np.radians(rng.uniform(*pitch_deg, n))
        if follow_capture_pitch:
            pitch = pitch + self.capture_pitch[idx]
        roll = np.radians(rng.uniform(-roll_deg, roll_deg, n))
        mats = np.stack([camera_xmat(y, p, r) for y, p, r in zip(yaw, pitch, roll)])
        return pos, mats, idx


def camera_xmat(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """MuJoCo camera axes (columns x, y, z) for a camera that looks along (yaw, pitch), rolled about its view axis."""
    f = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    right = np.cross(f, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    c, s = np.cos(roll), np.sin(roll)
    right, up = c * right + s * up, -s * right + c * up
    return np.stack([right, up, -f], axis=1)
