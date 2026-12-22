"""One in-memory form for a Gaussian splat, read from a gsplat PLY or a 3DGRUT checkpoint.

Both sources store the trained (raw, pre-activation) parameters. The renderer turns them into a
Gaussian with fixed activations (3DGS, Kerbl et al. 2023, section 5.1; 3DGRUT
`configs/base_gs.yaml`: density sigmoid, scale exp, rotation normalize):

| Field          | Raw form in the file          | Activated form              |
|----------------|-------------------------------|-----------------------------|
| means          | position, metres               | same                        |
| quats_wxyz     | any non-zero quaternion        | unit quaternion q / abs(q)  |
| log_scales     | log of the standard deviation  | exp: standard deviation, m  |
| opacity_logits | logit of the peak opacity      | sigmoid: peak opacity       |
| sh             | spherical harmonics, DC first  | colour = SH_C0 sh0 + 0.5 + higher bands |

`sh` has the shape (n, (degree + 1)^2, 3): coefficient-major, colour channel inner. The INRIA PLY
stores the higher bands channel-major (`f_rest_*`); `read_ply` reorders them. A 3DGRUT checkpoint
stores them coefficient-major already (third_party/3DGRUT-ArtiFixer/threedgrut/export/ply_exporter.py:73-75).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814  # Y_0^0 = 1 / (2 sqrt(pi))


@dataclass
class GaussianData:
    means: np.ndarray            # (n, 3) float32
    quats_wxyz: np.ndarray       # (n, 4) float32, raw (not normalised)
    log_scales: np.ndarray       # (n, 3) float32
    opacity_logits: np.ndarray   # (n,) float32
    sh: np.ndarray               # (n, (sh_degree + 1)^2, 3) float32, DC first
    sh_degree: int = 3
    kernel_degree: int = 2       # 2: Gaussian exp(-d^2 / 2); 3DGRT trains degree 4 (generalized Gaussian)
    source: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.means.shape[0])

    def check(self) -> "GaussianData":
        n, k = self.n, (self.sh_degree + 1) ** 2
        shapes = {"means": (n, 3), "quats_wxyz": (n, 4), "log_scales": (n, 3), "opacity_logits": (n,), "sh": (n, k, 3)}
        for name, shape in shapes.items():
            got = getattr(self, name).shape
            if got != shape:
                raise ValueError(f"{name}: shape {got}, expected {shape}")
        return self

    # -- activations ----------------------------------------------------------------------
    def unit_quats(self) -> np.ndarray:
        q = self.quats_wxyz.astype(np.float64)
        return q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)

    def scales(self) -> np.ndarray:
        return np.exp(self.log_scales.astype(np.float64))

    def opacities(self) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.opacity_logits.astype(np.float64)))

    def base_rgb(self) -> np.ndarray:
        """View-independent colour of each Gaussian: the DC band only, clipped to [0, 1]."""
        return np.clip(SH_C0 * self.sh[:, 0].astype(np.float64) + 0.5, 0.0, 1.0)

    def subset(self, idx) -> "GaussianData":
        return GaussianData(self.means[idx], self.quats_wxyz[idx], self.log_scales[idx], self.opacity_logits[idx],
                            self.sh[idx], self.sh_degree, self.kernel_degree, self.source, dict(self.meta))


def sh_degree_from_count(k: int) -> int:
    d = int(round(np.sqrt(k))) - 1
    if (d + 1) ** 2 != k:
        raise ValueError(f"{k} SH coefficients is no full set of bands")
    return d


def read_ply(path: str | Path) -> GaussianData:
    """INRIA 3DGS PLY: x y z, f_dc_*, f_rest_* (channel-major), opacity, scale_*, rot_* (w x y z)."""
    from plyfile import PlyData
    v = PlyData.read(str(path))["vertex"]
    names = [p.name for p in v.properties]
    col = lambda name: np.asarray(v[name], np.float32)  # noqa: E731
    n = len(v)
    rest = sorted((p for p in names if p.startswith("f_rest_")), key=lambda s: int(s.split("_")[-1]))
    k_rest = len(rest) // 3
    deg = sh_degree_from_count(k_rest + 1)
    sh = np.zeros((n, k_rest + 1, 3), np.float32)
    sh[:, 0] = np.stack([col(f"f_dc_{j}") for j in range(3)], 1)
    if k_rest:
        flat = np.stack([col(p) for p in rest], 1)                   # (n, 3 * k_rest), channel-major
        sh[:, 1:] = flat.reshape(n, 3, k_rest).transpose(0, 2, 1)   # -> (n, k_rest, 3)
    return GaussianData(
        means=np.stack([col("x"), col("y"), col("z")], 1),
        quats_wxyz=np.stack([col(f"rot_{j}") for j in range(4)], 1),
        log_scales=np.stack([col(f"scale_{j}") for j in range(3)], 1),
        opacity_logits=col("opacity"), sh=sh, sh_degree=deg, kernel_degree=2, source=str(path)).check()


def write_ply(path: str | Path, g: GaussianData) -> None:
    """INRIA 3DGS PLY, the layout of read_ply (normals zero)."""
    from plyfile import PlyData, PlyElement
    n, k = g.n, g.sh.shape[1]
    rest = g.sh[:, 1:].transpose(0, 2, 1).reshape(n, 3 * (k - 1))
    cols = ([("x", g.means[:, 0]), ("y", g.means[:, 1]), ("z", g.means[:, 2])]
            + [(c, np.zeros(n, np.float32)) for c in ("nx", "ny", "nz")]
            + [(f"f_dc_{j}", g.sh[:, 0, j]) for j in range(3)]
            + [(f"f_rest_{j}", rest[:, j]) for j in range(rest.shape[1])]
            + [("opacity", g.opacity_logits)]
            + [(f"scale_{j}", g.log_scales[:, j]) for j in range(3)]
            + [(f"rot_{j}", g.quats_wxyz[:, j]) for j in range(4)])
    arr = np.empty(n, dtype=[(name, "f4") for name, _ in cols])
    for name, val in cols:
        arr[name] = val
    PlyData([PlyElement.describe(arr, "vertex")]).write(str(path))


def read_3dgrut_ckpt(path: str | Path) -> GaussianData:
    """A 3DGRUT checkpoint (`ckpt_last.pt`, threedgrut/model/model.py:120-145). Needs torch and omegaconf."""
    import torch
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    t = lambda key: ck[key].detach().float().cpu().numpy()  # noqa: E731
    means, spec = t("positions"), t("features_specular")
    n = means.shape[0]
    k_rest = spec.shape[1] // 3
    sh = np.concatenate([t("features_albedo").reshape(n, 1, 3), spec.reshape(n, k_rest, 3)], 1)
    conf = ck.get("config")
    render = getattr(conf, "render", None)
    model_conf = getattr(conf, "model", None)
    meta = {"global_step": int(ck.get("global_step", -1)), "n_active_features": int(ck.get("n_active_features", -1))}
    kernel = 2
    if render is not None:
        kernel = int(render.particle_kernel_degree)
        meta.update(method=str(render.method), particle_kernel_min_response=float(render.particle_kernel_min_response),
                    min_transmittance=float(render.min_transmittance))
    if model_conf is not None:
        meta.update(density_activation=str(model_conf.density_activation),
                    scale_activation=str(model_conf.scale_activation))
        if meta["density_activation"] != "sigmoid" or meta["scale_activation"] != "exp":
            raise NotImplementedError(f"activations {meta['density_activation']}/{meta['scale_activation']}")
    return GaussianData(means.astype(np.float32), t("rotation").astype(np.float32), t("scale").astype(np.float32),
                        t("density").reshape(n).astype(np.float32), sh.astype(np.float32),
                        sh_degree_from_count(k_rest + 1), kernel, str(path), meta).check()


def save_npz(path: str | Path, g: GaussianData) -> None:
    import json
    np.savez(path, means=g.means, quats_wxyz=g.quats_wxyz, log_scales=g.log_scales, opacity_logits=g.opacity_logits,
             sh=g.sh, sh_degree=np.int32(g.sh_degree), kernel_degree=np.int32(g.kernel_degree),
             source=np.str_(g.source), meta=np.str_(json.dumps(g.meta)))


def read_npz(path: str | Path) -> GaussianData:
    import json
    z = np.load(path)
    return GaussianData(z["means"], z["quats_wxyz"], z["log_scales"], z["opacity_logits"], z["sh"],
                        int(z["sh_degree"]), int(z["kernel_degree"]), str(z["source"]), json.loads(str(z["meta"]))).check()


def load(path: str | Path) -> GaussianData:
    """Dispatch on the suffix: .ply (INRIA), .pt (3DGRUT checkpoint), .npz (save_npz)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".ply":
        return read_ply(path)
    if suffix == ".pt":
        return read_3dgrut_ckpt(path)
    if suffix == ".npz":
        return read_npz(path)
    raise ValueError(f"unknown splat file type: {path}")


def find_splat(folder: str | Path) -> Path | None:
    """The splat of a recon plugin folder: splat.ply (recon.gsplat), else a 3DGRUT checkpoint or PLY export."""
    folder = Path(folder)
    for pattern in ("splat.ply", "ckpt_last.pt", "**/ckpt_last.pt", "export_last.ply", "**/export_last.ply"):
        hits = sorted(folder.glob(pattern))
        if hits:
            return hits[0]
    return None
