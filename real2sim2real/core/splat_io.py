"""Splat files: the INRIA 3DGS PLY of the reconstruction and its SPZ copy.

The testbed world is x right, y front, z up: SPZ calls it RFU. The PLY holds no axis tag, so the
SPZ writer gets the axes from us (section on coordinates). The PLY is
loaded without conversion, then packed from RFU; SPZ stores RUB internally and rotates the
spherical harmonics on the way.
"""
from __future__ import annotations

from pathlib import Path


def ply_to_spz(ply: str | Path, spz_path: str | Path, antialiased: bool = False) -> dict:
    import spz
    cloud = spz.load_splat_from_ply(str(ply), spz.UnpackOptions())
    cloud.antialiased = antialiased
    opts = spz.PackOptions()
    opts.from_coord = spz.RFU
    if not spz.save_spz(cloud, opts, str(spz_path)):
        raise RuntimeError(f"SPZ write failed: {spz_path}")
    return {"points": int(cloud.num_points), "sh_degree": int(cloud.sh_degree),
            "ply_bytes": Path(ply).stat().st_size, "spz_bytes": Path(spz_path).stat().st_size}


def load_spz_rfu(spz_path: str | Path):
    import spz
    opts = spz.UnpackOptions()
    opts.to_coord = spz.RFU
    return spz.load_spz(str(spz_path), opts)


def spz_to_npz(spz_path: str | Path, npz_path: str | Path) -> dict:
    """Raw arrays of an SPZ file, without axis conversion (UNSPECIFIED: the frame its writer used).

    Output (npz): means (n, 3), scales (n, 3, log), quats (n, 4, w x y z), opacities (n, logit),
    sh0 (n, 1, 3) and shN (n, k - 1, 3) spherical harmonics, sh_degree, antialiased. SPZ stores the
    quaternion as x y z w and the SH rest coefficient-major with the colour channel inner.
    """
    import numpy as np
    import spz
    c = spz.load_spz(str(spz_path), spz.UnpackOptions())
    n, deg = int(c.num_points), int(c.sh_degree)
    q = np.asarray(c.rotations, np.float32).reshape(n, 4)
    rest = np.asarray(c.sh, np.float32).reshape(n, (deg + 1) ** 2 - 1, 3)
    arrays = {"means": np.asarray(c.positions, np.float32).reshape(n, 3),
              "scales": np.asarray(c.scales, np.float32).reshape(n, 3),
              "quats": q[:, [3, 0, 1, 2]], "opacities": np.asarray(c.alphas, np.float32).reshape(n),
              "sh0": np.asarray(c.colors, np.float32).reshape(n, 1, 3), "shN": rest,
              "sh_degree": np.int32(deg), "antialiased": np.bool_(c.antialiased)}
    np.savez(npz_path, **arrays)
    return {"points": n, "sh_degree": deg, "antialiased": bool(c.antialiased)}
