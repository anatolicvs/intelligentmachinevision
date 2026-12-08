"""Read a COLMAP sparse model (cameras.bin, images.bin, points3D.bin) into NumPy arrays.

Own reader of the binary format of the COLMAP documentation (https://colmap.github.io/format.html,
"Binary File Format"). COLMAP stores the world-to-camera pose of each image: X_cam = R(q) X_world + t,
with q = (qw, qx, qy, qz) and the OpenCV camera axes (x right, y down, z forward).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Camera model id -> (name, number of parameters), from the COLMAP source file src/colmap/sensor/models.h.
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


@dataclass
class Camera:
    model: str
    width: int
    height: int
    params: np.ndarray

    def K(self) -> np.ndarray:
        """Pinhole matrix (distortion ignored). COLMAP pixel centres sit at integer + 0.5."""
        p = self.params
        if self.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
            fx = fy = p[0]
            cx, cy = p[1], p[2]
        else:
            fx, fy, cx, cy = p[:4]
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


@dataclass
class SparseModel:
    cameras: dict  # camera id -> Camera
    names: list  # image file names, sorted by name
    cam_ids: np.ndarray  # (n,) camera id of each image
    R: np.ndarray  # (n, 3, 3) world -> camera rotation
    t: np.ndarray  # (n, 3) world -> camera translation
    points: np.ndarray  # (m, 3) 3D points
    colors: np.ndarray  # (m, 3) uint8

    def centers(self) -> np.ndarray:
        """Camera centres in the world: C = -R^T t."""
        return -np.einsum("nji,nj->ni", self.R, self.t)


def qvec_to_rotmat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ])


def rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z), w >= 0, of a rotation matrix (inverse of qvec_to_rotmat)."""
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(np.asarray(R)).as_quat()
    q = np.array([w, x, y, z])
    return q if w >= 0 else -q


def _read(f, fmt):
    size = struct.calcsize("<" + fmt)
    return struct.unpack("<" + fmt, f.read(size))


def read_cameras(path: Path) -> dict:
    cams = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            cid, mid, w, h = _read(f, "iiQQ")
            name, npar = CAMERA_MODELS[mid]
            params = np.array(_read(f, "d" * npar))
            cams[cid] = Camera(name, int(w), int(h), params)
    return cams


def read_images(path: Path):
    rows = []
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            _img_id, qw, qx, qy, qz, tx, ty, tz, cid = _read(f, "idddddddi")
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            (npts,) = _read(f, "Q")
            f.seek(npts * 24, 1)  # x, y (double) and point3D id (int64) per 2D point
            rows.append((name.decode(), cid, qvec_to_rotmat((qw, qx, qy, qz)), np.array([tx, ty, tz])))
    rows.sort(key=lambda r: r[0])
    return rows


def read_points(path: Path):
    xyz, rgb = [], []
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            vals = _read(f, "QdddBBBdQ")
            xyz.append(vals[1:4])
            rgb.append(vals[4:7])
            f.seek(vals[8] * 8, 1)  # track: image id (int32) and point2D index (int32)
    return np.array(xyz, dtype=np.float64).reshape(-1, 3), np.array(rgb, dtype=np.uint8).reshape(-1, 3)


def read_sparse(folder: Path) -> SparseModel:
    folder = Path(folder)
    cams = read_cameras(folder / "cameras.bin")
    rows = read_images(folder / "images.bin")
    pts, cols = read_points(folder / "points3D.bin")
    return SparseModel(
        cameras=cams,
        names=[r[0] for r in rows],
        cam_ids=np.array([r[1] for r in rows]),
        R=np.stack([r[2] for r in rows]),
        t=np.stack([r[3] for r in rows]),
        points=pts,
        colors=cols,
    )


def write_sparse(folder: Path, cams: dict, rows: list, points: np.ndarray, colors: np.ndarray) -> None:
    """Write a minimal binary model (no 2D points, no tracks). The tests and the ViPE recipe use it.

    rows: list of (name, camera id, qvec (w, x, y, z), tvec).
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ids = {v[0]: k for k, v in CAMERA_MODELS.items()}
    with open(folder / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for cid, c in cams.items():
            f.write(struct.pack("<iiQQ", cid, ids[c.model], c.width, c.height))
            f.write(struct.pack("<" + "d" * len(c.params), *c.params))
    with open(folder / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(rows)))
        for i, (name, cid, q, t) in enumerate(rows, start=1):
            f.write(struct.pack("<idddddddi", i, *q, *t, cid))
            f.write(name.encode() + b"\x00")
            f.write(struct.pack("<Q", 0))
    with open(folder / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", len(points)))
        for i, (p, c) in enumerate(zip(points, colors), start=1):
            f.write(struct.pack("<QdddBBBdQ", i, *p, *[int(v) for v in c], 0.0, 0))
