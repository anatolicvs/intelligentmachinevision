"""Read and write COLMAP binary models (cameras.bin, images.bin, points3D.bin) with the standard library.

The format follows the COLMAP documentation (https://colmap.github.io/format.html, "Binary File Format")
and `scripts/python/read_write_model.py` of COLMAP (BSD-3). Own code: no third-party copy.

Only the parts that the 3DGRUT and ArtiFixer plugins need: PINHOLE and SIMPLE_PINHOLE cameras, image poses
(qvec w x y z, tvec of camera_from_world, OpenCV axes), and a point cloud without tracks. The 2D points of an
image are skipped on read and written empty.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# COLMAP camera model id -> (name, number of parameters)
CAMERA_MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
                 4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8)}


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    def K(self) -> np.ndarray:
        """3 x 3 intrinsics of a pinhole model (SIMPLE_PINHOLE or PINHOLE)."""
        p = self.params
        if self.model == "SIMPLE_PINHOLE":
            fx = fy = p[0]
            cx, cy = p[1], p[2]
        elif self.model == "PINHOLE":
            fx, fy, cx, cy = p[:4]
        else:
            raise ValueError(f"camera {self.id}: model {self.model} is not a pinhole model")
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


@dataclass
class Image:
    id: int
    qvec: np.ndarray   # w, x, y, z of the rotation camera_from_world
    tvec: np.ndarray   # translation camera_from_world
    camera_id: int
    name: str

    def camera_from_world(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = qvec_to_rotmat(self.qvec)
        T[:3, 3] = self.tvec
        return T

    def centre(self) -> np.ndarray:
        R = qvec_to_rotmat(self.qvec)
        return -R.T @ self.tvec


def qvec_to_rotmat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def rotmat_to_qvec(R) -> np.ndarray:
    """Unit quaternion (w, x, y, z) with w >= 0 of a rotation matrix (Shepperd's method)."""
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def _read(f, fmt: str):
    size = struct.calcsize("<" + fmt)
    return struct.unpack("<" + fmt, f.read(size))


def read_cameras(path: Path) -> dict[int, Camera]:
    cams = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            cid, model_id, w, h = _read(f, "iiQQ")
            name, npar = CAMERA_MODELS[model_id]
            params = np.array(_read(f, "d" * npar))
            cams[cid] = Camera(cid, name, int(w), int(h), params)
    return cams


def read_images(path: Path) -> list[Image]:
    """Images in file order. The 2D points are skipped (24 bytes each: x, y as double, point3D id as int64)."""
    out = []
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = _read(f, "idddddddi")
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            (npts,) = _read(f, "Q")
            f.seek(24 * npts, 1)
            out.append(Image(iid, np.array([qw, qx, qy, qz]), np.array([tx, ty, tz]), cid, name.decode()))
    return out


def write_cameras(path: Path, cams: list[Camera]) -> None:
    ids = {v[0]: k for k, v in CAMERA_MODELS.items()}
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for c in cams:
            f.write(struct.pack("<iiQQ", c.id, ids[c.model], c.width, c.height))
            f.write(struct.pack("<" + "d" * len(c.params), *map(float, c.params)))


def write_images(path: Path, images: list[Image]) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(images)))
        for im in images:
            f.write(struct.pack("<idddddddi", im.id, *map(float, im.qvec), *map(float, im.tvec), im.camera_id))
            f.write(im.name.encode() + b"\x00")
            f.write(struct.pack("<Q", 0))


def write_points3d(path: Path, xyz: np.ndarray, rgb: np.ndarray, error: np.ndarray | None = None) -> None:
    """Points without tracks: id, xyz (double), rgb (uint8), error (double), track length 0."""
    xyz = np.asarray(xyz, float)
    rgb = np.clip(np.asarray(rgb), 0, 255).astype(np.uint8)
    err = np.zeros(len(xyz)) if error is None else np.asarray(error, float)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(xyz)))
        for k in range(len(xyz)):
            f.write(struct.pack("<QdddBBBdQ", k + 1, *xyz[k], *rgb[k].tolist(), err[k], 0))


def read_points3d(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """xyz (n, 3) and rgb (n, 3) of a points3D.bin; tracks are skipped (8 bytes per element)."""
    xyz, rgb = [], []
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            _pid, x, y, z, r, g, b, _e, tl = _read(f, "QdddBBBdQ")
            f.seek(8 * tl, 1)
            xyz.append((x, y, z))
            rgb.append((r, g, b))
    return np.array(xyz, float).reshape(-1, 3), np.array(rgb, np.uint8).reshape(-1, 3)
