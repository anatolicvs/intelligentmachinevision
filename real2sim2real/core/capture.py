"""Read and write a phone capture in the capture bundle layout of the SpAItial API.

Layout (https://docs.spaitial.ai/api/capture/bundle-spec, section "ZIP archive layout"):

    images/Image_000001.jpg ...            1-indexed, 6 digits, no gaps, identical size
    cameras/per_frame_intrinsics.json      frame_count, width_px, height_px, fx_px[], fy_px[], cx_px[], cy_px[]
    cameras/camera_trajectory.json         optional: frame_count row-major 4 x 4 camera_from_world matrices,
                                           OpenCV camera axes, metres (ARKit world, +Y up with gravity alignment)
    cameras/orientation.json               optional: {"orientation": "identity"}

Extension of this testbed: depth/Depth_000001.png, 16-bit millimetres,
0 = no measurement, at any resolution (a phone LiDAR gives 256 x 192).
"""
from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import frames as F

IMAGE_RE = re.compile(r"^Image_(\d{6})\.jpg$")


@dataclass
class Capture:
    root: Path
    image_paths: list[Path]
    width: int
    height: int
    K: np.ndarray                        # (n, 3, 3)
    camera_from_world: np.ndarray | None  # (n, 4, 4) OpenCV axes, capture world, metres
    depth_paths: list[Path] | None

    @property
    def n(self) -> int:
        return len(self.image_paths)

    def world_from_camera(self) -> np.ndarray:
        if self.camera_from_world is None:
            raise ValueError("capture has no camera trajectory")
        return F.invert_rigid(self.camera_from_world)

    def image(self, i: int) -> np.ndarray:
        from PIL import Image
        return np.asarray(Image.open(self.image_paths[i]).convert("RGB"))

    def depth_m(self, i: int) -> np.ndarray:
        from PIL import Image
        if not self.depth_paths:
            raise ValueError("capture has no depth")
        return np.asarray(Image.open(self.depth_paths[i]), dtype=np.float32) / 1000.0


def exif_capture_time(t):
    """EXIF block with the capture time of one frame, as the SpAItial API reads it: DateTimeOriginal,
    SubSecTimeOriginal (milliseconds) and OffsetTimeOriginal in the Exif IFD, Orientation 1 in IFD0.
    t: a timezone-aware datetime.datetime."""
    from PIL import Image
    off = t.utcoffset()
    if off is None:
        raise ValueError("the capture time needs a time zone")
    minutes = int(off.total_seconds() // 60)
    exif = Image.Exif()
    exif[0x0112] = 1  # Orientation: pixels stored upright
    ifd = exif.get_ifd(0x8769)
    ifd[0x9003] = t.strftime("%Y:%m:%d %H:%M:%S")  # DateTimeOriginal
    ifd[0x9291] = f"{t.microsecond // 1000:03d}"  # SubSecTimeOriginal
    ifd[0x9011] = f"{'+' if minutes >= 0 else '-'}{abs(minutes) // 60:02d}:{abs(minutes) % 60:02d}"  # OffsetTimeOriginal
    return exif


def clear(out: str | Path) -> None:
    """Remove the files of an earlier capture. Without this, a second run with fewer photos keeps some old ones."""
    for pattern in ("images/Image_*", "depth/Depth_*", "cameras/*.json"):
        for old in Path(out).glob(pattern):
            old.unlink()


def write(out: str | Path, images, K, camera_from_world=None, depth_m=None, jpeg_quality: int = 95,
          timestamps=None, orientation: str | None = "identity") -> Path:
    """Write a capture bundle. K: (3, 3) or (n, 3, 3). camera_from_world: (n, 4, 4) or None.
    timestamps: n timezone-aware datetimes, strictly increasing, written to EXIF (the API needs them).
    orientation: value of cameras/orientation.json; None writes no file."""
    from PIL import Image
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "cameras").mkdir(parents=True, exist_ok=True)
    images = list(images)
    clear(out)
    n = len(images)
    h, w = np.asarray(images[0]).shape[:2]
    K = np.broadcast_to(np.asarray(K, float), (n, 3, 3))
    if timestamps is not None:
        timestamps = list(timestamps)
        if len(timestamps) != n or any(b <= a for a, b in zip(timestamps, timestamps[1:])):
            raise ValueError("timestamps must be n strictly increasing datetimes")
    for i, im in enumerate(images, start=1):
        im = np.asarray(im)
        if im.shape[:2] != (h, w):
            raise ValueError(f"frame {i} has size {im.shape[:2]}, frame 1 has {(h, w)}")
        extra = {} if timestamps is None else {"exif": exif_capture_time(timestamps[i - 1])}
        Image.fromarray(im).save(out / "images" / f"Image_{i:06d}.jpg", quality=jpeg_quality, **extra)
    intr = {"frame_count": n, "width_px": int(w), "height_px": int(h),
            "fx_px": K[:, 0, 0].tolist(), "fy_px": K[:, 1, 1].tolist(),
            "cx_px": K[:, 0, 2].tolist(), "cy_px": K[:, 1, 2].tolist()}
    (out / "cameras" / "per_frame_intrinsics.json").write_text(json.dumps(intr, indent=1) + "\n")
    if orientation is not None:
        (out / "cameras" / "orientation.json").write_text(json.dumps({"orientation": orientation}) + "\n")
    if camera_from_world is not None:
        T = np.asarray(camera_from_world, float)
        if T.shape != (n, 4, 4):
            raise ValueError(f"camera_from_world has shape {T.shape}, expected {(n, 4, 4)}")
        (out / "cameras" / "camera_trajectory.json").write_text(json.dumps(T.tolist()) + "\n")
    if depth_m is not None:
        (out / "depth").mkdir(exist_ok=True)
        for i, d in enumerate(depth_m, start=1):
            mm = np.where(np.isfinite(d) & (d > 0) & (d < 65.535), np.round(np.asarray(d) * 1000.0), 0)
            Image.fromarray(mm.astype(np.uint16)).save(out / "depth" / f"Depth_{i:06d}.png")
    return out


def read(path: str | Path, extract_to: str | Path | None = None) -> Capture:
    """Read a capture bundle folder (or a ZIP, extracted to `extract_to`). Checks names and counts, not image sizes."""
    path = Path(path)
    if path.suffix == ".zip":
        if extract_to is None:
            raise ValueError("a ZIP needs extract_to")
        _safe_extract(path, Path(extract_to))
        path = Path(extract_to)
        if not (path / "images").is_dir():  # ZIP with one top folder
            subs = [p for p in path.iterdir() if p.is_dir()]
            if len(subs) == 1:
                path = subs[0]
    names = sorted(p.name for p in (path / "images").iterdir() if p.suffix.lower() == ".jpg")
    idx = []
    for name in names:
        m = IMAGE_RE.match(name)
        if not m:
            raise ValueError(f"image name {name!r} does not match Image_NNNNNN.jpg")
        idx.append(int(m.group(1)))
    if idx != list(range(1, len(idx) + 1)):
        raise ValueError("images must be numbered 1, 2, 3 ... without gaps")
    intr = json.loads((path / "cameras" / "per_frame_intrinsics.json").read_text())
    n = intr["frame_count"]
    if n != len(idx):
        raise ValueError(f"frame_count {n} but {len(idx)} images")
    for key in ("fx_px", "fy_px", "cx_px", "cy_px"):
        if len(intr[key]) != n:
            raise ValueError(f"{key} has {len(intr[key])} values, expected {n}")
    K = np.zeros((n, 3, 3))
    K[:, 0, 0], K[:, 1, 1] = intr["fx_px"], intr["fy_px"]
    K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = intr["cx_px"], intr["cy_px"], 1.0
    traj_path = path / "cameras" / "camera_trajectory.json"
    T = None
    if traj_path.exists():
        T = _parse_trajectory(json.loads(traj_path.read_text()), n)
    depth_dir = path / "depth"
    depth = sorted(depth_dir.glob("Depth_*.png")) if depth_dir.is_dir() else None
    if depth is not None and len(depth) != n:
        raise ValueError(f"{len(depth)} depth maps for {n} images")
    return Capture(path, [path / "images" / nm for nm in names], int(intr["width_px"]),
                   int(intr["height_px"]), K, T, depth or None)


def _parse_trajectory(raw, n: int) -> np.ndarray:
    """A list of n matrices, each 4 x 4 nested or 16 flat numbers, row-major."""
    if isinstance(raw, dict):  # tolerate a wrapper object with one list inside
        lists = [v for v in raw.values() if isinstance(v, list)]
        if len(lists) != 1:
            raise ValueError("camera_trajectory.json: expected one list of matrices")
        raw = lists[0]
    T = np.asarray(raw, float)
    if T.shape == (n, 16):
        T = T.reshape(n, 4, 4)
    if T.shape != (n, 4, 4):
        raise ValueError(f"camera_trajectory.json has shape {T.shape}, expected ({n}, 4, 4)")
    R = T[:, :3, :3]
    if not np.allclose(R @ np.swapaxes(R, 1, 2), np.eye(3), atol=1e-4):
        raise ValueError("camera_trajectory.json: rotation part is not orthonormal")
    if not np.allclose(T[:, 3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("camera_trajectory.json: last row is not 0 0 0 1")
    return T


def _safe_extract(zip_path: Path, dest: Path) -> None:
    """Extract a ZIP and refuse absolute paths, '..' segments and links (the archive rules of the API)."""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(f"unsafe path in ZIP: {name!r}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"link in ZIP: {name!r}")
        z.extractall(dest)
