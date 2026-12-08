"""Background providers for the perception lesson (keypoint_data.BackgroundProvider: (rng, H, W) -> uint8 image).

SplatBank serves pre-rendered views of a splat scene (perception_data.py bank). It holds only a file path, so
it pickles cheaply into the data workers of keypoint_data.build_split; numpy and OpenCV are its only needs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class SplatBank:
    """Random view of a splat scene; replaces the sky pixels of the MuJoCo render (seg id -1)."""

    def __init__(self, path: Path, name: str) -> None:
        self.path = str(path)
        self.name = name
        self._bank = None

    def __getstate__(self):
        return {"path": self.path, "name": self.name, "_bank": None}

    def __call__(self, rng: np.random.Generator, height: int, width: int) -> np.ndarray:
        if self._bank is None:
            self._bank = np.load(self.path, mmap_mode="r")
        img = np.array(self._bank[int(rng.integers(len(self._bank)))])
        if img.shape[:2] != (height, width):
            import cv2

            img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
        if rng.random() < 0.5:
            img = img[:, ::-1].copy()
        return img
