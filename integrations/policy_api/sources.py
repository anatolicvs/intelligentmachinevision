# SPDX-License-Identifier: Apache-2.0
"""Frame sources: one camera stream from any local video file, several video files, or a list of image files.

Ingestion (frames.py) and the streaming client (client.py) read frames only through `Source`, so a new
stream needs no code change: give a JSON file with a list of sources.

    [{"name": "site_a", "machine": "wheel_loader", "paths": ["a.mp4", "b.mp4"]},
     {"name": "site_b", "machine": "excavator", "paths": ["f/0001.png", "f/0002.png"], "fps": 10}]

`paths` play one after the other as one stream. An optional `test_blocks` ([[t0, t1], ...] in s) marks test frames. A video gives its own frame rate unless `fps` is set; a list
of images needs `fps`. A relative path is relative to the JSON file. `machine` names a work cycle of pins.PHASES.
Without a JSON file the sources are the two pinned videos of pins.VIDEOS.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import numpy as np

from integrations.policy_api import pins

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclasses.dataclass(frozen=True)
class Source:
    name: str
    machine: str
    paths: tuple[pathlib.Path, ...]
    fps: float | None = None
    test_blocks: tuple[tuple[float, float], ...] = ()   # time blocks (s) of the test split; the rest is train

    def __post_init__(self):
        if self.machine not in pins.PHASES:
            raise ValueError(f"{self.name}: machine {self.machine!r} is not one of {sorted(pins.PHASES)}")
        if not self.paths:
            raise ValueError(f"{self.name}: no paths")
        if self.is_images and not self.fps:
            raise ValueError(f"{self.name}: a list of images needs fps")

    @property
    def is_images(self) -> bool:
        return all(p.suffix.lower() in IMAGE_SUFFIXES for p in self.paths)

    def rate(self) -> float:
        """Frames per second of the stream: `fps` if set, else the rate of the first video."""
        if self.fps:
            return float(self.fps)
        import av

        with av.open(str(self.paths[0])) as c:
            return float(c.streams.video[0].average_rate)

    def frames(self, size: tuple[int, int] | None = None):
        """Yield (index, time in s, RGB uint8 array) over all paths; time = index / rate."""
        rate = self.rate()
        i = 0
        for path in self.paths:
            if path.suffix.lower() in IMAGE_SUFFIXES:
                from PIL import Image

                im = Image.open(path).convert("RGB")
                if size is not None and im.size != tuple(size):
                    im = im.resize(size, Image.BILINEAR)
                yield i, i / rate, np.asarray(im)
                i += 1
                continue
            import av

            with av.open(str(path)) as c:
                s = c.streams.video[0]
                s.thread_type = "AUTO"
                for fr in c.decode(s):
                    if size is not None:
                        fr = fr.reformat(width=size[0], height=size[1])
                    yield i, i / rate, fr.to_ndarray(format="rgb24")
                    i += 1


def default_sources() -> list[Source]:
    return [Source(name, spec["machine"], (pins.VIDEO_DIR / f"{name}.mp4",),
                   test_blocks=tuple(tuple(b) for b in pins.TEST_BLOCKS.get(name, ())))
            for name, spec in pins.VIDEOS.items()]


def site_video_source(path: str | pathlib.Path, machine: str = "bulldozer", name: str = "bulldozer",
                      test_blocks: tuple[tuple[float, float], ...] = ((40.0, 60.0),)) -> Source:
    """One local site video (for example a clip of pins.EXTERNAL_SITE_VIDEO) as a Source."""
    return Source(name, machine, (pathlib.Path(path),), test_blocks=test_blocks)


def load_sources(path: str | pathlib.Path | None) -> list[Source]:
    """The sources of a JSON file, or the pinned videos when path is None."""
    if path is None:
        return default_sources()
    path = pathlib.Path(path)
    out = []
    for e in json.loads(path.read_text()):
        paths = tuple((path.parent / p) if not pathlib.Path(p).is_absolute() else pathlib.Path(p) for p in e["paths"])
        blocks = tuple(tuple(float(x) for x in b) for b in e.get("test_blocks", ()))
        out.append(Source(e["name"], e["machine"], paths, e.get("fps"), blocks))
    names = [s.name for s in out]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate source names in {path}")
    return out
