"""Stage 2, what the robot SAW: an object detector that makes the mistakes of a real one.

A real detector is never perfect. This one starts from the perfect segmentation of the simulator.
Then it makes five kinds of error on purpose:
1. the position is noisy, and more so for a far object;
2. it sometimes does not report an object that is in view (a miss);
3. it sometimes reports an object that does not exist (a ghost);
4. it sometimes gives the wrong class;
5. the measured size is noisy.

Each detection also has a confidence score, which is lower for far objects and for ghosts.
The error model is ours. It is not from a source. Its numbers are in `DetectorConfig`, those of the score in `Detector`.
One true effect needs no model: the camera sees only the near side of an object ("partial view").
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from perception.object_map.scene import CLASS_NAMES, Observation, SceneObject, back_project, project


@dataclass
class DetectorConfig:
    min_pixels: int = 25  # an object with fewer visible pixels is not detected
    sigma_at_1m: float = 0.020  # position noise at a depth of 1 m [m]; it grows with the square of the depth
    size_sigma: float = 0.004  # noise of the measured size [m]
    miss_at_1m: float = 0.15  # miss probability at a depth of 1 m; it grows with the square of the depth
    wrong_class: float = 0.08  # probability of a wrong class label
    ghost_rate: float = 0.08  # mean number of ghost draws in one frame (Poisson); a draw on a pixel without depth gives none
    ghost_mean_life: float = 2.5  # mean number of frames in which the detector repeats one ghost
    ghost_size: tuple[float, float] = (0.04, 0.09)  # range of the edge length of a ghost [m]


@dataclass
class Detection:
    """One reported object in one frame. The tracker reads the first six fields only."""

    position: np.ndarray  # (3,) center in map coordinates [m]
    size: np.ndarray  # (3,) edge lengths of the axis-aligned bounding box [m]
    class_id: int  # reported class
    confidence: float  # 0 to 1
    depth: float  # distance of the object along the optical axis [m]
    truncated: bool  # the image border cuts the object: the size is too small
    box2d: tuple[float, float, float, float]  # u_min, v_min, u_max, v_max in pixels
    truth_name: str | None = None  # hidden from the tracker: the true object; None for a ghost
    truth_class: int = 0  # hidden from the tracker: the true class; 0 for a ghost


@dataclass
class _Ghost:
    position: np.ndarray
    size: np.ndarray
    class_id: int
    frames_left: int


def position_sigma(depth: float, sigma_at_1m: float) -> float:
    """Standard deviation of the position noise for an object at this depth. Same law as `scenes.add_depth_noise`."""
    return sigma_at_1m * depth**2


def miss_probability(depth: float, miss_at_1m: float) -> float:
    return float(np.clip(miss_at_1m * depth**2, 0.0, 0.9))


class Detector:
    """Call `detect(observation, objects)` one time for each frame. The same seed gives the same errors."""

    def __init__(self, config: DetectorConfig | None = None, seed: int = 0) -> None:
        self.config = config or DetectorConfig()
        self.rng = np.random.default_rng(seed)
        self._ghosts: list[_Ghost] = []

    def detect(self, obs: Observation, objects: list[SceneObject]) -> list[Detection]:
        c, rng = self.config, self.rng
        height, width = obs.depth.shape
        detections = []
        for index, obj in enumerate(objects):
            rows, cols = np.nonzero(obs.object_index == index)
            if len(rows) < c.min_pixels:
                continue  # not in view, or too small in the image
            depth = float(np.median(obs.depth[rows, cols]))
            miss = rng.random() < miss_probability(depth, c.miss_at_1m)
            wrong = rng.random() < c.wrong_class
            noise = rng.normal(0.0, 1.0, 6)  # drawn for each visible object: a miss does not shift the random stream
            score = rng.normal(0.95 - 0.25 * depth**2, 0.05)
            other = int(rng.choice([k for k in CLASS_NAMES if k != obj.class_id]))
            if miss:
                continue
            # The 3D points of the visible side of the object, and the box around them.
            points = back_project(cols + 0.5, rows + 0.5, obs.depth[rows, cols], obs.intrinsic, obs.rotation,
                                  obs.position)
            low, high = points.min(axis=0), points.max(axis=0)
            box = (float(cols.min()), float(rows.min()), float(cols.max() + 1), float(rows.max() + 1))
            truncated = box[0] <= 0 or box[1] <= 0 or box[2] >= width or box[3] >= height
            detections.append(Detection(
                position=0.5 * (low + high) + noise[:3] * position_sigma(depth, c.sigma_at_1m),
                size=np.maximum(high - low + noise[3:] * c.size_sigma, 0.01),
                class_id=other if wrong else obj.class_id,
                confidence=float(np.clip(score * (0.7 if wrong else 1.0), 0.05, 0.99)),
                depth=depth, truncated=truncated, box2d=box, truth_name=obj.name, truth_class=obj.class_id))
        detections.extend(self._ghost_detections(obs))
        return detections

    def _ghost_detections(self, obs: Observation) -> list[Detection]:
        """A ghost sits on a surface that the camera sees. The detector repeats it for some frames."""
        c, rng = self.config, self.rng
        height, width = obs.depth.shape
        for _ in range(rng.poisson(c.ghost_rate)):
            row, col = int(rng.integers(height)), int(rng.integers(width))
            size = rng.uniform(*c.ghost_size, 3)
            life = int(rng.geometric(1.0 / c.ghost_mean_life))
            class_id = int(rng.choice(list(CLASS_NAMES)))
            if obs.depth[row, col] <= 0.0:
                continue  # the pixel shows no surface
            foot = back_project(col + 0.5, row + 0.5, obs.depth[row, col], obs.intrinsic, obs.rotation, obs.position)
            self._ghosts.append(_Ghost(foot + [0.0, 0.0, 0.5 * size[2]], size, class_id, life))
        detections = []
        for ghost in self._ghosts:
            ghost.frames_left -= 1
            u, v, depth = project(ghost.position, obs.intrinsic, obs.rotation, obs.position)
            u, v, depth = float(u[0]), float(v[0]), float(depth[0])
            noise = rng.normal(0.0, 1.0, 3)
            score = rng.uniform(0.30, 0.70)
            if depth <= 0.05 or not (0 <= u < width and 0 <= v < height):
                continue  # the ghost is not in view in this frame
            half = 0.5 * obs.intrinsic[0] * float(ghost.size.max()) / depth  # half of the box edge in pixels
            box = (max(u - half, 0.0), max(v - half, 0.0), min(u + half, width), min(v + half, height))
            detections.append(Detection(
                position=ghost.position + noise * position_sigma(depth, c.sigma_at_1m), size=ghost.size.copy(),
                class_id=ghost.class_id, confidence=float(score), depth=depth, truncated=False, box2d=box))
        self._ghosts = [g for g in self._ghosts if g.frames_left > 0]
        return detections


def detection_mask(obs: Observation, objects: list[SceneObject], detections: list[Detection]) -> np.ndarray:
    """The segmentation image that the detector reports: the reported class id for each pixel, 0 for "no object".

    A missed object leaves no pixel. A wrong class paints the object with the wrong id. A ghost paints its 2D box.
    """
    mask = np.zeros(obs.depth.shape, dtype=np.uint8)
    index_of = {o.name: i for i, o in enumerate(objects)}
    for det in detections:  # ghosts first: a true object in front stays visible
        if det.truth_name is None:
            u0, v0, u1, v1 = (int(round(x)) for x in det.box2d)
            mask[v0:v1, u0:u1] = det.class_id
    for det in detections:
        if det.truth_name is not None:
            mask[obs.object_index == index_of[det.truth_name]] = det.class_id
    return mask
