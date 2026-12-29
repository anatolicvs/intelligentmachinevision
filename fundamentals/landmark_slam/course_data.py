"""Read and write the landmark data format of the Freiburg sheet 09 framework (Python 3 port).

Format of `world.dat`: one line `id x y` per landmark (read_data.py:15).
Format of `sensor_data.dat`: an `ODOMETRY rot1 trans rot2` line, then one `SENSOR id range bearing` line
for each reading of that step (read_data.py:50-69).

Port changes, all ours:
- The original returns a dict keyed by `(timestep, 'odometry')` and `(timestep, 'sensor')`.
  Here one `Step` object holds both, and the arrays are NumPy arrays.
- The original re-binds the sensor dict on every line (read_data.py:58 and :71). The net effect is that
  step k holds the readings after odometry line k. This port builds the same pairing directly.
- `write_world`, `write_sensor_data` and `write_ground_truth` are new. The simulator uses them.
- The fastslam.py of the course uses the Python 2 `print` statement (:181, :184) and `/` as integer division
  (:194). The port does not need them: `fastslam.py` in this folder is a new program.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._repo import REPO_ROOT

# IMV_SOURCES: local copies of course material that this repository may not hold (default ~/imv_sources).
SOURCES = Path(os.environ.get("IMV_SOURCES", "~/imv_sources")).expanduser()
COURSE_DATA_DIR = SOURCES / "freiburg_ss23/extracted/fastSLAM_framework/data"


@dataclass
class Step:
    """One time step: odometry (rot1, trans, rot2), then the readings taken after the motion."""

    odometry: np.ndarray  # shape (3,)
    ids: np.ndarray  # shape (k,), landmark ids as in the file (1-based in the course data)
    z: np.ndarray  # shape (k, 2): range [m], bearing [rad]


def read_world(path: str | Path) -> dict[int, np.ndarray]:
    """Landmark id -> position. Port of read_data.py:1-17."""
    landmarks: dict[int, np.ndarray] = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if parts:
            landmarks[int(parts[0])] = np.array([float(parts[1]), float(parts[2])])
    return landmarks


def read_sensor_data(path: str | Path) -> list[Step]:
    """List of steps. Port of read_data.py:19-73."""
    steps: list[Step] = []
    ids: list[int] = []
    zs: list[tuple[float, float]] = []
    odo = None
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "ODOMETRY":
            if odo is not None:
                steps.append(_step(odo, ids, zs))
            odo = np.array([float(v) for v in parts[1:4]])
            ids, zs = [], []
        elif parts[0] == "SENSOR":
            ids.append(int(parts[1]))
            zs.append((float(parts[2]), float(parts[3])))
    if odo is not None:
        steps.append(_step(odo, ids, zs))
    return steps


def _step(odo, ids, zs) -> Step:
    return Step(odo, np.array(ids, dtype=int), np.array(zs, dtype=float).reshape(-1, 2))


def write_world(path: str | Path, landmarks: np.ndarray, first_id: int = 1) -> None:
    """Write landmarks of shape (M, 2) in the world.dat format, ids from `first_id`."""
    lines = [f"{i + first_id} {float(x)!r} {float(y)!r}" for i, (x, y) in enumerate(np.asarray(landmarks, dtype=float))]
    Path(path).write_text("\n".join(lines) + "\n")


def write_sensor_data(path: str | Path, steps: list[Step]) -> None:
    """Write steps in the sensor_data.dat format."""
    out = []
    for s in steps:
        out.append("ODOMETRY " + " ".join(repr(float(v)) for v in s.odometry))
        for i, (r, b) in zip(s.ids, s.z):
            out.append(f"SENSOR {int(i)} {float(r)!r} {float(b)!r}")
    Path(path).write_text("\n".join(out) + "\n")


def write_ground_truth(path: str | Path, poses: np.ndarray) -> None:
    """Ours: `POSE x y theta` per step, starting with the start pose. The course data has no such file."""
    Path(path).write_text("".join(f"POSE {float(x)!r} {float(y)!r} {float(t)!r}\n" for x, y, t in np.asarray(poses, dtype=float)))


def read_ground_truth(path: str | Path) -> np.ndarray:
    rows = [line.split()[1:4] for line in Path(path).read_text().splitlines() if line.startswith("POSE")]
    return np.array(rows, dtype=float)


def load_course(data_dir: str | Path = COURSE_DATA_DIR) -> tuple[np.ndarray, list[Step]]:
    """Landmarks as an (M, 2) array in id order (ids 1..M) and the steps, ids changed to 0-based."""
    data_dir = Path(data_dir)
    world = read_world(data_dir / "world.dat")
    ids = sorted(world)
    if ids != list(range(1, len(ids) + 1)):
        raise ValueError(f"expected landmark ids 1..M, got {ids}")
    landmarks = np.array([world[i] for i in ids])
    steps = read_sensor_data(data_dir / "sensor_data.dat")
    for s in steps:
        s.ids = s.ids - 1
    return landmarks, steps


def course_data_available(data_dir: str | Path = COURSE_DATA_DIR) -> bool:
    d = Path(data_dir)
    return (d / "world.dat").is_file() and (d / "sensor_data.dat").is_file()
