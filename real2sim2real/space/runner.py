"""The scenes of the Space and one scripted episode in each of them, with a chosen finger friction."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..plugins import robot_openarm as P
from ..robots import tidybot as T

PAD_OWN = (0.7, 0.6, 0.7, 0.6)   # TidyBot: friction of T.PADS in the MuJoCo Menagerie model
JITTER_M = 0.03                  # OpenArm: how far a new layout moves the target


@dataclass(frozen=True)
class Scene:
    key: str             # folder name on the page
    repo: str
    revision: str
    folder: str
    robot: str
    friction: float      # sliding friction of the robot's own fingers


_TABLETOP = ("anatolicvs/r2s-tabletop-scene", "5e4ab247f08053b035508f831563053f81f79216")
_OPENARM = ("anatolicvs/openarm-r2s-scenes", "a96a337bcddee44bde88b5a423ad82d9f6904fc6")
SCENES = {
    "TidyBot: put the red tin on the green disk": Scene("tidybot", *_TABLETOP, "robot/robot.tidybot", "tidybot", 0.7),
    "OpenArm: lift the red tin": Scene("openarm", *_OPENARM, "truth/robot.openarm", "openarm", 1.0),
    "OpenArm: lift the red tin, scene rebuilt from a video":
        Scene("openarm_video", *_OPENARM, "video/robot.openarm", "openarm", 1.0),
}
ENVS: dict[str, T.TidyBotEnv] = {}


def scene_dir(scene: Scene) -> Path:
    """The robot scene folder, from the pinned public dataset or from the copy in R2S_SPACE_DATA."""
    local = os.environ.get("R2S_SPACE_DATA")
    if local:
        return Path(local) / scene.repo.split("/")[-1] / scene.folder
    from huggingface_hub import snapshot_download
    root = snapshot_download(scene.repo, repo_type="dataset", revision=scene.revision, allow_patterns=[f"{scene.folder}/**"])
    return Path(root) / scene.folder


def simulate(name: str, seed: int, friction: float) -> dict:
    """One scripted episode of the lesson code. The friction of all finger geoms scales together."""
    scene, folder = SCENES[name], scene_dir(SCENES[name])
    if scene.robot == "openarm":
        return P.run_episode(folder, seed, 0.0 if seed == 0 else JITTER_M, friction)
    if name not in ENVS:
        task = json.loads((folder / "task.json").read_text())
        ENVS[name] = T.TidyBotEnv(folder / task["scene_xml"], T.Task.from_json(task))
    env = ENVS[name]
    for pad, own in zip(T.PADS, PAD_OWN, strict=True):
        env.m.geom_friction[env.m.geom(T.PREFIX + pad).id, 0] = own * friction / scene.friction
    return T.run_episode(env, seed)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % range of the true success rate after k successes in n tries."""
    p, den = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / den, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(max(0.0, mid - half)), float(min(1.0, mid + half))
