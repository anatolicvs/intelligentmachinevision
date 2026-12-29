"""The scene bundle: one folder for each captured scene, one subfolder for each stage and plugin.

Layout (version 1). File names of the capture and simulation stages follow the SpAItial capture
bundle and Proxima-1 export, so a scene can be compared file by file with a commercial result.

    <scene>/manifest.json                    stage records, selected plugin of each stage
    <scene>/capture/                         images/Image_NNNNNN.jpg, cameras/per_frame_intrinsics.json,
                                             cameras/camera_trajectory.json (optional), depth/ (optional)
    <scene>/<stage>/<plugin>/                output of one plugin with result.json; log.txt too, if it ran in
                                             another environment
    <scene>/capture_runs/<plugin>/           result.json and log.txt of a capture plugin

Plugins never write the manifest, and they write only inside their own folder. One exception: the synthetic captures
(capture.synthetic, capture.product) also write the exact scene to <scene>/truth/.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

SCHEMA = "imv.scene_bundle.v1"

# Stages in pipeline order. A stage reads the selected output of the stages before it.
STAGES = (
    "capture",   # phone frames, intrinsics, optional ARKit poses and LiDAR depth
    "poses",     # camera poses and intrinsics when the capture has none, or a refinement
    "metric",    # Sim(3) into a metric, gravity-aligned, +z-up world with the floor at z = 0
    "recon",     # 3D Gaussian splat of the whole scene, trained in the metric world
    "refine",    # generative repair of the splat renders (ArtiFixer) and a splat distilled from them (optional)
    "segment",   # object instances: masks per view and Gaussians per object
    "assets",    # per-object visual meshes, background mesh, convex collision parts
    "physics",   # material, mass, friction per object
    "curate",    # roles Movable, Support, Fixed, Excluded; task roles target and distractor
    "export",    # MuJoCo scene.xml, URDF + scene_layout.json, USD; settle report
    "qualify",   # physical gates of the exported scene: drop, grip, settle; PASS or REWORK (optional)
    "robot",     # robot placed in the scene, cameras (exterior, wrist), task definition
    "demos",     # scripted demonstrations under finger-contact friction only
    "train",     # policy training on the exported scene (PPO of DexRL)
    "eval",      # rollouts of trained policies against the scripted expert, statistics
)


@dataclass
class StageRecord:
    stage: str
    plugin: str
    status: str = "pending"  # pending, running, done, failed
    params: dict = field(default_factory=dict)
    started: float | None = None
    finished: float | None = None
    env: str | None = None
    code: dict = field(default_factory=dict)  # repository commit, upstream pin
    result: dict = field(default_factory=dict)
    error: str | None = None


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2, sort_keys=False)
        f.write("\n")
    os.replace(tmp, path)


class SceneBundle:
    """Paths and the manifest of one scene folder."""

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)

    # -- manifest ----------------------------------------------------------------------------
    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    def create(self, name: str | None = None, meta: dict | None = None) -> "SceneBundle":
        if self.manifest_path.exists():
            raise FileExistsError(self.manifest_path)
        self.root.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(self.manifest_path, {"schema": SCHEMA, "name": name or self.root.name,
                                                "created": time.time(), "meta": meta or {},
                                                "selected": {}, "records": []})
        return self

    def manifest(self) -> dict:
        data = json.loads(self.manifest_path.read_text())
        if data.get("schema") != SCHEMA:
            raise ValueError(f"{self.manifest_path}: schema {data.get('schema')!r}, expected {SCHEMA!r}")
        return data

    def _write(self, data: dict) -> None:
        _atomic_write_json(self.manifest_path, data)

    def add_record(self, rec: StageRecord) -> None:
        data = self.manifest()
        data["records"].append(asdict(rec))
        self._write(data)

    def update_last(self, stage: str, plugin: str, **changes) -> None:
        data = self.manifest()
        for rec in reversed(data["records"]):
            if rec["stage"] == stage and rec["plugin"] == plugin:
                rec.update(changes)
                break
        else:
            raise KeyError(f"no record for {stage}/{plugin}")
        self._write(data)

    def select(self, stage: str, plugin: str) -> None:
        """Make `plugin` the output that later stages read for `stage`."""
        _check_stage(stage)
        data = self.manifest()
        data["selected"][stage] = plugin
        self._write(data)

    def selected(self, stage: str) -> str | None:
        return self.manifest()["selected"].get(stage)

    # -- paths -------------------------------------------------------------------------------
    @property
    def capture_dir(self) -> Path:
        return self.root / "capture"

    def stage_dir(self, stage: str, plugin: str | None = None) -> Path:
        """Output folder of `plugin` for `stage`; without a plugin, the selected one."""
        _check_stage(stage)
        if stage == "capture":
            return self.capture_dir
        if plugin is None:
            plugin = self.selected(stage)
            if plugin is None:
                raise LookupError(f"no plugin selected for stage {stage!r} in {self.root}")
        return self.root / stage / plugin

    def run_dir(self, stage: str, plugin: str) -> Path:
        """Folder for result.json and log.txt of a run. The capture folder stays a clean capture bundle."""
        if stage == "capture":
            return self.root / "capture_runs" / plugin
        return self.stage_dir(stage, plugin)

    def done(self, stage: str, plugin: str | None = None) -> bool:
        data = self.manifest()
        plugin = plugin or data["selected"].get(stage)
        return any(r["stage"] == stage and r["plugin"] == plugin and r["status"] == "done"
                   for r in data["records"])


def _check_stage(stage: str) -> None:
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}, expected one of {STAGES}")
