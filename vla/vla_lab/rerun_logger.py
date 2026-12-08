"""Episode telemetry recorder & 3D Rerun ``.rrd`` exporter for remote macOS viewing.

Exact architectural sibling of ``isaac-sim/lime_lab/rerun_logger.py`` so that
``vla/outputs/**/*.rrd`` files open immediately in the same Rerun web viewer
(``tools/serve_recordings.py`` + ``vla/tools/vla_tunnel.sh`` / ``isaac-sim/tools/macos_tunnel.sh``).

Logs:
  - 3D tabletop workspace, spawn area, KLT bin, and 3D object trajectory
  - 7-DoF Franka arm kinematic chain & TCP trail
  - Multi-camera DROID RGB streams (``wrist_cam``, ``left_cam``, ``right_cam``)
  - Scalar telemetry (gripper open/close command, object height, distance to bin)
  - Optional training loss & evaluation curves.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .sim_env import KLT_BIN_RGB, KLT_BIN_SIZE, OBJECT_CATALOG


def save_vla_episode_bundle(
    trace: Dict[str, Any],
    out_dir: Path,
    name: str,
    summary: Optional[Dict[str, Any]] = None,
    bin_pos: Tuple[float, float] = (0.48, -0.18),
) -> Dict[str, str]:
    """Save portable ``<name>.npz`` (+ optional ``_summary.json`` and direct ``.rrd`` if rerun-sdk exists)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{name}.npz"

    payload: Dict[str, np.ndarray] = {
        "t": np.asarray(trace["t"], dtype=np.float32),
        "states": np.asarray(trace["states"], dtype=np.float32),
        "actions": np.asarray(trace["actions"], dtype=np.float32),
        "tcp_pos": np.asarray(trace["tcp_pos"], dtype=np.float32),
        "link_positions": np.asarray(trace["link_positions"], dtype=np.float32),
        "object_pos": np.asarray(trace["object_pos"], dtype=np.float32),
        "bin_pos": np.asarray(bin_pos, dtype=np.float32),
        "object_key": np.array(str(trace.get("object_key", "apple"))),
        "instruction": np.array(str(trace.get("instruction", "put the object in the bin"))),
    }
    for cam, frames in trace.get("images", {}).items():
        if len(frames) > 0:
            payload[f"cam_{cam}"] = np.asarray(frames, dtype=np.uint8)

    np.savez_compressed(npz_path, **payload)
    outputs = {"npz": str(npz_path)}

    if summary is not None:
        json_path = out_dir / f"{name}_summary.json"
        json_path.write_text(json.dumps(summary, indent=2) + "\n")
        outputs["json"] = str(json_path)

    try:
        rrd_path = out_dir / f"{name}.rrd"
        write_rrd_from_vla_npz(npz_path, rrd_path, app_id=f"vla_{name}")
        outputs["rrd"] = str(rrd_path)
    except ImportError:
        pass
    return outputs


def write_rrd_from_vla_npz(npz_path: Path, rrd_path: Path, app_id: str = "urdf2vla_lab") -> Path:
    """Convert a ``save_vla_episode_bundle`` ``.npz`` into an interactive 3D Rerun ``.rrd``."""
    import rerun as rr

    data = np.load(npz_path)
    t_arr = data["t"]
    states = data["states"]
    actions = data["actions"]
    tcp_pos = data["tcp_pos"]
    links = data["link_positions"]
    obj_pos = data["object_pos"]
    bin_pos = data["bin_pos"]
    obj_key = str(data["object_key"]) if "object_key" in data else "apple"
    obj_spec = OBJECT_CATALOG.get(obj_key, OBJECT_CATALOG["apple"])
    cam_keys = [k for k in data.files if k.startswith("cam_")]

    rr.init(app_id, spawn=False)
    rr.save(str(rrd_path))

    # Static scene: tabletop + KLT bin
    rr.log(
        "world/scene/table",
        rr.Boxes3D(centers=[[0.48, 0.0, -0.025]], half_sizes=[[0.32, 0.48, 0.025]], colors=[[188, 152, 108, 255]]),
        static=True,
    )
    rr.log(
        "world/scene/klt_bin",
        rr.Boxes3D(
            centers=[[float(bin_pos[0]), float(bin_pos[1]), 0.5 * KLT_BIN_SIZE[2]]],
            half_sizes=[[0.5 * KLT_BIN_SIZE[0], 0.5 * KLT_BIN_SIZE[1], 0.5 * KLT_BIN_SIZE[2]]],
            colors=[[*KLT_BIN_RGB, 180]],
        ),
        static=True,
    )

    tcp_trail = []
    obj_trail = []
    scalar_fn = getattr(rr, "Scalars", None) or getattr(rr, "Scalar", None)
    n_arm = states.shape[1] - 1

    for k in range(len(t_arr)):
        rr.set_time("sim_time", duration=float(t_arr[k]))
        tcp_trail.append(tcp_pos[k].tolist())
        obj_trail.append(obj_pos[k].tolist())

        rr.log("world/robot/arm", rr.LineStrips3D([links[k].astype(np.float32)], colors=[[235, 235, 240]], radii=0.014))
        rr.log("world/robot/tcp", rr.Points3D([tcp_pos[k].astype(np.float32)], radii=0.018, colors=[240, 140, 35]))
        rr.log("world/trajectories/tcp", rr.LineStrips3D([np.array(tcp_trail, dtype=np.float32)], colors=[[45, 130, 245]]))

        rr.log(
            "world/object/current",
            rr.Boxes3D(
                centers=[obj_pos[k].astype(np.float32)],
                half_sizes=[[0.5 * s for s in obj_spec.size]],
                colors=[[*obj_spec.rgb, 255]],
            ),
        )
        rr.log("world/trajectories/object", rr.LineStrips3D([np.array(obj_trail, dtype=np.float32)], colors=[list(obj_spec.rgb)]))

        for ck in cam_keys:
            cam_name = ck.removeprefix("cam_")
            rr.log(f"cameras/{cam_name}", rr.Image(data[ck][k]))

        if scalar_fn is not None:
            rr.log("metrics/gripper_state", scalar_fn(float(states[k, n_arm])))
            rr.log("metrics/gripper_action", scalar_fn(float(actions[k, n_arm])))
            rr.log("metrics/object_z_m", scalar_fn(float(obj_pos[k, 2])))
            dist_bin = float(np.linalg.norm(obj_pos[k, :2] - bin_pos))
            rr.log("metrics/object_to_bin_m", scalar_fn(dist_bin))

    return rrd_path
