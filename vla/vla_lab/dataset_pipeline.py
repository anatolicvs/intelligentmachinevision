"""HDF5 Format v2 -> LeRobot v2.1 + GR00T N1.7 Dataset Pipeline & Chunk Sampler.

Directly reuses upstream pure-Python modules from ``third_party/urdf2vla/src``:
  - ``urdf2vla.gr00t.episodes.hold_tail`` & ``gripper_timing`` (proving why
    appending ``action_horizon - 1`` terminal hold frames fixes ``never_released``!)
  - ``urdf2vla.gr00t.droid`` (``eef_9d``, ``pad_joints``, ``gripper_closed``,
    ``episode_vectors``, ``modality_json`` for DROID 17-D layout)
  - ``urdf2vla.gr00t.modality`` (``modality_json`` & ``modality_config_py`` when
    ``pydantic`` is installed, plus an exact pure-Python equivalent for default pixi).

Writes real HDF5 (``datasets/demos.hdf5`` when ``h5py`` is available) + portable
``.npz`` mirror and LeRobot v2.1 metadata (``meta/info.json``, ``meta/episodes.jsonl``,
``meta/tasks.jsonl``, ``meta/modality.json``, ``meta/urdf2vla.json``, ``meta/stats.json``,
``urdf2vla_modality_<robot>.py``, and ``data/chunk-000/episode_*.parquet`` via
``pyarrow`` when installed).
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from . import UPSTREAM_SRC
from .models import ActionStats

if str(UPSTREAM_SRC) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_SRC))

# Direct reuse of upstream urdf2vla pure-Python GR00T logic!
from urdf2vla.gr00t.droid import (
    DROID_ACTION_HORIZON,
    DROID_JOINTS,
    episode_vectors as droid_episode_vectors,
    modality_json as droid_modality_json,
)
from urdf2vla.gr00t.episodes import EXECUTION_HORIZON, gripper_timing, hold_tail, last_change


# --------------------------------------------------------------------------- Recording Integrity Gates (collect_dataset)


def check_camera_frames_updated(
    frames_by_cam: Dict[str, np.ndarray], states: np.ndarray, motion_thresh_rad: float = 5e-3
) -> Dict[str, object]:
    """Verify no camera froze while robot joints moved (``urdf2vla/sim/collect.py``)."""
    frozen = 0
    for t in range(1, len(states)):
        if float(np.max(np.abs(states[t, :-1] - states[t - 1, :-1]))) > motion_thresh_rad:
            for frames in frames_by_cam.values():
                if np.array_equal(frames[t], frames[t - 1]):
                    frozen += 1
    return {"name": "camera_frames_updated", "ok": frozen == 0, "frozen_frames": frozen}


def check_first_frame_fresh(frames_by_cam: Dict[str, np.ndarray], threshold: float = 4.0) -> Dict[str, object]:
    """Detect stale pre-reset first frame (``urdf2vla/sim/collect.py::_first_frame_jump``)."""
    max_ratio = 0.0
    for frames in frames_by_cam.values():
        if len(frames) < 6:
            continue
        diffs = [float(np.abs(frames[i].astype(np.float32) - frames[i + 1].astype(np.float32)).mean()) for i in range(5)]
        ratio = diffs[0] / max(float(np.median(diffs[1:])), 0.05)
        max_ratio = max(max_ratio, ratio)
    return {"name": "first_frame_fresh", "ok": max_ratio < threshold, "max_jump_ratio": round(max_ratio, 3)}


# --------------------------------------------------------------------------- HDF5 v2 Writer / Loader


@dataclass
class DemoEpisode:
    states: np.ndarray              # (T, D) float32
    actions: np.ndarray             # (T, D) float32
    tcp_pos: np.ndarray             # (T, 3) float32
    tcp_quat_xyzw: np.ndarray       # (T, 4) float32
    object_pos: np.ndarray          # (T, 3) float32
    images: Dict[str, np.ndarray]   # cam -> (T, H, W, 3) uint8
    object_key: str
    instruction: str
    initial_state: Dict[str, np.ndarray]
    success: bool = True


def save_demos_hdf5(
    episodes: List[DemoEpisode],
    out_path: Path,
    robot_name: str = "franka",
    fps: float = 20.0,
    arm_joint_names: Optional[List[str]] = None,
) -> Path:
    """Save demonstrations in ``urdf2vla`` HDF5 format v2 (with portable ``.npz`` fallback)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_arm = int(episodes[0].states.shape[1] - 1)
    jnames = arm_joint_names or [f"panda_joint{i + 1}" for i in range(n_arm)]
    cam_names = list(episodes[0].images.keys())
    h, w = episodes[0].images[cam_names[0]].shape[1:3]

    vla_interface = {
        "vla_type": "gr00t",
        "control_hz": float(fps),
        "images": [{"key": c, "camera": c, "width": int(w), "height": int(h)} for c in cam_names],
        "state": {
            "groups": [
                {"name": "main_arm", "kind": "joint_position", "joints": jnames, "gripper": None},
                {"name": "main_gripper", "kind": "gripper_scalar", "joints": [], "gripper": "main_gripper"},
            ]
        },
        "action": {
            "groups": [
                {"name": "main_arm", "kind": "joint_position", "joints": jnames, "gripper": None},
                {"name": "main_gripper", "kind": "gripper_scalar", "joints": [], "gripper": "main_gripper"},
            ],
            "type": "joint_position_absolute",
            "label_source": "commanded_joint_target",
            "gripper_threshold": 0.5,
        },
        "language_instruction": "put the object in the bin",
        "embodiment_tag": "new_embodiment",
        "action_horizon": 16,
    }

    try:
        import h5py

        with h5py.File(out_path, "w") as h5:
            data = h5.create_group("data")
            data.attrs["urdf2vla_format"] = 2
            data.attrs["robot_name"] = robot_name
            data.attrs["fps"] = float(fps)
            data.attrs["vla_interface"] = json.dumps(vla_interface)
            data.attrs["total"] = len(episodes)
            for idx, ep in enumerate(episodes):
                g = data.create_group(f"demo_{idx}")
                g.attrs["success"] = bool(ep.success)
                g.attrs["num_samples"] = len(ep.actions)
                g.attrs["object"] = ep.object_key
                g.attrs["language_instruction"] = ep.instruction
                g.create_dataset("obs/state", data=ep.states.astype(np.float32))
                g.create_dataset("obs/tcp_pos", data=ep.tcp_pos.astype(np.float32))
                g.create_dataset("obs/tcp_quat", data=ep.tcp_quat_xyzw.astype(np.float32))
                g.create_dataset("obs/object_pos", data=ep.object_pos.astype(np.float32))
                g.create_dataset("actions", data=ep.actions.astype(np.float32))
                for cam, arr in ep.images.items():
                    g.create_dataset(
                        f"obs/images/{cam}",
                        data=arr.astype(np.uint8),
                        compression="gzip",
                        compression_opts=2,
                    )
                for k, v in ep.initial_state.items():
                    g.create_dataset(f"initial_state/{k}", data=np.asarray(v))
        return out_path
    except ImportError:
        # Portable .npz fallback when h5py is absent (default pixi env)
        npz_path = out_path.with_suffix(".npz")
        payload: Dict[str, object] = {
            "meta_json": np.array(
                json.dumps(
                    {
                        "urdf2vla_format": 2,
                        "robot_name": robot_name,
                        "fps": float(fps),
                        "vla_interface": vla_interface,
                        "n_episodes": len(episodes),
                        "cam_names": cam_names,
                    }
                )
            )
        }
        for idx, ep in enumerate(episodes):
            p = f"demo_{idx}_"
            payload[p + "state"] = ep.states.astype(np.float32)
            payload[p + "action"] = ep.actions.astype(np.float32)
            payload[p + "tcp_pos"] = ep.tcp_pos.astype(np.float32)
            payload[p + "tcp_quat"] = ep.tcp_quat_xyzw.astype(np.float32)
            payload[p + "object_pos"] = ep.object_pos.astype(np.float32)
            payload[p + "meta"] = np.array(
                json.dumps({"object": ep.object_key, "instruction": ep.instruction, "success": ep.success})
            )
            for cam, arr in ep.images.items():
                payload[f"{p}img_{cam}"] = arr.astype(np.uint8)
            for k, v in ep.initial_state.items():
                payload[f"{p}init_{k}"] = np.asarray(v)
        np.savez_compressed(npz_path, **payload)
        return npz_path


def load_demos(path: Path) -> Tuple[List[DemoEpisode], Dict[str, object]]:
    """Load demos from either ``.hdf5`` (format v2) or portable ``.npz`` fallback."""
    path = Path(path)
    if not path.exists() and path.with_suffix(".npz").exists():
        path = path.with_suffix(".npz")

    if path.suffix in (".hdf5", ".h5"):
        import h5py

        eps: List[DemoEpisode] = []
        with h5py.File(path, "r") as h5:
            data = h5["data"]
            fmt = int(data.attrs.get("urdf2vla_format", 1))
            if fmt < 2:
                raise ValueError(f"Unsupported urdf2vla_format={fmt}; format 2 (rot_xyzw) is required.")
            meta = {
                "urdf2vla_format": fmt,
                "robot_name": str(data.attrs["robot_name"]),
                "fps": float(data.attrs["fps"]),
                "vla_interface": json.loads(str(data.attrs["vla_interface"])),
            }
            names = sorted((k for k in data.keys() if k.startswith("demo_")), key=lambda s: int(s.split("_")[1]))
            for name in names:
                g = data[name]
                imgs = {cam: g[f"obs/images/{cam}"][:] for cam in g["obs/images"].keys()}
                init = {k: g[f"initial_state/{k}"][:] for k in g["initial_state"].keys()} if "initial_state" in g else {}
                eps.append(
                    DemoEpisode(
                        states=g["obs/state"][:].astype(np.float32),
                        actions=g["actions"][:].astype(np.float32),
                        tcp_pos=g["obs/tcp_pos"][:].astype(np.float32),
                        tcp_quat_xyzw=g["obs/tcp_quat"][:].astype(np.float32),
                        object_pos=g["obs/object_pos"][:].astype(np.float32),
                        images=imgs,
                        object_key=str(g.attrs["object"]),
                        instruction=str(g.attrs["language_instruction"]),
                        initial_state=init,
                        success=bool(g.attrs.get("success", True)),
                    )
                )
        return eps, meta

    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta_json"]))
    cam_names = meta["cam_names"]
    eps = []
    for idx in range(int(meta["n_episodes"])):
        p = f"demo_{idx}_"
        em = json.loads(str(z[p + "meta"]))
        imgs = {c: z[f"{p}img_{c}"] for c in cam_names}
        init = {k[len(p) + 5 :]: z[k] for k in z.files if k.startswith(p + "init_")}
        eps.append(
            DemoEpisode(
                states=z[p + "state"].astype(np.float32),
                actions=z[p + "action"].astype(np.float32),
                tcp_pos=z[p + "tcp_pos"].astype(np.float32),
                tcp_quat_xyzw=z[p + "tcp_quat"].astype(np.float32),
                object_pos=z[p + "object_pos"].astype(np.float32),
                images=imgs,
                object_key=em["object"],
                instruction=em["instruction"],
                initial_state=init,
                success=bool(em.get("success", True)),
            )
        )
    return eps, meta


# --------------------------------------------------------------------------- LeRobot v2.1 + GR00T N1.7 Conversion


def build_native_modality_files(vla_dict: Dict[str, object]) -> Tuple[Dict[str, object], str]:
    """Generate GR00T ``meta/modality.json`` and ``urdf2vla_modality_*.py`` (using upstream when pydantic exists)."""
    try:
        from urdf2vla.gr00t.modality import modality_config_py, modality_json
        from urdf2vla.schema.vla import VlaInterface

        vla = VlaInterface.model_validate(vla_dict)
        return modality_json(vla), modality_config_py(vla)
    except ImportError:
        state_groups = vla_dict["state"]["groups"]
        action_groups = vla_dict["action"]["groups"]
        images = vla_dict["images"]
        horizon = int(vla_dict.get("action_horizon", 16))
        mod: Dict[str, object] = {
            "state": {},
            "action": {},
            "video": {},
            "annotation": {"human.task_description": {"original_key": "task_index"}},
        }
        for sec, groups, orig in (("state", state_groups, "observation.state"), ("action", action_groups, "action")):
            start = 0
            for g in groups:
                dim = len(g["joints"]) if g["kind"] == "joint_position" else 1
                entry = {"start": start, "end": start + dim}
                if sec == "state":
                    entry["original_key"] = orig
                mod[sec][g["name"]] = entry
                start += dim
        for img in images:
            mod["video"][img["key"]] = {"original_key": f"observation.images.{img['key']}"}

        videos = [i["key"] for i in images]
        skeys = [g["name"] for g in state_groups]
        akeys = [g["name"] for g in action_groups]
        acfg_lines = [
            (
                f"        ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT, state_key={g['name']!r}),"
                if g["kind"] == "joint_position"
                else "        ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),"
            )
            for g in action_groups
        ]
        py_text = (
            "# Auto-generated GR00T N1.7 modality config (compatible with urdf2vla)\n"
            "from gr00t.configs.data.embodiment_configs import register_modality_config\n"
            "from gr00t.data.embodiment_tags import EmbodimentTag\n"
            "from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig\n\n"
            "config = {\n"
            f"    'video': ModalityConfig(delta_indices=[0], modality_keys={videos!r}),\n"
            f"    'state': ModalityConfig(delta_indices=[0], modality_keys={skeys!r}),\n"
            f"    'action': ModalityConfig(delta_indices=list(range({horizon})), modality_keys={akeys!r},\n"
            "        action_configs=[\n"
            + "\n".join(acfg_lines)
            + "\n        ]),\n"
            "    'language': ModalityConfig(delta_indices=[0], modality_keys=['annotation.human.task_description']),\n"
            "}\n"
            "register_modality_config(config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)\n"
        )
        return mod, py_text


def convert_to_lerobot_groot(
    episodes: List[DemoEpisode],
    meta: Dict[str, object],
    out_dir: Path,
    layout: str = "native",
    action_horizon: int = 16,
    pad_tail: bool = True,
    execution_horizon: int = EXECUTION_HORIZON,
) -> Dict[str, object]:
    """Convert demos to LeRobot v2.1 + GR00T N1.7 (``native`` or ``droid``) and run ``gripper_timing``.

    Using ``pad_tail=False`` intentionally reproduces the famous ``urdf2vla`` bug where
    GR00T's window sampling truncates the gripper-release step out of the first
    ``execution_horizon`` steps!
    """
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "meta").mkdir(parents=True, exist_ok=True)
    (out_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    fps = float(meta["fps"])
    robot_name = str(meta["robot_name"])
    vla_dict = dict(meta["vla_interface"])
    vla_dict["action_horizon"] = int(action_horizon)
    n_arm = int(episodes[0].states.shape[1] - 1)
    horizon = DROID_ACTION_HORIZON if layout == "droid" else int(action_horizon)

    tasks: Dict[str, int] = {}
    ep_records: List[Dict[str, object]] = []
    grippers_for_timing: List[np.ndarray] = []
    all_states: List[np.ndarray] = []
    all_actions: List[np.ndarray] = []
    all_rel_arm: List[np.ndarray] = []
    total_frames = 0
    wrote_parquet = False

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq_mod

        has_pyarrow = True
    except ImportError:
        has_pyarrow = False

    for ep_idx, ep in enumerate(episodes):
        task_index = tasks.setdefault(ep.instruction, len(tasks))
        if layout == "droid":
            s_vec, a_vec = droid_episode_vectors(ep.tcp_pos, ep.tcp_quat_xyzw, ep.states, ep.actions, n_arm)
            if pad_tail:
                idx = hold_tail(len(a_vec), horizon)
                s_vec, a_vec = s_vec[idx], a_vec[idx]
                a_vec[len(ep.actions) :, :9] = s_vec[len(ep.actions) :, :9]
            grippers_for_timing.append(a_vec[:, 9].copy())
        else:
            s_vec, a_vec = ep.states.copy(), ep.actions.copy()
            if pad_tail:
                idx = hold_tail(len(a_vec), horizon)
                s_vec, a_vec = s_vec[idx], a_vec[idx]
            grippers_for_timing.append(a_vec[:, n_arm].copy())

        t_len = len(a_vec)
        all_states.append(s_vec)
        all_actions.append(a_vec)
        if layout == "native":
            all_rel_arm.append(a_vec[:, :n_arm] - s_vec[:, :n_arm])

        if has_pyarrow:
            table = pa.table(
                {
                    "observation.state": [row.tolist() for row in s_vec],
                    "action": [row.tolist() for row in a_vec],
                    "timestamp": (np.arange(t_len, dtype=np.float32) / fps).tolist(),
                    "task_index": [task_index] * t_len,
                    "episode_index": [ep_idx] * t_len,
                    "frame_index": list(range(t_len)),
                    "index": list(range(total_frames, total_frames + t_len)),
                    "next.done": [i == t_len - 1 for i in range(t_len)],
                }
            )
            pq_mod.write_table(table, out_dir / f"data/chunk-000/episode_{ep_idx:06d}.parquet")
            wrote_parquet = True

        ep_records.append({"episode_index": ep_idx, "tasks": [ep.instruction], "length": int(t_len)})
        total_frames += t_len

    # Metadata files matching LeRobot v2.1 + GR00T N1.7
    if layout == "droid":
        mod_json = droid_modality_json()
        from urdf2vla.gr00t.droid import modality_config_py as droid_mod_py

        mod_py = droid_mod_py()
        mod_py_name = "urdf2vla_droid_modality.py"
        n_cams = 2
    else:
        mod_json, mod_py = build_native_modality_files(vla_dict)
        mod_py_name = f"urdf2vla_modality_{robot_name}.py"
        n_cams = len(vla_dict["images"])

    info = {
        "codebase_version": "v2.1",
        "robot_type": robot_name,
        "total_episodes": len(ep_records),
        "total_frames": total_frames,
        "total_tasks": len(tasks),
        "total_videos": len(ep_records) * n_cams,
        "total_chunks": math.ceil(len(ep_records) / 1000),
        "chunks_size": 1000,
        "fps": fps,
        "splits": {"train": f"0:{len(ep_records)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    }
    cat_s = np.concatenate(all_states, axis=0)
    cat_a = np.concatenate(all_actions, axis=0)
    stats = {
        "observation.state": {
            "mean": cat_s.mean(axis=0).tolist(),
            "std": np.maximum(cat_s.std(axis=0), 1e-4).tolist(),
            "min": cat_s.min(axis=0).tolist(),
            "max": cat_s.max(axis=0).tolist(),
        },
        "action": {
            "mean": cat_a.mean(axis=0).tolist(),
            "std": np.maximum(cat_a.std(axis=0), 1e-4).tolist(),
            "min": cat_a.min(axis=0).tolist(),
            "max": cat_a.max(axis=0).tolist(),
        },
    }
    if all_rel_arm:
        cat_rel = np.concatenate(all_rel_arm, axis=0)
        stats["action_relative_arm"] = {
            "mean": cat_rel.mean(axis=0).tolist(),
            "std": np.maximum(cat_rel.std(axis=0), 1e-4).tolist(),
        }

    (out_dir / "meta" / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    (out_dir / "meta" / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ep_records))
    (out_dir / "meta" / "tasks.jsonl").write_text(
        "".join(json.dumps({"task_index": idx, "task": t}) + "\n" for t, idx in tasks.items())
    )
    (out_dir / "meta" / "modality.json").write_text(json.dumps(mod_json, indent=2) + "\n")
    (out_dir / "meta" / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    (out_dir / "meta" / "urdf2vla.json").write_text(
        json.dumps(
            {
                "layout": layout,
                "arms": 1,
                "hold_tail_frames": horizon - 1 if pad_tail else 0,
                "action_horizon": horizon,
            },
            indent=2,
        )
        + "\n"
    )
    (out_dir / mod_py_name).write_text(mod_py)

    # Run upstream urdf2vla gripper_timing check on the written episodes!
    timing = gripper_timing(grippers_for_timing, horizon=horizon, padded=False, execution_horizon=execution_horizon)
    timing["padded_frames"] = horizon - 1 if pad_tail else 0

    return {
        "out_dir": str(out_dir),
        "layout": layout,
        "episodes": len(ep_records),
        "total_frames": total_frames,
        "wrote_parquet": wrote_parquet,
        "modality_py": str(out_dir / mod_py_name),
        "gripper_timing": timing,
        "tasks": tasks,
    }


# --------------------------------------------------------------------------- PyTorch Chunk Sampling Dataset


class VLAChunkDataset(Dataset):
    """GR00T-faithful chunk dataset that samples valid windows ``t in [0, T' - H]``.

    When ``pad_tail=True``, each episode's final state/image/action is repeated
    ``action_horizon - 1`` times (exact ``urdf2vla.gr00t.episodes.hold_tail``),
    ensuring gripper release appears inside the executable prefix ``[0, H_exec)``.
    When ``pad_tail=False``, reproduces GR00T's raw window truncation so Tutorial 05
    can contrast both models live via ``release_check``!
    """

    def __init__(
        self,
        episodes: List[DemoEpisode],
        action_horizon: int = 16,
        pad_tail: bool = True,
        relative_arm: bool = True,
        cam_order: Tuple[str, ...] = ("wrist_cam", "left_cam", "right_cam"),
        stats: Optional[ActionStats] = None,
        task_vocab: Optional[Dict[str, int]] = None,
    ):
        self.action_horizon = int(action_horizon)
        self.pad_tail = bool(pad_tail)
        self.relative_arm = bool(relative_arm)
        self.cam_order = cam_order
        self.n_arm = int(episodes[0].states.shape[1] - 1)
        self.action_dim = int(episodes[0].actions.shape[1])

        self.task_vocab: Dict[str, int] = dict(task_vocab) if task_vocab is not None else {}
        self._episodes: List[Dict[str, object]] = []
        self._index: List[Tuple[int, int]] = []

        all_s, all_raw_chunks = [], []
        for ep in episodes:
            tid = self.task_vocab.setdefault(ep.instruction, len(self.task_vocab))
            if pad_tail:
                idx = hold_tail(len(ep.actions), self.action_horizon)
            else:
                idx = np.arange(len(ep.actions), dtype=np.int64)
            s = ep.states[idx].astype(np.float32)
            a = ep.actions[idx].astype(np.float32)
            imgs = np.stack([ep.images[c][idx] for c in cam_order], axis=1)  # (T', N_cam, H, W, 3)
            self._episodes.append({"states": s, "actions": a, "images": imgs, "task_id": tid})

            ep_i = len(self._episodes) - 1
            max_start = len(a) - self.action_horizon
            for t in range(max(max_start + 1, 0)):
                self._index.append((ep_i, t))
                all_s.append(s[t])
                chunk = a[t : t + self.action_horizon].copy()
                if relative_arm:
                    chunk[:, : self.n_arm] -= s[t, : self.n_arm]
                all_raw_chunks.append(chunk)

        if stats is None:
            s_arr = np.stack(all_s, axis=0)
            c_arr = np.concatenate(all_raw_chunks, axis=0)
            self.stats = ActionStats(
                state_mean=s_arr.mean(axis=0).astype(np.float32),
                state_std=np.maximum(s_arr.std(axis=0), 0.05).astype(np.float32),
                action_mean=c_arr.mean(axis=0).astype(np.float32),
                action_std=np.maximum(c_arr.std(axis=0), 0.05).astype(np.float32),
                n_arm=self.n_arm,
                relative_arm=relative_arm,
            )
            # Keep gripper scalar unshifted in [0, 1] for crisp 0.5 thresholding
            self.stats.action_mean[self.n_arm] = 0.0
            self.stats.action_std[self.n_arm] = 1.0
        else:
            self.stats = stats

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ep_i, t = self._index[i]
        ep = self._episodes[ep_i]
        s = ep["states"][t]  # (D,)
        a_chunk = ep["actions"][t : t + self.action_horizon]  # (H, D)
        imgs = ep["images"][t]  # (N_cam, H, W, 3) uint8
        # Normalize to float32 NCHW in [0, 1]
        img_t = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0
        s_norm = torch.from_numpy(self.stats.normalize_state(s))
        a_norm = torch.from_numpy(self.stats.encode_action_chunk(s, a_chunk))
        tid = torch.tensor(int(ep["task_id"]), dtype=torch.long)
        return img_t, s_norm, tid, a_norm
