"""Lesson D, part 2: open-loop action prediction of pi05_droid on real DROID frames, with controls.

The first openpi run of this repository used random-noise images. This tool uses real robot data.
It takes frames of real DROID episodes: the exterior camera image, the wrist camera image, the joint angles,
the gripper position and the instruction. The policy predicts the next 15 actions. The tool compares them with
the 15 actions that the human operator sent. Three controls show what the number means:
  1. the same robot state and instruction, but random-noise images,
  2. the same images and state, but the instruction of another episode,
  3. two trivial baselines without a model: "zero action" and "repeat the last recorded action".
A fourth run repeats the real input with a new start noise. It shows how much two samples of the policy differ.

What the result is not. It is not a success rate: the robot never moves, so no error can build up.
The episodes come from DROID 1.0.1. openpi names that dataset version for the training of its DROID policies
(third_party/openpi/examples/droid/README_train.md). So the policy has probably seen these episodes in training.

Three steps, from the repository root:
  PY="${IMV_DATA:-$HOME/imv_data}/openpi/venv/bin/python"
  $PY -I vla/tools/openpi_real_frames.py --fetch       # login node: download 40 episodes (about 0.1 GB)
  $PY vla/tools/openpi_real_frames.py                  # GPU node, see slurms/vla_openpi_check.sh
  $PY -I vla/tools/openpi_real_frames.py --plot-only   # draw the figure again from the JSON
Writes vla/figures/iclr26/lesson_d_real_frames.{json,png}. The raw predictions go to an .npz file below --root.

Sources:
  Dataset: Hugging Face `cadene/droid_1.0.1`, revision 56b622ac (LeRobot v2.1 port of DROID 1.0.1, 95,600 episodes,
    one parquet file and three videos for each episode; license tag on the card: apache-2.0).
    We read 2 of its columns as the action: `action.joint_velocity` (7) and `action.gripper_position` (1).
    The column `action` of that dataset holds joint POSITIONS, which is not what pi05_droid predicts (checked here).
  Input keys and image size: third_party/openpi/examples/droid/main.py:118-127 (resize_with_pad to 224 x 224).
  Action space: 7 joint velocities and 1 gripper position at 15 Hz (third_party/openpi/docs/norm_stats.md:69).
  Start noise as an argument: third_party/openpi/src/openpi/policies/policy.py:68-87.
Ours: the episode selection, the controls, the error tables (vla/vla_lab/open_loop_eval.py), the figure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

VLA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLA))
from vla_lab import open_loop_eval as ole  # noqa: E402

OPENPI_ROOT = str(Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser() / "openpi")
REPO_ID = "cadene/droid_1.0.1"
REVISION = "56b622ac23335c2bb5909e1e3c72416033c65acf"
EXTERIOR, WRIST = "observation.images.exterior_1_left", "observation.images.wrist_left"
CANDIDATES = tuple(range(0, 1000, 12))  # 84 episodes spread over the first chunk of the dataset
AGENT = {"User-Agent": "dataset-fetch/1.0"}
FIG = VLA / "figures" / "iclr26"
MODEL_RUNS = ("real", "real_second_sample", "noise_images", "wrong_instruction")
BASELINES = ("zero_action", "repeat_last_action")
LABEL = {
    "real": "pi05_droid, real images and instruction",
    "real_second_sample": "pi05_droid, real input, second sample",
    "noise_images": "pi05_droid, random-noise images",
    "wrong_instruction": "pi05_droid, wrong instruction",
    "zero_action": "baseline: zero action",
    "repeat_last_action": "baseline: repeat the last recorded action",
}


# ---------------------------------------------------------------------------------------------------------------
# Step 1: fetch a small sample of the dataset
# ---------------------------------------------------------------------------------------------------------------
def episode_paths(index: int) -> dict[str, str]:
    """Paths of one episode inside the dataset repository (LeRobot v2.1 layout, chunk size 1000)."""
    chunk, name = f"chunk-{index // 1000:03d}", f"episode_{index:06d}"
    return {"data": f"data/{chunk}/{name}.parquet",
            "exterior": f"videos/{chunk}/{EXTERIOR}/{name}.mp4",
            "wrist": f"videos/{chunk}/{WRIST}/{name}.mp4"}


def file_hashes(path: Path) -> tuple[str, str]:
    """(SHA-256, git blob SHA-1) of a file. Hugging Face reports the first for LFS files, the second for all others."""
    sha256, sha1 = hashlib.sha256(), hashlib.sha1(f"blob {path.stat().st_size}\0".encode())  # noqa: S324
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            sha256.update(block)
            sha1.update(block)
    return sha256.hexdigest(), sha1.hexdigest()


def remote_info(paths: list[str]) -> dict[str, dict]:
    """Size and checksum of files, from the Hugging Face API (no download)."""
    out: dict[str, dict] = {}
    for start in range(0, len(paths), 100):
        body = json.dumps({"paths": paths[start:start + 100], "expand": False}).encode()
        request = urllib.request.Request(f"https://huggingface.co/api/datasets/{REPO_ID}/paths-info/{REVISION}", data=body,
                                         headers={**AGENT, "Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
            for item in json.load(response):
                lfs = item.get("lfs")
                out[item["path"]] = {"size": int(item["size"]), "sha256": lfs["oid"] if lfs else None,
                                     "git_sha1": None if lfs else item["oid"]}
    return out


def fetch_file(relative: str, root: Path, info: dict) -> str:
    """Download one file unless a verified copy exists. Returns 'kept' or 'fetched'. Raises on a checksum mismatch."""
    path = root / relative

    def verified(p: Path) -> bool:
        if not p.exists() or p.stat().st_size != info["size"]:
            return False
        sha256, sha1 = file_hashes(p)
        return sha256 == info["sha256"] if info["sha256"] else sha1 == info["git_sha1"]

    if verified(path):
        return "kept"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/{relative}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=300) as response, partial.open("wb") as out:  # noqa: S310
        for block in iter(lambda: response.read(1 << 22), b""):
            out.write(block)
    if not verified(partial):
        raise OSError(f"size or checksum mismatch: {relative}")
    partial.replace(path)
    return "fetched"


def read_episode(root: Path, index: int) -> dict:
    """One episode from its parquet file: state, the action that pi05_droid predicts, instruction, flags."""
    import pyarrow.parquet as pq

    table = pq.read_table(root / episode_paths(index)["data"]).to_pydict()
    joint_velocity = np.asarray(table["action.joint_velocity"], dtype=np.float64)
    gripper_action = np.asarray(table["action.gripper_position"], dtype=np.float64)[:, None]
    return {
        "episode": index,
        "frames": len(joint_velocity),
        "instruction": (table["language_instruction"][0] or "").strip(),
        "successful": bool(table["is_episode_successful"][0]),
        "joint_position": np.asarray(table["observation.state.joint_position"], dtype=np.float64),
        "gripper_position": np.asarray(table["observation.state.gripper_position"], dtype=np.float64),
        "actions": np.concatenate([joint_velocity, gripper_action], axis=1),  # (frames, 8)
        "dataset_action_column": np.asarray(table["action"], dtype=np.float64),
        "joint_position_action": np.asarray(table["action.joint_position"], dtype=np.float64),
    }


def select_reason(episode: dict, min_frames: int) -> str | None:
    """None if the episode is usable, else the reason to leave it out."""
    if not episode["instruction"]:
        return "no instruction"
    if not episode["successful"]:
        return "not marked successful"
    if episode["frames"] < min_frames:
        return f"fewer than {min_frames} frames"
    return None


def fetch(root: Path, want: int, min_frames: int) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    meta = ["meta/info.json", "README.md"]
    info = remote_info(meta + [episode_paths(i)[k] for i in CANDIDATES for k in ("data", "exterior", "wrist")])
    files, kept, left_out = {}, [], []
    for relative in meta:
        files[relative] = {**info[relative], "status": fetch_file(relative, root, info[relative])}
    for index in CANDIDATES:
        if len(kept) >= want:
            break
        paths = episode_paths(index)
        files[paths["data"]] = {**info[paths["data"]], "status": fetch_file(paths["data"], root, info[paths["data"]])}
        episode = read_episode(root, index)
        reason = select_reason(episode, min_frames)
        if reason:
            left_out.append({"episode": index, "reason": reason})
            continue
        for key in ("exterior", "wrist"):
            files[paths[key]] = {**info[paths[key]], "status": fetch_file(paths[key], root, info[paths[key]])}
        kept.append({"episode": index, "frames": episode["frames"], "instruction": episode["instruction"]})
        print(f"[real_frames] episode {index}: {episode['frames']} frames, \"{episode['instruction']}\"", flush=True)
    card = (root / "README.md").read_text(errors="replace")
    license_tag = next((line.split(":", 1)[1].strip() for line in card.splitlines() if line.startswith("license:")), "not stated")
    manifest = {
        "repo_id": REPO_ID, "revision": REVISION, "license_tag_on_the_card": license_tag,
        "url": f"https://huggingface.co/datasets/{REPO_ID}/tree/{REVISION}",
        "selection": {"candidates": f"episodes 0, 12, 24, ... up to {CANDIDATES[-1]}", "wanted": want, "min_frames": min_frames,
                      "rule": "the first candidates with an instruction, the success flag and enough frames"},
        "episodes": kept, "left_out": left_out,
        "bytes": int(sum(f["size"] for f in files.values())), "files": files,
    }
    (root / "_fetch_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"[real_frames] {len(kept)} episodes, {len(files)} files, {manifest['bytes'] / 1e6:.1f} MB in {root}")
    print(f"[real_frames] left out: {len(left_out)} candidates; license tag on the card: {license_tag}")
    return manifest


# ---------------------------------------------------------------------------------------------------------------
# Step 2: run the policy
# ---------------------------------------------------------------------------------------------------------------
def decode_frames(path: Path, wanted: list[int]) -> tuple[dict[int, np.ndarray], int]:
    """Decode a video from its start and keep the frames with the wanted indices. Returns (frames, frame count)."""
    import av

    keep, out, count = set(wanted), {}, 0
    with av.open(str(path)) as container:
        for count, frame in enumerate(container.decode(container.streams.video[0]), start=1):
            if count - 1 in keep:
                out[count - 1] = frame.to_ndarray(format="rgb24")
    return out, count


def run(args: argparse.Namespace) -> dict:
    import jax
    from openpi.policies import policy_config
    from openpi.training import config as _config
    from openpi_client import image_tools

    root = Path(args.root)
    manifest = json.loads((root / "_fetch_manifest.json").read_text())
    episodes = [read_episode(root, e["episode"]) for e in manifest["episodes"]][: args.episodes]
    wrong = ole.wrong_instruction_index([e["instruction"] for e in episodes])

    config = _config.get_config(args.config)
    horizon = int(config.model.action_horizon)
    t0 = time.perf_counter()
    policy = policy_config.create_trained_policy(config, str(Path(args.checkpoints) / args.config))
    load_seconds = time.perf_counter() - t0
    noise_shape = (horizon, int(config.model.action_dim))

    rng = np.random.default_rng(args.seed)
    rows, predicted, recorded, baseline = [], {k: [] for k in MODEL_RUNS}, [], {k: [] for k in BASELINES}
    column_check = {"action_minus_joint_position": 0.0, "action_minus_joint_velocity": 0.0}
    calls, infer_seconds, first_call_seconds = 0, 0.0, None
    for number, episode in enumerate(episodes):
        frames = ole.sample_frames(episode["frames"], horizon, args.frames)
        paths = episode_paths(episode["episode"])
        exterior, n_exterior = decode_frames(root / paths["exterior"], frames)
        wrist, n_wrist = decode_frames(root / paths["wrist"], frames)
        if n_exterior != episode["frames"] or n_wrist != episode["frames"]:
            raise RuntimeError(f"episode {episode['episode']}: {n_exterior} and {n_wrist} video frames, {episode['frames']} rows")
        keep = ole.droid_nonidle_mask(episode["actions"][:, ole.JOINTS])
        column_check["action_minus_joint_position"] = max(column_check["action_minus_joint_position"], float(np.abs(
            episode["dataset_action_column"][:, :7] - episode["joint_position_action"]).max()))
        column_check["action_minus_joint_velocity"] = max(column_check["action_minus_joint_velocity"], float(np.abs(
            episode["dataset_action_column"][:, :7] - episode["actions"][:, :7]).max()))
        for t in frames:
            observation = {
                "observation/exterior_image_1_left": image_tools.resize_with_pad(exterior[t], 224, 224),
                "observation/wrist_image_left": image_tools.resize_with_pad(wrist[t], 224, 224),
                "observation/joint_position": episode["joint_position"][t],
                "observation/gripper_position": episode["gripper_position"][t:t + 1],
                "prompt": episode["instruction"],
            }
            start_noise, second_noise = rng.standard_normal(noise_shape), rng.standard_normal(noise_shape)
            inputs = {
                "real": (observation, start_noise),
                "real_second_sample": (observation, second_noise),
                "noise_images": ({**observation,
                                  "observation/exterior_image_1_left": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
                                  "observation/wrist_image_left": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)}, start_noise),
                "wrong_instruction": ({**observation, "prompt": episodes[wrong[number]]["instruction"]}, start_noise),
            }
            for name in MODEL_RUNS:
                t1 = time.perf_counter()
                actions = np.asarray(policy.infer(inputs[name][0], noise=inputs[name][1])["actions"], dtype=np.float64)
                elapsed = time.perf_counter() - t1
                if first_call_seconds is None:
                    first_call_seconds = elapsed  # includes the JAX compilation
                else:
                    calls, infer_seconds = calls + 1, infer_seconds + elapsed
                predicted[name].append(actions)
            recorded.append(ole.recorded_chunk(episode["actions"], t, horizon))
            baseline["zero_action"].append(ole.baseline_zero(horizon, 8))
            baseline["repeat_last_action"].append(ole.baseline_repeat_last(episode["actions"], t, horizon))
            rows.append({"episode": episode["episode"], "frame": int(t), "kept_by_idle_rule": bool(keep[t])})
        print(f"[real_frames] episode {number + 1}/{len(episodes)} (id {episode['episode']}): {len(frames)} frames", flush=True)

    arrays = {"recorded": np.stack(recorded), **{k: np.stack(v) for k, v in {**predicted, **baseline}.items()}}
    assert arrays["real"].shape == arrays["recorded"].shape, (arrays["real"].shape, arrays["recorded"].shape)
    raw = root / f"real_frames_{args.config}.npz"
    np.savez_compressed(raw, episode=[r["episode"] for r in rows], frame=[r["frame"] for r in rows],
                        kept_by_idle_rule=[r["kept_by_idle_rule"] for r in rows], **arrays)

    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],  # noqa: S607
                             capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
        commit = subprocess.run(["git", "-C", str(VLA.parent / "third_party" / "openpi"), "rev-parse", "HEAD"],  # noqa: S607
                                capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        gpu, commit = "unknown", "unknown"
    result = summarize(arrays, rows, horizon)
    result.update({
        "dataset": {"repo_id": REPO_ID, "revision": REVISION, "license_tag_on_the_card": manifest["license_tag_on_the_card"],
                    "sample_bytes": manifest["bytes"], "sample_files": len(manifest["files"]), "fps": 15,
                    "selection": manifest["selection"], "candidates_left_out": len(manifest["left_out"]),
                    "column_check_max_abs": column_check,
                    "action_used": "action.joint_velocity (7) + action.gripper_position (1)",
                    "in_training_data": "probably: DROID 1.0.1 is the dataset version that openpi names for its DROID policies; "
                                        "the list of training episodes of pi05_droid is not public"},
        "policy": {"config": args.config, "model_class": type(config.model).__name__, "action_horizon": horizon,
                   "start_noise_shape": list(noise_shape), "load_seconds": round(load_seconds, 1),
                   "first_call_seconds": round(first_call_seconds or 0.0, 2), "calls_timed": calls,
                   "mean_ms_per_call": round(1000.0 * infer_seconds / max(calls, 1), 1)},
        "input": {"images": "exterior_1_left and wrist_left, 180 x 320, resize_with_pad to 224 x 224",
                  "state": "7 joint positions and 1 gripper position of the same frame",
                  "frames_per_episode": args.frames, "seed": args.seed,
                  "noise_images": "uniform random uint8, 224 x 224 x 3, new for each frame",
                  "wrong_instruction": "the instruction of the next episode with a different text",
                  "same_start_noise": "real, noise_images and wrong_instruction share the flow-matching start noise of a frame"},
        "episodes": [{"episode": e["episode"], "frames": e["frames"], "instruction": e["instruction"],
                      "wrong_instruction": episodes[w]["instruction"]} for e, w in zip(episodes, wrong, strict=True)],
        "gpu": gpu, "jax": jax.__version__, "openpi_commit": commit, "raw_predictions": str(raw),
    })
    return result


# ---------------------------------------------------------------------------------------------------------------
# Step 3: tables (no model needed; the tests call this with synthetic arrays)
# ---------------------------------------------------------------------------------------------------------------
def summarize(arrays: dict[str, np.ndarray], rows: list[dict], horizon: int, resamples: int = 10_000) -> dict:
    """Error tables from the stacked chunks. `arrays[name]` has the shape (frames, horizon, 8)."""
    episode = np.asarray([r["episode"] for r in rows])
    kept = np.asarray([r["kept_by_idle_rule"] for r in rows])
    recorded = arrays["recorded"]
    executed = min(8, horizon)  # openpi's DROID client executes 8 actions of a chunk (examples/droid/main.py:42)
    per_episode: dict[str, dict[str, np.ndarray]] = {}
    conditions = {}
    for name in (*MODEL_RUNS, *BASELINES):
        error = np.abs(arrays[name] - recorded)                                  # (frames, horizon, 8)
        agree = np.mean((arrays[name][:, :, ole.GRIPPER] > 0.5) == (recorded[:, :, ole.GRIPPER] > 0.5), axis=1)
        table = {
            "per_dimension": error.mean(axis=1),                                 # (frames, 8)
            "joint": error[:, :, ole.JOINTS].mean(axis=(1, 2)),
            "joint_first_steps": error[:, :executed, ole.JOINTS].mean(axis=(1, 2)),
            "gripper": error[:, :, ole.GRIPPER].mean(axis=1),
            "gripper_agreement": agree,
            "joint_per_step": error[:, :, ole.JOINTS].mean(axis=2),              # (frames, horizon)
        }
        per_episode[name] = {k: ole.episode_means(v, episode)[1] for k, v in table.items()}
        ci = {k: ole.bootstrap_ci(v, resamples=resamples) for k, v in per_episode[name].items()}
        conditions[name] = {
            "label": LABEL[name], "kind": "policy" if name in MODEL_RUNS else "baseline",
            "mae_per_dimension": ci["per_dimension"], "joint_mae": ci["joint"],
            f"joint_mae_first_{executed}_steps": ci["joint_first_steps"], "gripper_mae": ci["gripper"],
            "gripper_agreement": ci["gripper_agreement"], "joint_mae_per_step": ci["joint_per_step"]["mean"],
        }
        if kept.sum() >= 2 and len(np.unique(episode[kept])) >= 2:
            conditions[name]["joint_mae_frames_kept_by_idle_rule"] = ole.bootstrap_ci(
                ole.episode_means(table["joint"][kept], episode[kept])[1], resamples=resamples)
    paired = {}
    for name in (*MODEL_RUNS[1:], *BASELINES):
        paired[f"{name}_minus_real"] = {
            "joint_mae": ole.paired_difference(per_episode[name]["joint"], per_episode["real"]["joint"], resamples=resamples),
            "gripper_mae": ole.paired_difference(per_episode[name]["gripper"], per_episode["real"]["gripper"], resamples=resamples),
        }
    # How far apart are two answers of the policy? Mean absolute difference of the joint velocities.
    def apart(a: str, b: str) -> dict:
        d = np.abs(arrays[a] - arrays[b])[:, :, ole.JOINTS].mean(axis=(1, 2))
        return ole.bootstrap_ci(ole.episode_means(d, episode)[1], resamples=resamples)

    ids = np.unique(episode)
    return {
        "unit": "action units of the dataset: joint velocity command in -1..1, gripper position in 0..1",
        "horizon": horizon, "episodes_used": int(len(ids)), "frames_used": int(len(rows)),
        "frames_kept_by_idle_rule": int(kept.sum()),
        "interval": f"95 % percentile bootstrap over episodes, {resamples} resamples, seed 0",
        "recorded_actions": {"mean_abs_per_dimension": np.abs(recorded).mean(axis=(0, 1)).tolist(),
                             "std_per_dimension": recorded.reshape(-1, recorded.shape[-1]).std(axis=0).tolist(),
                             "min": float(recorded.min()), "max": float(recorded.max())},
        "conditions": conditions, "paired_differences": paired,
        "prediction_distance_joint": {"real_to_second_sample": apart("real", "real_second_sample"),
                                      "real_to_noise_images": apart("real", "noise_images"),
                                      "real_to_wrong_instruction": apart("real", "wrong_instruction")},
        "per_episode_joint_mae": {"episode": ids.tolist(), **{k: per_episode[k]["joint"].tolist() for k in per_episode}},
    }


def plot(result: dict, path: Path) -> None:
    from vla_lab import iclr26_plot

    plt = iclr26_plot.pyplot()
    blue, orange, aqua, _ = iclr26_plot.SERIES
    gray = iclr26_plot.TEXT_2
    style = {"real": (blue, "o", "-"), "noise_images": (orange, "s", "-"), "wrong_instruction": (aqua, "^", "-"),
             "zero_action": (gray, "D", "--"), "repeat_last_action": (gray, "v", ":")}
    short = {"real": "pi05_droid: real images, real instruction", "noise_images": "pi05_droid: random-noise images",
             "wrong_instruction": "pi05_droid: wrong instruction", "zero_action": "baseline: zero action",
             "repeat_last_action": "baseline: repeat last action"}
    cond = result["conditions"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1.25, 1.0]})

    order = list(style)
    for row, name in enumerate(order):
        c = cond[name]["joint_mae"]
        color, marker, _ = style[name]
        ax1.errorbar([c["mean"]], [row], xerr=[[c["mean"] - c["low"]], [c["high"] - c["mean"]]], color=color, ecolor=color,
                     marker=marker, linestyle="none", capsize=3)
        ax1.annotate(f"{c['mean']:.3f}", (c["high"], row), xytext=(6, 0), textcoords="offset points", va="center",
                     color=iclr26_plot.TEXT, fontsize=9)
    ax1.set_yticks(range(len(order)), [short[n] for n in order])
    ax1.invert_yaxis()
    ax1.set_xlim(0, None)
    ax1.margins(x=0.18)
    ax1.grid(axis="y", visible=False)
    ax1.set_xlabel("mean absolute error of the 7 joint velocities, 15 steps")
    ax1.set_title("Error against the recorded actions")

    dims = np.arange(8)
    names = [f"joint {i}" for i in range(7)] + ["gripper"]
    for k, name in enumerate(("real", "noise_images", "zero_action", "repeat_last_action")):
        c = cond[name]["mae_per_dimension"]
        color, marker, _ = style[name]
        mean, low, high = np.array(c["mean"]), np.array(c["low"]), np.array(c["high"])
        ax2.errorbar(dims + 0.18 * (k - 1.5), mean, yerr=[mean - low, high - mean], color=color, ecolor=color, marker=marker,
                     linestyle="none", capsize=2, markersize=6.5, label=short[name])
    ax2.set_xticks(dims, names, rotation=30, ha="right")
    ax2.grid(axis="x", visible=False)
    ax2.set_ylim(0, None)
    ax2.set_ylabel("mean absolute error")
    ax2.set_title("Each action dimension (wrong instruction left out)")

    steps = np.arange(1, result["horizon"] + 1)
    for name in order:
        color, marker, line = style[name]
        ax3.plot(steps, cond[name]["joint_mae_per_step"], color=color, marker=marker, linestyle=line, markersize=6, label=short[name])
    ax3.set_xlabel("step in the predicted chunk (15 steps = 1 s)")
    ax3.set_ylabel("mean absolute error, 7 joint velocities")
    ax3.set_ylim(0, None)
    ax3.set_title("Error along the chunk")
    fig.legend(*ax3.get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=9)  # one legend for the 3 panels
    fig.suptitle(f"Open-loop prediction, not a success rate. {result['policy']['config']} on {result['episodes_used']} DROID episodes "
                 f"({result['frames_used']} frames) that it probably saw in training. Bars: 95 % interval over episodes.",
                 fontsize=9.5, color=iclr26_plot.TEXT_2, x=0.01, ha="left")
    fig.tight_layout(rect=(0.0, 0.07, 1.0, 1.0))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=f"{OPENPI_ROOT}/droid_sample", help="directory of the dataset sample")
    ap.add_argument("--checkpoints", default=f"{OPENPI_ROOT}/checkpoints")
    ap.add_argument("--config", default="pi05_droid")
    ap.add_argument("--fetch", action="store_true", help="download the sample and stop")
    ap.add_argument("--want", type=int, default=40, help="episodes to download with --fetch")
    ap.add_argument("--min-frames", type=int, default=60, help="shortest episode to accept (60 frames = 4 s)")
    ap.add_argument("--episodes", type=int, default=40, help="episodes to evaluate")
    ap.add_argument("--frames", type=int, default=8, help="frames for each episode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--out", default=str(FIG / "lesson_d_real_frames.json"))
    args = ap.parse_args()
    out = Path(args.out)
    if args.fetch:
        fetch(Path(args.root), args.want, args.min_frames)
        return
    if args.plot_only:
        result = json.loads(out.read_text())
    else:
        result = run(args)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1))
        print(f"[real_frames] wrote {out}")
    plot(result, out.with_suffix(".png"))
    print(f"[real_frames] wrote {out.with_suffix('.png')}")
    for name, c in result["conditions"].items():
        j, g = c["joint_mae"], c["gripper_mae"]
        print(f"  {name:20s} joint MAE {j['mean']:.4f} [{j['low']:.4f}, {j['high']:.4f}]   gripper MAE {g['mean']:.4f} "
              f"[{g['low']:.4f}, {g['high']:.4f}]   gripper agreement {c['gripper_agreement']['mean']:.3f}")
    for name, p in result["paired_differences"].items():
        j = p["joint_mae"]
        print(f"  {name:32s} joint MAE difference {j['mean']:+.4f} [{j['low']:+.4f}, {j['high']:+.4f}]  "
              f"distinguishable: {j['distinguishable']}")


if __name__ == "__main__":
    main()
