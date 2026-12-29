"""Load a CompVLA policy of ours from the Hugging Face Hub and compare its actions with recorded actions (ours).

The tool runs in the Python environment of the CompVLA code (LeRobot v0.4.3, the pins of
integrations/compvla/requirements-compvla.lock.txt). It needs one GPU with 16 GB of memory.

    python compvla_hub_check.py --task Dispense                    # mode samples: 8 recorded frames
    python compvla_hub_check.py --task Dispense --mode heldout     # the held-out test of the repository

Mode samples (default). The model repository holds samples/<Task>_heldout_samples.npz: 8 held-out frames as policy
inputs, the noise of the sampler, and the action chunks that the same weights gave on our own GPU.
The tool loads the weights, predicts the 8 chunks with the same noise and reports the difference.
The unit is the standard deviation of each action number. The test passes when the mean difference is at most
TOLERANCE and at most 1 % of the numbers differ by more than LARGE.

Mode heldout. The tool runs `collect` and `summarize` of integrations/compvla/open_loop_eval.py on each 5th frame of
all held-out episodes of one task. It compares each error with <Task>/open_loop_full_<Task>.json of the model repository,
which is a copy of integrations/compvla/results/open_loop_full_<Task>.json.

The three modes of the Kaggle demo (fetch, episode, replay) split one run into the steps that the notebook shows:
fetch downloads the task folder and writes its local path; episode decodes one held-out episode at a small size for
the figures (no GPU); replay loads the policy once, runs the check of the mode samples, and then predicts one chunk at
each --stride-th frame of the held-out episodes. With --stride 25 the chunks of 25 steps tile each episode.

The tool needs no tokenizer. The tokenizer repository google/paligemma-3b-pt-224 is gated. Each task has one
instruction, so the samples file holds its token ids. `Preprocessor` does the other input steps of the checkpoint.
record_vla_samples.py compares `Preprocessor` with the processor of LeRobot on our own GPU.

A private model repository needs the variable HF_TOKEN. A public one needs no token. The tool never prints a token.

Sources:
  Policy class: models/compvla of compvla/CompVLA at commit 8393e22 (Apache-2.0).
  Weights: our fine-tunes of lerobot/pi0_base. The Gemma Terms of Use apply to them.
  Frames: the CompVLA data set of Kim et al., 2026, https://compvla.github.io (CC BY 4.0).
Ours: this file.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # the repository root, or the folder that the notebook writes the lesson code to
TASKS = ("Dispense", "Erase", "Pivot", "PnP")
MODEL_REPO = "anatolicvs/compvla-pi0-finetune"
DATA_REPO = "anatolicvs/compvla-heldout-lerobot"
CAMERAS = ("end_effector", "front", "front_right")
TOKENS, TOKEN_MASK = "observation.language.tokens", "observation.language.attention_mask"
CHECKPOINT_STEP = "100000"
# The test of the mode samples, in standard deviations of each action number:
# the mean difference to the reference is at most TOLERANCE, and at most LARGE_SHARE of the numbers differ by more
# than LARGE. Two GPU types do not give equal chunks: each type rounds the bfloat16 sums in its own order, and the
# 20 steps of the two samplers enlarge a rounding difference in some numbers. proof/proof.json holds what we measured:
# a mean of 0.001 between two GPU types without bfloat16 hardware, and 0.005 to 0.007 against a type with it.
TOLERANCE = 0.02
LARGE, LARGE_SHARE = 0.25, 0.01
# The 19 numbers that the policy predicts, of the 26 action numbers (info.json of the data set: action names).
GROUPS = ((0, 3, "angular velocity"), (3, 6, "linear velocity"), (6, 7, "gripper command"),
          (7, 10, "rotational stiffness"), (10, 13, "translational stiffness"),
          (13, 16, "rotational target shift"), (16, 19, "translational target shift"))
# Errors of one chunk in physical units: the names of open_loop_metrics.chunk_errors.
COMPARED = ("angular_velocity", "linear_velocity", "gripper_wrong", "stiffness_translation", "stiffness_rotation",
            "displacement", "rotation_displacement", "force", "torque")


COMMITS = {"anatolicvs/compvla-pi0-finetune": "fd6dcdd6c2068035c8b2cdde1c99a7de8f9804d5",
           "anatolicvs/compvla-heldout-lerobot": "fc2a762bc6d982e70365e3a39c98b53e658eff8f"}


def fetch(source: str, patterns: list[str], repo_type: str = "model", local_dir: Path | None = None) -> Path:
    """A local folder with the files of ``source`` that match ``patterns``. ``source``: a folder or a Hub repository."""
    if Path(source).is_dir():
        return Path(source)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(source, repo_type=repo_type, revision=COMMITS.get(source), allow_patterns=patterns,
                                  local_dir=local_dir))


def source_label(source: str) -> str:
    """The repository id, or "local folder". A results file must not hold a path of the machine."""
    return "local folder" if Path(source).is_dir() else source


def load_policy(folder: Path, device: str, dtype: str | None = None):
    """The policy of ``folder`` on ``device``, in evaluation mode. dtype: None for the format of the training.

    CompVLAPolicy.from_pretrained prints a message and returns a policy with random weights when it cannot read
    model.safetensors (modeling_compvla.py:145-148 at 8393e22). This function makes an error of that message.
    """
    from lerobot.configs.policies import PreTrainedConfig
    from models.compvla import CompVLAPolicy  # this import registers the configuration type "compvla"

    config = PreTrainedConfig.from_pretrained(str(folder))
    config.device = device
    if dtype:
        config.dtype = dtype
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        policy = CompVLAPolicy.from_pretrained(str(folder), config=config)
    text = log.getvalue()
    if "without loading pretrained weights" in text or "Loaded state dict" not in text:
        raise RuntimeError("the loader did not read model.safetensors:\n" + text[-800:])
    return policy.to(device).eval()


class Preprocessor:
    """The input steps of policy_preprocessor.json without the tokenizer step.

    The steps of the file: batch, new line, tokenizer, device, normalizer. This class moves the tensors to the device,
    normalizes the state and the action with the statistics of the checkpoint, and adds the stored token ids.
    """

    def __init__(self, folder: Path, tokens: np.ndarray, token_mask: np.ndarray, device: str):
        import torch
        from safetensors.torch import load_file

        steps = json.loads((folder / "policy_preprocessor.json").read_text())["steps"]
        normalizer = next(step for step in steps if step["registry_name"] == "normalizer_processor")
        stats = load_file(str(folder / normalizer["state_file"]))
        self.eps = float(normalizer["config"]["eps"])
        self.mean = {key: stats[f"{key}.mean"].to(device) for key in ("observation.state", "action")}
        self.std = {key: stats[f"{key}.std"].to(device) for key in ("observation.state", "action")}
        self.tokens = torch.as_tensor(tokens, dtype=torch.long, device=device)[None]
        self.token_mask = torch.as_tensor(token_mask, dtype=torch.bool, device=device)[None]
        self.device = device

    def __call__(self, batch: dict) -> dict:
        import torch

        size = batch["observation.state"].shape[0]
        out = {key: value.to(self.device) for key, value in batch.items() if key.startswith("observation.images.")}
        for key in ("observation.state", "action"):
            if key in batch:
                value = batch[key].to(self.device, dtype=torch.float32)
                out[key] = (value - self.mean[key]) / (self.std[key] + self.eps)
        if "action_is_pad" in batch:
            out["action_is_pad"] = batch["action_is_pad"].to(self.device)
        out[TOKENS] = self.tokens.expand(size, -1)
        out[TOKEN_MASK] = self.token_mask.expand(size, -1)
        return out


def load_postprocessor(folder: Path):
    """The output processing of the checkpoint (LeRobot): from normalized actions to physical units, on the CPU."""
    from lerobot.processor import PolicyProcessorPipeline
    from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action

    return PolicyProcessorPipeline.from_pretrained(
        pretrained_model_name_or_path=str(folder), config_filename="policy_postprocessor.json",
        to_transition=policy_action_to_transition, to_output=transition_to_policy_action)


def samples_batch(samples) -> dict:
    """The stored frames as the batch that a LeRobot data set gives: float images in 0 to 1 and the raw state."""
    import torch

    batch = {f"observation.images.{camera}": torch.from_numpy(samples[f"image_{camera}"]).float() / 255.0
             for camera in CAMERAS}
    batch["observation.state"] = torch.from_numpy(samples["state"])
    return batch


def gpu_facts(cap_gb: float | None) -> dict:
    """Name and memory of the GPU. With ``cap_gb`` PyTorch gets at most that much memory, as on a smaller card."""
    import torch

    if not torch.cuda.is_available():
        return {"device": "cpu", "gpu": None, "gpu_memory_gb": None, "cap_gb": None, "torch": torch.__version__}
    total = torch.cuda.get_device_properties(0).total_memory
    if cap_gb and cap_gb * 2**30 < total:
        torch.cuda.set_per_process_memory_fraction(cap_gb * 2**30 / total)
    else:
        cap_gb = None
    return {"device": "cuda", "gpu": torch.cuda.get_device_name(0), "gpu_memory_gb": round(total / 2**30, 2),
            "cap_gb": cap_gb, "torch": torch.__version__}


def peak_memory() -> dict:
    """Peak GPU memory of PyTorch and peak main memory of this process."""
    import resource

    import torch

    out = {"peak_ram_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)}  # Linux: kilobytes
    if torch.cuda.is_available():
        out.update(peak_allocated_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2))
    return out


def difference_report(normalized: np.ndarray, reference: np.ndarray) -> dict:
    """The difference of two sets of normalized chunks, over the numbers that the policy predicts."""
    last = GROUPS[-1][1]
    difference = np.abs(normalized[..., :last] - reference[..., :last])
    groups = {name: {"max": float(difference[..., a:b].max()), "mean": float(difference[..., a:b].mean())}
              for a, b, name in GROUPS}
    return {"unit": "standard deviations of each action number", "numbers": int(difference.size),
            "mean": float(difference.mean()), "median": float(np.median(difference)),
            "percentile_99": float(np.percentile(difference, 99)), "max": float(difference.max()),
            "largest_in": max(groups, key=lambda name: groups[name]["max"]),
            "share_over_large": float((difference > LARGE).mean()), "groups": groups}


def timed(function, *args, **kwargs):
    """The result and the wall time in seconds. The GPU finishes its work before the clock stops."""
    import torch

    start = time.time()
    result = function(*args, **kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return result, round(time.time() - start, 2)


def run_samples(args, facts: dict) -> dict:
    device = facts["device"]
    root = fetch(args.source, [f"{args.task}/*", f"samples/{args.task}_*"])
    folder = root / args.task
    samples = np.load(root / "samples" / f"{args.task}_heldout_samples.npz")
    policy, load_seconds = timed(load_policy, folder, device, args.dtype)
    preprocessor = Preprocessor(folder, samples["tokens"], samples["token_mask"], device)
    postprocessor = load_postprocessor(folder)
    check = samples_check(policy, preprocessor, postprocessor, samples, device, args.out.parent / "chunks.npz")
    return {
        "mode": "samples", "task": args.task, "source": source_label(args.source), **facts,
        "dtype": policy.config.dtype, "denoising_steps": policy.config.num_inference_steps,
        "load_seconds": load_seconds, **check, **peak_memory(),
    }


def samples_check(policy, preprocessor, postprocessor, samples, device: str, chunks_file: Path) -> dict:
    """The 8 stored frames with the stored noise: the difference to the reference chunks of our own GPU.

    Writes the chunks and the images of the frame with the largest demonstrated force to ``chunks_file``.
    """
    import torch

    sys.path.insert(0, str(ROOT / "integrations" / "compvla"))
    import open_loop_metrics as om

    reference_meta = json.loads(str(samples["meta"]))
    inputs = preprocessor(samples_batch(samples))
    noise = {name: torch.from_numpy(samples[name]).to(device) for name in ("noise_vel", "noise_cp")}
    with torch.no_grad():
        normalized, first_seconds = timed(policy.predict_action_chunk, inputs, **noise)
        again, chunk_seconds = timed(policy.predict_action_chunk, inputs, **noise)
    repeat = float((normalized - again).abs().max())
    normalized = normalized.float().cpu()
    predicted = postprocessor(normalized.clone()).float().cpu().numpy()
    normalized = normalized.numpy()

    difference = difference_report(normalized, samples["reference_normalized"])
    difference["same_run_twice_max"] = repeat
    difference["max_physical"] = float(np.abs(predicted - samples["reference_action"]).max())
    passed = difference["mean"] <= TOLERANCE and difference["share_over_large"] <= LARGE_SHARE
    recorded, pad = samples["action"], samples["action_is_pad"]
    # For the figure of the notebook: the chunks, and the images of the frame with the largest demonstrated force.
    frame = int(np.linalg.norm(om.commanded_force(recorded), axis=-1).mean(axis=1).argmax())
    np.savez_compressed(chunks_file, predicted=predicted, reference=samples["reference_action"],
                        recorded=recorded, pad=pad, frame=frame,
                        **{f"image_{c}": samples[f"image_{c}"][frame] for c in CAMERAS})
    ours = {name: float(values.mean()) for name, values in om.chunk_errors(predicted, recorded, pad).items()}
    theirs = {name: float(values.mean())
              for name, values in om.chunk_errors(samples["reference_action"], recorded, pad).items()}
    return {
        "frames": int(normalized.shape[0]), "chunk_shape": list(normalized.shape),
        "first_chunk_seconds": first_seconds, "chunk_seconds": chunk_seconds, "reference": reference_meta,
        "difference_to_reference": difference,
        "errors_against_demonstration": {name: {"this_run": ours[name], "reference": theirs[name],
                                                "unit": om.ERROR_UNITS[name]} for name in ours},
        "tolerance": {"mean": TOLERANCE, "large": LARGE, "share_over_large": LARGE_SHARE}, "pass": bool(passed),
    }


def run_fetch(args) -> dict:
    """Mode fetch: download the task folder and the samples file. The results file holds the local folder."""
    start = time.time()
    root = fetch(args.source, [f"{args.task}/*", f"samples/{args.task}_*"])
    files = {path.name: path.stat().st_size for path in sorted((root / args.task).iterdir()) if path.is_file()}
    return {"mode": "fetch", "task": args.task, "source": source_label(args.source), "folder": str(root),
            "seconds": round(time.time() - start, 1), "files": files}


def run_episode(args) -> dict:
    """Mode episode: one held-out episode, each frame of the three cameras at --size, with the recorded actions.

    Writes episode.npz next to --out: frames_<camera> (N, H, W, 3) uint8, action (N, 26), state (N, 13). No GPU.
    """
    import torch

    sys.path.insert(0, str(ROOT / "integrations" / "compvla"))
    import open_loop_eval as ole

    start = time.time()
    data_root = fetch(args.data, [f"{args.task}/*"], "dataset", Path(args.cache).expanduser() / "compvla_heldout")
    dataset, _, episodes, _ = ole.load_frames(data_root, args.task, None, 1)
    row = dataset.meta.episodes[args.episode]
    first, last = int(row["dataset_from_index"]), int(row["dataset_to_index"])
    height, width = args.size
    rows = dataset.hf_dataset[first:last]  # the table without the videos: actions, states, timestamps
    actions = np.stack([np.asarray(value, dtype=np.float32) for value in rows["action"]])
    states = np.stack([np.asarray(value, dtype=np.float32) for value in rows["observation.state"]])
    times = [float(value) for value in rows["timestamp"]]
    frames = {}
    for camera in CAMERAS:  # decode the episode in blocks, from the start to the end: no seek for each frame
        blocks = []
        for start_index in range(0, len(times), 32):
            video = dataset._query_videos({f"observation.images.{camera}": times[start_index:start_index + 32]},
                                          args.episode)[f"observation.images.{camera}"]
            small = torch.nn.functional.interpolate(video.reshape(-1, *video.shape[-3:]).float(),
                                                    size=(height, width), mode="area")
            blocks.append((small.permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8))
        frames[camera] = np.concatenate(blocks)
    instruction = str(dataset.meta.tasks.index[int(np.asarray(rows["task_index"][0]))])
    np.savez_compressed(args.out.parent / "episode.npz", action=actions, state=states,
                        **{f"frames_{camera}": images for camera, images in frames.items()})
    lengths = [int(dataset.meta.episodes[e]["dataset_to_index"]) - int(dataset.meta.episodes[e]["dataset_from_index"])
               for e in range(episodes)]
    return {"mode": "episode", "task": args.task, "data": source_label(args.data), "instruction": instruction,
            "episode": args.episode, "frames": last - first, "fps": ole.FPS, "episodes_in_split": episodes,
            "episode_lengths": lengths, "size": [height, width], "seconds": round(time.time() - start, 1)}


def run_replay(args, facts: dict) -> dict:
    """Mode replay: the check of the mode samples, then one chunk at each --stride-th frame of the held-out episodes.

    Writes replay.npz next to --out: predicted and recorded chunks (N, 25, 26), pad (N, 25), episode and frame (N,).
    The errors are the errors of open_loop_eval.summarize: a mean over episodes with a bootstrap interval.
    """
    import torch

    sys.path.insert(0, str(ROOT / "integrations" / "compvla"))
    import open_loop_eval as ole
    import open_loop_metrics as om

    device = facts["device"]
    root = fetch(args.source, [f"{args.task}/*", f"samples/{args.task}_*"])
    folder = root / args.task
    samples = np.load(root / "samples" / f"{args.task}_heldout_samples.npz")
    data_root = fetch(args.data, [f"{args.task}/*"], "dataset", Path(args.cache).expanduser() / "compvla_heldout")
    dataset, indices, episodes, frames = ole.load_frames(data_root, args.task, args.episodes, args.stride)
    policy, load_seconds = timed(load_policy, folder, device, args.dtype)
    preprocessor = Preprocessor(folder, samples["tokens"], samples["token_mask"], device)
    postprocessor = load_postprocessor(folder)
    check = samples_check(policy, preprocessor, postprocessor, samples, device, args.out.parent / "chunks.npz")

    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=args.batch,
                                         num_workers=args.workers)
    parts = {"predicted": [], "recorded": [], "pad": [], "episode": [], "frame": []}
    torch.manual_seed(0)
    start = time.time()
    for batch in loader:
        with torch.no_grad():
            chunk = postprocessor(policy.predict_action_chunk(preprocessor(batch)))
        parts["predicted"].append(chunk.float().cpu().numpy())
        parts["recorded"].append(batch["action"].numpy())
        parts["pad"].append(batch["action_is_pad"].numpy())
        parts["episode"].append(batch["episode_index"].numpy())
        parts["frame"].append(batch["frame_index"].numpy())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    replay_seconds = round(time.time() - start, 1)
    data = {name: np.concatenate(values) for name, values in parts.items()}
    np.savez_compressed(args.out.parent / "replay.npz", **data)
    train_mean = preprocessor.mean["action"].double().cpu().numpy()
    return {
        "mode": "replay", "task": args.task, "source": source_label(args.source), "data": source_label(args.data),
        **facts, "dtype": policy.config.dtype, "denoising_steps": policy.config.num_inference_steps,
        "load_seconds": load_seconds, "samples_check": check,
        "replay": {"episodes": episodes, "frames": frames, "stride": args.stride, "tested_frames": len(indices),
                   "batch": args.batch, "seconds": replay_seconds,
                   "seconds_per_chunk": round(replay_seconds / max(len(indices), 1), 3), "sample_seed": 0},
        "policy": ole.summarize(data["predicted"], data),
        "baselines": {"no_contact": ole.summarize(om.no_contact_baseline(data["recorded"]), data),
                      "mean_action": ole.summarize(om.mean_action_baseline(data["recorded"], train_mean), data)},
        **peak_memory(),
    }


def run_heldout(args, facts: dict) -> dict:
    import torch

    sys.path.insert(0, str(ROOT / "integrations" / "compvla"))
    import open_loop_eval as ole
    import open_loop_metrics as om

    device = facts["device"]
    root = fetch(args.source, [f"{args.task}/*", f"samples/{args.task}_*"])
    folder = root / args.task
    samples = np.load(root / "samples" / f"{args.task}_heldout_samples.npz")
    data_root = fetch(args.data, [f"{args.task}/*"], "dataset", Path(args.cache).expanduser() / "compvla_heldout")
    dataset, indices, episodes, frames = ole.load_frames(data_root, args.task, None, args.stride)
    policy, load_seconds = timed(load_policy, folder, device, args.dtype)
    preprocessor = Preprocessor(folder, samples["tokens"], samples["token_mask"], device)
    postprocessor = load_postprocessor(folder)
    data, test_seconds = timed(ole.collect, dataset, indices, args.batch, args.workers, policy, preprocessor,
                               postprocessor)
    row = ole.summarize(data["predicted"], data)
    row["loss_action_expert"], row["loss_compliance_expert"] = data["loss_action_expert"], data["loss_compliance_expert"]
    train_mean = preprocessor.mean["action"].double().cpu().numpy()
    baselines = {"no_contact": ole.summarize(om.no_contact_baseline(data["recorded"]), data),
                 "mean_action": ole.summarize(om.mean_action_baseline(data["recorded"], train_mean), data)}
    out = {
        "mode": "heldout", "task": args.task, "source": source_label(args.source), "data": source_label(args.data),
        **facts, "dtype": policy.config.dtype, "denoising_steps": policy.config.num_inference_steps,
        "frame_stride": args.stride, "batch": args.batch, "sample_seed": 0,
        "heldout": {"episodes": episodes, "frames": frames, "tested_frames": len(indices)},
        "load_seconds": load_seconds, "test_seconds": test_seconds, **peak_memory(),
        "checkpoint": {"heldout": row}, "baselines": baselines,
    }
    expected_file = folder / f"open_loop_full_{args.task}.json"
    if expected_file.is_file():
        out["comparison"] = compare_heldout(out, json.loads(expected_file.read_text()))
    return out


def compare_heldout(ours: dict, repository: dict) -> dict:
    """Each error of this run against the results file of the repository, for the checkpoint and the two baselines."""
    theirs = repository["checkpoints"][CHECKPOINT_STEP]["heldout"]
    rows, inside = {}, True
    for name in COMPARED:
        mine, ref = ours["checkpoint"]["heldout"][name], theirs[name]
        ok = ref["low"] <= mine["mean"] <= ref["high"]
        inside = inside and ok
        rows[name] = {"this_run": mine["mean"], "repository": ref["mean"], "repository_low": ref["low"],
                      "repository_high": ref["high"], "inside_interval": bool(ok),
                      "relative_difference": abs(mine["mean"] - ref["mean"]) / max(abs(ref["mean"]), 1e-12),
                      "unit": mine["unit"]}
    baseline = max(abs(ours["baselines"][kind][name]["mean"] - repository["baselines"][kind][name]["mean"])
                   for kind in ("no_contact", "mean_action") for name in COMPARED)
    return {"repository_gpu": repository.get("gpu"), "errors": rows, "all_inside_interval": bool(inside),
            "largest_relative_difference": max(row["relative_difference"] for row in rows.values()),
            "baselines_largest_difference": float(baseline),
            "tested_frames_equal": ours["heldout"]["tested_frames"] == repository["heldout"]["tested_frames"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--task", default="Dispense", choices=TASKS)
    parser.add_argument("--mode", default="samples", choices=("samples", "heldout", "fetch", "episode", "replay"))
    parser.add_argument("--source", default=MODEL_REPO, help="model repository on the Hub, or a folder with its layout")
    parser.add_argument("--data", default=DATA_REPO, help="held-out data sets: repository on the Hub, or a folder")
    parser.add_argument("--code", type=Path, default=ROOT / "third_party" / "CompVLA", help="the CompVLA code")
    parser.add_argument("--dtype", default=None, choices=("bfloat16", "float32"), help="default: as trained")
    parser.add_argument("--cap-gb", type=float, default=None, help="give PyTorch at most this much GPU memory")
    parser.add_argument("--stride", type=int, default=5, help="heldout, replay: test each stride-th frame")
    parser.add_argument("--episodes", type=int, default=None, help="replay: the first N held-out episodes (default all)")
    parser.add_argument("--episode", type=int, default=0, help="episode: the held-out episode to decode")
    parser.add_argument("--size", type=int, nargs=2, default=(120, 160), help="episode: height and width of a frame")
    parser.add_argument("--batch", type=int, default=16, help="heldout: frames in one batch")
    parser.add_argument("--workers", type=int, default=2, help="heldout: processes that decode the videos")
    parser.add_argument("--cache", default="~/.cache/imv", help="heldout: folder for the downloaded data set")
    parser.add_argument("--out", type=Path, default=Path("results/vla_results.json"))
    args = parser.parse_args()

    sys.path.insert(0, str(args.code))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    facts = gpu_facts(args.cap_gb) if args.mode in ("samples", "heldout", "replay") else {}
    try:
        modes = {"samples": run_samples, "heldout": run_heldout, "replay": run_replay}
        out = run_fetch(args) if args.mode == "fetch" else run_episode(args) if args.mode == "episode" \
            else modes[args.mode](args, facts)
    except RuntimeError as error:  # an out-of-memory error is a result of the feasibility test, not a crash
        if "out of memory" not in str(error).lower():
            raise
        out = {"mode": args.mode, "task": args.task, "source": source_label(args.source), **facts,
               "dtype": args.dtype or "as trained", "out_of_memory": True, **peak_memory(), "pass": False}
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({key: value for key, value in out.items()
                      if key not in ("reference", "checkpoint", "baselines", "comparison", "policy", "samples_check",
                                     "files", "episode_lengths")}, indent=1))
    if "comparison" in out:
        print(json.dumps({key: value for key, value in out["comparison"].items() if key != "errors"}, indent=1))
    print(f"[compvla_hub_check] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
