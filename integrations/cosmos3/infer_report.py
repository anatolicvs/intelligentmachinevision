"""Measure what one inference job of slurms/cosmos3_infer.sh produced (ours).

Plain words: the job runs Cosmos 3 in four modes on one robot clip. Each mode writes files.
This tool reads them and answers four questions with numbers:

| Question | Source | Number |
|---|---|---|
| How long does one sample take? | ``<mode>/benchmark.json`` of the framework | seconds, first run and later runs |
| How much GPU memory? | ``gpu_<mode>.csv``, one ``nvidia-smi`` line each second | peak MiB |
| Are the predicted actions the recorded actions? | ``sample_outputs.json`` against the recorded actions | mean squared error |
| Is the predicted video the recorded video? | ``vision.mp4`` against the recorded clip | PSNR in dB for each frame |

It also writes two pictures, so a person can look at the result.

    python integrations/cosmos3/infer_report.py --run /data/dust/group/it/crystalsfirst/aytac/cosmos/outputs/infer_JOB \
        --assets /data/dust/group/it/crystalsfirst/aytac/cosmos/inputs/assets --job JOB

PSNR (peak signal-to-noise ratio) compares two images: ``10 * log10(255^2 / mean squared error)``.
Equal images give infinity. 30 dB and more looks equal to the eye. 20 dB is visibly different.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

SAMPLE_OF = {
    "forward_dynamics": "action_forward_dynamics_robot",
    "inverse_dynamics": "action_inverse_dynamics_robot",
    "policy": "action_policy_robot",
    "reasoner": "reasoner_image",
}
# Layout of one Bridge action of the upstream sample: position, rotation as 6 numbers, gripper.
ACTION_GROUPS = {"position": slice(0, 3), "rotation": slice(3, 9), "gripper": slice(9, 10)}
SAMPLE_TIMER = "OmniInference.generate_batch"


def psnr_per_frame(video: np.ndarray, reference: np.ndarray) -> list[float]:
    """PSNR in dB for each frame of two uint8 videos of shape [T,H,W,3]. Equal frames give ``inf``."""
    if video.shape != reference.shape:
        raise ValueError(f"shapes differ: {video.shape} and {reference.shape}")
    error = (video.astype(np.float64) - reference.astype(np.float64)) ** 2
    mse = error.reshape(error.shape[0], -1).mean(axis=1)
    return [math.inf if value == 0 else float(10.0 * math.log10(255.0**2 / value)) for value in mse]


def action_errors(predicted: np.ndarray, recorded: np.ndarray) -> dict:
    """Mean squared error between two action chunks of shape [T,10], for all numbers and for each group."""
    if predicted.shape != recorded.shape:
        raise ValueError(f"shapes differ: {predicted.shape} and {recorded.shape}")
    difference = predicted.astype(np.float64) - recorded.astype(np.float64)
    result = {"mse": float((difference**2).mean()), "max_abs": float(np.abs(difference).max())}
    for name, columns in ACTION_GROUPS.items():
        result[f"mse_{name}"] = float((difference[:, columns] ** 2).mean())
    return result


def gpu_peak_mib(text: str) -> int | None:
    """Largest number in the memory log. Each line is one ``nvidia-smi`` sample in MiB."""
    values = [int(line.split(",")[0]) for line in text.splitlines() if line.strip().split(",")[0].strip().isdigit()]
    return max(values) if values else None


def benchmark_times(benchmark: dict) -> dict:
    """Seconds for one sample: the warm-up run (it compiles the model) and the mean of the later runs."""
    runs = benchmark.get("all", {})
    timed = runs.get(SAMPLE_TIMER, [])
    warm = runs.get(f"[warmup] {SAMPLE_TIMER}", [])
    result = {
        "sample_seconds": round(float(np.mean(timed)), 3) if timed else None,
        "sample_seconds_runs": [round(float(value), 3) for value in timed],
        "first_sample_seconds": round(float(warm[0]), 2) if warm else None,
    }
    for key, label in (("OmniMoTModel.generate_samples_from_batch", "denoise_seconds"), ("OmniMoTModel.decode", "decode_seconds"),
                       ("OmniMoTModel.generate_reasoner_text", "text_seconds")):
        if runs.get(key):
            result[label] = round(float(np.mean(runs[key])), 3)
    return result


def read_video(path: Path) -> tuple[np.ndarray, float]:
    """All frames of a video as uint8 [T,H,W,3], and its frame rate."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]
        rate = float(stream.average_rate)
    return np.stack(frames), rate


def first_output(sample_outputs: dict) -> dict:
    """The content of the first output of a ``sample_outputs.json`` file. Empty if the sample failed."""
    outputs = sample_outputs.get("outputs") or []
    return (outputs[0].get("content") or {}) if outputs else {}


def frame_sheet(rows: list[tuple[str, np.ndarray]], indices: list[int], cell: tuple[int, int] = (320, 240)):
    """One picture: a row for each video, a column for each frame index. The label is in the left margin."""
    from PIL import Image, ImageDraw

    margin, top = 150, 22
    sheet = Image.new("RGB", (margin + cell[0] * len(indices), top + cell[1] * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for column, index in enumerate(indices):
        draw.text((margin + column * cell[0] + 6, 5), f"frame {index}", fill="black")
    for row, (label, video) in enumerate(rows):
        for line_number, line in enumerate(label.split("\n")):
            draw.text((6, top + row * cell[1] + 8 + 14 * line_number), line, fill="black")
        for column, index in enumerate(indices):
            frame = Image.fromarray(video[min(index, len(video) - 1)]).resize(cell)
            sheet.paste(frame, (margin + column * cell[0], top + row * cell[1]))
    return sheet


def action_figure(recorded: np.ndarray, predicted: dict[str, np.ndarray], path: Path) -> None:
    """Ten small plots, one for each action number: the recorded value and each prediction over the 16 steps."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["x", "y", "z", "rot 1", "rot 2", "rot 3", "rot 4", "rot 5", "rot 6", "gripper"]
    figure, axes = plt.subplots(2, 5, figsize=(15, 5.2), sharex=True)
    for index, axis in enumerate(axes.ravel()):
        axis.plot(recorded[:, index], color="black", linewidth=2, label="recorded")
        for (label, values), color in zip(predicted.items(), ("tab:blue", "tab:orange")):
            axis.plot(values[:, index], color=color, marker="o", markersize=3, linewidth=1, label=label)
        axis.set_title(names[index], fontsize=10)
        axis.grid(alpha=0.3)
    for axis in axes[1]:
        axis.set_xlabel("action step")
    axes[0, 0].legend(fontsize=8, loc="best")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def build_report(run: Path, assets: Path, job: str) -> dict:
    """Read every mode directory of one run and return the measured numbers."""
    recorded_actions = np.asarray(json.loads((assets / "bridge_20260501_0.json").read_text()), dtype=np.float64)
    recorded_video, _ = read_video(assets / "bridge_20260501_0.mp4")
    report: dict = {"job": job, "run": str(run), "modes": {}}
    check = run / "env_check.json"
    if check.is_file():
        data = json.loads(check.read_text())
        gpu = next((row for row in data.get("checks", []) if row.get("check") == "gpu"), {})
        report.update(host=data.get("host"), glibc=data.get("glibc"), gpu=gpu.get("gpu"), gpu_memory_gb=gpu.get("memory_gb"), torch=gpu.get("torch"))
    videos: dict[str, np.ndarray] = {}
    actions: dict[str, np.ndarray] = {}
    for mode, sample in SAMPLE_OF.items():
        directory = run / mode
        outputs_file = directory / sample / "sample_outputs.json"
        if not outputs_file.is_file():
            continue
        outputs = json.loads(outputs_file.read_text())
        arguments = outputs.get("args", {})
        row: dict = {"status": outputs.get("status"), "sample": sample, "model_mode": arguments.get("model_mode"),
                     "num_steps": arguments.get("num_steps"), "guidance": arguments.get("guidance")}
        if (directory / "benchmark.json").is_file():
            row.update(benchmark_times(json.loads((directory / "benchmark.json").read_text())))
        if (run / f"gpu_{mode}.csv").is_file():
            row["gpu_peak_mib"] = gpu_peak_mib((run / f"gpu_{mode}.csv").read_text())
        if (run / f"{mode}.exit").is_file():
            row["exit_code"], row["wall_seconds"] = (int(value) for value in (run / f"{mode}.exit").read_text().split())
        content = first_output(outputs)
        if "action" in content:
            actions[mode] = np.asarray(content["action"], dtype=np.float64).reshape(-1, recorded_actions.shape[1])
            row["action_shape"] = list(actions[mode].shape)
            row["action_error"] = action_errors(actions[mode], recorded_actions)
        if "reasoner_text" in content:
            row["reasoner_text"] = content["reasoner_text"]
        video_file = directory / sample / "vision.mp4"
        if video_file.is_file():
            videos[mode], rate = read_video(video_file)
            row["video_shape"], row["video_fps"] = list(videos[mode].shape), rate
            if videos[mode].shape == recorded_video.shape:
                values = psnr_per_frame(videos[mode], recorded_video)
                row["psnr_db"] = [round(value, 1) for value in values]
                row["psnr_db_mean_after_first"] = round(float(np.mean(values[1:])), 2)
        report["modes"][mode] = row

    if videos:
        labels = {"forward_dynamics": "forward dynamics:\nfirst frame and\n16 actions given",
                  "policy": "policy (wam):\nfirst frame and\ninstruction given",
                  "inverse_dynamics": "inverse dynamics:\nall frames given"}
        rows = [("recorded clip", recorded_video)] + [(labels[mode], videos[mode]) for mode in labels if mode in videos]
        frame_sheet(rows, [0, 4, 8, 12, 16]).save(run / "infer_frames.png")
        report["frames_figure"] = "infer_frames.png"
    if actions:
        action_figure(recorded_actions, {mode.replace("_", " "): values for mode, values in actions.items()}, run / "infer_actions.png")
        report["actions_figure"] = "infer_actions.png"
    return report


def to_markdown(report: dict) -> str:
    """The table of the README, built from the report."""
    lines = ["| Mode | Sample time | First sample | Peak GPU memory | Action error (MSE) | Video PSNR, frames 1 to 16 |", "|---|---:|---:|---:|---:|---:|"]
    for mode, row in report["modes"].items():
        error = row.get("action_error", {}).get("mse")
        psnr = row.get("psnr_db_mean_after_first")
        lines.append(
            f"| `{mode}` | {row.get('sample_seconds')} s | {row.get('first_sample_seconds')} s | {row.get('gpu_peak_mib')} MiB | "
            f"{'' if error is None else f'{error:.4f}'} | {'' if psnr is None else f'{psnr} dB'} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", type=Path, required=True, help="output directory of one job")
    parser.add_argument("--assets", type=Path, required=True, help="directory with the recorded clip and actions")
    parser.add_argument("--job", default="local")
    parser.add_argument("--copy", type=Path, default=None, help="also write the report to this file; the pictures go next to it")
    args = parser.parse_args(argv)

    report = build_report(args.run, args.assets, args.job)
    (args.run / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    table = to_markdown(report)
    (args.run / "report.md").write_text(table + "\n")
    print(table)
    if args.copy is not None:
        args.copy.parent.mkdir(parents=True, exist_ok=True)
        args.copy.write_text(json.dumps(report, indent=2) + "\n")
        for key in ("frames_figure", "actions_figure"):
            if key in report:
                shutil.copyfile(args.run / report[key], args.copy.with_name(f"{args.copy.stem}_{report[key].removeprefix('infer_')}"))
    failed = [mode for mode, row in report["modes"].items() if row.get("status") != "success"]
    missing = [mode for mode in SAMPLE_OF if (args.run / f"{mode}.exit").is_file() and mode not in report["modes"]]
    return 1 if failed or missing or not report["modes"] else 0


if __name__ == "__main__":
    sys.exit(main())
