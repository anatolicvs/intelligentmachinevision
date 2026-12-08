"""Record a few held-out frames of each CompVLA task as policy inputs, with the actions of our checkpoint (ours).

A cluster tool. It needs the CompVLA venv, the gated tokenizer in the local cache, the held-out data sets and the
checkpoints of the run "full" (integrations/compvla/README.md), and one GPU.

    $COMPVLA_HOME/venv/bin/python imitation_learning/kaggle/record_vla_samples.py --out FOLDER

For each task it writes FOLDER/<Task>_heldout_samples.npz:

    image_<camera>        (N, 3, 480, 640) uint8   the three camera images
    state                 (N, 13) float32          the raw state
    action, action_is_pad (N, 25, 26), (N, 25)     the next 25 actions of the demonstration, physical units
    tokens, token_mask    (48,)                    the token ids of the instruction (PaliGemma tokenizer)
    noise_vel, noise_cp   (N, 25, 32) float32      the start noise of the two samplers, from a CPU generator
    reference_normalized  (N, 25, 26) float32      the action chunks of the checkpoint on this GPU, normalized
    reference_action      (N, 25, 26) float32      the same chunks in physical units
    meta                  JSON text                task, instruction, GPU, versions, seed

It also writes FOLDER/record_report.json with three checks that compvla_hub_check.py relies on:
  1. the 8-bit images give the float images of LeRobot again, bit for bit
  2. `Preprocessor` (no tokenizer) gives the same policy inputs as the processor of LeRobot
  3. the same noise gives the same chunk in a second call

The frames come from the CompVLA data set of Kim et al., 2026, https://compvla.github.io (CC BY 4.0).
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "integrations" / "compvla"))

import compvla_hub_check as hub  # noqa: E402
import open_loop_eval as ole  # noqa: E402  (it puts third_party/CompVLA on the path)

CODE_COMMIT = "8393e22"


def record(task: str, home: Path, run: str, frames: int, stride: int, seed: int, device: str) -> tuple[dict, dict]:
    import torch

    dataset, indices, _, _ = ole.load_frames(home / "datasets" / "lerobot_heldout", task, None, stride)
    chosen = [indices[int(round(p))] for p in np.linspace(0, len(indices) - 1, frames)]
    batch = torch.utils.data.default_collate([dataset[i] for i in chosen])
    checkpoint = home / "train_results" / run / task / "checkpoints" / hub.CHECKPOINT_STEP / "pretrained_model"
    policy, preprocessor, postprocessor = ole.load_policy(checkpoint, device)
    inputs = preprocessor(batch)
    tokens, token_mask = inputs[hub.TOKENS], inputs[hub.TOKEN_MASK]
    assert bool((tokens == tokens[0]).all()) and bool((token_mask == token_mask[0]).all()), "one instruction per task"

    images, image_exact = {}, True
    for camera in hub.CAMERAS:
        value = batch[f"observation.images.{camera}"]
        as_bytes = (value * 255.0).round().to(torch.uint8)
        image_exact = image_exact and bool(torch.equal(as_bytes.float() / 255.0, value))
        images[f"image_{camera}"] = as_bytes.numpy()
    stored = {**{k: v for k, v in images.items()}, "state": batch["observation.state"].numpy()}
    mine = hub.Preprocessor(checkpoint, tokens[0].cpu().numpy(), token_mask[0].cpu().numpy(), device)
    own_batch = hub.samples_batch(stored)
    own_batch["action"], own_batch["action_is_pad"] = batch["action"], batch["action_is_pad"]
    own_inputs = mine(own_batch)
    input_difference = {key: float((own_inputs[key].float() - inputs[key].float()).abs().max())
                        for key in own_inputs if key in inputs}
    missing = sorted(key for key in own_inputs if key not in inputs)

    generator = torch.Generator().manual_seed(seed)
    shape = (frames, policy.config.chunk_size, policy.config.max_action_dim)
    noise = {name: torch.randn(shape, generator=generator) for name in ("noise_vel", "noise_cp")}
    on_device = {name: value.to(device) for name, value in noise.items()}
    with torch.no_grad():
        normalized = policy.predict_action_chunk(own_inputs, **on_device)
        again = policy.predict_action_chunk(inputs, **on_device)
    repeat = float((normalized - again).abs().max())
    normalized = normalized.float().cpu()
    reference = postprocessor(normalized.clone()).float().cpu().numpy()

    meta = {
        "task": task, "instruction": batch["task"][0], "run": run, "checkpoint_step": int(hub.CHECKPOINT_STEP),
        "split": "held-out episodes", "frame_stride": stride, "seed": seed,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None, "torch": torch.__version__,
        "dtype": policy.config.dtype, "denoising_steps": policy.config.num_inference_steps,
        "code": f"compvla/CompVLA at {CODE_COMMIT}", "recorded": datetime.date.today().isoformat(),
        "frames_from": "CompVLA data set, Kim et al., 2026, https://compvla.github.io, CC BY 4.0",
    }
    arrays = {
        **images, "state": stored["state"], "action": batch["action"].numpy(),
        "action_is_pad": batch["action_is_pad"].numpy(), "episode_index": batch["episode_index"].numpy(),
        "frame_index": batch["frame_index"].numpy(), "tokens": tokens[0].cpu().numpy(),
        "token_mask": token_mask[0].cpu().numpy(), "noise_vel": noise["noise_vel"].numpy(),
        "noise_cp": noise["noise_cp"].numpy(), "reference_normalized": normalized.numpy(),
        "reference_action": reference, "meta": np.array(json.dumps(meta)),
    }
    report = {"frames": frames, "episodes": sorted({int(e) for e in arrays["episode_index"]}),
              "images_exact_as_uint8": image_exact, "preprocessor_largest_difference": input_difference,
              "keys_not_in_lerobot_inputs": missing,
              "same_noise_twice_largest_difference": repeat, "gpu": meta["gpu"]}
    del policy
    if device == "cuda":
        torch.cuda.empty_cache()
    return arrays, report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--home", type=Path, default=ole.default_home())
    parser.add_argument("--run", default="full")
    parser.add_argument("--tasks", default=",".join(hub.TASKS))
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    reports = {}
    for task in args.tasks.split(","):
        arrays, reports[task] = record(task, args.home, args.run, args.frames, args.stride, args.seed, args.device)
        target = args.out / f"{task}_heldout_samples.npz"
        np.savez_compressed(target, **arrays)
        reports[task]["megabytes"] = round(target.stat().st_size / 1e6, 2)
        print(f"[record_vla_samples] {task}: {json.dumps(reports[task])}", flush=True)
    (args.out / "record_report.json").write_text(json.dumps(reports, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
