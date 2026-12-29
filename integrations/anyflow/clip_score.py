"""CLIP text-video score: the mean cosine similarity of the prompt and 16 frames of a video, times 100.

Model: OpenCLIP ViT-H-14, weights laion2B-s32B-b79K (MIT), read from a local folder.
Limits: CLIP reads at most 77 text tokens, so a long prompt loses its end. The score judges each frame alone:
motion, temporal consistency and small details do not change it. It is a relative check (student against
teacher on the same prompt), not an absolute quality measure.

  python clip_score.py --clip-dir $ANYFLOW_HOME/models/CLIP-ViT-H-14-laion2B-s32B-b79K --run-dir DIR
It reads each run_*.json in DIR, scores each video and writes DIR/clip_scores.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

NUM_FRAMES = 16


def frame_indices(total: int, count: int = NUM_FRAMES) -> list[int]:
    """`count` indices spread evenly over [0, total - 1], first and last included."""
    if total <= 0:
        raise ValueError("video without frames")
    if total <= count:
        return list(range(total))
    return [int(round(i * (total - 1) / (count - 1))) for i in range(count)]


def read_frames(path: Path) -> list:
    import av

    with av.open(str(path)) as container:
        return [frame.to_image().convert("RGB") for frame in container.decode(container.streams.video[0])]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clip-dir", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    args = p.parse_args(argv)

    import open_clip
    import torch

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-H-14", pretrained=str(args.clip_dir / "open_clip_model.safetensors"), device="cuda", precision="fp16")
    tokenizer = open_clip.get_tokenizer("ViT-H-14")
    model.eval()
    scores = []
    for record_path in sorted(args.run_dir.glob("run_*.json")):
        record = json.loads(record_path.read_text())
        with torch.no_grad():
            text = model.encode_text(tokenizer([record["prompt"]]).cuda())
            text = text / text.norm(dim=-1, keepdim=True)
        for run in record["runs"]:
            frames = read_frames(args.run_dir / run["video"])
            picked = [frames[i] for i in frame_indices(len(frames))]
            with torch.no_grad():
                images = torch.stack([preprocess(f) for f in picked]).cuda().half()
                feats = model.encode_image(images)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                cosine = (feats @ text.T).squeeze(-1).float().cpu().numpy()
            scores.append({
                "run": run["run"],
                "role": run["role"],
                "prompt_index": record["prompt_index"],
                "seed": record["seed"],
                "frames_scored": len(picked),
                "clip_score": float(100.0 * np.mean(cosine)),
                "clip_score_frame_min": float(100.0 * np.min(cosine)),
                "clip_score_frame_max": float(100.0 * np.max(cosine)),
            })
            print(f"[clip_score] {run['run']}: {scores[-1]['clip_score']:.2f}", flush=True)
    out = {"model": "OpenCLIP ViT-H-14 laion2B-s32B-b79K", "frames_per_video": NUM_FRAMES, "scores": scores}
    (args.run_dir / "clip_scores.json").write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
