"""What the double normalization of upstream does to the RADIO summary vectors (ours).

  python -m vla.nemotron_vla.encoder_checks --demos DIR --out FILE [--device cpu]

Upstream models.py (extract_radio_features, lines 86 to 108) calls `radio_model.input_conditioner(x)` and then
`radio_model(x)`. The RADIO forward applies the same conditioner again (NVlabs/RADIO 4ffaf15,
radio/radio_model.py, line 196). We pass [0, 1] pixels one time.

For the first frame of the first episode of each task in DIR, the script computes the summary vector both ways:
  once    radio(x)                        (ours, what RADIO expects)
  twice   radio(input_conditioner(x))     (upstream)
It reports the cosine similarity of the two vectors of a frame, and the cosine similarities between tasks for
each way: a feature that separates tasks less well makes the VLA's job harder.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

from . import data, encoders, fetch


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demos", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    fetch.verify()
    encoders.deterministic(0, strict=False)
    demos = json.loads((args.demos / "demos.json").read_text())
    cam = demos["cameras"][0]
    first: dict[str, int] = {}
    for e in demos["episodes"]:
        first.setdefault(e["task"], e["episode"])
    names = list(first)
    frames = np.stack([data.load(args.demos / "episodes" / f"ep_{i:04d}.npz")[0][f"images_{cam}"][0]
                       for i in first.values()])

    radio, dim = encoders.load_radio(args.device)
    with torch.no_grad():
        x = encoders.to_unit_tensor(frames).to(args.device)
        once = radio(x)[0].float().cpu().numpy()
        twice = radio(radio.input_conditioner(x))[0].float().cpu().numpy()
        z1 = radio.input_conditioner(x)           # what the backbone sees: ours
        z2 = radio.input_conditioner(z1)          # what the backbone sees: upstream
    u1, u2 = unit(once), unit(twice)
    same = (u1 * u2).sum(1)
    off = ~np.eye(len(names), dtype=bool)
    c1, c2 = u1 @ u1.T, u2 @ u2.T
    result = {
        "camera": cam, "tasks": names, "radio_dim": dim, "device": args.device,
        "pixel_range": [float(x.min()), float(x.max())],
        "backbone_input_range": {"once": [round(float(z1.min()), 3), round(float(z1.max()), 3)],
                                 "twice": [round(float(z2.min()), 3), round(float(z2.max()), 3)]},
        "backbone_input_std": {"once": round(float(z1.std()), 3), "twice": round(float(z2.std()), 3)},
        "cosine_once_vs_twice": {n: round(float(v), 4) for n, v in zip(names, same)},
        "between_tasks_mean_cosine": {"once": round(float(c1[off].mean()), 4), "twice": round(float(c2[off].mean()), 4)},
        "between_tasks_max_cosine": {"once": round(float(c1[off].max()), 4), "twice": round(float(c2[off].max()), 4)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"[encoder_checks] cosine once vs twice: min {same.min():.4f}, mean {same.mean():.4f}; "
          f"between tasks mean: once {result['between_tasks_mean_cosine']['once']}, "
          f"twice {result['between_tasks_mean_cosine']['twice']} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
