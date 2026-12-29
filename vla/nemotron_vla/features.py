"""Frozen-encoder features of a demonstration folder (ours): RADIO for each frame, Nemotron for each text.

  python -m vla.nemotron_vla.features --demos DIR --out FILE [--extra-text TEXT ...]

DIR holds demos.json and episodes/ep_*.npz (from metaworld_stage.py collect or so101_sim.py collect).
FILE (features.npz) holds, for all N steps of all episodes:
  radio_<camera>  float32 (N, 2304)  RADIO v2.5-B summary vector of the frame
  obs             float32 (N, S)     full observation of the step
  actions         float32 (N, A)
  instruction_id  int32 (N,)         row of text_emb
  episode         int32 (N,)
  text_emb        float32 (K, 4480)  Nemotron mean-pooled last hidden state of each text
meta: texts (K), cameras, sources and digests. The training instructions come first, then the extra texts
(paraphrases or new instructions for the evaluation). Training then needs no image and no language model.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

from . import data, encoders, fetch, pins, upstream


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--demos", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--extra-text", nargs="*", default=[])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    manifest = fetch.verify()
    upstream.models()                                   # fails early if the pinned upstream code is missing
    encoders.deterministic(0, strict=False)
    demos = json.loads((args.demos / "demos.json").read_text())
    cams = demos["cameras"]
    start = time.time()

    radio, dim = encoders.load_radio(args.device)
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ["obs", "actions", "instruction_id", "episode"]}
    parts.update({f"radio_{c}": [] for c in cams})
    files = sorted((args.demos / "episodes").glob("ep_*.npz"))
    if len(files) != len(demos["episodes"]):
        raise SystemExit(f"[features] {len(files)} episode files, demos.json lists {len(demos['episodes'])}")
    for i, f in enumerate(files):
        arrays, meta = data.load(f)
        for c in cams:
            parts[f"radio_{c}"].append(encoders.radio_features(radio, arrays[f"images_{c}"], args.device))
        n = len(arrays["actions"])
        parts["obs"].append(arrays["obs"].astype(np.float32))
        parts["actions"].append(arrays["actions"].astype(np.float32))
        parts["instruction_id"].append(arrays["instruction_id"].astype(np.int32))
        parts["episode"].append(np.full(n, meta["episode"], np.int32))
        if i % 20 == 0:
            print(f"[features] RADIO {i + 1}/{len(files)} episodes", flush=True)
    encoders.unload(radio)
    out = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
    radio_seconds = time.time() - start

    texts = list(demos["instructions"]) + [t for t in args.extra_text if t not in demos["instructions"]]
    table = encoders.instruction_embeddings(texts, args.device)
    out["text_emb"] = np.stack([table[t] for t in texts]).astype(np.float32)
    meta = {
        "texts": texts, "train_texts": len(demos["instructions"]), "cameras": cams, "radio_dim": dim,
        "nemotron_dim": int(out["text_emb"].shape[1]), "steps": int(len(out["actions"])),
        "episodes": len(files), "demos_digest": demos["digest"], "demos_physics_digest": demos.get("physics_digest"),
        "radio_weights_sha256": manifest["radio_weights"]["sha256"], "nemotron_revision": manifest["nemotron"]["revision"],
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seconds": {"radio": round(radio_seconds, 1), "total": round(time.time() - start, 1)},
        # How far apart are the instruction vectors? Cosine similarity of each pair.
        "text_cosine": cosine_table(out["text_emb"]),
    }
    digest = data.save(args.out, out, meta)
    print(f"[features] {meta['steps']} steps, cameras {cams}, RADIO dim {dim}, {len(texts)} texts, "
          f"{meta['seconds']['total']} s, digest {digest[:16]} -> {args.out}")
    return 0


def cosine_table(emb: np.ndarray) -> list[list[float]]:
    u = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    return np.round(u @ u.T, 4).tolist()


if __name__ == "__main__":
    sys.exit(main())
