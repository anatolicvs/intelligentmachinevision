"""Checkpoints in the Hugging Face format: safetensors for the arrays, JSON for the rest (ours).

  python -m vla.nemotron_vla.hub export --checkpoint ckpt/so101_state_centered.pt --out DIR
  python -m vla.nemotron_vla.hub check --checkpoint ckpt/so101_state_centered.pt --folder DIR

train.py writes a torch pickle (.pt). A pickle can run code when it loads, so the Hub copy holds no pickle:
  DIR/model.safetensors   the weights ("model.<name>"), the instruction vectors ("text_emb"), the centering
                          vector ("text_center", only for --text-center) and the normalization ("norm.state.mean",
                          "norm.state.std", "norm.action.mean", "norm.action.std")
  DIR/config.json         model sizes, training settings, cameras, state columns, instructions, digests
load() reads either form and returns the same dictionary, so VLAPolicy takes both. It refuses a .pt file with code.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch
from safetensors.numpy import load_file as load_np
from safetensors.numpy import save_file as save_np

FORMAT = "nemotron-vla-hub/1"
NORM_KEYS = [(part, stat) for part in ("state", "action") for stat in ("mean", "std")]
META_KEYS = ["name", "config", "train", "cameras", "state_slices", "texts", "losses", "features_digest",
             "upstream_commit", "upstream_models_sha256", "weights_digest"]
# A train.py checkpoint holds tensors, plain values and float32 arrays. torch.load must allow the arrays by name.
ARRAY_GLOBALS = [np.ndarray, np.dtype, type(np.dtype(np.float32)), np.empty(0).__reduce__()[0]]


def export(ck: dict, out: pathlib.Path) -> dict:
    """Write ck (the dictionary of a train.py checkpoint) to out as model.safetensors and config.json."""
    arrays = {f"model.{k}": v.detach().cpu().contiguous().numpy() for k, v in ck["state_dict"].items()}
    arrays["text_emb"] = np.ascontiguousarray(np.asarray(ck["text_emb"], np.float32))
    if ck.get("text_center") is not None:
        arrays["text_center"] = np.ascontiguousarray(np.asarray(ck["text_center"], np.float32))
    normalized = {}
    for part, stat in NORM_KEYS:
        s = ck["norm"][part]
        normalized[part] = s is not None
        if s is not None:
            arrays[f"norm.{part}.{stat}"] = np.asarray(s[stat], np.float32)
    meta = {k: ck[k] for k in META_KEYS if k in ck}
    meta["state_slices"] = [list(s) for s in ck["state_slices"]]
    meta.update(format=FORMAT, normalized=normalized, text_centered=ck.get("text_center") is not None,
                state_dict_keys=list(ck["state_dict"]))
    out.mkdir(parents=True, exist_ok=True)
    save_np(arrays, str(out / "model.safetensors"), metadata={"format": FORMAT})
    (out / "config.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def load(path: str | pathlib.Path) -> dict:
    """A train.py .pt file or an export() folder -> the checkpoint dictionary."""
    path = pathlib.Path(path)
    if not path.is_dir():
        with torch.serialization.safe_globals(ARRAY_GLOBALS):
            return torch.load(path, map_location="cpu", weights_only=True)
    meta = json.loads((path / "config.json").read_text())
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path}: format {meta.get('format')!r}, expected {FORMAT!r}")
    arrays = load_np(str(path / "model.safetensors"))
    ck = {k: meta[k] for k in META_KEYS if k in meta}
    ck["state_slices"] = [tuple(s) for s in meta["state_slices"]]
    ck["state_dict"] = {k: torch.from_numpy(arrays[f"model.{k}"].copy()) for k in meta["state_dict_keys"]}
    ck["text_emb"] = arrays["text_emb"]
    ck["text_center"] = arrays.get("text_center")
    ck["norm"] = {part: ({stat: arrays[f"norm.{part}.{stat}"].tolist() for stat in ("mean", "std")}
                         if meta["normalized"][part] else None) for part in ("state", "action")}
    return ck


def same(a: dict, b: dict) -> list[str]:
    """Names of the fields in which two checkpoint dictionaries differ (empty: equal, bit for bit)."""
    diff = []
    if list(a["state_dict"]) != list(b["state_dict"]):
        diff.append("state_dict keys")
    for k in a["state_dict"]:
        if k in b["state_dict"] and not torch.equal(a["state_dict"][k].cpu(), b["state_dict"][k].cpu()):
            diff.append(f"state_dict.{k}")
    if not np.array_equal(np.asarray(a["text_emb"], np.float32), np.asarray(b["text_emb"], np.float32)):
        diff.append("text_emb")
    ca, cb = a.get("text_center"), b.get("text_center")
    if (ca is None) != (cb is None) or (ca is not None and not np.array_equal(np.float32(ca), np.float32(cb))):
        diff.append("text_center")
    for part, stat in NORM_KEYS:
        sa, sb = a["norm"][part], b["norm"][part]
        if (sa is None) != (sb is None) or (sa is not None and
                                            not np.array_equal(np.float32(sa[stat]), np.float32(sb[stat]))):
            diff.append(f"norm.{part}.{stat}")
    for k in META_KEYS:
        va, vb = a.get(k), b.get(k)
        if k == "state_slices":
            va, vb = [list(s) for s in va], [list(s) for s in vb]
        if va != vb:
            diff.append(k)
    return diff


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--checkpoint", type=pathlib.Path, required=True)
    e.add_argument("--out", type=pathlib.Path, required=True)
    c = sub.add_parser("check")
    c.add_argument("--checkpoint", type=pathlib.Path, required=True)
    c.add_argument("--folder", type=pathlib.Path, required=True)
    args = parser.parse_args()
    if args.cmd == "export":
        meta = export(load(args.checkpoint), args.out)
        diff = same(load(args.checkpoint), load(args.out))
        print(f"[hub] {meta['name']} -> {args.out}; read back: {'identical' if not diff else 'DIFFERS: ' + ', '.join(diff)}")
        return 0 if not diff else 3
    diff = same(load(args.checkpoint), load(args.folder))
    print(f"[hub] {args.checkpoint.name} vs {args.folder}: {'identical' if not diff else 'DIFFERS: ' + ', '.join(diff)}")
    return 0 if not diff else 3


if __name__ == "__main__":
    sys.exit(main())
