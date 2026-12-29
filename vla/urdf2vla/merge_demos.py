"""Merge urdf2vla demonstration files (HDF5, urdf2vla_format 2) into one file for convert_dataset.

Several GPUs collect into several projects at once (franka@c0, franka@c1, ...). convert_dataset reads one file,
datasets/<name>.hdf5. This script copies the episodes of all inputs into one new file as data/demo_0 ... demo_N-1.
It copies the attributes of the first input's "data" group and stops when an input disagrees in a field that
changes the meaning of a frame (robot, joint order, cameras, VLA interface, frame rate).

    python -m vla.urdf2vla.merge_demos OUT.hdf5 IN1.hdf5 IN2.hdf5 ...

Python with h5py: the GR00T venv ($URDF2VLA_DATA/gr00t_venv/bin/python).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py

# a frame means the same thing in two files only when these attributes of "data" are equal
MUST_MATCH = ("urdf2vla_format", "robot_name", "env_id", "fps", "action_names", "state_names",
              "joint_names_sim_order", "cameras", "vla_interface")


def _attr(g: h5py.Group, key: str):
    v = g.attrs.get(key)
    return v.decode() if isinstance(v, bytes) else (v.item() if hasattr(v, "item") else v)


def check_compatible(groups: list[tuple[str, h5py.Group]]) -> list[str]:
    """Return one message for each MUST_MATCH attribute that differs from the first input."""
    (name0, g0), errors = groups[0], []
    for name, g in groups[1:]:
        for k in MUST_MATCH:
            if _attr(g, k) != _attr(g0, k):
                errors.append(f"{name}: attribute {k} differs from {name0}")
    return errors


def merge(out: Path, inputs: list[Path], only_success: bool = True) -> dict:
    files = [h5py.File(p, "r") for p in inputs]
    try:
        groups = [(p.name, f["data"]) for p, f in zip(inputs, files)]
        errors = check_compatible(groups)
        if errors:
            raise ValueError("; ".join(errors))
        out.parent.mkdir(parents=True, exist_ok=True)
        counts, n = [], 0
        with h5py.File(out, "w") as fo:
            dst = fo.create_group("data")
            for k, v in groups[0][1].attrs.items():
                dst.attrs[k] = v
            for p, (_, g) in zip(inputs, groups):
                # demo_0, demo_1, ..., demo_10: sort by number so that the order is the order of collection
                keys = sorted(g.keys(), key=lambda s: int(s.rsplit("_", 1)[-1]))
                kept = 0
                for k in keys:
                    if only_success and not bool(g[k].attrs.get("success", True)):
                        continue
                    g.copy(g[k], dst, name=f"demo_{n}")
                    dst[f"demo_{n}"].attrs["merged_from"] = f"{p.name}:{k}"
                    n, kept = n + 1, kept + 1
                counts.append({"file": str(p), "episodes": len(keys), "kept": kept})
            dst.attrs["total"] = n
            dst.attrs["merged_from"] = json.dumps([c["file"] for c in counts])
        return {"out": str(out), "episodes": n, "inputs": counts}
    finally:
        for f in files:
            f.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("inputs", type=Path, nargs="+")
    ap.add_argument("--keep-failed", action="store_true", help="also copy episodes with success = False")
    a = ap.parse_args(argv)
    if a.out.exists():
        print(f"[merge_demos] {a.out} exists: remove it first", file=sys.stderr)
        return 1
    r = merge(a.out, a.inputs, only_success=not a.keep_failed)
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
