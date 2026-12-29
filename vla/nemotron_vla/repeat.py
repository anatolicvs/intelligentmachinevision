"""Compare a short second collection with the first episodes of the main collection (ours).

  python -m vla.nemotron_vla.repeat --main DIR --again DIR --out FILE

Both folders hold a demos.json. For each task (MetaWorld) or goal (SO-101) the script pairs the first episodes
of both runs and compares their digests: physics (observations and actions) and images. Physics must be equal
bit for bit; images may differ in a few pixels (GPU rasterization), so the script also counts those pixels.
Exit status 0 if the physics of all pairs is equal.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

from . import data


def first_by_group(demos: dict, n: int) -> dict[str, list[dict]]:
    key = "task" if demos["episodes"] and "task" in demos["episodes"][0] else "goal"
    groups: dict[str, list[dict]] = {}
    for e in demos["episodes"]:
        groups.setdefault(e[key], []).append(e)
    return {g: eps[:n] for g, eps in groups.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--main", type=pathlib.Path, required=True)
    parser.add_argument("--again", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    a = json.loads((args.main / "demos.json").read_text())
    b = json.loads((args.again / "demos.json").read_text())
    ga = first_by_group(a, 10**9)
    gb = first_by_group(b, 10**9)
    pairs = []
    for g, eps_b in gb.items():
        for ea, eb in zip(ga.get(g, []), eps_b):
            row = {"group": g, "episode_main": ea["episode"], "episode_again": eb["episode"],
                   "physics_equal": ea["physics_digest"] == eb["physics_digest"],
                   "images_equal": ea["digest"] == eb["digest"]}
            if not row["images_equal"] and row["physics_equal"]:
                xa, _ = data.load(args.main / "episodes" / f"ep_{ea['episode']:04d}.npz")
                xb, _ = data.load(args.again / "episodes" / f"ep_{eb['episode']:04d}.npz")
                diff = {k: int((xa[k] != xb[k]).sum()) for k in xa if k.startswith("images_")}
                row["image_pixels_differing"] = diff
                row["image_values_total"] = int(sum(xa[k].size for k in diff))
                row["image_max_abs_diff"] = int(max(np.abs(xa[k].astype(int) - xb[k].astype(int)).max() for k in diff))
            pairs.append(row)
    ok = bool(pairs) and all(p["physics_equal"] for p in pairs)
    result = {"pairs": pairs, "physics_equal_all": ok,
              "images_equal_all": all(p["images_equal"] for p in pairs)}
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"[repeat] {len(pairs)} episode pairs: physics equal {sum(p['physics_equal'] for p in pairs)}/{len(pairs)}, "
          f"images equal {sum(p['images_equal'] for p in pairs)}/{len(pairs)} -> {args.out}")
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
