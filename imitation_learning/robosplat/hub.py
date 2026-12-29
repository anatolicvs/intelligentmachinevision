"""Stage the policies of the RoboSplat lesson for the Hugging Face Hub (ours). Standard library only. No upload.

  python -m imitation_learning.robosplat.hub --out $IMV_DATA/hf_staging/so101-robosplat-mujoco

The folder gets the 18 main policies (6 sources x 3 seeds), their train.json and evaluation records, the code that
loads them (policy.py, pins.py), the result tables, a model card and SHA256SUMS. Every policy trained on data of
our MuJoCo world only: no RoboSplat data, no Inria rasterizer. A person checks the folder and uploads it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil

from . import pins

CARD = """---
license: apache-2.0
library_name: pytorch
pipeline_tag: robotics
tags: [robotics, imitation-learning, gaussian-splatting, mujoco, so101, robosplat]
---

# SO-101 RoboSplat policies (MuJoCo)

Visuomotor policies for the SO-101 arm in MuJoCo Playground `SO101PickCube`: lift a cube to a fixed goal.
Each policy reads two 128 x 128 camera images and 6 joint positions. It predicts 10 joint-target actions.
The policies come from a lesson that rebuilds RoboSplat (arXiv 2504.13175) for the SO-101 in MuJoCo.
The lesson code and its README: `imitation_learning/robosplat/` of the source repository.

## Data

| Source | Training data |
|---|---|
| `one_2d` | The one source demonstration, MuJoCo images, 2D augmentation |
| `gen_pose` | 200 generated demonstrations, gsplat images of new cube poses |
| `gen_full` | 200 generated demonstrations, gsplat images with light, camera and table edits |
| `real` | 200 expert demonstrations with MuJoCo images |
| `real_2d` | The `real` data with 2D augmentation |
| `mix` | 100 `real` + 100 `gen_full` |

All demonstrations and images come from our MuJoCo world and from splats trained on MuJoCo renders.
The expert is our PPO policy (MuJoCo Playground, `rsl_rl`). No real robot and no third-party data took part.

## Results (MuJoCo closed loop)

Success: the cube centre is within 5 cm of the goal at the last of 300 steps.
A cell: pooled rate in % over 3 seeds x 50 episodes, [95 % Wilson interval], (range of the seed rates).

{results}

## Use

```python
import torch
from policy import load, TemporalEnsemble   # policy.py and pins.py of this folder
policy, meta = load("policies/gen_full/seed0/policy.pt")
# imgs: [side, front], each (B, 128, 128, 3) uint8; q: (B, 6) joint positions in rad
# chunk = policy.act_chunk(imgs, q)          # (B, 10, 6) normalized actions
# ctrl = HOVER + action_scale * action      (pins.HOVER; action scale of the environment)
```

## Limits

- Simulation only. Nobody ran these policies on a physical SO-101.
- One fixed goal, one cube size, two fixed camera poses (the camera axis tests small moves only).
- The generated demonstrations have no contact physics: the cube follows the gripper after the grasp.

## License

Apache-2.0: weights, code and results. MuJoCo Playground and MuJoCo Menagerie `robotstudio_so101` are Apache-2.0.
"""


def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for src in pins.SOURCES:
        for s in pins.TRAIN_SEEDS:
            run = pins.path("runs", f"{src}_n{1 if src == 'one_2d' else pins.N_DEMOS}_s{s}")
            if not (run / "policy.pt").exists():
                print(f"[hub] missing {run}")
                continue
            dst = out / "policies" / src / f"seed{s}"
            dst.mkdir(parents=True, exist_ok=True)
            for f in ["policy.pt", "train.json", *sorted(x.name for x in run.glob("eval_*.json"))]:
                shutil.copy2(run / f, dst / f)
            n += 1
    for f in ("policy.py", "pins.py"):
        shutil.copy2(pins.HERE / f, out / f)
    res = pins.HERE / "results"
    for f in ("results.md", "results.json"):
        if (res / f).exists():
            shutil.copy2(res / f, out / f)
    table = (res / "results.md").read_text() if (res / "results.md").exists() else "(no results yet)"
    (out / "README.md").write_text(CARD.replace("{results}", table.strip()))
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(out)}\n" for p in files))
    print(json.dumps({"out": str(out), "policies": n, "files": len(files)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
