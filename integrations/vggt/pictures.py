"""Pictures of the notebook: 16 views of our own MuJoCo room with exact cameras and depth (own renders, Apache-2.0).

    $IMV_DATA/real2sim2real/envs/core/bin/python -m integrations.vggt.pictures

Writes assets/room/{NN.jpg, truth.npz}. `arc` are six neighbours on the path, `loop` are twelve views around the table.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from real2sim2real.fixtures import tabletop

OUT = Path(__file__).resolve().parent / "assets/room"
FRAMES, ARC, LOOP = 48, 6, 12


def main() -> None:
    cap = tabletop.render(n_frames=FRAMES)
    T_wc = np.linalg.inv(cap.camera_from_world_arkit)
    arc, loop = np.arange(ARC), np.linspace(0, FRAMES - 1, LOOP).round().astype(int)
    used = np.union1d(arc, loop)
    OUT.mkdir(parents=True, exist_ok=True)
    for k, i in enumerate(used):
        Image.fromarray(cap.images[i]).save(OUT / f"{k:02d}.jpg", quality=92)
    np.savez_compressed(OUT / "truth.npz", T_wc=T_wc[used], K=np.asarray(cap.K), depth=cap.depth[used].astype(np.float16),
                        arc=np.searchsorted(used, arc), loop=np.searchsorted(used, loop))
    print(len(used), "pictures in", OUT.name)


if __name__ == "__main__":
    main()
