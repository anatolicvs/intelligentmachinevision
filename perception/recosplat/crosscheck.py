"""Check the wrapper and the scores of this lesson against the upstream evaluation, scene by scene.

The upstream script scores RealEstate10K with its own loader and its own renderer. This script reads the same scenes
with the code of the lesson (own loader below, `upstream.run_stream`, gsplat, `views.image_scores`) and compares the
PSNR of each scene. Both use the true target poses in the posed mode, so no random step is left.

    python -m perception.recosplat.crosscheck --chunk DIR/test/000000.torch --upstream DIR/per_scene.json \
        --protocol FILE.json --out FILE.json
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from integrations.anysplat import metrics as M
from perception.recosplat import upstream as U
from perception.recosplat import views as V


def square(jpeg: bytes, side: int = U.SIDE) -> tuple[np.ndarray, float, float]:
    """Decode, scale the short side to `side`, cut the centre. Returns the picture and how much K_x and K_y grow."""
    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    w, h = img.size
    k = side / min(w, h)
    nw, nh = round(w * k), round(h * k)
    img = img.resize((nw, nh), Image.LANCZOS)
    x, y = (nw - side) // 2, (nh - side) // 2
    return np.asarray(img.crop((x, y, x + side, y + side)), np.float32) / 255.0, nw / side, nh / side


def read_scene(raw: dict, index: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pictures (V, 224, 224, 3), K (V, 3, 3) normalized, T_wc (V, 4, 4) of the views in `index`.

    A camera row holds fx, fy, cx, cy (normalized), two zeros and the 3 x 4 world-to-camera matrix."""
    pics, Ks, Ts = [], [], []
    for i in index:
        p, gx, gy = square(raw["images"][i].numpy().tobytes())
        row = raw["cameras"][i].double().numpy()
        Ks.append([[row[0] * gx, 0, row[2]], [0, row[1] * gy, row[3]], [0, 0, 1]])
        E = np.eye(4)
        E[:3] = row[6:].reshape(3, 4)
        pics.append(p)
        Ts.append(np.linalg.inv(E))
    return np.stack(pics), np.array(Ks), np.stack(Ts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chunk", type=Path, nargs="+", required=True)
    ap.add_argument("--upstream", type=Path, required=True, help="per_scene.json of the posed mode")
    ap.add_argument("--protocol", type=Path, required=True, help="upstream index file with context and target views")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=20)
    a = ap.parse_args()
    device = torch.device("cuda")
    protocol = json.loads(a.protocol.read_text())
    theirs = {r["scene"]: r for r in json.loads(a.upstream.read_text())}
    encoder = U.load_model(device)
    U.set_mode(encoder, "posed_calibrated")
    rows = []
    for raw in (r for c in a.chunk for r in torch.load(c, weights_only=True)):
        key = raw["key"]
        if key not in theirs or protocol.get(key) is None or len(rows) >= a.limit:
            continue
        ctx, tgt = protocol[key]["context"], protocol[key]["target"]
        pics, K, T = read_scene(raw, ctx + tgt)
        n = len(ctx)
        r = U.run_stream(encoder, V.to_tensor(pics[:n], device), K[:n], T[:n])
        T_tgt = np.linalg.inv(T[0]) @ T[n:]
        T_tgt[:, :3, 3] *= r.scale
        with torch.no_grad():
            img = U.render(U.prune(r.gaussians), torch.tensor(T_tgt, dtype=torch.float32, device=device),
                           torch.tensor(K[n:], dtype=torch.float32, device=device))[0].clamp(0, 1)
        mine = float(np.mean([M.psnr(p, q) for p, q in zip(img.cpu().numpy(), pics[n:].transpose(0, 3, 1, 2))]))
        rows.append({"scene": key, "lesson_psnr": mine, "upstream_psnr": theirs[key]["psnr"]})
        print(json.dumps(rows[-1]), flush=True)
    d = np.array([r["lesson_psnr"] - r["upstream_psnr"] for r in rows])
    out = {"protocol": a.protocol.stem, "mode": "posed_calibrated", "scenes": len(rows), "mean_difference_db": d.mean(),
           "largest_difference_db": np.abs(d).max()}
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
