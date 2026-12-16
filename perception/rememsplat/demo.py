"""One stream in, one Gaussian map out: a PLY file for any splat viewer, a picture sheet and the numbers.

    P=$REMEMSPLAT_ROOT/venv/bin/python
    $P -m perception.rememsplat.demo --scene room_s0.npz --out out/room                       # a scene of room.py
    $P -m perception.rememsplat.demo --scene room_s0.npz --export data/room                   # the same as pictures
    $P -m perception.rememsplat.demo --transforms data/room/transforms.json --depth-model DIR --out out/pictures

`--scene` uses the exact depth of the simulator for the unit of length. `--transforms` reads your own pictures in the
nerfstudio format (frames in capture order, 4 x 4 camera-to-world matrices with OpenGL axes, fl_x, fl_y, cx, cy). There
the unit comes from the metric depth model (perception.rememsplat.fetch depth). Every fifth view is held out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

GL = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenGL camera axes to OpenCV camera axes


def export(scene: Path, out: Path) -> None:
    """Write a scene file as PNG pictures and a transforms.json in the nerfstudio format."""
    from PIL import Image

    d = np.load(scene)
    (out / "images").mkdir(parents=True, exist_ok=True)
    frames = []
    for i, (rgb, T) in enumerate(zip(d["rgb"], d["T_wc"])):
        Image.fromarray(rgb).save(out / f"images/{i:04d}.png")
        frames.append({"file_path": f"images/{i:04d}.png", "transform_matrix": (T @ GL).tolist()})
    K, (h, w) = d["K"], d["rgb"].shape[1:3]
    meta = {"fl_x": K[0, 0], "fl_y": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "w": w, "h": h, "frames": frames}
    (out / "transforms.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(frames)} pictures in {out}")


def load(a, model) -> tuple[dict, str]:
    """The input dictionary of the model for all views of the stream."""
    from perception.rememsplat import upstream as U

    if a.scene:
        d = np.load(a.scene)
        return U.prepare(model, d["rgb"], d["K"], d["T_wc"], d["depth"]), "exact depth of the simulator"
    import infer  # scripts/infer.py of the pinned commit; load_model has put its folder on the path

    E = model.evaluator
    seq = infer.read_transforms(a.transforms, 0, 1)
    opts = argparse.Namespace(resize=U.SIDE, depth_cache=None, depth_model=str(a.depth_model), depth_process_res=504,
                              depth_max_views=8)
    data = E.attach_metric_depths(E.load_sequence(seq, U.SIDE), seq, opts, next(model.parameters()).device)
    return data, "metric depth model"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--scene", type=Path, help=".npz file of perception.recosplat.room or integrations.anysplat.scenes")
    src.add_argument("--transforms", type=Path, help="nerfstudio transforms.json")
    ap.add_argument("--depth-model", type=Path, help="folder of DA3NESTED-GIANT-LARGE, only for --transforms")
    ap.add_argument("--variant", default="full", help="a row of upstream.VARIANTS")
    ap.add_argument("--export", type=Path, help="write --scene as pictures with transforms.json and stop")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.export:
        export(a.scene, a.export)
        return
    if a.out is None or (a.transforms and a.depth_model is None):
        ap.error("--out is necessary; --transforms also needs --depth-model")
    from PIL import Image

    from perception.rememsplat import upstream as U

    model = U.load_model(U.VARIANTS[a.variant][0])
    U.set_variant(model, a.variant)
    data, unit = load(a, model)
    E, n = model.evaluator, len(data["image"])
    held = [i for i in range(n) if i % 5 == 2]
    stream = [i for i in range(n) if i % 5 != 2]
    part = {k: type(v)(v.data_[stream]) if hasattr(v, "data_") else v[stream] for k, v in data.items()}
    r = U.run_stream(model, part, keep_maps=False)
    device = next(model.parameters()).device
    picture = E.render_views(E.Gaussians(r.maps[-1].data_[0].to(device)), data, held, device, 4)
    truth = data["image"][held]
    score = E.image_metrics(picture, truth)
    a.out.mkdir(parents=True, exist_ok=True)
    E.save_ply(r.maps[-1], a.out / "map.ply")
    show = np.linspace(0, len(held) - 1, 6).round().astype(int)
    sheet = torch.cat([torch.cat([truth[i] for i in show], 2), torch.cat([picture[i] for i in show], 2)], 1)
    Image.fromarray((sheet.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(a.out / "held_out.png")
    info = {"variant": a.variant, "stream_views": len(stream), "held_out_views": len(held), "unit_from": unit,
            "unit_m": r.scale, "new_tokens": r.chunk_tokens, "gaussians": r.map_sizes[-1], "seconds": r.seconds,
            "peak_gb": r.peak_gb, "held_out_psnr_db": score["psnr"], "held_out_ssim": score["ssim"]}
    (a.out / "summary.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
