"""Images of the generated demonstrations from the Gaussian splat, and the splat-to-MuJoCo gap (ours). GPU side.

  python -m imitation_learning.robosplat.render demos --variant pose --shard 0 --shards 4
  python -m imitation_learning.robosplat.render demos --variant full --shard 0 --shards 4
  python -m imitation_learning.robosplat.render gap                 # splat against MuJoCo on recorded episodes
  python -m imitation_learning.robosplat.render figure              # one demonstration -> many (README figure)

Variant pose: the cube pose changes only (RoboSplat Sec. IV-B1). Variant full: each frame also takes, each with
probability pins.EDIT_PROB, a lighting edit, a camera edit (both cameras) and a textured table plane.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from . import pins, textures
from .cameras import jitter_camera
from .splat import Scene, lpips_model, psnr

CHUNK = 50  # frames per rasterization call


def background() -> tuple:
    """Background colour of the splat: median of the top image rows of the source demonstration (far floor)."""
    src = np.load(pins.path("data", "source", "ep_0000.npz"))
    top = np.concatenate([src[f"img_{c}"][0, :4].reshape(-1, 3) for c in pins.CAMERAS])
    return tuple((np.median(top, 0) / 255.0).tolist())


def render_episode(sc: Scene, ep: dict, variant: str, rng: np.random.Generator, gen: torch.Generator, bg) -> dict:
    n = len(ep["q"])
    names = list(pins.CAMERAS)
    edits = {"light": np.zeros(n, bool), "camera": np.zeros(n, bool), "table": np.zeros(n, bool)}
    cams = [[pins.CAMERAS[c] for c in names] for _ in range(n)]
    scale = np.ones((n, 3), np.float32)
    offset = np.zeros((n, 3), np.float32)
    table = np.zeros(n, int)
    if variant == "full":
        for k in edits:
            edits[k] = rng.uniform(size=n) < pins.EDIT_PROB
        scale = rng.uniform(*pins.LIGHT_SCALE, (n, 3)).astype(np.float32)
        offset = rng.uniform(*pins.LIGHT_OFFSET, (n, 3)).astype(np.float32)
        table = rng.integers(pins.TABLE_BANK, size=n)
        for t in np.where(edits["camera"])[0]:
            cams[t] = [jitter_camera(pins.CAMERAS[c], pins.CAM_JITTER, rng) for c in names]
    out = np.zeros((n, len(names), pins.IMAGE, pins.IMAGE, 3), np.uint8)
    # Frames with and without the table plane have different Gaussian counts: render them in separate calls.
    for has_table in (False, True):
        for has_light in (False, True):
            idx = np.where((edits["table"] == has_table) & (edits["light"] == has_light))[0]
            for s in range(0, len(idx), CHUNK):
                f = idx[s:s + CHUNK]
                light = None
                if has_light:
                    light = (torch.as_tensor(scale[f], device=sc.dev), torch.as_tensor(offset[f], device=sc.dev), gen)
                img = sc.render(ep["bodies"][f], ep["cube"][f], [cams[t] for t in f], pins.IMAGE, light=light,
                                table_idx=table[f] if has_table else None, bg=bg)
                out[f] = (img * 255).round().byte().cpu().numpy()
    res = {f"img_{c}": out[:, i] for i, c in enumerate(names)}
    res["edits"] = np.stack([edits["light"], edits["camera"], edits["table"]], 1)
    return res


def cmd_demos(args) -> int:
    t0 = time.time()
    summary = json.loads(pins.path("data", "gen_plan", "summary.json").read_text())
    kept = summary["kept"][:pins.N_DEMOS if args.variant == "pose" else pins.SCALING_N[-1]]
    mine = kept[args.shard::args.shards]
    sc = Scene()
    sc.set_table_bank([textures.make(np.random.default_rng([pins.GEN_SEED, 7, k])) for k in range(pins.TABLE_BANK)])
    bg = background()
    out_dir = pins.path("data", f"gen_{args.variant}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in mine:
        dst = out_dir / f"ep_{i:04d}.npz"
        if dst.exists():
            continue
        ep = dict(np.load(pins.path("data", "gen_plan", f"ep_{i:04d}.npz")))
        rng = np.random.default_rng([pins.GEN_SEED, 1, i])
        gen = torch.Generator(device=sc.dev).manual_seed(pins.GEN_SEED * 100_000 + i)
        imgs = render_episode(sc, ep, args.variant, rng, gen, bg)
        tmp = dst.with_suffix(".tmp.npz")
        np.savez(tmp, q=ep["q"], action=ep["action"], **imgs, meta=ep["meta"])
        tmp.rename(dst)
    secs = time.time() - t0
    facts = {"variant": args.variant, "shard": args.shard, "demos": len(mine), "seconds": round(secs, 1),
             "frames_per_s": len(mine) * pins.DEMO_STEPS / max(secs, 1e-9),
             "max_mem_gib": torch.cuda.max_memory_allocated() / 2**30, "gpu": torch.cuda.get_device_name(0)}
    (out_dir / f"render_shard{args.shard}.json").write_text(json.dumps(facts, indent=1) + "\n")
    print(f"[render] {args.variant} shard {args.shard}: {len(mine)} demos in {secs:.0f} s "
          f"({facts['frames_per_s']:.0f} frames/s, {facts['max_mem_gib']:.1f} GiB)")
    return 0


@torch.no_grad()
def cmd_gap(args) -> int:
    """PSNR and LPIPS of the splat render against the MuJoCo render on recorded episodes (same q, same cube)."""
    sc = Scene()
    bg = background()
    net = lpips_model()
    files = [pins.path("data", "source", "ep_0000.npz")]
    files += sorted(pins.path("data", "real").glob("ep_*.npz"))[:args.real]
    rows = {c: {"psnr": [], "lpips": [], "phase": []} for c in pins.CAMERAS}
    names = list(pins.CAMERAS)
    for fp in files:
        ep = dict(np.load(fp))
        n = len(ep["q"])
        carried = (ep["cube"][:, 2, 3] > ep["cube"][0, 2, 3] + 0.01)
        for s in range(0, n, CHUNK):
            f = np.arange(s, min(n, s + CHUNK))
            img = sc.render(ep["bodies"][f], ep["cube"][f], [[pins.CAMERAS[c] for c in names]] * len(f),
                            pins.IMAGE, bg=bg)
            for i, c in enumerate(names):
                gt = torch.as_tensor(ep[f"img_{c}"][f], device=sc.dev).float() / 255.0
                rows[c]["psnr"] += psnr(img[:, i], gt).cpu().tolist()
                rows[c]["lpips"] += net(img[:, i].permute(0, 3, 1, 2) * 2 - 1,
                                        gt.permute(0, 3, 1, 2) * 2 - 1).flatten().cpu().tolist()
                rows[c]["phase"] += carried[f].tolist()
    res = {"episodes": len(files), "frames_per_camera": len(rows[names[0]]["psnr"]), "per_camera": {}}
    for c in names:
        p, lp, ph = (np.asarray(rows[c][k]) for k in ("psnr", "lpips", "phase"))
        res["per_camera"][c] = {"psnr_mean": float(p.mean()), "psnr_p10": float(np.percentile(p, 10)),
                                "lpips_mean": float(lp.mean()), "lpips_p90": float(np.percentile(lp, 90)),
                                "psnr_cube_on_table": float(p[~ph].mean()),
                                "psnr_cube_carried": float(p[ph].mean()) if ph.any() else None}
    res["splat_test_views"] = {w: json.loads(pins.path("splat", f"{w}.json").read_text())["test"]
                               for w in ("scene", "cube")}
    out = pins.path("results", "gap.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    # Side by side images of one frame for the README.
    ep = dict(np.load(files[0]))
    t = int(np.argmax(ep["cube"][:, 2, 3] > ep["cube"][0, 2, 3] + 0.03))
    img = sc.render(ep["bodies"][[0, t]], ep["cube"][[0, t]], [[pins.CAMERAS[c] for c in names]] * 2, pins.IMAGE,
                    bg=bg)
    img = (img * 255).round().byte().cpu().numpy()
    rows_img = [np.concatenate([np.concatenate([ep[f"img_{c}"][k], img[j, i]], 1) for i, c in enumerate(names)], 1)
                for j, k in enumerate([0, t])]
    name = "gap_mujoco_vs_splat_headlight.png" if pins.HEADLIGHT else "gap_mujoco_vs_splat.png"
    _save_png(np.concatenate(rows_img, 0), pins.HERE / "figures" / name)
    print("[render] gap: " + ", ".join(f"{c} PSNR {res['per_camera'][c]['psnr_mean']:.2f} dB LPIPS "
                                        f"{res['per_camera'][c]['lpips_mean']:.3f}" for c in names))
    return 0


def _save_png(img: np.ndarray, path) -> None:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path, optimize=True)


def cmd_figure(args) -> int:
    """One source demonstration (MuJoCo images) and generated ones (splat images), side camera, three times."""
    src = dict(np.load(pins.path("data", "source", "ep_0000.npz")))
    summary = json.loads(pins.path("data", "gen_plan", "summary.json").read_text())
    kept = summary["kept"]
    times = [0, 40, 120]
    cols = [np.concatenate([src["img_side"][t] for t in times], 0)]
    for v, picks in (("pose", kept[:3]), ("full", kept[3:6])):
        for i in picks:
            ep = np.load(pins.path("data", f"gen_{v}", f"ep_{i:04d}.npz"))
            cols.append(np.concatenate([ep["img_side"][t] for t in times], 0))
    pad = np.full((pins.IMAGE * len(times), 6, 3), 255, np.uint8)
    grid = [cols[0], pad, pad] + [x for c in cols[1:] for x in (c, pad)]
    _save_png(np.concatenate(grid[:-1], 1), pins.HERE / "figures" / "one_demo_to_many.png")
    print("[render] figure written")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("demos")
    p.add_argument("--variant", choices=("pose", "full"), required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p = sub.add_parser("gap")
    p.add_argument("--real", type=int, default=20, help="real episodes besides the source episode")
    sub.add_parser("figure")
    a = ap.parse_args()
    return {"demos": cmd_demos, "gap": cmd_gap, "figure": cmd_figure}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
