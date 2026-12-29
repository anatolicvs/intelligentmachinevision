"""Ask the released model what render-and-compare does: inject a known pose error and watch the new Gaussians.

The stream runs in the posed mode. In this mode the pose of a view reaches the network only through the render of the
scene so far, so the render is the only place where a wrong pose can show. The test chunk is the last chunk of the
stream. All its cameras get the same error E: pose T E instead of T.

* full correction: the network moves its points x to E^-1 x. Then T E E^-1 x = T x and the scene stays right.
* no correction: the points stay at x, and the scene carries the whole error.

`corrected share` is the least-squares factor c in  (x' - x) = c (E^-1 x - x)  over the visible points. c = 1 is a
full correction, c = 0 none, a negative c makes the error larger. The head can also answer in another way: it can make
the new points transparent. So the script also records the mean opacity of the new points and the share above the
render limit of 0.005.

Two kinds of error: a turn about a fixed axis near the image plane, and a step to the side. The step is a fraction of
the median depth, so a step of 0.02 moves the picture by about as much as a turn of 1.1 degrees.

Arms: "compare" is the released model. "blind" replaces the render by the learned first-chunk embedding, which tells
the network that no scene exists yet. The network saw this embedding only for first chunks, so "blind" is an
intervention on the released weights. It is not the ablation of the paper, which trains a second model.

Two sources of streams: the MuJoCo scenes (`--scenes`) and real videos of RealEstate10K (`--chunks`).

    python -m perception.recosplat.probe --scenes DIR --out FILE.json
    python -m perception.recosplat.probe --chunks DIR/test/*.torch --protocol FILE.json --out FILE.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

import numpy as np
import torch

from integrations.anysplat import metrics as M
from perception.recosplat import pose_gap as P
from perception.recosplat import upstream as U
from perception.recosplat import views as V

ERRORS = [("none", 0.0), *(("turn", d) for d in (0.5, 1.0, 2.0, 4.0, 8.0)),
          *(("step", f) for f in (0.01, 0.02, 0.04, 0.08))]


@contextlib.contextmanager
def blind(encoder, on: bool, log: dict | None = None):
    """Replace the guidance render of every chunk by the first-chunk embedding. `log` receives the last RGB render."""
    r = encoder.guidance_renderer
    original = r.render

    def render(acc, poses, intrinsics, shape):
        out = original(acc, poses, intrinsics, shape)
        if log is not None and acc.end > 0:
            log["render"] = out[0, :, :3].float()
        if on and acc.end > 0:
            return r.first_chunk_guidance_embed.view(1, 1, -1, 1, 1).expand_as(out).contiguous()
        return out

    r.render = render
    try:
        yield
    finally:
        del r.render


@contextlib.contextmanager
def local_points(encoder, log: list):
    """Record the camera-frame points and the opacities of each chunk."""
    p = encoder.chunk_predictor
    original = p.predict

    def predict(*args, **kwargs):
        out = original(*args, **kwargs)
        log.append((out.local_pts[0].detach(), out.gaussians.opacities[0].reshape(out.local_pts.shape[1:3]).detach()))
        return out

    p.predict = predict
    try:
        yield
    finally:
        del p.predict


def corrected_share(x0: torch.Tensor, x1: torch.Tensor, E: np.ndarray, weight: torch.Tensor) -> float:
    """c of (x1 - x0) = c (E^-1 x0 - x0), each point divided by its depth, so that the unit is an angle."""
    Ei = torch.tensor(np.linalg.inv(E), dtype=torch.float64, device=x0.device)
    x0, x1, w = x0.double(), x1.double(), weight.double() / x0[..., 2].double() ** 2
    want = x0 @ Ei[:3, :3].T + Ei[:3, 3] - x0
    return float((w[..., None] * (x1 - x0) * want).sum() / (w[..., None] * want * want).sum())


def mujoco_cases(folders: list[Path], patterns: list[str], n: int):
    """(name, kind, seed, pictures, K, T_wc, held-out pictures, held-out K, held-out T_wc, median depth)"""
    for f in sorted(f for d in folders for p in patterns for f in d.glob(p + ".npz") if "_pp" not in f.stem):
        def case(f=f):
            views = V.load_views(f)
            pool, _ = V.split(len(views.rgb))
            ctx = V.pick(pool, n)
            # held-out views that look at what the last chunk added: those between its first and its last camera
            held = [i for i in range(ctx[-8], ctx[-1]) if i not in pool]
            z = views.depth[ctx]
            return (views.name, views.path, views.seed, views.rgb[ctx], views.K, views.T_wc[ctx], views.rgb[held],
                    views.K, views.T_wc[held], float(np.median(z[z < V.SKY_DEPTH])))
        yield case


def re10k_cases(chunks: list[Path], protocol: Path, count: int):
    """Real videos: the context frames of the upstream protocol, and frames between the last eight as held-out views.
    No true depth exists, so the last value is None."""
    from perception.recosplat.crosscheck import read_scene

    index, seed = json.loads(protocol.read_text()), 0
    for c in sorted(chunks):
        for raw in torch.load(c, weights_only=True):
            entry = index.get(raw["key"])
            if entry is None or seed == count:
                continue
            ctx = entry["context"]
            free = [i for i in range(ctx[-8], ctx[-1]) if i not in ctx]
            if len(free) < 4:
                continue

            def case(raw=raw, ctx=ctx, held=V.held_out_sample(free, 8), seed=seed):
                pics, K, T = read_scene(raw, ctx + held)
                n = len(ctx)
                return raw["key"], "re10k", seed, pics[:n], K[:n], T[:n], pics[n:], K[n:], T[n:], None
            seed += 1
            yield case


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenes", type=Path, nargs="+", default=[])
    ap.add_argument("--pattern", nargs="+", default=["room_s*", "orbit_tex_s*", "flythrough_tex_s*"])
    ap.add_argument("--chunks", type=Path, nargs="+", default=[], help="RealEstate10K chunk files")
    ap.add_argument("--protocol", type=Path, help="upstream index file, with --chunks")
    ap.add_argument("--re10k-scenes", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-views", type=int, default=64)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    device = torch.device("cuda")
    cases = list(mujoco_cases(a.scenes, a.pattern, a.n_views))
    if a.chunks:
        cases += re10k_cases(a.chunks, a.protocol, a.re10k_scenes)
    cases = cases[a.shard::a.num_shards][: a.limit or None]
    encoder = U.load_model(device)
    U.set_mode(encoder, "posed_calibrated")
    rows = []
    for case in cases:
        name, path, seed, rgb, K, T, rgb_held, K_held, T_held, depth = case()
        imgs, gt = V.to_tensor(rgb, device), V.to_tensor(rgb_held, device)
        T, T_held = np.linalg.inv(T[0]) @ T, np.linalg.inv(T[0]) @ T_held
        K_t = torch.tensor(K_held, dtype=torch.float32, device=device)
        axis = np.random.default_rng(seed).normal(size=3)
        axis[2] *= 0.2  # mostly pan and tilt
        base = {}
        for arm in ("compare", "blind"):
            for kind, size in ERRORS:
                turn, step = (size, 0.0) if kind == "turn" else (0.0, size * (depth or 0.0))
                E = P.perturb(np.eye(4), axis, turn, [step, 0, 0])
                T_used = T.copy()
                T_used[-8:] = T[-8:] @ E
                pts, log = [], {}
                with blind(encoder, arm == "blind", log), local_points(encoder, pts):
                    r = U.run_stream(encoder, imgs, K, T_used)
                if depth is None:  # real video: the median depth of the model, in the unit of the given poses
                    depth = float(np.median(r.depth)) / r.scale
                x, op = pts[-1]
                visible = op * (op > U.OPACITY_MIN)
                if kind == "none":
                    base[arm] = (x, visible)
                T_tgt = T_held.copy()
                T_tgt[:, :3, 3] *= r.scale
                scene = U.prune(r.gaussians)
                with torch.no_grad():
                    img = U.render(scene, torch.tensor(T_tgt, dtype=torch.float32, device=device), K_t)[0]
                row = {"scene": name, "path": path, "seed": seed, "arm": arm, "error": kind, "size": size,
                       "n_views": len(rgb), "held_psnr": V.image_scores(img, gt, None)["psnr"],
                       "mean_opacity": float(op.mean()), "kept_share": float((op > U.OPACITY_MIN).float().mean()),
                       "render_vs_picture_psnr": float(np.mean([M.psnr(p, q) for p, q in zip(
                           log["render"].clamp(0, 1).cpu().numpy(), imgs[-8:].cpu().numpy())]))}
                if kind != "none":
                    x0, w0 = base[arm]
                    E_model = E.copy()
                    E_model[:3, 3] *= r.scale
                    row["corrected_share"] = corrected_share(x0, x, E_model, w0)
                rows.append(row)
                print(json.dumps(row), flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
