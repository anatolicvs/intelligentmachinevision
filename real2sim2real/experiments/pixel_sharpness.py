r"""How many 3D Gaussians make one pixel, and does that tell us whether its depth and its colour are right?

A pixel of a 3D Gaussian picture is a weighted sum, from the nearest Gaussian to the farthest:

    colour = sum of w_i * colour_i          w_i = a_i * product over all nearer j of (1 - a_j)

a_i is the opacity of Gaussian i in this pixel. Three numbers describe a pixel. The idea comes from section 3.1 of
https://huggingface.co/spaces/huggingface/moe-blogpost.

    top_weight          largest w / sum of w. It is 1 when one Gaussian makes the whole pixel.
    effective_number    (sum of w)^2 / sum of w^2. It is n for n equal weights.
    spread              how far apart the Gaussians lie on the ray, the line of sight of the pixel. It is the weighted
                        standard deviation of their distances.

The program measures the rank correlation of each number with three errors. Two are depth errors: the gap, along the
ray, between the mesh of the data set and the expected depth (the weighted mean of the distances) or the median depth
(where the summed weight passes one half). The colour error is the gap to a photo that the training never used, from
0 to 255. A pixel is confirmed when a point that three or more photos matched lies within 30 pixels and agrees with
the mesh to 1 cm. Pixels at a hole or an edge of the mesh do not count.

    python -m real2sim2real.experiments.pixel_sharpness --name ROOM --room room.safetensors --cameras colmap/sparse/0 \
        --photos colmap/images_4 --mesh mesh.obj --out pixel_sharpness.json [--shrink 2] [--tint tint.pt]

Each run writes one entry, ROOM, into the JSON file. results/pixel_sharpness.json holds three rooms. The data is the
kitchen of github.com/facebookresearch/EyefulTower. Leave the 20 hidden places out of the training of your room. The
function main shows how they are picked. The program needs a GPU, torch, gsplat 1.5.3, safetensors, opencv, scipy, and
trimesh with embreex.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FAINT, SOLID, DARK, BLUR = 1 / 255, 0.999, 1e-4, 0.3        # four numbers from the source of gsplat 1.5.3
UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)    # y points up in the data set, z points up in our room
WIDTH, HEIGHT, QUARTER = 1456, 2224, 0.25                   # we cut every photo to this size. A photo is a quarter as wide as the full one
EDGE_CM, EDGE_PIXELS, AGREE_CM, NEAR_PIXELS = 2, 4, 1, 30
TELL = {"top_weight": (0, 0.1, 0.2, 0.3, 0.5, 0.8, 1), "effective_number": (1, 2, 4, 8, 16, 32, np.inf), "spread_cm": (0, 5, 10, 20, 50, 100, 200, np.inf)}


def weights(opacity) -> np.ndarray:
    """What each Gaussian gives to the pixel, near to far. We stop when 1/10,000 of the light is left, as gsplat does."""
    a = np.minimum(np.asarray(opacity, float), SOLID)
    left = np.cumprod(1 - a, -1)
    before = np.concatenate([np.ones_like(left[..., :1]), left[..., :-1]], -1)
    return np.where(left > DARK, a * before, 0.0)


def measures(w, depth) -> dict:
    """Weights and depths of the Gaussians of a pixel, near to far, along the last axis."""
    total, passed = w.sum(-1), np.cumsum(w, -1) >= 0.5                        # the first True: here the summed weight passes one half
    mean, half = (w * depth).sum(-1) / total, np.take_along_axis(depth, passed.argmax(-1)[..., None], -1)[..., 0]
    return {"top_weight": w.max(-1) / total, "effective_number": total**2 / (w**2).sum(-1), "leftover_weight": 1 - total,
            "spread": np.sqrt((w * (depth - mean[..., None]) ** 2).sum(-1) / total),
            "expected_depth": mean, "median_depth": np.where(passed[..., -1], half, np.nan)}      # nan: the weights never reach one half


def off_flat(one_side, middle, other_side):
    """On a flat surface 1 / z changes evenly from pixel to pixel. How far is the middle from this rule?"""
    return np.abs(2 / (1 / one_side + 1 / other_side) - middle)


def spearman(x, y, count) -> float:
    """Rank correlation when pixel i is drawn count[i] times. x and y number the groups of equal values, smallest first."""
    c = np.cov(*[(np.cumsum(n) - n / 2)[g] for g in (x, y) for n in [np.bincount(g, count)]], aweights=count)
    return float(c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]))


def with_interval(x, y, photo, draws=1000) -> list[float]:
    """Rank correlation and its 95 % interval. Each draw takes whole photos, because the pixels of one photo are alike."""
    x, y, n = np.unique(x, return_inverse=True)[1], np.unique(y, return_inverse=True)[1], photo.max() + 1
    counts = np.random.default_rng(0).multinomial(n, np.ones(n) / n, draws).astype(float)
    with ThreadPoolExecutor(12) as pool:
        r = list(pool.map(lambda c: spearman(x, y, c[photo]), counts))
    return [round(v, 3) + 0.0 for v in (spearman(x, y, np.ones(len(x))), *np.percentile(r, [2.5, 97.5]))]      # + 0.0 turns -0.0 into 0.0


def through_pixels(room, K, T, spots, w, h, step=200):
    """Opacity, z and number of the Gaussians that reach each pixel, near to far. One row for each pixel, zeros at the end."""
    import torch
    R, lens, mid, size = T[:3, :3], K.diagonal()[:2], K[:2, 2], K.new_tensor([w, h])
    x = room["place"] @ R.T + T[:3, 3]
    order = torch.nonzero((x[:, 2] > 0.01) & (room["solid"] > FAINT))[:, 0]
    order = order[x[order, 2].argsort()]
    x, z = x[order], x[order, 2]
    side = x[:, :2] / z[:, None]
    at = side * lens + mid                                                    # where the Gaussian lands on the picture
    side = torch.minimum(torch.maximum(side, -(mid + 0.15 * size) / lens), (1.15 * size - mid) / lens) * lens   # as in gsplat
    flat = torch.stack([lens[0] / z, 0 * z, -side[:, 0] / z, 0 * z, lens[1] / z, -side[:, 1] / z], 1).view(-1, 2, 3)
    flat = flat @ R @ room["axes"][order]
    shape = flat @ flat.mT + BLUR * torch.eye(2).to(z)                        # the small extra term of gsplat, in square pixels
    reach = 3.33 * shape.diagonal(dim1=1, dim2=2).sqrt()
    seen = ((at + reach > 0) & (at - reach < size)).all(1)
    order, z, at, reach, sharp = order[seen], z[seen], at[seen], reach[seen], torch.linalg.inv(shape[seen])
    solid, found = room["solid"][order], []
    for some in torch.arange(len(spots), device=z.device).split(step):
        away = spots[some, None] + 0.5 - at
        i, j = (away.abs() <= reach).all(-1).nonzero(as_tuple=True)
        away, q = away[i, j], sharp[j]
        a = solid[j] * torch.exp(-0.5 * (q[:, 0, 0] * away[:, 0]**2 + q[:, 1, 1] * away[:, 1]**2) - q[:, 0, 1] * away[:, 0] * away[:, 1])
        found.append(torch.stack([some[i], j, a], 1)[a >= FAINT])
    pixel, j, a = torch.cat(found).T
    many, j = torch.bincount(pixel.long(), minlength=len(spots)).tolist(), j.long()
    return [torch.nn.utils.rnn.pad_sequence(v.split(many), batch_first=True).cpu().numpy() for v in (a, z[j], order[j])]


def read_photos(file) -> dict:
    """images.bin of COLMAP. Each photo: rotation and shift of the camera, number of the lens, matched points (x, y, id)."""
    from real2sim2real.plugins.colmap_bin import qvec_to_rotmat
    raw, at, photos = file.read_bytes(), 8, {}
    for _ in range(struct.unpack("<Q", raw[:8])[0]):
        _, *q, tx, ty, tz, lens = struct.unpack("<i7di", raw[at:at + 64])
        end = raw.index(b"\0", at + 64)
        n, = struct.unpack("<Q", raw[end + 1:end + 9])
        p = np.frombuffer(raw, [("x", "<f8"), ("y", "<f8"), ("id", "<i8")], n, end + 9)
        photos[raw[at + 64:end].decode()] = qvec_to_rotmat(q) @ UP.T, np.array([tx, ty, tz]), lens, p[p["id"] >= 0]
        at = end + 9 + 24 * n
    return photos


def rays_of_points(photos, lens):
    """A matched point lies where the rays of its photos pass closest: at the x with A x = b. Also how many photos saw it."""
    n = 1 + max(p["id"].max(initial=0) for *_, p in photos.values())
    A, b, count = np.zeros((n, 3, 3)), np.zeros((n, 3)), np.zeros(n, int)
    for R, t, k, p in photos.values():
        fx, fy, cx, cy = lens[k].params
        ray = np.c_[(p["x"] - cx) / fx, (p["y"] - cy) / fy, np.ones(len(p))] @ R
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        beside = np.eye(3) - ray[:, :, None] * ray[:, None]                   # takes away the part along the ray
        for total, part in ((A, beside), (b, -beside @ (R.T @ t)), (count, 1)):
            np.add.at(total, p["id"], part)
    return A, b, count


def mesh_z(mesh, K, T, spots):
    """The z of the first triangle behind each pixel, or nan in a hole. Also the metres along the ray for one metre of z."""
    ray = np.c_[(spots + 0.5 - K[:2, 2]) / K.diagonal()[:2], np.ones(len(spots))]
    R, eye = T[:3, :3], -T[:3, :3].T @ T[:3, 3]
    hit, i, _ = mesh.intersects_location(np.repeat(eye[None], len(ray), 0), ray @ R, multiple_hits=False)
    z = np.full(len(ray), np.nan)
    z[i] = (hit - eye) @ R[2]
    return z, np.linalg.norm(ray, axis=1)


def percent(v, q=(50, 90)) -> list[float]:
    return [float(f"{x:.3g}") for x in np.percentile(v, q)]


def summary(t: dict, groups=TELL) -> dict:
    """The numbers for the JSON file, from one row for each pixel. The argument groups holds the limits of the small tables."""
    error = {"expected_depth_cm": np.abs(t["expected_cm"] - t["mesh_cm"]), "median_depth_cm": np.abs(t["median_cm"] - t["mesh_cm"]), "colour_of_255": t["colour"]}
    row = lambda m: {"pixels": int(m.sum()), "share": round(float(m.mean()), 4), **{e: percent(v[m]) for e, v in error.items() if m.any()}}
    demand, tight = t["top_weight"] > 0.5, t["spread_cm"]
    return {"pairs": "median and 90 % value of each error", "all": row(tight >= 0), "top_weight_above_0.5": row(demand), "as_many_with_the_smallest_spread": row(tight <= np.quantile(tight, demand.mean())),
            "typical_pixel": {"triples": "10 %, median, 90 %", **{k: percent(t[k], (10, 50, 90)) for k in (*TELL, "leftover_weight", "gaussians", "mesh_cm")}},
            "rank_correlation": {"triples": "with each error: value and 95 % interval", **{k: {e: with_interval(t[k], v, t["photo"]) for e, v in error.items()} for k in TELL}},
            **{f"by_{k}": [{"from": a, "to": None if b == np.inf else b, **row((t[k] >= a) & ((t[k] < b) | (b == ends[-1])))} for a, b in zip(ends, ends[1:])] for k, ends in groups.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, text in (("room", "safetensors file: place, axes, solid, colour"), ("cameras", "folder with cameras.bin and images.bin"),
                       ("photos", "folder with the photos at a quarter of their size"), ("mesh", "obj file"), ("out", "JSON file")):
        ap.add_argument(f"--{name}", type=Path, required=True, help=text)
    ap.add_argument("--name", required=True, help="name of this room in the JSON file")
    ap.add_argument("--tint", type=Path, help="colour correction of each camera, when the training learned one")
    ap.add_argument("--shrink", type=int, default=1, help="2: photos at half size")
    ap.add_argument("--pixels", type=int, default=4000, help="random pixels in each photo")
    ap.add_argument("--table", type=Path, help="npz file for one row per pixel")
    o = ap.parse_args()
    import cv2
    import gsplat
    import torch
    import trimesh
    from safetensors.torch import load_file
    from scipy.spatial import cKDTree
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    from real2sim2real.plugins.colmap_bin import read_cameras

    names = sorted(p.name for p in o.photos.glob("*.jpg") if 13 <= int(p.name[:2]) <= 27)
    places = set(sorted({n[3:] for n in names})[7::16])                       # the camera tower stood at 318 places, and 20 stayed hidden
    names = [n for n in names if n[3:] in places and int(n[:2]) in (14, 17, 20, 23, 26)]
    lens, photos = read_cameras(o.cameras / "cameras.bin"), read_photos(o.cameras / "images.bin")
    A, b, count = rays_of_points(photos, lens)                                # solve A x = b for the place x of a matched point
    mesh = trimesh.load(o.mesh, force="mesh", process=False, skip_materials=True)
    mesh = RayMeshIntersector(trimesh.Trimesh(mesh.vertices @ UP.T, mesh.faces, process=False))
    single = {k: v.cuda() for k, v in load_file(o.room).items()}
    single["colour"] = single["colour"].clamp(min=0)                          # no colour below black
    room, colours = {k: v.double() for k, v in single.items()}, single["colour"].double().cpu().numpy()
    tint = torch.load(o.tint, map_location="cpu").double().numpy() if o.tint else np.zeros((15, 3, 4))
    w, h, dice, table, check, gaps = WIDTH // o.shrink, HEIGHT // o.shrink, np.random.default_rng(0), [], [], []
    gpu = lambda v: torch.tensor(v, device="cuda")
    for number, name in enumerate(names):
        R, t, k, seen = photos[name]
        fx, fy, cx, cy = lens[k].params * QUARTER / o.shrink
        K, T = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), np.r_[np.c_[R, t], [[0, 0, 0, 1]]]
        spots = np.stack([dice.integers(0, w, o.pixels), dice.integers(0, h, o.pixels)], 1)
        with torch.no_grad():
            a, z, who = through_pixels(room, gpu(K), gpu(T), gpu(spots), w, h)
            theirs, cover, _ = gsplat.rasterization(single["place"], None, None, single["solid"], single["colour"], gpu(T).float()[None], gpu(K).float()[None],
                                                    w, h, covars=single["axes"] @ single["axes"].mT, render_mode="RGB+ED")
            theirs = torch.cat([theirs[0], cover[0]], -1)[spots[:, 1], spots[:, 0]].double().cpu().numpy()
        weight = weights(a)
        m, colour = measures(weight, z), (weight[..., None] * colours[who]).sum(1)
        check.append(np.abs(np.c_[colour, 100 * m["expected_depth"], weight.sum(1)] - theirs * [1, 1, 1, 100, 1]))
        photo = cv2.resize(cv2.imread(str(o.photos / name))[:HEIGHT, :WIDTH, ::-1], (w, h), interpolation=cv2.INTER_AREA)[spots[:, 1], spots[:, 0]]
        fix = tint[int(name[:2]) - 13]
        off = 255 * (colour @ (np.eye(3) + fix[:, :3]).T + fix[:, 3]).clip(0, 1) - photo
        surface, slope = mesh_z(mesh, K, T, spots)
        edge = [off_flat(*[mesh_z(mesh, K, T, spots + s * np.array(d) * EDGE_PIXELS // o.shrink)[0] if s else surface for s in (-1, 0, 1)]) for d in ((1, 0), (0, 1), (1, 1), (1, -1))]
        seen = seen[count[seen["id"]] >= 3]
        i, seen = seen["id"], np.c_[seen["x"], seen["y"]] * QUARTER / o.shrink - 0.5
        there, tilt = mesh_z(mesh, K, T, seen)
        gaps.append(100 * tilt * np.abs(there - (np.linalg.solve(A[i], b[i][..., None])[..., 0] @ R.T + t)[:, 2]))
        near = cKDTree(seen[gaps[-1] < AGREE_CM]).query(spots)[0]
        table.append({"photo": np.full(len(spots), number), "x": spots[:, 0], "y": spots[:, 1], **{k: m[k] for k in ("top_weight", "effective_number", "leftover_weight")}, "gaussians": (weight > 0).sum(1),
                      **{f"{short}_cm": 100 * slope * v for short, v in (("spread", m["spread"]), ("expected", m["expected_depth"]), ("median", m["median_depth"]), ("mesh", surface), ("edge", np.max(edge, 0)))},
                      "colour": np.abs(off).mean(1), "square": (off**2).mean(1), "confirmed": near < NEAR_PIXELS / o.shrink})
        if number % 10 == 0:
            print(f"photo {number + 1} of {len(names)}: the largest colour gap to gsplat is {check[-1][:, :3].max():.1e}", flush=True)
    table, check, gaps = {k: np.concatenate([t[k] for t in table]) for k in table[0]}, np.concatenate(check), np.concatenate(gaps)
    if o.table:
        np.savez(o.table, names=names, **table)
    hole, edge, thin = np.isnan(table["mesh_cm"] + table["edge_cm"]), table["edge_cm"] > EDGE_CM, table["leftover_weight"] >= 0.5
    use, size = ~hole & ~edge & ~thin, lambda v: float(f"{v:.2g}")
    facts = json.loads(o.out.read_text()) if o.out.exists() else {
        "what": "Sharpness of a pixel against its depth error and its colour error. Kitchen of Eyeful Tower, 100 hidden photos",
        "limits": "One kitchen and one way of training. The training started on points of the same mesh that serves as the truth. "
                  "Many of the confirmed pixels lie on the concrete floor, and the depth error is larger there than elsewhere.", "rooms": {}}
    facts["rooms"][o.name] = {
        "gaussians": len(colours), "photos": len(names), "picture": [w, h], "pixels": len(use), "psnr_of_these_pixels": round(float(20 * np.log10(255 / np.sqrt(table["square"].mean()))), 2),
        "dropped": {"hole in the mesh": int(hole.sum()), "edge of the mesh": int(edge.sum()), "weights sum to 0.5 or less": int((thin & ~hole & ~edge).sum())}, "used": int(use.sum()),
        "our_sum_against_gsplat": {k: {"mean": size(v.mean()), "largest": size(v.max())} for k, v in (("colour_from_0_to_1", check[:, :3]), ("expected_depth_cm", check[:, 3]), ("sum_of_weights", check[:, 4]))},
        "mesh_against_matched_points": {"sightings_in_these_photos": len(gaps), "gap_cm": percent(gaps[~np.isnan(gaps)]), "share_within_1_cm": round(float((gaps < 1).mean()), 3), "share_above_5_cm": round(float((gaps > 5).mean()), 3)},
        "confirmed_pixels": summary({k: v[use & table["confirmed"]] for k, v in table.items()}), "all_used_pixels": summary({k: v[use] for k, v in table.items()}, {})}
    o.out.write_text(re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + re.sub(r"\s+", " ", m[1]) + "]", json.dumps(facts, indent=1)) + "\n")      # short lists on one line


if __name__ == "__main__":
    main()
