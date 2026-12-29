"""One scan in, separate things out: each with a name, a material, a mass and a body that a robot can push.

A splat is one big set of 3D Gaussians. Nothing in it says where the chair ends and the floor begins. This file finds that out:

    look     walk through the splat and take pictures                              (gsplat)
    cut      SAM 2.1 cuts every picture into pieces, without being told what to find
    join     pieces from many pictures that cover the same Gaussians become one thing  (no model, only counting)
    name     a vision-language model looks at two close-ups: what is it, what is it made of, how heavy, how is it held?
    settle   each thing becomes a body in MuJoCo; whatever does not stand still for 5 s stays part of the room
    show     a sheet of all movable things, and a film: everything is lifted, then dropped

    python -m real2sim2real.scan_assets look SPLAT --out DIR [--up=-y] [--area X0,Y0,X1,Y1]

The environment `demo` runs all steps. docs/objects.md shows an example with its output. Units: metres, kilograms, +z up, floor at 0.
Names, materials and masses are estimates. The volume from the scan limits each mass; a scale would be better.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

CELL = 0.012                       # Gaussians are counted in cells of this size
W, H, FOCAL = 960, 720, 620.0
COLUMN = 0.04                      # width of the solid columns that stand for the room
SMALL = 0.45                       # things below this size get one convex hull, larger ones a stack of boxes
BUILDING = {"floor", "wall", "ceiling", "window", "door", "counter", "countertop", "cabinet", "drawer", "shelf", "shelving", "surface", "corner", "support", "pipe"}
# material: density of the stuff itself in kg/m3, the limits for the weight as a share of a full hull (from, to), friction.
# These are our own rough estimates, without a source. Some foams and foods are denser than the value here, so their upper limit is above 1
MATERIALS = {
    "wood": (600, .08, 1., .5), "metal": (6000, .01, .6, .4), "hard plastic": (1050, .03, .6, .4), "soft plastic": (950, .01, .6, .5),
    "ceramic": (2300, .1, .7, .5), "glass": (2500, .08, .6, .4), "cardboard or paper": (700, .03, 1., .5), "fabric": (250, .1, 1., .7),
    "foam or cushion": (60, .3, 1.5, .8), "plant and soil": (500, .03, 1., .6), "stone": (2500, .2, 1., .6), "electronics": (1500, .05, .8, .4),
    "food": (700, .1, 1.2, .6)}


# -- 1. look ------------------------------------------------------------------------------------------------
def camera(eye, at) -> np.ndarray:
    ahead = (np.asarray(at, float) - eye) / np.linalg.norm(np.asarray(at, float) - eye)
    right = np.cross(ahead, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    T = np.eye(4)
    T[:3, :3] = np.stack([right, np.cross(ahead, right), ahead])
    T[:3, 3] = -T[:3, :3] @ eye
    return T


def lens(focal=FOCAL, w=W, h=H) -> np.ndarray:
    return np.array([[focal, 0, w / 2 - 0.5], [0, focal, h / 2 - 0.5], [0, 0, 1]])


def upright(splat, up) -> dict:
    """All Gaussians as arrays in the frame of the room."""
    from scipy.spatial.transform import Rotation
    from . import tidy_up
    z = tidy_up.load(splat)
    _, M = tidy_up.points(z, up)
    turn = Rotation.from_matrix(M[:3, :3]) * Rotation.from_quat(z["quats"][:, [1, 2, 3, 0]])
    return {"place": z["means"] @ M[:3, :3].T + M[:3, 3], "turn": turn.as_quat()[:, [3, 0, 1, 2]], "size": np.exp(z["scales"]),
            "solid": 1 / (1 + np.exp(-z["opacities"])), "colour": z["sh0"]}


def gpu(a):
    import torch
    return torch.tensor(np.asarray(a), dtype=torch.float32, device="cuda")


def look(gaussians: dict, out: Path, area=None, spacing=1.25, eye=1.55) -> None:
    """Pictures from places on the free floor that are far from each other, eight directions each."""
    from . import tidy_up
    from .room import draw
    P = gaussians["place"][gaussians["solid"] > 0.5]
    if area is None:
        low = P[(P[:, 2] > 0) & (P[:, 2] < 2.4), :2]
        area = [*np.percentile(low, 2, axis=0), *np.percentile(low, 98, axis=0)]
    lo, hi = np.array(area[:2], float), np.array(area[2:], float)
    floor = tidy_up.Floor(P, lo, hi)
    free = floor.place(np.argwhere(floor.room > 0.42))
    stand = [free[np.linalg.norm(free - (lo + hi) / 2, axis=1).argmin()]]
    while (far := np.min([np.linalg.norm(free - p, axis=1) for p in stand], 0)).max() > spacing:
        stand.append(free[far.argmax()])
    T = []
    for i, p in enumerate(stand):
        for a in np.arange(8) * np.pi / 4 + (i % 2) * np.pi / 8:
            e = np.array([*p, eye])
            T.append(camera(e, e + [np.cos(a), np.sin(a), -0.36]))
    b = {k: gpu(v) for k, v in gaussians.items()}
    shots = [draw(b, lens(), t, W, H) for t in T]
    np.savez(out / "views.npz", rgb=np.array([s[0] for s in shots]), depth=np.array([s[1] for s in shots], np.float16), T=np.array(T), K=lens(), area=area)
    print(len(stand), "places,", len(T), "pictures")


# -- 2. cut -------------------------------------------------------------------------------------------------
def cut(out: Path, model: str, part=0, of=1) -> None:
    import torch
    from PIL import Image
    from transformers import pipeline
    rgb = np.load(out / "views.npz")["rgb"]
    sam = pipeline("mask-generation", model=model, device=0, dtype=torch.float32)
    masks = {}
    for v in range(part, len(rgb), of):
        r = sam(Image.fromarray(rgb[v]), points_per_batch=128, points_per_crop=32, pred_iou_thresh=0.8, stability_score_thresh=0.9)
        m = np.array([np.asarray(x) for x in r["masks"]], bool).reshape(-1, H, W)
        masks[f"v{v}"] = np.packbits(m[np.argsort(-m.sum((1, 2)))], axis=-1)          # large pieces first
    np.savez(out / f"cut_{part}.npz", **masks)
    print(sum(len(m) for m in masks.values()), "pieces")


# -- 3. join ------------------------------------------------------------------------------------------------
def pieces_on_cells(X, views, masks) -> tuple[np.ndarray, np.ndarray]:
    """L[cell, view]: the number of the piece that covers the cell, -1: seen, but in no piece, 0: not seen. And the view of each piece."""
    D, T, K = views["depth"], views["T"], views["K"]
    h, w = D.shape[1:]
    L, view_of = np.zeros((len(X), len(D)), np.int32), []
    for v in range(len(D)):
        c = X @ T[v, :3, :3].T + T[v, :3, 3]
        i = np.flatnonzero(c[:, 2] > 0.25)
        u = np.round(c[i, :2] / c[i, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(int)
        ok = ((u >= 0) & (u < [w, h])).all(1)
        i, u = i[ok], u[ok]
        ok = np.abs(D[v][u[:, 1], u[:, 0]].astype(float) - c[i, 2]) < np.maximum(0.025, 0.012 * c[i, 2])
        i, u = i[ok], u[ok]
        label = np.zeros((h, w), np.int32)
        for m in np.unpackbits(masks[f"v{v}"], axis=-1, count=w).astype(bool):
            if m.sum() < 120 or (label[m] > 0).mean() > 0.5:                          # a part of a piece that we already have
                continue
            view_of.append(v)
            label[m & (label == 0)] = len(view_of)
        found = label[u[:, 1], u[:, 0]]
        L[i, v] = np.where(found > 0, found, -1)
    return L, np.array(view_of)


def agree(X, L, view_of, consensus=0.8, near=0.04, smallest=40) -> np.ndarray:
    """The thing that each cell belongs to, -1 for none.

    Two pieces from two pictures are the same thing when most other pictures, that see both, put both into one piece.
    The idea is the view consensus of MaskClustering (Yan et al., CVPR 2024). The code is our own.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    n, k = len(X), len(view_of)
    row, col = np.nonzero(L > 0)
    A = sp.csr_matrix((np.ones(len(row), np.float32), (row, L[row, col] - 1)), (n, k))            # cell in piece
    size = np.asarray(A.sum(0)).ravel()
    seen = (A.T @ sp.csr_matrix((L != 0).astype(np.float32))).toarray()                           # cells of a piece that a view sees
    both = (A.T @ A).tocoo()
    most = both.data / np.maximum(seen[both.row, view_of[both.col]], 1) >= 0.75
    most &= seen[both.row, view_of[both.col]] >= np.maximum(15, 0.3 * size[both.row])
    inside = sp.csr_matrix((np.ones(most.sum(), np.float32), (both.row[most], both.col[most])), (k, k))
    good = np.flatnonzero(size >= 25)
    I = inside[good][:, good]
    of_view = sp.csr_matrix((np.ones(len(good), np.float32), (np.arange(len(good)), view_of[good])), (len(good), L.shape[1]))
    O, node = ((I @ of_view) > 0).astype(np.float32), np.arange(len(good))
    for witnesses in (20, 12, 8, 5, 3, 2):                                                        # the surest pairs first
        shared, support = (O @ O.T).tocoo(), (I @ I.T).tocsr()
        s = np.asarray(support[shared.row, shared.col]).ravel()
        e = (shared.data >= witnesses) & (s >= consensus * shared.data) & (shared.row < shared.col)
        m, lab = connected_components(sp.csr_matrix((np.ones(e.sum()), (shared.row[e], shared.col[e])), (O.shape[0],) * 2), directed=False)
        G = sp.csr_matrix((np.ones(len(lab), np.float32), (lab, np.arange(len(lab)))), (m, len(lab)))
        I = ((G @ I) > 0).astype(np.float32).tocsr()
        O, node = ((I @ of_view) > 0).astype(np.float32), lab[node]
    B = A[:, good]
    vote = (B @ sp.csr_matrix((np.ones(len(node), np.float32), (np.arange(len(node)), node)))).tocsr()
    top, total = np.asarray(vote.max(1).todense()).ravel(), np.asarray(B.sum(1)).ravel()
    group = np.where((top >= 1) & (top >= 0.4 * total), np.asarray(vote.argmax(1)).ravel(), -1)
    own, j = np.full(n, -1), 0
    for g in np.unique(group[group >= 0]):                                                        # one group, two places: two things
        i = np.flatnonzero(group == g)
        if len(i) < smallest:
            continue
        p = cKDTree(X[i]).query_pairs(near, output_type="ndarray")
        _, lab = connected_components(sp.coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), (len(i),) * 2), directed=False)
        count = np.bincount(lab)
        for c in np.flatnonzero(count >= max(smallest, 0.25 * count.max())):
            own[i[lab == c]] = j
            j += 1
    # cells that no picture could decide go to the nearest thing, so that nothing stays behind as a ghost
    left, has = np.flatnonzero(own < 0), np.flatnonzero(own >= 0)
    if len(left) and len(has):
        d, q = cKDTree(X[has]).query(X[left], distance_upper_bound=near)
        own[left[np.isfinite(d)]] = own[has[q[np.isfinite(d)]]]
    return own


def cells(gaussians, area) -> np.ndarray:
    P = gaussians["place"][gaussians["solid"] > 0.5]
    lo, hi = np.r_[np.array(area[:2]) - 0.6, -0.03], np.r_[np.array(area[2:]) + 0.6, 2.4]
    P = P[((P > lo) & (P < hi)).all(1)]
    _, back, count = np.unique(np.floor((P - lo) / CELL).astype(np.int64) @ [1, 4096, 4096 * 4096], return_inverse=True, return_counts=True)
    return np.stack([np.bincount(back, P[:, k]) for k in range(3)], 1) / count[:, None]


def closeups(gaussians, X, own, views, out: Path, size=448) -> None:
    """Two pictures of each thing from places that see it well, zoomed in, with a red box."""
    from PIL import Image, ImageDraw
    from .room import draw
    b, D, T, K = {k: gpu(v) for k, v in gaussians.items()}, views["depth"], views["T"], views["K"]
    shots = {}
    for g in range(own.max() + 1):
        x, score = X[own == g], []
        x = x[:: max(1, len(x) // 3000)]
        mid = np.percentile(x, [2, 98], axis=0).mean(0)
        for v in range(len(T)):
            c = x @ T[v, :3, :3].T + T[v, :3, 3]
            ok = c[:, 2] > 0.4
            u = np.round(c[:, :2] / np.maximum(c[:, 2:], 0.01) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(int)
            ok &= ((u >= 0) & (u < [W, H])).all(1)
            if ok.mean() > 0.6:
                clear = np.abs(D[v][u[ok, 1], u[ok, 0]] - c[ok, 2]) < 0.05
                score.append((clear.sum() / len(x) / np.linalg.norm(c.mean(0)) ** 0.5, v))
        taken = []
        for _, v in sorted(score, reverse=True):
            eye = -T[v, :3, :3].T @ T[v, :3, 3]
            side = (eye - mid) / np.linalg.norm(eye - mid)
            if all(side @ s < 0.8 for s in taken):
                taken.append(side)
                cam = camera(eye, mid)
                c = x @ cam[:3, :3].T + cam[:3, 3]
                r = np.percentile(np.abs(c[:, :2] / c[:, 2:]), 98)
                f = size / 2 / max(1.7 * r, 0.12)
                im = Image.fromarray(draw(b, lens(f, size, size), cam, size, size)[0])
                u = c[:, :2] / c[:, 2:] * f + size / 2
                ImageDraw.Draw(im).rectangle([*(np.percentile(u, 1, axis=0) - 4), *(np.percentile(u, 99, axis=0) + 4)], outline=(255, 0, 0), width=2)
                shots[f"{g}_{len(taken)}"] = np.asarray(im)
            if len(taken) == 2:
                break
    np.savez(out / "closeups.npz", **shots)


# -- 4. name ------------------------------------------------------------------------------------------------
def material_of(word: str) -> str | None:
    """The table entry for an answer; models shorten the names now and then."""
    word = word.lower().strip()
    if word in MATERIALS:
        return word
    words = set(re.findall("[a-z]+", word)) - {"or", "and", "hard", "soft"}
    return next((k for k in MATERIALS if words & set(k.split())), None)


def weigh(material: str, guess: float, hull_m3: float) -> float:
    """The guess of the model, held inside what this material can weigh in this volume."""
    density, least, most, _ = MATERIALS[material]
    return float(np.clip(guess, 0.5 * least * density * hull_m3, 1.5 * most * density * hull_m3))


def name(out: Path, model: str, part=0, of=1) -> None:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    t, shots = np.load(out / "things.npz"), np.load(out / "closeups.npz")
    X, own, rows = t["X"], t["own"], {}
    kind = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float32       # older cards (before Ampere) run it in full precision
    read = AutoProcessor.from_pretrained(model)
    vlm = Qwen3VLForConditionalGeneration.from_pretrained(model, dtype=kind).to("cuda").eval()
    for g in range(part, own.max() + 1, of):
        pictures = [Image.fromarray(shots[k]) for k in (f"{g}_1", f"{g}_2") if k in shots]
        x = X[own == g]
        lo, hi = np.percentile(x, [1, 99], axis=0)
        e = hi - lo
        if not pictures or e.max() > 4:
            continue
        ask = (f"The red box marks one thing in a room. It is about {100 * e[0]:.0f} x {100 * e[1]:.0f} cm wide and {100 * e[2]:.0f} cm high. "
               f"Its lowest point is {100 * lo[2]:.0f} cm above the floor. Answer with one JSON object: name (short, what you see in the box), "
               "whole (true if the box marks a complete object, false if it marks only a part of something larger, a surface or a picture), "
               f"material (one of: {', '.join(MATERIALS)}), mass_kg (best estimate for the complete thing with its content), "
               "held (one of: stands, hangs, mounted). Use hangs for lamps and other things on the ceiling. "
               "Use mounted for things on a wall, built into furniture or connected to pipes.")
        chat = [{"role": "user", "content": [*({"type": "image", "image": i} for i in pictures), {"type": "text", "text": ask}]}]
        q = read.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            y = vlm.generate(**q, max_new_tokens=90, do_sample=False)
        text = read.decode(y[0, q["input_ids"].shape[1]:], skip_special_tokens=True)
        row = {"id": g, "size_m": e.round(3).tolist(), "bottom_m": round(float(lo[2]), 3), "hull_m3": float(ConvexHull(x[:: max(1, len(x) // 4000)]).volume)}
        try:
            a = json.loads(re.search(r"\{.*?\}", text, re.S).group())
            row |= {"name": str(a["name"]), "whole": bool(a["whole"]), "held": str(a["held"]), "material": material_of(str(a["material"])),
                    "guess_kg": float(a["mass_kg"])}
            if row["material"]:
                row["mass_kg"] = round(weigh(row["material"], row["guess_kg"], row["hull_m3"]), 3)
        except (AttributeError, KeyError, TypeError, ValueError):
            row["answer"] = text[:200]
        rows[g] = row
    (out / f"names_{part}.json").write_text(json.dumps(list(rows.values()), indent=1) + "\n")
    print(len(rows), "things asked")


# -- 5. settle ----------------------------------------------------------------------------------------------
def columns(Q, cell=COLUMN, gap=0.05, least=2) -> np.ndarray:
    """Boxes [centre, half size]: points above each other form a column, equal neighbours grow together."""
    if not len(Q):
        return np.zeros((0, 6))
    org = Q[:, :2].min(0)
    ij = ((Q[:, :2] - org) / cell).astype(int)
    key = ij[:, 0] * 100000 + ij[:, 1]
    o = np.lexsort((Q[:, 2], key))
    key, z, ij = key[o], Q[o, 2], ij[o]
    ends = np.flatnonzero(np.r_[True, (np.diff(key) != 0) | (np.diff(z) > gap), True])
    alike = {}
    for a, b in zip(ends[:-1], ends[1:]):
        if b - a >= least:
            z1 = np.percentile(z[a:b], 95)
            z0 = min(z[a], z1 - 0.01)
            alike.setdefault((round(z0 / 0.03), round(z1 / 0.005)), {})[tuple(ij[a])] = (z0, z1)
    out = []
    for c in alike.values():
        while c:
            a, b = min(c)
            w = h = 1
            while (a, b + w) in c:
                w += 1
            while all((a + h, b + k) in c for k in range(w)):
                h += 1
            q = np.array([c.pop((a + i, b + k)) for i in range(h) for k in range(w)])
            z0, z1 = q[:, 0].min(), q[:, 1].mean()
            out.append([*(org + [(a + h / 2) * cell, (b + w / 2) * cell]), (z0 + z1) / 2, h * cell / 2, w * cell / 2, (z1 - z0) / 2])
    return np.array(out)


def board(x, cell=0.03, rough=0.02) -> np.ndarray:
    """Points of a thing, with a flat and closed top if it has one, like a table. The scan is uneven there, and it has a hole under everything that stood on it."""
    from scipy.ndimage import binary_fill_holes
    org = x[:, :2].min(0)
    ij = ((x[:, :2] - org) / cell).astype(int)
    top = np.full(ij.max(0) + 1, -np.inf)
    np.maximum.at(top, tuple(ij.T), x[:, 2])
    height = np.median(top[np.isfinite(top)])
    flat = np.abs(top - height) < rough
    if flat.sum() < 0.7 * np.isfinite(top).sum():
        return x
    x = x.copy()
    x[np.abs(x[:, 2] - height) < rough, 2] = height
    holes = np.argwhere(binary_fill_holes(flat) & (top < height - rough))
    return np.r_[x, np.c_[org + (holes + 0.5) * cell, np.full(len(holes), height)]]


def first_role(row: dict) -> tuple[str, str]:
    """Only a complete, light, standing thing with a known material may move."""
    if "mass_kg" not in row:
        return "fixed", "no clear answer"
    if not row["whole"]:
        return "fixed", "part of something larger"
    if row["held"] != "stands":
        return "fixed", row["held"]
    if BUILDING & set(re.findall("[a-z]+", row["name"].lower())) or row["bottom_m"] + row["size_m"][2] < 0.06:
        return "fixed", "part of the building"
    if max(row["size_m"]) > 1.9 or row["mass_kg"] > 40:
        return "fixed", "large or heavy"
    return "movable", ""


class Scene:
    """The room as one solid, and the movable things as free bodies."""

    def __init__(self, X, own, rows: dict, out: Path):
        self.X, self.own, self.rows, self.out = X, own, rows, out
        self.role = {g: first_role(r) for g, r in rows.items()}
        self.body, self.shift = {}, {}
        tree = cKDTree(X[:, :2])
        for g in [g for g, r in self.role.items() if r[0] == "movable"]:
            x = X[own == g]
            d = cKDTree(x).query(x, k=min(12, len(x)))[0].mean(1)
            x = x[d < d.mean() + 2 * d.std()]                                                     # without stray points
            z = self.ground(g, x, tree)
            if z is None:
                self.role[g] = ("fixed", "nothing below it in the scan")
            else:
                x = x[x[:, 2] > min(z - 0.01, np.percentile(x[:, 2], 50))]                        # what lies below the ground is not part of the thing
                self.rows[g]["size_m"] = np.ptp(np.percentile(x, [1, 99], axis=0), axis=0).round(3).tolist()
                self.body[g] = (x, z)

    def ground(self, g, x, tree) -> float | None:
        """Height of what the thing stands on."""
        low = np.percentile(x[:, 2], 1)
        if low < 0.05:
            return 0.0
        foot = x[x[:, 2] < low + 0.05, :2]
        mid = foot.mean(0)
        wide = np.linalg.norm(foot - mid, axis=1).max()
        for reach, above, share in ((max(0.03, 0.6 * wide), 0.035, 90), (wide + 0.04, 0.05, 75)):    # below the thing, or beside it if no camera saw below
            i = np.array(tree.query_ball_point(mid, reach), int)
            z = self.X[i[self.own[i] != g], 2]
            z = z[(z > low - 0.06) & (z < low + above)]
            if len(z) >= 15:
                return float(np.percentile(z, share))
        return None

    def _shape(self, body, spec, g, x, friction) -> None:
        import mujoco
        import trimesh
        mass, colour = self.rows[g]["mass_kg"], [*np.random.default_rng(g).uniform(0.3, 1, 3), 1]
        if max(self.rows[g]["size_m"]) < SMALL:
            v = np.asarray(trimesh.convex.convex_hull(x).vertices)
            foot = v[v[:, 2] < 0.02]
            trimesh.convex.convex_hull(np.r_[v, foot * [1, 1, 0]]).export(self.out / f"meshes/thing_{g}.stl")    # a flat foot
            spec.add_mesh(name=f"thing_{g}", file=f"thing_{g}.stl", maxhullvert=48)
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"thing_{g}", mass=mass, friction=friction, condim=4, rgba=colour)
            return
        b = columns(board(x), cell=0.03, gap=0.045, least=1)
        z0, z1 = b[:, 2] - b[:, 5], b[:, 2] + b[:, 5]
        z0 = np.where(z0 < z0.min() + 0.035, 0, z0)                                               # all feet end at one height
        b[:, 2], b[:, 5] = (z0 + z1) / 2, np.maximum((z1 - z0) / 2, 0.004)
        part = np.prod(b[:, 3:], 1)
        for r, p in zip(b, part / part.sum()):
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=r[:3], size=np.maximum(r[3:], 0.004), mass=mass * p, friction=friction, condim=4, rgba=colour)

    def compile(self):
        import mujoco
        Q = self.X[~np.isin(self.own, list(self.body))]
        for g, (x, z) in self.body.items():                                                       # the room keeps clear of every thing
            near = np.flatnonzero(((Q > [*(x[:, :2].min(0) - 0.05), z + 0.004]) & (Q < x.max(0) + 0.05)).all(1))
            if not len(near):
                continue
            if max(self.rows[g]["size_m"]) < SMALL:
                e = ConvexHull(x[:, :2]).equations
                inside = (Q[near, :2] @ e[:, :2].T + e[:, 2]).max(1) < COLUMN
            else:
                inside = cKDTree(x).query(Q[near])[0] < 0.05
            Q = np.delete(Q, near[inside], 0)
        room = columns(Q[Q[:, 2] > 0])
        room = room[room[:, 2] + room[:, 5] > 0.04]
        (self.out / "meshes").mkdir(parents=True, exist_ok=True)
        s = mujoco.MjSpec()
        s.modelfiledir, s.meshdir = str(self.out), "meshes"
        s.option.integrator, s.option.cone, s.option.impratio = mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtCone.mjCONE_ELLIPTIC, 10
        s.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1])
        for i, b in enumerate(room):
            s.worldbody.add_geom(name=f"room_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=b[:3], size=np.maximum(b[3:], 0.004), rgba=[0.6, 0.6, 0.65, 1])
        for g, (x, z) in self.body.items():
            foot = np.r_[(x[:, :2].min(0) + x[:, :2].max(0)) / 2, x[:, 2].min()]
            b = s.worldbody.add_body(name=f"thing_{g}", pos=[*foot[:2], z + 0.001])
            b.add_freejoint()
            self._shape(b, s, g, x - foot, [MATERIALS[self.rows[g]["material"]][3], 0.005, 0.0001])
            self.shift[g] = z + 0.001 - foot[2]
        return s, s.compile(), len(room)

    def push_apart(self, m, d, rounds=150) -> dict:
        """Move overlapping things until they only touch. Returns the overlap that is left, in metres."""
        import mujoco
        of = {m.body(f"thing_{g}").id: g for g in self.body}
        for _ in range(rounds):
            mujoco.mj_forward(m, d)
            move, left = {}, {}
            for c in d.contact:
                if c.dist > -0.0015:
                    continue
                a, b = (of.get(m.geom_bodyid[k]) for k in (c.geom1, c.geom2))
                for g, sign in ((a, -1), (b, 1)):
                    if g is not None and -c.dist > left.get(g, 0):
                        left[g], move[g] = -c.dist, sign * c.frame[:3] * -c.dist * (0.5 if a is not None and b is not None else 1)
            if not move:
                break
            for g, v in move.items():
                a = m.jnt_qposadr[m.body(f"thing_{g}").jntadr[0]]
                d.qpos[a:a + 3] += 0.6 * v
        return left

    def settle(self, seconds=5.0, tries=6) -> dict:
        import mujoco
        start = len(self.body)
        for _ in range(tries):
            spec, m, boxes = self.compile()
            d = mujoco.MjData(m)
            home = d.qpos.copy()
            at = {g: m.jnt_qposadr[m.body(f"thing_{g}").jntadr[0]] for g in self.body}
            left, bad = self.push_apart(m, d), {}
            for g, a in at.items():
                moved = float(np.linalg.norm(d.qpos[a:a + 3] - home[a:a + 3]))
                self.rows[g]["fit_mm"] = round(1000 * moved, 1)
                if left.get(g, 0) > 0.004 or moved > 0.06:
                    bad[g] = "does not fit between its neighbours"
            if not bad:
                before = d.qpos.copy()
                for _ in range(int(seconds / m.opt.timestep)):
                    mujoco.mj_step(m, d)
                for g, a in at.items():
                    drift, turn = np.linalg.norm(d.qpos[a:a + 3] - before[a:a + 3]), np.degrees(2 * np.arccos(min(1, abs(d.qpos[a + 3]))))
                    self.rows[g] |= {"drift_mm": round(1000 * float(drift), 1), "turn_deg": round(float(turn), 1)}
                    if drift > 0.03 or turn > 8:
                        bad[g] = "does not stand still"
                if not bad:
                    break
            for g, why in bad.items():
                self.role[g] = ("fixed", why)
                del self.body[g]
        else:
            raise RuntimeError("the scene did not come to rest")
        (self.out / "scene.xml").write_text(spec.to_xml())
        np.savez(self.out / "state.npz", home=home, rest=d.qpos, ids=list(self.body), foot=[self.shift[g] for g in self.body])
        assets = [{**self.rows[g], "role": r, "why": w} for g, (r, w) in self.role.items()]
        (self.out / "assets.json").write_text(json.dumps(assets, indent=1) + "\n")
        return {"things": len(self.rows), "asked_to_move": sum(first_role(r)[0] == "movable" for r in self.rows.values()), "with_ground": start,
                "movable": len(self.body), "fixed_because": dict(Counter(w for r, w in self.role.values() if r == "fixed")), "room_boxes": boxes,
                "fastest_at_rest_m_s": round(float(np.abs(d.qvel.reshape(-1, 6)[:, :3]).max()), 4)}


# -- 6. show ------------------------------------------------------------------------------------------------
def owners(gaussians, X, own) -> np.ndarray:
    """The thing of each Gaussian, faint Gaussians included."""
    d, i = cKDTree(X).query(gaussians["place"], distance_upper_bound=0.05, workers=-1)
    return np.where(np.isfinite(d), own[np.minimum(i, len(X) - 1)], -1)


def sheet(gaussians, who, assets, file, side=300, across=7) -> None:
    from PIL import Image, ImageDraw, ImageFont
    from .room import draw
    tiles = []
    for r in assets:
        q = {k: gpu(v[who == r["id"]]) for k, v in gaussians.items()}
        lo, hi = np.percentile(gaussians["place"][who == r["id"]], [1, 99], axis=0)
        best = (0, None)
        for a in np.arange(8) * np.pi / 4:                                                        # the side that shows most of it
            eye = (lo + hi) / 2 + 1.5 * np.linalg.norm(hi - lo) * np.array([np.cos(a), np.sin(a), 0.45])
            c, d = draw(q, lens(1.2 * side, side, side), camera(eye, (lo + hi) / 2), side, side)
            best = max(best, (int(np.isfinite(d).sum()), np.where(np.isfinite(d)[..., None], c, 245).astype(np.uint8)), key=lambda b: b[0])
        im = Image.new("RGB", (side, side + 56), "white")
        im.paste(Image.fromarray(best[1]), (0, 0))
        pen = ImageDraw.Draw(im)
        pen.text((8, side + 4), f"{r['name']}  {r['mass_kg']:.2g} kg", fill="black", font=ImageFont.load_default(18))
        pen.text((8, side + 30), r["material"], fill=(110, 110, 110), font=ImageFont.load_default(14))
        tiles.append(np.asarray(im))
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % across)
    Image.fromarray(np.vstack([np.hstack(tiles[i:i + across]) for i in range(0, len(tiles), across)])).save(file)


def best_view(X, own, ids, T) -> int:
    """The number of the picture that shows most of these things, and among equals the closest one."""
    middle, score = np.array([X[own == g].mean(0) for g in ids]), []
    for M in T:
        c = middle @ M[:3, :3].T + M[:3, 3]
        front = c[:, 2] > 0.3
        seen = front & (np.abs(c[:, :2] * FOCAL) < c[:, 2:] * [0.45 * W, 0.45 * H]).all(1)
        score.append(seen.sum() + (1 / (1 + c[seen, 2].mean()) if seen.any() else 0))
    return int(np.argmax(score))


def film(gaussians, who, out: Path, T_cw, file, lift=0.3, seconds=7.0, fps=24) -> None:
    """Everything movable is lifted by hand, then the simulator lets it fall. The Gaussians follow their bodies."""
    import av
    import mujoco
    from scipy.spatial.transform import Rotation
    from .room import draw
    m, st = mujoco.MjModel.from_xml_path(str(out / "scene.xml")), np.load(out / "state.npz")
    d, rng = mujoco.MjData(m), np.random.default_rng(0)
    b = {k: gpu(v) for k, v in gaussians.items()}
    things = []
    for g, foot in zip(st["ids"], st["foot"]):
        a, i = m.jnt_qposadr[m.body(f"thing_{g}").jntadr[0]], np.flatnonzero(who == g)
        old = Rotation.from_quat(gaussians["turn"][i][:, [1, 2, 3, 0]])
        things.append((a, gpu(i).long(), gpu(gaussians["place"][i] - st["home"][a:a + 3] + [0, 0, foot]), old, rng.uniform(-1, 1, 3) * [0.12, 0.12, 0.3]))
    steps = 0
    with av.open(str(file), "w") as video:
        stream = video.add_stream("libx264", rate=fps)
        c = stream.codec_context
        c.width, c.height, c.pix_fmt = W, H, "yuv420p"
        for f in range(int(seconds * fps)):
            t = f / fps
            if t < 3.0:
                u = np.clip((t - 0.6) / 1.5, 0, 1)
                u = u * u * (3 - 2 * u)
                d.qpos[:], d.qvel[:] = st["rest"], 0
                for a, *_, spin in things:
                    d.qpos[a + 2] += lift * u
                    d.qpos[a + 3:a + 7] = (Rotation.from_rotvec(spin * u) * Rotation.from_quat(d.qpos[a + 3:a + 7][[1, 2, 3, 0]])).as_quat()[[3, 0, 1, 2]]
                mujoco.mj_forward(m, d)
            while steps * m.opt.timestep < t - 3.0:
                mujoco.mj_step(m, d)
                steps += 1
            place, turn = b["place"].clone(), b["turn"].clone()
            for a, i, x, old, _ in things:
                r = Rotation.from_quat(d.qpos[a + 3:a + 7][[1, 2, 3, 0]])
                place[i], turn[i] = x @ gpu(r.as_matrix()).T + gpu(d.qpos[a:a + 3]), gpu((r * old).as_quat()[:, [3, 0, 1, 2]])
            c, _ = draw({**b, "place": place, "turn": turn}, lens(), T_cw, W, H)
            for packet in stream.encode(av.VideoFrame.from_ndarray(c, format="rgb24")):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)


# -- 7. commands --------------------------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["look", "cut", "join", "name", "settle", "show"])
    p.add_argument("splat", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--up", default="+z", choices=["+z", "-y"])
    p.add_argument("--area", type=lambda s: [float(v) for v in s.split(",")], help="X0,Y0,X1,Y1 of the room, if the scan reaches beyond it")
    p.add_argument("--part", type=int, default=0, help="cut, name: this share of the work, one process per GPU")
    p.add_argument("--of", type=int, default=1)
    p.add_argument("--model", help="cut: SAM 2.1, name: Qwen3-VL; a Hub name or a folder")
    p.add_argument("--view", type=int, nargs="*", help="show: numbers of the pictures to film from; without it, the picture that shows most of the things")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.step == "look":
        look(upright(a.splat, a.up), a.out, a.area)
    elif a.step == "cut":
        cut(a.out, a.model or "facebook/sam2.1-hiera-large", a.part, a.of)
    elif a.step == "join":
        gaussians, views = upright(a.splat, a.up), dict(np.load(a.out / "views.npz"))
        masks = {k: v for f in a.out.glob("cut_*.npz") for k, v in np.load(f).items()}
        X = cells(gaussians, views["area"])
        L, view_of = pieces_on_cells(X, views, masks)
        own = agree(X, L, view_of)
        np.savez(a.out / "things.npz", X=X, own=own)
        closeups(gaussians, X, own, views, a.out)
        print(len(view_of), "pieces,", own.max() + 1, "things")
    elif a.step == "name":
        name(a.out, a.model or "Qwen/Qwen3-VL-4B-Instruct", a.part, a.of)
    elif a.step == "settle":
        t = np.load(a.out / "things.npz")
        rows = {r["id"]: r for f in sorted(a.out.glob("names_*.json")) for r in json.loads(f.read_text())}
        result = Scene(t["X"], t["own"], rows, a.out).settle()
        (a.out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result, indent=1))
    else:
        t, gaussians = np.load(a.out / "things.npz"), upright(a.splat, a.up)
        who = owners(gaussians, t["X"], t["own"])
        movable = [r for r in json.loads((a.out / "assets.json").read_text()) if r["role"] == "movable"]
        sheet(gaussians, who, movable, a.out / "sheet.png")
        T = np.load(a.out / "views.npz")["T"]
        for v in a.view or [best_view(t["X"], t["own"], [r["id"] for r in movable], T)]:
            film(gaussians, who, a.out, T[v], a.out / f"film_{v}.mp4")
            print(f"sheet.png and film_{v}.mp4")
    print(f"{a.step}: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
