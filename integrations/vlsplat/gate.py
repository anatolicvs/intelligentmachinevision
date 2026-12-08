"""Stage 3 of VLSplat: CLIP-gated refinement of one node (our own code, CPU, torch and numpy).

Upstream: clip_refine/gaussian_object_completion_clip.py and scene_graph_builder/refine_scene_graph.py at the
pinned commit.

For one target node with a text prompt t (for example "chair"):
    G_in  = Gaussians of the node, inside bbox_tight, with cosine >= tau_f = 0.95 to their codebook row.
    G_add = intra phase: the node's other Gaussians inside bbox_tight (cosine < tau_f);
            inter phase: Gaussians inside bbox_tight grown by 10 % that belong to no node of the graph.
Each Gaussian of G_add gets a gate q = sigmoid(g), g = logit(0.5) at the start. Its opacity becomes
clamp(sigmoid(o) q, 1e-6, 1 - 1e-6) (apply_gate_to_opacity_raw, lines 204-207). Adam (lr 5e-2, 40 steps) on g
minimizes (paper Eq. 5; optimize_gates, lines 304-387)

    L = - mean_v [ cos(E_img(I_v(G_in + gated G_add)), E_txt(t)) - cos(E_img(I_v(G_in)), E_txt(t)) ],

over 4 synthetic views per step (2 random orbit views, 2 opposite views, white background).
Then the features of G_add move (paper Eq. 6; _apply_codebook_feature_refine, lines 307-367):
    q >= tau_g = 0.7: toward the node's codebook row c (attract); else away from c (repel).
The gate itself is thrown away: the opacity of the scene does not change (lines 432-436 copy back an opacity that
optimize_gates never changed).
"""
from __future__ import annotations

import numpy as np
import torch

from integrations.vlsplat.splat import render


def gated_opacity(opacity: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Opacity of a gated Gaussian, in probability space (upstream works on logits; the result is the same)."""
    return torch.clamp(opacity * gate, 1e-6, 1.0 - 1e-6)


def feature_update(feat: np.ndarray, c: np.ndarray, gates: np.ndarray, gate_thr: float = 0.7,
                   alpha_attract: float = 0.55, cos_cap: float = 0.95, cos_floor: float = 0.05,
                   repel_base: float = 0.02, repel_scale: float = 0.15, rho_max: float = 0.5) -> np.ndarray:
    """Paper Eq. 6: rotate each feature toward (q >= gate_thr) or away from (q < gate_thr) the unit row c.

    With a = cos(u, c) of the unit direction u:
      attract: cos_new = min(a + alpha_attract (cos_cap - a), cos_cap),  rho = (cos_new - a) / (1 - a),
               m = (1 - rho) u + rho c
      repel:   beta = repel_base + repel_scale max(0, gate_thr - q),
               cos_new = max(a - beta (a - cos_floor), cos_floor),       rho = (a - cos_new) / (1 + a),
               m = (1 - rho) u - rho c
    rho is clipped to [-rho_max, rho_max]. The new feature is ||f|| m / ||m||: the length of f stays.
    Without the clip, m . c = cos_new exactly.
    Note the floor: a repelled feature with a < cos_floor gets cos_new = cos_floor > a and a negative rho, so the
    "repel" step pulls it up toward the floor. Repel thus means "toward nearly orthogonal", not "as far as possible".
    """
    eps = 1e-12
    norms = np.clip(np.linalg.norm(feat, axis=1, keepdims=True), eps, None)
    u = feat / norms
    c = c / max(np.linalg.norm(c), eps)
    a = u @ c
    high = gates >= gate_thr
    out = u.copy()
    if high.any():
        cb = a[high][:, None]
        cos_new = np.minimum(cb + alpha_attract * (cos_cap - cb), cos_cap)
        rho = np.clip((cos_new - cb) / np.clip(1.0 - cb, eps, None), -rho_max, rho_max)
        m = (1 - rho) * u[high] + rho * c[None, :]
        out[high] = m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), eps, None)
    if (~high).any():
        cb = a[~high][:, None]
        beta = repel_base + repel_scale * np.clip(gate_thr - gates[~high][:, None], 0.0, None)
        cos_new = np.maximum(cb - beta * (cb - cos_floor), cos_floor)
        rho = np.clip((cb - cos_new) / np.clip(1.0 + cb, eps, None), -rho_max, rho_max)
        m = (1 - rho) * u[~high] - rho * c[None, :]
        out[~high] = m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), eps, None)
    return out * norms


# ------------------------------------------------------------------------------------------------ toy node
def toy_node(seed: int = 0) -> dict:
    """A 2D 'chair' node: a seat (G_in), four legs that the codebook missed (G_add, true) and three blue blobs of a
    neighboring object inside the box (G_add, false). Coordinates are in a frame where the node is about 1 wide."""
    rng = np.random.default_rng(seed)
    brown = [0.45, 0.25, 0.1]
    seat = [([x, -0.05], 0.06) for x in np.linspace(-0.3, 0.3, 4)]
    legs = [([x, y], 0.04) for x in (-0.28, 0.28) for y in (0.15, 0.32)]
    blobs = [([x, y], 0.07) for x, y in ((-0.45, -0.4), (0.42, -0.38), (0.0, -0.45))]
    means = np.array([m for m, _ in seat + legs + blobs]) + rng.normal(0, 0.005, (11, 2))
    sizes = np.array([s for _, s in seat + legs + blobs])
    colors = np.array([brown] * (len(seat) + len(legs)) + [[0.1, 0.2, 0.8]] * len(blobs))
    kind = np.array(["in"] * len(seat) + ["add_true"] * len(legs) + ["add_false"] * len(blobs))
    return {"means": means, "sizes": sizes, "colors": colors, "opacity": np.full(11, 0.9), "kind": kind}


def toy_clip_embed(img: torch.Tensor) -> torch.Tensor:
    """Stand-in for E_img: rotation-invariant 'ink' statistics of an image on a white background, unit length.

    For each channel c: the mean ink (1 - I_c) and the mean ink times r^2 (r = distance to the image center).
    It is differentiable, and like CLIP it prefers the complete object in the prompt's color and shape.
    """
    h, w, _ = img.shape
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    r2 = (xs ** 2 + ys ** 2)[..., None]
    ink = 1.0 - img
    v = torch.cat([ink.mean(dim=(0, 1)), (ink * r2).mean(dim=(0, 1)) * 2.0])
    return v / v.norm()


def render_view(node: dict, angle: float, scale: float, gate: torch.Tensor | None, size: int = 48,
                include_add: bool = True) -> torch.Tensor:
    """Render the node from one synthetic 'orbit' view: rotate by `angle`, zoom by `scale`, white background."""
    ca, sa = np.cos(angle), np.sin(angle)
    rot = torch.tensor([[ca, -sa], [sa, ca]], dtype=torch.float32)
    keep = np.ones(len(node["kind"]), bool) if include_add else node["kind"] == "in"
    m = torch.tensor(node["means"][keep], dtype=torch.float32) @ rot.T
    means = (m * scale * 0.8 + 1.0) * size / 2
    s = torch.tensor(node["sizes"][keep], dtype=torch.float32) * scale * 0.8 * size / 2
    cov = torch.diag_embed(torch.stack([s ** 2, s ** 2], dim=1))
    op = torch.tensor(node["opacity"][keep], dtype=torch.float32)
    if include_add and gate is not None:
        add = torch.as_tensor(node["kind"] != "in")
        op = torch.where(add, gated_opacity(op, torch.ones_like(op).masked_scatter(add, gate.to(op.dtype))), op)
    col = torch.tensor(node["colors"][keep], dtype=torch.float32)
    depth = torch.arange(int(keep.sum()), dtype=torch.float32)
    img, _ = render(means, cov, op, col, depth, size, size, background=torch.ones(3))
    return img


def optimize_toy_gates(node: dict, iters: int = 40, lr: float = 5e-2, warm_start: float = 0.5, seed: int = 0):
    """Adam on the gate logits with the Eq. 5 objective and the toy embedding; returns gates and loss history."""
    rng = np.random.default_rng(seed)
    full = dict(node)
    full_keep = node["kind"] != "add_false"
    full = {k: v[full_keep] for k, v in node.items()}
    target = toy_clip_embed(render_view(full, 0.0, 1.0, None)).detach()  # E_txt(t): the complete chair
    n_add = int((node["kind"] != "in").sum())
    logit = torch.full((n_add,), float(np.log(warm_start / (1 - warm_start))), requires_grad=True)
    opt = torch.optim.Adam([logit], lr=lr)
    history = []
    for _ in range(iters):
        angles = rng.uniform(-np.pi, np.pi, size=2)
        angles = np.concatenate([angles, angles + np.pi])  # 2 random views + their opposite views
        scales = rng.uniform(0.8, 1.2, size=2)
        scales = np.concatenate([scales, scales])
        q = torch.sigmoid(logit)
        d = []
        for a, s in zip(angles, scales):
            s_gate = toy_clip_embed(render_view(node, a, s, q)) @ target
            with torch.no_grad():
                s_base = toy_clip_embed(render_view(node, a, s, None, include_add=False)) @ target
            d.append(s_gate - s_base)
        loss = -torch.stack(d).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(float(loss.detach()))
    return torch.sigmoid(logit).detach().numpy(), history
