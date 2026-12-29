"""Stage 1 of VLSplat: lift view-inconsistent 2D masks into one 3D codebook (our own code, CPU, torch).

Each Gaussian carries a 16-dim feature f. The rasterizer renders a feature image F (16 x H x W) like a color image.
A view comes with an instance mask S (one integer id per pixel). The ids of S are only valid inside one view: id 3
in view A and id 3 in view B can be different objects. Stage 1 must make F agree with S in every view, and it must
give each object one global id. It does that with two parts (upstream train_vlsplat.py, pinned commit):

1. A prototype contrastive loss (ProtoNCE) pulls the features of one mask together and pushes different masks apart
   (get_contrastive_loss, lines 169-223). Only the features get this gradient.
2. A codebook C (256 x 16) gives the global ids. Per view, a Hungarian match maps the local mask ids to codebook rows
   (create_virtual_gt_with_linear_assignment, lines 247-261). A cross entropy and a clustering loss then train C
   on the confident pixels (get_confience_map, lines 119-167; clustering_for_matching, lines 263-274).
   C sees the features through .detach(): the codebook follows the features, not the other way round.

The group of a Gaussian is argmax_k (f / ||f||) . C_k with the raw codebook rows (refine_scene_graph.py,
lines 107-115; build_scene_graph_nodes.py, lines 657-663). Rows with a larger norm win more often than with a
cosine. The thresholds of stage 2 then use the cosine cos(f, C_g) to the chosen row g.
"""
from __future__ import annotations

import numpy as np
import scipy.optimize
import torch


def _normalize(x: torch.Tensor) -> torch.Tensor:
    """Unit rows with the upstream epsilon; the norm is treated as a constant (upstream: .detach())."""
    return x / (torch.norm(x, dim=-1, keepdim=True) + 1e-6).detach()


def prototypes(feat_n: torch.Tensor, seg: torch.Tensor, min_pixnum: int):
    """Mask ids with more than min_pixnum pixels, their mean features u_i and their spread phi_i.

    phi_i = sum_p ||f_p - u_i|| / (n_i log(n_i + 10)), the concentration estimate of PCL (Li et al., ICLR 2021).
    """
    ids, counts = torch.unique(seg, return_counts=True)
    keep = counts > min_pixnum
    ids, counts = ids[keep], counts[keep]
    u = torch.stack([feat_n[seg == i].mean(dim=0) for i in ids]) if len(ids) else feat_n.new_zeros((0, feat_n.shape[1]))
    phi = torch.stack([
        torch.norm(feat_n[seg == i] - u[k], dim=1).sum() / (counts[k] * torch.log(counts[k].float() + 10))
        for k, i in enumerate(ids)
    ]) if len(ids) else feat_n.new_zeros(0)
    return ids, counts, u, phi


def proto_nce(feat: torch.Tensor, seg: torch.Tensor, min_pixnum: int = 20) -> torch.Tensor:
    """ProtoNCE of upstream lines 196-223, without the random 32768-pixel sample (the caller samples).

    feat: (N, 16) rendered features of N pixels, seg: (N,) mask ids.
    L = (1 / K) sum_i sum_{p in mask i} -log( exp(f_p . u_i / phi_i) / sum_j exp(f_p . u_j / phi_j) ),
    with f_p normalized, u and phi constant, phi = clip(10 phi, 0.5, 1). It is a sum over pixels, not a mean.
    """
    feat_n = _normalize(feat)
    ids, _, u, phi = prototypes(feat_n, seg, min_pixnum)
    u, phi = u.detach(), torch.clip(phi * 10, 0.5, 1.0).detach()
    loss = feat.new_zeros(())
    for k, i in enumerate(ids):
        logits = feat_n[seg == i] @ u.T / phi[None, :]
        p = torch.exp(logits)
        loss = loss - torch.sum(torch.log(p[:, k] / (p.sum(dim=1) + 1e-6)))
    return loss / max(len(ids), 1)


def feature_norm_regularizer(feat: torch.Tensor) -> torch.Tensor:
    """mean (||f_p|| - 1)^2 (upstream line 175): keeps the raw features near the unit sphere."""
    return ((torch.norm(feat, dim=-1) - 1.0) ** 2).mean()


@torch.no_grad()
def confidence_map(feat: torch.Tensor, seg: torch.Tensor, threshold: float = 0.2) -> torch.Tensor:
    """1 where a pixel's own prototype wins the softmax over all prototypes by more than `threshold`, else 0.

    Same softmax as ProtoNCE, but with every mask (min_pixnum 0) and phi = clip(0.1 phi, 0.1, 1) (upstream 119-167).
    """
    feat_n = _normalize(feat)
    ids, _, u, phi = prototypes(feat_n, seg, 0)
    phi = torch.clip(phi * 0.1, 0.1, 1.0)
    conf = torch.zeros(len(seg))
    for k, i in enumerate(ids):
        p = torch.exp(feat_n[seg == i] @ u.T / phi[None, :])
        conf[seg == i] = p[:, k] / (p.sum(dim=1) + 1e-6)
    return (conf > threshold).float()


@torch.no_grad()
def virtual_labels(seg: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Map the local mask ids of one view to codebook rows with a Hungarian match (upstream lines 247-261).

    logits: (N, K) codebook scores of the N pixels. cost[l, k] = -sum_{p in mask l} softmax(logits_p)_k.
    Each mask gets a different row; the match maximizes the total probability mass.
    """
    labels = sorted(torch.unique(seg).tolist())[: logits.shape[1]]
    prob = torch.softmax(logits, dim=-1)
    cost = np.stack([-(prob[seg == lab].sum(dim=0)).numpy() for lab in labels])
    rows, cols = scipy.optimize.linear_sum_assignment(np.nan_to_num(cost))
    out = torch.zeros_like(seg)
    for r, c in zip(rows, cols):
        out[seg == labels[r]] = int(c)
    return out


def classification_loss(logits: torch.Tensor, target: torch.Tensor, conf: torch.Tensor) -> torch.Tensor:
    """Cross entropy on confident pixels, divided by log K (upstream lines 401-407).

    Upstream adds it only when some pixel's argmax differs from its virtual label; else the term is 0.
    """
    if not bool(torch.any(logits.argmax(dim=1) != target)) or conf.sum() == 0:
        return logits.new_zeros(())
    ce = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    return ce[conf > 0.5].mean() / np.log(logits.shape[1])


def clustering_loss(feat: torch.Tensor, target: torch.Tensor, codebook: torch.Tensor, conf: torch.Tensor):
    """mean ||f_p / ||f_p|| - C[label_p]|| over confident pixels; f is detached (upstream lines 263-274)."""
    if conf.sum() == 0:
        return codebook.new_zeros(())
    f = feat.detach()
    f = f / (torch.norm(f, dim=-1, keepdim=True) + 1e-6)
    m = conf > 0.5
    return torch.norm(f[m] - codebook[target[m]], dim=-1).mean()


def assign_groups(feat: np.ndarray, codebook: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Group id g = argmax_k f . C_k (raw rows) and the cosine cos(f, C_g) of each Gaussian."""
    g = (feat @ codebook.T).argmax(axis=1)
    f = feat / np.clip(np.linalg.norm(feat, axis=1, keepdims=True), 1e-12, None)
    c = codebook[g] / np.clip(np.linalg.norm(codebook[g], axis=1, keepdims=True), 1e-12, None)
    return g, np.sum(f * c, axis=1)


# ------------------------------------------------------------------------------------------------ toy lifting
def make_toy_scene(n_objects: int = 6, points_per_object: int = 120, n_views: int = 12, seed: int = 0):
    """A toy 'scene': points with a true object id, and views that each see a random subset of objects.

    Every view gives its visible objects random local ids, like SAM masks of different frames. A pixel here is one
    point (no rasterizer), so the lesson can isolate the lifting logic.
    """
    rng = np.random.default_rng(seed)
    obj = np.repeat(np.arange(n_objects), points_per_object)
    views = []
    for _ in range(n_views):
        visible = rng.choice(n_objects, size=rng.integers(2, n_objects + 1), replace=False)
        local = rng.permutation(len(visible)) + 1
        idx = np.nonzero(np.isin(obj, visible))[0]
        seg = np.zeros(len(idx), dtype=np.int64)
        for v, lid in zip(visible, local):
            seg[obj[idx] == v] = lid
        views.append((idx, seg))
    return obj, views


def train_toy_lifting(n_objects: int = 6, points_per_object: int = 120, n_views: int = 12, iters: int = 300,
                      codebook_size: int = 16, seed: int = 0, use_contrastive: bool = True) -> dict:
    """Optimize per-point features and a codebook with the stage-1 losses; return purity per iteration.

    Purity: the share of points whose argmax codebook row equals the row that most points of its object use.
    """
    torch.manual_seed(seed)
    obj, views = make_toy_scene(n_objects, points_per_object, n_views, seed)
    feat = torch.nn.Parameter(torch.randn(len(obj), 16) * 0.1)
    codebook = torch.nn.init.kaiming_uniform_(torch.empty(codebook_size, 16), a=np.sqrt(5)).requires_grad_(True)
    opt_f = torch.optim.Adam([feat], lr=1e-2)
    opt_c = torch.optim.Adam([codebook], lr=5e-3)
    history = []
    for it in range(iters):
        idx, seg = views[it % len(views)]
        f = feat[torch.as_tensor(idx)]
        s = torch.as_tensor(seg)
        loss_c = proto_nce(f, s, min_pixnum=5) if use_contrastive else f.sum() * 0
        conf = confidence_map(f, s)
        logits = f.detach() @ codebook.T
        target = virtual_labels(s, logits.detach())
        loss_cls = classification_loss(logits, target, conf)
        loss_clu = clustering_loss(f, target, codebook, conf)
        loss = 1e-2 * loss_c + feature_norm_regularizer(f) * 1e-2 + loss_cls + loss_clu
        opt_f.zero_grad()
        opt_c.zero_grad()
        loss.backward()
        opt_f.step()
        opt_c.step()
        if it % 10 == 0 or it == iters - 1:
            g, _ = assign_groups(feat.detach().numpy(), codebook.detach().numpy())
            history.append((it, purity(g, obj), len(np.unique(g))))
    g, cos = assign_groups(feat.detach().numpy(), codebook.detach().numpy())
    return {"history": history, "groups": g, "cos": cos, "objects": obj}


def purity(groups: np.ndarray, objects: np.ndarray) -> float:
    """Share of points in the majority group of their object, with one group per object at most."""
    cost = np.zeros((objects.max() + 1, groups.max() + 1))
    np.add.at(cost, (objects, groups), 1)
    r, c = scipy.optimize.linear_sum_assignment(-cost)
    return float(cost[r, c].sum() / len(objects))
