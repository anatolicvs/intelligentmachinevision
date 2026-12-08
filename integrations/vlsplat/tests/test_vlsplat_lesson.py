"""Tests of the VLSplat lesson code against independent computations (brute force, other libraries, finite
differences). Run from the repository root:

    CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vlsplat/tests
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from sklearn.metrics import confusion_matrix

from integrations.vlsplat import gate, graph, hypersim, lift, metrics, splat

torch.set_default_dtype(torch.float64)


# ---------------------------------------------------------------------------------------------------- lift
def _random_view(n=300, k=4, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    seg = torch.randint(1, k + 1, (n,), generator=g)
    centers = torch.randn(k + 1, d, generator=g)
    feat = centers[seg] + 0.7 * torch.randn(n, d, generator=g)
    return feat, seg


def _proto_numpy(feat, seg, min_pix, scale, lo, hi):
    """Prototypes, phi and unit features by plain loops (no torch)."""
    f = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-6)
    ids = [i for i in sorted(set(seg.tolist())) if (seg == i).sum() > min_pix]
    u = np.stack([f[seg == i].mean(0) for i in ids])
    phi = []
    for k, i in enumerate(ids):
        n = (seg == i).sum()
        phi.append(sum(np.linalg.norm(x - u[k]) for x in f[seg == i]) / (n * np.log(n + 10)))
    return f, ids, u, np.clip(np.array(phi) * scale, lo, hi)


def test_proto_nce_matches_pixel_loop():
    feat, seg = _random_view()
    f, ids, u, phi = _proto_numpy(feat.numpy(), seg.numpy(), 20, 10, 0.5, 1.0)
    total = 0.0
    for k, i in enumerate(ids):
        for x in f[seg.numpy() == i]:
            e = np.exp(x @ u.T / phi)
            total -= np.log(e[k] / (e.sum() + 1e-6))
    assert float(lift.proto_nce(feat, seg)) == pytest.approx(total / len(ids), rel=1e-9)


def test_proto_nce_gradient_treats_prototypes_and_norms_as_constants():
    feat, seg = _random_view(n=80, k=3, d=5, seed=1)
    feat.requires_grad_(True)
    lift.proto_nce(feat, seg, min_pixnum=5).backward()
    x0 = feat.detach().numpy()
    _, ids, u, phi = _proto_numpy(x0, seg.numpy(), 5, 10, 0.5, 1.0)
    norms = np.linalg.norm(x0, axis=1, keepdims=True) + 1e-6

    def frozen(x):  # u, phi and the norms stay at their values at x0
        f = x / norms
        out = 0.0
        for k, i in enumerate(ids):
            e = np.exp(f[seg.numpy() == i] @ u.T / phi)
            out -= np.log(e[:, k] / (e.sum(1) + 1e-6)).sum()
        return out / len(ids)

    num = np.zeros_like(x0)
    h = 1e-6
    for idx in itertools.product(range(0, 80, 7), range(5)):
        xp, xm = x0.copy(), x0.copy()
        xp[idx] += h
        xm[idx] -= h
        num[idx] = (frozen(xp) - frozen(xm)) / (2 * h)
    sel = np.zeros_like(x0, bool)
    sel[::7] = True
    np.testing.assert_allclose(feat.grad.numpy()[sel], num[sel], rtol=1e-5, atol=1e-8)


def test_confidence_map_matches_loop():
    feat, seg = _random_view(seed=2)
    f, ids, u, phi = _proto_numpy(feat.numpy(), seg.numpy(), 0, 0.1, 0.1, 1.0)
    ref = np.zeros(len(seg))
    for p, (x, s) in enumerate(zip(f, seg.numpy())):
        e = np.exp(x @ u.T / phi)
        ref[p] = float(e[ids.index(s)] / (e.sum() + 1e-6) > 0.2)
    np.testing.assert_array_equal(lift.confidence_map(feat, seg).numpy(), ref)


def test_virtual_labels_is_the_best_injective_assignment():
    g = torch.Generator().manual_seed(3)
    seg = torch.randint(1, 4, (200,), generator=g)
    logits = torch.randn(200, 5, generator=g) * 2
    out = lift.virtual_labels(seg, logits)
    prob = torch.softmax(logits, -1).numpy()
    labels = sorted(set(seg.tolist()))
    mass = np.stack([prob[seg.numpy() == lab].sum(0) for lab in labels])
    best = max(itertools.permutations(range(5), len(labels)), key=lambda p: sum(mass[i, p[i]] for i in range(len(p))))
    for i, lab in enumerate(labels):
        assert set(out[seg == lab].tolist()) == {best[i]}


def test_classification_and_clustering_losses():
    g = torch.Generator().manual_seed(4)
    logits = torch.randn(50, 8, generator=g, requires_grad=True)
    target = torch.randint(0, 8, (50,), generator=g)
    conf = (torch.rand(50, generator=g) > 0.3).double()
    m = conf > 0.5
    ref = -torch.log_softmax(logits.detach(), 1)[torch.arange(50), target][m].mean() / np.log(8)
    assert float(lift.classification_loss(logits, target, conf).detach()) == pytest.approx(float(ref))
    assert float(lift.classification_loss(logits, logits.argmax(1), conf)) == 0.0  # no pixel to correct
    feat = torch.randn(50, 16, generator=g, requires_grad=True)
    cb = torch.randn(8, 16, generator=g, requires_grad=True)
    loss = lift.clustering_loss(feat, target, cb, conf)
    fn = feat.detach().numpy() / (np.linalg.norm(feat.detach().numpy(), axis=1, keepdims=True) + 1e-6)
    ref = np.linalg.norm(fn - cb.detach().numpy()[target.numpy()], axis=1)[m.numpy()].mean()
    assert float(loss.detach()) == pytest.approx(ref)
    loss.backward()
    assert feat.grad is None and cb.grad is not None  # the codebook follows the features


def test_assign_groups_uses_raw_codebook_rows():
    rng = np.random.default_rng(5)
    feat, cb = rng.normal(size=(40, 16)), rng.normal(size=(6, 16)) * rng.uniform(0.2, 3, (6, 1))
    g, cos = lift.assign_groups(feat, cb)
    for i in range(40):
        assert g[i] == int(np.argmax([feat[i] @ c for c in cb]))
        assert cos[i] == pytest.approx(feat[i] @ cb[g[i]] / np.linalg.norm(feat[i]) / np.linalg.norm(cb[g[i]]))


def test_toy_lifting_needs_the_contrastive_term():
    with_c = lift.train_toy_lifting(iters=200, use_contrastive=True)
    without = lift.train_toy_lifting(iters=200, use_contrastive=False)
    assert with_c["history"][-1][1] >= 0.95
    assert without["history"][-1][1] <= 0.6


# ---------------------------------------------------------------------------------------------------- splat
def test_covariance_matches_samples():
    rng = np.random.default_rng(6)
    s, q = np.array([[0.3, 0.1, 0.05]]), rng.normal(size=(1, 4))
    r = Rotation.from_quat(q[0, [1, 2, 3, 0]]).as_matrix()
    x = (rng.normal(size=(400000, 3)) * s[0]) @ r.T
    np.testing.assert_allclose(graph.covariance(s, q)[0], np.cov(x.T), atol=6e-4)  # 4 sigma of the estimate


def test_projected_covariance_matches_projected_samples():
    rng = np.random.default_rng(7)
    mu = np.array([0.2, -0.1, 4.0])
    cov = graph.covariance(np.array([[0.02, 0.01, 0.005]]), rng.normal(size=(1, 4)))[0]
    x = rng.multivariate_normal(mu, cov, size=300000)
    uv = np.stack([500 * x[:, 0] / x[:, 2], 500 * x[:, 1] / x[:, 2]], 1)
    np.testing.assert_allclose(splat.project_covariance(mu, cov, np.eye(3), 500, 500), np.cov(uv.T), rtol=0.02,
                               atol=1e-3)


def test_front_to_back_equals_back_to_front_over():
    rng = np.random.default_rng(8)
    alpha = torch.as_tensor(rng.uniform(0, 0.9, (5, 7)))
    col = torch.as_tensor(rng.uniform(0, 1, (5, 3)))
    bg = torch.tensor([1.0, 1.0, 1.0])
    out, t = splat.composite(alpha, col, bg)
    ref = np.tile(bg.numpy(), (7, 1))
    for i in reversed(range(5)):  # 'over' operator, farthest first
        ref = alpha[i].numpy()[:, None] * col[i].numpy() + (1 - alpha[i].numpy()[:, None]) * ref
    np.testing.assert_allclose(out.numpy(), ref, atol=1e-12)
    np.testing.assert_allclose(t.numpy(), np.prod(1 - alpha.numpy(), 0), atol=1e-12)


# ---------------------------------------------------------------------------------------------------- graph
def test_alpha_from_tolerance():
    assert graph.alpha_from_tolerance(0.5) == pytest.approx(1.185)
    assert graph.alpha_from_tolerance(-1) == 0.32 and graph.alpha_from_tolerance(2) == 2.05


def test_anisotropic_edges_match_brute_force():
    rng = np.random.default_rng(9)
    mu = rng.uniform(0, 1, (60, 3))
    cov = graph.covariance(rng.uniform(0.01, 0.08, (60, 3)), rng.normal(size=(60, 4)))
    got = {tuple(e) for e in graph.anisotropic_edges(mu, cov, k=4).tolist()}
    want = set()
    a = graph.alpha_from_tolerance(0.5)
    for i in range(60):
        for j in np.argsort(np.linalg.norm(mu - mu[i], axis=1))[1:5]:
            d = mu[j] - mu[i]
            dist = np.linalg.norm(d)
            dh = d / (dist + 1e-6)
            si, sj = (np.sqrt(dh @ cov[t] @ dh + 1e-12) for t in (i, j))
            if dist <= a * (si + sj):
                want.add((min(i, j), max(i, j)))
    assert got == want


def test_anisotropy_decides_the_edge():
    mu = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]])
    cov = np.tile(np.diag([0.1 ** 2, 0.01 ** 2, 0.01 ** 2]), (3, 1, 1))  # long along x
    edges = {tuple(e) for e in graph.anisotropic_edges(mu, cov, k=2).tolist()}
    assert (0, 1) in edges and (0, 2) not in edges


def test_components_match_union_find():
    rng = np.random.default_rng(10)
    edges = rng.integers(0, 40, (30, 2))
    parent = list(range(40))

    def find(a):
        while parent[a] != a:
            a = parent[a]
        return a

    for a, b in edges:
        parent[find(a)] = find(b)
    lab = graph.components(40, edges)
    for i, j in itertools.combinations(range(40), 2):
        assert (lab[i] == lab[j]) == (find(i) == find(j))


def test_roi_box_drops_a_far_fragment():
    rng = np.random.default_rng(11)
    main = rng.normal(0, 0.05, (190, 3))
    far = rng.normal(0, 0.01, (10, 3)) + [2.0, 0, 0]
    mu = np.vstack([main, far])
    cov = np.tile(np.eye(3) * 0.03 ** 2, (200, 1, 1))
    box, keep, _ = graph.roi_box(mu, cov)
    assert not keep[190:].any() and keep[:190].mean() > 0.9  # a few isolated stragglers of the main part go too
    assert box[1, 0] < 1.0


def test_target_edges_against_upstream_rule():
    a = np.array([[0, 0, 0], [1, 1, 1.0]])
    b = np.array([[1.15, 0, 0], [2, 1, 1.0]])  # gap 0.15 < 0.1 + 0.085 of growth
    c = np.array([[5, 5, 5], [6, 6, 6.0]])
    assert graph.target_edges({1: a, 2: b, 3: c}) == [(1, 2)]
    assert graph.overlap_volume(graph.expand_box(a), graph.expand_box(b)) == pytest.approx(0.035 * 1.2 * 1.2)


def test_vote_rule_and_margin():
    h, w = 40, 50
    grp = np.zeros((h, w), int)
    grp[5:35, 5:45] = 7
    lab = np.full((h, w), "none", dtype=object)
    lab[5:35, 5:25] = "chair"
    lab[5:35, 25:45] = "sofa"
    winner, votes = graph.vote_class([lab, lab], [grp, grp], 7, min_render_pixels=100, margin=0.1)
    # inside the margin rectangle (x in 6..44, y in 5..34 strict) chair has columns 6..24, sofa 25..44
    assert votes == {"sofa": 2} and winner == "sofa"
    assert graph.vote_class([lab], [grp], 7, min_render_pixels=10 ** 6)[0] == "none"
    tie = max({"chair": 3, "none": 3, "sofa": 3}.items(), key=graph._vote_key)[0]
    assert tie == "sofa"  # equal counts: not none, then the larger string


def test_eligible_groups():
    groups = np.array([1] * 120 + [2] * 99 + [3] * 150)
    cos = np.r_[np.full(120, 0.95), np.full(99, 0.99), np.r_[np.full(100, 0.95), np.full(50, 0.5)]]
    assert graph.eligible_groups(groups, cos) == [1, 3]


# ---------------------------------------------------------------------------------------------------- gate
def test_feature_update_geometry():
    rng = np.random.default_rng(12)
    c = rng.normal(size=16)
    c /= np.linalg.norm(c)
    feat = rng.normal(size=(200, 16)) * rng.uniform(0.5, 2, (200, 1))
    gates = rng.uniform(0, 1, 200)
    new = gate.feature_update(feat, c, gates)
    np.testing.assert_allclose(np.linalg.norm(new, axis=1), np.linalg.norm(feat, axis=1), rtol=1e-12)
    a = feat @ c / np.linalg.norm(feat, axis=1)
    b = new @ c / np.linalg.norm(new, axis=1)
    hi = gates >= 0.7
    far = a < 0.05
    assert np.all(b[hi] >= a[hi] - 1e-12)
    assert np.all(b[~hi & ~far] <= a[~hi & ~far] + 1e-12)
    assert np.all(b[~hi & far] >= a[~hi & far] - 1e-12)  # the floor pulls far features up
    # Without the clip of rho, m . c is cos_new; so the realized cosine is cos_new / ||m||.
    checked = 0
    for i in range(200):
        if hi[i]:
            cos_new, sign = min(a[i] + 0.55 * (0.95 - a[i]), 0.95), 1.0
            rho = (cos_new - a[i]) / (1 - a[i])
        else:
            beta = 0.02 + 0.15 * max(0.0, 0.7 - gates[i])
            cos_new, sign = max(a[i] - beta * (a[i] - 0.05), 0.05), -1.0
            rho = (a[i] - cos_new) / (1 + a[i])
        if abs(rho) < 0.5:
            norm_m = np.sqrt((1 - rho) ** 2 + rho ** 2 + sign * 2 * rho * (1 - rho) * a[i])
            assert b[i] == pytest.approx(cos_new / norm_m, rel=1e-9)
            checked += 1
    assert checked > 100  # the rest hit the clip of rho


def test_gated_opacity_bounds():
    out = gate.gated_opacity(torch.tensor([0.0, 0.5, 1.0]), torch.tensor([0.0, 0.5, 1.0]))
    np.testing.assert_allclose(out.numpy(), [1e-6, 0.25, 1 - 1e-6])


def test_toy_gate_keeps_the_legs_and_drops_the_blobs():
    node = gate.toy_node()
    q, hist = gate.optimize_toy_gates(node)
    kind = node["kind"][node["kind"] != "in"]
    assert np.all(q[kind == "add_true"] >= 0.7) and np.all(q[kind == "add_false"] < 0.7)
    assert hist[-1] < hist[0]


# ---------------------------------------------------------------------------------------------------- metrics
def test_render_metrics_match_sklearn_with_void():
    rng = np.random.default_rng(13)
    gt = rng.integers(0, 6, 5000)
    gt[rng.uniform(size=5000) < 0.1] = 255
    pred = np.where(rng.uniform(size=5000) < 0.6, gt, rng.integers(0, 6, 5000))
    pred[rng.uniform(size=5000) < 0.05] = 255
    s = metrics.render_scores(metrics.render_confusion(gt, pred))
    v = gt != 255
    cm = confusion_matrix(gt[v], np.where(pred[v] == 255, 99, pred[v]), labels=list(range(6)) + [99])
    for c in range(6):
        tp = cm[c, c]
        assert s["iou"][c] == pytest.approx(tp / (cm[c].sum() + cm[:6, c].sum() - tp))
        assert s["acc"][c] == pytest.approx(tp / cm[c].sum())
    assert s["mIoU"] == pytest.approx(np.mean(s["iou"][:6]))


def test_point_metrics_count_unlabeled_ground_truth_as_false_positive():
    gt = np.array([1, 1, 0, 0, 2, 2])
    pred = np.array([1, 1, 1, 0, 2, 0])
    s = metrics.point_scores(pred, gt)
    assert s["iou"][1] == pytest.approx(2 / 3)  # the third Gaussian has no label but counts against class 1
    assert s["iou"][2] == pytest.approx(1 / 2)
    assert s["mIoU"] == pytest.approx((2 / 3 + 1 / 2) / 2)


def test_roi_thing_mask():
    xyz = np.array([[0.5, 0.5, 0.5], [3, 3, 3.0], [3, 3, 3.0], [9, 9, 9.0]])
    groups = np.array([4, 4, 8, 5])
    box = np.array([[0, 0, 0], [1, 1, 1.0]])
    nodes = [{"groups": [4], "class_id": 6, "box": box}, {"groups": [8], "class_id": 1}]
    keep = metrics.roi_thing_mask(xyz, groups, nodes)
    np.testing.assert_array_equal(keep, [True, False, True, True])
    np.testing.assert_array_equal(metrics.predict_points(groups, nodes), [6, 6, 1, 0])


# ---------------------------------------------------------------------------------------------------- hypersim
def test_rotmat_to_qvec_matches_scipy():
    for r in Rotation.random(50, random_state=14):
        q = hypersim.rotmat_to_qvec(r.as_matrix())
        ref = r.as_quat()[[3, 0, 1, 2]]
        ref = ref if ref[0] >= 0 else -ref
        np.testing.assert_allclose(q, ref, atol=1e-12)


def test_camera_conversion_hits_the_pixel_center():
    """A point on the ray of pixel (i, j), built with the Hypersim convention, projects to (j + 0.5, i + 0.5)."""
    w, h, hfov = 1024, 768, np.pi / 3
    k = hypersim.intrinsics_from_fov(w, h, hfov)
    r_world_cam = Rotation.random(random_state=15).as_matrix()
    center = np.array([1.0, -2.0, 0.5])
    m_cam_from_uv = np.diag([np.tan(hfov / 2), np.tan(hfov / 2) * h / w, -1.0])
    r_cw, t_cw = hypersim.hypersim_to_colmap(r_world_cam, center)
    for i, j in [(0, 0), (100, 700), (767, 1023), (383, 511)]:
        u, v = (j + 0.5) / w * 2 - 1, 1 - (i + 0.5) / h * 2
        p = center + r_world_cam @ (m_cam_from_uv @ [u, v, 1.0]) * 3.7
        np.testing.assert_allclose(hypersim.project(p[None], r_cw, t_cw, k)[0], [j + 0.5, i + 0.5], atol=1e-9)


def test_tonemap_scale_hits_the_target():
    rng = np.random.default_rng(16)
    rgb = rng.gamma(2.0, 0.3, (64, 64, 3))
    valid = rng.uniform(size=(64, 64)) > 0.2
    s = hypersim.tonemap_scale(rgb, valid)
    b = 0.3 * rgb[..., 0] + 0.59 * rgb[..., 1] + 0.11 * rgb[..., 2]
    assert np.power(s * np.percentile(b[valid], 90), 1 / 2.2) == pytest.approx(0.8)


def test_nyu40_mapping_and_voxel_majority():
    sem = np.array([[1, 2, 7, 14], [10, 25, -1, 22]])
    names = [hypersim.RENDER_CLASSES[i] if i != 255 else "void" for i in hypersim.nyu40_to_render(sem).ravel()]
    assert names == ["wall", "floor", "desk", "desk", "cabinet", "void", "void", "ceiling"]
    rng = np.random.default_rng(17)
    pts = rng.uniform(0, 0.1, (500, 3))
    col = rng.integers(0, 256, (500, 3))
    lab = rng.integers(1, 4, 500)
    xyz, rgb, out = hypersim.voxel_majority(pts, col, lab, 0.03)
    cells = {}
    for p, l_, c in zip(pts, lab, col):
        cells.setdefault(tuple(np.floor(p / 0.03).astype(int)), []).append((p, l_, c))
    assert len(cells) == len(xyz)
    ref = {}
    for key, items in cells.items():
        counts = np.bincount([l_ for _, l_, _ in items], minlength=4)
        ref[tuple(np.round(np.mean([p for p, _, _ in items], 0), 5))] = int(np.argmax(counts))
    for p, l_ in zip(xyz, out):
        assert ref[tuple(np.round(p.astype(np.float64), 5))] == l_
