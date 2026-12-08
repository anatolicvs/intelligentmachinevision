"""Compare the lesson functions with the upstream functions on random inputs (CPU).

The upstream modules are imported at run time from a copy of the pinned commit; nothing of them is copied. It
needs the training environment of install.sh (torch 2.4.1, plyfile, the compiled extensions). Run from the
repository root:

    CUDA_VISIBLE_DEVICES= PYTHONPATH=. $VLSPLAT/venv/bin/python -m integrations.vlsplat.crosscheck --src $VLSPLAT/src

It writes integrations/vlsplat/results/crosscheck_upstream.json: one maximum absolute difference per pair.
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

from integrations.vlsplat import gate, graph, lift, metrics

OUT = Path(__file__).resolve().parent / "results" / "crosscheck_upstream.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", required=True)
    args = ap.parse_args()
    src = Path(args.src)
    sys.path[:0] = [str(src), str(src / "scene_graph_builder"), str(src / "clip_refine"), str(src / "script")]
    sys.argv = ["crosscheck"]
    torch.Tensor.cuda = lambda self, *a, **k: self  # upstream calls .cuda() inside get_confience_map
    import train_vlsplat as up_train
    from scene_graph_builder import build_scene_graph_nodes as up_nodes
    from scene_graph_builder import graph_io as up_io
    from scene_graph_builder import refine_scene_graph as up_refine
    import gaussian_object_completion_clip as up_clip
    import exp_eval_common as up_eval2d
    import eval_3d_point_semantic as up_eval3d

    out: dict = {}
    rng = np.random.default_rng(0)

    # ---- stage 1: losses, Hungarian labels, confidence -------------------------------------------------------
    h, w = 120, 160
    seg = torch.as_tensor(rng.integers(1, 7, (h, w)))
    seg[:40] = 9
    feat = torch.as_tensor(rng.normal(size=(16, h, w)), dtype=torch.float32)
    feat += torch.as_tensor(rng.normal(size=(10, 16)), dtype=torch.float32)[seg].permute(2, 0, 1) * 1.5
    torch.manual_seed(1)
    up_nce, up_reg = up_train.get_contrastive_loss(feat, seg)
    torch.manual_seed(1)
    idx = torch.randint(0, h * w, [32768])
    flat = feat.reshape(16, -1).T
    ours = lift.proto_nce(flat[idx], seg.reshape(-1)[idx])
    out["proto_nce"] = abs(float(up_nce) - float(ours)) / abs(float(up_nce))
    out["norm_regularizer"] = abs(float(up_reg) - float(lift.feature_norm_regularizer(flat)))
    up_conf = up_train.get_confience_map(feat, seg).reshape(-1)
    out["confidence_map_mismatch"] = int((up_conf != lift.confidence_map(flat, seg.reshape(-1))).sum())
    codebook = torch.as_tensor(rng.normal(size=(256, 16)), dtype=torch.float32)
    logits = (codebook @ flat.T).reshape(256, h, w)
    up_v = up_train.create_virtual_gt_with_linear_assignment(seg, logits).reshape(-1)
    our_v = lift.virtual_labels(seg.reshape(-1), logits.reshape(256, -1).T)
    out["virtual_labels_mismatch"] = int((up_v != our_v).sum())
    conf = (up_conf > 0.5).float()
    up_clu = up_train.clustering_for_matching(flat.T, up_v, codebook, conf)
    out["clustering_loss"] = abs(float(up_clu) - float(lift.clustering_loss(flat, our_v, codebook, conf)))
    g_up = up_nodes.compute_class_ids_np(flat.numpy(), codebook.numpy())
    out["group_assignment_mismatch"] = int((g_up != lift.assign_groups(flat.numpy(), codebook.numpy())[0]).sum())

    # ---- stage 2: anisotropic graph, components, ROI box, edges ---------------------------------------------
    n = 600
    mu = np.vstack([rng.normal(0, 0.1, (n - 40, 3)), rng.normal(0, 0.02, (40, 3)) + [1.0, 0, 0]])
    cov = graph.covariance(rng.uniform(0.005, 0.04, (n, 3)), rng.normal(size=(n, 4)))
    up_edges, _ = up_nodes.build_gaussian_graph(mu, cov, k=4, eps=1e-6, overlap_tolerance=0.5)
    our_edges = {tuple(e) for e in graph.anisotropic_edges(mu, cov, k=4).tolist()}
    out["anisotropic_edges_symmetric_difference"] = len({(i, j) for i, j, _ in up_edges} ^ our_edges)
    up_lab = up_nodes.connected_components_from_edges(n, up_edges, keep_mask=np.ones(n, bool))
    _, meta = up_nodes.spatial_roi_crop_from_labels(mu, up_lab, top_group_fraction=0.9, margin_fraction=0.0)
    bt = meta["bbox_tight"]
    up_box = np.array([[bt["xmin"], bt["ymin"], bt["zmin"]], [bt["xmax"], bt["ymax"], bt["zmax"]]])
    out["roi_bbox_tight"] = float(np.abs(up_box - graph.roi_box(mu, cov)[0]).max())
    nodes = []
    boxes = {}
    for i in range(12):
        lo = rng.uniform(0, 2, 3)
        b = np.stack([lo, lo + rng.uniform(0.05, 0.6, 3)])
        boxes[i + 1] = b
        nodes.append({"id": i + 1, "target": True, "bbox_tight": {f"{a}{s}": float(b[k, j]) for k, s in
                                                                  enumerate(("min", "max")) for j, a in
                                                                  enumerate("xyz")}})
    up_te = {(e["node_1"], e["node_2"]) for e in up_io.build_target_edges(nodes)}
    out["target_edges_symmetric_difference"] = len(up_te ^ set(graph.target_edges(boxes)))
    out["target_edges_count"] = len(up_te)

    # ---- stage 3: gate opacity and Eq. 6 ---------------------------------------------------------------------
    o_raw = torch.as_tensor(rng.normal(size=(50, 1)), dtype=torch.float32)
    q = torch.as_tensor(rng.uniform(size=50), dtype=torch.float32)
    up_op = torch.sigmoid(up_clip.apply_gate_to_opacity_raw(o_raw, q)).reshape(-1)
    out["gated_opacity"] = float((up_op - gate.gated_opacity(torch.sigmoid(o_raw).reshape(-1), q)).abs().max())
    f = rng.normal(size=(300, 16)) * rng.uniform(0.3, 2, (300, 1))
    c = rng.normal(size=16)
    gates = rng.uniform(size=300)
    obj = types.SimpleNamespace(_objects_dc=torch.nn.Parameter(torch.as_tensor(f.reshape(300, 1, 16))))
    up_refine._apply_codebook_feature_refine(obj, torch.as_tensor(gates), 0.7, torch.as_tensor(c), 0.55, 0.95, 0.05,
                                             0.02, 0.15)
    out["feature_update_eq6"] = float(np.abs(obj._objects_dc.detach().numpy().reshape(300, 16)
                                             - gate.feature_update(f, c, gates)).max())

    # ---- evaluation ------------------------------------------------------------------------------------------
    views = []
    conf_sum = np.zeros((13, 14), dtype=np.int64)
    for _ in range(3):
        gt = rng.integers(0, 13, (60, 80)).astype(np.uint8)
        gt[rng.uniform(size=gt.shape) < 0.1] = 255
        pred = np.where(rng.uniform(size=gt.shape) < 0.5, gt, rng.integers(0, 13, gt.shape)).astype(np.uint8)
        pred[rng.uniform(size=gt.shape) < 0.05] = 255
        views.append(up_eval2d.compute_semantic_metrics(gt, pred))
        conf_sum += metrics.render_confusion(gt, pred)
    up_agg = up_eval2d.aggregate_metric_dicts(views)
    ours = metrics.render_scores(conf_sum)
    out["render_mIoU"] = abs(up_agg["mIoU"] - ours["mIoU"])
    out["render_mAcc"] = abs(up_agg["mAcc"] - ours["mAcc"])
    gt3 = rng.integers(0, 14, 5000)
    groups = rng.integers(0, 30, 5000)
    xyz = rng.uniform(0, 1, (5000, 3))
    pnodes, unodes = [], []
    for k in range(20):
        cid = int(rng.integers(1, 14))
        lo = rng.uniform(0, 0.6, 3)
        box = np.stack([lo, lo + 0.4])
        pnodes.append({"groups": [k], "class_id": cid, "box": box})
        unodes.append({"id": k + 1, "group_id": k, "class_name": up_eval3d.EVAL_CLASS_NAMES[cid - 1],
                       "bbox_tight": {f"{a}{s}": float(box[i, j]) for i, s in enumerate(("min", "max"))
                                      for j, a in enumerate("xyz")}})
    up_pred, _ = up_eval3d.assign_full(groups, unodes)
    up_full = up_eval3d.semantic_metrics(up_pred, gt3, np.ones(5000, bool))
    our_pred = metrics.predict_points(groups, pnodes)
    out["point_prediction_mismatch"] = int((up_pred != our_pred).sum())
    out["point_mIoU"] = abs(up_full["mIoU"] - metrics.point_scores(our_pred, gt3)["mIoU"])
    _, _, up_mask, _ = up_eval3d.assign_roi_thing_only(xyz, groups, unodes, "tight")
    our_mask = metrics.roi_thing_mask(xyz, groups, pnodes)
    out["roi_thing_mask_mismatch"] = int((up_mask != our_mask).sum())
    out["roi_thing_mIoU"] = abs(up_eval3d.semantic_metrics(up_pred, gt3, up_mask)["mIoU"]
                                - metrics.point_scores(our_pred, gt3, our_mask)["mIoU"])

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({k: (round(v, 12) if isinstance(v, float) else v) for k, v in out.items()}, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
