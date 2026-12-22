"""Segment stage with open models: Florence-2-large boxes from text, SAM 2.1 masks from the boxes.

Models (both through their native transformers ports, pinned by revision):
  florence-community/Florence-2-large  MIT         task <CAPTION_TO_PHRASE_GROUNDING>, one label at a time
  facebook/sam2.1-hiera-large          Apache-2.0  box prompt, three candidate masks

Mask choice among the three SAM candidates: the mask whose own bounding box best overlaps the
detector box (the rule of OpenReal2Sim, Grounded-SAM-2 stage). Objects are pasted from large to
small, so an object on the table wins over the table where they overlap. One instance per label:
labels must name different things (a scene with two equal mugs needs a tracker, not written yet).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core import capture as C
from ..core.bundle import SceneBundle
from .poses import read_cameras

FLORENCE = ("florence-community/Florence-2-large", "4271c66b88cdbc05735372ec13b2360108de5317")
SAM2 = ("facebook/sam2.1-hiera-large", "665f8e2ad61c")
TASK = "<CAPTION_TO_PHRASE_GROUNDING>"


def _box_iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def _mask_box(m: np.ndarray):
    ys, xs = np.nonzero(m)
    return [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1] if len(xs) else [0, 0, 0, 0]


def run(scene: Path, out: Path, params: dict) -> dict:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Florence2ForConditionalGeneration, Sam2Model, Sam2Processor
    sb = SceneBundle(scene)
    cap = C.read(sb.capture_dir)
    stage = "metric" if sb.selected("metric") else "poses"
    idx = read_cameras(sb.stage_dir(stage) / "cameras.json")["index"] if sb.selected(stage) else np.arange(cap.n)
    labels = params["labels"]  # e.g. ["wooden table", "yellow lego bulldozer"]
    fproc = AutoProcessor.from_pretrained(FLORENCE[0], revision=FLORENCE[1])
    fmodel = Florence2ForConditionalGeneration.from_pretrained(FLORENCE[0], revision=FLORENCE[1], dtype=torch.float16,
                                                               use_kernels=False).to("cuda").eval()
    sproc = Sam2Processor.from_pretrained(SAM2[0], revision=SAM2[1])
    smodel = Sam2Model.from_pretrained(SAM2[0], revision=SAM2[1]).to("cuda").eval()
    inst = np.zeros((cap.n, cap.height, cap.width), np.uint8)
    found = {lab: 0 for lab in labels}
    rows = []
    for i in idx:
        img = Image.fromarray(cap.image(int(i)))
        dets = []
        for k, lab in enumerate(labels, start=1):
            enc = fproc(text=TASK + lab, images=img, return_tensors="pt").to("cuda", torch.float16)
            with torch.no_grad():
                gen = fmodel.generate(**enc, max_new_tokens=128, num_beams=3, do_sample=False)
            text = fproc.batch_decode(gen, skip_special_tokens=False)[0]
            res = fproc.post_process_generation(text, task=TASK, image_size=img.size)[TASK]
            boxes = res.get("bboxes") or []
            if not boxes:
                continue
            box = [float(v) for v in boxes[0]]
            sin = sproc(images=img, input_boxes=[[box]], return_tensors="pt").to("cuda")
            with torch.no_grad():
                so = smodel(**sin, multimask_output=True)
            masks = sproc.post_process_masks(so.pred_masks.cpu(), sin["original_sizes"])[0][0].numpy() > 0
            best = max(range(len(masks)), key=lambda j: _box_iou(_mask_box(masks[j]), box))
            m = masks[best]
            dets.append((k, lab, m, float(so.iou_scores[0, 0, best]), _box_iou(_mask_box(m), box)))
        for k, lab, m, score, fit in sorted(dets, key=lambda d: -d[2].sum()):  # large first, small on top
            inst[int(i)][m] = k
            found[lab] += 1
            rows.append({"frame": int(i), "label": lab, "pixels": int(m.sum()), "sam_iou": score, "box_fit": fit})
    np.savez_compressed(Path(out) / "masks.npz", instances=inst)
    objs = [{"instance_id": k, "label": lab, "name": "_".join(lab.lower().split()[-2:]).replace("-", "_")}
            for k, lab in enumerate(labels, start=1)]
    (Path(out) / "instances.json").write_text(json.dumps({"schema": "imv.segments.v1", "objects": objs,
                                                          "models": {"florence": FLORENCE, "sam2": SAM2},
                                                          "detections": rows}, indent=1) + "\n")
    return {"frames": int(len(idx)), "found_per_label": found}
