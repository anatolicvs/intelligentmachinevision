"""Open stand-in for the SAM3 step of upstream preprocess/run_masks.sh (our own code).

Upstream asks SAM3 (gated weights on Hugging Face) for masks of 14 text prompts per image, then cleans them with
preprocess/sam3/sam3_postprocess.py, and writes <scene>/sam3_masks/<stem>.png (uint16 instance ids) and
<scene>/sam3_json/<stem>.json ({id: {"label", "score"}}); see generate_object_masks_sam3.py lines 126-195.

Here Grounding DINO tiny (Apache-2.0) finds boxes for each prompt, and SAM2.1 Hiera-L (Apache-2.0) turns each box
into a mask. The masks are painted in prompt order (a later prompt overwrites an earlier one, as upstream does),
and the upstream clean-up functions run unchanged: they are imported from the pinned copy of VLSplat at run time.
The output has the same format, so upstream generate_object_masks_sam2.py --skip-existing and merge_sam2_sam3.py run
after it without a change.

Run in the mask environment, with the SAM2 source and the VLSplat copy on the path (see slurms/vlsplat_hypersim.sh):
    python -m integrations.vlsplat.masks_gdino_sam2 --image-dir SCENE/images --vlsplat-src SRC \
        --gdino DIR --sam2-ckpt FILE
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# The 14 prompts of upstream preprocess/run_masks.sh (TEXT_PROMPTS).
TEXT_PROMPTS = ("Wall", "floor", "cabinet", "ceiling", "bed", "chair", "sofa", "table", "door", "window", "monitor",
                "picture", "desk", "curtain")


def paint_in_prompt_order(masks_per_prompt, shape):
    """raw uint16 instance map and {id: {label, score}}: ids count up over prompts and boxes, later ones win."""
    raw = np.zeros(shape, dtype=np.uint16)
    conf = {}
    iid = 0
    for prompt, masks, scores in masks_per_prompt:
        for m, s in zip(masks, scores):
            if not m.any():
                continue
            iid += 1
            raw[m] = iid
            conf[iid] = {"label": prompt, "score": round(float(np.clip(s, 0.0, 1.0)), 6)}
    return raw, conf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--vlsplat-src", required=True, help="copy of the pinned VLSplat commit")
    ap.add_argument("--gdino", required=True, help="folder of IDEA-Research/grounding-dino-tiny")
    ap.add_argument("--sam2-ckpt", required=True)
    ap.add_argument("--box-threshold", type=float, default=0.35)
    ap.add_argument("--text-threshold", type=float, default=0.25)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    src = Path(args.vlsplat_src)
    sys.path[:0] = [str(src / "preprocess"), str(src / "preprocess" / "sam3"), str(src / "preprocess" / "sam2")]
    from mask_utils import extract_instances, merge_background_per_type  # upstream, unchanged
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from sam2_hiera_l_builder import build_sam2_hiera_large  # upstream, unchanged
    from sam3_postprocess import (JSON_OUT_SUBDIR, MASK_OUT_SUBDIR, MIN_AREA, dedup_cross_class_bbox,
                                  paint_instance_mask_uint16)  # upstream, unchanged

    torch.manual_seed(42)
    processor = AutoProcessor.from_pretrained(args.gdino)
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(args.gdino).to(args.device).eval()
    predictor = SAM2ImagePredictor(build_sam2_hiera_large(args.sam2_ckpt, device=args.device))

    image_dir = Path(args.image_dir)
    scene = image_dir.parent
    (scene / MASK_OUT_SUBDIR).mkdir(exist_ok=True)
    (scene / JSON_OUT_SUBDIR).mkdir(exist_ok=True)
    stats = {"images": 0, "boxes": 0, "instances_after_postprocess": 0, "labels": {}}
    t0 = time.time()
    for path in sorted(image_dir.glob("*.png")):
        image = Image.open(path).convert("RGB")
        w, h = image.size
        per_prompt = []
        with torch.inference_mode():
            predictor.set_image(np.asarray(image))
            for prompt in TEXT_PROMPTS:
                inputs = processor(images=image, text=prompt.lower() + ".", return_tensors="pt").to(args.device)
                out = detector(**inputs)
                det = processor.post_process_grounded_object_detection(
                    out, inputs.input_ids, threshold=args.box_threshold, text_threshold=args.text_threshold,
                    target_sizes=[(h, w)])[0]
                boxes = det["boxes"].float().cpu().numpy()
                if len(boxes) == 0:
                    continue
                masks, _, _ = predictor.predict(box=boxes, multimask_output=False)
                masks = np.asarray(masks).reshape(len(boxes), h, w) > 0
                per_prompt.append((prompt, masks, det["scores"].float().cpu().numpy()))
                stats["boxes"] += len(boxes)
        raw, conf = paint_in_prompt_order(per_prompt, (h, w))
        # The clean-up of upstream generate_object_masks_sam3.py (postprocess_in_memory), with upstream functions.
        inst = extract_instances(raw.astype(np.uint32), {str(k): v for k, v in conf.items()})
        inst = dedup_cross_class_bbox(merge_background_per_type(inst))
        out_mask, inst = paint_instance_mask_uint16(inst, (h, w))
        n_before = len(inst)
        inst = [i for i in inst if int(i.region.sum()) >= MIN_AREA]
        if len(inst) < n_before:
            out_mask, inst = paint_instance_mask_uint16(inst, (h, w))
        labels = {str(i.new_id): {"label": i.label, "score": i.score} for i in inst if i.new_id > 0}
        Image.fromarray(out_mask.astype(np.uint16)).save(scene / MASK_OUT_SUBDIR / f"{path.stem}.png")
        (scene / JSON_OUT_SUBDIR / f"{path.stem}.json").write_text(json.dumps(labels, indent=2))
        stats["images"] += 1
        stats["instances_after_postprocess"] += len(labels)
        for v in labels.values():
            stats["labels"][v["label"]] = stats["labels"].get(v["label"], 0) + 1
    stats["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(stats))
    (scene / "gdino_sam2_stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
