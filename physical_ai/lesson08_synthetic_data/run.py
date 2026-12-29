"""Lesson 08: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python physical_ai/lesson08_synthetic_data/run.py                     # our solution
  pixi run --frozen -e pora python physical_ai/lesson08_synthetic_data/run.py --target exercise   # your exercise.py
  pixi run --frozen -e pora python physical_ai/lesson08_synthetic_data/run.py --quick             # 10 scenes

Parts:
  1. Ex 1: the randomizer values of the pages, in closed form and by Monte Carlo; one draw per env or per call.
  2. Ex 2: 50 random scenes rendered with lesson 07; labels from the ID images: boxes, occlusion, truncation, KITTI.
  3. Ex 3: a detector model on those labels: AP against the precision at one threshold; a cautious detector.
  4. Ex 4 (extension): four forms of AP for one curve; AP for IoU thresholds 0.50 to 0.95.
"""

from __future__ import annotations

import math
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from physical_ai import course  # noqa: E402

SEED = 8


def randomizer_part(m, h, rng) -> tuple[dict, dict]:
    audits = {name: m.audit(dist) for name, dist in h.PAGE_RANDOMIZER.items()}
    n = 200_000
    intensity = rng.normal(100000.0, 600000.0, n)
    stops = rng.uniform(-4.0, 3.0, n)
    exposure = m.exposure_factor(-4.0, 3.0)
    from scipy.stats import kstest, pearsonr
    resets = {}
    samples = {"light_intensity": intensity, "exposure_factor": 2.0 ** stops}
    for name, per_env in (("per_env", True), ("per_call", False)):
        d = m.reset_draws(rng, 4000, 2, -0.02, 0.02, per_env=per_env)
        resets[name] = {"ks_pvalues": [float(kstest(c, "uniform", args=(-0.02, 0.04)).pvalue) for c in d.T],
                        "pearson_r": float(pearsonr(d[:, 0], d[:, 1]).statistic), "resets": 4000, "envs": 2}
        samples[name] = d
    result = {"audit": audits, "exposure": exposure,
              "monte_carlo": {"draws": n, "negative_intensity_share": float(np.mean(intensity < 0)),
                              "darker_share": float(np.mean(2.0 ** stops < 1.0)),
                              "mean_factor": float(np.mean(2.0 ** stops))},
              "resets": resets}
    return result, samples


def labels_part(m, h, rng, n_scenes: int) -> tuple[dict, list]:
    scenes, objects, truncated, occluded, levels, seconds = [], 0, 0, [], {0: 0, 1: 0, 2: 0}, 0.0
    example = None
    for s in range(n_scenes):
        scene, cam = h.sample_scene(rng)
        start = time.perf_counter()
        ids = h.render_ids(scene, cam)
        seconds += time.perf_counter() - start
        boxes = m.boxes_from_ids(ids)
        objs = [k for k in boxes if scene[k].label != "floor"]
        solo = h.solo_counts(scene, cam, objs)
        wide = h.wide_counts(scene, cam, objs, margin=64)
        vis = m.visibility(ids, solo, wide)
        rows = [{"type": scene[k].label, "box": boxes[k], **vis[k]} for k in objs]
        objects += len(rows)
        truncated += sum(r["truncation"] > 0.0 for r in rows)
        occluded += [r["occlusion"] for r in rows]
        for r in rows:
            levels[m.occlusion_level(r["occlusion"])] += 1
        gt = [r for r in rows if r["occlusion"] < 0.9 and r["truncation"] < 0.9]
        scenes.append({"gt": gt, "width": cam.width, "height": cam.height})
        if (example is None and len(rows) >= 4 and any(r["occlusion"] > 0.1 for r in rows)
                and any(r["truncation"] > 0.1 for r in rows)):
            example = {"ids": ids, "classes": m.label_image(ids, h.class_table(scene)), "rows": rows,
                       "kitti": m.to_kitti(rows), "scene": s}
    if example is None:
        example = {"ids": ids, "classes": m.label_image(ids, h.class_table(scene)), "rows": rows,
                   "kitti": m.to_kitti(rows), "scene": n_scenes - 1}
    result = {"scenes": n_scenes, "width": h.WIDTH, "height": h.HEIGHT, "objects_in_view": objects,
              "ground_truth": sum(len(s["gt"]) for s in scenes), "truncated": truncated,
              "occlusion_mean": float(np.mean(occluded)), "occlusion_levels": {str(k): v for k, v in levels.items()},
              "render_seconds_per_image": seconds / n_scenes, "example_scene": example["scene"],
              "example_kitti": example["kitti"].splitlines()}
    return result, [scenes, example]


def ap_part(m, h, rng, scenes: list) -> tuple[dict, dict]:
    images, cautious = [], []
    for sc in scenes:
        gt = np.array([g["box"] for g in sc["gt"]], float).reshape(-1, 4)
        det = h.detector(sc["gt"], rng, sc["width"], sc["height"])
        boxes = np.array([d["box"] for d in det], float).reshape(-1, 4)
        scores = np.array([d["score"] for d in det], float)
        images.append({"boxes": boxes, "scores": scores, "gt": gt})
        tp = m.match(boxes, scores, gt, 0.5)
        keep = tp & (scores >= 0.8)                             # a cautious detector: reports only sure hits
        cautious.append({"boxes": boxes[keep], "scores": scores[keep], "gt": gt})
    n_gt = sum(len(im["gt"]) for im in images)
    out, curves = {"n_gt": n_gt}, {}
    for name, ims in (("model detector", images), ("cautious detector", cautious)):
        scores = np.concatenate([im["scores"] for im in ims])
        tps = np.concatenate([m.match(im["boxes"], im["scores"], im["gt"], 0.5) for im in ims])
        recall, precision = m.pr_curve(scores, tps, n_gt)
        ap = m.average_precision(scores, tps, n_gt)
        at = scores >= 0.5
        op = {"precision": float(tps[at].sum() / max(at.sum(), 1)), "recall": float(tps[at].sum() / n_gt)}
        from sklearn.metrics import average_precision_score
        sk = float(average_precision_score(tps, scores)) if tps.any() else 0.0
        key = name.split()[0]
        out[key] = {"detections": int(len(scores)), "true_positives": int(tps.sum()), "ap": ap,
                    "at_threshold_0_5": op, "sklearn_ap_without_missed": sk}
        curves[name] = {"recall": np.r_[0.0, recall], "precision": np.r_[precision[:1], precision], "ap": ap,
                        "operating": op}
        if key == "model":
            forms = {"step": ap, "envelope": m.ap_forms(recall, precision, "envelope"),
                     "coco": m.ap_forms(recall, precision, "coco"),
                     "trapezoid": m.ap_forms(recall, precision, "trapezoid")}
            from ultralytics.utils.metrics import compute_ap
            forms["ultralytics_compute_ap"] = float(compute_ap(recall, precision)[0])
            out["forms"] = forms
    out["map"] = m.map_over_iou(images)
    out["map"]["ap"] = {f"{k:.2f}": v for k, v in out["map"]["ap"].items()}
    return out, curves


def main() -> None:
    args = course.run_parser(__doc__).parse_args()
    target = course.target_name(args.target)
    m = course.load(HERE, target)
    h = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE, quick=args.quick, target=target)
    rng = np.random.default_rng(SEED)
    versions = course.versions("numpy", "scipy", "scikit-learn", "ultralytics")

    randomizer, samples = randomizer_part(m, h, rng)
    labels, (scenes, example) = labels_part(m, h, rng, 10 if args.quick else 50)
    ap, curves = ap_part(m, h, rng, scenes)
    results = {"randomizer": randomizer, "labels": labels, "ap": ap}
    sources = {
        "randomizer.audit": "audit() of helpers.PAGE_RANDOMIZER (the values of SIM sdg/04 and S2R 09); tests "
                            "test_ex1_a_normal_light_is_negative_43_percent_of_the_time and "
                            "test_ex1_visible_share_and_a_constant_uniform",
        "randomizer.exposure": "exposure_factor(-4, 3); test test_ex1_exposure_stops_are_not_uniform_in_brightness",
        "randomizer.monte_carlo": "NumPy draws, seed 8",
        "randomizer.resets": "reset_draws(), SciPy kstest and pearsonr; test "
                             "test_ex1_one_draw_per_call_couples_the_environments",
        "labels": "50 scenes of helpers.sample_scene rendered by the lesson 07 solution; boxes_from_ids(), "
                  "visibility(), to_kitti(); tests test_ex2_*",
        "ap": "helpers.detector (a model, not a network) on the labels of the 50 scenes; match(), pr_curve(), "
              "average_precision(); scikit-learn without the missed objects; tests test_ex3_*",
        "ap.forms": "ap_forms() of the curve of the model detector; Ultralytics compute_ap; tests test_ext_*",
        "ap.map": "map_over_iou(), IoU 0.50 to 0.95; test test_ext_ap_falls_when_the_iou_threshold_rises",
    }
    path = course.write_results(HERE, results, sources, target=target, quick=args.quick, device="cpu",
                                versions=versions)
    h.plot_randomizer(samples, out / "lesson08_randomizer.png")
    h.plot_labels(example["ids"], example["classes"], example["rows"], out / "lesson08_labels.png",
                  f"Scene {example['scene']}: classes from the ID image, boxes, occlusion and truncation")
    h.plot_pr(curves, out / "lesson08_pr.png")

    print(f"wrote {path.relative_to(course.REPO)} and 3 figures in {out.relative_to(course.REPO)}/")
    for k, v in randomizer["audit"].items():
        print(f"  audit {k}: {v}")
    print(f"  exposure {randomizer['exposure']}, monte carlo {randomizer['monte_carlo']}")
    print(f"  resets {randomizer['resets']}")
    print(f"  labels { {k: v for k, v in labels.items() if k != 'example_kitti'} }")
    print("  " + "\n  ".join(labels["example_kitti"]))
    print(f"  ap model {ap['model']}")
    print(f"  ap cautious {ap['cautious']}")
    print(f"  forms {ap['forms']}")
    print(f"  map {ap['map']}")


if __name__ == "__main__":
    main()
