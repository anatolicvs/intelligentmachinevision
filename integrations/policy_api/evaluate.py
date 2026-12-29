# SPDX-License-Identifier: Apache-2.0
"""Quality of every model on the test clips: against the reference labels and against the teacher.

    python -m integrations.policy_api.evaluate --run RUN --out integrations/policy_api/results/quality.json

Inputs in RUN (slurms/policy_api_pipeline.sh): teacher.jsonl, pred_*.jsonl with their .timing.json,
lora/seed*/train.json and parity_hf.jsonl, florence_lora/train.json, coords_*.json, pace.json.
Reference: reference/labels.json of this folder (phases and boxes set by visual inspection, see the README).

Metrics. Phase: share of clips with the reference phase (95 % Wilson interval). Box of one object: IoU with
the reference box; a missing box counts as IoU 0; a hit is IoU >= 0.5. Target: the planner's next object and
point from the model's answer against the planner applied to the reference answer; point error in 0..1000 units.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib

from integrations.policy_api import frames, pins, schema, stats

REFERENCE = pins.HERE / "reference" / "labels.json"


def read_jsonl(path: pathlib.Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = r
    return out


def box_iou(pred, ref) -> float:
    if ref is None:
        return math.nan
    if pred is None:
        return 0.0
    return schema.iou(pred, ref)


def compare(pred: dict, ref: dict, rows: dict, has_phase: bool = True) -> dict:
    """pred, ref: id -> answer dict (phase and boxes; the ref may lack boxes). Only ids in both count."""
    ids = sorted(set(pred) & set(ref))
    out: dict = {"clips": len(ids)}
    ph = [i for i in ids if ref[i].get("phase") is not None]
    if has_phase:
        k = sum(pred[i].get("phase") == ref[i]["phase"] for i in ph)
        out["phase"] = stats.proportion(k, len(ph))
        conf: dict = {}
        for i in ph:
            conf.setdefault(ref[i]["phase"], {}).setdefault(str(pred[i].get("phase")), 0)
            conf[ref[i]["phase"]][str(pred[i].get("phase"))] += 1
        out["phase_confusion"] = conf
    boxes = [i for i in ids if ref[i].get("boxes") is not None]
    out["box_clips"] = len(boxes)
    per = {}
    all_iou = []
    for k in pins.OBJECTS:
        ious, present_ok, n_present, n_scored = [], 0, 0, 0
        for i in boxes:
            if k not in ref[i]["boxes"]:          # not labeled in the reference: not scored
                continue
            rb = ref[i]["boxes"][k]
            pb = schema.normalize_box(pred[i].get(k))
            n_scored += 1
            present_ok += (pb is None) == (rb is None)
            if rb is None:
                continue
            n_present += 1
            ious.append(box_iou(pb, rb))
        all_iou += ious
        per[k] = {"reference_boxes": n_present, "mean_iou": stats.bootstrap_mean(ious),
                  "hit_iou50": stats.proportion(sum(v >= 0.5 for v in ious), len(ious)),
                  "presence_agreement": stats.proportion(present_ok, n_scored)}
    out["objects"] = per
    out["mean_iou_all_objects"] = stats.bootstrap_mean(all_iou)
    if has_phase:
        errs, obj_ok, n_t = [], 0, 0
        for i in [j for j in boxes if ref[j].get("phase") is not None]:
            m = rows[i]["machine"]
            rt = schema.plan({"phase": ref[i]["phase"], **ref[i]["boxes"]}, m)
            if pred[i].get("phase") is None:
                continue
            pt = schema.plan(pred[i], m)
            n_t += 1
            obj_ok += pt["object"] == rt["object"]
            if rt["point"] is not None and pt["point"] is not None:
                errs.append(math.dist(pt["point"], rt["point"]))
        out["target_object"] = stats.proportion(obj_ok, n_t)
        out["target_point_error"] = stats.bootstrap_mean(errs)
        out["target_point_error"]["median"] = stats.percentile(errs, 50) if errs else None
    return out


def answers(recs: dict) -> dict:
    return {i: r["answer"] for i, r in recs.items() if "answer" in r}


def parity(vllm_recs: dict, hf_path: pathlib.Path, rows: dict) -> dict | None:
    if not hf_path.exists():
        return None
    hf = read_jsonl(hf_path)
    ids = sorted(set(hf) & set(vllm_recs))
    same_text = sum(json.loads(hf[i]["text"]) == json.loads(vllm_recs[i]["text"]) if _is_json(hf[i]["text"])
                    else False for i in ids)
    same_phase, ious = 0, []
    for i in ids:
        if not _is_json(hf[i]["text"]) or "answer" not in vllm_recs[i]:
            continue
        h = json.loads(hf[i]["text"])
        v = vllm_recs[i]["answer"]
        same_phase += h.get("phase") == v["phase"]
        for k in pins.OBJECTS:
            if isinstance(h.get(k), list) and v[k] is not None:
                ious.append(schema.iou(h[k], v[k]))
    return {"clips": len(ids), "same_answer": same_text, "same_phase": same_phase,
            "box_iou_mean": sum(ious) / len(ious) if ious else None, "boxes_compared": len(ious)}


def _is_json(t: str) -> bool:
    try:
        json.loads(t)
        return True
    except json.JSONDecodeError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--reference", type=pathlib.Path, default=REFERENCE)
    args = ap.parse_args()
    run = args.run
    rows = {r["id"]: r for r in frames.load_rows()}
    ref_doc = json.loads(args.reference.read_text()) if args.reference.exists() else {"frames": []}
    ref = {f["id"]: f for f in ref_doc["frames"]}
    teacher = read_jsonl(run / "teacher.jsonl")
    test_ids = {i for i, r in rows.items() if r["split"] == "test"}
    teacher_test = {i: a for i, a in answers(teacher).items() if i in test_ids}
    models = {"teacher": (teacher_test, True)}
    for p in sorted(run.glob("pred_*.jsonl")):
        name = p.stem.removeprefix("pred_")
        models[name] = (answers(read_jsonl(p)), not name.startswith("florence"))
    res: dict = {"run": run.name, "job": os.environ.get("POLICY_API_JOB") or os.environ.get("SLURM_JOB_ID"), "reference": {"file": "reference/labels.json", "method": ref_doc.get("method"),
                                                "clips": len(ref),
                                                "with_boxes": sum(f.get("boxes") is not None for f in ref.values())},
                 "test_clips": len(test_ids), "models": {}}
    teacher_ref = {i: {"phase": a["phase"], "boxes": {k: schema.normalize_box(a[k]) for k in pins.OBJECTS}}
                   for i, a in teacher_test.items()}
    for name, (pred, has_phase) in models.items():
        entry = {"answers": len(pred)}
        if ref:
            entry["vs_reference"] = compare(pred, ref, rows, has_phase)
        if name != "teacher":
            entry["vs_teacher"] = compare(pred, teacher_ref, rows, has_phase)
        t = run / f"pred_{name}.jsonl.timing.json"
        if t.exists():
            entry["timing"] = json.loads(t.read_text())
        res["models"][name] = entry
    t = run / "teacher.jsonl.timing.json"
    if t.exists():
        res["models"]["teacher"]["timing"] = json.loads(t.read_text())
    res["teacher_parse_errors"] = sum("error" in r for r in teacher.values())
    res["teacher_labels"] = {"clips": len(teacher), "train": sum(rows[i]["split"] == "train" for i in teacher),
                             "test": len(teacher_test)}
    tr = {}
    for d in sorted((run / "lora").glob("seed*")):
        j = json.loads((d / "train.json").read_text())
        j["loss_curve"] = [x["loss"] for x in j.pop("log")]
        name = f"student_lora{d.name.removeprefix('seed')}"
        if (run / f"pred_{name}.jsonl").exists():
            j["parity_vllm_vs_transformers"] = parity(read_jsonl(run / f"pred_{name}.jsonl"),
                                                      d / "parity_hf.jsonl", rows)
        tr[d.name] = j
    if (run / "florence_lora" / "train.json").exists():
        j = json.loads((run / "florence_lora" / "train.json").read_text())
        j["loss_curve"] = [x["loss"] for x in j.pop("log")]
        tr["florence"] = j
    res["training"] = tr
    for k in ("coords_teacher", "coords_student", "pace"):
        p = run / f"{k}.json"
        if p.exists():
            res[k] = json.loads(p.read_text())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(pins.public_path(res), indent=1))
    for name, e in res["models"].items():
        vr = e.get("vs_reference", {})
        print(name, "phase", (vr.get("phase") or {}).get("rate"), "iou", (vr.get("mean_iou_all_objects") or {}).get("mean"))


if __name__ == "__main__":
    main()
