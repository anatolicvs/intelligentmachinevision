"""Figures and a summary of the real VLSplat runs on the Hypersim scene (our own code).

It reads the converted scene and the run folders of slurms/vlsplat_hypersim.sh, and it writes
    figures/hypersim_masks.png       a test view: image, ground truth, step-0 masks with their labels
    figures/upstream_eval.png        a test view: ground truth and the predictions of each evaluated model
    results/upstream_hypersim.json   times, memory, graph sizes and scores, without local paths

Run from the repository root with any Python that has numpy, pillow and matplotlib:

    python -m integrations.vlsplat.upstream_figures --scene-dir DATA/ai_048_010 --runs RUNS/JOB1 RUNS/JOB2 ...

The images come from Hypersim (CC BY-SA 3.0); the figures that show them keep that license.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402

from integrations.vlsplat import metrics  # noqa: E402
from integrations.vlsplat.hypersim import RENDER_CLASSES, VOID  # noqa: E402

HERE = Path(__file__).resolve().parent
PALETTE = (np.array(plt.get_cmap("tab20").colors)[[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 3, 5]] * 255).astype(np.uint8)


def colorize(label: np.ndarray) -> np.ndarray:
    """13 classes in fixed colors, void in black."""
    out = np.zeros(label.shape + (3,), np.uint8)
    for i in range(len(RENDER_CLASSES)):
        out[label == i] = PALETTE[i]
    return out


def mask_label_map(mask: np.ndarray, labels: dict) -> np.ndarray:
    """Step-0 instance mask to a class map: labeled instances get their class, SAM2-only instances get 254."""
    out = np.full(mask.shape, VOID, np.uint8)
    for key, meta in labels.items():
        name = str(meta.get("label", "sam2")) if isinstance(meta, dict) else "sam2"
        cls = RENDER_CLASSES.index(name) if name in RENDER_CLASSES else 254
        out[mask == int(key)] = cls
    return out


def legend(ax, ids) -> None:
    ax.legend(handles=[Patch(color=PALETTE[i] / 255, label=RENDER_CLASSES[i]) for i in ids], loc="lower center",
              bbox_to_anchor=(0.5, -0.32), ncol=5, fontsize=7, frameon=False)


def fig_masks(scene: Path, name: str) -> None:
    rgb = np.array(Image.open(scene / "images" / f"{name}.png").convert("RGB"))
    gt = np.array(Image.open(scene / "gt" / "render" / f"{name}.png"))
    mask = np.array(Image.open(scene / "object_mask" / f"{name}.png"))
    labels = json.loads((scene / "object_mask_json" / f"{name}.json").read_text())
    lab = mask_label_map(mask, labels)
    sam2_only = colorize(lab)
    sam2_only[lab == 254] = 255
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    for ax, img, title in zip(axes, (rgb, colorize(gt), sam2_only),
                              ("image (Hypersim ai_048_010, test view)", "ground truth (NYU40 to 13 classes)",
                               "step 0: Grounding DINO + SAM2 labels, SAM2-only masks white")):
        ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    legend(axes[1], sorted(set(np.unique(gt)) - {VOID}))
    legend(axes[2], sorted(set(np.unique(lab)) - {VOID, 254}))
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "hypersim_masks.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_eval(scene: Path, name: str, preds: dict) -> None:
    gt = np.array(Image.open(scene / "gt" / "render" / f"{name}.png"))
    rgb = np.array(Image.open(scene / "images" / f"{name}.png").convert("RGB"))
    panels = [("image", rgb), ("ground truth (black: void)", colorize(gt))]
    pred_ids: set = set()
    for title, path in preds.items():
        p = np.array(Image.open(path))
        if p.shape != gt.shape:
            p = np.array(Image.fromarray(p).resize(gt.shape[::-1], Image.NEAREST))
        pred_ids |= set(np.unique(p).tolist()) - {VOID}
        panels.append((title + " (black: no class)", colorize(p)))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    legend(axes[1], sorted(set(np.unique(gt)) - {VOID}))
    legend(axes[-1], sorted(pred_ids))
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "upstream_eval.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def all_wall_baseline(scene: Path) -> dict:
    """Render scores of a model that says 'wall' on every pixel of every test view (exercise 4)."""
    test = json.loads((scene / "train_test_lists.json").read_text())["test"]
    conf = np.zeros((len(RENDER_CLASSES), len(RENDER_CLASSES) + 1), np.int64)
    for name in test:
        gt = np.array(Image.open(scene / "gt" / "render" / f"{Path(name).stem}.png"))
        conf += metrics.render_confusion(gt, np.zeros_like(gt))
    sc = metrics.render_scores(conf)
    return {"test_views": len(test), "mIoU": round(float(sc["mIoU"]), 4), "mAcc": round(float(sc["mAcc"]), 4),
            "classes_in_test_gt": [RENDER_CLASSES[i] for i in np.flatnonzero(sc["present"])]}


def reg_trace(log: Path, its=(100, 1000, 3000, 5000, 10000, 15000)) -> dict:
    """The value of the norm term mean (|F| - 1)^2 that train_vlsplat.py shows in its progress bar, at a few iterations."""
    text = log.read_text(errors="replace").replace("\r", "\n")
    first = {}
    for it, reg in re.findall(r"\|\s*(\d+)/\d+ \[.*?reg: ([0-9.eE+-]+)", text):
        first.setdefault(int(it), float(reg))
    return {str(i): round(first[i], 3) for i in its if i in first}


def point_report(log: Path) -> dict:
    """The two sections of an eval_3d_point_semantic.py report: mIoU, mAcc and IoU per class."""
    out, cur = {}, None
    for line in log.read_text(errors="replace").splitlines():
        m = re.match(r"\[(VLSplat[^\]]*)\] mIoU=([0-9.]+) mAcc=([0-9.]+) n=(\d+)", line)
        if m:
            cur = out.setdefault(m.group(1), {"mIoU": float(m.group(2)), "mAcc": float(m.group(3)),
                                              "n": int(m.group(4)), "iou": {}})
            continue
        m = re.match(r"\s+ignore GT=(\d+)/\d+ .*pred_on_ignore\(FP\)=(\d+)", line)
        if m and cur is not None:
            cur["ignore_gt"], cur["pred_on_ignore"] = int(m.group(1)), int(m.group(2))
        m = re.match(r"\s+- (\w+): IoU=([0-9.]+) Acc=([0-9.]+) GT=(\d+) Pred=(\d+)", line)
        if m and cur is not None:
            cur["iou"][m.group(1)] = round(float(m.group(2)), 4)
            cur.setdefault("gt_pred", {})[m.group(1)] = [int(m.group(4)), int(m.group(5))]
    for v in out.values():
        present = [c for c, (gt, _) in v.get("gt_pred", {}).items() if gt > 0]
        v["iou_split"] = split_means(v["iou"], present)
    return out


THING = ("cabinet", "bed", "chair", "desk", "sofa", "monitor")  # paper, Section 4
STUFF = ("wall", "floor", "ceiling", "curtain", "door", "picture", "window")


def split_means(iou: dict, present: list[str]) -> dict:
    """Mean IoU over the thing and the stuff classes of the paper that occur in the ground truth."""
    out = {}
    for name, group in (("thing", THING), ("stuff", STUFF)):
        vals = [iou[c] for c in group if c in present]
        out[name] = round(float(np.mean(vals)), 4) if vals else None
    return out


def render_rescore(scene: Path, eval_dir: Path) -> dict:
    """Render scores from the saved label maps of eval_ckpt_semantic_vs_gt.py, with our metrics.py."""
    conf = np.zeros((len(RENDER_CLASSES), len(RENDER_CLASSES) + 1), np.int64)
    maps = sorted((eval_dir / "pred_labels").glob("*.png"))
    for f in maps:
        gt = np.array(Image.open(scene / "gt" / "render" / f.name))
        pred = np.array(Image.open(f))
        if pred.shape != gt.shape:
            pred = np.array(Image.fromarray(pred).resize(gt.shape[::-1], Image.NEAREST))
        conf += metrics.render_confusion(gt, pred)
    sc = metrics.render_scores(conf)
    present = [RENDER_CLASSES[i] for i in np.flatnonzero(sc["present"])]
    iou = {RENDER_CLASSES[i]: round(float(sc["iou"][i]), 4) for i in np.flatnonzero(sc["present"])}
    acc = {RENDER_CLASSES[i]: round(float(sc["acc"][i]), 4) for i in np.flatnonzero(sc["present"])}
    return {"views": len(maps), "mIoU": round(float(sc["mIoU"]), 4), "mAcc": round(float(sc["mAcc"]), 4),
            "iou": iou, "acc": acc, "iou_split": split_means(iou, present)}


def graph_counts(path: Path) -> dict:
    """Node and codebook-group counts per class of a scene-graph JSON, and the number of edges."""
    graph = json.loads(path.read_text())
    nodes = graph.get("nodes") or []
    nodes_by, groups_by = {}, {}
    for n in nodes:
        c = str(n.get("class_name"))
        g = n.get("group_id")
        nodes_by[c] = nodes_by.get(c, 0) + 1
        groups_by[c] = groups_by.get(c, 0) + (len(g) if isinstance(g, list) else 1)
    return {"nodes": len(nodes), "targets": sum(1 for n in nodes if n.get("target")),
            "edges": len(graph.get("edges") or []), "nodes_by_class": nodes_by, "groups_by_class": groups_by}


def sanitize(obj):
    """Drop every string that holds a local path."""
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items() if not (isinstance(v, str) and "/" in v)}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj


def gpu_util(path: Path) -> dict:
    """Mean utilization (%) and memory (MiB) per GPU from nvidia-smi samples (timestamp, index, util, memory)."""
    if not path.is_file():
        return {}
    acc: dict = {}
    for line in path.read_text().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 4 or not parts[2].replace(".", "").isdigit():
            continue
        a = acc.setdefault(parts[1], [0, 0.0, 0.0])
        a[0] += 1
        a[1] += float(parts[2])
        a[2] += float(parts[3])
    return {g: {"samples": n, "mean_util_pct": round(u / n, 1), "mean_mem_mib": round(m / n)}
            for g, (n, u, m) in sorted(acc.items())}


def run_record(scene: Path, run: Path, job_dir: Path, gpu_lines: list, util: dict) -> dict:
    """Results, graphs, reports and the step-1 norm term of one run folder."""
    job = {"gpu": gpu_lines[0] if gpu_lines else "", "gpus_on_node": len(gpu_lines),
           "upstream_commit": (job_dir / "upstream_commit.txt").read_text().strip()
           if (job_dir / "upstream_commit.txt").is_file() else ""}
    if util:
        job["gpu_util_of_job"] = util
    for f in sorted(run.glob("results_*.json")):
        job[f.stem.removeprefix("results_")] = sanitize(json.loads(f.read_text()))
    for d in sorted(run.glob("eval_*")):
        if (d / "pred_labels").is_dir():
            job.setdefault("render_rescore", {})[d.name] = render_rescore(scene, d)
    for g in sorted((run / "output").glob("*/*/point_cloud/iteration_*/scene_graph*.json")):
        job.setdefault("graphs", {})[f"{g.parents[2].name}/{g.parent.name}/{g.name}"] = graph_counts(g)
    for log in sorted((run / "logs").glob("eval_point*.log")):
        job.setdefault("point_reports", {})[log.stem] = point_report(log)
    step1 = run / "logs" / "step1_train_15k.log"
    if step1.is_file():
        job["step1_norm_term"] = reg_trace(step1)
    return job


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="run folders runs/<job id>")
    ap.add_argument("--view", default="c00_0000")
    ap.add_argument("--pred-maps", nargs="*", default=[], help="TITLE=PNG pairs of predicted label maps")
    args = ap.parse_args()
    scene = Path(args.scene_dir)
    (HERE / "figures").mkdir(exist_ok=True)
    fig_masks(scene, args.view)
    if args.pred_maps:
        fig_eval(scene, args.view, dict(p.split("=", 1) for p in args.pred_maps))
    out = {"scene": scene.name, "meta": sanitize(json.loads((scene / "meta.json").read_text())),
           "all_wall_baseline": all_wall_baseline(scene), "jobs": {}}
    for job_dir in map(Path, args.runs):
        # One folder per job (stages run one after the other), or one subfolder per task of a job that runs
        # one task per GPU (slurms/vlsplat_hypersim.sh with TASKS).
        tasks = sorted(d for d in job_dir.iterdir() if d.is_dir() and list(d.glob("results_*.json")))
        gpu_lines = (job_dir / "gpu.txt").read_text().splitlines() if (job_dir / "gpu.txt").is_file() else []
        util = gpu_util(job_dir / "gpu_util.csv")
        for run in tasks or [job_dir]:
            key = job_dir.name if run == job_dir else f"{job_dir.name}/{run.name}"
            out["jobs"][key] = run_record(scene, run, job_dir, gpu_lines, util)
    (HERE / "results" / "upstream_hypersim.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:3000])


if __name__ == "__main__":
    main()
