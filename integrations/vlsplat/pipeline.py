"""Run the unchanged VLSplat scripts on the prepared Hypersim scene; time each step and sample GPU memory.

Stages (each on one GPU; slurms/vlsplat_hypersim.sh runs up to one stage sequence per GPU of the node at once):
    masks   step 0: Grounding DINO + SAM2 in place of SAM3, then upstream SAM2 automatic masks and the merge
    render  render protocol (vlsplat_render_scannetpp): steps 1-3, render evaluation of three checkpoints:
            stage 1 only, the Unified-Lift baseline (unified_lift+ours_scannetpp) and VLSplat
    point   point protocol (vlsplat_point_scannetv2): steps 1-3 with fixed Gaussians, point evaluation, and the
            point evaluation of the step-1 checkpoint with the step-2 graph
    point_baseline
            the Unified-Lift baseline on the point protocol: 15000 more iterations without refinement
            (--unified-lift) from the step-1 checkpoint of a point run (--reuse-run; default: this run), its graph from
            prepare_scene_graph_for_unified_lift.py, and its point evaluation
    smoke   the render protocol with 600 + 600 iterations and refinement every 200 iterations (a quick check)

The upstream shell scripts get their paths through the variables they read (DATASET_ROOT_DIR, OUTPUT_DIR, SCENE,
PIPELINE_VARIANT=sam3, ...). The working folder is a copy of the pinned commit, so ./data and ./output stay unused.

    python -m integrations.vlsplat.pipeline STAGE --src SRC --data DATA_ROOT --scene NAME --run RUN_DIR \
        --py VENV_PY --py-masks MASK_PY --weights WEIGHTS --sam2-src SAM2_SRC
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


# nvidia-smi lists every GPU of the node; sample the first GPU that the job may use.
_VISIBLE = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
GPU_SELECT = ["-i", _VISIBLE] if _VISIBLE else []


class GpuSampler(threading.Thread):
    """Peak used GPU memory (MiB) during one step, from nvidia-smi every `period` seconds."""

    def __init__(self, period: float = 2.0):
        super().__init__(daemon=True)
        self.period, self.peak, self.stop_flag = period, 0, threading.Event()

    def run(self):
        while not self.stop_flag.is_set():
            try:
                out = subprocess.run(["nvidia-smi", *GPU_SELECT, "--query-gpu=memory.used",
                                      "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=20).stdout.split()
                if out:
                    self.peak = max(self.peak, int(out[0]))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            self.stop_flag.wait(self.period)


def run_step(name: str, cmd: list[str], env: dict, cwd: Path, run: Path, record: dict) -> int:
    """Run one command, log it to RUN/logs/NAME.log, and store seconds, peak GPU MiB and the exit code."""
    (run / "logs").mkdir(parents=True, exist_ok=True)
    log = run / "logs" / f"{name}.log"
    sampler = GpuSampler()
    sampler.start()
    t0 = time.time()
    with log.open("w") as fh:
        code = subprocess.run(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    sampler.stop_flag.set()
    sampler.join()
    record[name] = {"seconds": round(time.time() - t0, 1), "peak_gpu_mib": sampler.peak, "exit": code}
    print(f"== {name}: exit {code}, {record[name]['seconds']} s, peak {sampler.peak} MiB", flush=True)
    return code


def parse_render_report(log: Path) -> dict:
    """mIoU, mAcc and per-class IoU/Acc from the report that eval_ckpt_semantic_vs_gt.py prints."""
    text = log.read_text()
    m = re.search(r"mIoU ([0-9.]+)\s+mAcc ([0-9.]+)", text)
    out = {"mIoU": float(m.group(1)), "mAcc": float(m.group(2))} if m else {}
    rows = re.findall(r"^(\w+)\s+([0-9.]+)\s+([0-9.]+)$", text, flags=re.M)
    out["per_class"] = {name: {"iou": float(i), "acc": float(a)} for name, i, a in rows}
    return out


def parse_point_report(log: Path) -> dict:
    """Every 'mIoU x mAcc y' line of eval_3d_point_semantic.py, with the label in front of it."""
    out = {}
    for line in log.read_text().splitlines():
        m = re.search(r"mIoU[ =:]+([0-9.]+).*mAcc[ =:]+([0-9.]+)", line)
        if m:
            key = line.split("mIoU")[0].strip(" :[]-") or f"line{len(out)}"
            out[key] = {"mIoU": float(m.group(1)), "mAcc": float(m.group(2))}
    return out


def graph_summary(path: Path) -> dict:
    g = json.loads(path.read_text())
    nodes = g.get("nodes", [])
    return {"nodes": len(nodes), "target_nodes": sum(bool(n.get("target")) for n in nodes),
            "edges": len(g.get("edges", [])),
            "classes": sorted({str(n.get("class_name")) for n in nodes}),
            "target_classes": sorted(str(n.get("class_name")) for n in nodes if n.get("target"))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["masks", "render", "point", "point_baseline", "smoke"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--data", required=True, help="dataset root; the scene is DATA/SCENE")
    ap.add_argument("--scene", default="ai_048_010")
    ap.add_argument("--run", required=True)
    ap.add_argument("--py", required=True)
    ap.add_argument("--py-masks", default="")
    ap.add_argument("--weights", default="")
    ap.add_argument("--sam2-src", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse-run", default="", help="point_baseline: the run folder of a point stage (default: --run)")
    args = ap.parse_args()

    src, data, run = Path(args.src), Path(args.data), Path(args.run)
    scene_dir = data / args.scene
    out_root = run / "output"
    run.mkdir(parents=True, exist_ok=True)
    rec: dict = {}
    env = dict(os.environ)
    venv_bin = str(Path(args.py).parent)
    env.update({"PATH": venv_bin + os.pathsep + env["PATH"], "PYTHONNOUSERSITE": "1",
                "DATASET_ROOT_DIR": str(data), "OUTPUT_DIR": str(out_root), "SCENE": args.scene,
                "PIPELINE_VARIANT": "sam3", "SEED": str(args.seed),
                "PORT": os.environ.get("PORT") or str(6009 + int(os.environ.get("SLURM_JOB_ID", "0")) % 1000)})
    env.pop("PYTHONPATH", None)
    code = 0

    if args.stage == "masks":
        menv = dict(env)
        menv["PATH"] = str(Path(args.py_masks).parent) + os.pathsep + os.environ["PATH"]
        menv["PYTHONPATH"] = os.pathsep.join([args.sam2_src, str(REPO)])
        menv["HF_HUB_OFFLINE"] = "1"
        w = Path(args.weights)
        img = str(scene_dir / "images")
        code |= run_step("masks_gdino_sam2", [args.py_masks, "-m", "integrations.vlsplat.masks_gdino_sam2",
                                              "--image-dir", img, "--vlsplat-src", str(src),
                                              "--gdino", str(w / "grounding-dino-tiny"),
                                              "--sam2-ckpt", str(w / "sam2.1_hiera_large.pt")], menv, REPO, run, rec)
        menv["PYTHONPATH"] = args.sam2_src
        code |= run_step("masks_sam2_auto", [args.py_masks, str(src / "preprocess/sam2/generate_object_masks_sam2.py"),
                                             "--image-dir", img, "--sam2-ckpt", str(w / "sam2.1_hiera_large.pt"),
                                             "--skip-existing"], menv, src, run, rec)
        code |= run_step("masks_merge", [args.py_masks, str(src / "preprocess/merge_sam2_sam3.py"), "--image-dir", img],
                         menv, src, run, rec)
        labels: dict = {}
        for f in sorted((scene_dir / "object_mask_json").glob("*.json")):
            for v in json.loads(f.read_text()).values():
                lab = str(v.get("label", "sam2")) if isinstance(v, dict) else "?"
                labels[lab] = labels.get(lab, 0) + 1
        rec["mask_instances_by_label"] = labels
        stats = scene_dir / "gdino_sam2_stats.json"
        if stats.is_file():
            rec["gdino_sam2"] = json.loads(stats.read_text())

    elif args.stage in ("render", "smoke"):
        cfg = "vlsplat_render_scannetpp"
        e = dict(env, DATASET_CONFIG=cfg)
        base = out_root / args.scene / "base_15k"
        if args.stage == "render":
            code |= run_step("step1_train_15k", ["bash", "1_train_15k.sh"], e, src, run, rec)
            it0, it1, extra = 15000, 30000, []
        else:
            it0, it1 = 600, 1200
            extra = ["--sg-refine-end", "1100", "--sg-refine-interval", "200"]
            code |= run_step("step1_train_15k", [
                args.py, "train_vlsplat.py", "--iterations", str(it0), "--save_iterations", str(it0),
                "--checkpoint_iterations", str(it0), "-s", str(scene_dir), "-m", str(base), "--images", "images",
                "--object_path", "object_mask", "--weight_loss", "1e-0", "--seed", str(args.seed), "--resolution",
                "2", "--port", e["PORT"], "--dataset-config", cfg, "--train_split", "--eval"], e, src, run, rec)
        e2 = dict(e, ITER=str(it0))
        code |= run_step("step2_init_scene_graph", ["bash", "2_init_scene_graph.sh"], e2, src, run, rec)
        g0 = base / "point_cloud" / f"iteration_{it0}" / "scene_graph_sam3.json"
        if g0.is_file():
            rec["graph_step2"] = graph_summary(g0)
        e3 = dict(e, START_ITER=str(it0), END_ITER=str(it1))
        code |= run_step("step3_train_15k_30k", ["bash", "3_train_15k_30k.sh", *extra], e3, src, run, rec)
        refined = out_root / args.scene / "vlsplat_30k" / "point_cloud" / f"iteration_{it1}"
        if (refined / "scene_graph.json").is_file():
            rec["graph_final"] = graph_summary(refined / "scene_graph.json")
        gt = scene_dir / "gt" / "render"
        evals = [("eval_vlsplat", refined, refined / "scene_graph.json"),
                 ("eval_stage1_only", base / "point_cloud" / f"iteration_{it0}", g0)]
        if args.stage == "render":
            ue = dict(e, DATASET_CONFIG="unified_lift+ours_scannetpp", START_ITER=str(it0), END_ITER=str(it1))
            code |= run_step("baseline_unified_lift_15k_30k", ["bash", "3_train_15k_30k.sh"], ue, src, run, rec)
            ul = out_root / args.scene / "unified_lift_30k" / "point_cloud" / f"iteration_{it1}"
            code |= run_step("baseline_graph", [
                args.py, "script/prepare_scene_graph_for_unified_lift.py", "--exp-dir", str(ul), "--source-path",
                str(scene_dir), "--object-path", str(scene_dir / "object_mask"), "--label-json-root",
                str(scene_dir / "object_mask_json"), "--images", "images", "--resolution", "4", "--target-classes",
                "cabinet", "bed", "chair", "desk", "sofa", "monitor", "--out-json", str(ul / "scene_graph_eval.json")],
                e, src, run, rec)
            evals.append(("eval_unified_lift", ul, ul / "scene_graph_eval.json"))
        for name, exp, graph in evals:
            if not graph.is_file():
                rec[name] = {"exit": "missing graph"}
                continue
            c = run_step(name, [args.py, "script/eval_ckpt_semantic_vs_gt.py", "--exp-dir", str(exp), "--scene-root",
                                str(scene_dir), "--gt-dir", str(gt), "--scene-graph-json", str(graph), "--split",
                                "test", "--out-dir", str(run / name)], e, src, run, rec)
            if c == 0:
                rec[name].update(parse_render_report(run / "logs" / f"{name}.log"))
            code |= c

    elif args.stage == "point":
        e = dict(env, DATASET_CONFIG="vlsplat_point_scannetv2")
        code |= run_step("step1_train_15k", ["bash", "1_train_15k.sh"], e, src, run, rec)
        code |= run_step("step2_init_scene_graph", ["bash", "2_init_scene_graph.sh"], e, src, run, rec)
        g0 = out_root / args.scene / "base_15k_fixed" / "point_cloud" / "iteration_15000" / "scene_graph_sam3.json"
        if g0.is_file():
            rec["graph_step2"] = graph_summary(g0)
        code |= run_step("step3_train_15k_30k", ["bash", "3_train_15k_30k.sh"], e, src, run, rec)
        pred = out_root / args.scene / "vlsplat_30k_fixed"
        final = pred / "point_cloud" / "iteration_30000" / "scene_graph.json"
        if final.is_file():
            rec["graph_final"] = graph_summary(final)
        c = run_step("eval_point", [args.py, "script/eval_3d_point_semantic.py", "--pred-dir", str(pred), "--gt-dir",
                                    str(scene_dir / "gt" / "points"), "--no-panoptic"], e, src, run, rec)
        if c == 0:
            rec["eval_point"].update(parse_point_report(run / "logs" / "eval_point.log"))
        code |= c
        c = run_step("eval_point_stage1_only", [
            args.py, "script/eval_3d_point_semantic.py", "--pred-dir", str(out_root / args.scene / "base_15k_fixed"),
            "--gt-dir", str(scene_dir / "gt" / "points"), "--scene-graph-json", str(g0), "--no-panoptic"], e, src, run, rec)
        if c == 0:
            rec["eval_point_stage1_only"].update(parse_point_report(run / "logs" / "eval_point_stage1_only.log"))
        code |= c

    elif args.stage == "point_baseline":
        base = Path(args.reuse_run or run) / "output" / args.scene / "base_15k_fixed"
        g0 = base / "point_cloud" / "iteration_15000" / "scene_graph_sam3.json"
        e = dict(env, DATASET_CONFIG="vlsplat_point_scannetv2", REFINE_RUN="unified_lift_30k_fixed",
                 START_CHECKPOINT=str(base / "chkpnt15000.pth"), SCENE_GRAPH_PATH=str(g0))
        code |= run_step("baseline_unified_lift_15k_30k", ["bash", "3_train_15k_30k.sh", "--unified-lift"], e, src,
                         run, rec)
        ul = out_root / args.scene / "unified_lift_30k_fixed"
        exp = ul / "point_cloud" / "iteration_30000"
        code |= run_step("baseline_graph", [
            args.py, "script/prepare_scene_graph_for_unified_lift.py", "--exp-dir", str(exp), "--source-path",
            str(scene_dir), "--object-path", str(scene_dir / "object_mask"), "--label-json-root",
            str(scene_dir / "object_mask_json"), "--images", "images", "--resolution", "4", "--target-classes",
            "cabinet", "bed", "chair", "desk", "sofa", "monitor", "--out-json", str(exp / "scene_graph_eval.json")],
            e, src, run, rec)
        if (exp / "scene_graph_eval.json").is_file():
            rec["graph_baseline"] = graph_summary(exp / "scene_graph_eval.json")
        c = run_step("eval_point_unified_lift", [
            args.py, "script/eval_3d_point_semantic.py", "--pred-dir", str(ul), "--gt-dir",
            str(scene_dir / "gt" / "points"), "--scene-graph-json", str(exp / "scene_graph_eval.json"),
            "--no-panoptic"], e, src, run, rec)
        if c == 0:
            rec["eval_point_unified_lift"].update(parse_point_report(run / "logs" / "eval_point_unified_lift.log"))
        code |= c

    rec["stage"], rec["scene"], rec["seed"] = args.stage, args.scene, args.seed
    (run / f"results_{args.stage}.json").write_text(json.dumps(rec, indent=1))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
