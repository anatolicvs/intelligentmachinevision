# SPDX-License-Identifier: Apache-2.0
"""The fine-tuning study: under- and overfitting, data size, LoRA rank, learning rate, early stopping, and the
box-target error of the Florence-2 prototype, measured.

    python -m integrations.policy_api.dl run --labels RUN/teacher.jsonl --out RUN/dl --gpus 0,1,2,3 --per-gpu 3
    python -m integrations.policy_api.dl report --out RUN/dl          # results/dl.json, figures/dl_*.png

Every student run trains on the train split without the validation shots (pins.VAL_SHOTS) and measures, after
each epoch, the loss and the greedy answers on the validation clips and on as many training clips (finetune.py
--val --eval-gen). The targets are the teacher's answers, so "phase" and "IoU" here mean agreement with the
teacher. The Florence-2 runs train the same LoRA three times and change only the box targets (florence.py
--encoding); their predictions on the test clips are compared with the reference boxes.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import pathlib
import subprocess
import sys
import time

from integrations.policy_api import pins

BASE = {"rank": 16, "lr": 2e-4, "fraction": 1.0, "seed": 0}
EPOCHS = 12


def plan() -> list[dict]:
    """The student runs: the base setting with 3 seeds, then one factor changed at a time."""
    runs = [{"name": f"base_seed{s}", "group": "seed", **BASE, "seed": s} for s in (0, 1, 2)]
    runs += [{"name": f"size_{f:g}", "group": "size", **BASE, "fraction": f} for f in (0.1, 0.25, 0.5)]
    runs += [{"name": f"rank_{r}", "group": "rank", **BASE, "rank": r} for r in (2, 8, 64)]
    runs += [{"name": f"lr_{lr:g}", "group": "lr", **BASE, "lr": lr} for lr in (2e-5, 1e-3, 5e-3)]
    return runs


FLORENCE = ("fixed", "pixels", "prototype")       # florence.py --encoding; "zeroshot": no fine-tuning


def commands(labels: pathlib.Path, out: pathlib.Path, epochs: int) -> list[tuple[str, list[str]]]:
    py = [sys.executable, "-m"]
    cmds = []
    for r in plan():
        cmds.append((r["name"], py + ["integrations.policy_api.finetune", "--labels", str(labels), "--val",
                                      "--eval-gen", "--epochs", str(epochs), "--seed", str(r["seed"]),
                                      "--rank", str(r["rank"]), "--lr", str(r["lr"]), "--fraction",
                                      str(r["fraction"]), "--parity", "16" if r["group"] == "seed" else "0",
                                      "--micro-batch", "16", "--grad-ckpt", "--run-name", f"dl_{r['name']}",
                                      "--out", str(out / r["name"])]))
    d = out / "florence_zeroshot"
    cmds.append(("florence_zeroshot", ["bash", "-c", f"mkdir -p {d} && {sys.executable} -m integrations.policy_api."
                                       f"florence predict --split test --batch 64 --out {d}/pred_test.jsonl"]))
    for enc in FLORENCE:
        d = out / f"florence_{enc}"
        cmds.append((f"florence_{enc}", ["bash", "-c",
                     f"{sys.executable} -m integrations.policy_api.florence train --labels {labels} --encoding {enc} "
                     f"--out {d} && {sys.executable} -m integrations.policy_api.florence predict --split test --batch 64 "
                     f"--adapter {d} --out {d}/pred_test.jsonl"]))
    return cmds


def run(args) -> None:
    """Start the runs on the GPUs, `per_gpu` at a time on each, longest first; wait for all of them."""
    out = args.out
    (out / "logs").mkdir(parents=True, exist_ok=True)
    gpus = args.gpus.split(",")
    todo = commands(args.labels, out, args.epochs)
    if args.only:
        keep = set(args.only.replace("+", ",").split(","))
        todo = [c for c in todo if c[0] in keep]
    slots = list(itertools.chain.from_iterable(gpus for _ in range(args.per_gpu)))     # round robin over GPUs
    running: dict = {}
    status = {}
    t0 = time.time()
    while todo or running:
        while todo and slots:
            name, cmd = todo.pop(0)
            g = slots.pop(0)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": g,
                   "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")}
            if args.mem_fraction:
                env["POLICY_API_MEM_FRACTION"] = str(args.mem_fraction)
            log = open(out / "logs" / f"{name}.log", "w")
            running[name] = (subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), g, time.time())
            print(f"[dl] {time.time() - t0:7.0f} s start {name} on GPU {g}", flush=True)
        time.sleep(5)
        for name, (p, g, ts) in list(running.items()):
            if p.poll() is not None:
                status[name] = {"rc": p.returncode, "gpu": g, "seconds": time.time() - ts}
                print(f"[dl] {time.time() - t0:7.0f} s done {name} rc {p.returncode}", flush=True)
                del running[name]
                slots.append(g)
    st_path = out / "status.json"
    merged_runs = {}
    if args.only and st_path.exists():
        merged_runs.update(json.loads(st_path.read_text()).get("runs", {}))
    merged_runs.update(status)
    st_path.write_text(json.dumps({"seconds": time.time() - t0, "gpus": gpus,
                                   "per_gpu": args.per_gpu, "mem_fraction": args.mem_fraction,
                                   "host_note": args.host_note, "runs": merged_runs}, indent=1))


def summary(out: pathlib.Path, labels: pathlib.Path) -> dict:
    from integrations.policy_api import evaluate, frames, schema

    res: dict = {"job": os.environ.get("POLICY_API_JOB") or os.environ.get("SLURM_JOB_ID"), "val_shots": {k: list(v) for k, v in pins.VAL_SHOTS.items()},
                 "base": BASE, "student": {}, "florence": {}}
    st = out / "status.json"
    if st.exists():
        res["status"] = json.loads(st.read_text())
    for r in plan():
        f = out / r["name"] / "train.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text())
        log = j.pop("log")
        curve = j["curve"]
        best = min(curve, key=lambda c: c["held_out_loss"])
        last = curve[-1]
        stop = next((c for c in curve if c["epoch"] == j["stop_epoch"]), None)
        pick = lambda c: None if c is None else {                                       # noqa: E731
            "epoch": c["epoch"], "train_loss": c["train_loss"], "held_out_loss": c["held_out_loss"],
            "held_out_phase": c["held_out_gen"]["phase"], "held_out_iou": c["held_out_gen"]["iou"],
            "train_phase": c["train_gen"]["phase"], "train_iou": c["train_gen"]["iou"]}
        res["student"][r["name"]] = {
            **{k: r[k] for k in ("group", "rank", "lr", "fraction", "seed")},
            "examples": j["examples"], "examples_available": j["examples_available"],
            "held_out_clips": j["held_out_clips"], "steps": j["steps"], "train_s": j["train_s"],
            "peak_mem_gib": j["peak_mem_gib"], "trainable_params": j["trainable_params"],
            "samples_per_s_median": sorted(x["samples_per_s"] for x in log)[len(log) // 2],
            "best": pick(best), "last": pick(last), "early_stop": pick(stop), "patience": j["patience"],
            "curve": curve, "step_loss": [x["loss"] for x in log], "tensorboard": j["tensorboard"]}
    ref_doc = json.loads(evaluate.REFERENCE.read_text())
    ref = {f["id"]: f for f in ref_doc["frames"]}
    rows = {r["id"]: r for r in frames.load_rows()}
    teacher = {i: {"phase": a["phase"], "boxes": {k: schema.normalize_box(a[k]) for k in pins.OBJECTS}}
               for i, a in evaluate.answers(evaluate.read_jsonl(labels)).items() if rows[i]["split"] == "test"}
    for enc in ("zeroshot",) + FLORENCE:
        d = out / f"florence_{enc}"
        if not (d / "pred_test.jsonl").exists():
            continue
        pred = {}
        raw = []
        for line in (d / "pred_test.jsonl").read_text().splitlines():
            rec = json.loads(line)
            pred[rec["id"]] = rec["answer"]
            raw.append(rec.get("raw"))
        tr = json.loads((d / "train.json").read_text()) if (d / "train.json").exists() else {}
        c = evaluate.compare(pred, ref, rows, has_phase=False)
        t = evaluate.compare(pred, teacher, rows, has_phase=False)
        res["florence"][enc] = {
            **{k: tr.get(k) for k in ("coordinates_over_999", "coordinates", "target_tokens_mean", "loss_first",
                                      "loss_last", "examples", "train_s", "peak_mem_gib", "tensorboard")},
            "vs_reference": {"box_clips": c["box_clips"], "mean_iou": c["mean_iou_all_objects"],
                             "objects": {k: v["mean_iou"] for k, v in c["objects"].items()},
                             "hit_iou50": {k: v["hit_iou50"] for k, v in c["objects"].items()}},
            "vs_teacher": {"box_clips": t["box_clips"], "mean_iou": t["mean_iou_all_objects"],
                           "objects": {k: v["mean_iou"] for k, v in t["objects"].items()}},
            "boxes_found": sum(v is not None for a in pred.values() for k, v in a.items() if k != "phase"),
            "boxes_asked": 4 * len(pred), "example_raw": raw[0] if raw else None}
    probe = out.parent / "mem_probe"
    if probe.exists():
        # The memory and speed of one optimizer step of 32 clips, by micro-batch and gradient checkpointing.
        res["memory_probe"] = {"host": json.loads((probe / "host.json").read_text()) if (probe / "host.json").exists()
                               else None, "runs": {}}
        for f in sorted(probe.glob("*/train.json")):
            j = json.loads(f.read_text())
            sp = sorted(x["samples_per_s"] for x in j["log"])
            res["memory_probe"]["runs"][f.parent.name] = {
                k: j[k] for k in ("micro_batch", "grad_ckpt", "batch", "examples", "peak_mem_gib", "train_s")}
            res["memory_probe"]["runs"][f.parent.name].update(
                samples_per_s_median=sp[len(sp) // 2], step_losses=[x["loss"] for x in j["log"]])
    return res


def figures(res: dict, figdir: pathlib.Path) -> list[pathlib.Path]:
    import matplotlib.pyplot as plt

    made = []
    st = res["student"]
    if "base_seed0" in st:
        c = st["base_seed0"]["curve"]
        ep = [x["epoch"] for x in c]
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
        axs[0].plot(ep, [x["train_loss"] for x in c], marker="o", label="training clips")
        axs[0].plot(ep, [x["held_out_loss"] for x in c], marker="o", label="validation clips")
        axs[0].set_ylabel("loss per answer token")
        for ax, key, lab in ((axs[1], "phase", "phase agreement with the teacher"),
                             (axs[2], "iou", "mean box IoU with the teacher")):
            ax.plot(ep, [x["train_gen"][key] for x in c], marker="o", label="training clips")
            ax.plot(ep, [x["held_out_gen"][key] for x in c], marker="o", label="validation clips")
            ax.set_ylabel(lab)
            ax.set_ylim(0, 1)
        b = st["base_seed0"]["best"]["epoch"]
        for ax in axs:
            ax.axvline(b, color="#5b5b5b", ls=":", lw=1.2, label=f"lowest validation loss (epoch {b})")
            ax.set_xlabel("epoch")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        p = figdir / "dl_curves.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(p)
    groups = [("size", "fraction", "share of the training clips"), ("rank", "rank", "LoRA rank"),
              ("lr", "lr", "learning rate")]
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, (g, key, lab) in zip(axs, groups):
        rs = [v for v in st.values() if v["group"] == g or v["group"] == "seed" and v["seed"] == 0]
        rs.sort(key=lambda v: v[key])
        if not rs:
            continue
        x = [v[key] for v in rs]
        for which, style in (("best", "-o"), ("last", "--s")):
            ax.plot(x, [v[which]["held_out_iou"] for v in rs], style, label=f"validation IoU, {which} epoch")
            ax.plot(x, [v[which]["train_iou"] for v in rs], style, alpha=0.5, label=f"training IoU, {which} epoch")
        ax.set_xscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:g}" for v in x])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel(lab)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    axs[0].set_ylabel("mean box IoU with the teacher")
    fig.tight_layout()
    p = figdir / "dl_sweeps.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    made.append(p)
    fl = res["florence"]
    if fl:
        fig, ax = plt.subplots(figsize=(7, 3.4))
        names = [e for e in ("zeroshot",) + FLORENCE if e in fl]
        m = [fl[e]["vs_reference"]["mean_iou"] for e in names]
        v = [x["mean"] or 0.0 for x in m]
        lo = [vi - (x["ci95"][0] if x["ci95"][0] is not None else vi) for vi, x in zip(v, m)]
        hi = [(x["ci95"][1] if x["ci95"][1] is not None else vi) - vi for vi, x in zip(v, m)]
        ax.barh(names, v, xerr=[lo, hi], color="#f2b200", ecolor="#1b1b1b", capsize=3)
        ax.set_xlim(0, 1)
        ax.set_xlabel("mean box IoU against the reference, test clips (95 % interval)")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        p = figdir / "dl_florence_targets.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        made.append(p)
    return made


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("run", "report", "plan"))
    ap.add_argument("--labels", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--per-gpu", type=int, default=3)
    ap.add_argument("--mem-fraction", type=float, help="PyTorch memory cap of each run on its GPU")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--only", help="run names, separated by + or ,")
    ap.add_argument("--host-note", default="")
    ap.add_argument("--results", type=pathlib.Path, default=pins.RESULTS / "dl.json")
    args = ap.parse_args()
    if args.what == "plan":
        for name, cmd in commands(args.labels or pathlib.Path("LABELS"), args.out, args.epochs):
            print(name, " ".join(cmd))
        return
    if args.what == "run":
        run(args)
        return
    res = summary(args.out, args.labels or args.out.parent / "teacher.jsonl")
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(pins.public_path(res), indent=1))
    pins.FIGURES.mkdir(parents=True, exist_ok=True)
    for p in figures(res, pins.FIGURES):
        print(p)


if __name__ == "__main__":
    main()
