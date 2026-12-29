# SPDX-License-Identifier: Apache-2.0
"""LoRA fine-tune of the student on the teacher labels of the train split (transformers + PEFT).

    python -m integrations.policy_api.finetune --labels RUN/teacher.jsonl --seed 0 --out RUN/lora/seed0
    python -m integrations.policy_api.finetune --labels RUN/teacher.jsonl --val --eval-gen --epochs 12 \\
        --fraction 0.25 --rank 8 --lr 1e-3 --out RUN/dl/size0.25          # one run of the study in dl.py

The input is the same prompt and the same two frames (STUDENT_SIZE) that the served model gets. The target is
the teacher's answer as compact JSON, then the end-of-turn token. The loss counts only these answer tokens:
the prompt and the image tokens get the label -100. LoRA sits on the attention and MLP projections of the
language model only, because vLLM serves LoRA on these layers.

Held-out data. Default: the teacher labels of the test split (a loss curve only). With --val: the validation
shots of pins.VAL_SHOTS leave the train split and become the held-out set. After each epoch the script then
writes the loss on the held-out set and on an equal-size subset of the training clips, and with --eval-gen
also the phase agreement and the mean box IoU of greedy answers against the teacher on both sets. The run goes
on to the last epoch, so the curves show what happens after the best point; `stop_epoch` is the epoch at which
early stopping with `--patience` would stop. OUT then holds the adapter of the epoch with the lowest held-out
loss (early stopping), and OUT/last the adapter of the last epoch. The test split never selects anything.

Memory. `--micro-batch` clips go through one forward pass, and their gradients add up to one optimizer step of
`--batch` clips (the same update, less activation memory). `--grad-ckpt` recomputes activations in the backward
pass: less memory again, about a third more compute.

After training, the script writes greedy answers of the saved adapter for the first `--parity` test clips;
evaluate.py compares them with the answers of vLLM with the same adapter.

With --profile, OUT/profile holds a torch.profiler trace, an operator table and a summary of 3 training steps
(shared/torch_profile.py).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import time

from integrations.policy_api import engine, frames, pins, schema, tb
from shared.torch_profile import StepProfiler, to_text

TARGET_MODULES = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"


def answer_text(ans: dict) -> str:
    return json.dumps(ans, separators=(",", ":"))


def split_of(row: dict, val: bool) -> str:
    """The split of a row; with val=True the train rows of the validation shots form the split "val"."""
    if val and row["split"] == "train" and row["shot"] in pins.VAL_SHOTS.get(row["source"], ()):
        return "val"
    return row["split"]


def subset(items: list, fraction: float, seed: int) -> list:
    """A seeded random subset of round(fraction * n) items (at least 1). Smaller fractions give subsets of the
    larger ones for the same seed, so a size sweep adds data and changes nothing else."""
    if fraction >= 1.0:
        return list(items)
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    keep = sorted(order[:max(1, round(fraction * len(items)))])
    return [items[i] for i in keep]


def examples(labels_path: pathlib.Path, split: str, val: bool = False) -> list[dict]:
    rows = {r["id"]: r for r in frames.load_rows()}
    out = []
    for line in labels_path.read_text().splitlines():
        rec = json.loads(line)
        r = rows.get(rec["id"])
        if r is None or split_of(r, val) != split or "answer" not in rec:
            continue
        out.append({**r, "answer": rec["answer"]})
    return out


def encode(proc, ex: dict, size) -> dict:
    """input_ids, labels (answer tokens only), pixel_values and image_grid_thw of one example."""
    images = [engine.load_image(pins.FRAME_DIR / ex["prev_image"], size),
              engine.load_image(pins.FRAME_DIR / ex["image"], size)]
    prompt = engine.chat_prompt(proc, ex["machine"])      # the same text that vLLM gets (engine.prompt_text)
    full = prompt + answer_text(ex["answer"]) + "<|im_end|>\n"
    enc = proc(text=[full], images=images, return_tensors="pt")
    n_prompt = proc(text=[prompt], images=images, return_tensors="pt")["input_ids"].shape[1]
    ids = enc["input_ids"][0]
    labels = ids.clone()
    labels[:n_prompt] = -100
    labels[-1] = -100                     # the newline after <|im_end|>
    # transformers 5 computes the multimodal RoPE of Qwen3-VL from mm_token_type_ids (0 text, 1 image).
    return {"input_ids": ids, "labels": labels, "pixel_values": enc["pixel_values"],
            "image_grid_thw": enc["image_grid_thw"], "mm_token_type_ids": enc["mm_token_type_ids"][0],
            "n_answer": int((labels != -100).sum())}


def collate(batch: list[dict], pad_id: int) -> dict:
    import torch

    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    mm = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k], lab[i, :k], att[i, :k], mm[i, :k] = b["input_ids"], b["labels"], 1, b["mm_token_type_ids"]
    return {"input_ids": ids, "labels": lab, "attention_mask": att, "mm_token_type_ids": mm,
            "pixel_values": torch.cat([b["pixel_values"] for b in batch]),
            "image_grid_thw": torch.cat([b["image_grid_thw"] for b in batch])}


def generate(model, proc, exs: list[dict], batch: int) -> dict:
    """Greedy answers (text) of the model for the examples, in batches with left padding."""
    import torch

    tok = proc.tokenizer
    side = tok.padding_side
    tok.padding_side = "left"
    out = {}
    model.eval()
    with torch.no_grad():
        for i in range(0, len(exs), batch):
            part = exs[i:i + batch]
            images = [engine.load_image(pins.FRAME_DIR / e[k], pins.STUDENT_SIZE)
                      for e in part for k in ("prev_image", "image")]
            texts = [engine.chat_prompt(proc, e["machine"]) for e in part]
            enc = proc(text=texts, images=images, return_tensors="pt", padding=True).to("cuda")
            gen = model.generate(**enc, max_new_tokens=engine.MAX_TOKENS, do_sample=False)
            for e, g in zip(part, gen[:, enc["input_ids"].shape[1]:]):
                out[e["id"]] = tok.decode(g, skip_special_tokens=True)
    tok.padding_side = side
    model.train()
    return out


def gen_metrics(texts: dict, exs: list[dict]) -> dict:
    """Phase agreement and mean box IoU of greedy answers against the teacher answers (the training targets)."""
    from integrations.policy_api import evaluate

    pred, ref, rows = {}, {}, {}
    bad = 0
    for e in exs:
        rows[e["id"]] = e
        ref[e["id"]] = {"phase": e["answer"]["phase"],
                        "boxes": {k: schema.normalize_box(e["answer"][k]) for k in pins.OBJECTS}}
        try:
            pred[e["id"]] = schema.parse(texts[e["id"]], e["machine"])
        except schema.ParseError:
            bad += 1
            pred[e["id"]] = {"phase": None, **{k: None for k in pins.OBJECTS}}
    c = evaluate.compare(pred, ref, rows, has_phase=True)
    return {"phase": c["phase"]["rate"], "iou": c["mean_iou_all_objects"]["mean"], "parse_errors": bad,
            "clips": len(exs)}


def train(args) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import AutoModelForImageTextToText

    seed, epochs, batch, lr, rank, out = args.seed, args.epochs, args.batch, args.lr, args.rank, args.out
    run = args.run_name or f"student_lora_seed{seed}"
    random.seed(seed)
    torch.manual_seed(seed)
    engine.cap_gpu_memory()
    md = str(engine.model_path("student"))
    proc = engine.processor(md)
    exs_all = examples(args.labels, "train", args.val)
    exs = subset(exs_all, args.fraction, seed)
    held_exs = examples(args.labels, "val" if args.val else "test", args.val)
    probe_exs = subset(exs, min(1.0, len(held_exs) / len(exs)), seed + 1)    # train clips, as many as held out
    t0 = time.time()
    data = [encode(proc, e, pins.STUDENT_SIZE) for e in exs]
    held = [encode(proc, e, pins.STUDENT_SIZE) for e in held_exs]
    probe = [data[exs.index(e)] for e in probe_exs]
    enc_s = time.time() - t0
    # use_kernels=False: transformers 5 would fetch layer kernels from the Hub; the jobs run offline.
    model = AutoModelForImageTextToText.from_pretrained(md, dtype=torch.bfloat16, use_kernels=False).to("cuda")
    if args.grad_ckpt:   # recompute activations in the backward pass: less memory, about a third more compute
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=TARGET_MODULES, bias="none",
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps = epochs * math.ceil(len(data) / batch)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    pad = proc.tokenizer.pad_token_id
    hp = {"model": pins.MODELS["student"]["repo"], "seed": seed, "epochs": epochs, "batch": batch, "lr": lr,
          "rank": rank, "alpha": 2 * rank, "target_modules": TARGET_MODULES, "train_clips": len(data),
          "train_clips_available": len(exs_all), "fraction": args.fraction,
          "held_out": "validation shots" if args.val else "test split (teacher labels)",
          "held_out_clips": len(held), "image_size": list(pins.STUDENT_SIZE), "patience": args.patience,
          "micro_batch": args.micro_batch, "grad_ckpt": args.grad_ckpt}
    w = tb.writer(run, out, hp)

    def mean_loss(items: list[dict]) -> float:
        """Teacher-forced loss per answer token over the items."""
        model.eval()
        tot = n = 0.0
        with torch.no_grad():
            for i in range(0, len(items), args.micro_batch):
                b = {k: v.to("cuda") for k, v in collate(items[i:i + args.micro_batch], pad).items()}
                k = int((b["labels"] != -100).sum())
                tot += float(model(**b).loss) * k
                n += k
        model.train()
        return tot / max(n, 1.0)

    log, curve, step = [], [], 0
    best = {"loss": float("inf"), "epoch": None}
    best_state = None
    stop_epoch, since_best = None, 0
    model.train()
    torch.cuda.reset_peak_memory_stats()
    # A short window: it must end before the evaluation at the end of the first epoch, and one step here holds
    # batch / micro_batch forward and backward passes.
    prof = StepProfiler(out / "profile", enabled=args.profile, wait=1, warmup=1, active=3)
    t1 = time.time()
    for ep in range(epochs):
        order = list(range(len(data)))
        random.Random(seed * 1000 + ep).shuffle(order)
        for i in range(0, len(order), batch):
            ts = time.time()
            items = [data[j] for j in order[i:i + batch]]
            n_tok = sum(len(d["input_ids"]) for d in items)
            n_ans = sum(d["n_answer"] for d in items)
            loss = 0.0
            # Micro-batches with gradient accumulation: the same update as one batch (mean over answer tokens),
            # with the activation memory of `micro_batch` clips.
            for k in range(0, len(items), args.micro_batch):
                part = items[k:k + args.micro_batch]
                with prof.region("collate and copy"):
                    mb = {key: v.to("cuda") for key, v in collate(part, pad).items()}
                w_part = sum(d["n_answer"] for d in part) / n_ans
                with prof.region("forward"):
                    ml = model(**mb).loss * w_part
                with prof.region("backward"):
                    ml.backward()
                with prof.region("wait for loss"):
                    loss += float(ml.detach())
            with prof.region("clip and optimizer"):
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
            dt = time.time() - ts
            rec = {"step": step, "epoch": ep, "loss": loss, "lr": sched.get_last_lr()[0], "grad_norm": gnorm,
                   "samples_per_s": len(items) / dt, "tokens_per_s": n_tok / dt}
            log.append(rec)
            for k in ("loss", "lr", "grad_norm", "samples_per_s", "tokens_per_s"):
                w.add_scalar(f"train/{k}", rec[k], step)
            w.add_scalar("train/gpu_mem_peak_gib", tb.gpu_memory_gib(), step)
            step += 1
            prof.step()
        pt = {"epoch": ep + 1, "step": step,
              "train_loss_running": sum(x["loss"] for x in log if x["epoch"] == ep) / max(1, sum(
                  x["epoch"] == ep for x in log))}
        with prof.region("evaluation"):
            pt["train_loss"], pt["held_out_loss"] = mean_loss(probe), mean_loss(held)
            if args.eval_gen:
                pt["train_gen"] = gen_metrics(generate(model, proc, probe_exs, batch), probe_exs)
                pt["held_out_gen"] = gen_metrics(generate(model, proc, held_exs, batch), held_exs)
        curve.append(pt)
        w.add_scalars("loss", {"train": pt["train_loss"], "held_out": pt["held_out_loss"]}, step)
        w.add_scalar("eval/held_out_loss", pt["held_out_loss"], step)
        w.add_scalar("eval/train_loss", pt["train_loss"], step)
        if args.eval_gen:
            for part in ("train", "held_out"):
                for k in ("phase", "iou"):
                    v = pt[f"{part}_gen"][k]
                    if v is not None:
                        w.add_scalar(f"eval/{part}_{k}", v, step)
        if pt["held_out_loss"] < best["loss"]:
            best = {"loss": pt["held_out_loss"], "epoch": ep + 1}
            since_best = 0
            if args.val:   # keep the LoRA weights of the best epoch (a few MB) for early stopping
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in get_peft_model_state_dict(model).items()}
        else:
            since_best += 1
            if stop_epoch is None and since_best >= args.patience:
                stop_epoch = ep + 1
        print(json.dumps({"run": run, **{k: v for k, v in pt.items()}}), flush=True)
    train_s = time.time() - t1
    prof.close()
    if prof.summary:
        w.add_text("profile", "```\n" + to_text(prof.summary) + "\n```", step)
    peak_gb = torch.cuda.max_memory_allocated() / 2**30
    out.mkdir(parents=True, exist_ok=True)
    saved = "last epoch"
    if best_state is not None:
        # Early stopping: OUT holds the adapter of the epoch with the lowest validation loss, OUT/last the last one.
        model.save_pretrained(out / "last")
        set_peft_model_state_dict(model, best_state)
        saved = f"epoch {best['epoch']} (lowest validation loss)"
    model.save_pretrained(out)
    # Greedy answers of the saved model for the parity check with vLLM.
    test = [r for r in frames.load_rows() if r["split"] == "test"][:args.parity]
    parity_error = None
    try:
        par = generate(model, proc, test, batch) if test else {}
        (out / "parity_hf.jsonl").write_text("".join(json.dumps({"id": i, "text": t}) + "\n"
                                                     for i, t in par.items()))
    except Exception as e:  # noqa: BLE001  (the adapter is saved; the parity check is optional)
        parity_error = repr(e)
    res = {"run": run, "seed": seed, "examples": len(data), "examples_available": len(exs_all),
           "fraction": args.fraction, "epochs": epochs, "batch": batch, "lr": lr, "rank": rank, "alpha": 2 * rank,
           "micro_batch": args.micro_batch, "steps": steps, "trainable_params": n_train, "all_params": n_all, "val": args.val,
           "held_out_clips": len(held), "encode_s": enc_s, "train_s": train_s, "peak_mem_gib": peak_gb,
           "answer_tokens_mean": sum(d["n_answer"] for d in data) / len(data),
           "curve": curve, "best_epoch": best["epoch"], "best_held_out_loss": best["loss"],
           "patience": args.patience, "stop_epoch": stop_epoch, "saved": saved, "grad_ckpt": args.grad_ckpt,
           "parity_error": parity_error,
           "tensorboard": str(tb.log_dir(run, out)), "log": log}
    (out / "train.json").write_text(json.dumps(res, indent=1))
    w.close()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32, help="clips per optimizer step")
    ap.add_argument("--micro-batch", type=int, default=8, help="clips per forward pass (gradient accumulation)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--fraction", type=float, default=1.0, help="share of the training clips (seeded subset)")
    ap.add_argument("--val", action="store_true", help="hold out the validation shots instead of the test split")
    ap.add_argument("--eval-gen", action="store_true", help="greedy answers and metrics after each epoch")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--parity", type=int, default=16)
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (less memory, slower)")
    ap.add_argument("--profile", action="store_true", help="profile 3 training steps into OUT/profile")
    ap.add_argument("--run-name")
    args = ap.parse_args()
    res = train(args)
    print(json.dumps({k: v for k, v in res.items() if k not in ("log", "curve")}))


if __name__ == "__main__":
    main()
