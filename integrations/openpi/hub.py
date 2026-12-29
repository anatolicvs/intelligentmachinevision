#!/usr/bin/env python3
"""Stage the LIBERO fine-tunes of pi0, pi0-FAST and pi0.5 for the Hugging Face Hub, and check a staged folder (ours).

slurms/openpi_finetune.sh keeps the final weights of each run in bfloat16 below $OPENPI_ROOT/finetune/CONFIG/full/checkpoint
(params/ in the Orbax format of openpi, assets/ with the normalization statistics). This file builds one Hub repository
with one subfolder for each model:

    python integrations/openpi/hub.py stage --config pi0_fast_libero --out $IMV_DATA/hf_staging/openpi-libero-finetunes
    python integrations/openpi/hub.py card --out $IMV_DATA/hf_staging/openpi-libero-finetunes
    python integrations/openpi/hub.py check --out $IMV_DATA/hf_staging/openpi-libero-finetunes

stage refuses a model whose evaluation is not complete: 2,000 trials, each with a result and no simulator error.
The weight files are hard links, so a staged model takes no extra space. Orbax files hold arrays and JSON, no pickle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
SUITE_NAMES = {"libero_spatial": "Spatial", "libero_object": "Object", "libero_goal": "Goal", "libero_10": "Long (LIBERO-10)"}
MODELS = {"pi0_libero": "pi0", "pi0_fast_libero": "pi0-FAST", "pi05_libero": "pi0.5"}
BASES = {"pi0_libero": "pi0_base", "pi0_fast_libero": "pi0_fast_base", "pi05_libero": "pi05_base"}
TRIALS = 2000
TRAIN_STEPS = 30_000   # the default of all three openpi configs; the full runs set no STEPS
OPENPI_COMMIT = "215abfb217dbac7d5f1273282331b9b1866c0479"
PUBLIC_REPO = "https://github.com/anatolicvs/intelligentmachinevision"


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def link_tree(source: pathlib.Path, target: pathlib.Path) -> None:
    """Copy a folder as hard links (same file system), else as a plain copy."""
    for path in sorted(source.rglob("*")):
        dest = target / path.relative_to(source)
        if path.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, dest)
        except OSError:
            shutil.copy2(path, dest)


def complete(facts: dict) -> list[str]:
    """Reasons why the evaluation of the fine-tune is not complete. An empty list means: ready."""
    ours = facts.get("success", {}).get("ours", {})
    problems = []
    if ours.get("all", {}).get("trials") != TRIALS:
        problems.append(f"{ours.get('all', {}).get('trials', 0)} of {TRIALS} trials")
    if ours.get("errors"):
        problems.append(f"{ours['errors']} trials with a simulator error")
    steps = facts.get("training", {}).get("steps")
    if steps is None or not TRAIN_STEPS - 100 <= steps < TRAIN_STEPS:
        problems.append(f"training log ends at step {steps}, expected the last logged step before {TRAIN_STEPS:,}")
    return problems


def stage(config: str, out: pathlib.Path, root: pathlib.Path, exp: str) -> None:
    run = root / "finetune" / config / exp
    facts = json.loads((HERE / "results" / f"finetune_{config}.json").read_text())
    problems = complete(facts)
    if problems:
        raise SystemExit(f"[hub] {config} is not ready: {'; '.join(problems)}")
    target = out / config
    shutil.rmtree(target, ignore_errors=True)
    link_tree(run / "checkpoint", target)
    (target / "results.json").write_text(json.dumps(facts, indent=1) + "\n")
    files = sorted(p for p in target.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    lines = [f"{sha256(p)}  {p.relative_to(target)}" for p in files]
    (target / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    size = sum(p.stat().st_size for p in files)
    print(f"[hub] {config}: {len(files)} files, {size / 1e9:.2f} GB -> {target}")


def check(out: pathlib.Path) -> None:
    """Hash every staged file again and compare with SHA256SUMS."""
    bad = 0
    for sums in sorted(out.glob("*/SHA256SUMS")):
        for line in sums.read_text().splitlines():
            digest, name = line.split("  ", 1)
            if sha256(sums.parent / name) != digest:
                print(f"[hub] differs: {sums.parent.name}/{name}")
                bad += 1
        print(f"[hub] {sums.parent.name}: {len(sums.read_text().splitlines())} files checked")
    if bad:
        raise SystemExit(f"[hub] {bad} files differ")


def pct(row: dict) -> str:
    low, high = row["wilson_95"]
    return f"{row['rate']:.1f} % [{low:.1f}, {high:.1f}]"


def model_section(config: str, facts: dict) -> str:
    name, train, gpu = MODELS[config], facts["training"], facts.get("gpu", {})
    ours, official, paired = facts["success"]["ours"], facts["success"].get("official", {}), facts.get("paired", {})
    rows = ["| Suite | This fine-tune | Published checkpoint, same protocol |", "|---|---|---|"]
    for suite in [*SUITES, "all"]:
        label = "All 40 tasks" if suite == "all" else SUITE_NAMES[suite]
        rows.append(f"| {label} | {pct(ours[suite])} | {pct(official[suite]) if suite in official else 'not measured'} |")
    text = [f"### {name} (`{config}/`)", ""]
    text.append(f"We started from the openpi base weights `{BASES[config]}` and trained {TRAIN_STEPS:,} steps with the "
                f"openpi config `{config}`. The run took {train['hours']:.1f} hours on 4 NVIDIA H200 GPUs. The training loss "
                f"fell from {train['loss_first']:.3f} to {train['loss_last_1000_steps']:.4f} (mean of the last 1,000 steps).")
    if config == "pi0_fast_libero":
        text.append("")
        text.append("This run trains without the extra delta transform of the LIBERO actions. The LIBERO actions are "
                    "already changes of the pose, and the transform would subtract the pose a second time "
                    "(openpi issue 1047). Serve these weights with that transform switched off. The normalization "
                    "statistics in `assets/` belong to the weights, so keep them together.")
    text += ["", "Success in the LIBERO simulator, 50 trials for each of the 40 tasks, 95 % Wilson intervals:", "", *rows, ""]
    if paired.get("trials"):
        text.append(f"Both checkpoints saw the same {paired['trials']:,} start states. Only this fine-tune solved "
                    f"{paired['only_ours']} of them, only the published one solved {paired['only_official']} "
                    f"(two-sided sign test, p {'< 0.0001' if paired['sign_test_p'] < 1e-4 else '= ' + format(paired['sign_test_p'], '.4f')}).")
    if config == "pi0_fast_libero":
        text.append("The published `pi0_fast_libero` checkpoint was evaluated with z-score normalization, the way "
                    "openpi trained it. With the quantile default of the current openpi code it fails most trials "
                    "(openpi issue 849).")
    if gpu:
        text.append(f"During training, `nvidia-smi` showed {gpu['memory_peak_mib'] / 1024:.0f} GiB in use on each GPU. "
                    "That is the memory pool JAX reserves in advance (`XLA_PYTHON_CLIENT_MEM_FRACTION=0.92`), "
                    "not the measured need of the model.")
    return "\n".join(text)


def card(out: pathlib.Path) -> None:
    present = [c for c in MODELS if (out / c / "results.json").exists()]
    if not present:
        raise SystemExit("[hub] nothing staged")
    facts = {c: json.loads((out / c / "results.json").read_text()) for c in present}
    table = ["| Folder | Model | Success, all 40 tasks | Size |", "|---|---|---|---|"]
    for c in present:
        size = sum(p.stat().st_size for p in (out / c).rglob("*") if p.is_file())
        table.append(f"| `{c}/` | {MODELS[c]} | {pct(facts[c]['success']['ours']['all'])} | {size / 1e9:.1f} GB |")
    missing = [MODELS[c] for c in MODELS if c not in present]
    later = ""
    if missing:
        later = (f" The {' and '.join(missing)} fine-tunes follow when their evaluations are complete." if len(missing) > 1
                 else f" The {missing[0]} fine-tune follows when its evaluation is complete.")
    head = f"""---
license: gemma
library_name: openpi
pipeline_tag: robotics
tags:
- robotics
- vision-language-action
- libero
- openpi
- pi0
- flow-matching
datasets:
- physical-intelligence/libero
---

# pi0, pi0-FAST and pi0.5 fine-tuned on LIBERO

Physical Intelligence released three vision-language-action models in [openpi](https://github.com/Physical-Intelligence/openpi):
pi0 predicts a chunk of actions with flow matching, pi0-FAST writes the actions as tokens with the FAST tokenizer
and predicts them one after the other, and pi0.5 is an upgraded pi0 with better open-world generalization.
openpi also publishes a LIBERO fine-tune of each one.

We wanted to know whether those numbers hold when you train the models yourself. So we ran the full openpi
fine-tuning recipe for each model on the same LIBERO demonstrations, and evaluated the result and the published
checkpoint with the same 2,000 simulator trials. This repository holds the weights that came out.

{chr(10).join(table)}

The success column gives the rate and its 95 % Wilson interval.{later}

## What is in a folder

| File | Content |
|---|---|
| `params/` | The weights in bfloat16, in the Orbax format that openpi loads. No optimizer state. |
| `assets/` | The normalization statistics of the states and actions. The policy needs them. |
| `results.json` | Training loss, speed, GPU memory, and the success of every suite for both checkpoints. |
| `SHA256SUMS` | The SHA-256 of every file in the folder. |

The trainer saves 32-bit weights, and the openpi policy server casts them to bfloat16 when it loads them.
We stored that bfloat16 copy and read it back without a single differing value, so it is the same policy at half the size.

## Results

{chr(10).join(model_section(c, facts[c]) + chr(10) for c in present)}
## Use the weights

Download one folder and serve it with openpi (commit `{OPENPI_COMMIT[:7]}`):

```bash
hf download anatolicvs/openpi-libero-finetunes --include "pi05_libero/*" --local-dir openpi-libero-finetunes
uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_libero --policy.dir=openpi-libero-finetunes/pi05_libero
```

Then run the LIBERO client of `examples/libero/` in openpi against the server. The openpi server listens on all
network interfaces. Our launcher [`vla/tools/libero_policy_server.py`]({PUBLIC_REPO}/blob/main/vla/tools/libero_policy_server.py)
listens only on the loopback interface, and it can switch off the extra delta transform for `pi0_fast_libero`:

```bash
python vla/tools/libero_policy_server.py --config pi0_fast_libero --dir openpi-libero-finetunes/pi0_fast_libero --extra-delta off
```

## How we trained and evaluated

- Training: `scripts/train.py` of openpi with its default settings for each config, 4 GPUs, the published base weights
  as the start. The Slurm script [`slurms/openpi_finetune.sh`]({PUBLIC_REPO}/blob/main/slurms/openpi_finetune.sh) runs
  statistics, training, both evaluations and the report in one job.
- Evaluation: the protocol of openpi `examples/libero/main.py`. 4 suites, 10 tasks each, 50 fixed start states for each
  task, simulator seed 7, 5 replanning steps. A trial counts as a success only when the task ends inside the step limit.
- The numbers above come from `results.json` in each folder, built by
  [`integrations/openpi/finetune_report.py`]({PUBLIC_REPO}/blob/main/integrations/openpi/finetune_report.py).

## Limits

- All results come from the LIBERO simulator. We ran no real robot.
- One training run for each model. A second seed can land a little higher or lower; the intervals cover only the
  trial-to-trial noise of the evaluation.
- The policy needs the same camera views, state layout and normalization as LIBERO. On another robot it needs a new fine-tune.

## License

These weights are a fine-tune of the openpi base checkpoints, which build on PaliGemma. They are a Model Derivative
of Gemma and are distributed under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms). A copy is in
`LICENSE_GEMMA.txt`, and `NOTICE` carries the required notice. Your use must follow the Gemma Prohibited Use Policy.
The openpi code is Apache-2.0. The LIBERO demonstrations come from Liu et al., 2023 (LIBERO, arXiv 2306.03310);
the LeRobot copy `physical-intelligence/libero` carries the Apache-2.0 tag.
"""
    (out / "README.md").write_text(head)
    shutil.copy2(REPO / "third_party" / "openpi" / "LICENSE_GEMMA.txt", out / "LICENSE_GEMMA.txt")
    (out / "NOTICE").write_text("Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms\n\n"
                                "The weights in this repository are a fine-tune of the openpi base checkpoints of Physical "
                                "Intelligence (https://github.com/Physical-Intelligence/openpi) on the LIBERO demonstrations.\n")
    print(f"[hub] card for {', '.join(present)} -> {out / 'README.md'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["stage", "card", "check"])
    ap.add_argument("--config", choices=sorted(MODELS))
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(os.environ.get("OPENPI_ROOT", os.path.expandvars("$IMV_DATA/openpi"))))
    ap.add_argument("--exp", default="full")
    args = ap.parse_args()
    if args.command == "stage":
        if not args.config:
            ap.error("stage needs --config")
        stage(args.config, args.out, args.root, args.exp)
    elif args.command == "card":
        card(args.out)
    else:
        check(args.out)


if __name__ == "__main__":
    main()
