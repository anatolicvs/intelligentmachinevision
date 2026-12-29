"""Write the proposed model card of the CompVLA fine-tunes for the Hugging Face Hub (ours).

    python imitation_learning/kaggle/build_model_card.py --staged STAGED/README.md --out STAGED/README.proposed.md

The tool keeps the sections "How It Was Trained" and "Measured Results" of the staged card. It checks the force errors
of that card against integrations/compvla/results/. It writes new metadata, a file table, the tested loading code
(card_snippet.py), the cost on a 16 GB GPU (proof/proof.json), the license notices and the limits.

Sources of the facts:
  Results: integrations/compvla/results/open_loop_full_<Task>.json.
  Cost on a small GPU: imitation_learning/kaggle/proof/proof.json.
  License of the start weights: the card of lerobot/pi0_base on the Hub, field `license: gemma`, read 2026-12-08.
  Duties of a distributor: Gemma Terms of Use, section 3.1, https://ai.google.dev/gemma/terms, read 2026-12-08.
  Data license: README.md of compvla/CompVLA at commit 8393e22, section "License": CC BY 4.0.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS = REPO / "integrations" / "compvla" / "results"
TASKS = ("Dispense", "Erase", "Pivot", "PnP")
DATA_REPO = "anatolicvs/compvla-heldout-lerobot"
NOTEBOOK = "https://www.kaggle.com/code/aytacozkan/compvla-hub-inference"


def heldout(task: str) -> dict:
    return json.loads((RESULTS / f"open_loop_full_{task}.json").read_text())


def front_matter() -> str:
    lines = ["---", "license: gemma", "library_name: lerobot", "pipeline_tag: robotics", "base_model: lerobot/pi0_base",
             "base_model_relation: finetune", "language:", "- en", "inference: false", "tags:", "- robotics",
             "- vision-language-action", "- imitation-learning", "- compliance-control", "- contact-rich-manipulation",
             "- flow-matching", "- compvla", "- pi0", "- lerobot", "- franka", "model-index:"]
    for task in TASKS:
        results = heldout(task)
        row = results["checkpoints"]["100000"]["heldout"]
        lines += [f"- name: compvla-pi0-finetune ({task})", "  results:", "  - task:", "      type: robotics",
                  "      name: Open-loop action prediction", "    dataset:", f"      type: {DATA_REPO}",
                  f"      name: CompVLA held-out episodes ({task})", "    metrics:",
                  "    - type: force_error", f"      value: {row['force']['mean']:.3f}",
                  "      name: Held-out force error (N)", "    - type: linear_velocity_error",
                  f"      value: {1000 * row['linear_velocity']['mean']:.1f}",
                  "      name: Held-out linear velocity error (mm/s)"]
    return "\n".join(lines + ["---"])


def section(text: str, title: str) -> str:
    """One `## title` section of a Markdown text, with its heading."""
    match = re.search(rf"^## {re.escape(title)}\n.*?(?=^## |\Z)", text, flags=re.S | re.M)
    if not match:
        raise SystemExit(f"the staged card has no section '{title}'")
    return match.group(0).rstrip() + "\n"


def check_results(staged: str) -> None:
    """Each force error of the staged card must be the number of the results file."""
    for task in TASKS:
        results = heldout(task)
        last, first = results["checkpoints"]["100000"], results["checkpoints"]["010000"]
        force = last["heldout"]["force"]
        cells = [f"{force['mean']:.3f} N [{force['low']:.3f}, {force['high']:.3f}]",
                 f"{first['heldout']['force']['mean']:.3f} N",
                 f"{results['baselines']['no_contact']['force']['mean']:.3f} N",
                 f"{results['baselines']['mean_action']['force']['mean']:.3f} N",
                 f"{last['train']['force']['mean']:.3f} N"]
        row = f"| {task} | {results['heldout']['episodes']} | " + " | ".join(cells) + " |"
        if row not in staged:
            raise SystemExit(f"the staged card differs from the results file of {task}:\n{row}")


def small_gpu_rows(proof: dict) -> list[str]:
    """One row for each proof run of the mode samples, and one for each held-out run."""
    rows = []
    for run in proof.get("vla_runs", []):
        gpu = f"{run['gpu']}, {run['gpu_memory_gb']:.0f} GB" + (f", limit {run['cap_gb']:.0f} GB" if run.get("cap_gb") else "")
        if run.get("out_of_memory"):
            rows.append(f"| {gpu} | {run['task']} | {run['dtype']} | out of memory | | | | |")
        elif run["mode"] == "samples":
            rows.append(f"| {gpu} | {run['task']} | {run['dtype']} | {run['peak_allocated_gb']:.2f} GB | "
                        f"{run['load_seconds']:.0f} s | {run['chunk_seconds']:.1f} s | "
                        f"{run['difference_to_reference']['mean']:.4f} | {run['difference_to_reference']['max']:.3f} |")
    return rows


def heldout_rows(proof: dict) -> list[str]:
    rows = []
    for run in [*proof.get("vla_runs", []), *proof.get("vla_notebook_runs", {}).values()]:
        if run["mode"] == "heldout" and "comparison" in run:
            gpu = f"{run['gpu']}, {run['gpu_memory_gb']:.0f} GB" + (f", limit {run['cap_gb']:.0f} GB" if run.get("cap_gb") else "")
            force = run["comparison"]["errors"]["force"]
            rows.append(f"| {gpu} | {run['task']} | {run['heldout']['tested_frames']} | {run['test_seconds'] / 60:.1f} min | "
                        f"{run['peak_allocated_gb']:.2f} GB | {force['this_run']:.3f} N | {force['repository']:.3f} N | "
                        f"{100 * run['comparison']['largest_relative_difference']:.2f} % |")
    return rows


def memory_facts(proof: dict) -> dict:
    """The largest GPU memory that PyTorch reserved in the proof runs, as one sentence for each mode."""
    peaks = {"samples": 0.0, "heldout": 0.0}
    for run in proof.get("vla_runs", []):
        if not run.get("out_of_memory") and run.get("dtype") == "bfloat16":
            peaks[run["mode"]] = max(peaks[run["mode"]], run["peak_reserved_gb"])
    if not all(peaks.values()):
        raise SystemExit("the proof file has no bfloat16 run of each mode")
    return {"samples": f"In bfloat16 PyTorch reserved {peaks['samples']:.1f} GB of GPU memory for 8 chunks.",
            "heldout": f"The held-out test with batches of 16 frames reserved {peaks['heldout']:.1f} GB."}


def build(staged: str, proof: dict) -> str:
    check_results(staged)
    snippet = (HERE / "card_snippet.py").read_text().rstrip()
    record = proof.get("vla_samples_record", {})
    reference_gpu = next(iter(record.values()))["gpu"] if record else "our cluster GPU"
    tolerance = next((run["tolerance"] for run in proof.get("vla_runs", []) if isinstance(run.get("tolerance"), dict)), None)
    memory = memory_facts(proof)
    parts = [front_matter(), """
# CompVLA: four fine-tunes of pi0 with a compliance expert

## What It Is

This repository holds four policies of the type `compvla`, one for each task of the CompVLA release.
A CompVLA policy gives a motion and the stiffness of the arm for that motion.
Each policy starts from the weights `lerobot/pi0_base` and learns one task from 100 demonstrations.
We ran the official training code to reproduce the method at its full length.
The method and the demonstrations are the work of Kim et al., 2026.
Paper: "CompVLA: A Variable Compliance Vision-Language-Action Model for Contact-rich Manipulation", arXiv 2609.23614.
Project page: <https://compvla.github.io>.

| Folder | Instruction of the task |
|---|---|
| `Dispense/` | Press the button on the cup dispenser |
| `Erase/` | Erase the writing on the whiteboard using the eraser |
| `Pivot/` | Push and pivot the black box toward the green box to stand it up |
| `PnP/` | Pick the red cube and place it centered on top of the yellow cube |

| File | Content | Who needs it |
|---|---|---|
| `<Task>/model.safetensors` | The weights after 100,000 steps: 4.08 billion numbers, mostly bfloat16, 8.17 GB. | `CompVLAPolicy.from_pretrained` |
| `<Task>/config.json` | The policy configuration: type `compvla`, inputs, outputs, number format. | `CompVLAPolicy.from_pretrained` |
| `<Task>/policy_preprocessor.json` and `policy_preprocessor_step_5_normalizer_processor.safetensors` | The input steps and the statistics of the task. | `make_pre_post_processors` of LeRobot |
| `<Task>/policy_postprocessor.json` and `policy_postprocessor_step_0_unnormalizer_processor.safetensors` | The output steps and the statistics of the task. | `make_pre_post_processors` of LeRobot |
| `<Task>/train_config.json` | The training configuration. | A person who continues the training |
| `<Task>/train_full_<Task>.json` | Loss, step time and GPU load of the training. | The section "How It Was Trained" |
| `<Task>/open_loop_full_<Task>.json` | The held-out test of the 10 checkpoints, with confidence intervals. | The section "Measured Results" |
| `samples/<Task>_heldout_samples.npz` | 8 held-out frames as policy inputs, with the reference action chunks. About 10 MB. | The section "How to Load It" |
| `NOTICE`, `GEMMA_TERMS_OF_USE.md` | The notice and the copy of the terms that the Gemma Terms of Use ask for. | Each person who uses or shares the weights |
""", section(staged, "How It Was Trained"), section(staged, "Measured Results"), f"""## How to Load It

The policy class is in the CompVLA code, not in the `lerobot` release. A plain `PI0Policy` cannot load these weights.

1. Clone the code and select the commit of the training:
   `git clone https://github.com/compvla/CompVLA.git && cd CompVLA && git checkout 8393e22`.
2. Install LeRobot v0.4.3 with PyTorch 2.7.1, as the README of the CompVLA code says.
3. Run the code below from the root of the CompVLA code. It needs one GPU. {memory['samples']}

```python
{snippet}
```

We ran this code on our cluster with the files of this repository in a local folder.

| Fact about the loader | What you do |
|---|---|
| `from_pretrained` takes a local folder. It has no `subfolder` argument. | Download the task folder first, as the code does. |
| The loader prints a message and returns random weights when it cannot read `model.safetensors`. | Keep the `assert` of the code. |
| A new instruction needs the tokenizer `google/paligemma-3b-pt-224`. That repository has an access gate. | Accept the Gemma license on its page. Then build the processors with `make_pre_post_processors(policy.config, pretrained_path=str(folder))`. |
| The samples file holds the token ids of the instruction of the task. | The code above needs no tokenizer and no token. |
| The weights need 16.3 GB in float32. | Keep the number format of `config.json`, bfloat16, on a 16 GB GPU. |

In `config.json` the field `pretrained_path` names `lerobot/pi0_base`.
In `train_config.json` the fields `dataset.root` and `output_dir` hold only a folder name.
Set these two fields to your folders before you continue a training.

## Check Your Download

The check compares your action chunks with the reference chunks of the samples file.
The sampler starts from the stored noise, so the two machines start equal.
The unit of the difference is the standard deviation of each action number.
The reference comes from a {reference_gpu}. Two GPU types do not give equal chunks.
Each type rounds the bfloat16 sums in its own order. The 20 sampler steps enlarge that in some numbers.
Thus the test uses the mean difference.{f" It accepts a mean up to {tolerance['mean']}." if tolerance else ""}
With the weights of another task the mean difference was 0.63, and the test failed.

| GPU | Task | Number format | Peak GPU memory | Load | 8 chunks | Mean difference | Largest difference |
|---|---|---|---|---|---|---|---|
""" + "\n".join(small_gpu_rows(proof)) + f"""

The held-out test of the section "Measured Results", repeated from the files of this repository.
The last row is the Kaggle notebook, run headless on a GPU with 16 GB:

| GPU | Task | Frames | Time | Peak GPU memory | Force error, this run | Force error, results file | Largest relative difference of an error |
|---|---|---:|---|---|---|---|---|
""" + "\n".join(heldout_rows(proof)) + f"""

The held-out episodes are in the data set repository `{DATA_REPO}`.
A Kaggle notebook runs both checks on a free GPU: <{NOTEBOOK}>.

## License and Notices

| Part | License | What it asks of you |
|---|---|---|
| Weights | Gemma Terms of Use, <https://ai.google.dev/gemma/terms> | See the four conditions below. |
| Demonstrations and sample frames | CC BY 4.0 | Name Kim et al., 2026 and the license when you use or share them. |
| Policy code | Apache-2.0, `compvla/CompVLA` | The code is not in this repository. |

The start weights `lerobot/pi0_base` have the license `gemma` and start from `google/paligemma-3b-pt-224`.
PaliGemma is in the model list of the Gemma Terms of Use. Thus these weights are "Model Derivatives" of Gemma.
We modified the weights of `lerobot/pi0_base` by training. Section 3.1 of the terms gives four conditions
for each person who shares the weights or a changed copy:

> 1. You must include the use restrictions referenced in Section 3.2 as an enforceable provision in any agreement
> (e.g., license agreement, terms of use, etc.) governing the use and/or distribution of Gemma or Model Derivatives
> and you must provide notice to subsequent users you Distribute to that Gemma or Model Derivatives are subject to
> the use restrictions in Section 3.2.
> 2. You must provide all third party recipients of Gemma or Model Derivatives a copy of this Agreement.
> 3. You must cause any modified files to carry prominent notices stating that you modified the files.
> 4. All Distributions (other than through a Hosted Service) must be accompanied by a "Notice" text file that
> contains the following notice: "Gemma is provided under and subject to the Gemma Terms of Use found at
> gemma.ai/resources/terms".

Section 3.2 forbids the uses of the Gemma Prohibited Use Policy (`gemma.ai/resources/prohibited_use_policy`)
and each use against applicable law. The file `NOTICE` holds the notice of condition 4.
The file `GEMMA_TERMS_OF_USE.md` is the copy of condition 2.

## Limits

| Limit | Fact |
|---|---|
| License | The start weights have the Gemma license. These weights are a changed copy and keep that license. |
| Attribution | The demonstrations have the CC BY 4.0 license. Name Kim et al., 2026 when you use these weights. |
| Test | The test is open loop: it compares actions with demonstrations. No robot ran a policy. |
| Robot | We have no robot and no compliance controller. Thus no success rate exists. |
| Data | 100 demonstrations for each task. The gap between training error and held-out error shows overfitting. |
| Checkpoint | The folder holds the last checkpoint. The checkpoint after 10,000 steps is as good on held-out episodes. |
| Seeds | One seed for each task. |
| Instruction | Each policy saw one instruction. We did not test other words for the task. |
| Memory | {memory['samples']} {memory['heldout']} In float32 the weights take 16.3 GB and do not fit a 16 GB GPU. |
| Size | The four weight files take 32.7 GB. |
"""]
    return "\n".join(part.strip("\n") + "\n" for part in parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--staged", type=Path, required=True, help="the staged card, README.md")
    parser.add_argument("--out", type=Path, required=True, help="the proposed card, README.proposed.md")
    parser.add_argument("--proof", type=Path, default=HERE / "proof" / "proof.json")
    args = parser.parse_args()
    if args.out.resolve() == args.staged.resolve():
        raise SystemExit("--out must not be the staged card")
    text = build(args.staged.read_text(), json.loads(args.proof.read_text()))
    args.out.write_text(text)
    print(f"[model_card] wrote {args.out.name}: {len(text.splitlines())} lines")


if __name__ == "__main__":
    main()
