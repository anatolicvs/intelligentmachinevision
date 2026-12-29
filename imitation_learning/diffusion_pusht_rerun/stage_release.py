"""Stage our last checkpoint as a Hugging Face model folder, with a model card (ours). Nothing is uploaded.

    python stage_release.py copy --run RUN --stage DIR      # the three files of the checkpoint, their SHA-256
    python stage_release.py card --run RUN --stage DIR      # README.md: the model card from results/summary.json

`copy` writes DIR/config.json, DIR/config.yaml, DIR/model.safetensors and results/checkpoint.json (sizes and SHA-256,
no path). It also writes the internal list STAGE_PARENT/_manifests/<name>.tsv with the source of each file.
`card` reads results/summary.json, results/checkpoint.json, card_snippet.py and, when it exists, RUN/card_snippet.json:
the GPU name and the aggregated result that card_snippet.py printed. The card follows the conventions of
imitation_learning/kaggle/build_model_card.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pins  # noqa: E402

RESULTS = HERE / "results"
FILES = ("config.json", "config.yaml", "model.safetensors")
KAGGLE = "https://www.kaggle.com/code/aytacozkan/diffusion-pusht-rerun-hub-eval"
LESSON_URL = ("https://github.com/anatolicvs/intelligentmachinevision/tree/main/"
              "imitation_learning/diffusion_pusht_rerun")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def copy(run: Path, stage: Path, results: Path = RESULTS) -> dict:
    source = (run / "train" / "checkpoints" / "last" / "pretrained_model").resolve()
    stage.mkdir(parents=True, exist_ok=True)
    table, manifest = {}, []
    for name in FILES:
        shutil.copy2(source / name, stage / name)
        table[name] = {"bytes": (stage / name).stat().st_size, "sha256": sha256_file(stage / name)}
        if table[name]["sha256"] != sha256_file(source / name):
            raise SystemExit(f"[stage] copy of {name} differs from its source")
        manifest.append(f"{name}\t{table[name]['bytes']}\t{source / name}")
    step = int(source.parent.name)
    record = {"repo_id": pins.HF_REPO_ID, "step": step, "files": table}
    results.mkdir(parents=True, exist_ok=True)
    (results / "checkpoint.json").write_text(json.dumps(record, indent=1) + "\n")
    manifests = stage.parent / "_manifests"
    manifests.mkdir(exist_ok=True)
    (manifests / f"{stage.name}.tsv").write_text("\n".join(manifest) + "\n")
    print(f"[stage] {stage}: " + ", ".join(f"{k} {v['bytes']} B" for k, v in table.items()))
    return record


def pct(block: dict) -> str:
    return f"{block['pc_success']:.1f} % [{block['wilson95_low']:.1f}, {block['wilson95_high']:.1f}]"


def reward(block: dict) -> str:
    amr = block["avg_max_reward"]
    return f"{amr['mean']:.3f} [{amr['low']:.3f}, {amr['high']:.3f}]"


def front_matter(summary: dict) -> str:
    ours = summary["final_eval"]["ours"]
    data = summary["inputs"]["dataset"]
    lines = ["---", "license: apache-2.0", "library_name: lerobot", "pipeline_tag: robotics",
             "datasets:", f"- {data['repo']}", "tags:", "- robotics", "- imitation-learning", "- diffusion-policy",
             "- pusht", "- lerobot", "- rerun", "model-index:", "- name: diffusion-pusht-rerun-20k", "  results:",
             "  - task:", "      type: robotics", "      name: PushT, closed loop in gym-pusht", "    dataset:",
             f"      type: {data['repo']}", f"      name: PushT (seeds {ours['seeds'][0]} to {ours['seeds'][1]})",
             "    metrics:", "    - type: pc_success", f"      value: {ours['pc_success']:.1f}",
             f"      name: Success rate in percent, {ours['n']} episodes",
             "    - type: avg_max_reward", f"      value: {ours['avg_max_reward']['mean']:.4f}",
             "      name: Mean of the maximum reward of an episode", "---"]
    return "\n".join(lines)


def card(run: Path, stage: Path, results: Path = RESULTS) -> str:
    summary = json.loads((results / "summary.json").read_text())
    record = json.loads((results / "checkpoint.json").read_text())
    snippet = (HERE / "card_snippet.py").read_text().rstrip()
    ran = json.loads((run / "card_snippet.json").read_text()) if (run / "card_snippet.json").exists() else None
    final, ups = summary["final_eval"], summary["upstream_reference"]
    ours, ref, pub = final["ours"], final["reference"], ups["published"]
    pair = final["ours_vs_reference"]
    data, refpin = summary["inputs"]["dataset"], summary["inputs"]["reference"]
    env = summary["environment"]["versions"]
    stages = summary["stages"]
    train_min = stages["train"]["seconds"] / 60
    files = "\n".join(f"| `{name}` | {row['bytes']:,} | `{row['sha256']}` |" for name, row in record["files"].items())
    snippet_line = ""
    if ran:
        snippet_line = (f"\nOn one {ran['gpu']}, this code printed a success rate of {ran['pc_success']:.1f} % for the "
                        f"10 seeds.\nThe mean maximum reward was {ran['avg_max_reward']:.3f}.\n")
    rep = summary["repeat"]
    repeat_steps = pins.REPEAT_STEPS[summary["mode"]]
    same = "were bit-identical to the first run" if rep.get("bit_identical") else "differed from the first run"
    evals = summary["eval_during_training"]
    eval_text = f"{len(evals)} evaluations of {evals[0]['n']} episodes" if evals else "no evaluation"
    text = f"""{front_matter(summary)}

# Diffusion policy for PushT, 20,000 steps, trained with the Rerun fork of LeRobot

## What It Is

This repository holds one diffusion policy for the PushT task of `gym-pusht`.
The policy sees a 96 x 96 image and the position of the round agent. It gives the next 8 target positions.
A diffusion policy makes an action sequence from noise in 100 steps of denoising.
We trained it with the command of the README of `rerun-io/lerobot`, branch `alexander/train_viz`.
That fork of LeRobot logs the training curves and the evaluation videos to Rerun.

| Item | Value |
|---|---|
| Code of the training | `rerun-io/lerobot` at commit `{pins.FORK_COMMIT}` (2024-07-12), Apache-2.0 |
| Data | `{data['repo']}` at commit `{data['revision']}` (branch `{data['branch']}`): 206 episodes, 25,650 frames |
| Steps | {record['step']:,} with batch size 64, seed {pins.SEED} |
| Parameters | {summary['train']['learnable_parameters']:,} |
| Lesson | <{LESSON_URL}> |

| File | Bytes | SHA-256 |
|---|---:|---|
{files}

`config.yaml` is the full Hydra configuration of the run. `config.json` holds the policy settings.
The loader of the fork needs both files.

## How It Was Trained

| Item | Value |
|---|---|
| Command | `python lerobot/scripts/train.py` with `{' '.join(summary['train']['overrides'])}` |
| Changes to the command | `seed=100000` written out (the default of `diffusion.yaml`). `WANDB_MODE=offline`. |
| Determinism | Deterministic PyTorch kernels; cuDNN benchmark mode off. A second run of {repeat_steps} steps repeated the start. Its logged loss, gradient norm and learning rate of steps {rep['first_step']} to {rep['last_step']} {same}. |
| Rerun | The fork calls `rr.init("lerobot", spawn=True)`. Our wrapper writes the recording to a file instead. |
| Environment | Python {env['python']}, PyTorch {env['torch']}, rerun-sdk {env['rerun_sdk']}, diffusers {env['diffusers']}, datasets {env['datasets']} |
| Machine | One {summary['gpu'].split(',')[0]}; the training took {train_min:.0f} min with {eval_text} |
| Final loss | {summary['train']['last_loss']:.4f} at step {summary['train']['last_step']:,} (mean of the last 20 logged values: {summary['train']['mean_loss_last_20_logged']:.4f}) |

## Measured Results

We evaluated this policy and the reference policy `{refpin['repo']}` (commit `{refpin['revision'][:7]}`, branch
`{refpin['branch']}`, 200,000 steps) with `lerobot/scripts/eval.py` of the fork.
Both ran on the same {ours['n']} seeds, {ours['seeds'][0]} to {ours['seeds'][1]}, the protocol of the reference card.
The reward of a step is the covered part of the target divided by 0.95, at most 1.
An episode succeeds when the T block covers more than 95 % of the target.
The brackets give the 95 % interval: Wilson for the success rate, normal for the mean.

| Policy | Episodes | Success rate | Mean maximum reward |
|---|---:|---|---|
| This policy, 20,000 steps | {ours['n']} | {pct(ours)} | {reward(ours)} |
| `{refpin['repo']}`, our evaluation | {ref['n']} | {pct(ref)} | {reward(ref)} |
| `{refpin['repo']}`, its `eval_info.json` | {pub['n']} | {pct(pub)} | {reward(pub)} |

On the same seeds, {pair['both']} episodes succeed with both policies and {pair['neither']} with none.
{pair['only_first']} succeed only with this policy, {pair['only_second']} only with the reference.
The exact McNemar test gives p = {pair['mcnemar_exact_p']:.2g}.

## How to Load It

The policy needs the LeRobot code of mid-2024. `config.yaml` is a Hydra configuration of that code.

1. Make a Python 3.10 environment with the package versions of `env/requirements.lock.txt` of the lesson.
2. Download the code at the commit of the training:
   `https://github.com/rerun-io/lerobot/archive/{pins.FORK_COMMIT}.tar.gz`.
3. Put the folder that holds its package `lerobot` on `PYTHONPATH`.
4. Run the code below. It needs one GPU.

```python
{snippet}
```
{snippet_line}
A Kaggle notebook runs 50 episodes, writes a video and a Rerun recording: <{KAGGLE}>.

## License and Notices

| Part | License | Source |
|---|---|---|
| Weights | Apache-2.0 | Our training run |
| Training and evaluation code | Apache-2.0 | `rerun-io/lerobot` and `huggingface/lerobot` |
| Data `{data['repo']}` | MIT | The card on the main branch of the data set. The card at the pinned commit has no license field. |

## Limits

| Limit | Fact |
|---|---|
| Length | 20,000 steps, one tenth of the reference. The reference card reports 200,000 steps. |
| Seeds | One training seed. Another seed gives another success rate. |
| Simulation | PushT of `gym-pusht` 0.1.5 only. No real robot ran this policy. |
| Code | The configuration needs the LeRobot code of mid-2024. Later LeRobot releases use another configuration format. |
"""
    (stage / "README.md").write_text(text)
    print(f"[stage] wrote {stage / 'README.md'}: {len(text.splitlines())} lines")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=("copy", "card"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.action == "copy":
        copy(args.run, args.stage, args.results)
    else:
        card(args.run, args.stage, args.results)


if __name__ == "__main__":
    main()
