"""The model folder of this lesson for the Hugging Face Hub: one PPO and one GRPO policy (ours, Apache-2.0).

  LAR_ROOT=$IMV_DATA/llm_agent_rl; PY=$LAR_ROOT/venv/bin/python; R=$LAR_ROOT/runs
  $PY hub.py export --run $R/exact_a100 $R/exact_a100_s10 --folder FOLDER   # weights/ of the first run, no pickle
  $PY hub.py check  --run $R/exact_a100 $R/exact_a100_s10 --folder FOLDER   # SHA-256 against the training log
  $PY hub.py evaluate --folder FOLDER --base BASE_MODEL_FOLDER    # base, ppo, grpo on both task sets
  $PY hub.py card   --folder FOLDER                               # README.md and SHA256SUMS

The export copies the seed-0 policies. The rule was fixed before the training: seed 0, not the best seed. runs.json
lists the hash and the success of all seeds. The generation_config.json of each policy gets greedy decoding, as in
the evaluation: the saved file holds the sampling defaults of the base model, and transformers 4.50 and later apply
them to each call. A later run folder fills in a seed whose run failed in an earlier one.
evaluate writes FOLDER/evaluation.json and results/hub_evaluation.json. The script uploads nothing.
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
METHODS = ("ppo", "grpo")
SEED = 0
BASE = {"repository": "Qwen/Qwen2.5-0.5B-Instruct", "revision": "7ae557604adf67be50417f59c2c2f167def9a775"}
CODE = ["agent_rl.py", "grid_task.py", "../openrlhf/reference.py"]


def file_sha256(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run_rows(runs) -> dict:
    """{method: {seed: final success, success curve, hash of the final float32 policy, job}} of the run folders. A
    seed without weights.json failed; a later folder can hold its new run."""
    out = {m: {} for m in METHODS}
    for run in map(Path, runs):
        job = json.loads(sorted(run.glob("run_info_*.json"))[-1].read_text())
        for m in METHODS:
            for d in sorted((run / m).glob("seed*"), key=lambda p: int(p.name[4:])):
                if not (d / "weights.json").is_file() or d.name[4:] in out[m]:
                    continue
                evals = [r for r in map(json.loads, open(d / "log.jsonl")) if r["kind"] == "eval"]
                w = json.loads((d / "weights.json").read_text())
                out[m][d.name[4:]] = {"final_success": evals[-1]["success"],
                                      "curve": [[e["update"], e["success"]] for e in evals],
                                      "policy_sha256_float32": w["digests"][-1]["policy_sha256"],
                                      "critic_sha256_float32": w["critic_sha256"], "job": job["job"], "gpu": job["gpu"],
                                      **({"saved": w["saved"]} if "saved" in w else {})}
    for m in METHODS:
        out[m] = dict(sorted(out[m].items(), key=lambda kv: int(kv[0])))
    return out


def command(config: dict) -> str:
    """The training command of one run. MODEL is the folder of the base model, OUT the run folder."""
    skip = {"model", "out", "deterministic", "save_weights", "tag", "memory_fraction"}
    opts = " ".join(f"--{k.replace('_', '-')} {v}" for k, v in config.items() if k not in skip)
    return f"python agent_rl.py {opts} --deterministic --model MODEL --out OUT --save-weights OUT/policy"


def export(runs, folder) -> None:
    run, folder = Path(runs[0]), Path(folder)
    rows, info = run_rows(runs), json.loads(sorted(run.glob("run_info_*.json"))[-1].read_text())
    policies = {}
    for m in METHODS:
        shutil.copytree(run / "weights" / f"{m}_seed{SEED}", folder / m, dirs_exist_ok=True)
        gen = json.loads((folder / m / "generation_config.json").read_text())
        gen = {k: gen[k] for k in ("bos_token_id", "eos_token_id", "pad_token_id", "transformers_version") if k in gen}
        (folder / m / "generation_config.json").write_text(json.dumps({**gen, "do_sample": False}, indent=2) + "\n")
        cfg = json.loads((run / m / f"seed{SEED}" / "config.json").read_text())
        r = rows[m][str(SEED)]
        policies[m] = {"training_seed": SEED, "command": command(cfg), "dtype": "bfloat16",
                       "model_safetensors_sha256": file_sha256(folder / m / "model.safetensors"),
                       "policy_sha256_float32": r["policy_sha256_float32"], "success_in_training_float32": r["final_success"],
                       "success_after_rounding": r["saved"]["eval"]["success"],
                       "training_outcomes_fixed": "".join(map(str, r["saved"]["eval"]["successes"]))}
    for f in ("grid_task.py", "grid_agent.py"):
        shutil.copyfile(HERE / f, folder / f)
    (folder / "training").mkdir(exist_ok=True)
    for f in ("pyproject.toml", "uv.lock"):
        shutil.copyfile(HERE / "env" / f, folder / "training" / f)
    shutil.copyfile(HERE.parents[1] / "LICENSE", folder / "LICENSE")
    meta = {"base_model": BASE, "gpu": info["gpu"], "runs_per_gpu": info["runs_per_gpu"], "train_args": info["train_args"],
            "code": {"repository": "https://github.com/anatolicvs/intelligentmachinevision",
                     "folder": "reinforcement_learning/llm_agent_rl",
                     "files_sha256": {f: file_sha256(HERE / f) for f in CODE}}, "policies": policies}
    (folder / "manifest.json").write_text(json.dumps(meta, indent=1) + "\n")
    (folder / "runs.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"[hub] {sum(p.stat().st_size for p in folder.rglob('*') if p.is_file()) / 1e9:.2f} GB -> {folder}")


def check(runs, folder) -> int:
    """The weight files are the ones that the training logged, and no pickle is in the folder."""
    meta, rows, bad = json.loads((Path(folder) / "manifest.json").read_text()), run_rows(runs), 0
    for m, p in meta["policies"].items():
        logged = rows[m][str(p["training_seed"])]["saved"]["model_safetensors_sha256"]
        ok = file_sha256(Path(folder) / m / "model.safetensors") == logged == p["model_safetensors_sha256"]
        bad += not ok
        print(f"[hub] {m}: {'equal to the file of the training run' if ok else 'DIFFERS'}")
    pickles = [p.name for p in Path(folder).rglob("*") if p.suffix in (".pt", ".bin", ".pkl", ".pth")]
    print(f"[hub] pickle files: {pickles or 'none'}")
    return 1 if bad or pickles else 0


def evaluate(folder, base=None, device=None, dtype=None, out_file=None) -> dict:
    """The base model (if given) and both policies of the folder on both task sets. Without out_file: writes
    FOLDER/evaluation.json and results/hub_evaluation.json (the reference)."""
    import grid_agent

    folder, out = Path(folder), {}
    meta = json.loads((folder / "manifest.json").read_text())
    paths = {**({"base": Path(base)} if base else {}), **{m: grid_agent.fetch(str(folder), m) for m in METHODS}}
    for name, path in paths.items():
        model, tok = grid_agent.load(path, device, getattr(torch_module(), dtype) if dtype else None)
        out[name] = {w: grid_agent.evaluate(model, tok, w) for w in ("fixed", "all")}
        print(f"[hub] {name}: " + ", ".join(f"{w} {r['successes']} of {r['episodes']}" for w, r in out[name].items())
              + f" ({out[name]['all']['dtype']} on {out[name]['all']['device']})")
        if name in meta["policies"]:  # the same 200 fixed starts at the end of the training
            logged = meta["policies"][name]["training_outcomes_fixed"]
            same = sum(a == b for a, b in zip(out[name]["fixed"]["outcomes"], logged))
            out[name]["fixed"]["same_outcome_as_training"] = same
            print(f"[hub] {name}: {same} of {len(logged)} fixed episodes end as in the training log")
    if out_file:
        Path(out_file).write_text(json.dumps(out, indent=1) + "\n")
        return out
    (folder / "evaluation.json").write_text(json.dumps(out, indent=1) + "\n")
    summary = {"policies": {m: {"model_safetensors_sha256": meta["policies"][m]["model_safetensors_sha256"],
                                "evaluation": out[m]} for m in METHODS}, **({"base": out["base"]} if base else {})}
    (HERE / "results" / "hub_evaluation.json").write_text(json.dumps(summary, indent=1) + "\n")
    return out


def torch_module():
    import torch

    return torch


def compare_runs(a, b) -> dict:
    """Two runs of one method and seed (folders with log.jsonl and weights.json), row by row and hash by hash."""
    rows = [[json.loads(x) for x in open(Path(d) / "log.jsonl")] for d in (a, b)]
    keys = ("pg_loss", "kl", "grad_norm", "train_success", "success", "invalid", "vf_loss")
    equal = [all(x.get(k) == y.get(k) for k in keys) for x, y in zip(*rows)]
    first = next((f"{x['kind']} {x['update']}" for x, e in zip(rows[0], equal) if not e), None)
    w = [json.loads((Path(d) / "weights.json").read_text()) for d in (a, b)]
    info = [json.loads(sorted(Path(d).parents[1].glob("run_info_*.json"))[-1].read_text()) for d in (a, b)]
    saved = [x.get("saved", {}).get("model_safetensors_sha256") for x in w]
    return {"gpu": [i["gpu"] for i in info], "jobs": [i["job"] for i in info],
            "mode": ["exact" if "--deterministic" in i["train_args"] else "default" for i in info],
            "log_rows": [len(r) for r in rows], "equal_rows": sum(equal), "first_difference": first,
            "policy_digests_equal": sum(x == y for x, y in zip(w[0]["digests"], w[1]["digests"])),
            "policy_digests": len(w[0]["digests"]), "critic_equal": w[0]["critic_sha256"] == w[1]["critic_sha256"],
            "saved_file_equal": None if None in saved else saved[0] == saved[1],
            "final_success": [r[-1]["success"] for r in rows],
            "update_seconds_mean": [round(sum(x["update_s"] for x in r if x["kind"] == "train") /
                                          sum(x["kind"] == "train" for x in r), 2) for r in rows]}


def repeats(pairs, out) -> None:
    report = {"source": "hub.py repeat: two runs of one seed, compared row by row (log.jsonl) and by SHA-256",
              "pairs": {name: compare_runs(a, b) for name, a, b in pairs}}
    for name, r in report["pairs"].items():
        print(f"[hub] {name}: {r['mode']}, {r['equal_rows']} of {r['log_rows'][0]} rows equal, "
              f"first difference {r['first_difference']}, saved file equal {r['saved_file_equal']}")
    Path(out).write_text(json.dumps(report, indent=1) + "\n")


def seed_interval(values, n_boot=10_000) -> list[float]:
    import numpy as np

    v, rng = np.asarray(values, float), np.random.default_rng(0)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


HUB_ID = "anatolicvs/qwen2.5-0.5b-grid-agent-rl"
NAMES = {"base": "Base model", "ppo": "PPO", "grpo": "GRPO"}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return [max(0.0, c - h), min(1.0, c + h)]


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def card(folder) -> None:
    """README.md and SHA256SUMS of the model folder, from the results files of the lesson and the folder."""
    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_text())
    runs = json.loads((folder / "runs.json").read_text())
    ev = json.loads((HERE / "results" / "hub_evaluation.json").read_text())
    lesson = json.loads((HERE / "results" / "summary.json").read_text())["methods"]
    rep = json.loads((HERE / "results" / "repeat_runs.json").read_text())["pairs"]
    evals = {"base": ev["base"], **{m: ev["policies"][m]["evaluation"] for m in METHODS}}
    rows = []
    for name, e in evals.items():
        f, a = e["fixed"], e["all"]
        rows.append(f"| {NAMES[name]} | {a['successes']} of {a['episodes']} | {pct(a['success'])} | "
                    f"{f['successes']} of {f['episodes']} | {pct(f['success'])} | "
                    f"[{pct(wilson(f['successes'], f['episodes'])[0])}, {pct(wilson(f['successes'], f['episodes'])[1])}] | "
                    f"{a['mean_turns']:.2f} | {a['invalid']} |")
    seeds, new_ci = [], {}
    for m in METHODS:
        finals = [r["final_success"] for r in runs[m].values()]
        lo, hi = new_ci[m] = seed_interval(finals)
        le = lesson[m]["final"]
        seeds.append(f"| {NAMES[m]} | {len(finals)} | {pct(sum(finals) / len(finals))} [{pct(lo)}, {pct(hi)}] | "
                     f"{len(lesson[m]['seeds'])} | {pct(le['mean'])} [{pct(le['ci95'][0])}, {pct(le['ci95'][1])}] |")
    overlap = {"new runs": new_ci, "lesson README": {m: lesson[m]["final"]["ci95"] for m in METHODS}}
    overlap = [k for k, ci in overlap.items() if ci["ppo"][0] <= ci["grpo"][1] and ci["grpo"][0] <= ci["ppo"][1]]
    overlap_text = (f"The intervals of PPO and GRPO overlap in {' and in '.join('the ' + k for k in overlap)}."
                    if overlap else "The intervals of PPO and GRPO do not overlap.")
    same = {m: evals[m]["fixed"].get("same_outcome_as_training") for m in METHODS}
    f32_file = HERE / "results" / "hub_evaluation_float32.json"
    f32_text = ""
    if f32_file.is_file():
        f32 = json.loads(f32_file.read_text())
        flips = {m: sum(a != b for w in ("fixed", "all") for a, b in zip(f32[m][w]["outcomes"], evals[m][w]["outcomes"]))
                 for m in METHODS}
        f32_text = ("A GPU without bfloat16 units, such as the T4, runs the models in float32. "
                    f"In float32 on the same GPU, PPO solved {f32['ppo']['all']['successes']} and GRPO "
                    f"{f32['grpo']['all']['successes']} of the 520 tasks.\nOf the 720 episodes of each model, {flips['ppo']} "
                    f"(PPO) and {flips['grpo']} (GRPO) ended otherwise than in bfloat16.")
    device = evals["ppo"]["all"]["device"]
    exact = [v for k, v in rep.items() if all(x == "exact" for x in v["mode"])]
    default = [v for k, v in rep.items() if all(x == "default" for x in v["mode"])]
    cost = [v for k, v in rep.items() if v["mode"] == ["exact", "default"]]
    exact_rows = sum(v["equal_rows"] for v in exact), sum(v["log_rows"][0] for v in exact)
    exact_files = [v["saved_file_equal"] for v in exact if v["saved_file_equal"] is not None]
    exact_hashes = all(v["policy_digests_equal"] == v["policy_digests"] for v in exact)
    default_gpus = sorted({g for v in default for g in v["gpu"]})
    gpus = sorted({g for v in exact for g in v["gpu"]})
    slow = [round(100 * (v["update_seconds_mean"][0] / v["update_seconds_mean"][1] - 1)) for v in cost]
    text = f"""---
license: apache-2.0
base_model: {BASE['repository']}
library_name: transformers
pipeline_tag: text-generation
tags:
- reinforcement-learning
- ppo
- grpo
- agents
- multi-turn
---

# Qwen2.5-0.5B Grid Agent: PPO and GRPO

Two fine-tuned versions of [`{BASE['repository']}`](https://huggingface.co/{BASE['repository']}) that walk a robot
across a 5 x 5 grid, one word per turn. The only reward is 1 when the robot reaches the goal.
The folder `ppo` holds the model that PPO trained with a learned critic. The folder `grpo` holds the model that GRPO
trained with a group baseline and no critic. Both come from the lesson `reinforcement_learning/llm_agent_rl` of
[intelligentmachinevision]({meta['code']['repository']}).

| Item | Value |
|---|---|
| Base model | `{BASE['repository']}`, revision `{BASE['revision'][:7]}`, Apache-2.0 |
| Task | `grid_task.py`: a 5 x 5 grid, start and goal at least 2 steps apart, budget of the shortest path plus 2 steps |
| Training | 100 updates of 256 episodes (25,600 episodes), training seed 0 for both methods. The seed was fixed before the training. |
| Files | `ppo/` and `grpo/`: `model.safetensors` (bfloat16), the tokenizer and `generation_config.json` (greedy decoding); `grid_agent.py` and `grid_task.py` to play |
| Size | {sum((folder / m / 'model.safetensors').stat().st_size for m in METHODS) / 1e9:.2f} GB of weights |

## Results

The table shows the models of this repository. Each one answers greedily, so an evaluation has no random part.
"All tasks" are the 520 pairs of cells at a distance of 2 or more: the rate is exact, not an estimate.
"Fixed tasks" are the 200 pairs of the training log, with a 95 % Wilson interval.

| Model | All tasks | Success (%) | Fixed tasks | Success (%) | 95 % interval (%) | Mean turns | Invalid replies |
|---|---:|---:|---:|---:|---|---:|---:|
{chr(10).join(rows)}

The evaluation ran in {evals['ppo']['all']['dtype']} on one {device}.
On the fixed tasks, {same['ppo']} (PPO) and {same['grpo']} (GRPO) of 200 episodes ended as in the training log of the A100 GPU.
{f32_text}

One seed for each method cannot rank the methods. The lesson trained 12 seeds of each method.
The last column is the result in the lesson README. The middle column comes from the new runs with `--deterministic`, which produced these two models.

| Method | Seeds | Final success on the fixed tasks, new runs (%) | Seeds | Lesson README (%) |
|---|---:|---|---:|---|
{chr(10).join(seeds)}

The brackets hold 95 % bootstrap intervals over the seeds. {overlap_text}

## Use

```bash
pip install torch transformers safetensors huggingface_hub
hf download {HUB_ID} --local-dir grid-agent
cd grid-agent
python grid_agent.py play --source . --policy grpo --start 0 0 --goal 3 2
python grid_agent.py evaluate --source . --policy ppo --starts all --out ppo_all.json
```

`grid_agent.py` builds the chat prompt of the training, lets the model answer with at most 8 new tokens and steps the
grid. It uses bfloat16 on a GPU with bfloat16 units and float32 elsewhere.
On an A100 in bfloat16 with the versions of `training/uv.lock`, the last command reports {evals['ppo']['all']['successes']} of 520 episodes.
The models also work with the plain `transformers` API; the prompt format is in `grid_task.py`.

## Reproducibility

| Part | Exact or statistical | Evidence |
|---|---|---|
| Weight files | Exact | SHA-256 in `manifest.json` and `SHA256SUMS`. `runs.json` lists the SHA-256 of all {sum(len(v) for v in runs.values())} trained policies. |
| New training with `--deterministic` | Exact on A100 GPUs | {len(exact)} pairs of runs: {exact_rows[0]} of {exact_rows[1]} log rows equal{', the same policy hash at each evaluation' if exact_hashes else ''}{f' and, in {sum(exact_files)} of {len(exact_files)} pairs with a saved policy, the same weight file' if exact_files else ''}. The two runs of each pair ran on {' and on '.join(gpus)}. |
| New training in the default mode | Statistical | {len(default)} pairs of runs ({' and '.join(default_gpus)}) separate at update {default[0]['first_difference'].split()[-1] if default else 'n/a'}. The final success of one pair: {', '.join(pct(x) for x in default[0]['final_success']) if default else 'n/a'} % (PPO). |
| Cost of `--deterministic` | Measured | {', '.join(f'{x} %' for x in slow)} more time for each update (PPO, GRPO): two jobs on A100 80GB PCIe GPUs, two runs on each GPU |
| Evaluation | Exact for one GPU type, number format and set of package versions | Greedy decoding. Another GPU, float32 in place of bfloat16 or other versions can flip a close decision between two words. |

The option `--deterministic` of `agent_rl.py` makes PyTorch use deterministic kernels only, and it fixes the
workspace of cuBLAS. The file `results/repeat_runs.json` of the lesson holds the pairs.

## Training

| Item | Value |
|---|---|
| Code | Folder `{meta['code']['folder']}` of {meta['code']['repository']}. `manifest.json` lists the SHA-256 of each code file of the training. |
| Command | `manifest.json`, key `policies.<method>.command`. MODEL is the folder of the base model. |
| Environment | `training/pyproject.toml` and `training/uv.lock`: CPython 3.12, PyTorch 2.9.1, transformers 4.57.3 |
| Hardware | {meta['gpu']}, {meta['runs_per_gpu']} runs on each GPU |
| Settings | AdamW, policy learning rate 2e-6, PPO clip 0.2, KL weight 0.01, groups of 8 episodes, temperature 1 during training |
| Number format | float32 weights and bfloat16 forward passes during training; the files hold the final policy in bfloat16 |

## Limits

- The task is a text game on a 5 x 5 grid. Nobody tested the models on a real robot or on other tasks.
- The models saw only this prompt format. Other wording can break them.
- One training seed for each method. The 12-seed results above describe the spread.

## Licenses

| Part | License |
|---|---|
| Weights, code and model card | Apache-2.0 (`LICENSE`) |
| Base model `{BASE['repository']}` | Apache-2.0 |
| Methods | PPO (arXiv 1707.06347), GAE (arXiv 1506.02438), GRPO (arXiv 2402.03300) |
"""
    (folder / "README.md").write_text(text)
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (folder / "SHA256SUMS").write_text("".join(f"{file_sha256(p)}  {p.relative_to(folder)}\n" for p in files))
    print(f"[hub] README.md and SHA256SUMS, {sum(p.stat().st_size for p in files) / 1e9:.2f} GB in the folder")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["export", "check", "evaluate", "repeat", "card"])
    p.add_argument("--pair", nargs=3, action="append", metavar=("NAME", "RUN_A", "RUN_B"),
                   help="repeat: two seed folders (METHOD/seedK) of two jobs")
    p.add_argument("--run", nargs="+", help="run folders of slurms/llm_agent_rl.sh; the first holds weights/")
    p.add_argument("--folder", required=True, help="model folder")
    p.add_argument("--base", default=None, help="folder of the base model, for evaluate")
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default=None, help="bfloat16 or float32. Default: bfloat16 on a GPU, else float32")
    p.add_argument("--out", default=None, help="evaluate: write only this file (a second machine or number format)")
    a = p.parse_args(argv)
    if a.command == "export":
        export(a.run, a.folder)
    elif a.command == "check":
        return check(a.run, a.folder)
    elif a.command == "evaluate":
        evaluate(a.folder, a.base, a.device, a.dtype, a.out)
    elif a.command == "repeat":
        repeats(a.pair, a.folder)
    else:
        card(a.folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
