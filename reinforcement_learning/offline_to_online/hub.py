"""The model folder of this lesson for the Hugging Face Hub: 112 policies, safetensors only (ours, Apache-2.0).

  O2O=$IMV_DATA/offline_to_online; PY=$O2O/venv/bin/python
  $PY hub.py export --runs $O2O/runs/main --folder FOLDER      # 14 rows of the README table (Part III) x 8 fresh seeds
  $PY hub.py check  --runs $O2O/runs/main --folder FOLDER      # weights and actions equal to the training runs
  sbatch slurms/ogbench_policy_eval.sh                # FOLDER/ogbench_policy.py evaluate, 4 CPU types
  $PY hub.py record --folder FOLDER --evaluations E1.json E2.json   # -> FOLDER/evaluation.json, results/hub_evaluation.json
  $PY hub.py card   --folder FOLDER                            # README.md and SHA256SUMS from the results files

The loader and the export functions are the files ogbench_policy.py and ogbench_export.py of the lesson
../offline_actor_critic. The export writes no optimizer state and uploads nothing.
export --code-ref REF hashes the code files at the git commit REF (it must hold the lesson files of COMMIT).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "offline_actor_critic"))
sys.path.insert(0, str(HERE / "src"))  # the packages agents, configs, infrastructure of this lesson
sys.path.insert(0, str(HERE))
import ogbench_export as ox  # noqa: E402

FRESH_SEEDS = [2, 3, 4, 5, 6, 7, 8, 9]
# Row name on the Hub -> configuration name of the stage s3_compare (README, Part III, seven methods on fresh seeds).
ROWS = {
    "cube-double/sacbc": "cube-double_sacbc_a30",
    "cube-double/fql-offline-data": "cube-double_offline_a300_k100000",
    "cube-double/fql-wsrl": "cube-double_wsrl_a300_w20000",
    "cube-double/ifql": "cube-double_ifql_e0.95",
    "cube-double/dsrl": "cube-double_dsrl_n0.8",
    "cube-double/qsm": "cube-double_qsm_i30_a100",
    "cube-double/qcfql": "cube-double_yours_utd2",
    "antsoccer/fql": "antsoccer_fql_a30",
    "antsoccer/fql-offline-data": "antsoccer_offline_a10_k1000000",
    "antsoccer/fql-wsrl": "antsoccer_wsrl_a10_w20000",
    "antsoccer/ifql": "antsoccer_ifql_e0.85",
    "antsoccer/dsrl": "antsoccer_dsrl_n1.0",
    "antsoccer/qsm": "antsoccer_qsm_i10_a10",
    "antsoccer/qcfql": "antsoccer_yours_c10",
}
DATASETS = {"cube-double-play-v0.npz": "a73d1a33d029cedb8bc170ef94791ec585fa2d9450096f4f2a02b8cfbcf608c9",
            "antsoccer-arena-navigate-v0.npz": "8bff51c5cd6f3134c422a2dc29da3826877792b7342752a35ce27d8acf588893"}
METHODS = ("sacbc", "fql", "ifql", "dsrl", "qsm", "qcfql")
CODE = ["experiments.py", "src/scripts/train_offline_online.py", *[f"src/agents/{a}_agent.py" for a in METHODS],
        *[f"src/configs/{a}_config.py" for a in METHODS], "src/networks/rl_networks.py",
        *[f"src/infrastructure/{f}.py" for f in ("replay_buffer", "chunk_buffer", "cuda_graph", "pytorch_util")]]


def run_dir(runs, row: str, seed: int) -> Path:
    """The finished run of one row and seed. Its folder name ends with the options of the run."""
    found = [d for d in (Path(runs) / "s3_compare").glob(f"{ROWS[row]}_sd{seed}_*") if (d / "done.json").exists()]
    if len(found) != 1:
        raise FileNotFoundError(f"{len(found)} finished runs of {ROWS[row]} with seed {seed}, expected 1")
    return found[0]


def commands(runs) -> dict:
    """{(configuration name, seed): training command}, from the plan of stage wave3 (experiments.py)."""
    import experiments as e

    return {(s["exp_name"], s["seed"]): "python src/scripts/train_offline_online.py " + " ".join(e.to_argv(s, e.FULL))
            for s in e.stage_wave3(str(runs)) if s["run_group"] == "s3_compare"}


def export(runs, folder, code_ref=None) -> None:
    cmd, policies = commands(runs), []
    for row, name in ROWS.items():
        for seed in FRESH_SEEDS:
            policies.append(ox.write_policy(run_dir(runs, row, seed), folder, f"{row}/seed_{seed}", row,
                                            cmd[(name, seed)], seed, {"configuration": name}))
    ox.write_manifest(folder, policies, HERE, CODE, DATASETS, code_ref)
    print(f"[hub] {len(policies)} policies, {sum(p['bytes'] for p in policies) / 1e6:.1f} MB -> {folder}")


HUB_ID = "anatolicvs/ogbench-offline-to-online"
METHOD = {"sacbc": "SAC+BC (arXiv 2106.06860)", "fql": "FQL (arXiv 2502.02538)",
          "fql-offline-data": "FQL with offline data in each online batch",
          "fql-wsrl": "FQL with WSRL (arXiv 2412.07762)", "ifql": "IFQL (arXiv 2502.02538)",
          "dsrl": "DSRL (arXiv 2506.15799)", "qsm": "QSM (arXiv 2312.11752)",
          "qcfql": "QCFQL, the own method of the lesson"}


def lesson_table() -> dict:
    """{row: (final mean, half width of the 95 % interval)} of the README table, Part III (results/results.json)."""
    res = json.loads((HERE / "results" / "results.json").read_text())["s3_compare"]
    return {row: (res[n.split("_", 1)[0]][n.split("_", 1)[1]]["final_mean"],
                  res[n.split("_", 1)[0]][n.split("_", 1)[1]]["final_ci95"]) for row, n in ROWS.items()}


def card(folder) -> None:
    """README.md of the model folder. Each number comes from a results file of the lesson or from the manifest."""
    folder = Path(folder)
    meta = ox.manifest(folder)
    ev = json.loads((HERE / "results" / "hub_evaluation.json").read_text())
    rep = json.loads((HERE / "results" / "repeat_runs.json").read_text())
    rows, cpu, lesson = ev["evaluation"]["rows"], ev["cpu_types"], lesson_table()
    size = sum(p["bytes"] for p in meta["policies"]) / 1e6
    table, inside = [], True
    for row, name in ROWS.items():
        e, (mean, half) = rows[row], lesson[row]
        inside &= abs(e["success"] - mean) <= half + 1e-9
        task, method = row.split("/")
        table.append(f"| `{task}` | {METHOD[method]} | `{name.split('_', 1)[1]}` | {e['successes']} of {e['episodes']} | "
                     f"{ox.pct(e['success'])} | {ox.interval(e['ci95_seeds'])} | {ox.pct(mean)} ± {ox.pct(half)} |")
    exact = [v for v in rep["pairs"].values() if v["mode"] == "exact" and v["against"] == "second run of this job"]
    exact_ok = bool(exact) and all(v["weights_equal"] and v["curve_equal"] for v in exact)
    stored = {k: v for k, v in rep["pairs"].items() if v["against"] == "published run" and v["mode"] == "default"}
    row_of = {n: r for r, n in ROWS.items()}
    retrain = [(row_of[re.sub(r"_sd\d+.*$", "", k)], v["final_success"]) for k, v in stored.items()]
    retrain_text = (f"New runs of seed 2 ended at {', '.join(f'{ox.pct(f[0])} % (`{r}`)' for r, f in retrain)}. "
                    f"The published runs ended at {', '.join(f'{ox.pct(f[1])} %' for r, f in retrain)}.")
    if exact_ok:
        exact_row = (f"| New training with `--deterministic 1` | Exact on one GPU type and one CPU type | {len(exact)} pairs of "
                     f"600,000-step runs gave weights that are equal in each bit ({exact[0]['gpu']}, {exact[0]['cpu']}) |")
    elif exact:
        exact_row = (f"| New training with `--deterministic 1` | Not exact | {sum(v['weights_equal'] for v in exact)} of "
                     f"{len(exact)} pairs of 600,000-step runs gave weights that are equal in each bit "
                     f"({exact[0]['gpu']}, {exact[0]['cpu']}) |")
    else:
        exact_row = "| New training with `--deterministic 1` | Not measured over a complete run | See `results/repeat_runs.json` |"
    text = f"""---
license: apache-2.0
pipeline_tag: reinforcement-learning
tags:
- reinforcement-learning
- offline-to-online
- ogbench
- mujoco
- robotics
- flow-matching
---

# OGBench Offline-to-Online Policies: Eight Methods on Two Tasks

This repository holds {len(meta['policies'])} policies for two OGBench tasks in MuJoCo.
Each policy first learned from a fixed dataset for 500,000 updates.
Then it learned from its own actions in the simulator for 100,000 steps.
The policies are the final networks of Part III of the lesson `reinforcement_learning/offline_to_online` of
[intelligentmachinevision]({ox.REPOSITORY}).

| Item | Value |
|---|---|
| Tasks | `cube-double-play-singletask-task1-v0`: a robot arm moves one of two cubes. `antsoccer-arena-navigate-singletask-task1-v0`: a four-legged robot pushes a ball. |
| Policies | 14 rows (7 methods x 2 tasks) x 8 training seeds (2 to 9) |
| Own method | QCFQL. It runs flow Q-learning (arXiv 2502.02538) on chunks of 5 actions (arXiv 2507.07969) and picks the best of 16 samples. Each online batch holds offline data too (arXiv 2302.02948). |
| Files | `policies/<task>/<method>/seed_<k>/`: `model.safetensors` (only the networks that act) and `config.json` |
| Size | {size:.1f} MB of weights |
| Loader | `ogbench_policy.py`: needs PyTorch, NumPy, safetensors and OGBench, no other file of the lesson |

## Results

The table shows the success of the files in this repository.
Each policy played {ev['evaluation']['episodes_per_policy']} episodes. The interval is a 95 % bootstrap interval over the 8 training seeds.
The last column is the result of the lesson. It comes from the evaluation at the end of the training, with other start states.

| Task | Method | Configuration | Successes | Success (%) | 95 % interval (%) | Lesson table (%) |
|---|---|---|---:|---:|---|---|
{chr(10).join(table)}

{"Each success rate of this repository lies inside the interval of the lesson table." if inside else
 "Some success rates of this repository lie outside the interval of the lesson table."}
QCFQL plays the best of 16 action chunks by the mean of its critics (2 on `cube-double`, 10 on `antsoccer`).
IFQL plays the best of 32 actions by the smaller value of its two critics. The files of both methods hold the critics.

{ox.evaluate_section(HUB_ID, "antsoccer/qcfql/seed_2")}
## Reproducibility

| Part | Exact or statistical | Evidence |
|---|---|---|
| Weight files | Exact | SHA-256 of each file in `manifest.json` and `SHA256SUMS` |
{ox.evaluation_row(cpu)}
| New training in the default mode | Statistical | Two runs of one seed differ in each of the 108 weight tensors |
{exact_row}
| These weights | Statistical | They come from the default mode. {retrain_text} |

The option `--deterministic 1` of `src/scripts/train_offline_online.py` turns off `torch.compile`.
The CUDA graph of the update stays on.
The online phase learns from MuJoCo states, and these come from the CPU. So an exact repeat needs the same CPU type too.
The file `results/repeat_runs.json` of the lesson holds all pairs.

| Pair | Mode | GPU | Final weights | Success curve | Final success (%) | Seconds |
|---|---|---|---|---|---|---|
{chr(10).join(ox.repeat_rows(rep))}

The runs of one job ran at the same time on the same node. So the seconds compare only inside one job.

## Training

| Item | Value |
|---|---|
| Code | Commit `{meta['code']['commit'][:7]}` of {ox.REPOSITORY}, folder `{meta['code']['folder']}`. `manifest.json` holds the SHA-256 of each code file at this commit. |
| Command | `config.json` of each policy, key `training.command`, from the lesson folder |
| Environment | `training/pyproject.toml` and `training/uv.lock`: CPython 3.11, PyTorch 2.9.1, OGBench 1.2.0, MuJoCo 3.4.0 |
| Data | SHA-256 of the two dataset files in `manifest.json`, key `datasets_sha256` |
| Selection | The configurations came from the training seeds 0 and 1. The seeds 2 to 9 of this repository took no part in the choice. |
| Steps | 500,000 offline updates, then 100,000 online steps, batches of 256 |
| Hardware | One node with 4 NVIDIA H200 NVL GPUs; many runs shared each GPU through CUDA MPS |
| Final state | `config.json` holds the SHA-256 of the complete final state of the run, key `training.final_state_sha256` |

## Limits

- The policies act in simulation only. Nobody tested them on a real robot.
- Each environment has one task, `task1`. Other tasks of OGBench need new training.
- Several methods end near 0 % on `antsoccer`. These rows show a failure of the method, not a useful policy.
- Another version of PyTorch, NumPy or MuJoCo can change single episodes and thus the rates.

{ox.LICENSES}"""
    ox.write_card(folder, text)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["export", "check", "record", "card"])
    p.add_argument("--runs", help="run folder of the training stages (it holds s3_compare/)")
    p.add_argument("--folder", required=True, help="model folder")
    p.add_argument("--code-ref", default=None, help="git commit for the hashes of the code files (export)")
    p.add_argument("--evaluations", nargs="+", help="results of ogbench_policy.py evaluate, one per processor type")
    a = p.parse_args(argv)
    if a.command == "export":
        export(a.runs, a.folder, a.code_ref)
        return 0
    if a.command == "record":
        ox.record(a.folder, HERE, a.evaluations)
        return 0
    if a.command == "check":
        return ox.check(a.folder, lambda e: run_dir(a.runs, e["row"], e["training_seed"]))
    card(a.folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
