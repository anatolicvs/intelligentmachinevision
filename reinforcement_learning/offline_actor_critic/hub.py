"""The model folder of this lesson for the Hugging Face Hub: 36 policies, safetensors only (ours, Apache-2.0).

  OAC_ROOT=$IMV_DATA/offline_actor_critic; PY=$OAC_ROOT/venv/bin/python
  $PY hub.py export --runs $OAC_ROOT/runs/main --folder FOLDER     # 6 rows of the README table x 6 report seeds
  $PY hub.py check  --runs $OAC_ROOT/runs/main --folder FOLDER     # weights and actions equal to the training runs
  tools/submit.sh slurms/ogbench_policy_eval.sh                    # FOLDER/ogbench_policy.py evaluate, 4 CPU types
  $PY hub.py record --folder FOLDER --evaluations E1.json E2.json   # -> FOLDER/evaluation.json, results/hub_evaluation.json
  $PY hub.py card   --folder FOLDER                                # README.md and SHA256SUMS from the results files

The loader ogbench_policy.py goes into the folder. The export writes no optimizer state and uploads nothing.
export --code-ref REF hashes the code files at the git commit REF (it must hold the lesson files of COMMIT).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "src"))
import ogbench_export as ox  # noqa: E402
from experiments import TASKS, run_name  # noqa: E402

REPORT_SEEDS = [10, 11, 12, 13, 14, 15]
TASK_NAMES = {"cube": "cube-single", "antsoccer": "antsoccer"}
AGENTS = ["fql", "sacbc", "iql"]
DATASETS = {"cube-single-play-v0.npz": "80f3b6fd27f4f9d9e9eb6f0d07d6951559012f45b1e15ea4046ef8ecd8d3684e",
            "antsoccer-arena-navigate-v0.npz": "8bff51c5cd6f3134c422a2dc29da3826877792b7342752a35ce27d8acf588893"}
CODE = ["experiments.py", "src/scripts/run.py", *[f"src/agents/{a}_agent.py" for a in ("sacbc", "iql", "fql")],
        *[f"src/configs/{a}_config.py" for a in ("sacbc", "iql", "fql")], "src/networks/rl_networks.py",
        "src/infrastructure/replay_buffer.py", "src/infrastructure/pytorch_util.py"]


def command(algo: str, env_name: str, seed: int, alpha: float) -> str:
    return (f"python src/scripts/run.py --run_group=sweep --base_config={algo} --env_name={env_name} --seed={seed} "
            f"--alpha={alpha} --training_steps=1000000 --eval_interval=100000 --log_interval=10000 "
            "--num_eval_trajectories=50")


def selected() -> list[dict]:
    """The rows of the README table: for each task and agent the selected alpha, with the report seeds."""
    final = json.loads((HERE / "results" / "summary.json").read_text())["final"]
    return [{"row": f"{TASK_NAMES[t]}/{a}", "algo": a, "env_name": TASKS[t], "alpha": final[f"{a}/{t}"]["alpha"],
             "table": final[f"{a}/{t}"]} for t in ("cube", "antsoccer") for a in AGENTS]


def run_dir(runs, r: dict, seed: int) -> Path:
    return Path(runs) / "exp" / "sweep" / run_name(seed, r["algo"], r["env_name"], r["alpha"])


def export(runs, folder, code_ref=None) -> None:
    policies = []
    for r in selected():
        for seed in REPORT_SEEDS:
            policies.append(ox.write_policy(run_dir(runs, r, seed), folder, f"{r['row']}/seed_{seed}", r["row"],
                                            command(r["algo"], r["env_name"], seed, r["alpha"]), seed, {}))
    ox.write_manifest(folder, policies, HERE, CODE, DATASETS, code_ref)
    print(f"[hub] {len(policies)} policies, {sum(p['bytes'] for p in policies) / 1e6:.1f} MB -> {folder}")


HUB_ID = "anatolicvs/ogbench-offline-actor-critic"
METHOD = {"fql": "FQL", "sacbc": "SAC+BC", "iql": "IQL"}


def card(folder) -> None:
    """README.md of the model folder. Each number comes from a results file of the lesson or from the manifest."""
    folder = Path(folder)
    meta = ox.manifest(folder)
    ev = json.loads((HERE / "results" / "hub_evaluation.json").read_text())
    rep = json.loads((HERE / "results" / "repeat_runs.json").read_text())
    rows, cpu = ev["evaluation"]["rows"], ev["cpu_types"]
    size = sum(p["bytes"] for p in meta["policies"]) / 1e6
    table = []
    for r in selected():
        e, t = rows[r["row"]], r["table"]
        task, algo = r["row"].split("/")
        table.append(f"| `{task}` | {METHOD[algo]} | {r['alpha']:g} | {e['successes']} of {e['episodes']} | "
                     f"{ox.pct(e['success'])} | {ox.interval(e['ci95_seeds'])} | {ox.pct(t['success'])} {ox.interval(t['ci95'])} |")
    inside = all(r["table"]["ci95"][0] <= rows[r["row"]]["success"] <= r["table"]["ci95"][1] for r in selected())
    ant = {a: rows[f"antsoccer/{a}"]["ci95_seeds"] for a in AGENTS}
    fql_best = all(ant["fql"][0] > ant[a][1] for a in ("sacbc", "iql"))
    stored = {k: v for k, v in rep["pairs"].items() if v["against"] == "published run"}
    retrain = [(f"{METHOD[k.split('_')[0]]} on `{TASK_NAMES[k.split('_')[1]]}`", v["final_success"])
               for k, v in stored.items() if v["mode"] == "exact"]
    retrain_text = (f"A new exact run of seed 10 ended at {', '.join(f'{ox.pct(f[0])} % ({n})' for n, f in retrain)}. "
                    f"The published runs ended at {', '.join(f'{ox.pct(f[1])} %' for n, f in retrain)}.")
    exact = [v for v in rep["pairs"].values() if v["mode"] == "exact" and v["against"] == "second run of this job"]
    text = f"""---
license: apache-2.0
pipeline_tag: reinforcement-learning
tags:
- reinforcement-learning
- offline-reinforcement-learning
- ogbench
- mujoco
- robotics
---

# OGBench Offline Actor-Critic Policies: FQL, IQL and SAC+BC

This repository holds {len(meta['policies'])} policies for two OGBench tasks in MuJoCo.
Each policy learned from a fixed dataset only. It never acted in the simulator during the training.
The policies are the final networks of the lesson `reinforcement_learning/offline_actor_critic` of
[intelligentmachinevision]({ox.REPOSITORY}).

| Item | Value |
|---|---|
| Tasks | `cube-single-play-singletask-task1-v0`: a robot arm moves a cube. `antsoccer-arena-navigate-singletask-task1-v0`: a four-legged robot pushes a ball. |
| Methods | SAC+BC (arXiv 2106.06860), IQL (arXiv 2110.06169), FQL (arXiv 2502.02538) |
| Policies | 3 methods x 2 tasks x 6 training seeds (10 to 15) |
| Files | `policies/<task>/<method>/seed_<k>/`: `model.safetensors` (only the networks that act) and `config.json` |
| Size | {size:.1f} MB of weights |
| Loader | `ogbench_policy.py`: needs PyTorch, NumPy, safetensors and OGBench, no other file of the lesson |
| Data of the training | The OGBench datasets `cube-single-play-v0` and `antsoccer-arena-navigate-v0`, 1,000,000 transitions each |

## Results

The table shows the success of the files in this repository.
Each policy played {ev['evaluation']['episodes_per_policy']} episodes. The interval is a 95 % bootstrap interval over the 6 training seeds.
The last column is the result of the lesson. It comes from the evaluation at the end of the training, with other start states.

| Task | Method | Weight alpha | Successes | Success (%) | 95 % interval (%) | Lesson table (%) |
|---|---|---:|---:|---:|---|---|
{chr(10).join(table)}

{"Each success rate of this repository lies inside the interval of the lesson table." if inside else
   "Some success rates of this repository lie outside the interval of the lesson table."}
{"On `antsoccer`, the interval of FQL lies above the intervals of the two other methods." if fql_best else ""}

{ox.evaluate_section(HUB_ID, "antsoccer/fql/seed_10")}
## Reproducibility

| Part | Exact or statistical | Evidence |
|---|---|---|
| Weight files | Exact | SHA-256 of each file in `manifest.json` and `SHA256SUMS` |
{ox.evaluation_row(cpu)}
| New training in the default mode | Statistical | Two runs of one seed differ in each weight |
| New training with `--deterministic` | Exact on one GPU type | {len(exact)} pairs of 1,000,000-step FQL runs gave weights that are equal in each bit ({exact[0]['gpu'] if exact else 'n/a'}) |
| These weights | Statistical | They come from the default mode. {retrain_text} |

The option `--deterministic` of `src/scripts/run.py` turns off `torch.compile` and gives each evaluation its own seed.
Without the second part, the evaluation draws random numbers from the generators of the training.
An episode of another length then changes the later training.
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
| Environment | `training/pyproject.toml` and `training/uv.lock`: CPython 3.12, PyTorch 2.9.1 with CUDA 12.8, OGBench 1.2.0, MuJoCo 3.4.0 |
| Data | SHA-256 of the two dataset files in `manifest.json`, key `datasets_sha256` |
| Selection | The weight alpha came from the training seeds 0 and 1. The seeds 10 to 15 of this repository took no part in the choice. |
| Steps | 1,000,000 updates with batches of 256 transitions |
| Hardware | One node with 4 NVIDIA H200 NVL GPUs; 44 runs shared each GPU through CUDA MPS |
| Final state | `config.json` holds the SHA-256 of the complete final state of the run, key `training.final_state_sha256` |

## Limits

- The policies act in simulation only. Nobody tested them on a real robot.
- Each environment has one task, `task1`. Other tasks of OGBench need new training.
- Six training seeds give wide intervals on `antsoccer`.
- Another version of PyTorch, NumPy or MuJoCo can change single episodes and thus the rates.

{ox.LICENSES}"""
    ox.write_card(folder, text)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["export", "check", "record", "card"])
    p.add_argument("--runs", help="folder of the sweep (it holds exp/sweep/)")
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
        rows = {r["row"]: r for r in selected()}
        return ox.check(a.folder, lambda e: run_dir(a.runs, rows[e["row"]], e["training_seed"]))
    card(a.folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
