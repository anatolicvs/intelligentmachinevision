"""Writes trained OGBench agents as a model folder for the Hugging Face Hub (ours, Apache-2.0).

hub.py of offline_actor_critic and hub.py of offline_to_online use these functions. A policy folder holds only the
networks that the policy needs to act, without critics that it does not ask, target networks and optimizer states.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))  # at the end: the caller has its own experiments.py
from ogbench_policy import Policy, file_sha256, load_policy, manifest, state_digest  # noqa: E402

FORMAT = "ogbench-policy/1"
REPOSITORY = "https://github.com/anatolicvs/intelligentmachinevision"
COMMIT = "36a8c986aa4f4aa1f4ebd1b53c7a3229191c4510"  # the first public commit with the training code of both lessons
# The networks that each acting rule needs (prefixes of the names in agent.pt).
KEEP = {"sacbc": ("actor.",), "iql": ("actor.",), "fql": ("onestep_actor.",), "qcfql": ("onestep_actor.", "critic."),
        "ifql": ("actor_flow.", "critic."), "dsrl": ("noise_actor.", "target_bc_flow_actor."),
        "qsm": ("actor.", "betas", "alphas", "alpha_hats")}


def read_curve(run_dir) -> list[list[float]]:
    """[[training step, success rate], ...] of eval.csv."""
    with open(Path(run_dir) / "eval.csv") as f:
        return [[int(float(r["step"])), float(r["eval/success_rate"])] for r in csv.DictReader(f)]


def write_policy(run_dir, folder, name: str, row: str, command: str, seed: int, extra: dict) -> dict:
    """One run folder (agent.pt, flags.json, eval.csv) -> folder/policies/<name>/. Returns the manifest entry."""
    from safetensors.torch import save_file

    run_dir, out = Path(run_dir), Path(folder) / "policies" / name
    out.mkdir(parents=True, exist_ok=True)
    flags = json.loads((run_dir / "flags.json").read_text())
    state = torch.load(run_dir / "agent.pt", map_location="cpu", weights_only=True)
    kept = {k: v.contiguous() for k, v in state.items() if k.startswith(KEEP[flags["agent"]])}
    obs_dim, action_dim = dims(flags["agent"], kept, flags["agent_kwargs"])
    save_file(kept, str(out / "model.safetensors"), metadata={"format": "pt"})
    curve = read_curve(run_dir)
    config = {"format": FORMAT, "name": name, "agent": flags["agent"], "env_name": flags["env_name"],
              "observation_dim": obs_dim, "action_dim": action_dim, "agent_kwargs": flags["agent_kwargs"],
              "training": {"seed": seed, "command": command,
                           "flags": {k: v for k, v in flags.items() if k not in ("agent_kwargs", "agent", "env_name",
                                                                                 "log_name", "exp_name")},
                           "success_curve": curve, "final_state_sha256": state_digest(state), **extra},
              "weights_sha256": file_sha256(out / "model.safetensors")}
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    return {"name": name, "row": row, "file": f"policies/{name}/model.safetensors", "sha256": config["weights_sha256"],
            "bytes": (out / "model.safetensors").stat().st_size, "training_seed": seed,
            "success_in_training": curve[-1][1], "final_state_sha256": config["training"]["final_state_sha256"]}


def dims(agent: str, kept: dict, kwargs: dict) -> tuple[int, int]:
    """Observation size and action size from the first and the last layer of the acting network."""
    prefix = {"sacbc": "actor", "iql": "actor", "fql": "onestep_actor", "qcfql": "onestep_actor", "ifql": "actor_flow",
              "dsrl": "target_bc_flow_actor", "qsm": "actor"}[agent] + ".net."
    ids = sorted({int(k[len(prefix):].split(".")[0]) for k in kept if k.startswith(prefix)})
    size_in, size_out = kept[f"{prefix}{ids[0]}.weight"].shape[1], kept[f"{prefix}{ids[-1]}.weight"].shape[0]
    if agent == "sacbc":
        return size_in, size_out // 2  # mean and standard deviation
    if agent == "iql":
        return size_in, size_out
    return size_in - size_out - 1, size_out // (kwargs.get("chunk_length", 1) if agent == "qcfql" else 1)


def code_hashes(lesson: Path, files: list[str], ref: str | None = None) -> dict:
    """SHA-256 of each code file. With `ref`: the file at that git commit, else the file of the working tree."""
    if not ref:
        return {f: file_sha256(lesson / f) for f in files}
    top = Path(subprocess.run(["git", "-C", str(lesson), "rev-parse", "--show-toplevel"], capture_output=True,
                              text=True, check=True).stdout.strip())
    rel = lesson.resolve().relative_to(top.resolve()).as_posix()
    show = lambda f: subprocess.run(["git", "-C", str(top), "show", f"{ref}:{rel}/{f}"], capture_output=True,
                                    check=True).stdout
    return {f: hashlib.sha256(show(f)).hexdigest() for f in files}


def write_manifest(folder, policies: list[dict], lesson: Path, code_files: list[str], datasets: dict,
                   code_ref: str | None = None) -> None:
    """manifest.json, the loader, the lock file and the licenses. `code_ref`: a git commit with the same lesson files
    as COMMIT, for the hashes of the code files."""
    folder = Path(folder)
    (folder / "training").mkdir(exist_ok=True)
    for f in ("pyproject.toml", "uv.lock"):
        shutil.copyfile(lesson / f, folder / "training" / f)
    shutil.copyfile(HERE / "ogbench_policy.py", folder / "ogbench_policy.py")
    shutil.copyfile(HERE.parents[1] / "LICENSE", folder / "LICENSE")
    shutil.copyfile(HERE / "src" / "LICENSE", folder / "LICENSE-starter-code-MIT")
    meta = {"format": FORMAT, "code": {"repository": REPOSITORY, "commit": COMMIT,
                                       "folder": f"reinforcement_learning/{lesson.name}",
                                       "files_sha256": code_hashes(lesson, code_files, code_ref)},
            "datasets_sha256": datasets, "policies": policies}
    (folder / "manifest.json").write_text(json.dumps(meta, indent=1) + "\n")


def training_agent(run_dir, observation_dim: int, action_dim: int):
    """The agent class of the training with agent.pt of one run, on the CPU. The caller puts the `src` folder of its
    lesson on sys.path: both lessons name their packages agents, configs and infrastructure."""
    from agents import agents
    from configs import configs
    from infrastructure import pytorch_util as ptu

    ptu.device = torch.device("cpu")
    torch._dynamo.config.disable = True
    flags = json.loads((Path(run_dir) / "flags.json").read_text())
    sizes = {k: flags[k] for k in ("hidden_size", "num_layers", "chunk_length", "num_critics") if k in flags}
    kwargs = dict(configs[flags["agent"]](flags["env_name"], **sizes)["agent_kwargs"], **flags["agent_kwargs"])
    agent = agents[flags["agent"]]((observation_dim,), action_dim, **kwargs)
    agent.load_state_dict(torch.load(Path(run_dir) / "agent.pt", map_location="cpu", weights_only=True))
    return agent


def check(folder, run_dir_of) -> int:
    """check_policy for each policy of the folder. run_dir_of(entry) gives the training run. Returns the exit code."""
    bad = 0
    for e in manifest(folder)["policies"]:
        cfg = json.loads((Path(folder) / e["file"]).with_name("config.json").read_text())
        run = run_dir_of(e)
        r = check_policy(folder, e, run, training_agent(run, cfg["observation_dim"], cfg["action_dim"]))
        ok = r["weights_equal"] and r["final_state_equal"] and r["largest_action_difference"] == 0.0
        bad += not ok
        print(f"[hub] {e['name']:45s} {'equal' if ok else r}")
    print(f"[hub] {len(manifest(folder)['policies'])} policies, {bad} differ from their training run")
    return 1 if bad else 0


def check_policy(folder, entry: dict, run_dir, agent, rows: int = 64) -> dict:
    """The released file against the training run: equal weights, and equal actions on random observations.
    `agent` is the agent class of the training with agent.pt loaded, on the CPU."""
    from safetensors.torch import load_file

    state = torch.load(Path(run_dir) / "agent.pt", map_location="cpu", weights_only=True)
    released = load_file(str(Path(folder) / entry["file"]))
    weights = all(torch.equal(v, state[k]) for k, v in released.items())
    policy: Policy = load_policy(folder, entry["name"])
    worst = 0.0
    rng = np.random.default_rng(0)
    for i in range(rows):
        obs = rng.normal(size=policy.config["observation_dim"]).astype(np.float32)
        policy.reset()
        if hasattr(agent, "reset"):
            agent.reset()
        torch.manual_seed(i)
        a = policy.act(obs)
        torch.manual_seed(i)
        b = agent.get_action(obs)
        worst = max(worst, float(np.abs(a - b).max()))
    return {"weights_equal": weights, "largest_action_difference": worst,
            "final_state_equal": state_digest(state) == entry["final_state_sha256"]}


def rows_of(folder) -> dict:
    """{row: [manifest entries]} in the order of the manifest."""
    out = {}
    for p in manifest(folder)["policies"]:
        out.setdefault(p["row"], []).append(p)
    return out


def write_checksums(folder) -> int:
    """SHA256SUMS over each file of the folder (check: sha256sum -c SHA256SUMS). Returns the size in bytes."""
    folder = Path(folder)
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (folder / "SHA256SUMS").write_text("".join(f"{file_sha256(p)}  {p.relative_to(folder)}\n" for p in files))
    return sum(p.stat().st_size for p in files)


# Evaluation and model card ----------------------------------------------------------------------------------------
def evaluation_summary(evaluations: dict) -> dict:
    """{processor name: result of ogbench_policy.evaluate}, the first one is the reference. The result holds the
    reference without the step counts, and how many episodes end equally on all processors (same steps, same
    outcome)."""
    ref = next(iter(evaluations.values()))
    equal = sum(all(e["policies"][k]["steps"][i] == p["steps"][i] and e["policies"][k]["outcomes"][i] == p["outcomes"][i]
                    for e in evaluations.values())
                for k, p in ref["policies"].items() for i in range(p["episodes"]))
    keep = ("successes", "episodes", "success", "mean_steps", "outcomes")
    return {"evaluation": {**{k: ref[k] for k in ("episodes_per_policy", "first_seed", "seeds_per_policy", "versions")},
                           "rows": ref["rows"],
                           "policies": {k: {x: p[x] for x in keep} for k, p in ref["policies"].items()}},
            "cpu_types": {"types": list(evaluations), "episodes": sum(p["episodes"] for p in ref["policies"].values()),
                          "equal_episodes": equal,
                          "policies_with_a_difference": [k for k, p in ref["policies"].items() if any(
                              e["policies"][k]["steps"] != p["steps"] or e["policies"][k]["outcomes"] != p["outcomes"]
                              for e in evaluations.values())]}}


def record(folder, lesson: Path, files: list[str]) -> dict:
    """Evaluation files of several processors (each with node.txt beside it, first line: the processor) ->
    FOLDER/evaluation.json (the first, complete) and LESSON/results/hub_evaluation.json (the summary)."""
    evaluations = {Path(f).with_name("node.txt").read_text().splitlines()[0]: json.loads(Path(f).read_text())
                   for f in files}
    shutil.copyfile(files[0], Path(folder) / "evaluation.json")
    summary = evaluation_summary(evaluations)
    (lesson / "results" / "hub_evaluation.json").write_text(json.dumps(summary, indent=1) + "\n")
    c = summary["cpu_types"]
    print(f"[hub] {c['equal_episodes']} of {c['episodes']} episodes equal on {len(c['types'])} processor types")
    return summary


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def interval(v) -> str:
    return f"[{pct(v[0])}, {pct(v[1])}]"


def repeat_rows(repeats: dict) -> list[str]:
    """Table rows of results/repeat_runs.json: one row for each pair of two new runs."""
    out = []
    for name, r in repeats["pairs"].items():
        if r["against"] != "second run of this job":
            continue
        equal = "equal in each bit" if r["weights_equal"] else f"{r['equal_tensors']} of {r['tensors']} tensors equal"
        sec = r["seconds"] if all(r["seconds"] or [None]) else None
        out.append(f"| `{name}` | {r['mode']} | {r['gpu']} | {equal} | {'equal' if r['curve_equal'] else 'different'} "
                   f"| {pct(r['final_success'][0])}, {pct(r['final_success'][1])} "
                   f"| {f'{sec[0]:,}, {sec[1]:,}' if sec else 'n/a'} |")
    return out


def write_card(folder, text: str) -> None:
    """README.md, then SHA256SUMS over all files (README.md included)."""
    (Path(folder) / "README.md").write_text(text)
    size = write_checksums(folder)
    print(f"[hub] README.md and SHA256SUMS written, {size / 1e6:.1f} MB in the folder")


LICENSES = """## Licenses

| Part | License |
|---|---|
| Weights, loader and model card | Apache-2.0 (`LICENSE`) |
| Training code | Our work starts from the Berkeley CS 185/285 starter code, MIT (`LICENSE-starter-code-MIT`) |
| OGBench | MIT (Park et al. 2024, arXiv 2410.20092). The datasets are not in this repository. |
"""


def evaluation_row(cpu: dict) -> str:
    """The row of the reproducibility table for the evaluation, from cpu_types of results/hub_evaluation.json."""
    n, k = len(cpu["types"]), cpu["equal_episodes"]
    kind = "Exact" if k == cpu["episodes"] else "Exact for most episodes"
    diff = cpu.get("policies_with_a_difference", [])
    note = f" The others belong to {', '.join(f'`{d}`' for d in diff)}." if diff else ""
    return (f"| Evaluation | {kind} on the {n} tested x86 processor types, with the package versions of "
            f"`evaluation.json` | {k:,} of {cpu['episodes']:,} episodes had equal lengths and outcomes on all {n} "
            f"types.{note} |")


def evaluate_section(hub_id: str, example: str) -> str:
    local = hub_id.split("/")[1]
    return f"""## Evaluate

```bash
pip install "ogbench==1.2.0" "mujoco==3.4.0" "dm-control==1.0.34" "gymnasium==1.2.3" torch safetensors huggingface_hub
hf download {hub_id} --local-dir {local}
cd {local}
python ogbench_policy.py verify --source .
python ogbench_policy.py evaluate --source . --episodes 50 --out evaluation_new.json
```

`verify` compares the SHA-256 of each weight file with `manifest.json`.
`evaluate` plays the episodes on all processor cores and prints the table above.
Episode `i` of the policy with training seed `k` has the seed `100000 + 1000 k + i`.
This seed fixes the start state and the noise of the policy.
One policy in your own loop:

```python
import ogbench
from ogbench_policy import load_policy

policy = load_policy(".", "{example}")
env = ogbench.make_env_and_datasets(policy.config["env_name"], env_only=True)
observation, _ = env.reset(seed=0)
policy.reset(seed=0)
observation, reward, terminated, truncated, info = env.step(policy.act(observation))
```
"""
