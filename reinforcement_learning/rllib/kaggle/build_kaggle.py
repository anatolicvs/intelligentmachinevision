"""Builds the Kaggle notebook of the RLlib lesson from the files of the repository (ours).

    python reinforcement_learning/rllib/kaggle/build_kaggle.py                 # writes rllib_appo_so101.ipynb
    python reinforcement_learning/rllib/kaggle/build_kaggle.py --check         # exit 1: the notebook is old
    python reinforcement_learning/rllib/kaggle/build_kaggle.py --stage DIR     # DIR/<slug>/ with kernel-metadata.json
    python reinforcement_learning/rllib/kaggle/build_kaggle.py --markdown F.md # the text cells, for the linters

The notebook carries the lesson code in `%%writefile` cells, so it needs no clone of this repository. It has three
parts: an APPO run of RLlib on the CPU (InvertedPendulum-v5), V-trace by hand against RLlib's function, and the
deploy-protocol evaluation of the SO-101 policy (ONNX) from the Hugging Face Hub or from a local folder.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
NOTEBOOK = HERE / "rllib_appo_so101.ipynb"
RESULTS = HERE.parent / "results" / "so101_summary.json"
SOURCE_FOLDER = "lesson_src"
KAGGLE_USER = "aytacozkan"
HUB_OWNER = "anatolicvs"   # placeholder repository ids until the owner uploads the model
TITLE_TEXT = "RLlib APPO: V-trace by hand and an SO-101 policy in MuJoCo"
SLUG = re.sub(r"[^a-z0-9]+", "-", TITLE_TEXT.lower()).strip("-")

PACKAGES = ("vla/nemotron_vla/__init__.py", "reinforcement_learning/rllib/__init__.py")
FILES = (
    "vla/nemotron_vla/pins.py",
    "vla/nemotron_vla/data.py",
    "vla/nemotron_vla/wire.py",
    "vla/nemotron_vla/so101_sim.py",
    "tools/playground_compat.py",
    "tools/sim2sim_eval.py",
    "reinforcement_learning/rllib/algos.py",
    "reinforcement_learning/rllib/probe_learner.py",
    "reinforcement_learning/rllib/vtrace.py",
    "reinforcement_learning/rllib/so101_env.py",
    "reinforcement_learning/rllib/policy.py",
    "reinforcement_learning/rllib/so101_eval.py",
    "reinforcement_learning/rllib/train.py",
    "reinforcement_learning/rllib/gym_eval.py",
    "reinforcement_learning/rllib/env/pins.txt",
)


def pin(name: str, path: str = "vla/nemotron_vla/pins.py") -> str:
    match = re.search(rf'^{name} = "([^"]+)"', (REPO / path).read_text(), flags=re.M)
    assert match, f"{name} not in {path}"
    return match.group(1)


def submodule_commit(path: str) -> str:
    import subprocess
    out = subprocess.run(["git", "-C", str(REPO), "ls-tree", "HEAD", path], capture_output=True, text=True, check=True)
    return out.stdout.split()[2]


def expected() -> dict:
    """The cluster numbers of the staged policy, from results/so101_summary.json."""
    if not RESULTS.is_file():
        return {}
    s = json.loads(RESULTS.read_text())
    ev = s.get("evaluation", {})
    out = {"algo": (s.get("export") or {}).get("algo")}
    for key, name in (("onnx", "onnx"), ("expert", "expert_rsl_rl")):
        if name in ev:
            out[key] = ev[name]["summary"]
    out["onnx_episodes"] = ev.get("onnx", {}).get("episodes", [])
    return out


TITLE = """
# __TITLE__

This notebook runs three parts of the RLlib lesson of the `intelligentmachinevision` repository
(`reinforcement_learning/rllib/README.md`):

1. **APPO on the CPU.** RLlib 2.61.0 trains APPO on `InvertedPendulum-v5` with 2 env runners for a few minutes.
   Our learner class logs the V-trace importance weights and the policy lag of each batch.
2. **V-trace by hand.** NumPy code of Eq. 1 and of Remark 1 of the IMPALA paper (Espeholt et al. 2018,
   arXiv 1802.01561) on a toy batch, against `vtrace_torch` of RLlib.
3. **The SO-101 policy.** The __SO101_ALGO__ policy of the lesson picks a cube and puts it at the goal that a word names
   ("left" or "right"). The notebook downloads the ONNX file and runs the deploy protocol of the lesson:
   20 episodes for each goal, 300 control steps, success if the cube ends within 5 cm of the named goal.

| Item | Value |
|---|---|
| Library | Ray RLlib 2.61.0 (new API stack), Apache-2.0 |
| Simulator | MuJoCo Playground, commit `__PLAYGROUND_SHORT__`, task `SO101PickCube`, Apache-2.0 |
| Robot model | MuJoCo Menagerie `robotstudio_so101`, commit `__MENAGERIE_SHORT__`, Apache-2.0 |
| Policy | `__HUB_REPO__` (Apache-2.0) or a local folder |
| Hardware | CPU only. A GPU is not necessary |
"""

SETTINGS = '''
import json, os, shutil, subprocess, sys, time
from pathlib import Path

T_START = time.time()
WORK = Path.cwd()
SRC = WORK / "__SOURCE_FOLDER__"
OUT = WORK / "rllib_out"
OUT.mkdir(exist_ok=True)
HUB_REPO = "__HUB_REPO__"
SOURCE = os.environ.get("RLLIB_SO101_SOURCE", HUB_REPO)   # a Hub repository id or a local folder
EPISODES = int(os.environ.get("RLLIB_SO101_EPISODES", "20"))   # for each goal; the lesson protocol uses 20
APPO_MINUTES = float(os.environ.get("RLLIB_APPO_MINUTES", "4"))
CPUS = os.cpu_count() or 1
EXPECTED = json.loads("""__EXPECTED__""")
print(f"{CPUS} CPU cores, policy source: {SOURCE}")
'''

CODE_INTRO = """
## 1. The lesson code

The next cells write the lesson code to `__SOURCE_FOLDER__/`, unchanged.

| Folder | Content |
|---|---|
| `vla/nemotron_vla/` | The SO-101 scene and the deploy protocol (episode plan, success test) |
| `tools/` | The Playground helpers that build the SO-101 task in CPU MuJoCo |
| `reinforcement_learning/rllib/` | The configs, the V-trace probe learner, V-trace in NumPy, the Gymnasium wrapper, the evaluation |
| `reinforcement_learning/rllib/env/pins.txt` | All package versions of the lesson environment |
"""

ENV_TEXT = """
## 2. The environment

The notebook builds one Python 3.12 environment with the exact versions of `pins.txt`:

1. The MuJoCo Playground at the pinned commit (editable, as in the lesson).
2. The SO-101 model files of MuJoCo Menagerie at the pinned commit.
3. All packages of `pins.txt` without dependency resolution (`--no-deps`): Ray 2.61.0, PyTorch 2.15.0,
   Gymnasium 1.2.2, MuJoCo, ONNX Runtime 1.32.0.

PyTorch 2.15 comes with CUDA 13 libraries. The notebook uses the CPU only, so the driver version does not matter.
"""

ENV = '''
def run(command, **kwargs):
    print("$", " ".join(str(part) for part in command))
    subprocess.run([str(part) for part in command], check=True, **kwargs)


PLAYGROUND_COMMIT = "__PLAYGROUND__"
MENAGERIE_COMMIT = "__MENAGERIE__"
NVLA = WORK / "nemotron_vla"
PG = NVLA / "playground_src"
VENV = WORK / "rllib_venv"
start = time.time()
if shutil.which("uv") is None:
    run([sys.executable, "-m", "pip", "install", "-q", "uv==__UV_VERSION__"])
UV = [shutil.which("uv")] if shutil.which("uv") else [sys.executable, "-m", "uv"]
if not (PG / "mujoco_playground").is_dir():
    shutil.rmtree(PG, ignore_errors=True)
    run(["git", "clone", "--quiet", "https://github.com/google-deepmind/mujoco_playground.git", PG])
    run(["git", "-C", PG, "checkout", "--quiet", PLAYGROUND_COMMIT])
MG = NVLA / "mujoco_menagerie"  # the Playground looks here: <playground_src>/../mujoco_menagerie
if not (MG / "robotstudio_so101").is_dir():
    tmp = WORK / "menagerie_clone"
    shutil.rmtree(tmp, ignore_errors=True)
    run(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout",
         "https://github.com/google-deepmind/mujoco_menagerie.git", tmp])
    run(["git", "-C", tmp, "sparse-checkout", "set", "robotstudio_so101"])
    run(["git", "-C", tmp, "checkout", "--quiet", MENAGERIE_COMMIT])
    MG.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp / "robotstudio_so101"), str(MG / "robotstudio_so101"))
    shutil.rmtree(tmp, ignore_errors=True)

PY = VENV / "bin" / "python"
if not PY.exists():
    run([*UV, "venv", "--quiet", "--managed-python", "--python", "3.12", VENV])
pins = (SRC / "reinforcement_learning/rllib/env/pins.txt").read_text().replace("$NVLA", str(NVLA))
(OUT / "pins_local.txt").write_text(pins)
run([*UV, "pip", "install", "--quiet", "--python", PY, "--no-deps", "-r", OUT / "pins_local.txt",
     "--extra-index-url", "https://py.mujoco.org/", "--extra-index-url", "https://pypi.nvidia.com/",
     "--index-strategy", "unsafe-best-match", "--prerelease", "allow"])

ENV = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "CUDA_VISIBLE_DEVICES")}
ENV.update(PYTHONPATH=str(SRC), PYTHONNOUSERSITE="1", NEMOTRON_VLA_ROOT=str(NVLA), CUDA_VISIBLE_DEVICES="",
           RAY_USAGE_STATS_ENABLED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MKL_CBWR="COMPATIBLE",
           ATEN_CPU_CAPABILITY="default", MUJOCO_GL="egl", PYTHONUNBUFFERED="1")
run([PY, "-c", "import ray, torch, gymnasium, mujoco, onnxruntime; print('ray', ray.__version__, 'torch', "
     "torch.__version__, 'gymnasium', gymnasium.__version__, 'mujoco', mujoco.__version__, 'onnxruntime', "
     "onnxruntime.__version__)"], env=ENV, cwd=SRC)
print(f"environment ready in {time.time() - start:.0f} s")
'''

APPO_TEXT = """
## 3. APPO on the CPU

**Do.** Run `train.py` of the lesson with a local Ray cluster: 2 env runners sample `InvertedPendulum-v5`,
one learner in the driver process updates the policy. The config is the lesson recipe for MuJoCo tasks
(`algos.py`): a circular buffer of 4 batches, each batch used up to 2 times, a target-network update after each
pass over the buffer, a KL loss, V-trace targets.

**See.** Each row of `metrics.jsonl` holds the RLlib results and the numbers of our probe learner:

| Column | Meaning |
|---|---|
| `vtrace_rho_clip_frac` | Steps with rho = pi_target / mu > 1: V-trace clips their weight to 1 |
| `policy_lag_mean` | Learner version minus the version that sampled the step, in gradient updates |
| `mean_IS` | RLlib's mean of the clipped ratio pi_old / mu (APPO surrogate) |

The return of `InvertedPendulum-v5` is the number of steps with the pole up (at most 1000).
A random policy gets about 5 to 10. In 4 minutes on 4 CPU cores the return rises to about 80 to 100.
APPO does not solve the task in this budget: README section 13 of the lesson compares the buffer settings with PPO.
"""

APPO = '''
start = time.time()
run([PY, "-m", "reinforcement_learning.rllib.train", "--algo", "APPO", "--env", "InvertedPendulum-v5", "--seed", 0,
     "--out", OUT / "appo", "--max-minutes", APPO_MINUTES, "--max-env-steps", 300000, "--env-runners", 2,
     "--learners", 0, "--gpus-per-learner", 0, "--num-cpus", max(4, CPUS), "--eval-episodes", 0],
    env=ENV, cwd=SRC, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
# Deterministic evaluation without Ray: the filter and the network of the checkpoint (README, section 13.2).
run([PY, "-m", "reinforcement_learning.rllib.gym_eval", OUT / "appo", "--episodes", 5], env=ENV, cwd=SRC,
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
APPO_SECONDS = time.time() - start
ROWS = [json.loads(line) for line in (OUT / "appo" / "metrics.jsonl").read_text().splitlines()]
APPO_SUMMARY = json.loads((OUT / "appo" / "summary.json").read_text())
APPO_EVAL = json.loads((OUT / "appo" / "eval_mean_action.json").read_text())
print(" iter  env steps  return  rho>1 frac  lag mean  lag p95  mean_IS")
for r in ROWS[:: max(1, len(ROWS) // 12)] + ROWS[-1:]:
    print(f"{r['iter']:5d} {r.get('env_steps_sampled', 0):10.0f} {r.get('return_mean', float('nan')):7.1f} "
          f"{r.get('vtrace_rho_clip_frac', float('nan')):11.3f} {r.get('policy_lag_mean', float('nan')):9.1f} "
          f"{r.get('policy_lag_p95', float('nan')):8.1f} {r.get('mean_IS', float('nan')):8.3f}")
print(f"evaluation (gym_eval.py, mean action, 5 episodes): mean {APPO_EVAL['return_mean']:.1f}, "
      f"returns {[round(x, 1) for x in APPO_EVAL['returns']]}")
print(f"APPO run: {APPO_SECONDS:.0f} s")
'''

VTRACE_TEXT = """
## 4. V-trace by hand

**Do.** Compute the V-trace targets $`v_s`$ and the policy-gradient advantages of a toy batch three ways:
the direct sum of Eq. 1, the backward recursion of Remark 1 (both in `vtrace.py`), and `vtrace_torch` of RLlib.

```math
v_s = V(x_s) + \\sum_{t=s}^{s+n-1} \\gamma^{t-s} \\Big(\\prod_{i=s}^{t-1} c_i\\Big) \\rho_t \\big(r_t + \\gamma V(x_{t+1}) - V(x_t)\\big),
\\quad \\rho_t = \\min\\big(\\bar\\rho, \\tfrac{\\pi(a_t|x_t)}{\\mu(a_t|x_t)}\\big),\\ c_i = \\min\\big(\\bar c, \\tfrac{\\pi(a_i|x_i)}{\\mu(a_i|x_i)}\\big)
```

**See.** The three results agree to about 1e-15. RLlib fixes $`\\bar c = 1`$ (`vtrace_torch_v2.py:139` at
`ray-2.61.0`). With $`\\pi = \\mu`$ the targets are the n-step returns.
"""

VTRACE = '''
CODE = """
import numpy as np, torch
from reinforcement_learning.rllib import vtrace as V
from ray.rllib.algorithms.impala.torch.vtrace_torch_v2 import vtrace_torch
b = V.toy_batch(T=5, B=3, seed=0, lag=0.5)
vs1, adv1 = V.vtrace_eq1(**b, rho_bar=1.0, c_bar=1.0, rho_bar_pg=1.0)
vs2, adv2 = V.vtrace_recursive(**b, rho_bar=1.0, c_bar=1.0, rho_bar_pg=1.0)
mu = np.random.default_rng(1).normal(-1.0, 0.3, b["log_rhos"].shape)
t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)
vs3, adv3 = vtrace_torch(target_action_log_probs=t(mu + b["log_rhos"]), behaviour_action_log_probs=t(mu),
                         discounts=t(b["discounts"]), rewards=t(b["rewards"]), values=t(b["values"]),
                         bootstrap_values=t(b["bootstrap"]), clip_rho_threshold=1.0, clip_pg_rho_threshold=1.0)
rho, c, _ = V.clipped_weights(b["log_rhos"])
print("rho (clipped at 1), column 0:", np.round(rho[:, 0], 3))
print("v_s, Eq. 1,       column 0:", np.round(vs1[:, 0], 4))
print("v_s, Remark 1,    column 0:", np.round(vs2[:, 0], 4))
print("v_s, RLlib,       column 0:", np.round(vs3.numpy()[:, 0], 4))
print("max |Eq. 1 - Remark 1|:", float(np.abs(vs1 - vs2).max()))
print("max |Eq. 1 - RLlib| (targets, advantages):", float(np.abs(vs1 - vs3.numpy()).max()),
      float(np.abs(adv1 - adv3.numpy()).max()))
b["log_rhos"][:] = 0.0
on = V.vtrace_recursive(**b)[0]
print("on-policy: max |v_s - n-step return|:", float(np.abs(on - V.n_step_return(b["discounts"], b["rewards"], b["bootstrap"])).max()))
"""
run([PY, "-c", CODE], env=ENV, cwd=SRC)
'''

POLICY_TEXT = """
## 5. The SO-101 policy

The policy folder holds no pickle file:

| File | Content |
|---|---|
| `policy.onnx` | Observation filter and actor network: input `obs` [B, 26], output `action` [B, 6] |
| `policy.safetensors` | The same weights and the filter mean and standard deviation |
| `policy_config.json` | Observation layout, network sizes, clip values |
| `export.json` | ONNX Runtime against PyTorch (largest absolute error) and the CPU latency of the cluster export |

The observation is the 24 values of the Playground task (joint positions and velocities, gripper-to-cube,
cube-to-goal, last action) and a one-hot vector of the word goal (`left`, `right`).
"""

POLICY = '''
FILES = ["policy.onnx", "policy.safetensors", "policy_config.json", "export.json"]
POLICY_DIR = OUT / "policy"
POLICY_DIR.mkdir(exist_ok=True)
if Path(SOURCE).is_dir():
    for name in FILES:
        shutil.copy(Path(SOURCE) / name, POLICY_DIR / name)
else:
    import urllib.request
    for name in FILES:
        url = f"https://huggingface.co/{SOURCE}/resolve/main/{name}"
        print("download", url)
        urllib.request.urlretrieve(url, POLICY_DIR / name)
CONFIG = json.loads((POLICY_DIR / "policy_config.json").read_text())
print(json.dumps({k: CONFIG[k] for k in ("obs_dim", "act_dim", "goals", "hidden", "action_limit")}))
print("cluster export check:", json.loads((POLICY_DIR / "export.json").read_text())["errors"])
'''

EVAL_TEXT = """
## 6. The deploy protocol

**Do.** Run `so101_eval.py --onnx`: the episode plan of the lesson (`data.episode_plan`, evaluation seed 10000),
`EPISODES` episodes for each goal, 300 control steps, CPU MuJoCo. One process for each core.

**See.** The success count with a Wilson 95 % interval, for each goal. The cluster numbers of the same file come
from `results/so101_summary.json` of the repository. Another CPU type can round differently, and a trajectory
can then change after many steps.
"""

EVAL = '''
start = time.time()
run([PY, "-m", "reinforcement_learning.rllib.so101_eval", "--onnx", POLICY_DIR / "policy.onnx", "--out", OUT / "eval",
     "--episodes", EPISODES, "--workers", CPUS], env=ENV, cwd=SRC)
EVAL_SECONDS = time.time() - start
DEPLOY = json.loads((OUT / "eval" / "so101_eval_onnx.json").read_text())
for goal in ("left", "right", "all"):
    s = DEPLOY["summary"][goal]
    print(f"{goal:5s}: {s['success']}/{s['episodes']}  Wilson 95 % [{s['wilson95'][0]:.2f}, {s['wilson95'][1]:.2f}]")
if EXPECTED:
    print("cluster:", {k: (EXPECTED[k]["all"]["success"], EXPECTED[k]["all"]["episodes"]) for k in ("onnx", "expert")
                       if k in EXPECTED})
    ref = {(e["goal"], e["seed"]): e["success"] for e in EXPECTED.get("onnx_episodes", [])}
    same = sum(ref.get((e["goal"], e["seed"])) == e["success"] for e in DEPLOY["episodes"] if (e["goal"], e["seed"]) in ref)
    print(f"episodes with the cluster outcome: {same} of {sum((e['goal'], e['seed']) in ref for e in DEPLOY['episodes'])}")
print(f"evaluation: {EVAL_SECONDS:.0f} s on {CPUS} cores")
'''

SUMMARY_TEXT = """
## 7. Summary

The last cell writes `rllib_out/notebook_results.json` with the times and the results of sections 3 to 6.
"""

SUMMARY_CODE = '''
result = {"source": SOURCE if not Path(SOURCE).is_dir() else "local folder", "cpus": CPUS,
          "appo": {"seconds": round(APPO_SECONDS, 1), "last": {k: ROWS[-1].get(k) for k in
                   ("iter", "env_steps_sampled", "return_mean", "vtrace_rho_clip_frac", "policy_lag_mean")},
                   "eval_mean_action": APPO_EVAL["return_mean"]},
          "so101": {"episodes_per_goal": EPISODES, "summary": DEPLOY["summary"], "seconds": round(EVAL_SECONDS, 1)},
          "total_seconds": round(time.time() - T_START, 1)}
(OUT / "notebook_results.json").write_text(json.dumps(result, indent=1) + "\\n")
print(json.dumps(result, indent=1))
'''

CLOSING = """
## What to remember

| Claim | Answer |
|---|---|
| "APPO is on-policy PPO with more workers" | No. The learner trains on samples of older policies. V-trace and the clipped ratio correct for the lag that section 3 measures. |
| "V-trace is a new estimator" | With pi = mu it is the n-step return (section 4). The clipped weights only cut the trace when the policies differ. |
| "The SO-101 policy works on a real arm" | Not tested. The numbers come from MuJoCo with the noise of the Playground task. |
| "The notebook repeats the cluster run bit for bit" | Not always. Another CPU type rounds differently. Section 6 counts the equal episodes. |
"""


def fill(text: str) -> str:
    pg, mg = pin("PLAYGROUND_COMMIT"), submodule_commit("third_party/mujoco_menagerie")
    algo = expected().get("algo") or "APPO"           # the algorithm of the exported (better) SO-101 policy
    hub_repo = f"{HUB_OWNER}/so101-wordgoal-rllib-{algo.lower()}"
    for key, value in (("__PLAYGROUND_SHORT__", pg[:7]), ("__MENAGERIE_SHORT__", mg[:7]), ("__PLAYGROUND__", pg),
                       ("__MENAGERIE__", mg), ("__HUB_REPO__", hub_repo), ("__TITLE__", TITLE_TEXT),
                       ("__SO101_ALGO__", algo),
                       ("__SOURCE_FOLDER__", SOURCE_FOLDER), ("__UV_VERSION__", "0.13.13"),
                       ("__EXPECTED__", json.dumps(expected(), separators=(",", ":")))):
        text = text.replace(key, value)
    return text


def writefile(path: str) -> tuple[str, str]:
    return "code", f"%%writefile {SOURCE_FOLDER}/{path}\n" + (REPO / path).read_text()


def cells() -> list[tuple[str, str]]:
    folders = sorted({f"{SOURCE_FOLDER}/{Path(p).parent}" for p in PACKAGES + FILES})
    packages = {p: (REPO / p).read_text() for p in PACKAGES}
    make = "\n".join(["import os", "", f"for folder in {json.dumps(folders)}:", "    os.makedirs(folder, exist_ok=True)",
                      f"PACKAGES = {json.dumps(packages)}", "for name, text in PACKAGES.items():",
                      f'    with open("{SOURCE_FOLDER}/" + name, "w") as f:', "        f.write(text)",
                      'print("folders for the lesson code: ready")'])
    out = [("markdown", TITLE), ("code", SETTINGS), ("markdown", CODE_INTRO), ("code", make)]
    out += [writefile(p) for p in FILES]
    out += [("markdown", ENV_TEXT), ("code", ENV), ("markdown", APPO_TEXT), ("code", APPO),
            ("markdown", VTRACE_TEXT), ("code", VTRACE), ("markdown", POLICY_TEXT), ("code", POLICY),
            ("markdown", EVAL_TEXT), ("code", EVAL), ("markdown", SUMMARY_TEXT), ("code", SUMMARY_CODE),
            ("markdown", CLOSING)]
    return [(kind, text if text.startswith("%%writefile") else fill(text).strip("\n")) for kind, text in out]


def to_jupyter(text: str) -> str:
    text = re.sub(r"```math\n(.*?)\n```", lambda m: "$$\n" + m.group(1) + "\n$$", text, flags=re.S)
    return re.sub(r"\$`([^`\n]+)`\$", r"$\1$", text)


def build() -> dict:
    notebook_cells = []
    for index, (kind, text) in enumerate(cells()):
        cell = {"cell_type": kind, "metadata": {}, "id": f"cell-{index:02d}",
                "source": (to_jupyter(text) if kind == "markdown" else text).splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            if text.startswith("%%writefile"):
                cell["metadata"] = {"jupyter": {"source_hidden": True}, "_kg_hide-input": True}
        notebook_cells.append(cell)
    return {"cells": notebook_cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def text_of(notebook: dict) -> str:
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def carried_files(path: Path = NOTEBOOK) -> dict[str, str]:
    carried = {}
    for cell in json.loads(Path(path).read_text())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith("%%writefile"):
            first, _, body = source.partition("\n")
            carried[first.split(f"{SOURCE_FOLDER}/", 1)[1].strip()] = body
        elif cell["cell_type"] == "code" and "PACKAGES = " in source:
            carried.update(json.loads(source.split("PACKAGES = ", 1)[1].split("\n", 1)[0]))
    return carried


def stale_files(path: Path = NOTEBOOK) -> list[str]:
    if not Path(path).exists():
        return ["(no notebook)"]
    carried = carried_files(path)
    return [p for p in PACKAGES + FILES if carried.get(p) != (REPO / p).read_text()]


def kernel_metadata() -> dict:
    return {"id": f"{KAGGLE_USER}/{SLUG}", "title": TITLE_TEXT, "code_file": NOTEBOOK.name, "language": "python",
            "kernel_type": "notebook", "is_private": "false", "enable_gpu": "false", "enable_tpu": "false",
            "enable_internet": "true", "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
            "model_sources": []}


def markdown() -> str:
    return "\n\n".join(text for kind, text in cells() if kind == "markdown") + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="exit 1 when the notebook differs from a new build")
    parser.add_argument("--stage", metavar="DIR", help="write DIR/<slug>/ with the notebook and kernel-metadata.json")
    parser.add_argument("--markdown", metavar="FILE", help="write the text cells to this file and stop")
    args = parser.parse_args()
    if args.markdown:
        Path(args.markdown).write_text(markdown())
        print(f"[rllib_kaggle] text cells: {args.markdown}")
        return
    text = text_of(build())
    if args.check:
        same = NOTEBOOK.exists() and NOTEBOOK.read_text() == text
        print("[rllib_kaggle] the notebook is up to date" if same else f"[rllib_kaggle] old: {stale_files() or 'text'}")
        raise SystemExit(0 if same else 1)
    NOTEBOOK.write_text(text)
    print(f"[rllib_kaggle] wrote {NOTEBOOK.name}: {len(json.loads(text)['cells'])} cells, {len(text) / 1e3:.0f} kB")
    if args.stage:
        folder = Path(args.stage) / SLUG
        folder.mkdir(parents=True, exist_ok=True)
        (folder / NOTEBOOK.name).write_text(text)
        (folder / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(), indent=2) + "\n")
        print(f"[rllib_kaggle] staged {SLUG}/")


if __name__ == "__main__":
    main()
