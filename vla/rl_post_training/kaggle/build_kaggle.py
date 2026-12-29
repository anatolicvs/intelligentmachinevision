"""Builds the Kaggle notebook of the RL post-training lesson from the files of the repository (ours).

    python vla/rl_post_training/kaggle/build_kaggle.py                 # writes so101_vla_grpo.ipynb
    python vla/rl_post_training/kaggle/build_kaggle.py --check         # exit 1: the notebook is old
    python vla/rl_post_training/kaggle/build_kaggle.py --stage DIR     # DIR/<slug>/ with kernel-metadata.json
    python vla/rl_post_training/kaggle/build_kaggle.py --markdown F.md # the text cells, for the linters

The notebook carries the lesson code in `%%writefile` cells, so it needs no clone of this repository. It downloads
the post-trained head from the Hugging Face Hub, runs the first episodes of the deploy protocol in MuJoCo and runs
two small GRPO updates. The expected numbers come from vla/rl_post_training/results/summary.json.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
NOTEBOOK = HERE / "so101_vla_grpo.ipynb"
SUMMARY = HERE.parent / "results" / "summary.json"
SOURCE_FOLDER = "lesson_src"
KAGGLE_USER = "aytacozkan"
TITLE_TEXT = "SO-101 VLA: RL post-training with GRPO in MuJoCo"
SLUG = re.sub(r"[^a-z0-9]+", "-", TITLE_TEXT.lower()).strip("-")

PACKAGES = ("vla/nemotron_vla/__init__.py", "vla/rl_post_training/__init__.py")
FILES = (
    "vla/nemotron_vla/pins.py",
    "vla/nemotron_vla/data.py",
    "vla/nemotron_vla/wire.py",
    "vla/nemotron_vla/hub.py",
    "vla/nemotron_vla/upstream.py",
    "vla/nemotron_vla/fetch.py",
    "vla/nemotron_vla/encoders.py",
    "vla/nemotron_vla/policy.py",
    "vla/nemotron_vla/so101_sim.py",
    "shared/playground_compat.py",
    "shared/sim2sim_eval.py",
    "vla/rl_post_training/pins.py",
    "vla/rl_post_training/rewards.py",
    "vla/rl_post_training/algorithms.py",
    "vla/rl_post_training/chain.py",
    "vla/rl_post_training/env_worker.py",
    "vla/rl_post_training/inference.py",
    "vla/rl_post_training/learner.py",
    "vla/rl_post_training/run.py",
    "vla/rl_post_training/evaluate.py",
    "vla/rl_post_training/env/kaggle_extra.lock.txt",
)


def pin(name: str, path: str = "vla/nemotron_vla/pins.py") -> str:
    match = re.search(rf'^{name} = "([^"]+)"', (REPO / path).read_text(), flags=re.M)
    assert match, f"{name} not in {path}"
    return match.group(1)


def submodule_commit(path: str) -> str:
    out = subprocess.run(["git", "-C", str(REPO), "ls-tree", "HEAD", path], capture_output=True, text=True, check=True)
    return out.stdout.split()[2]


def expected() -> dict:
    """The cluster numbers of the published run and of its start checkpoint, from results/summary.json."""
    if not SUMMARY.is_file():
        return {}
    s = json.loads(SUMMARY.read_text())
    run = pin("HUB_RUN", "vla/rl_post_training/pins.py")
    out = {"run": run}
    for key, name in (("published", run), ("start", "start_so101_state")):
        if name in s.get("evaluation_episodes", {}):
            out[key] = {"episodes": s["evaluation_episodes"][name],
                        "summary": {k: v["all"] for k, v in s["evaluation"][name].items()}}
    return out


def successes(name: str) -> str:
    """Episodes with the cube at the named goal, training instructions, for example "22 of 40"."""
    block = json.loads(SUMMARY.read_text())["evaluation"][name]["train"]["all"]
    return f"{block['success']} of {block['episodes']}"


TITLE = """
# SO-101 VLA: RL Post-Training With GRPO in MuJoCo

A small vision-language-action model (VLA) moves a cube with an SO-101 arm in MuJoCo.
The instruction names the goal: "left" or "right". Supervised training (SFT) taught the arm to lift the cube.
It did not teach the arm to read the side: the SFT policy chose the side by chance.
Reinforcement learning (RL) with GRPO then trained the policy on its own rollouts with three rewards.
RL did not teach the side either.
The cube reached the named goal in __BEFORE__ episodes before RL and in __AFTER__ after it.
This notebook downloads the post-trained policy, tests it in MuJoCo and runs two more GRPO updates.

**Analogy.** A driving student learns to steer from videos of a teacher (SFT).
The student steers well but ignores the sign "left lane" or "right lane".
Then the student drives 8 times from the same start, and a judge scores each drive (a group).
The drives that score above the mean of the group count as good, the others as bad (GRPO).
The student changes the steering in the direction of the good drives.

| Item | Value |
|---|---|
| Policy | `__HUB_REPO__` on the Hugging Face Hub, folder `__HUB_RUN__`: the trainable head, 3,372,038 weights. Research or evaluation only. |
| Model code | Nemotron-VLA, `keivalya/nemotron-vla`, commit `__UPSTREAM_SHORT__`, MIT. The notebook uses its `models.py` unchanged. |
| Vision model | RADIO v2.5-B, `nvidia/RADIO`. The NVIDIA license of RADIO allows non-commercial use only. |
| Instruction vectors | Stored in the checkpoint. They come from NVIDIA Nemotron Nano 9B v2 (NVIDIA Open Model License). The notebook does not load Nemotron. |
| Simulator | MuJoCo Playground, `google-deepmind/mujoco_playground`, commit `__PLAYGROUND_SHORT__`, task `SO101PickCube`, Apache-2.0 |
| Robot model | MuJoCo Menagerie `robotstudio_so101`, commit `__MENAGERIE_SHORT__`, Apache-2.0 |
| Method | GRPO: Shao et al., 2024, arXiv 2402.03300. GDPO: Liu et al., 2026, arXiv 2601.05242. Chain likelihood: DPPO, Ren et al., 2024, arXiv 2409.00588. |
| Code of this notebook | Our own: `vla/rl_post_training/` and `vla/nemotron_vla/`, carried unchanged in `%%writefile` cells |
| License of the code | Apache-2.0 |
| Machine | Kaggle "GPU T4 x2" with internet. MuJoCo renders the cameras with the GPU (EGL). |
| Run time | __RUNTIME__ |

## How to run it

| Place | Steps |
|---|---|
| Kaggle | Select the accelerator "GPU T4 x2" and switch the internet on. Then select "Run All". |
| Other machine | Run `jupyter nbconvert --to notebook --execute so101_vla_grpo.ipynb --output run.ipynb`. `RL_SOURCE` can name a local copy of the Hub files. |
| More episodes | Set `RL_EPISODES=20` for the full protocol: 80 episodes. |

## What the notebook proves

| It proves | It does not prove |
|---|---|
| The open head loads with RADIO and the stored instruction vectors, and it acts in MuJoCo. | A success rate. One episode for each goal gives no interval of use. |
| The first episodes of the deploy protocol give the cluster outcomes, or the notebook shows each difference. | That the policy works on a real arm. No real robot ran the policy. |
| Two GRPO updates run end to end: rollouts, three rewards, group advantages, the PPO update of the chain. | That the updates improve the policy. Two small updates are a test of the code only. |
"""

SETTINGS = '''
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

T_START = time.time()
SOURCE = os.environ.get("RL_SOURCE", "__HUB_REPO__")  # a Hub repository id or a local folder with its files
EPISODES = int(os.environ.get("RL_EPISODES", "1"))  # episodes for each goal and instruction set; the protocol: 20
ITERATIONS = int(os.environ.get("RL_ITERATIONS", "2"))  # GRPO updates
GROUP = int(os.environ.get("RL_GROUP", "4"))  # rollouts in one group: same start state, same goal
STEPS = int(os.environ.get("RL_EPISODE_STEPS", "100"))  # control steps of one training rollout; the protocol: 300
WORK = Path(os.environ.get("RL_WORK", Path(tempfile.gettempdir()) / "rl_post_training"))  # environment and models
OUT = Path(os.environ.get("RL_OUT", "rl_out")).resolve()  # the results of this notebook
SRC = Path("__SOURCE_FOLDER__").resolve()  # the carried code

OUT.mkdir(parents=True, exist_ok=True)
GPUS = []
if shutil.which("nvidia-smi"):
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True)
    GPUS = gpu.stdout.strip().splitlines() if gpu.returncode == 0 else []
print(f"source: {SOURCE if '/' not in SOURCE or not Path(SOURCE).is_dir() else 'local folder'}")
print(f"episodes per goal and set: {EPISODES}   GRPO updates: {ITERATIONS}   GPUs: {GPUS or 'none'}")
'''

CODE_INTRO = """
## 1. The code that the notebook carries

The next cells write the lesson code to `lesson_src/`, unchanged.

| Folder | Content |
|---|---|
| `vla/nemotron_vla/` | The SO-101 scene, the deploy protocol, the RADIO loader, the checkpoint formats |
| `tools/` | The Playground helpers that build the SO-101 task in CPU MuJoCo |
| `vla/rl_post_training/` | The chain policy with log-probabilities, the rewards, GRPO, GDPO, PPO, the learner, the runner |
| `vla/rl_post_training/env/kaggle_extra.lock.txt` | The 20 packages that the notebook adds to the Playground environment, with hashes |
"""

ENV_TEXT = """
## 2. The environment

The notebook builds one Python environment for the simulator and the policy:

1. The MuJoCo Playground at the pinned commit, with its own `uv.lock` (extras `rl` and `so101`).
2. The packages of `kaggle_extra.lock.txt`: `timm` and `einops` for RADIO, `huggingface-hub`, `safetensors`.
3. The SO-101 model files of MuJoCo Menagerie at the pinned commit.
4. The Nemotron-VLA code at the pinned commit. The model loader reads `models.py` from this commit with `git show`.
5. The RADIO code (NVlabs/RADIO) and weights (`nvidia/RADIO`). `fetch.py` checks the SHA-256 of each file.

The Playground lock holds PyTorch 2.15 for CUDA 13.2. CUDA 13 needs an NVIDIA driver of version 580 or newer.
The next cell tests the GPU. With an older driver, the policy runs on the CPU, and MuJoCo still renders with EGL.
"""

ENV = '''
def run(command, **kwargs):
    print("$", " ".join(str(part) for part in command))
    subprocess.run([str(part) for part in command], check=True, **kwargs)


PLAYGROUND_COMMIT = "__PLAYGROUND__"
MENAGERIE_COMMIT = "__MENAGERIE__"
UPSTREAM_COMMIT = "__UPSTREAM__"
NVLA = WORK / "nemotron_vla"
PG = NVLA / "playground_src"
start = time.time()
if shutil.which("uv") is None:
    run([sys.executable, "-m", "pip", "install", "-q", "uv==__UV_VERSION__"])
UV = [shutil.which("uv")] if shutil.which("uv") else [sys.executable, "-m", "uv"]
if not (PG / ".venv" / "bin" / "python").exists():
    shutil.rmtree(PG, ignore_errors=True)
    run(["git", "clone", "--quiet", "https://github.com/google-deepmind/mujoco_playground.git", PG])
    run(["git", "-C", PG, "checkout", "--quiet", PLAYGROUND_COMMIT])
    run([*UV, "sync", "--quiet", "--frozen", "--managed-python", "--python", "3.12", "--extra", "rl", "--extra", "so101"],
        cwd=PG)
PY = PG / ".venv" / "bin" / "python"
run([*UV, "pip", "install", "--quiet", "--python", PY, "--no-deps", "--require-hashes",
     "-r", SRC / "vla/rl_post_training/env/kaggle_extra.lock.txt"])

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

UP = SRC / "third_party" / "nemotron-vla"
if subprocess.run(["git", "-C", UP, "cat-file", "-e", f"{UPSTREAM_COMMIT}^{{commit}}"], capture_output=True).returncode:
    shutil.rmtree(UP, ignore_errors=True)
    run(["git", "clone", "--quiet", "https://github.com/keivalya/nemotron-vla.git", UP])

ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
ENV.update(PYTHONPATH=str(SRC), PYTHONNOUSERSITE="1", NEMOTRON_VLA_ROOT=str(NVLA), HF_HUB_DISABLE_TELEMETRY="1",
           MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
run([PY, "-c", "from vla.nemotron_vla import fetch; print(fetch.fetch_radio_code()); print(fetch.fetch_radio_weights())"],
    env=ENV, cwd=SRC)

PROBE = """
import mujoco, torch
r = mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco><worldbody><light/></worldbody></mujoco>"), 32, 32)
r.render()
device = "cpu"
try:
    torch.ones(2, device="cuda").sum().item()
    device = "cuda"
except Exception as error:
    print("no CUDA device for this PyTorch:", str(error).splitlines()[0][:120])
print("DEVICE", device, "torch", torch.__version__, "mujoco", mujoco.__version__)
"""
probe = subprocess.run([str(PY), "-c", PROBE], env=ENV, capture_output=True, text=True)
if probe.returncode:  # no EGL: render on the CPU with OSMesa
    print(probe.stderr[-400:])
    if shutil.which("apt-get") and os.geteuid() == 0:
        run(["apt-get", "install", "-y", "-q", "libosmesa6"], stdout=subprocess.DEVNULL)
    ENV.update(MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa")
    probe = subprocess.run([str(PY), "-c", PROBE], env=ENV, capture_output=True, text=True, check=True)
DEVICE = probe.stdout.split("DEVICE ")[1].split()[0]
print(probe.stdout.strip().splitlines()[-1], " renderer:", ENV["MUJOCO_GL"])
print(f"environment ready in {time.time() - start:.0f} s")
'''

DOWNLOAD_TEXT = """
## 3. The post-trained policy

The Hub repository holds one folder for each training run. The notebook downloads the folder `__HUB_RUN__` at a fixed commit:

| File | Content |
|---|---|
| `policy.pt` | The head weights, the 4 stored instruction vectors and the normalization of state and action |
| `config.json` | The settings of the run |
| `run.json` | The same settings, the number of updates and control steps, the GPU and the latency of the policy server |

A `.pt` file is a pickle file, and a pickle file can hold code. The loader accepts only tensors, plain values and arrays.
A file with code stops the notebook. The loader also checks that `models.py` at the pinned commit is the file of the training (SHA-256).
"""

DOWNLOAD = '''
RUN = "__HUB_RUN__"  # the folder of the model in the Hub repository


def hub_token():
    """The Hugging Face token from the Kaggle secret store, or None. A public repository needs no token."""
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


if Path(SOURCE).is_dir():
    HUB_FILES = Path(SOURCE).resolve()
else:
    HUB_FILES = WORK / "checkpoint"
    child = dict(ENV)
    token = hub_token()
    if token:
        child["HF_TOKEN"] = token  # only the child process that downloads gets the token
    del token
    run([PY, "-c", f"from huggingface_hub import snapshot_download; snapshot_download({SOURCE!r}, "
         f"revision='b56750cfbbbabd63ef329bcfeba77e4f0591b8d9', allow_patterns='{RUN}/*', local_dir={str(HUB_FILES)!r})"],
        env=child)
CKPT = HUB_FILES / RUN / "policy.pt"
RECORD = json.loads((HUB_FILES / RUN / "run.json").read_text())
print("model:", RUN, "  algorithm:", RECORD["config"]["algo"], "  start:", RECORD["config"]["checkpoint"])
print("updates:", RECORD["iterations"], "  control steps:", RECORD["env_steps"], "  weights:", RECORD["trainable_parameters"])
'''

EVAL_TEXT = """
## 4. The deploy protocol, first episodes

**Do.** Run `evaluate.py`. It runs the steps of the deploy protocol of the cluster in one process:

1. It builds the SO-101 scene with the fixed robot of the protocol (build seed 0).
2. For each episode `i` it resets the scene with seed `10000 + i`. The goals alternate: left, right, left, ...
3. The policy samples each action with the upstream sampler: 20 denoising steps, no exploration noise.
4. After 300 control steps (6 s) the episode ends. Success: the cube centre is within 5 cm of the named goal.
5. It does this for the training instructions and for two new wordings (paraphrases). RL never saw the paraphrases.

The cluster ran 20 episodes for each goal and set. The next cell compares each episode of this run with the cluster episode of the same seed.
Another GPU or CPU rounds differently, and a closed loop can turn a small rounding difference into another episode.
"""

EVAL = '''
EXPECTED = json.loads(r"""__EXPECTED__""")
start = time.time()
run([PY, "-m", "vla.rl_post_training.evaluate", "--checkpoint", CKPT, "--out", OUT / "eval",
     "--episodes", EPISODES, "--device", DEVICE], env=ENV, cwd=SRC)
EVAL_SECONDS = time.time() - start
DEPLOY = json.loads((OUT / "eval" / "deploy.json").read_text())

rows, same, compared = [], 0, 0
for set_name, block in DEPLOY["instruction_sets"].items():
    cluster = {e[0]: e for e in EXPECTED.get("published", {}).get("episodes", {}).get(set_name, [])}
    for e in block["episodes"]:
        c = cluster.get(e["seed"])
        match = None if c is None else (int(e["success"]) == c[2] and e["nearest"] == c[3])
        compared += c is not None
        same += bool(match)
        rows.append((set_name, e["seed"], e["goal"], int(e["success"]), e["nearest"],
                     "-" if c is None else f"{c[2]} / {c[3]}", "-" if match is None else ("yes" if match else "NO")))
print(f"{'set':11s} {'seed':>6s} {'goal':6s} {'success':>7s} {'nearest':8s} {'cluster':>12s} same")
for r in rows:
    print(f"{r[0]:11s} {r[1]:6d} {r[2]:6s} {r[3]:7d} {r[4]:8s} {r[5]:>12s} {r[6]}")
print(f"episodes equal to the cluster: {same} of {compared}   ({EVAL_SECONDS:.0f} s on {DEVICE})")
for set_name, s in EXPECTED.get("published", {}).get("summary", {}).items():
    lo, hi = s["wilson95"]
    print(f"cluster, full protocol, {set_name}: {s['success']}/{s['episodes']} (95 % Wilson {lo:.2f} to {hi:.2f})")
for set_name, s in EXPECTED.get("start", {}).get("summary", {}).items():
    print(f"cluster, SFT start checkpoint, {set_name}: {s['success']}/{s['episodes']}")
'''

GRPO_TEXT = """
## 5. Two GRPO updates

**Do.** Run `run.py` in the local mode: one process, no Ray. One update does these steps:

1. It starts 2 groups. A group is `RL_GROUP` rollouts with the same start state and the same goal.
2. Each rollout samples the full denoising chain with a minimum noise of 0.1 for exploration (DPPO).
   It stores the RADIO features, the chain and the log-probability of each denoising step.
3. At the end of a rollout, it gives three rewards, each 0 or 1. `r_lift`: the cube is above 5 cm.
   `r_side`: the nearest goal is the named goal. `r_place`: the cube is within 5 cm of the named goal.
4. GRPO sums the three rewards and normalizes the sum in each group: advantage = (R - group mean) / group standard deviation.
5. The learner computes the PPO clip loss on the likelihood ratio of each denoising step and updates the head.

The training rollouts are shorter than the protocol (`RL_EPISODE_STEPS`).
The cluster run `__HUB_RUN__` used 300 steps, 4 groups of 8 rollouts for each update and __UPDATES__ updates.
"""

GRPO = '''
start = time.time()
run([PY, "-m", "vla.rl_post_training.run", "--mode", "local", "--algo", "grpo", "--checkpoint", CKPT,
     "--out", OUT / "grpo", "--env-actors", GROUP, "--group-size", GROUP, "--groups-per-batch", 2,
     "--iterations", ITERATIONS, "--episode-steps", STEPS, "--seed", 0, "--gpus", 1 if DEVICE == "cuda" else 0],
    env=ENV, cwd=SRC)
GRPO_SECONDS = time.time() - start
LOG = [json.loads(line) for line in (OUT / "grpo" / "log.jsonl").read_text().splitlines()]
for row in LOG:
    learner = row["learner"]
    print(f"update {row['iteration']}: rewards {row['reward_means']}  success {row['success_rate']:.2f}  "
          f"KL {learner['approx_kl']:.5f}  clipped {learner['clip_frac']:.2f}  epochs {learner['epochs']}")
print(f"{len(LOG)} updates in {GRPO_SECONDS:.0f} s on {DEVICE}")
'''

ADV_TEXT = """
## 6. GRPO and GDPO on the same rewards

GRPO normalizes the sum of the three rewards. Two rollouts with different rewards can then get the same advantage.
Example: `(lift, side, place) = (1, 0, 0)` and `(0, 1, 0)` both have the sum 1.
GDPO first normalizes each reward in its group.
Then it sums them and normalizes the sum over the batch (Liu et al., 2026, Eq. 4 to 7).
The next cell computes both advantages for the last batch with the functions of `algorithms.py`.
"""

ADV = '''
CODE = """
import json, sys
import numpy as np
from vla.rl_post_training import algorithms
row = json.loads(open(sys.argv[1]).read().splitlines()[-1])
r = np.asarray(row["rewards"], np.float64)                    # (groups, G, 3)
grpo = algorithms.grpo_advantages(r)
gdpo = algorithms.gdpo_advantages(r)
print("group member (lift, side, place)   GRPO    GDPO")
for g in range(r.shape[0]):
    for j in range(r.shape[1]):
        print(f"{g:5d} {j:6d} {str(tuple(int(v) for v in r[g, j])):17s} {grpo[g, j]:7.3f} {gdpo[g, j]:7.3f}")
print("merged pairs (different rewards, same advantage):", algorithms.collapse_counts(r))
"""
run([PY, "-c", CODE, OUT / "grpo" / "log.jsonl"], env=ENV, cwd=SRC)
'''

SUMMARY_TEXT = """
## 7. Summary

The last cell writes `rl_out/notebook_results.json` with the device, the times and the results of sections 4 and 5.
"""

SUMMARY_CODE = '''
result = {"source": SOURCE if not Path(SOURCE).is_dir() else "local folder", "device": DEVICE, "gpus": GPUS,
          "renderer": ENV["MUJOCO_GL"], "episodes_per_goal": EPISODES,
          "evaluation": {k: v["summary"]["all"] for k, v in DEPLOY["instruction_sets"].items()},
          "episodes_equal_to_cluster": [same, compared], "evaluation_seconds": round(EVAL_SECONDS, 1),
          "grpo_updates": [{"reward_means": r["reward_means"], "approx_kl": r["learner"]["approx_kl"]} for r in LOG],
          "grpo_seconds": round(GRPO_SECONDS, 1), "total_seconds": round(time.time() - T_START, 1)}
(OUT / "notebook_results.json").write_text(json.dumps(result, indent=1) + "\\n")
print(json.dumps(result, indent=1))
'''

CLOSING = """
## What to remember

| Claim | Answer |
|---|---|
| "RL made the policy read the instruction" | No. On the cluster, __BEFORE__ episodes reached the named goal before RL and __AFTER__ after it. This notebook runs too few episodes to measure it again. |
| "The paraphrases work because RL trained them" | RL never saw the paraphrases. Their result is a test of transfer only. |
| "GRPO and GDPO give the same update" | Not always. GRPO can merge rollouts with different rewards. Section 6 gives an example and counts them in the last batch. |
| "The notebook repeats the cluster bit for bit" | No. Another GPU or CPU rounds differently. Section 4 counts the equal episodes. |
| "The weights are free for any use" | No. The head may count as a derivative work of RADIO: research or evaluation only. The stored Nemotron vectors follow the NVIDIA Open Model License. |
"""


def runtime_text() -> str:
    proof = json.loads((HERE / "proof" / "proof.json").read_text())
    kaggle, cpu = proof["kaggle"]["notebook_results"], proof["cpu"]["notebook_results"]
    return (f"{kaggle['total_seconds'] / 60:.0f} min on Kaggle: {kaggle['evaluation_seconds'] / 60:.0f} min for the "
            f"evaluation and {kaggle['grpo_seconds'] / 60:.0f} min for the GRPO updates. "
            f"A test run on a CPU took {cpu['total_seconds'] / 60:.0f} min (`kaggle/proof/proof.json`).")


def fill(text: str) -> str:
    up, pg, mg = pin("UPSTREAM_COMMIT"), pin("PLAYGROUND_COMMIT"), submodule_commit("third_party/mujoco_menagerie")
    hub_run = pin("HUB_RUN", "vla/rl_post_training/pins.py")
    updates = json.loads(SUMMARY.read_text())["runs"][hub_run]["iterations"]
    for key, value in (("__UPSTREAM_SHORT__", up[:7]), ("__PLAYGROUND_SHORT__", pg[:7]), ("__MENAGERIE_SHORT__", mg[:7]),
                       ("__UPSTREAM__", up), ("__PLAYGROUND__", pg), ("__MENAGERIE__", mg),
                       ("__HUB_REPO__", pin("HUB_REPO", "vla/rl_post_training/pins.py")), ("__HUB_RUN__", hub_run),
                       ("__BEFORE__", successes("start_so101_state")), ("__AFTER__", successes(hub_run)),
                       ("__UPDATES__", str(updates)),
                       ("__SOURCE_FOLDER__", SOURCE_FOLDER), ("__UV_VERSION__", "0.13.13"),
                       ("__RUNTIME__", runtime_text()),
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
    out += [("markdown", ENV_TEXT), ("code", ENV), ("markdown", DOWNLOAD_TEXT), ("code", DOWNLOAD),
            ("markdown", EVAL_TEXT), ("code", EVAL), ("markdown", GRPO_TEXT), ("code", GRPO),
            ("markdown", ADV_TEXT), ("code", ADV), ("markdown", SUMMARY_TEXT), ("code", SUMMARY_CODE),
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
            "kernel_type": "notebook", "is_private": "false", "enable_gpu": "true", "enable_tpu": "false",
            "enable_internet": "true", "machine_shape": "NvidiaTeslaT4", "dataset_sources": [],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}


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
        print(f"[rl_kaggle] text cells: {args.markdown}")
        return
    text = text_of(build())
    if args.check:
        same = NOTEBOOK.exists() and NOTEBOOK.read_text() == text
        print("[rl_kaggle] the notebook is up to date" if same else f"[rl_kaggle] old: {stale_files() or 'text'}")
        raise SystemExit(0 if same else 1)
    NOTEBOOK.write_text(text)
    print(f"[rl_kaggle] wrote {NOTEBOOK.name}: {len(json.loads(text)['cells'])} cells, {len(text) / 1e3:.0f} kB")
    if args.stage:
        folder = Path(args.stage) / SLUG
        folder.mkdir(parents=True, exist_ok=True)
        (folder / NOTEBOOK.name).write_text(text)
        (folder / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(), indent=2) + "\n")
        print(f"[rl_kaggle] staged {SLUG}/")


if __name__ == "__main__":
    main()
