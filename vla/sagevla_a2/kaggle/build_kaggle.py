"""Build the Kaggle notebook that runs the fine-tuned SageVLA-A2 SO-101 checkpoint again (ours).

    python vla/sagevla_a2/kaggle/build_kaggle.py                     # write notebooks/ (notebook, metadata)
    python vla/sagevla_a2/kaggle/build_kaggle.py --check             # exit 1 when notebooks/ is old
    python vla/sagevla_a2/kaggle/build_kaggle.py --markdown FILE     # the text cells as Markdown
    python vla/sagevla_a2/kaggle/build_kaggle.py --reference RUN     # reference/cluster_eval.json from a lesson run
    python vla/sagevla_a2/kaggle/build_kaggle.py --collect DIR ...   # proof/proof.json from executed notebooks

Run it from the repository root with Python 3.11 or newer (the pora environment works). The model of
vla/nemotron_vla/kaggle/build_kaggle.py (read only; this file imports its pins of MuJoCo Playground and Menagerie).

The notebook carries the lesson files (ours, Apache-2.0) in `%%writefile` cells. It carries no upstream code:
it clones SageVLA-A-series (CC BY-NC-SA 4.0) at the pinned commit, and downloads Qwen3.5-4B, FAST, IBQ and the
fine-tuned checkpoint from Hugging Face at pinned revisions, with SHA-256 checks of the checkpoint files.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

from vla.nemotron_vla.kaggle import build_kaggle as nv_nb  # noqa: E402  (read only: Playground and Menagerie pins)

NOTEBOOKS = HERE / "notebooks"
SLUG = "sagevla-a2-so101-reproduce"
TITLE = "SageVLA-A2 SO-101 Reproduce"
KAGGLE_USER = "aytacozkan"
SOURCE_FOLDER = "lesson_src"
LOCK = REPO / "vla/sagevla_a2/env/requirements.lock.txt"
REFERENCE = HERE / "reference/cluster_eval.json"
PROOF = HERE / "proof/proof.json"
SERVE_PYTHON = "3.11.18"        # the Python of the lesson environment ($SVLA/venv/bin/python --version)
NOT_ON_KAGGLE = ("deepspeed", "tilelang")  # training only: ZeRO-2, and the Hopper backward pass of fla
# Peak host memory of the server (GB, rounded up) in the local tests: GPU runs of proof/proof.json, CPU runs of
# vla/sagevla_a2/bench.py and proof/proof.json. The model loads on the host before it moves to the GPU.
NEED_GB = {"cuda float16": 23, "cuda bfloat16": 23, "cpu bfloat16": 24, "cpu float32": 37}

CARRIED = (
    "vla/sagevla_a2/__init__.py",
    "vla/sagevla_a2/pins.py",
    "vla/sagevla_a2/convert.py",
    "vla/sagevla_a2/policy.py",
    "vla/sagevla_a2/serve.py",
    "vla/sagevla_a2/evaluate.py",
    "vla/sagevla_a2/schema/so101_mujoco.yaml",
    "vla/nemotron_vla/__init__.py",
    "vla/nemotron_vla/pins.py",
    "vla/nemotron_vla/data.py",
    "vla/nemotron_vla/wire.py",
    "vla/nemotron_vla/so101_sim.py",
    "shared/playground_compat.py",
    "shared/sim2sim_eval.py",
)


def lesson_pins() -> dict:
    """The upstream and Hugging Face pins of vla/sagevla_a2/pins.py, without importing it."""
    text = (REPO / "vla/sagevla_a2/pins.py").read_text()
    commit = re.search(r'^UPSTREAM_COMMIT = "([0-9a-f]{40})"', text, re.M).group(1)
    hf = {}
    for key, repo, rev in re.findall(r'"(\w+)": \{"repo": "([^"]+)", "revision": "([0-9a-f]{40})"', text):
        hf[key] = {"repo": repo, "revision": rev}
    if set(hf) != {"base", "qwen", "fast", "ibq"}:
        raise SystemExit(f"[build] Hugging Face pins not found in pins.py: {sorted(hf)}")
    return {"commit": commit, "hf": hf}


HUB_REPO = "anatolicvs/sagevla-a2-so101-mujoco"
HUB = HERE / "reference/hub.json"
HUB_FILES = ("model.safetensors", "config.json", "stats.json")


def hub_pins() -> dict:
    """The fine-tuned checkpoint: repository, revision and SHA-256 of its files (from the staged folder)."""
    if not HUB.exists():
        return {"repo": HUB_REPO, "revision": "main", "sha256": {}}
    return json.loads(HUB.read_text())


def write_hub(staged: pathlib.Path, revision: str) -> dict:
    """reference/hub.json from SHA256SUMS of the staged folder. `revision`: "main" before the upload, then the
    commit of the Hugging Face repository. The SHA-256 checks pin the files in both cases."""
    sums = dict(reversed(line.split(maxsplit=1)) for line in (staged / "SHA256SUMS").read_text().splitlines())
    data = {"repo": HUB_REPO, "revision": revision, "sha256": {name: sums[name] for name in HUB_FILES}}
    HUB.parent.mkdir(parents=True, exist_ok=True)
    HUB.write_text(json.dumps(data, indent=1) + "\n")
    return data


def serve_requirements() -> str:
    lines = [line for line in LOCK.read_text().splitlines()
             if line.strip() and not line.startswith("#") and line.split("==")[0].lower() not in NOT_ON_KAGGLE]
    return "\n".join(["# The lesson lock file vla/sagevla_a2/env/requirements.lock.txt without deepspeed (training only).",
                      *lines]) + "\n"


def pins_literal() -> dict:
    lp = lesson_pins()
    nemotron_text = (REPO / "vla/nemotron_vla/pins.py").read_text()
    playground_commit = re.search(r'^PLAYGROUND_COMMIT = "([0-9a-f]{40})"', nemotron_text, re.M).group(1)
    return {"uv": nv_nb.UV_VERSION, "client_python": nv_nb.PYTHON, "serve_python": SERVE_PYTHON,
            "upstream": {"url": "https://github.com/Sage-PhysicalAI/SageVLA-A-series.git", "commit": lp["commit"]},
            "hf": {k: v for k, v in lp["hf"].items() if k != "base"}, "hub": hub_pins(),
            "playground": dict(nv_nb.PLAYGROUND, commit=playground_commit), "menagerie": nv_nb.MENAGERIE}


INTRO = r"""
# SageVLA-A2 on the SO-101 arm in MuJoCo: run the fine-tuned checkpoint again

This notebook runs the fine-tuned SageVLA-A2 checkpoint of the lesson `vla/sagevla_a2/` in closed loop.
The SO-101 arm must lift a cube and hold it on the left or on the right. Only the instruction names the side.
The notebook compares each episode with the same episode of the cluster run.

| Item | Value |
|---|---|
| Model | SageVLA-A2-base (Qwen3.5-4B and a flow-matching action expert, 5.4B parameters), fine-tuned on SO-101 demonstrations |
| Weights | Hugging Face `__HUB__`, license CC BY-NC-SA 4.0 |
| Scene | MuJoCo Playground `SO101PickCube`, CPU physics, cameras `side` and `wrist_cam` |
| Success | The cube centre ends within 5 cm of the named goal after 6 s (300 control steps) |
| Default plan | __PLAN__ |

What runs where. We had no T4 for the test. A V100 stands in for it: it also has no bf16 tensor cores (section 7).

| Hardware | Result |
|---|---|
| T4 (sm_75, 16 GB) | Not tested on Kaggle. The notebook loads the weights in float16 and autocasts to float16, as in the V100 test. |
| 2 x T4 | The notebook uses the first GPU only. The model fits on one GPU. |
| P100 (sm_60) | Does not run on the GPU. On a P100 the first kernel fails: `no kernel image is available for execution on the device`. The probe of section 4 then selects the CPU. |
| CPU only | 1 episode for each goal. float32 with 40 GB of RAM or more, else bfloat16 (about 24 GB of RAM, but slower). See section 7. |

All results come from simulation. No physical robot ran this policy.
"""

SETTINGS = r'''
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import time

T0 = time.time()
TIMES = {}
ON_KAGGLE = pathlib.Path("/kaggle/working").is_dir()
WORK = pathlib.Path(os.environ.get("SVLA_NB_WORK") or ("/tmp/svla" if ON_KAGGLE else "svla_work")).resolve()
OUT = pathlib.Path(os.environ.get("SVLA_NB_OUT") or "svla_out").resolve()
SRC = pathlib.Path("__SOURCE__").resolve()            # the %%writefile cells write the lesson files here
HF_HOME = pathlib.Path(os.environ.get("SVLA_NB_HF_HOME") or (WORK / "hf_home")).resolve()
MODEL_DIR = os.environ.get("SVLA_NB_MODEL_DIR")       # local test only: a folder with the checkpoint files
DEVICE = os.environ.get("SVLA_NB_DEVICE", "auto")     # auto, cuda or cpu
PER_GOAL = os.environ.get("SVLA_NB_PER_GOAL")         # episodes for each goal; default 2 on a GPU, 1 on the CPU
SETS = os.environ.get("SVLA_NB_SETS", "train").split()

PINS = __PINS__

for folder in (WORK, OUT, HF_HOME):
    folder.mkdir(parents=True, exist_ok=True)
free_gb = shutil.disk_usage(WORK).free / 1e9
ram_gb = int(next(line for line in open("/proc/meminfo") if line.startswith("MemTotal")).split()[1]) / 1e6
print(f"RAM {ram_gb:.0f} GB")
print(f"Python {platform.python_version()} on {platform.machine()}, {os.cpu_count()} cores; Kaggle: {ON_KAGGLE}")
print(f"user {os.environ.get('USER')}; work folder {WORK} ({free_gb:.0f} GB free); output folder {OUT}")
if free_gb < 40:
    print("WARNING: less than 40 GB free in the work folder. Set SVLA_NB_WORK to a larger disk.")
'''

ENV_TEXT = r"""
## 1. Two Python environments

The simulator and the policy need different packages. Thus the notebook makes two environments, as the lesson does.

| Environment | Packages | Source of the versions |
|---|---|---|
| Client | MuJoCo Playground with the extra `rl` (torch, MuJoCo) | `uv.lock` of Playground: `uv sync --frozen` |
| Server | torch 2.10.0 (CUDA 12.8), transformers 5.2.0, flash-linear-attention 0.5.0, the upstream package | the lesson lock file, without deepspeed |

The server also gets the upstream code of SageVLA-A-series at the pinned commit. It is a clone, not a copy in this notebook.
Then the notebook copies the robot schema `so101_mujoco.yaml` into it. It also applies the Transformers patch of the upstream installation guide (step 7).

| Step | Client: MuJoCo on the CPU | Server: SageVLA-A2 |
|---|---|---|
| 1 | Builds the SO-101 scene and connects to `127.0.0.1` | Loads Qwen3.5-4B, then the checkpoint, then waits |
| 2 | Sends `reset(instruction, seed)` | Clears the history clip and seeds the noise |
| 3 | Renders `side` and `wrist_cam` and sends them with the joint state | Every 25 steps: one VLM pass and 10 Euler steps give 50 actions |
| 4 | Steps MuJoCo with the action. Steps 3 and 4 repeat 300 times. | Sends the next action of the chunk |
"""

INSTALL = r'''
ENV = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")}
ENV.update(PYTHONNOUSERSITE="1", UV_PYTHON_INSTALL_DIR=str(WORK / "uv_python"), UV_NO_PROGRESS="1", NO_COLOR="1",
           UV_CACHE_DIR=os.environ.get("UV_CACHE_DIR") or str(WORK / "uv_cache"))


def run(args, cwd=None, env=None, capture=False, show=True):
    """Run one command and return its standard output. Print the end of its output when it fails."""
    if show:
        shown = ["<script>" if "\n" in str(a) else str(a).replace(str(WORK), "$WORK") for a in args]
        print("$", " ".join(shown)[:300], flush=True)
    done = subprocess.run([str(a) for a in args], cwd=cwd, env=env or ENV, text=True, capture_output=True)
    if done.returncode != 0:
        print(done.stdout[-4000:], done.stderr[-4000:])
        raise RuntimeError(f"exit status {done.returncode}: {args[0]} {args[1] if len(args) > 1 else ''}")
    if not capture:
        lines = [line for line in done.stdout.splitlines() if line.strip()]
        print("\n".join(lines[-8:]) if lines else "", end="\n" if lines else "", flush=True)
    return done.stdout


def git_at(url, commit, dest, sparse=None):
    """Fetch one commit of a GitHub repository (depth 1). `sparse`: check out only this folder."""
    dest = pathlib.Path(dest)
    if (dest / ".git").is_dir() and run(["git", "-C", dest, "rev-parse", "HEAD"], capture=True, show=False).strip() == commit:
        return
    shutil.rmtree(dest, ignore_errors=True)
    run(["git", "init", "-q", dest])
    run(["git", "-C", dest, "remote", "add", "origin", url])
    if sparse:
        run(["git", "-C", dest, "sparse-checkout", "set", sparse])
    run(["git", "-C", dest, "fetch", "-q", "--depth", "1", "origin", commit])
    run(["git", "-C", dest, "checkout", "-q", "FETCH_HEAD"])


t = time.time()
UV = WORK / "uv" / "bin" / "uv"
if not UV.exists():
    run([sys.executable, "-m", "pip", "install", "-q", "--no-warn-script-location", "--target", WORK / "uv",
         f"uv=={PINS['uv']}"], env=dict(ENV, PIP_DISABLE_PIP_VERSION_CHECK="1"))
print(run([UV, "--version"], capture=True).strip())

# Client: MuJoCo Playground at the commit of the lesson, with its own lock file, and the SO-101 model files.
PG = WORK / "playground_src"
git_at(PINS["playground"]["url"], PINS["playground"]["commit"], PG)
run([UV, "sync", "--frozen", "--managed-python", "--python", PINS["client_python"], "--extra", PINS["playground"]["extra"]],
    cwd=PG)
PG_PY = PG / ".venv" / "bin" / "python"
git_at(PINS["menagerie"]["url"], PINS["menagerie"]["commit"], WORK / "mujoco_menagerie", sparse=PINS["menagerie"]["folder"])

# Server: the lesson lock file (pinned versions), the upstream code at its commit, the schema, the patch.
SERVE_ENV = WORK / "serve_venv"
SERVE_PY = SERVE_ENV / "bin" / "python"
requirements = WORK / "serve-requirements.txt"
requirements.write_text(SERVE_REQUIREMENTS)
if not SERVE_PY.exists():
    run([UV, "venv", "-q", "--managed-python", "--python", PINS["serve_python"], SERVE_ENV])
run([UV, "pip", "install", "-q", "--python", SERVE_PY, "--no-deps", "--extra-index-url",
     "https://download.pytorch.org/whl/cu128", "--index-strategy", "unsafe-best-match", "-r", requirements])
UPSTREAM = WORK / "sagevla_src"
git_at(PINS["upstream"]["url"], PINS["upstream"]["commit"], UPSTREAM)
run([UV, "pip", "install", "-q", "--python", SERVE_PY, "--no-deps", "-e", UPSTREAM])
TF = pathlib.Path(run([SERVE_PY, "-c", "import pathlib, transformers; print(pathlib.Path(transformers.__file__).parent)"],
                      capture=True).strip())
shutil.copy(UPSTREAM / "src/lerobot/policies/sagevla_a2/transformers_replace/models/qwen3_5/modeling_qwen3_5.py",
            TF / "models/qwen3_5/modeling_qwen3_5.py")
TIMES["install_s"] = round(time.time() - t, 1)
print(f"environments ready in {TIMES['install_s']} s")
'''

CODE_TEXT = r"""
## 2. The lesson files

The next cells write the lesson files (Apache-2.0) into `lesson_src/`, unchanged.
`policy.py` runs the upstream inference path for one simulated arm. `serve.py` serves it over TCP on `127.0.0.1`.
`evaluate.py` runs the episodes in MuJoCo with the protocol of `vla/nemotron_vla` (section 10 of its lesson).
"""

MAKEDIRS = r'''
for path in __FILES__:
    (SRC / path).parent.mkdir(parents=True, exist_ok=True)
'''

SCHEMA = r'''
# The robot schema of the lesson into the upstream schema folder (install_env.sh does the same).
shutil.copy(SRC / "vla/sagevla_a2/schema/so101_mujoco.yaml", UPSTREAM / "src/lerobot/dataset_schemas/configs/so101_mujoco.yaml")
print(sorted(p.name for p in (UPSTREAM / "src/lerobot/dataset_schemas/configs").glob("so101*")))
'''

DOWNLOAD_TEXT = r"""
## 3. The model files

The server downloads 4 Hugging Face repositories at pinned revisions (about 21 GB):

| Repository | Why | License |
|---|---|---|
| `Qwen/Qwen3.5-4B` | The model code builds the backbone from it before it loads the checkpoint | Apache-2.0 |
| `physical-intelligence/fast` | The FAST action tokenizer (remote code: a DCT and a BPE tokenizer) | Apache-2.0 |
| `TencentARC/IBQ-Tokenizer-16384-Pretrain` | The image tokenizer of the vocabulary | Apache-2.0 |
| The fine-tuned checkpoint | `model.safetensors`, `config.json`, `stats.json` | CC BY-NC-SA 4.0 |

The cell checks the SHA-256 of each checkpoint file against the table of the lesson.
"""

DOWNLOAD = r'''
FETCH = """
import hashlib, json, os, pathlib, shutil, sys
from huggingface_hub import snapshot_download
pins = json.loads(os.environ["PINS_JSON"])
hub = pathlib.Path(os.environ["HF_HOME"]) / "hub"
for key, spec in pins["hf"].items():
    path = snapshot_download(spec["repo"], revision=spec["revision"], cache_dir=str(hub))
    ref = hub / ("models--" + spec["repo"].replace("/", "--")) / "refs" / "main"
    ref.write_text(spec["revision"])       # upstream resolves these repositories offline through refs/main
    size = sum(f.stat().st_size for f in pathlib.Path(path).rglob("*") if f.is_file())
    print(key, spec["revision"][:8], f"{size / 1e6:.1f} MB")
model_dir = pathlib.Path(os.environ["MODEL_OUT"])
model_dir.mkdir(parents=True, exist_ok=True)
if os.environ.get("MODEL_DIR"):
    for name in pins["hub"]["sha256"]:
        shutil.copy(pathlib.Path(os.environ["MODEL_DIR"]) / name, model_dir / name)
else:
    snapshot_download(pins["hub"]["repo"], revision=pins["hub"]["revision"], local_dir=str(model_dir),
                      allow_patterns=list(pins["hub"]["sha256"]))
sums = {}
for name, want in pins["hub"]["sha256"].items():
    h = hashlib.sha256()
    with open(model_dir / name, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    sums[name] = h.hexdigest()
    if sums[name] != want:
        sys.exit(f"SHA-256 of {name}: {sums[name]} is not {want}")
print(json.dumps({"checkpoint_sha256": sums}))
"""
t = time.time()
MODEL = WORK / "checkpoint"
LESSON_ENV = dict(ENV, PYTHONPATH=str(SRC), HF_HOME=str(HF_HOME), PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
                  HF_HUB_DISABLE_TELEMETRY="1")
out = run([SERVE_PY, "-c", FETCH], env=dict(LESSON_ENV, PINS_JSON=json.dumps(PINS), MODEL_OUT=str(MODEL),
                                             MODEL_DIR=MODEL_DIR or ""), capture=True)
print(out.strip())
TIMES["download_s"] = round(time.time() - t, 1)
'''

RUN_TEXT = r"""
## 4. The episodes

First the server finds its device. A GPU counts only when this PyTorch build runs a kernel on it.
On a GPU with compute capability 8.0 or higher the server uses bfloat16, as upstream does.
On an older GPU (T4: 7.5) it uses float16: `policy.use_fp16_autocast` changes the autocast type of the upstream inference.
Then the server and the client run the plan. Each episode has the seed of the cluster run.
"""

RUN = r'''
PROBE = """
import json, os, torch
usable, name, cap = False, None, None
if torch.cuda.is_available():
    name, cap = torch.cuda.get_device_name(0), list(torch.cuda.get_device_capability(0))
    try:
        usable = bool((torch.zeros(2, device="cuda") + 1).sum().item() == 2)
    except Exception:
        usable = False
want = os.environ["WANT"]
device = want if want != "auto" else ("cuda" if usable else "cpu")
# CPU: float32 is faster but needs about 37 GB of host memory; bfloat16 needs about 24 GB (local test, section 7).
ram_gb = int(next(line for line in open("/proc/meminfo") if line.startswith("MemTotal")).split()[1]) / 1e6
cpu_dtype = "float32" if ram_gb >= 40 else "bfloat16"
dtype = os.environ.get("SVLA_NB_DTYPE") or (cpu_dtype if device == "cpu" else "bfloat16" if cap and cap[0] >= 8 else "float16")
print(json.dumps({"torch": torch.__version__, "cuda_usable": usable, "gpu": name, "capability": cap, "device": device,
                  "dtype": dtype, "gpus": torch.cuda.device_count()}))
"""
server_info = json.loads(run([SERVE_PY, "-c", PROBE], env=dict(LESSON_ENV, WANT=DEVICE), capture=True).splitlines()[-1])
ON_GPU = server_info["device"] == "cuda"
# Peak host memory of the server in the local test (section 7): the model loads in float32 before it moves.
NEED_GB = __NEED_GB__
need_gb = NEED_GB.get(f"{server_info['device']} {server_info['dtype']}", 0)
if ram_gb < need_gb:
    print(f"WARNING: {ram_gb:.0f} GB of RAM; the server needed {need_gb} GB in the local test.")
per_goal = int(PER_GOAL) if PER_GOAL else (2 if ON_GPU else 1)
print(json.dumps(server_info, indent=1))

RENDER = """
import json, mujoco
model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 1"/><geom size=".1"/></worldbody></mujoco>')
renderer = mujoco.Renderer(model, 64, 64)
renderer.update_scene(mujoco.MjData(model))
renderer.render()
print(json.dumps({"ok": True}))
"""
backend = None
for candidate in ("egl", "osmesa"):
    probe_env = dict(ENV, MUJOCO_GL=candidate, PYOPENGL_PLATFORM=candidate)
    done = subprocess.run([str(PG_PY), "-c", RENDER], env=probe_env, capture_output=True, text=True)
    if done.returncode != 0 and candidate == "osmesa" and os.geteuid() == 0 and shutil.which("apt-get"):
        subprocess.run("apt-get -qq update && apt-get -qq install -y libosmesa6", shell=True, check=False)
        done = subprocess.run([str(PG_PY), "-c", RENDER], env=probe_env, capture_output=True, text=True)
    if done.returncode == 0:
        backend = candidate
        break
    print(f"MUJOCO_GL={candidate} does not work here:", done.stderr.strip().splitlines()[-1:])
if backend is None:
    raise RuntimeError("No renderer works: neither EGL nor OSMesa.")
print("renderer:", backend)

RUN_DIR = OUT / "eval"
shutil.rmtree(RUN_DIR, ignore_errors=True)
RUN_DIR.mkdir(parents=True)
port_file = RUN_DIR / "serve.port"
server_env = dict(LESSON_ENV, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="0" if ON_GPU else "")
client_env = dict(LESSON_ENV, MUJOCO_GL=backend, PYOPENGL_PLATFORM=backend, MKL_CBWR="COMPATIBLE",
                  ATEN_CPU_CAPABILITY="default", OMP_NUM_THREADS="2")
t = time.time()
with open(RUN_DIR / "serve.log", "w") as serve_log:
    server = subprocess.Popen([str(SERVE_PY), "-m", "vla.sagevla_a2.serve", "--checkpoint", str(MODEL), "--port-file",
                               str(port_file), "--device", server_info["device"], "--dtype", server_info["dtype"]],
                              cwd=WORK, env=server_env, stdout=serve_log, stderr=subprocess.STDOUT)
client = subprocess.Popen([str(PG_PY), "-m", "vla.sagevla_a2.evaluate", "--port-file", str(port_file),
                           "--out", str(RUN_DIR / "episodes.json"), "--per-goal", str(per_goal), "--sets", *SETS,
                           "--reasoning", "none", "--videos", "1", "--wait", "1800"],
                          cwd=WORK, env=client_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
with open(RUN_DIR / "client.log", "w") as client_log:
    for line in client.stdout:
        client_log.write(line)
        client_log.flush()
        if line.startswith("[eval]"):
            print(line[:220], end="" if line.endswith("\n") else "\n", flush=True)
client_status = client.wait()
try:
    server_status = server.wait(timeout=120)
except subprocess.TimeoutExpired:
    server.kill()
    server_status = "killed"
TIMES["episodes_s"] = round(time.time() - t, 1)
print((RUN_DIR / "serve.log").read_text().strip().splitlines()[-1])
if client_status != 0 or server_status != 0:
    print((RUN_DIR / "client.log").read_text()[-3000:], (RUN_DIR / "serve.log").read_text()[-3000:])
    raise RuntimeError(f"client exit status {client_status}, server exit status {server_status}")
'''

RESULT_TEXT = r"""
## 5. Result and comparison with the cluster run

Each row compares one episode with the cluster run on 4 x H200. Both use the same seed and instruction.
An equal outcome is likely, but not certain. Another GPU type and another float type change the numbers a little. A closed loop can make a small difference larger.
"""

RESULT = r'''
from IPython.display import Markdown, display

REFERENCE = json.loads(__REFERENCE__)
this = json.loads((RUN_DIR / "episodes.json").read_text())
rows, same, with_reference = [], 0, 0
for e in this["episodes"]:
    ref = REFERENCE["episodes"].get(f"{e['set']}/{e['episode']}")
    agree = ref is not None and ref["success"] == e["success"]
    same += agree
    with_reference += ref is not None
    chunk_ms = 1000 * sum(e["chunk_seconds"]) / max(1, len(e["chunk_seconds"]))
    rows.append(f"| {e['set']} | {e['episode']} | {e['goal']} | {e['seed']} | {e['success']} | {e['dist'][e['goal']]:.3f} | "
                f"{ref['success'] if ref else '-'} | {ref['dist'] if ref else '-'} | {chunk_ms:.0f} |")
summary = {"server": this["server"], "device": server_info, "renderer": backend, "plan": {"per_goal": per_goal, "sets": SETS},
           "episodes": len(this["episodes"]), "success": sum(e["success"] for e in this["episodes"]),
           "same_outcome_as_cluster": same, "with_reference": with_reference, "times_s": dict(TIMES, total_s=round(time.time() - T0, 1)),
           "server_last_line": (RUN_DIR / "serve.log").read_text().strip().splitlines()[-1],
           "user_is_root": os.geteuid() == 0, "env_user": os.environ.get("USER"), "cpu": platform.processor() or platform.machine(), "cores": os.cpu_count()}
(OUT / "run_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
display(Markdown("\n".join(["| set | episode | goal | seed | success | distance (m) | cluster success | cluster distance (m) | ms per chunk |",
                            "|---|---|---|---|---|---|---|---|---|", *rows])))
print(json.dumps({k: summary[k] for k in ("episodes", "success", "same_outcome_as_cluster", "times_s")}, indent=1))
'''

FRAMES = r'''
# The side camera of the first episode: 6 frames from start to end.
import numpy as np
from PIL import Image
frames = np.load(RUN_DIR / "episodes.frames.npz")
key = sorted(frames.files)[0]
clip = frames[key]
picks = np.linspace(0, len(clip) - 1, 6).astype(int)
strip = Image.fromarray(np.concatenate([clip[i] for i in picks], axis=1))
strip.save(OUT / "first_episode_side.png")
display(strip)
print(key, "frames", [int(i) for i in picks])
'''

CLOSING = r"""
## 6. Licenses and sources

| Part | Source | License |
|---|---|---|
| The lesson files in this notebook | `anatolicvs/intelligentmachinevision`, `vla/sagevla_a2/`, `vla/nemotron_vla/` and their helper files | Apache-2.0 |
| SageVLA-A2 code | `Sage-PhysicalAI/SageVLA-A-series` at `__COMMIT__`, cloned at run time | CC BY-NC-SA 4.0, Shanghai AI Laboratory |
| The fine-tuned checkpoint | `__HUB__` (a derivative of `InternRobotics/SageVLA-A2-base`) | CC BY-NC-SA 4.0 |
| Qwen3.5-4B, FAST, IBQ tokenizer | Hugging Face, pinned revisions | Apache-2.0 |
| MuJoCo Playground, SO-101 model files | `google-deepmind/mujoco_playground`, `google-deepmind/mujoco_menagerie` | Apache-2.0 |

The notebook downloads each third-party part from its own source. It holds no copy of third-party code.
No commercial use: the SageVLA-A2 code and weights forbid it.
__LOCAL_TEST__
"""


def local_test_text() -> str:
    if not PROOF.exists():
        return ""
    proof = json.loads(PROOF.read_text())
    lines = ["", "## 7. Local test of this notebook", "",
             "We ran this notebook with `jupyter nbconvert --execute` before the upload. Source: `proof/proof.json`.", "",
             "| Run | Device | Float type | USER | Episodes | Success | Same outcome as the cluster run | "
             "ms per chunk | All cells (min) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in proof["runs"]:
        lines.append(f"| {r['name']} | {r['device']} | {r['dtype']} | {r['env_user']} | {r['episodes']} | {r['success']} | "
                     f"{r['same_outcome']} | {r['ms_per_chunk']} | {r['minutes']} |")
    lines += ["", proof.get("note", "")]
    return "\n".join(lines)


def reference_literal() -> str:
    data = json.loads(REFERENCE.read_text()) if REFERENCE.exists() else {"episodes": {}}
    return repr(json.dumps(data, separators=(",", ":")))


def plan_text() -> str:
    return "2 episodes for each goal with the training instructions on a GPU (1 on the CPU), reasoning off"


def writefile(path: str) -> tuple[str, str]:
    return "code", f"%%writefile {SOURCE_FOLDER}/{path}\n" + (REPO / path).read_text()


def cells() -> list[tuple[str, str]]:
    pins = pins_literal()
    hub = f"{pins['hub']['repo']}@{pins['hub']['revision'][:8]}"
    settings = SETTINGS.replace("__SOURCE__", SOURCE_FOLDER).replace("__PINS__", json.dumps(pins, indent=1))
    install = "SERVE_REQUIREMENTS = " + repr(serve_requirements()) + "\n" + INSTALL
    out = [("markdown", INTRO.replace("__HUB__", hub).replace("__PLAN__", plan_text())), ("code", settings),
           ("markdown", ENV_TEXT), ("code", install), ("markdown", CODE_TEXT),
           ("code", MAKEDIRS.replace("__FILES__", json.dumps([p for p in CARRIED]))),
           *[writefile(path) for path in CARRIED if (REPO / path).read_text()],
           ("code", "for path in " + json.dumps([p for p in CARRIED if not (REPO / p).read_text()])
            + ":  # empty files\n    (SRC / path).write_text(\"\")\n" + SCHEMA),
           ("markdown", DOWNLOAD_TEXT), ("code", DOWNLOAD), ("markdown", RUN_TEXT),
           ("code", RUN.replace("__NEED_GB__", json.dumps(NEED_GB))),
           ("markdown", RESULT_TEXT), ("code", RESULT.replace("__REFERENCE__", reference_literal())), ("code", FRAMES),
           ("markdown", CLOSING.replace("__COMMIT__", pins["upstream"]["commit"][:7]).replace("__HUB__", hub)
            .replace("__LOCAL_TEST__", local_test_text()))]
    return [(kind, text.strip("\n") + ("\n" if text.startswith("%%writefile") else "")) for kind, text in out]


def build() -> dict:
    notebook_cells = []
    for index, (kind, text) in enumerate(cells()):
        cell = {"cell_type": kind, "id": f"cell-{index:02d}", "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
            if text.startswith("%%writefile"):
                cell["metadata"] = {"jupyter": {"source_hidden": True}, "_kg_hide-input": True}
        notebook_cells.append(cell)
    return {"cells": notebook_cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def kernel_metadata() -> dict:
    return {"id": f"{KAGGLE_USER}/{SLUG}", "title": TITLE, "code_file": f"{SLUG}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
            "enable_internet": "true", "machine_shape": "NvidiaTeslaT4", "dataset_sources": [],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}


def outputs() -> dict[str, str]:
    return {f"{SLUG}.ipynb": json.dumps(build(), indent=1, ensure_ascii=False) + "\n",
            "kernel-metadata.json": json.dumps(kernel_metadata(), indent=2) + "\n"}


def carried_files(path: pathlib.Path) -> dict[str, str]:
    carried = {}
    for cell in json.loads(path.read_text())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith("%%writefile"):
            first, _, body = source.partition("\n")
            carried[first.split(f"{SOURCE_FOLDER}/", 1)[1].strip()] = body
    return carried


def stale_files(path: pathlib.Path | None = None) -> list[str]:
    path = path or NOTEBOOKS / f"{SLUG}.ipynb"
    if not path.exists():
        return ["(no notebook)"]
    carried = carried_files(path)
    return [f for f in CARRIED if (REPO / f).read_text() and carried.get(f) != (REPO / f).read_text()]


def markdown() -> str:
    return "\n\n".join(text for kind, text in cells() if kind == "markdown") + "\n"


def write_reference(run: pathlib.Path) -> dict:
    """Per-episode outcome of reasoning mode `none` of a lesson run (eval/shard_*.json), keyed set/episode."""
    episodes = {}
    for shard in sorted((run / "eval").glob("shard_*.json")):
        for e in json.loads(shard.read_text())["episodes"]:
            if e["reasoning"] == "none":
                episodes[f"{e['set']}/{e['episode']}"] = {"goal": e["goal"], "seed": e["seed"], "success": bool(e["success"]),
                                                          "dist": round(e["dist"][e["goal"]], 4)}
    data = {"what": "Outcome of each episode of the cluster run, reasoning none (vla/sagevla_a2 eval stage).",
            "run": run.name, "episodes": dict(sorted(episodes.items()))}
    REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    REFERENCE.write_text(json.dumps(data, indent=1) + "\n")
    return data


def collect(folders: list[str], note: str) -> dict:
    runs = []
    for folder in map(pathlib.Path, folders):
        s = json.loads((folder / "svla_out/run_summary.json").read_text())
        meta = json.loads((folder / "run_meta.json").read_text())
        ep = json.loads((folder / "svla_out/eval/episodes.json").read_text())["episodes"]
        chunks = [x for e in ep for x in e["chunk_seconds"]]
        runs.append({"name": meta["name"], "device": s["device"]["gpu"] or "CPU", "dtype": s["device"]["dtype"],
                     "user_is_root": s["user_is_root"], "env_user": "root" if s.get("env_user") == "root" else "not root",
                     "episodes": s["episodes"], "success": s["success"],
                     "same_outcome": f"{s['same_outcome_as_cluster']}/{s.get('with_reference', s['episodes'])}",
                     "ms_per_chunk": round(1000 * sum(chunks) / max(1, len(chunks))),
                     "minutes": round(meta["wall_s"] / 60, 1), "times_s": s["times_s"],
                     "server_last_line": s.get("server_last_line", "")})
    out = {"what": "Local runs of the notebook with jupyter nbconvert --execute", "note": note, "runs": runs}
    PROOF.parent.mkdir(parents=True, exist_ok=True)
    PROOF.write_text(json.dumps(out, indent=1) + "\n")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--markdown", type=pathlib.Path)
    parser.add_argument("--reference", type=pathlib.Path, help="a lesson run folder with eval/shard_*.json")
    parser.add_argument("--collect", nargs="+", help="folders of executed runs (run_meta.json, svla_out/)")
    parser.add_argument("--note", default="")
    parser.add_argument("--hub", type=pathlib.Path, help="the staged Hugging Face folder (SHA256SUMS)")
    parser.add_argument("--revision", default="main", help="with --hub: the commit of the uploaded repository")
    args = parser.parse_args()
    if args.hub:
        print(f"[build] {HUB}: {json.dumps(write_hub(args.hub, args.revision))}")
    if args.reference:
        data = write_reference(args.reference)
        print(f"[build] {REFERENCE}: {len(data['episodes'])} episodes")
    if args.collect:
        print(json.dumps(collect(args.collect, args.note), indent=1))
    if args.markdown:
        args.markdown.write_text(markdown())
        return 0
    files = outputs()
    if args.check:
        old = [name for name, text in files.items() if not (NOTEBOOKS / name).exists()
               or (NOTEBOOKS / name).read_text() != text]
        print(f"[build] old: {old}" if old else "[build] notebooks/ is up to date")
        return 1 if old else 0
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (NOTEBOOKS / name).write_text(text)
    print(f"[build] wrote {', '.join(files)} to {NOTEBOOKS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
