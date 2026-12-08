"""Build the Kaggle notebook that runs the public Nemotron-VLA SO-101 model again (ours).

    python vla/nemotron_vla/kaggle/build_kaggle.py                     # write notebooks/ (notebook, metadata)
    python vla/nemotron_vla/kaggle/build_kaggle.py --check             # exit 1 when notebooks/ is old
    python vla/nemotron_vla/kaggle/build_kaggle.py --stage DIR         # also write DIR/<slug>/ for `kaggle kernels push`
    python vla/nemotron_vla/kaggle/build_kaggle.py --markdown FILE     # the text cells, for the STE linter
    python vla/nemotron_vla/kaggle/build_kaggle.py --collect RUN ...   # proof/proof.json from executed runs

Run it from the repository root with Python 3.11 or newer and `packaging` (the pora environment has both).

The notebook carries the lesson files of vla/nemotron_vla/ unchanged in `%%writefile` cells, so it runs without a
clone of this repository. It does not carry third-party code: MuJoCo Playground, the SO-101 model of MuJoCo Menagerie,
the RADIO code and the upstream models.py come from GitHub at pinned commits, each with a check.
The server environment gets the exact wheels of vla/nemotron_vla/env/uv.lock, each with its SHA-256 (serve_requirements).
The reference table is the per-episode outcome of the cluster run (reference/cluster_deploy_so101_state_centered.json).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import tomllib

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
NOTEBOOKS = HERE / "notebooks"
SLUG = "nemotron-vla-so101-reproduce"
TITLE = "Nemotron-VLA SO101 Reproduce"  # Kaggle makes the slug from the title: it must give the id
KAGGLE_USER = "aytacozkan"
SOURCE_FOLDER = "lesson_src"
LOCK = REPO / "vla/nemotron_vla/env/uv.lock"
REFERENCE = HERE / "reference/cluster_deploy_so101_state_centered.json"
PROOF = HERE / "proof/proof.json"

# The files that the notebook writes, unchanged, in this order. Only what the evaluation needs:
# the server (serve.py, policy.py and its imports) and the client (so101_sim.py with sim2sim_eval.py).
CARRIED = (
    "vla/nemotron_vla/__init__.py",
    "vla/nemotron_vla/pins.py",
    "vla/nemotron_vla/data.py",
    "vla/nemotron_vla/wire.py",
    "vla/nemotron_vla/fetch.py",
    "vla/nemotron_vla/upstream.py",
    "vla/nemotron_vla/hub.py",
    "vla/nemotron_vla/encoders.py",
    "vla/nemotron_vla/policy.py",
    "vla/nemotron_vla/serve.py",
    "tools/playground_compat.py",
    "tools/sim2sim_eval.py",
    "vla/nemotron_vla/so101_sim.py",
    "vla/nemotron_vla/kaggle/deploy_subset.py",
)

# Pins that the notebook checks. The lesson pins (RADIO, Playground, upstream commit) stay in the carried pins.py.
HUB = {
    "repo": "anatolicvs/nemotron-vla-so101-metaworld",
    "revision": "b5c5c6ade1ddf2b870e3676f34035a20e9c4a4de",
    "folder": "so101_state_centered",
    # model.safetensors: the SHA-256 table of the model card (README.md) at this revision.
    # config.json: not in the model card; SHA-256 of the file at this revision (sha256sum, 2026-12-08).
    "sha256": {"so101_state_centered/model.safetensors":
               "efe65b3d7fda37c7c97c7e600d49828700b9e69627f53d3f4d9453eb2e6cec95",
               "so101_state_centered/config.json":
               "4c8b3e64008d8457a0549d6d70b7976c2c56fa319733ff1ad5c07b68b375cacd"},
}
UPSTREAM = {"url": "https://github.com/keivalya/nemotron-vla.git",
            # SHA-256 of models.py at the commit of pins.py; config.json of the model stores the same value.
            "models_sha256": "4e6e2d63e1a83057d732fdc6987e05b6437147901f87cf8e316a8f4e969981f8"}
PLAYGROUND = {"url": "https://github.com/google-deepmind/mujoco_playground.git", "extra": "rl"}
# The menagerie commit that this repository records for third_party/mujoco_menagerie (git ls-tree HEAD).
MENAGERIE = {"url": "https://github.com/google-deepmind/mujoco_menagerie.git",
             "commit": "526cc497b73413ecd990200b926be9357c6e6b26", "folder": "robotstudio_so101",
             # fetch.tree_digest of robotstudio_so101/ (26 files) of the lesson install at this commit
             "tree_sha256": "157f2e4f819664f1ea648b4c8a1be04600315d5c67a2d864a9e1abdf15d02a84"}
UV_VERSION = "0.13.7"           # the uv of the lesson install (pixi exec uv --version)
PYTHON = "3.12.16"              # the Python of both lesson environments (ENV_MANIFEST of the lesson install)

# ---------------------------------------------------------------------------------------------------- serve wheels
# The server needs these packages and their dependencies. The versions and wheels come from the lesson uv.lock.
SERVE_ROOTS = ("torch", "torchvision", "numpy", "safetensors", "timm", "einops", "huggingface-hub", "pillow")
TARGET_ENV = {"sys_platform": "linux", "platform_system": "Linux", "platform_machine": "x86_64", "os_name": "posix",
              "implementation_name": "cpython", "platform_python_implementation": "CPython",
              "python_version": "3.12", "python_full_version": PYTHON, "platform_release": "", "platform_version": "",
              "implementation_version": PYTHON, "extra": ""}


def _supported_tags() -> list[str]:
    """Wheel tags for CPython 3.12 on x86-64 Linux with glibc 2.34 or newer, the most specific first."""
    from packaging import tags

    platforms = [f"manylinux_2_{minor}_x86_64" for minor in range(34, 4, -1)]
    platforms += ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"]
    out = list(tags.cpython_tags((3, 12), abis=["cp312", "abi3", "none"], platforms=platforms))
    out += list(tags.compatible_tags((3, 12), "cp312", platforms))
    return [str(t) for t in out]


def serve_requirements() -> list[tuple[str, str, str, str]]:
    """(name, version, wheel URL, sha256) for each package that the server needs, from the lesson uv.lock."""
    from packaging.markers import Marker
    from packaging.utils import canonicalize_name, parse_wheel_filename

    lock = tomllib.loads(LOCK.read_text())
    by_name: dict[str, list[dict]] = {}
    for pkg in lock["package"]:
        by_name.setdefault(canonicalize_name(pkg["name"]), []).append(pkg)

    def applies(marker: str | None) -> bool:
        return marker is None or Marker(marker).evaluate(TARGET_ENV)

    def entry(name: str, version: str | None) -> dict:
        found = [p for p in by_name[name] if version is None or p["version"] == version]
        found = [p for p in found if all(applies(m) for m in p.get("resolution-markers", [])[:1])] or found
        if len(found) != 1:
            raise SystemExit(f"[build] {name}: {len(found)} entries in uv.lock")
        return found[0]

    rank = {tag: i for i, tag in enumerate(_supported_tags())}
    chosen: dict[str, dict] = {}
    todo = [(canonicalize_name(n), None, ()) for n in SERVE_ROOTS]
    while todo:
        name, version, extras = todo.pop()
        pkg = entry(name, version)
        if name not in chosen:
            chosen[name] = pkg
        deps = list(pkg.get("dependencies", []))
        for extra in extras:
            deps += pkg.get("optional-dependencies", {}).get(extra, [])
        for dep in deps:
            if applies(dep.get("marker")):
                todo.append((canonicalize_name(dep["name"]), dep.get("version"), tuple(dep.get("extra", []))))
    out = []
    for name in sorted(chosen):
        pkg = chosen[name]
        best = None
        for wheel in pkg.get("wheels", []):
            filename = wheel["url"].rsplit("/", 1)[-1].replace("%2B", "+")
            score = min((rank.get(str(t), 10**9) for t in parse_wheel_filename(filename)[3]), default=10**9)
            if score < 10**9 and (best is None or score < best[0]):
                best = (score, wheel)
        if best is None:
            raise SystemExit(f"[build] {name} {pkg['version']}: no wheel for CPython 3.12 on x86-64 Linux")
        url, digest = best[1]["url"], best[1]["hash"]
        if not digest.startswith("sha256:"):
            raise SystemExit(f"[build] {name}: hash {digest!r} is not SHA-256")
        out.append((pkg["name"], pkg["version"], url, digest.split(":", 1)[1]))
    return out


def requirements_text() -> str:
    lines = ["# Server environment of the Nemotron-VLA notebook: the wheels of vla/nemotron_vla/env/uv.lock that the",
             "# server needs (build_kaggle.serve_requirements). Install with: uv pip install --no-deps --require-hashes",
             f"# CPython {PYTHON}, x86-64 Linux, glibc 2.34 or newer."]
    lines += [f"{name} @ {url} --hash=sha256:{digest}" for name, _version, url, digest in serve_requirements()]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------------- the cells
INTRO = r"""
# Nemotron-VLA on the SO-101 Arm: Run the Public Model Again

This notebook downloads our trained Nemotron-VLA policy from the Hugging Face Hub.
The policy drives a simulated SO-101 arm in MuJoCo: it lifts a cube and holds it at a goal.
The instruction names the goal: "... on the left" or "... on the right". No camera image shows the goal.
The notebook runs the first episodes of our evaluation plan again.
Then it compares each episode with the cluster run of the lesson.

| Item | Value |
|---|---|
| Model | [`anatolicvs/nemotron-vla-so101-metaworld`](https://huggingface.co/anatolicvs/nemotron-vla-so101-metaworld/tree/b5c5c6ade1ddf2b870e3676f34035a20e9c4a4de), folder `so101_state_centered/`, revision `b5c5c6a` |
| Cluster run (reference) | 40/40 episodes with the training instructions. 20/40 with new wordings: the cube goes to the left goal in all 40. |
| Plan with a GPU | 5 episodes for each goal with the training instructions, then 1 episode for each goal with new wordings |
| Plan without a GPU | 1 episode for each goal and each instruction set. RADIO on the CPU is slow. |
| Code | Our lesson `vla/nemotron_vla/` of [`anatolicvs/intelligentmachinevision`](https://github.com/anatolicvs/intelligentmachinevision). The notebook carries its files unchanged. |
| License of the code | Apache-2.0 |
| Simulator | MuJoCo Playground `997cf26`, task `SO101PickCube`, CPU MuJoCo; the SO-101 model of MuJoCo Menagerie `526cc49` |
| Accelerator | GPU T4. The server PyTorch has kernels for compute capability 7.0 and higher, thus not for the P100. Without a usable GPU, the notebook uses the CPU. |
| Internet | Necessary. The notebook installs packages and downloads the model files. |
| Disk | 18 GB in our test runs: two Python environments, a package cache and the model files. The notebook warns below 25 GB free. |

## How to run it

| Place | Steps |
|---|---|
| Kaggle | Select "Run All". With the GPU T4 accelerator, the notebook runs the GPU plan. |
| Linux x86-64 computer | Go to an empty folder. Run `jupyter nbconvert --to notebook --execute nemotron-vla-so101-reproduce.ipynb --output run.ipynb`. |

| Environment variable | Default | Effect |
|---|---|---|
| `NVLA_DEVICE` | `auto` | `cuda` or `cpu` sets the device of the policy. `auto` uses a GPU when PyTorch can use it. |
| `NVLA_TRAIN_PER_GOAL` | 5 (GPU), 1 (CPU) | Episodes for each goal with the training instructions. 20 runs the full plan of the lesson. |
| `NVLA_PARAPHRASE_PER_GOAL` | 1 | Episodes for each goal with new wordings. |
| `NVLA_WORK` | `/tmp/nvla` on Kaggle, else `nvla_work` | Folder for the environments and the model files |
| `NVLA_OUT` | `nvla_out` | Folder for the results, the logs and the video |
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
WORK = pathlib.Path(os.environ.get("NVLA_WORK") or ("/tmp/nvla" if ON_KAGGLE else "nvla_work")).resolve()
OUT = pathlib.Path(os.environ.get("NVLA_OUT") or "nvla_out").resolve()
SRC = pathlib.Path("__SOURCE__").resolve()          # the %%writefile cells write the lesson files here
DATA = WORK / "data"                                # NEMOTRON_VLA_ROOT of the lesson code: models and hub files
DEVICE = os.environ.get("NVLA_DEVICE", "auto")
TRAIN_PER_GOAL = os.environ.get("NVLA_TRAIN_PER_GOAL")
PARAPHRASE_PER_GOAL = int(os.environ.get("NVLA_PARAPHRASE_PER_GOAL", "1"))

PINS = __PINS__

for folder in (WORK, OUT, DATA):
    folder.mkdir(parents=True, exist_ok=True)
free_gb = shutil.disk_usage(WORK).free / 1e9
print(f"Python {platform.python_version()} on {platform.machine()}, {os.cpu_count()} cores; Kaggle: {ON_KAGGLE}")
print(f"work folder: {WORK} ({free_gb:.0f} GB free); output folder: {OUT}")
if free_gb < 25:
    print("WARNING: less than 25 GB free in the work folder. Set NVLA_WORK to a larger disk.")
'''

ENV_TEXT = r"""
## 1. Two Python environments

The simulator and the policy need two different PyTorch versions. Thus the notebook makes two environments, as the lesson does.
The client runs MuJoCo on the CPU. The server runs the VLA policy on the GPU, or on the CPU without a GPU.

| Environment | Packages | Source of the versions |
|---|---|---|
| Client | MuJoCo Playground `997cf26` with the extra `rl`: torch 2.15.0, MuJoCo, rsl-rl | `uv.lock` of Playground: `uv sync --frozen` |
| Server | torch 2.10.0 with CUDA 12.8, torchvision 0.25.0, timm 1.0.31, safetensors | `vla/nemotron_vla/env/uv.lock`: only the wheels of the server, each with its SHA-256 |

uv `0.13.7` installs Python `3.12.16` for both environments. The next cell writes the versions to `nvla_out/versions.json`.

| Step | Client: MuJoCo on the CPU | Server: the VLA policy |
|---|---|---|
| 1 | Builds the SO-101 scene and connects to `127.0.0.1` | Loads the model folder and RADIO, then waits |
| 2 | Sends `reset(instruction, seed)` | Selects the text vector and seeds the noise of the diffusion head |
| 3 | Renders the `side` and the `wrist_cam` images and sends them with the state | RADIO encodes the images. The diffusion head makes one action. |
| 4 | Steps MuJoCo with the action. Steps 3 and 4 repeat 300 times (6 s). | Sends the action back |
"""

INSTALL = r'''
ENV = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")}
ENV.update(PYTHONNOUSERSITE="1", UV_PYTHON_INSTALL_DIR=str(WORK / "uv_python"), UV_NO_PROGRESS="1", NO_COLOR="1",
           UV_CACHE_DIR=os.environ.get("UV_CACHE_DIR") or str(WORK / "uv_cache"))


def run(args, cwd=None, env=None, capture=False, show=True):
    """Run one command and return its standard output. Print the end of its output when it fails."""
    if show:
        shown = ["<script>" if "\n" in str(a) else str(a).replace(str(WORK), "$WORK").replace(str(SRC), "lesson_src")
                 for a in args]
        print("$", " ".join(shown)[:300], flush=True)
    done = subprocess.run([str(a) for a in args], cwd=cwd, env=env or ENV, text=True, capture_output=True)
    if done.returncode != 0:
        print(done.stdout[-4000:], done.stderr[-4000:])
        raise RuntimeError(f"exit status {done.returncode}: {args[0]} {args[1] if len(args) > 1 else ''}")
    if not capture:
        lines = [line for line in done.stdout.splitlines() if line.strip()]
        print("\n".join(lines[-12:]) if lines else "", end="\n" if lines else "", flush=True)
    return done.stdout


def git_at(url, commit, dest, sparse=None, checkout=True):
    """Fetch one commit of a GitHub repository (depth 1). `sparse`: check out only this folder."""
    dest = pathlib.Path(dest)
    if (dest / ".git").is_dir() and run(["git", "-C", dest, "rev-parse", "FETCH_HEAD"], capture=True, show=False).strip() == commit:
        return
    shutil.rmtree(dest, ignore_errors=True)
    run(["git", "init", "-q", dest])
    run(["git", "-C", dest, "remote", "add", "origin", url])
    if sparse:
        run(["git", "-C", dest, "sparse-checkout", "set", sparse])
    extra = [] if checkout else ["--filter=blob:none"]
    run(["git", "-C", dest, "fetch", "-q", "--depth", "1", *extra, "origin", commit])
    if checkout:
        run(["git", "-C", dest, "checkout", "-q", "FETCH_HEAD"])


t = time.time()
UV = WORK / "uv" / "bin" / "uv"
if not UV.exists():
    run([sys.executable, "-m", "pip", "install", "-q", "--no-warn-script-location", "--target", WORK / "uv",
         f"uv=={PINS['uv']}"], env=dict(ENV, PIP_DISABLE_PIP_VERSION_CHECK="1"))
print(run([UV, "--version"], capture=True).strip())

# Client: MuJoCo Playground at the commit of the lesson, with its own lock file.
PG = WORK / "playground_src"
git_at(PINS["playground"]["url"], PINS["playground"]["commit"], PG)
run([UV, "sync", "--frozen", "--managed-python", "--python", PINS["python"], "--extra", PINS["playground"]["extra"]],
    cwd=PG)
PG_PY = PG / ".venv" / "bin" / "python"

# The SO-101 model files. Playground reads them from <playground_src>/../mujoco_menagerie.
git_at(PINS["menagerie"]["url"], PINS["menagerie"]["commit"], WORK / "mujoco_menagerie", sparse=PINS["menagerie"]["folder"])

# Server: the exact wheels of the lesson lock file, each with its SHA-256.
SERVE_ENV = WORK / "serve_venv"
SERVE_PY = SERVE_ENV / "bin" / "python"
requirements = WORK / "serve-requirements.txt"
requirements.write_text(SERVE_REQUIREMENTS)
if not SERVE_PY.exists():
    run([UV, "venv", "-q", "--managed-python", "--python", PINS["python"], SERVE_ENV])
run([UV, "pip", "install", "-q", "--python", SERVE_PY, "--no-deps", "--require-hashes", "-r", requirements])
TIMES["install_s"] = round(time.time() - t, 1)
print(f"environments ready in {TIMES['install_s']} s")
'''

VERSIONS = r'''
versions = {}
for name, python in (("client", PG_PY), ("server", SERVE_PY)):
    listed = json.loads(run([UV, "pip", "list", "--format", "json", "--python", python], capture=True, show=False))
    versions[name] = {"python": run([python, "-c", "import platform; print(platform.python_version())"],
                                    capture=True, show=False).strip(), "packages": {p["name"]: p["version"] for p in listed}}
(OUT / "versions.json").write_text(json.dumps(versions, indent=1) + "\n")
KEY = ("torch", "torchvision", "mujoco", "mujoco-warp", "warp-lang", "numpy", "rsl-rl-lib", "timm", "safetensors",
       "huggingface-hub", "einops", "pillow", "pyopengl")
for name, record in versions.items():
    found = {k: v for k, v in record["packages"].items() if k.lower() in KEY}
    print(f"{name}: Python {record['python']}, {len(record['packages'])} packages:",
          ", ".join(f"{k} {v}" for k, v in sorted(found.items())))
'''

CODE_TEXT = r"""
## 2. The lesson code

The next cells write the files of the lesson to `lesson_src/`. Each file is the file of the repository, unchanged.
A test of the repository fails when a carried file differs from the repository file.
The notebook carries only our own code (Apache-2.0). Third-party code comes from its own source at run time.

| File | Process | Task |
|---|---|---|
| `pins.py` | both | Versions, hashes, seeds, goals and instructions |
| `data.py`, `wire.py` | both | Digests and Wilson intervals; the message format of the TCP link |
| `fetch.py`, `upstream.py` | server | Download and check RADIO; read `models.py` at the upstream commit |
| `hub.py`, `encoders.py`, `policy.py`, `serve.py` | server | Read the model folder; RADIO; the policy; the TCP server |
| `playground_compat.py`, `sim2sim_eval.py` | client | Fix two field names of Playground `997cf26`; build the task in CPU MuJoCo |
| `so101_sim.py` | client | The SO-101 scene with a fixed goal, one episode, the outcome |
| `kaggle/deploy_subset.py` | client | The first episodes of the evaluation plan, with a physics digest for each episode |
"""

MAKEDIRS = r'''
for path in __FILES__:
    (SRC / path).parent.mkdir(parents=True, exist_ok=True)
for path in __EMPTY__:          # empty files of the repository: a %%writefile cell cannot write an empty file
    (SRC / path).write_text("")
print("folders for the lesson code: ready")
'''

DOWNLOAD_TEXT = r"""
## 3. Download and check the model files

| File | Source | Check |
|---|---|---|
| `so101_state_centered/model.safetensors` | Hugging Face Hub, revision `b5c5c6a` | SHA-256 of the model card |
| `so101_state_centered/config.json` | Hugging Face Hub, revision `b5c5c6a` | SHA-256 of the file at this revision |
| RADIO v2.5-B weights, `radio-v2.5-b_half.pth.tar` | `nvidia/RADIO`, revision `10f0448` | Size and SHA-256 of `pins.py` |
| RADIO code | GitHub `NVlabs/RADIO`, commit `4ffaf15` | SHA-256 over all files, from `pins.py` |
| `models.py` of upstream | GitHub `keivalya/nemotron-vla`, commit `2221539` | SHA-256. `config.json` of the model holds the same value. |

The model file holds the text vectors of its four instructions.
Thus the notebook does not download Nemotron Nano 9B v2. The lesson needed it only to make the text vectors.
"""

DOWNLOAD = r'''
t = time.time()
LESSON_ENV = dict(ENV, PYTHONPATH=str(SRC), NEMOTRON_VLA_ROOT=str(DATA), PYTHONDONTWRITEBYTECODE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", HF_HOME=os.environ.get("HF_HOME") or str(WORK / "hf_home"))
FETCH = """
import hashlib, json, sys
from huggingface_hub import snapshot_download
from vla.nemotron_vla import fetch, pins
hub = json.loads(sys.argv[1])
folder = snapshot_download(hub["repo"], revision=hub["revision"], allow_patterns=[hub["folder"] + "/*"],
                           local_dir=str(pins.path("hub")))
for name, want in hub["sha256"].items():
    got = fetch.sha256_file(pins.path("hub", name))
    assert got == want, f"{name}: sha256 {got} != {want}"
    print(f"{name}: sha256 {got[:16]}... OK")
manifest = {"radio_code": fetch.fetch_radio_code(), "radio_weights": fetch.fetch_radio_weights(),
            # serve.py calls fetch.verify(). The text vectors are in the model file, so the list of Nemotron files is empty.
            "nemotron": {"path": "models/nemotron", "revision": pins.NEMOTRON["revision"], "files": {},
                         "note": "not downloaded: the model file holds the text vectors"}}
fetch.MANIFEST.write_text(json.dumps(manifest, indent=1) + "\\n")
fetch.verify()
print("RADIO code", manifest["radio_code"]["commit"][:12], "tree sha256", manifest["radio_code"]["tree_sha256"][:16], "OK")
print("RADIO weights", manifest["radio_weights"]["size"], "bytes, sha256", manifest["radio_weights"]["sha256"][:16], "OK")
"""
run([SERVE_PY, "-c", FETCH, json.dumps(PINS["hub"])], env=LESSON_ENV)

# models.py of upstream: one commit of GitHub, read with `git show` by upstream.py.
UPSTREAM_DIR = SRC / "third_party" / "nemotron-vla"
git_at(PINS["upstream"]["url"], PINS["upstream"]["commit"], UPSTREAM_DIR, checkout=False)
CHECK_UPSTREAM = """
import json, sys
from vla.nemotron_vla import upstream
want = sys.argv[1]
got = upstream.models().SOURCE_SHA256
config = json.load(open(sys.argv[2]))
assert got == want == config["upstream_models_sha256"], (got, want, config["upstream_models_sha256"])
print("upstream models.py sha256", got[:16], "... OK, equal to config.json")
"""
run([SERVE_PY, "-c", CHECK_UPSTREAM, PINS["upstream"]["models_sha256"],
     DATA / "hub" / PINS["hub"]["folder"] / "config.json"], env=LESSON_ENV)
tree = run([PG_PY, "-c", "import sys, pathlib; sys.path.insert(0, sys.argv[1]); from vla.nemotron_vla import fetch; "
            "print(fetch.tree_digest(pathlib.Path(sys.argv[2])))", SRC, WORK / "mujoco_menagerie" /
            PINS["menagerie"]["folder"]], env=dict(ENV, PYTHONDONTWRITEBYTECODE="1"), capture=True).strip()
assert tree == PINS["menagerie"]["tree_sha256"], f"menagerie tree {tree} != {PINS['menagerie']['tree_sha256']}"
print("menagerie", PINS["menagerie"]["folder"], "tree sha256", tree[:16], "... OK")
TIMES["download_s"] = round(time.time() - t, 1)
print(f"downloads and checks: {TIMES['download_s']} s")
'''

TEXT_PROBLEM = r"""
## 4. The left-right problem in the text vectors

Nemotron gives one text vector for each instruction: the mean of its last hidden states over the tokens.
The left and the right training instruction differ in one word. Thus their text vectors are almost equal.
The model `so101_state` used the vectors as Nemotron gives them. It picked the goal side by chance: 22/40.

The model of this notebook, `so101_state_centered`, subtracts the mean of the two training vectors.
Then the two training vectors are $+d/2$ and $-d/2$. Only the side remains in them.
The next cell computes the numbers from the downloaded file: `text_emb` holds the centered vectors, `text_center` the mean.
"""

TEXT_CHECK = r'''
VECTORS = """
import json, sys
import numpy as np
from safetensors.numpy import load_file
folder = sys.argv[1]
config = json.load(open(folder + "/config.json"))
arrays = load_file(folder + "/model.safetensors")
centered, center = arrays["text_emb"], arrays["text_center"]
raw = centered + center
cosine = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
side = (centered[0] - centered[1]) / np.linalg.norm(centered[0] - centered[1])   # unit vector: right -> left
rows = []
for i, text in enumerate(config["texts"]):
    length = float(np.linalg.norm(centered[i]))
    along = float(centered[i] @ side)
    rows.append({"text": text, "length": length, "along_left": along, "across": float(np.sqrt(max(length**2 - along**2, 0)))})
print(json.dumps({"cosine_raw_left_right": cosine(raw[0], raw[1]), "cosine_raw_left_paraphrase_left": cosine(raw[0], raw[2]),
                  "rows": rows}))
"""
stats = json.loads(run([SERVE_PY, "-c", VECTORS, DATA / "hub" / PINS["hub"]["folder"]], env=LESSON_ENV,
                       capture=True).strip().splitlines()[-1])
print(f"cosine of the raw text vectors, left and right training instruction: {stats['cosine_raw_left_right']:.4f}")
print(f"cosine of the raw text vectors, two wordings of 'left':            {stats['cosine_raw_left_paraphrase_left']:.4f}")
print(f"\n{'instruction':50s} {'length':>8s} {'along left':>11s} {'across':>8s}")
for row in stats["rows"]:
    print(f"{row['text']:50s} {row['length']:8.3f} {row['along_left']:+11.3f} {row['across']:8.3f}")
'''

TEXT_RESULT = r"""
What the numbers show:

1. The raw vectors of "left" and "right" have a cosine near 1. The two wordings of "left" differ more.
2. After centering, the two training vectors have the same length and opposite signs along the left-right direction.
   `text_proj` of the model is a linear layer and a LayerNorm. It scales this small difference to full size.
3. The new wordings have long vectors, and most of each vector is across the left-right direction.
   Along that direction, both are positive. Thus the policy reads both of them as "left".
"""

RUN_TEXT = r"""
## 5. Run the closed loop

The evaluation plan of the lesson uses the seeds 10000, 10001, 10002, ... The goals alternate: left, right, left, ...
`so101_sim.py deploy` runs 20 episodes for each goal with the training instructions, then 20 with new wordings.
This notebook runs the first episodes of both sets, in the same order, with the same code.

| Set | Instructions | Episodes (GPU plan) | Expected from the cluster run |
|---|---|---|---|
| `train` | "lift the cube and hold it on the left" or "... on the right" | 5 for each goal, seeds 10000 to 10009 | Success in each episode |
| `paraphrase` | "pick up the block and move it to the left side" or "... right side" | 1 for each goal, seeds 10000 and 10001 | The cube ends at the left goal both times |

Success: at the last of 300 steps, the cube centre is less than 5 cm from the named goal.
The next cell shows the reference rows of the cluster run. The cell after it starts the server and the client.
"""

REFERENCE_CELL = r'''
REFERENCE = json.loads(__REFERENCE__)
RUN_ON_GPU = None


def plan(train_per_goal, paraphrase_per_goal):
    """(set, episode index) of the episodes that the client runs, in its order."""
    return ([("train", i) for i in range(2 * train_per_goal)] +
            [("paraphrase", i) for i in range(2 * paraphrase_per_goal)])


def reference_row(set_name, index):
    return REFERENCE["instruction_sets"][set_name]["episodes"][index]


print(REFERENCE["source"])
print(f"\n{'set':10s} {'ep':>3s} {'goal':5s} {'seed':>5s} {'cube x, y, z (m)':>24s} {'dist':>6s} {'nearest':7s} success")
for set_name, index in plan(5, 1):
    r = reference_row(set_name, index)
    cube = ", ".join(f"{v:.4f}" for v in r["cube"])
    print(f"{set_name:10s} {index:3d} {r['goal']:5s} {r['seed']:5d} {cube:>24s} {r['dist'][r['goal']]:6.3f} "
          f"{r['nearest']:7s} {r['success']}")
'''

RUN = r'''
# 1. The device of the server. A GPU counts only when this PyTorch build can run a kernel on it.
PROBE = """
import hashlib, json, os, platform, torch
usable, name = False, None
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    try:
        usable = bool((torch.zeros(2, device="cuda") + 1).sum().item() == 2)
    except Exception:
        usable = False
device = os.environ["WANT"] if os.environ["WANT"] != "auto" else ("cuda" if usable else "cpu")
torch.manual_seed(10000)   # the first draws of the diffusion head in the first episode (models.py, sample)
noise = torch.cat([torch.randn(1, 6, device=device) for _ in range(21)]).cpu().numpy().tobytes()
cpu = next((line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")), platform.processor())
print(json.dumps({"torch": torch.__version__, "cuda_usable": usable, "gpu": name, "device": device, "cpu": cpu,
                  "noise_sha256": hashlib.sha256(noise).hexdigest()}))
"""
server_info = json.loads(run([SERVE_PY, "-c", PROBE], env=dict(LESSON_ENV, WANT=DEVICE), capture=True).splitlines()[-1])
RUN_ON_GPU = server_info["device"] == "cuda"
train_per_goal = int(TRAIN_PER_GOAL) if TRAIN_PER_GOAL else (5 if RUN_ON_GPU else 1)
print(json.dumps(server_info, indent=1))

# 2. The renderer of the client: EGL first; OSMesa when EGL fails (a machine without a GPU).
RENDER = """
import json, mujoco
model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 1"/><geom size=".1"/></worldbody></mujoco>')
renderer = mujoco.Renderer(model, 64, 64)
renderer.update_scene(mujoco.MjData(model))
image = renderer.render()
from OpenGL import GL
print(json.dumps({"renderer": GL.glGetString(GL.GL_RENDERER).decode(), "gl": GL.glGetString(GL.GL_VERSION).decode()}))
"""
render_info = None
for backend in ("egl", "osmesa"):
    probe_env = dict(ENV, MUJOCO_GL=backend, PYOPENGL_PLATFORM=backend)
    done = subprocess.run([str(PG_PY), "-c", RENDER], env=probe_env, capture_output=True, text=True)
    if done.returncode != 0 and backend == "osmesa" and os.geteuid() == 0 and shutil.which("apt-get"):
        print("OSMesa is missing: install libosmesa6 with apt-get")
        subprocess.run("apt-get -qq update && apt-get -qq install -y libosmesa6", shell=True, check=False)
        done = subprocess.run([str(PG_PY), "-c", RENDER], env=probe_env, capture_output=True, text=True)
    if done.returncode == 0:
        render_info = dict(json.loads(done.stdout.strip().splitlines()[-1]), backend=backend)
        break
    print(f"MUJOCO_GL={backend} does not work here:", done.stderr.strip().splitlines()[-1:])
if render_info is None:
    raise RuntimeError("No renderer works: neither EGL nor OSMesa.")
print(json.dumps(render_info, indent=1))

# 3. The server and the client, as the lesson pipeline runs them.
RUN_DIR = OUT / "deploy"
shutil.rmtree(RUN_DIR, ignore_errors=True)
RUN_DIR.mkdir(parents=True)
port_file = RUN_DIR / "serve.port"
CPU_SETTINGS = {"MKL_CBWR": "COMPATIBLE", "ATEN_CPU_CAPABILITY": "default"}   # as slurms/nemotron_vla.sh sets them
client_env = dict(LESSON_ENV, MUJOCO_GL=render_info["backend"], PYOPENGL_PLATFORM=render_info["backend"], **CPU_SETTINGS)
# On the GPU the server gets the settings of the lesson pipeline. On the CPU they would make RADIO very slow, so the
# CPU server runs without them: its numbers then depend on the CPU type (section 7).
server_env = dict(LESSON_ENV, CUBLAS_WORKSPACE_CONFIG=":4096:8", HF_HUB_OFFLINE="1",
                  **(CPU_SETTINGS if RUN_ON_GPU else {}))
t = time.time()
with open(RUN_DIR / "serve.log", "w") as serve_log:
    server = subprocess.Popen([str(SERVE_PY), "-m", "vla.nemotron_vla.serve", "--checkpoint",
                               str(DATA / "hub" / PINS["hub"]["folder"]), "--port-file", str(port_file),
                               "--device", server_info["device"]], cwd=WORK, env=server_env,
                              stdout=serve_log, stderr=subprocess.STDOUT)
client = subprocess.Popen([str(PG_PY), "-m", "vla.nemotron_vla.kaggle.deploy_subset", "--port-file", str(port_file),
                           "--out", str(RUN_DIR), "--train", str(train_per_goal),
                           "--paraphrase", str(PARAPHRASE_PER_GOAL), "--wait", "900"],
                          cwd=WORK, env=client_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
with open(RUN_DIR / "client.log", "w") as client_log:
    for line in client.stdout:
        client_log.write(line)
        client_log.flush()
        if line.startswith("[deploy]"):
            print(line, end="", flush=True)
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
print(f"server and client: {TIMES['episodes_s']} s")
'''

RESULT_TEXT = r"""
## 6. This run against the cluster run

For each episode the table gives the outcome of this run and of the cluster run.
"same outcome" means: the same success and the same nearer goal. "cube difference" is the largest difference of the three cube coordinates.
The cluster run stored the cube position with 4 decimals, so 0.0 mm means equal to 0.1 mm.
"""

RESULT = r'''
from IPython.display import Markdown, display

THIS = json.loads((RUN_DIR / "deploy.json").read_text())
rows, compared = [], []
for set_name, block in THIS["instruction_sets"].items():
    for r in block["episodes"]:
        ref = reference_row(set_name, r["episode"])
        assert (ref["goal"], ref["seed"], ref["instruction"]) == (r["goal"], r["seed"], r["instruction"])
        same = (r["success"], r["nearest"]) == (ref["success"], ref["nearest"])
        delta_mm = 1000 * max(abs(a - b) for a, b in zip(r["cube"], ref["cube"]))
        compared.append({"set": set_name, "episode": r["episode"], "goal": r["goal"], "seed": r["seed"],
                         "success": r["success"], "nearest": r["nearest"], "cube": r["cube"],
                         "reference_success": ref["success"], "reference_nearest": ref["nearest"],
                         "reference_cube": ref["cube"], "same_outcome": same, "cube_difference_mm": round(delta_mm, 1),
                         "physics_digest": r["physics_digest"], "seconds": r["seconds"]})
        rows.append(f"| {set_name} | {r['episode']} | {r['goal']} | {r['seed']} | {r['dist'][r['goal']]:.3f} | "
                    f"{r['nearest']} | {r['success']} | {ref['dist'][ref['goal']]:.3f} | {ref['nearest']} | "
                    f"{ref['success']} | {'yes' if same else '**no**'} | {delta_mm:.1f} |")
head = ("| set | episode | goal | seed | distance (m) | nearest | success | cluster: distance | cluster: nearest | "
        "cluster: success | same outcome | cube difference (mm) |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
display(Markdown(head + "\n".join(rows)))

summary = {}
for set_name, block in THIS["instruction_sets"].items():
    mine = [c for c in compared if c["set"] == set_name]
    summary[set_name] = {"episodes": len(mine), "success": sum(c["success"] for c in mine),
                         "cluster_success": sum(c["reference_success"] for c in mine),
                         "same_outcome": sum(c["same_outcome"] for c in mine),
                         "cube_equal_to_0.1_mm": sum(c["cube_difference_mm"] == 0.0 for c in mine),
                         "largest_cube_difference_mm": max(c["cube_difference_mm"] for c in mine),
                         "cube_at_left_goal": sum(c["nearest"] == "left" for c in mine)}
for set_name, s in summary.items():
    print(f"{set_name:10s} success {s['success']}/{s['episodes']} (cluster {s['cluster_success']}/{s['episodes']}); "
          f"same outcome {s['same_outcome']}/{s['episodes']}; cube equal to 0.1 mm {s['cube_equal_to_0.1_mm']}/"
          f"{s['episodes']}; largest cube difference {s['largest_cube_difference_mm']} mm; "
          f"cube at the left goal {s['cube_at_left_goal']}/{s['episodes']}")
(OUT / "comparison.json").write_text(json.dumps({"summary": summary, "episodes": compared}, indent=1) + "\n")
'''

VIDEO_TEXT = r"""
## 7. The video

The video shows the `side` camera of three episodes of this run, at one third of the frames.
Left: the training instruction names the left goal. Middle: it names the right goal.
Right: a new wording names the right goal, but the cube goes to the left goal.
The goal marker is invisible. Only the instruction tells the policy where the goal is.
"""

VIDEO = r'''
import numpy as np
from IPython.display import Image as ShowImage
from PIL import Image, ImageDraw

with np.load(RUN_DIR / "frames.npz") as frames:
    panels = [(key, label) for key, label in (("train_left_side", "train: left"), ("train_right_side", "train: right"),
                                             ("paraphrase_right_side", "new wording: right"))
              if key in frames.files]
    clips = [frames[key][::3] for key, _ in panels]
n = min(len(c) for c in clips)
pictures = []
for i in range(n):
    canvas = Image.new("RGB", (224 * len(clips), 244), "white")
    draw = ImageDraw.Draw(canvas)
    for j, ((_, label), clip) in enumerate(zip(panels, clips)):
        canvas.paste(Image.fromarray(clip[i]), (224 * j, 20))
        draw.text((224 * j + 6, 4), label, fill="black")
    pictures.append(canvas)
gif = OUT / "so101_state_centered.gif"
pictures[0].save(gif, save_all=True, append_images=pictures[1:], duration=60, loop=0, optimize=True)
print(f"{gif.name}: {n} pictures, {gif.stat().st_size / 1e6:.1f} MB")
ShowImage(filename=str(gif))
'''

DIFF_TEXT = r"""
## 8. What can differ from the cluster run

The cluster run used one NVIDIA H200 NVL GPU and an AMD EPYC 9555 CPU. EGL used the NVIDIA driver.
Each difference below can change the numbers of an episode. A closed loop can make a small difference larger.
This notebook prints the GPU, the OpenGL renderer and a SHA-256 of the first noise draws.
These facts help you find the cause of a difference.
Section 10 gives the results of our test runs of this notebook.

| Source | Effect | Our test runs |
|---|---|---|
| GPU type | Another GPU type rounds the RADIO and policy arithmetic differently. | On an H200 NVL GPU, all 80 cube positions of the full plan were equal to the cluster run. On V100 and A100 GPUs, they differed by some millimetres. In the full plan on an A100 GPU, 79 of 80 outcomes were equal. |
| Noise generator | The diffusion head of the policy draws its noise from the PyTorch generator of the device. | The SHA-256 of the first noise draws was equal on V100, A100 and H200 GPUs. On the CPU it was different. |
| No GPU | RADIO and the policy run on the CPU. The CPU rounds differently and has its own noise generator. | The outcomes of the few CPU episodes were equal. |
| CPU type | MKL and the vectorized ATen kernels pick a code path for each instruction set. Then the physics differs. | The client sets `MKL_CBWR=COMPATIBLE` and `ATEN_CPU_CAPABILITY=default` (lesson section 11.2). |
| Renderer | EGL on a GPU, and Mesa on a CPU, draw slightly different pixels. Then RADIO sees other images. | On A100 GPUs, EGL did not repeat the image of the wrist camera bit for bit. Thus some episodes changed from run to run. On the H200 NVL and with Mesa on the CPU, all runs repeated bit for bit. |
| Packages | Another version of PyTorch or MuJoCo can change the numbers. | The notebook installs the versions of the two lock files. |
| Earlier episodes | The client runs all episodes in one scene, as the lesson does. | The notebook runs the episodes in the order of the lesson. |

The next cell writes the facts of this run to `nvla_out/run_summary.json`.
"""

SUMMARY = r'''
TIMES["total_s"] = round(time.time() - T0, 1)
run_summary = {"device": server_info["device"], "gpu": server_info["gpu"], "cpu": server_info["cpu"],
               "cores": os.cpu_count(), "renderer": render_info["renderer"], "render_backend": render_info["backend"],
               "server_torch": server_info["torch"], "noise_sha256": server_info["noise_sha256"],
               "kaggle": ON_KAGGLE, "user_is_root": os.geteuid() == 0, "python_kernel": platform.python_version(),
               "plan": {"train_per_goal": train_per_goal, "paraphrase_per_goal": PARAPHRASE_PER_GOAL},
               "times_s": TIMES, "summary": summary,
               "server_ms_per_action": (RUN_DIR / "serve.log").read_text().strip().splitlines()[-1]}
(OUT / "run_summary.json").write_text(json.dumps(run_summary, indent=1) + "\n")
print(json.dumps(run_summary, indent=1))
print("\nthis run reproduces the outcomes of the cluster run:",
      all(s["same_outcome"] == s["episodes"] for s in summary.values()))
'''

CLOSING = r"""
## 9. Licenses and sources

| Part | Source | License |
|---|---|---|
| The lesson files in this notebook | `anatolicvs/intelligentmachinevision`, `vla/nemotron_vla/` and `tools/` | Apache-2.0 |
| The VLA weights `so101_state_centered/` | `anatolicvs/nemotron-vla-so101-metaworld` | Research or evaluation only: they need RADIO (`LICENSE.md` of the model) |
| The text vectors in the model file | NVIDIA Nemotron Nano 9B v2 | NVIDIA Open Model License |
| RADIO v2.5-B code and weights | `NVlabs/RADIO` `4ffaf15`, `nvidia/RADIO` `10f0448` | NVIDIA Source Code License for RADIO: non-commercial use |
| `models.py`: the `NemotronVLA` network | `keivalya/nemotron-vla` `2221539` | MIT |
| MuJoCo Playground | `google-deepmind/mujoco_playground` `997cf26` | Apache-2.0 |
| SO-101 model files | `google-deepmind/mujoco_menagerie` `526cc49`, `robotstudio_so101` | Apache-2.0 |

The notebook downloads each third-party part from its own source. It holds no copy of third-party code.
All results come from simulation. No physical robot ran this policy.
__LOCAL_TEST__
"""


def pins_literal() -> str:
    pins = {"uv": UV_VERSION, "python": PYTHON, "hub": HUB,
            "upstream": dict(UPSTREAM, commit=_lesson_pin("UPSTREAM_COMMIT")),
            "playground": dict(PLAYGROUND, commit=_lesson_pin("PLAYGROUND_COMMIT")), "menagerie": MENAGERIE}
    return json.dumps(pins, indent=1)


def _lesson_pin(name: str) -> str:
    match = re.search(rf'^{name} = "([0-9a-f]{{40}})"', (REPO / "vla/nemotron_vla/pins.py").read_text(), re.M)
    if not match:
        raise SystemExit(f"[build] {name} not found in vla/nemotron_vla/pins.py")
    return match.group(1)


def local_test_text() -> str:
    """The table of the local test runs, from proof/proof.json (empty before the first --collect)."""
    if not PROOF.exists():
        return ""
    proof = json.loads(PROOF.read_text())
    lines = ["", "## 10. Local test of this notebook", "",
             "We ran this notebook with `jupyter nbconvert --execute` before the upload. Source: `proof/proof.json`.", "",
             "| Run | Device | Renderer | Noise SHA-256 | Plan (train, new wording) | Same outcome as the cluster run | "
             "Cube equal to 0.1 mm | All cells (min) |",
             "|---|---|---|---|---|---|---|---|"]
    for run in proof["runs"]:
        s = run["summary"]
        same = " + ".join(f"{s[k]['same_outcome']}/{s[k]['episodes']}" for k in ("train", "paraphrase") if k in s)
        equal = " + ".join(f"{s[k]['cube_equal_to_0.1_mm']}/{s[k]['episodes']}" for k in ("train", "paraphrase") if k in s)
        lines.append(f"| {run['name']} | {run['device_label']} | {run['renderer_label']} | {run['noise_sha256'][:12]} | "
                     f"{run['plan']['train_per_goal']}, {run['plan']['paraphrase_per_goal']} | {same} | {equal} | "
                     f"{run['minutes']} |")
    lines += ["", "The runs of one Slurm job ran at the same time on one machine and shared its CPU cores. "
              "Thus the minutes are longer than for one run alone. The run `gpu_dev_warm_cache` used installed environments.",
              "", "The physics digest of an episode is the SHA-256 of all its observations and actions. "
              "For each device and renderer, the list counts the episodes with an equal digest in all runs:", ""]
    for group in proof.get("repeat_groups", []):
        differing = f" (differ: {', '.join(group['differing'])})" if group["differing"] else ""
        lines.append(f"- {group['device']}, {group['renderer']}: {len(group['runs'])} runs, "
                     f"{group['equal_in_all_runs']}/{group['common_episodes']} episodes equal{differing}")
    return "\n".join(lines)


def empty_files() -> list[str]:
    return [path for path in CARRIED if not (REPO / path).read_text()]


def writefile(path: str) -> tuple[str, str]:
    return "code", f"%%writefile {SOURCE_FOLDER}/{path}\n" + (REPO / path).read_text()


def reference_literal() -> str:
    reference = json.loads(REFERENCE.read_text())
    return repr(json.dumps(reference, separators=(",", ":")))


def cells() -> list[tuple[str, str]]:
    settings = SETTINGS.replace("__SOURCE__", SOURCE_FOLDER).replace("__PINS__", pins_literal())
    install = "SERVE_REQUIREMENTS = " + repr(requirements_text()) + "\n" + INSTALL
    out = [("markdown", INTRO), ("code", settings), ("markdown", ENV_TEXT), ("code", install), ("code", VERSIONS),
           ("markdown", CODE_TEXT), ("code", MAKEDIRS.replace("__FILES__", json.dumps(list(CARRIED)))
                                     .replace("__EMPTY__", json.dumps(empty_files()))),
           *[writefile(path) for path in CARRIED if path not in empty_files()],
           ("markdown", DOWNLOAD_TEXT), ("code", DOWNLOAD), ("markdown", TEXT_PROBLEM), ("code", TEXT_CHECK),
           ("markdown", TEXT_RESULT), ("markdown", RUN_TEXT),
           ("code", REFERENCE_CELL.replace("__REFERENCE__", reference_literal())), ("code", RUN),
           ("markdown", RESULT_TEXT), ("code", RESULT), ("markdown", VIDEO_TEXT), ("code", VIDEO),
           ("markdown", DIFF_TEXT), ("code", SUMMARY), ("markdown", CLOSING.replace("__LOCAL_TEST__", local_test_text()))]
    return [(kind, text.strip("\n") + ("\n" if text.startswith("%%writefile") else "")) for kind, text in out]


def build() -> dict:
    """The notebook as a dict in the nbformat 4 form, without outputs."""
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
    """kernel-metadata.json of the Kaggle CLI: a public GPU notebook of the account, with internet."""
    return {"id": f"{KAGGLE_USER}/{SLUG}", "title": TITLE, "code_file": f"{SLUG}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": "false", "enable_gpu": "true", "enable_tpu": "false",
            "enable_internet": "true", "machine_shape": "NvidiaTeslaT4", "dataset_sources": [],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}


def outputs() -> dict[str, str]:
    """{file name in notebooks/: text}."""
    return {f"{SLUG}.ipynb": json.dumps(build(), indent=1, ensure_ascii=False) + "\n",
            "kernel-metadata.json": json.dumps(kernel_metadata(), indent=2) + "\n"}


def carried_files(path: pathlib.Path, empty: bool = False) -> dict[str, str]:
    """{repository path: text} of the %%writefile cells of a notebook file; with `empty`, also the empty files."""
    carried = {}
    for cell in json.loads(path.read_text())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith("%%writefile"):
            first, _, body = source.partition("\n")
            carried[first.split(f"{SOURCE_FOLDER}/", 1)[1].strip()] = body
        elif empty and cell["cell_type"] == "code" and "for path in" in source and "write_text(\"\")" in source:
            listed = re.search(r"^for path in (\[.*?\]):  +# empty files", source, re.M)
            carried.update({file: "" for file in json.loads(listed.group(1))} if listed else {})
    return carried


def stale_files(path: pathlib.Path | None = None) -> list[str]:
    """The carried files whose text in the notebook differs from the repository file. Empty: up to date."""
    path = path or NOTEBOOKS / f"{SLUG}.ipynb"
    if not path.exists():
        return ["(no notebook)"]
    carried = carried_files(path, empty=True)
    return [file for file in CARRIED if carried.get(file) != (REPO / file).read_text()]


def markdown() -> str:
    return "\n\n".join(text for kind, text in cells() if kind == "markdown") + "\n"


def collect(runs: list[str]) -> dict:
    """proof.json from executed runs: each RUN folder holds run.ipynb (executed) and nvla_out/."""
    out = {"what": "Local runs of the notebook with jupyter nbconvert --execute; numbers from nvla_out/ of each run.",
           "runs": []}
    for folder in map(pathlib.Path, runs):
        summary = json.loads((folder / "nvla_out/run_summary.json").read_text())
        comparison = json.loads((folder / "nvla_out/comparison.json").read_text())
        meta = json.loads((folder / "run_meta.json").read_text())
        out["runs"].append({
            "name": meta["name"], "slurm_job": meta.get("slurm_job"), "user_is_root": summary["user_is_root"],
            "device_label": summary["gpu"] if summary["device"] == "cuda" else f"CPU: {summary['cpu']}",
            "renderer_label": summary["renderer"], "render_backend": summary["render_backend"],
            "server_torch": summary["server_torch"], "noise_sha256": summary["noise_sha256"], "cpu": summary["cpu"],
            "cores": summary["cores"], "plan": summary["plan"], "times_s": summary["times_s"],
            "minutes": round(meta["wall_s"] / 60, 1), "wall_s": meta["wall_s"], "summary": summary["summary"],
            "server_ms_per_action": summary["server_ms_per_action"],
            "episodes": [{k: e[k] for k in ("set", "episode", "goal", "seed", "success", "nearest", "cube",
                                             "reference_cube", "same_outcome", "cube_difference_mm", "physics_digest",
                                             "seconds")} for e in comparison["episodes"]]})
    names = [run["name"] for run in out["runs"]]
    for run in out["runs"]:                      # the same run name in two jobs: add the job
        if names.count(run["name"]) > 1:
            run["name"] = f"{run['name']} (job {run['slurm_job']})"
    # Bit-for-bit repeat: runs on the same device and renderer, episodes (set, index) that all of them ran.
    groups = {}
    for run in out["runs"]:
        groups.setdefault((run["device_label"], run["renderer_label"]), []).append(run)
    out["repeat_groups"] = []
    for (device, renderer), runs_of_group in groups.items():
        if len(runs_of_group) < 2:
            continue
        digests = [{(e["set"], e["episode"]): e["physics_digest"] for e in run["episodes"]} for run in runs_of_group]
        common = sorted(set.intersection(*(set(d) for d in digests)))
        equal = [k for k in common if len({d[k] for d in digests}) == 1]
        out["repeat_groups"].append({"device": device, "renderer": renderer,
                                     "runs": [run["name"] for run in runs_of_group], "common_episodes": len(common),
                                     "equal_in_all_runs": len(equal),
                                     "differing": [f"{s} {i}" for s, i in common if (s, i) not in equal]})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 when notebooks/ differs from a new build")
    parser.add_argument("--stage", metavar="DIR", help="also write DIR/<slug>/ with the notebook and its metadata")
    parser.add_argument("--markdown", metavar="FILE", help="write the text cells to FILE and stop")
    parser.add_argument("--collect", nargs="+", metavar="RUN", help="write proof/proof.json from executed runs")
    args = parser.parse_args()
    if args.markdown:
        pathlib.Path(args.markdown).write_text(markdown())
        print(f"[build] text cells -> {args.markdown}")
        return 0
    if args.collect:
        PROOF.parent.mkdir(parents=True, exist_ok=True)
        PROOF.write_text(json.dumps(collect(args.collect), indent=1) + "\n")
        print(f"[build] {len(args.collect)} runs -> {PROOF}")
        return 0
    files = outputs()
    if args.check:
        old = [name for name, text in files.items()
               if not (NOTEBOOKS / name).exists() or (NOTEBOOKS / name).read_text() != text]
        print("[build] notebooks/ is up to date" if not old else f"[build] old: {old}; stale files: {stale_files()}")
        return 1 if old else 0
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (NOTEBOOKS / name).write_text(text)
    print(f"[build] {SLUG}.ipynb: {len(build()['cells'])} cells, {len(files[SLUG + '.ipynb']) / 1e3:.0f} kB")
    if args.stage:
        folder = pathlib.Path(args.stage) / SLUG
        folder.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (folder / name).write_text(text)
        print(f"[build] staged {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
