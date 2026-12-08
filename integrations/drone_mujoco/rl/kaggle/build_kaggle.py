"""Build the Kaggle notebook that evaluates the exported X2 gate-course policy on the CPU (ours).

    python integrations/drone_mujoco/rl/kaggle/build_kaggle.py                    # write notebooks/
    python integrations/drone_mujoco/rl/kaggle/build_kaggle.py --check            # exit 1 when notebooks/ is old
    python integrations/drone_mujoco/rl/kaggle/build_kaggle.py --stage DIR        # also write DIR/<slug>/
    python integrations/drone_mujoco/rl/kaggle/build_kaggle.py --markdown FILE    # the text cells, for the STE linter
    python integrations/drone_mujoco/rl/kaggle/build_kaggle.py --pin-policy DIR   # reference/policy.json from an export
    python integrations/drone_mujoco/rl/kaggle/build_kaggle.py --reference EVAL.json   # reference/heldout.json

Run it from the repository root with Python 3.11 or newer.

The notebook carries the lesson files of integrations/drone_mujoco/ unchanged in `%%writefile` cells, so it runs
without a clone of this repository. The Skydio X2 model comes from MuJoCo Menagerie at a pinned commit, with a digest
check. The policy files come from the Hugging Face Hub (or from a local folder), each with its SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]
NOTEBOOKS = HERE / "notebooks"
SLUG = "x2-gate-ppo-evaluate"
TITLE = "X2 Gate PPO Evaluate"
KAGGLE_USER = "aytacozkan"
SOURCE_FOLDER = "lesson_src"
POLICY_PIN = HERE / "reference/policy.json"
PROOF = HERE / "proof/proof.json"
REFERENCE = HERE / "reference/heldout.json"
LOCK = REPO / "integrations/drone_mujoco/rl/requirements.lock.txt"

CARRIED = (
    "integrations/drone_mujoco/scene/__init__.py",
    "integrations/drone_mujoco/scene/course.py",
    "integrations/drone_mujoco/rl/__init__.py",
    "integrations/drone_mujoco/rl/physics.py",
    "integrations/drone_mujoco/rl/x2_gate_env.py",
    "integrations/drone_mujoco/rl/pid_baseline.py",
    "integrations/drone_mujoco/rl/evaluate.py",
    "integrations/drone_mujoco/rl/export.py",
    "integrations/drone_mujoco/rl/video.py",
)
# Packages of the evaluation (no PyTorch: the policy runs with onnxruntime). The versions come from LOCK.
PACKAGES = ("mujoco", "gymnasium", "numpy", "onnxruntime", "safetensors", "imageio", "imageio-ffmpeg")
MENAGERIE = {"url": "https://github.com/google-deepmind/mujoco_menagerie.git",
             "commit": "526cc497b73413ecd990200b926be9357c6e6b26", "folder": "skydio_x2"}
UV_VERSION = "0.13.13"
PYTHON = "3.12.16"
POLICY_FILES = ("policy.onnx", "model.safetensors", "config.json", "io_spec.json")


def tree_digest(folder: pathlib.Path) -> str:
    """SHA-256 over the sorted relative paths and file digests of a folder."""
    h = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        h.update(f"{path.relative_to(folder).as_posix()}\0{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()


def menagerie_pin() -> dict:
    local = REPO / "third_party/mujoco_menagerie"
    head = subprocess.run(["git", "-C", str(local), "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    if head != MENAGERIE["commit"]:
        raise SystemExit(f"[build] third_party/mujoco_menagerie is at {head}, not {MENAGERIE['commit']}")
    return dict(MENAGERIE, tree_sha256=tree_digest(local / MENAGERIE["folder"]))


def pins() -> dict:
    lock = dict(line.strip().split("==", 1) for line in LOCK.read_text().splitlines() if "==" in line)
    if not POLICY_PIN.exists():
        raise SystemExit(f"[build] {POLICY_PIN.relative_to(REPO)} is missing: run --pin-policy DIR first")
    constraints = [f"{k}=={v}" for k, v in sorted(lock.items()) if k not in ("torch", "pytest", "ruff")]
    return {"uv": UV_VERSION, "python": PYTHON, "packages": {p: lock[p] for p in PACKAGES}, "constraints": constraints,
            "menagerie": menagerie_pin(), "policy": json.loads(POLICY_PIN.read_text())}


INTRO = r"""
# X2 Gate PPO: Evaluate the Exported Policy on the CPU

This notebook flies a simulated Skydio X2 quadrotor through three gates in MuJoCo.
A PPO policy gives collective thrust and body rates at 50 Hz.
Our rate controller and the X2 mixer turn them into four rotor thrusts at 250 Hz.
The notebook runs the held-out evaluation of the lesson with the ONNX export of the policy.
Then it compares each episode with the cluster evaluation of the same file.

| Item | Value |
|---|---|
| Policy | __POLICY_LINE__ |
| Evaluation | `heldout_v1`: 256 random rotated tracks, each with random dynamics, Dryden wind, latency and sensor noise. Also `nominal_fixed_v1`: the fixed track without disturbances. |
| Code | Our lesson `integrations/drone_mujoco/` of [`anatolicvs/intelligentmachinevision`](https://github.com/anatolicvs/intelligentmachinevision). The notebook carries its files unchanged. |
| License of the code | Apache-2.0 |
| Simulator | MuJoCo `__MUJOCO__` on the CPU; the Skydio X2 model of MuJoCo Menagerie `526cc49` (Apache-2.0) |
| Accelerator | None. The policy is a 2 x 128 MLP; onnxruntime runs it on the CPU. |
| Internet | Necessary. The notebook installs packages and downloads the model files. |
| Time | About 5 minutes on 4 CPU cores, most of it for the installation |

All results are simulation results. This policy never flew a real drone.

| Environment variable | Default | Effect |
|---|---|---|
| `X2_POLICY_DIR` | not set | A local folder with the policy files. Without it, the notebook downloads them from the Hub. |
| `X2_WORK` | `/tmp/x2` on Kaggle, else `x2_work` | Folder for the Python environment and the model files |
| `X2_OUT` | `x2_out` | Folder for the results and the video |
"""

SETTINGS = r'''
import hashlib
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import time
import urllib.request

T0 = time.time()
TIMES = {}
ON_KAGGLE = pathlib.Path("/kaggle/working").is_dir()
WORK = pathlib.Path(os.environ.get("X2_WORK") or ("/tmp/x2" if ON_KAGGLE else "x2_work")).resolve()
OUT = pathlib.Path(os.environ.get("X2_OUT") or "x2_out").resolve()
SRC = pathlib.Path("__SOURCE__").resolve()          # the %%writefile cells write the lesson files here
POLICY = WORK / "policy"
PINS = __PINS__
REFERENCE = json.loads(__REFERENCE__)

for folder in (WORK, OUT, POLICY):
    folder.mkdir(parents=True, exist_ok=True)
print(f"Python {platform.python_version()} on {platform.machine()}, {os.cpu_count()} cores; Kaggle: {ON_KAGGLE}")
print(f"work folder: {WORK}; output folder: {OUT}")
'''

ENV_TEXT = r"""
## 1. Python environment

uv `__UV__` installs Python `__PYTHON__` and the packages of the lesson at their pinned versions.
The environment has no PyTorch: onnxruntime runs the policy.
"""

INSTALL = r'''
ENV = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")}
ENV.update(PYTHONNOUSERSITE="1", UV_PYTHON_INSTALL_DIR=str(WORK / "uv_python"), UV_NO_PROGRESS="1", NO_COLOR="1",
           UV_CACHE_DIR=os.environ.get("UV_CACHE_DIR") or str(WORK / "uv_cache"), OMP_NUM_THREADS="1")


def run(args, env=None, capture=False):
    """Run one command and return its standard output. Print the end of its output when it fails."""
    print("$", " ".join(str(a).replace(str(WORK), "$WORK") for a in args)[:300], flush=True)
    done = subprocess.run([str(a) for a in args], env=env or ENV, text=True, capture_output=True, check=False)
    if done.returncode != 0:
        print(done.stdout[-4000:], done.stderr[-4000:])
        raise RuntimeError(f"exit status {done.returncode}: {args[0]}")
    if not capture:
        lines = [line for line in done.stdout.splitlines() if line.strip()]
        print("\n".join(lines[-12:]) if lines else "", end="\n" if lines else "", flush=True)
    return done.stdout


t = time.time()
UV = WORK / "uv" / "bin" / "uv"
if not UV.exists():
    run([sys.executable, "-m", "pip", "install", "-q", "--no-warn-script-location", "--target", WORK / "uv",
         f"uv=={PINS['uv']}"], env=dict(ENV, PIP_DISABLE_PIP_VERSION_CHECK="1"))
VENV = WORK / "venv"
PY = VENV / "bin" / "python"
if not PY.exists():
    run([UV, "venv", "-q", "--managed-python", "--python", PINS["python"], VENV])
constraints = WORK / "constraints.txt"           # the versions of all dependencies, from the lesson lock file
constraints.write_text("\n".join(PINS["constraints"]) + "\n")
run([UV, "pip", "install", "-q", "--python", PY, "-c", constraints, *[f"{k}=={v}" for k, v in PINS["packages"].items()]])
TIMES["install_s"] = round(time.time() - t, 1)
versions = json.loads(run([PY, "-c", "import json, importlib.metadata as m, platform; print(json.dumps("
                           "{'python': platform.python_version(), **{p: m.version(p) for p in " + repr(list(PINS["packages"])) + "}}))"],
                          capture=True))
print(versions)
'''

MODEL_TEXT = r"""
## 2. The X2 model and the policy files

The X2 model comes from MuJoCo Menagerie at commit `526cc49`.
The notebook checks the SHA-256 digest of the `skydio_x2` folder.
Then it gets the policy files and checks the SHA-256 of each file.
"""

MODEL = r'''
def tree_digest(folder):
    h = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        h.update(f"{path.relative_to(folder).as_posix()}\0{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()


MEN = WORK / "mujoco_menagerie"
pin = PINS["menagerie"]
if not (MEN / pin["folder"]).is_dir():
    shutil.rmtree(MEN, ignore_errors=True)
    run(["git", "init", "-q", MEN])
    run(["git", "-C", MEN, "remote", "add", "origin", pin["url"]])
    run(["git", "-C", MEN, "sparse-checkout", "set", pin["folder"]])
    run(["git", "-C", MEN, "fetch", "-q", "--depth", "1", "origin", pin["commit"]])
    run(["git", "-C", MEN, "checkout", "-q", "FETCH_HEAD"])
assert tree_digest(MEN / pin["folder"]) == pin["tree_sha256"], "the X2 model files differ from the pinned commit"
print("X2 model: digest OK")

local = os.environ.get("X2_POLICY_DIR")
hub = PINS["policy"]
for name, digest in hub["sha256"].items():
    target = POLICY / name
    if local:
        shutil.copyfile(pathlib.Path(local) / name, target)
    elif not target.exists():
        url = f"https://huggingface.co/{hub['repo']}/resolve/{hub['revision']}/{name}"
        urllib.request.urlretrieve(url, target)
    got = hashlib.sha256(target.read_bytes()).hexdigest()
    assert got == digest, f"{name}: SHA-256 {got} differs from the pin {digest}"
    print(f"{name}: SHA-256 OK")
print(json.dumps(json.loads((POLICY / "config.json").read_text())["action"], indent=1))
'''

CODE_TEXT = r"""
## 3. The lesson files

The next cells write the lesson files unchanged.
They hold the gate course, the physics (rate controller, mixer, Dryden wind), the environment and the evaluation.
"""

MAKEDIRS = r'''
for path in __FILES__:
    (SRC / path).parent.mkdir(parents=True, exist_ok=True)
for path in __EMPTY__:          # empty files of the repository: a %%writefile cell cannot write an empty file
    (SRC / path).write_text("")
'''

RUN_TEXT = r"""
## 4. Held-out evaluation

`PROTOCOL` in `evaluate.py` fixes the evaluation.
Each of the 256 episodes has its own track and its own condition, from seeds that training never used.
The policy acts with the mean of its Gaussian (no exploration noise).
"""

RUN = r'''
LESSON_ENV = dict(ENV, PYTHONPATH=str(SRC), IMV_MENAGERIE=str(MEN), PYTHONDONTWRITEBYTECODE="1")
procs = max(1, min(16, os.cpu_count() or 1))
t = time.time()
for protocol in ("heldout", "nominal"):
    run([PY, "-m", "integrations.drone_mujoco.rl.evaluate", "--policy", POLICY / "policy.onnx", "--protocol", protocol,
         "--procs", str(procs if protocol == "heldout" else 1), "--out", OUT / f"{protocol}.json"], env=LESSON_ENV)
TIMES["evaluate_s"] = round(time.time() - t, 1)
THIS = json.loads((OUT / "heldout.json").read_text())
s = THIS["summary"]
print(f"success {s['success_rate']:.3f} (95 % Wilson {s['success_ci95'][0]:.3f} to {s['success_ci95'][1]:.3f}), "
      f"crash {s['crash_rate']:.3f}, gates {s['gates_mean']:.2f}, lap time {s['lap_time_mean_s']} s")
'''

COMPARE_TEXT = r"""
## 5. Comparison with the cluster run

The cluster ran the same evaluation with the same ONNX file.
The next cell compares the outcome of each episode: success, gates passed and the kind of crash.
The physics is deterministic for one machine. Another CPU can change the last bits of a float.
In a chaotic flight, such a change can change the outcome.
"""

COMPARE = r'''
ref = {e["episode"]: e for e in REFERENCE["episodes"]}
same = sum(1 for e in THIS["episodes"] if (e["success"], e["gates"], e["crash"]) ==
           (ref[e["episode"]]["success"], ref[e["episode"]]["gates"], ref[e["episode"]]["crash"]))
diff = [e["episode"] for e in THIS["episodes"] if ref[e["episode"]]["crash"] != e["crash"]]
print(f"same outcome as the cluster run: {same}/{len(THIS['episodes'])}; different crash kind: {diff[:20]}")
print(f"cluster: success {REFERENCE['summary']['success_rate']:.3f}; this run: {THIS['summary']['success_rate']:.3f}")
'''

VIDEO_TEXT = r"""
## 6. Video

The next cell records one flight in a crosswind of 3 m/s with Dryden turbulence (W20 = 15 kt).
The left half shows the front camera on the X2. The right half shows a chase camera.
MuJoCo renders with EGL. Without EGL, the cell tries OSMesa. Without both, it skips the video.
"""

VIDEO = r'''
video = None
for backend in ("egl", "osmesa"):
    try:
        run([PY, "-m", "integrations.drone_mujoco.rl.video", "--policy", POLICY / "policy.onnx",
             "--out", OUT / "crosswind.mp4"], env=dict(LESSON_ENV, MUJOCO_GL=backend, PYOPENGL_PLATFORM=backend))
        video = backend
        break
    except RuntimeError as error:
        print(f"{backend}: {error}")
if video:
    from IPython.display import Video, display

    print(json.loads((OUT / "crosswind.json").read_text()))
    display(Video(str(OUT / "crosswind.mp4"), embed=True, width=720))
'''

SUMMARY = r'''
summary = {"versions": versions, "times_s": dict(TIMES, total_s=round(time.time() - T0, 1)),
           "user_is_root": os.geteuid() == 0, "cpu": platform.processor() or platform.machine(),
           "cores": os.cpu_count(), "renderer": video, "summary": THIS["summary"], "same_outcome": same,
           "episodes": len(THIS["episodes"]), "policy_sha256": PINS["policy"]["sha256"]}
(OUT / "run_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
'''

CLOSING = r"""
## 7. What the numbers mean

| Term | Meaning |
|---|---|
| Success | All three gates in order, then the finish plane, without a crash |
| Crash | Contact with a gate or the floor, a gate plane crossed outside the opening, or the drone left the bounds |
| Lap time | Time to the finish plane, only for successful episodes |
| 95 % interval | Wilson score interval for rates; percentile bootstrap (10 000 resamples) for means |

The lesson README compares this policy with the PID baseline and the other PPO training schedules.
"""


def writefile(path: str) -> tuple[str, str]:
    return "code", f"%%writefile {SOURCE_FOLDER}/{path}\n" + (REPO / path).read_text()


def empty_files() -> list[str]:
    return [path for path in CARRIED if not (REPO / path).read_text()]


def cells() -> list[tuple[str, str]]:
    p = pins()
    policy = p["policy"]
    intro = INTRO.replace("__POLICY_LINE__", f"[`{policy['repo']}`](https://huggingface.co/{policy['repo']}): "
                          f"{policy['what']}").replace("__MUJOCO__", p["packages"]["mujoco"])
    reference = json.loads(REFERENCE.read_text()) if REFERENCE.exists() else {"summary": {"success_rate": float("nan")}, "episodes": []}
    settings = (SETTINGS.replace("__SOURCE__", SOURCE_FOLDER).replace("__PINS__", json.dumps(p, indent=1))
                .replace("__REFERENCE__", repr(json.dumps(reference, separators=(",", ":")))))
    out = [("markdown", intro), ("code", settings),
           ("markdown", ENV_TEXT.replace("__UV__", UV_VERSION).replace("__PYTHON__", PYTHON)), ("code", INSTALL),
           ("markdown", MODEL_TEXT), ("code", MODEL), ("markdown", CODE_TEXT),
           ("code", MAKEDIRS.replace("__FILES__", json.dumps(list(CARRIED))).replace("__EMPTY__", json.dumps(empty_files()))),
           *[writefile(path) for path in CARRIED if path not in empty_files()],
           ("markdown", RUN_TEXT), ("code", RUN), ("markdown", COMPARE_TEXT), ("code", COMPARE),
           ("markdown", VIDEO_TEXT), ("code", VIDEO), ("code", SUMMARY), ("markdown", CLOSING)]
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
    """kernel-metadata.json of the Kaggle CLI: a public CPU notebook of the account, with internet."""
    return {"id": f"{KAGGLE_USER}/{SLUG}", "title": TITLE, "code_file": f"{SLUG}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": "false", "enable_gpu": "false", "enable_tpu": "false",
            "enable_internet": "true", "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
            "model_sources": []}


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


def markdown() -> str:
    return "\n\n".join(text for kind, text in cells() if kind == "markdown") + "\n"


def pin_policy(folder: str, repo: str, revision: str, what: str) -> dict:
    d = pathlib.Path(folder)
    return {"repo": repo, "revision": revision, "what": what,
            "sha256": {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in POLICY_FILES}}


def compact_reference(path: str) -> dict:
    ev = json.loads(pathlib.Path(path).read_text())
    keep = ("episode", "success", "gates", "crash", "time_s")
    return {"policy": pathlib.Path(ev["policy"]).name, "protocol": ev["protocol"]["name"], "summary": ev["summary"],
            "episodes": [{k: e[k] for k in keep} for e in ev["episodes"]]}


def collect(runs: list[str]) -> dict:
    """proof.json from local runs: each RUN folder holds run.ipynb (executed), x2_out/ and run_meta.json."""
    out = {"what": "Local runs of the notebook with jupyter nbconvert --execute, before any upload", "runs": []}
    for folder in map(pathlib.Path, runs):
        summary = json.loads((folder / "x2_out/run_summary.json").read_text())
        meta = json.loads((folder / "run_meta.json").read_text())
        out["runs"].append({"name": meta["name"], "env_user": meta["env_user"], "wall_s": meta["wall_s"],
                            "user_is_root": summary["user_is_root"], "renderer": summary["renderer"],
                            "versions": summary["versions"], "times_s": summary["times_s"],
                            "same_outcome": f"{summary['same_outcome']}/{summary['episodes']}",
                            "success_rate": summary["summary"]["success_rate"],
                            "policy_sha256": summary["policy_sha256"]})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 when notebooks/ differs from a new build")
    parser.add_argument("--stage", metavar="DIR", help="also write DIR/<slug>/ with the notebook and its metadata")
    parser.add_argument("--markdown", metavar="FILE", help="write the text cells to FILE and stop")
    parser.add_argument("--pin-policy", metavar="DIR", help="write reference/policy.json from the files of DIR")
    parser.add_argument("--repo", default="anatolicvs/x2-gate-ppo")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--what", default="PPO, stage A then stage B, seed 0")
    parser.add_argument("--reference", metavar="EVAL_JSON", help="write reference/heldout.json from an evaluate.py result")
    parser.add_argument("--collect", nargs="+", metavar="RUN", help="write proof/proof.json from executed runs")
    args = parser.parse_args()
    if args.collect:
        PROOF.parent.mkdir(parents=True, exist_ok=True)
        PROOF.write_text(json.dumps(collect(args.collect), indent=1) + "\n")
        print(f"[build] {len(args.collect)} runs -> {PROOF.relative_to(REPO)}")
        return 0
    if args.pin_policy:
        POLICY_PIN.parent.mkdir(parents=True, exist_ok=True)
        POLICY_PIN.write_text(json.dumps(pin_policy(args.pin_policy, args.repo, args.revision, args.what), indent=1) + "\n")
        print(f"[build] {POLICY_PIN.relative_to(REPO)}")
        return 0
    if args.reference:
        REFERENCE.parent.mkdir(parents=True, exist_ok=True)
        REFERENCE.write_text(json.dumps(compact_reference(args.reference), indent=1) + "\n")
        print(f"[build] {REFERENCE.relative_to(REPO)}")
        return 0
    if args.markdown:
        pathlib.Path(args.markdown).write_text(markdown())
        print(f"[build] text cells -> {args.markdown}")
        return 0
    files = outputs()
    if args.check:
        old = [name for name, text in files.items()
               if not (NOTEBOOKS / name).exists() or (NOTEBOOKS / name).read_text() != text]
        print("[build] notebooks/ is up to date" if not old else f"[build] old: {old}")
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
