"""Build the Kaggle notebook of the diffusion PushT Rerun lesson from the files of the repository (ours).

    python imitation_learning/diffusion_pusht_rerun/kaggle/build_notebook.py              # write the notebook
    python imitation_learning/diffusion_pusht_rerun/kaggle/build_notebook.py --check      # exit 1 when it is old
    python imitation_learning/diffusion_pusht_rerun/kaggle/build_notebook.py --stage DIR  # DIR/<slug>/ for Kaggle
    python imitation_learning/diffusion_pusht_rerun/kaggle/build_notebook.py --markdown FILE  # text cells, for linters

The notebook carries four lesson files unchanged in `%%writefile` cells, so it runs without a clone of this
repository. The expected numbers come from results/summary.json, results/eval_episodes.json and
results/checkpoint.json. Pattern: imitation_learning/kaggle/build_il_notebooks.py.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LESSON = HERE.parent
REPO = LESSON.parents[1]
sys.path.insert(0, str(LESSON))
import pins  # noqa: E402

NAME = "diffusion_pusht_rerun_hub_eval"
SLUG = "diffusion-pusht-rerun-hub-eval"
TITLE = "Diffusion PushT Rerun Hub Eval"
KAGGLE_USER = "aytacozkan"
SOURCE_FOLDER = "lesson_src"
UV_VERSION = "0.13.13"
PYTHON_VERSION = "3.10.22"
FILES = ["imitation_learning/diffusion_pusht_rerun/pins.py", "imitation_learning/diffusion_pusht_rerun/run_upstream.py",
         "imitation_learning/diffusion_pusht_rerun/stats.py",
         "imitation_learning/diffusion_pusht_rerun/env/requirements.lock.txt"]
RESULTS = LESSON / "results"

TITLE_TEXT = r"""
# Diffusion Policy on PushT From the Hugging Face Hub: 50 Episodes, a Video and a Rerun Recording

PushT is a small game. A round agent pushes a T-shaped block until the block covers a T-shaped target.
A diffusion policy looks at the image. It plans 16 moves from noise in 100 denoising steps.
The agent does the first 8 moves, then the policy plans again.
We trained one such policy for 20,000 steps with the LeRobot fork of Rerun and released the weights.
This notebook downloads the policy, plays 50 episodes with fixed seeds and saves a video and a Rerun recording.

**Analogy.** A sculptor starts from a rough block of stone and removes a little in each pass.
After 100 passes a statue remains. The policy starts from random moves and corrects them in each step.
After 100 steps a smooth path of 16 moves remains. The image of the game guides each correction.

| Item | Value |
|---|---|
| Weights | `anatolicvs/diffusion-pusht-rerun-20k` on the Hugging Face Hub, 1.05 GB, Apache-2.0 |
| Training code | `rerun-io/lerobot`, branch `alexander/train_viz`, commit `4e3c0ef` (2024-07-12), Apache-2.0 |
| Data of the training | `lerobot/pusht` (MIT), 206 human demonstrations |
| Code of this notebook | Our own: the wrapper `run_upstream.py`, the pins and the statistics, carried unchanged. |
| License of the code | Apache-2.0 |
| Machine | One GPU. On Kaggle: the accelerator "GPU T4 x2". The notebook uses one of the two GPUs. |
| Run time | __RUNTIME__ |
| Fewer episodes | Set `EPISODES` in the first code cell, or the environment variable `DPR_EPISODES`. |

## How to run it

| Place | Steps |
|---|---|
| Kaggle | Select the accelerator "GPU T4 x2" and switch the internet on. Then select "Run All". |
| Cluster node | Set `DPR_PYTHON`, `DPR_CODE` and `DPR_MODEL` to local folders. Then run `jupyter nbconvert --to notebook --execute diffusion_pusht_rerun_hub_eval.ipynb --output run.ipynb`. |

## What the notebook shows

| It shows | It does not show |
|---|---|
| The open weights load with the code of the training and play PushT. | That a real robot can push a block. PushT is a simulation. |
| The success rate on 50 fixed seeds, with its 95 % interval. | The exact episodes of our cluster. Each GPU type rounds in its own way. |
| What the fork logs to Rerun: the rendered episodes on a time line. | The training curves. They are in the lesson, in `results/`. |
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
MODEL = os.environ.get("DPR_MODEL", "anatolicvs/diffusion-pusht-rerun-20k")  # repository id or local folder
EPISODES = int(os.environ.get("DPR_EPISODES", "50"))  # seeds SEED, SEED + 1, ...
SEED = int(os.environ.get("DPR_SEED", "100000"))  # the first seed of our 500-episode evaluation
OUT = os.environ.get("DPR_OUT", "dpr_out")  # folder for the results, the videos and the .rrd file

os.makedirs(OUT, exist_ok=True)
GPUS = []
if shutil.which("nvidia-smi"):
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True)
    GPUS = gpu.stdout.strip().splitlines() if gpu.returncode == 0 else []
print(f"model: {MODEL}   episodes: {EPISODES}   first seed: {SEED}   GPUs: {GPUS or 'none'}")
assert GPUS, "this notebook needs a GPU: on Kaggle select the accelerator GPU T4 x2"
'''

CODE_INTRO = """
## 1. The code that the notebook carries

The next cells write four files of the repository to `lesson_src/`, unchanged.

| File | Content |
|---|---|
| `imitation_learning/diffusion_pusht_rerun/pins.py` | The commit of the fork, the digest of its code, the seeds. |
| `imitation_learning/diffusion_pusht_rerun/run_upstream.py` | The wrapper: it starts `eval.py` of the fork and writes the Rerun recording to a file. |
| `imitation_learning/diffusion_pusht_rerun/stats.py` | The Wilson interval of a success rate. |
| `imitation_learning/diffusion_pusht_rerun/env/requirements.lock.txt` | Each package version of the training environment. |
"""

ENV_TEXT = """
## 2. The environment and the code of the fork

The policy needs the LeRobot code of July 2024. Its configuration file has the old Hydra format.
Thus the notebook makes a Python 3.10 environment with the versions of the training: PyTorch 2.3.1 and rerun-sdk 0.17.0.
The environment goes to the temporary folder of the machine, so the output of the notebook stays small.
Then the notebook downloads the code of the fork at the commit of the training from GitHub.
It checks the digest of the folder `lerobot/` against `pins.py`.
"""

ENV = f'''
def run(command, **kwargs):
    print("$", " ".join(str(part) for part in command))
    subprocess.run(command, check=True, **kwargs)


sys.path.insert(0, "{SOURCE_FOLDER}/imitation_learning/diffusion_pusht_rerun")
import pins  # noqa: E402

LOCK = "{SOURCE_FOLDER}/imitation_learning/diffusion_pusht_rerun/env/requirements.lock.txt"
PYTHON = os.environ.get("DPR_PYTHON")  # an interpreter that has the versions of the lock file already
start = time.time()
if not PYTHON:
    if shutil.which("uv") is None:
        run([sys.executable, "-m", "pip", "install", "-q", "uv=={UV_VERSION}"])
    uv = shutil.which("uv") or str(Path(sys.executable).parent / "uv")
    venv = Path(tempfile.gettempdir()) / "dpr_venv"
    shutil.rmtree(venv, ignore_errors=True)
    run([uv, "venv", "--quiet", "--python", "{PYTHON_VERSION}", str(venv)])
    # No cache: the disk holds each package one time only.
    run([uv, "pip", "sync", "--quiet", "--no-cache", "--python", str(venv / "bin" / "python"), LOCK])
    PYTHON = str(venv / "bin" / "python")
print(f"environment ready in {{time.time() - start:.0f}} s")

CODE = os.environ.get("DPR_CODE")  # a folder that holds the package lerobot of the fork at the pinned commit
if not CODE:
    import tarfile
    import urllib.request

    CODE = str(Path(tempfile.gettempdir()) / "dpr_fork")
    shutil.rmtree(CODE, ignore_errors=True)
    archive = Path(tempfile.gettempdir()) / "dpr_fork.tar.gz"
    urllib.request.urlretrieve(f"{{pins.FORK_URL}}/archive/{{pins.FORK_COMMIT}}.tar.gz", archive)
    top = f"lerobot-{{pins.FORK_COMMIT}}/"
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if m.name.startswith(top + "lerobot/") and (m.isfile() or m.isdir())]
        for member in members:
            member.name = member.name[len(top):]
        tar.extractall(CODE, members=members)
digest = pins.tree_digest(Path(CODE) / "lerobot")
print(f"fork code: {{CODE}}   digest of lerobot/: {{digest[:16]}}   matches pins.py: {{digest == pins.FORK_LEROBOT_TREE_SHA256}}")
assert digest == pins.FORK_LEROBOT_TREE_SHA256, "the code of the fork differs from the pinned commit"
ENV = dict(os.environ, PYTHONPATH=CODE, PYTHONNOUSERSITE="1", SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
           CUBLAS_WORKSPACE_CONFIG=":4096:8", HF_HUB_DISABLE_TELEMETRY="1", PYTHONUNBUFFERED="1")
ENV.setdefault("CUDA_VISIBLE_DEVICES", "0")  # one GPU is sufficient
versions = subprocess.run([PYTHON, "-c", "import sys, torch; from importlib.metadata import version; "
                           "print('Python', sys.version.split()[0], ' PyTorch', torch.__version__, "
                           "' rerun-sdk', version('rerun-sdk'))"], capture_output=True, text=True, env=ENV)
print(versions.stdout.strip() or versions.stderr[-400:])
'''

RUN_TEXT = """
## 3. Download the policy and play the episodes

**Do.** Run the next cell. It does four things:

1. It downloads `config.json`, `config.yaml` and `model.safetensors` from the model repository.
2. It checks the SHA-256 of `model.safetensors` against the value of our staging record.
3. It starts `lerobot/scripts/eval.py` of the fork through our wrapper. The fork plays the episodes in one batch.
4. The fork logs each frame of 10 rendered episodes to Rerun. The wrapper writes them to `dpr_out/eval.rrd`.

The fork calls no `rr.init` in `eval.py`. The wrapper calls it, with `spawn=False` and a file as the target.
Without that call, the images of `eval.py` lines 370 to 371 go nowhere.
"""

RUN = '''
EXPECTED = json.loads(r"""__EXPECTED__""")  # our cluster run: checkpoint hash and the results of the same seeds

if Path(MODEL).is_dir():
    FOLDER = MODEL
else:
    fetch = ("import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1], "
             "revision='b88c435dd961ff8c49e524a2bae2aed905b4eadc', "
             "allow_patterns=['config.json', 'config.yaml', 'model.safetensors']))")
    got = subprocess.run([PYTHON, "-c", fetch, MODEL], capture_output=True, text=True, env=ENV)
    assert got.returncode == 0, got.stderr[-2000:]
    FOLDER = got.stdout.strip().splitlines()[-1]
import hashlib  # noqa: E402

sha = hashlib.sha256()
with open(Path(FOLDER) / "model.safetensors", "rb") as handle:
    for block in iter(lambda: handle.read(1 << 20), b""):
        sha.update(block)
print(f"model folder: {FOLDER}")
print(f"SHA-256 of model.safetensors matches the staging record: {sha.hexdigest() == EXPECTED['model_sha256']}")
assert sha.hexdigest() == EXPECTED["model_sha256"], "model.safetensors differs from the released file"

command = [PYTHON, "lesson_src/imitation_learning/diffusion_pusht_rerun/run_upstream.py", "eval",
           "--rrd", f"{OUT}/eval.rrd", "--deterministic", "--",
           "-p", FOLDER, "--out-dir", f"{OUT}/eval", f"eval.n_episodes={EPISODES}",
           f"eval.batch_size={min(EPISODES, 50)}", f"seed={SEED}", "device=cuda"]
shutil.rmtree(f"{OUT}/eval", ignore_errors=True)
start = time.time()
done = subprocess.run(command, env=ENV, capture_output=True, text=True)
text = (done.stdout + "\\n" + done.stderr).replace("\\r", "\\n")
lines = [line for line in text.splitlines() if line.replace("\\x1b[A", "").strip() and "%|" not in line]  # no progress bars
print("\\n".join(lines[-12:]))
assert done.returncode == 0, done.stderr[-3000:]
EVAL_SECONDS = time.time() - start
print(f"time of eval.py: {EVAL_SECONDS:.0f} s")
INFO = json.load(open(f"{OUT}/eval/eval_info.json"))
'''

RESULT_TEXT = """
## 4. The result

**Observe.** The first lines give the success rate with its 95 % Wilson interval and the mean maximum reward.
The reward of a step is the covered part of the target divided by 0.95, at most 1.
The next lines compare this run with our cluster run on the same seeds.
The two runs start the denoising from different random numbers on different GPUs.
Thus single episodes can differ. The rates of the two runs must lie close together.
"""

RESULT = '''
sys.path.insert(0, "lesson_src/imitation_learning/diffusion_pusht_rerun")
import stats  # noqa: E402

episodes = INFO["per_episode"]
ours = stats.success_summary([e["success"] for e in episodes])
reward = stats.mean_interval([e["max_reward"] for e in episodes])
print(f"seeds {episodes[0]['seed']} to {episodes[-1]['seed']}: {ours['successes']} of {ours['n']} episodes succeed")
print(f"success rate {ours['pc_success']:.1f} %, 95 % Wilson interval [{ours['wilson95_low']:.1f}, {ours['wilson95_high']:.1f}] %")
print(f"mean maximum reward {reward['mean']:.3f}, 95 % interval [{reward['low']:.3f}, {reward['high']:.3f}]")
print(f"avg_max_reward of eval.py: {INFO['aggregated']['avg_max_reward']:.4f}   pc_success of eval.py: {INFO['aggregated']['pc_success']:.1f}")

cluster = {row["seed"]: row for row in EXPECTED["episodes"]}
same = [e for e in episodes if e["seed"] in cluster]
if same:
    k = sum(cluster[e["seed"]]["success"] for e in same)
    agree = sum(cluster[e["seed"]]["success"] == e["success"] for e in same)
    print(f"cluster run, the same {len(same)} seeds: {k} succeed; the same outcome in {agree} of {len(same)} episodes")
full = EXPECTED["final"]
inside = ours["wilson95_low"] <= full["pc_success"] <= ours["wilson95_high"]
print(f"cluster run, {full['n']} episodes: {full['pc_success']:.1f} % [{full['wilson95_low']:.1f}, {full['wilson95_high']:.1f}]")
print(f"the cluster rate lies in the interval of this run: {inside}")
'''

FIGURE_TEXT = """
## 5. The video and the Rerun recording

**Observe.** The video shows the first episode: seed 100000. The grey T is the block, the light green T is the target.
The blue circle is the agent. The recording `dpr_out/eval.rrd` holds the 10 rendered episodes.
Open it with the Rerun viewer of the same version: `pip install rerun-sdk==0.17.0`, then `rerun eval.rrd`.
On Kaggle the file is in the output of the notebook.
"""

FIGURE = '''
from IPython.display import Video, display

videos = sorted(Path(OUT, "eval", "videos").glob("*.mp4"))
print(f"{len(videos)} videos in {OUT}/eval/videos; Rerun recording {OUT}/eval.rrd: {Path(OUT, 'eval.rrd').stat().st_size / 1e6:.1f} MB")
shutil.copy(videos[0], Path(OUT) / "episode_seed_first.mp4")
display(Video(str(Path(OUT) / "episode_seed_first.mp4"), embed=True, width=384))
results = {"model": MODEL, "episodes": ours["n"], "successes": ours["successes"], "pc_success": ours["pc_success"],
           "wilson95": [ours["wilson95_low"], ours["wilson95_high"]], "avg_max_reward": reward["mean"],
           "eval_seconds": EVAL_SECONDS, "gpu": GPUS[0], "seconds_all_cells": time.time() - T_START}
Path(OUT, "dpr_results.json").write_text(json.dumps(results, indent=1))
print(json.dumps(results, indent=1))
'''

CLOSING = """
## 6. Teach back and gap check

**Teach back.** Explain to a colleague why the notebook prints an interval and not only a rate.
Explain why two GPUs can give different single episodes for the same seed.

**Gap check.** Answer these three questions without the notebook:

1. Which part of a diffusion policy turns noise into actions, and how many steps does it take here?
2. Why does the success rate of 50 episodes have a wide interval? How many episodes make it half as wide?
3. What does `spawn=False` change, and why does a headless machine need it?

The lesson in the repository holds the training curves, the evaluation of 500 episodes and the reference policy:
`imitation_learning/diffusion_pusht_rerun/README.md`.
"""


def expected() -> str:
    """The hash of the released weights and our cluster results, from the results files of the lesson."""
    summary = json.loads((RESULTS / "summary.json").read_text())
    checkpoint = json.loads((RESULTS / "checkpoint.json").read_text())
    episodes = json.loads((RESULTS / "eval_episodes.json").read_text())["ours"]
    final = summary["final_eval"]["ours"]
    return json.dumps({"model_sha256": checkpoint["files"]["model.safetensors"]["sha256"],
                       "final": {k: final[k] for k in ("n", "pc_success", "wilson95_low", "wilson95_high")},
                       "episodes": [{k: e[k] for k in ("seed", "success")} for e in episodes[:50]]},
                      separators=(",", ":"))


def runtime() -> str:
    proof = HERE / "proof.json"
    if proof.exists():
        return json.loads(proof.read_text())["runtime_text"]
    return "Not measured yet."


def writefile(path: str) -> tuple[str, str]:
    return "code", f"%%writefile {SOURCE_FOLDER}/{path}\n" + (REPO / path).read_text()


def cells(with_expected: bool = True) -> list[tuple[str, str]]:
    folders = sorted({f"{SOURCE_FOLDER}/{Path(path).parent}" for path in FILES})
    make = ("import os\n\n" + f"for folder in {json.dumps(folders)}:\n" + "    os.makedirs(folder, exist_ok=True)\n"
            + 'print("folders for the lesson code: ready")')
    out = [("markdown", TITLE_TEXT.replace("__RUNTIME__", runtime())), ("code", SETTINGS),
           ("markdown", CODE_INTRO), ("code", make), *[writefile(path) for path in FILES],
           ("markdown", ENV_TEXT), ("code", ENV), ("markdown", RUN_TEXT),
           ("code", RUN.replace("__EXPECTED__", expected() if with_expected else "{}")), ("markdown", RESULT_TEXT), ("code", RESULT),
           ("markdown", FIGURE_TEXT), ("code", FIGURE), ("markdown", CLOSING)]
    return [(kind, text.strip("\n") + ("\n" if text.lstrip().startswith("%%writefile") else "")) for kind, text in out]


def to_jupyter(text: str) -> str:
    text = re.sub(r"```math\n(.*?)\n```", lambda match: "$$\n" + match.group(1) + "\n$$", text, flags=re.S)
    return re.sub(r"\$`([^`\n]+)`\$", r"$\1$", text)


def build() -> dict:
    """The notebook as a dict in the nbformat 4 form, without outputs."""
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


def carried_files(path: Path) -> dict[str, str]:
    carried = {}
    for cell in json.loads(Path(path).read_text())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith("%%writefile"):
            first, _, body = source.partition("\n")
            carried[first.split(f"{SOURCE_FOLDER}/", 1)[1].strip()] = body
    return carried


def stale_files(path: Path | None = None) -> list[str]:
    """The carried files whose text in the notebook differs from the file of the repository. Empty: up to date."""
    path = path or HERE / f"{NAME}.ipynb"
    if not Path(path).exists():
        return ["(no notebook)"]
    carried = carried_files(path)
    return [file for file in FILES if carried.get(file) != (REPO / file).read_text()]


def kernel_metadata() -> dict:
    """kernel-metadata.json of the Kaggle CLI: a public GPU notebook of the account, with internet."""
    return {"id": f"{KAGGLE_USER}/{SLUG}", "title": TITLE, "code_file": f"{NAME}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": "false", "enable_gpu": "true", "enable_tpu": "false",
            "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}


def markdown() -> str:
    return "\n\n".join(text.strip("\n") for kind, text in cells(False) if kind == "markdown") + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="exit 1 when the notebook differs from a new build")
    parser.add_argument("--stage", metavar="DIR", help="write DIR/<slug>/ with the notebook and kernel-metadata.json")
    parser.add_argument("--markdown", metavar="FILE", help="write the text cells to this file and stop")
    args = parser.parse_args()
    if args.markdown:
        Path(args.markdown).write_text(markdown())
        print(f"[notebook] text cells: {args.markdown}")
        return
    text, path = text_of(build()), HERE / f"{NAME}.ipynb"
    if args.check:
        old = not path.exists() or path.read_text() != text
        print("[notebook] the notebook is up to date" if not old else f"[notebook] old: {stale_files() or 'text'}")
        raise SystemExit(1 if old else 0)
    path.write_text(text)
    print(f"[notebook] wrote {path.name}: {len(json.loads(text)['cells'])} cells, {len(text) / 1e3:.0f} kB")
    if args.stage:
        folder = Path(args.stage) / SLUG
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{NAME}.ipynb").write_text(text)
        (folder / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(), indent=2) + "\n")
        print(f"[notebook] staged {folder}")


if __name__ == "__main__":
    main()
