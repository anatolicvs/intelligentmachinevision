"""Builds the Kaggle notebook of the verl lesson from the files of the repository (ours).

    python reinforcement_learning/verl/kaggle/build_kaggle.py                 # writes verl_gsm8k_grpo.ipynb
    python reinforcement_learning/verl/kaggle/build_kaggle.py --check         # exit 1: the notebook is old
    python reinforcement_learning/verl/kaggle/build_kaggle.py --stage DIR     # DIR/<slug>/ with kernel-metadata.json
    python reinforcement_learning/verl/kaggle/build_kaggle.py --markdown F.md # the text cells, for the linters

The notebook carries the lesson code in `%%writefile` cells, so it needs no clone of this repository and no verl
install. It runs the GRPO math of verl's core_algos.py on a hand-made batch (CPU), then it scores the base model and
the post-trained model on a fixed GSM8K subset with transformers. The expected numbers come from the cluster
evaluation in reinforcement_learning/verl/results/.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
LESSON = HERE.parent
REPO = HERE.parents[2]
NOTEBOOK = HERE / "verl_gsm8k_grpo.ipynb"
RESULTS = LESSON / "results"
SOURCE_FOLDER = "lesson_src"
KAGGLE_USER = "aytacozkan"
HUB_REPO = "anatolicvs/qwen2.5-gsm8k-grpo-verl"
TITLE_TEXT = "verl GRPO on GSM8K with Qwen2.5-1.5B"
SLUG = re.sub(r"[^a-z0-9]+", "-", TITLE_TEXT.lower()).strip("-")
SUBSET = 250  # the first 250 questions of the GSM8K test split

FILES = (
    "reinforcement_learning/verl/toy_core_algos.py",
    "reinforcement_learning/verl/gsm8k_rewards.py",
    "reinforcement_learning/verl/kaggle_eval.py",
)


def const(name: str, path: str) -> str:
    match = re.search(rf'^{name} = "([^"]+)"', (REPO / path).read_text(), flags=re.M)
    assert match, f"{name} not in {path}"
    return match.group(1)


def expected(n: int = SUBSET) -> dict:
    """The cluster scores (vLLM, bfloat16, H200) of the first n questions, from results/eval/verl_<label>.json."""
    out = {}
    for label in ("base", "grpo"):
        path = RESULTS / "eval" / f"verl_{label}.json"
        if not path.is_file():
            continue
        e = json.loads(path.read_text())
        pq = e["per_question"]
        out[label] = {"per_question": {k: v[:n] for k, v in pq.items()},
                      "full_test": {k: round(e[k]["mean"], 4) for k in ("strict", "flexible", "last_number", "format")},
                      "questions_full": e["questions"]}
    return out


TITLE = """
# verl GRPO on GSM8K: Qwen2.5-1.5B Before and After

verl is the reinforcement learning (RL) library of the HybridFlow paper for the post-training of language models.
This lesson trained `Qwen/Qwen2.5-1.5B-Instruct` with GRPO on the GSM8K training split, with verl on 4 GPUs.
This notebook does two things:

1. It runs the GRPO math of verl (`core_algos.py`) on a batch of 8 answers that you can check by hand (CPU).
2. It scores the base model and the post-trained model on the first __SUBSET__ GSM8K test questions (one GPU).

A teacher gives one exercise to 8 students. The teacher does not grade on an absolute scale.
Each student gets the score minus the class mean, divided by the spread of the class (the group advantage).
Students above the mean learn "do more of this", students below learn "do less of this".
A clip limits how far one lesson can move a student (the PPO clip).

| Item | Value |
|---|---|
| Post-trained model | `__HUB_REPO__` on the Hugging Face Hub: merged safetensors, Apache-2.0 |
| Base model | `__BASE_ID__`, revision `__BASE_SHORT__`, Apache-2.0 |
| Data | `openai/gsm8k`, config `main`, revision `__DATA_SHORT__`, MIT. Training: train split (7,473). Test: test split. |
| Method | GRPO: Shao et al., 2024, arXiv 2402.03300. PPO clip: Schulman et al., 2017, arXiv 1707.06347. |
| Training library | verl, `verl-project/verl`, commit `__VERL_SHORT__`, Apache-2.0. The notebook reads three of its files at this commit. |
| Code of this notebook | Our own: `reinforcement_learning/verl/`, carried unchanged in `%%writefile` cells |
| License of the code | Apache-2.0 |
| Machine | Kaggle "GPU T4 x2" with internet. With two GPUs, the two models run at the same time. |
| Run time | __RUNTIME__ |

## How to run it

| Place | Steps |
|---|---|
| Kaggle | Select the accelerator "GPU T4 x2" and switch the internet on. Then select "Run All". |
| Other machine | Set `VERL_MODEL` to a local folder with the model files. Then run `jupyter nbconvert --to notebook --execute verl_gsm8k_grpo.ipynb --output run.ipynb`. |
| Fewer questions | Set `VERL_N=50` for a fast check. |

## What the notebook proves

| It proves | It does not prove |
|---|---|
| verl's advantage, loss and correction functions give the hand values on the toy batch. | That the cluster run used these exact functions. The pinned commit links the two. |
| The post-trained model loads from the Hub and answers in the trained format. | A score of the full test split. The repository README gives the full-split numbers of the cluster. |
| The subset score of each model, with an interval, and the answers that agree with the cluster. | Equal answers on all hardware. A T4 computes in float16, the cluster in bfloat16 with vLLM. |
"""

SETTINGS = '''
import json
import os
import subprocess
import sys
import time
from pathlib import Path

T_START = time.time()
MODEL = os.environ.get("VERL_MODEL", "__HUB_REPO__")  # Hub repository id or local folder of the post-trained model
BASE = os.environ.get("VERL_BASE", "__BASE_ID__")
BASE_REVISION = os.environ.get("VERL_BASE_REVISION", "__BASE_SHA__")
N = int(os.environ.get("VERL_N", "__SUBSET__"))  # the first N test questions; the cluster table has the first __SUBSET__
MAX_NEW_TOKENS = int(os.environ.get("VERL_MAX_NEW_TOKENS", "1024"))  # as the cluster evaluation
BATCH = int(os.environ.get("VERL_BATCH", "64"))
VERL_SOURCE = os.environ.get("VERL_SOURCE", "")  # a local verl tree at the pinned commit; empty: read GitHub
OUT = Path(os.environ.get("VERL_OUT", "verl_out")).resolve()
SRC = Path("__SOURCE_FOLDER__").resolve()

OUT.mkdir(parents=True, exist_ok=True)
import torch  # noqa: E402  (Kaggle has PyTorch; it counts only the GPUs that CUDA_VISIBLE_DEVICES shows)

GPUS = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
ENV.update(PYTHONPATH=str(SRC), PYTHONNOUSERSITE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
           PYTHONUNBUFFERED="1")
SOURCE_ARGS = ["--source", VERL_SOURCE] if VERL_SOURCE else ["--download"]


def run(command, **kwargs):
    print("$", " ".join(str(part) for part in command))
    return subprocess.run([str(part) for part in command], check=True, env=ENV, cwd=SRC, **kwargs)


print(f"model: {MODEL if not Path(MODEL).is_dir() else 'local folder'}   base: {BASE}   questions: {N}")
print(f"GPUs: {GPUS or 'none'}   python {sys.version.split()[0]}")
'''

CODE_INTRO = """
## 1. The code that the notebook carries

The next cells write the lesson code to `lesson_src/`, unchanged.

| File | Content |
|---|---|
| `toy_core_algos.py` | Reads verl's `core_algos.py`, `rollout_corr_helper.py` and `torch_functional.py` at the pinned commit, takes out the named functions with `ast` and runs them on the toy batch |
| `gsm8k_rewards.py` | The two rewards of the GRPO-against-GDPO run: `accuracy_reward` (last number) and `format_reward` (`#### N` at the end) |
| `kaggle_eval.py` | The GSM8K protocol of the cluster with transformers: verl prompt, chat template, greedy decoding, verl's scorer |
"""

TOY_TEXT = """
## 2. The GRPO math of verl on 8 answers

The toy batch has 2 prompts with 4 answers each. A reward is 1 (correct) or 0 (wrong).
verl puts the reward on the last token of each answer and computes, for each prompt group $`g`$:

```math
A_i = \\frac{r_i - \\operatorname{mean}_{j \\in g}(r_j)}{\\operatorname{std}_{j \\in g}(r_j) + \\epsilon}
```

The advantage $`A_i`$ is the same on every token of answer $`i`$. The policy loss of each token is the PPO clip:

```math
L = -\\min\\big(\\rho A,\\ \\operatorname{clip}(\\rho, 1-\\varepsilon, 1+\\varepsilon) A\\big), \\quad \\rho = e^{\\log\\pi_\\text{new} - \\log\\pi_\\text{old}}
```

With $`A < 0`$, verl also caps the loss at $`-c A`$ (dual clip, $`c = 3`$). Expected values for group p0 (rewards 1, 0, 0, 1):
mean 0.5, sample standard deviation 0.577, advantages +0.866 and -0.866. Group p1 (1, 1, 1, 0): +0.5 and -1.5.
"""

TOY = '''
run([sys.executable, "-m", "reinforcement_learning.verl.toy_core_algos", *SOURCE_ARGS, "--json", OUT / "toy.json"])
TOY_RESULT = json.loads((OUT / "toy.json").read_text())
assert [round(x, 3) for x in TOY_RESULT["grpo_advantage"]] == [0.866, -0.866, -0.866, 0.866, 0.5, 0.5, 0.5, -1.5]
print("hand values: equal")
'''

EVAL_TEXT = """
## 3. Base model and post-trained model on GSM8K

Run `kaggle_eval.py` for each model. It does these steps:

1. It downloads the GSM8K test split at the pinned revision and takes the first `N` questions.
2. It adds the instruction of verl's data script: `Let's think step by step and output the final answer after "####".`
3. It applies the chat template of the model and decodes greedily, at most 1,024 new tokens.
4. It scores each answer four times:

| Score | Rule |
|---|---|
| strict | verl's GSM8K reward of the training: the number after the last `#### ` equals the reference |
| flexible | verl's flexible score: the last number of the text, as text, equals the reference |
| last_number | as flexible, but without commas, `$` and a final period (our `accuracy_reward`) |
| format | the answer ends with a line `#### NUMBER` |

With two GPUs, the base model runs on GPU 0 and the post-trained model on GPU 1 at the same time.
"""

EVAL = '''
EXPECTED = json.loads(r"""__EXPECTED__""")
jobs = [("base", BASE, BASE_REVISION), ("grpo", MODEL, "bf661fb2512398e5750792464c732df8a022e2ed")]
start = time.time()
procs = []
for k, (label, model, revision) in enumerate(jobs):
    cmd = [sys.executable, "-m", "reinforcement_learning.verl.kaggle_eval", "--model", model, "--label", label,
           "--n", N, "--max-new-tokens", MAX_NEW_TOKENS, "--batch-size", BATCH, "--out", OUT / f"eval_{label}.json"]
    cmd += ["--revision", revision] if revision else []
    cmd += ["--source", VERL_SOURCE] if VERL_SOURCE else []
    env = dict(ENV)
    if len(GPUS) >= 2:
        env["CUDA_VISIBLE_DEVICES"] = str(k)
    print("$", " ".join(str(c) for c in cmd))
    p = subprocess.Popen([str(c) for c in cmd], env=env, cwd=SRC)
    if len(GPUS) >= 2:
        procs.append(p)
    elif p.wait():
        raise SystemExit(f"evaluation of {label} failed")
if any(p.wait() for p in procs):
    raise SystemExit("an evaluation failed")
EVAL_SECONDS = time.time() - start
RESULT = {label: json.loads((OUT / f"eval_{label}.json").read_text()) for label, _, _ in jobs}
'''

COMPARE_TEXT = """
## 4. The numbers next to the cluster

The next cell prints the subset scores with a 95 % interval (normal approximation) and the cluster scores of the same questions.
It also counts the questions where this run and the cluster give the same strict score.
"""

COMPARE = '''
def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


print(f"{'model':6s} {'score':12s} {'this run':>9s} {'95 % interval':>16s} {'cluster, same questions':>24s}")
AGREE = {}
for label, r in RESULT.items():
    cluster = EXPECTED.get(label, {}).get("per_question", {})
    for key in ("strict", "flexible", "last_number", "format"):
        lo, hi = r[key]["ci95_normal"]
        c = cluster.get(key, [])[: r["questions"]]
        print(f"{label:6s} {key:12s} {r[key]['mean']:9.3f} {f'{lo:.3f} to {hi:.3f}':>16s} "
              f"{(f'{mean(c):.3f}' if len(c) == r['questions'] else '-'):>24s}")
    c = cluster.get("strict", [])[: r["questions"]]
    if len(c) == r["questions"]:
        AGREE[label] = sum(int(a == b) for a, b in zip(r["per_question"]["strict"], c))
        print(f"{label}: strict score equal to the cluster on {AGREE[label]} of {r['questions']} questions")
    print(f"{label}: {r['output_tokens_per_second']:.0f} output tokens/s, {r['runtime']['seconds']:.0f} s, "
          f"{r['runtime']['dtype']} on {r['runtime'].get('gpu', r['runtime']['device'])}, "
          f"truncated {r['truncated_fraction']:.3f}")
for label, e in EXPECTED.items():
    print(f"cluster, full test split ({e['questions_full']} questions), {label}: {e['full_test']}")
print()
verdict = "correct" if RESULT["grpo"]["per_question"]["strict"][0] else "wrong"
print(f"post-trained model, answer to the first test question ({verdict} by the strict score):")
print(RESULT["grpo"]["example"]["greedy_completion"][:1200])
'''

SUMMARY_TEXT = """
## 5. Summary

The last cell writes `verl_out/notebook_results.json` with the device, the times and the scores.
"""

SUMMARY_CODE = '''
summary = {"model": MODEL if not Path(MODEL).is_dir() else "local folder", "base": BASE, "questions": N,
           "max_new_tokens": MAX_NEW_TOKENS, "gpus": GPUS,
           "toy_grpo_advantage": [round(x, 4) for x in TOY_RESULT["grpo_advantage"]],
           "scores": {label: {k: round(r[k]["mean"], 4) for k in ("strict", "flexible", "last_number", "format")}
                      for label, r in RESULT.items()},
           "strict_equal_to_cluster": AGREE, "evaluation_seconds": round(EVAL_SECONDS, 1),
           "total_seconds": round(time.time() - T_START, 1)}
(OUT / "notebook_results.json").write_text(json.dumps(summary, indent=1) + "\\n")
print(json.dumps(summary, indent=1))
'''

CLOSING = """
## What to remember

| Claim | Answer |
|---|---|
| "GRPO made the model better at math" | Partly. Compare strict with last_number: much of the strict gain can come from the format `#### N`. |
| "The subset score is the test score" | No. __SUBSET__ questions give an interval of about plus or minus 6 points. The README has the full split. |
| "The T4 repeats the cluster answers" | Not always. float16 and other kernels change some greedy answers. Section 4 counts the equal ones. |
| "GRPO needs a value network" | No. The group mean replaces the critic (Section 2). PPO with GAE needs one. |
"""


def runtime_text() -> str:
    """The time of the newest run on Kaggle, from results/kaggle/ (the file is the notebook_results.json of that run)."""
    run = json.loads(sorted((RESULTS / "kaggle").glob("t4x2_*.json"))[-1].read_text())
    return f"{run['total_seconds'] / 60:.1f} minutes on Kaggle with {len(run['gpus'])} x {run['gpus'][0]}, {run['questions']} questions."


def fill(text: str) -> str:
    verl = const("VERL_COMMIT", "reinforcement_learning/verl/toy_core_algos.py")
    base_sha = const("BASE_SHA", "reinforcement_learning/verl/kaggle_eval.py")
    data_sha = const("DATA_SHA", "reinforcement_learning/verl/kaggle_eval.py")
    for key, value in (("__VERL_SHORT__", verl[:7]), ("__BASE_SHORT__", base_sha[:7]), ("__DATA_SHORT__", data_sha[:7]),
                       ("__BASE_SHA__", base_sha), ("__BASE_ID__", const("BASE_ID", "reinforcement_learning/verl/kaggle_eval.py")),
                       ("__HUB_REPO__", HUB_REPO), ("__SOURCE_FOLDER__", SOURCE_FOLDER), ("__SUBSET__", str(SUBSET)),
                       ("__RUNTIME__", runtime_text()),
                       ("__EXPECTED__", json.dumps(expected(), separators=(",", ":")))):
        text = text.replace(key, value)
    return text


def writefile(path: str) -> tuple[str, str]:
    return "code", f"%%writefile {SOURCE_FOLDER}/{path}\n" + (REPO / path).read_text()


def cells() -> list[tuple[str, str]]:
    folders = sorted({f"{SOURCE_FOLDER}/{Path(p).parent}" for p in FILES})
    make = "\n".join(["import os", "", f"for folder in {json.dumps(folders)}:", "    os.makedirs(folder, exist_ok=True)",
                      'print("folders for the lesson code: ready")'])
    out = [("markdown", TITLE), ("code", SETTINGS), ("markdown", CODE_INTRO), ("code", make)]
    out += [writefile(p) for p in FILES]
    out += [("markdown", TOY_TEXT), ("code", TOY), ("markdown", EVAL_TEXT), ("code", EVAL),
            ("markdown", COMPARE_TEXT), ("code", COMPARE), ("markdown", SUMMARY_TEXT), ("code", SUMMARY_CODE),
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
    return carried


def stale_files(path: Path = NOTEBOOK) -> list[str]:
    if not Path(path).exists():
        return ["(no notebook)"]
    carried = carried_files(path)
    return [p for p in FILES if carried.get(p) != (REPO / p).read_text()]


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
        print(f"[verl_kaggle] text cells: {args.markdown}")
        return
    text = text_of(build())
    if args.check:
        same = NOTEBOOK.exists() and NOTEBOOK.read_text() == text
        print("[verl_kaggle] the notebook is up to date" if same else f"[verl_kaggle] old: {stale_files() or 'text'}")
        raise SystemExit(0 if same else 1)
    NOTEBOOK.write_text(text)
    print(f"[verl_kaggle] wrote {NOTEBOOK.name}: {len(json.loads(text)['cells'])} cells, {len(text) / 1e3:.0f} kB")
    if args.stage:
        folder = Path(args.stage) / SLUG
        folder.mkdir(parents=True, exist_ok=True)
        (folder / NOTEBOOK.name).write_text(text)
        (folder / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(), indent=2) + "\n")
        print(f"[verl_kaggle] staged {SLUG}/")


if __name__ == "__main__":
    main()
