"""Builds the Kaggle notebook of the OpenRLHF lesson from the files of the repository (ours).

    python reinforcement_learning/openrlhf/kaggle/build_kaggle.py                 # writes qwen_rlhf_openrlhf.ipynb
    python reinforcement_learning/openrlhf/kaggle/build_kaggle.py --check         # exit 1: the notebook is old
    python reinforcement_learning/openrlhf/kaggle/build_kaggle.py --stage DIR     # DIR/<slug>/ + kernel-metadata.json
    python reinforcement_learning/openrlhf/kaggle/build_kaggle.py --markdown F.md # the text cells, for the linters

The notebook carries the lesson code in `%%writefile` cells, so it needs no clone of this repository.
Part 1 checks our plain PyTorch losses and advantages against the OpenRLHF functions of the pinned commit.
Part 2 downloads the policy and the reward model of the lesson, generates answers on a T4 and scores them.
The expected numbers come from reinforcement_learning/openrlhf/results/summary.json.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
LESSON = HERE.parent
REPO = HERE.parents[2]
NOTEBOOK = HERE / "qwen_rlhf_openrlhf.ipynb"
SUMMARY = LESSON / "results" / "summary.json"
SOURCE_FOLDER = "lesson_src"
KAGGLE_USER = "aytacozkan"
TITLE_TEXT = "OpenRLHF: reward model, DPO and REINFORCE++"
SLUG = re.sub(r"[^a-z0-9]+", "-", TITLE_TEXT.lower()).strip("-")
FILES = ("reference.py", "upstream.py", "chat.py", "stats.py")
UPSTREAM_COMMIT = "83b31eca3a5cf17afb46263cb33d518f519cffb9"
BASE_ID, BASE_SHA = "Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"
JUDGE_ID, JUDGE_SHA = "Skywork/Skywork-Reward-V2-Qwen3-1.7B", "e51ea3e08fb81326c3b812a7ff0cb9cee83e59cc"
DATA_ID, DATA_SHA = "HuggingFaceH4/ultrafeedback_binarized", "3949bf5f8c17c394422ccfab0c31ea9c20bdeb85"
POLICY_HUB = "anatolicvs/qwen2.5-0.5b-rlhf-openrlhf"
RM_HUB = "anatolicvs/qwen2.5-0.5b-rm-openrlhf"


def summary() -> dict:
    return json.loads(SUMMARY.read_text()) if SUMMARY.is_file() else {}


def expected() -> dict:
    """The cluster numbers of the staged policy, from results/summary.json."""
    s = summary()
    best = s.get("best_policy")
    pol = s.get("eval", {}).get("policies", {})
    if not best or best not in pol:
        return {}
    keep = ("skywork", "rm", "len", "kl", "win_vs_base_skywork", "win_vs_base_rm", "win_vs_base_skywork_length_matched")
    return {"policy": best, "jobs": s.get("jobs"),
            "policy_numbers": {k: pol[best][k] for k in keep if k in pol[best]},
            "base_numbers": {k: pol["base"][k] for k in ("skywork", "rm", "len") if k in pol.get("base", {})}}


def prompt_ids() -> list[str]:
    return summary().get("eval_prompt_ids_head", [])[:16]


TITLE = """
# RLHF With OpenRLHF: Reward Model, DPO, REINFORCE++

RLHF (reinforcement learning from human feedback) tunes a language model with preference data.
A reward model learns which of two answers the raters prefer (in UltraFeedback, GPT-4 ratings). Then a policy learns to write answers with a high reward.
DPO skips the reward model and learns from the preference pairs directly.
We trained a reward model, DPO, PPO and REINFORCE++ policies with OpenRLHF on a cluster node with 4 GPUs.
This notebook checks the math of the losses and runs the trained models on a T4.

**Analogy.** A cooking contest. Judges taste two dishes and point at the better one (preference pairs).
A trainee judge learns to give each dish a score (reward model).
The cook then cooks, gets a score, and changes the recipe (RL). A rule keeps the recipe near the start recipe (KL).
DPO is a cook who studies the judges' choices directly, with no trainee judge.

| Item | Value |
|---|---|
| Policy | `__POLICY_HUB__` on the Hugging Face Hub (placeholder id until the upload), safetensors |
| Reward model | `__RM_HUB__` (placeholder id), safetensors, plain transformers `Qwen2ForSequenceClassification` |
| Base model | `__BASE_ID__`, commit `__BASE_SHORT__`, Apache-2.0 |
| Preference data | `__DATA_ID__`, commit `__DATA_SHORT__`, MIT |
| Judge (not used in training) | `__JUDGE_ID__`, commit `__JUDGE_SHORT__`, Apache-2.0 |
| Training code | OpenRLHF 0.12.0, commit `__UPSTREAM_SHORT__`, Apache-2.0. Part 1 loads 4 of its files at this commit. |
| Code of this notebook | Our own: `reinforcement_learning/openrlhf/`, carried unchanged in `%%writefile` cells |
| License of the code | Apache-2.0 |
| Machine | Kaggle "GPU T4 x2" or "GPU P100" with internet. A CPU also works, but slower. |

## How to run it

| Place | Steps |
|---|---|
| Kaggle | Select a GPU accelerator and switch the internet on. Then select "Run All". |
| Other machine | Set `RLHF_POLICY` and `RLHF_RM` to local folders. Then run `jupyter nbconvert --to notebook --execute qwen_rlhf_openrlhf.ipynb --output run.ipynb`. |
| Fewer prompts | Set `RLHF_PROMPTS=4`. Set `RLHF_JUDGE=0` to skip the 1.7B judge. |

## What the notebook proves

| It proves | It does not prove |
|---|---|
| Our Bradley-Terry, DPO, cDPO, IPO, KL and advantage code gives the same numbers as OpenRLHF on a hand-made batch | That OpenRLHF trains correctly at scale: the cluster run shows that |
| The staged policy and reward model load with plain transformers and run on a T4 | The cluster win rates: 8 prompts give no usable interval |
"""

SETTINGS = '''
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
import torch
import transformers

transformers.utils.logging.disable_progress_bar()
POLICY_SOURCE = os.environ.get("RLHF_POLICY", "__POLICY_HUB__")
RM_SOURCE = os.environ.get("RLHF_RM", "__RM_HUB__")
BASE_ID, BASE_SHA = "__BASE_ID__", "__BASE_SHA__"
JUDGE_ID, JUDGE_SHA = "__JUDGE_ID__", "__JUDGE_SHA__"
DATA_ID, DATA_SHA = "__DATA_ID__", "__DATA_SHA__"
UPSTREAM = os.environ.get("RLHF_UPSTREAM", "https://raw.githubusercontent.com/OpenRLHF/OpenRLHF/__UPSTREAM__")
N_PROMPTS = int(os.environ.get("RLHF_PROMPTS", "8"))
USE_JUDGE = os.environ.get("RLHF_JUDGE", "1") == "1"
MAX_NEW_TOKENS = int(os.environ.get("RLHF_MAX_NEW_TOKENS", "256"))
PROMPT_IDS = json.loads(os.environ.get("RLHF_PROMPT_IDS", "null")) or __PROMPT_IDS__  # first held-out prompts of the cluster evaluation
EXPECTED = json.loads(r"""__EXPECTED__""")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GEN_DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32  # a T4 has no fast bfloat16
sys.path.insert(0, os.path.abspath("__SOURCE_FOLDER__"))
os.makedirs("__SOURCE_FOLDER__", exist_ok=True)
start = time.time()
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
print("torch", torch.__version__)
'''

CODE_INTRO = """
## The code of the lesson

The next cells write our lesson files into `__SOURCE_FOLDER__/`.
`reference.py` holds the losses and advantages in plain PyTorch, written from the papers.
`upstream.py` takes named OpenRLHF functions out of the source files with `ast` and runs them unchanged.
OpenRLHF itself imports DeepSpeed, Ray and vLLM; the loader avoids these imports.
"""

PART1_TEXT = """
## Part 1: the losses on a hand-made batch

The batch holds 2 prompts with 2 answers each (n = 2), right padded to 5 tokens.

| Loss or estimate | Formula | OpenRLHF function |
|---|---|---|
| Bradley-Terry (reward model) | $`-\\log\\sigma(r_c - r_r)`$ | `PairWiseLoss`, `openrlhf/models/loss.py` |
| DPO | $`-\\log\\sigma(\\beta h)`$, $`h = (\\log\\pi_c - \\log\\pi_r) - (\\log\\pi^{ref}_c - \\log\\pi^{ref}_r)`$ | `DPOLoss` |
| cDPO, IPO | $`-(1-\\epsilon)\\log\\sigma(\\beta h) - \\epsilon\\log\\sigma(-\\beta h)`$, $`(h - 1/(2\\beta))^2`$ | `DPOLoss(label_smoothing, ipo)` |
| KL k1, k2, k3 | $`\\log r`$, $`(\\log r)^2/2`$, $`e^{-\\log r} - 1 + \\log r`$ | `compute_approx_kl` |
| REINFORCE++ | token reward $`-\\beta\\,KL_t`$, plus $`r`$ on the last token; return-to-go; whitening over the whole batch | `compute_advantages_and_returns` |
| GRPO, RLOO, REINFORCE++-baseline | group baseline before the return-to-go | same function, other `estimator` |

REINFORCE++ (Hu et al., arXiv 2501.03262, eq. 4 and 5) normalizes over the global batch, not per prompt.
"""

PART1 = '''
import reference as ref
import upstream as up

U = up.load(UPSTREAM)
g = torch.Generator().manual_seed(0)
mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.float32)
logp = -torch.rand(4, 5, generator=g) * 3
logp_ref = logp + 0.3 * torch.randn(4, 5, generator=g)
r = torch.tensor([1.0, -0.5, 2.0, 0.25])
rows = []


def check(name, ours, theirs):
    ok = torch.allclose(torch.as_tensor(ours, dtype=torch.float32), torch.as_tensor(theirs, dtype=torch.float32), atol=1e-5)
    rows.append((name, float(torch.as_tensor(ours).float().flatten()[0]), float(torch.as_tensor(theirs).float().flatten()[0]), ok))


c, rj = torch.tensor([2.0, 0.1, -1.0]), torch.tensor([1.0, 0.3, -3.0])
check("Bradley-Terry loss", ref.bradley_terry_loss(c, rj), U["PairWiseLoss"]()(c, rj))
pc, pr, rc, rr = torch.tensor([-10.0, -20.0]), torch.tensor([-12.0, -19.0]), torch.tensor([-11.0, -20.5]), torch.tensor([-11.5, -19.2])
for name, ls, ipo in (("DPO loss", 0.0, False), ("cDPO loss (eps 0.1)", 0.1, False), ("IPO loss", 0.0, True)):
    check(name, ref.dpo_loss(pc, pr, rc, rr, 0.1, ls, ipo)[0], U["DPOLoss"](0.1, ls, ipo)(pc, pr, rc, rr)[0])
for k in ("k1", "k2", "k3"):
    check(f"KL {k} (token 0)", getattr(ref, f"kl_{k}")(logp, logp_ref), U["compute_approx_kl"](logp, logp_ref, kl_estimator=k))
kl = ref.kl_k1(logp, logp_ref)
for kind, n in (("reinforce", 1), ("reinforce_baseline", 2), ("rloo", 2), ("group_norm", 2)):
    exps = [up.make_experience(r[:2].clone(), kl[:2].clone(), mask[:2], [0, 1]),
            up.make_experience(r[2:].clone(), kl[2:].clone(), mask[2:], [2, 3])]
    U["compute_advantages_and_returns_bound"](exps, up.make_args(kind, n), kl_coef=0.05)
    theirs = torch.cat([e.advantages for e in exps]) * mask
    ours = ref.reinforce_pp_advantages(r, logp, logp_ref, mask, kl_coef=0.05, n=n, kind=kind) * mask
    check(f"advantage {kind} (token 0)", ours, theirs)
print(f"{'quantity':40s} {'ours':>10s} {'OpenRLHF':>10s}  same")
for name, a, b, ok in rows:
    print(f"{name:40s} {a:10.5f} {b:10.5f}  {ok}")
assert all(ok for *_, ok in rows), "a value differs from OpenRLHF"
adv = ref.reinforce_pp_advantages(r, logp, logp_ref, mask, kl_coef=0.05)
print("REINFORCE++ advantages over the answer tokens: mean %.2e, mean square %.4f" % (adv[mask.bool()].mean(), adv[mask.bool()].pow(2).mean()))
'''

PART2_TEXT = """
## Part 2: the trained models on held-out prompts

The prompts come from the `test_prefs` split of the preference data at the pinned commit.
No training stage saw them. The cell picks them by `prompt_id`, the same prompts as in the cluster evaluation.
The base model and the policy answer each prompt once, with greedy decoding.
The cluster run sampled 2 answers per prompt at temperature 1 instead, so the numbers here differ.

| Score | Model | Trained on our data |
|---|---|---|
| Our reward model | Qwen2.5-0.5B + linear head, Bradley-Terry on 30,000 pairs | yes: the RL stages maximized it |
| Judge | Skywork-Reward-V2-Qwen3-1.7B | no |

A policy can learn to please its own reward model without real gains (reward hacking).
So the judge score counts more than the score of our reward model.
"""

PART2 = '''
import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from chat import prompt_ids, rm_rollout_ids, strip_bos, user_turn


def local(source, revision=None):
    return source if Path(source).is_dir() else snapshot_download(source, revision=revision)


table = pd.read_parquet(hf_hub_download(DATA_ID, "data/test_prefs-00000-of-00001.parquet", repo_type="dataset",
                                        revision=DATA_SHA))
by_id = dict(zip(table["prompt_id"], table["prompt"]))
prompts = [(pid, by_id[pid]) for pid in PROMPT_IDS[:N_PROMPTS]]
tok = AutoTokenizer.from_pretrained(local(BASE_ID, BASE_SHA))
answers = {}
for label, source, rev in (("base", BASE_ID, BASE_SHA), ("policy", POLICY_SOURCE, "584b105f7503d7929a8ca74f83813178f0f72351")):
    model = AutoModelForCausalLM.from_pretrained(local(source, rev), dtype=GEN_DTYPE).to(DEVICE).eval()
    t0, out = time.time(), []
    for pid, text in prompts:
        ids = torch.tensor([prompt_ids(tok, text)], device=DEVICE)
        with torch.no_grad():
            gen = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False, pad_token_id=tok.pad_token_id)
        out.append(gen[0, ids.shape[1]:].tolist())
    answers[label] = out
    print(f"{label}: {len(out)} answers in {time.time() - t0:.1f} s")
    del model

rm = AutoModelForSequenceClassification.from_pretrained(local(RM_SOURCE, "3f913a01813ecad5b0cefd2276f1895c94d15e8d"), dtype=torch.float32).to(DEVICE).eval()
scores = {}
for label, outs in answers.items():
    with torch.no_grad():
        scores[(label, "rm")] = [rm(torch.tensor([rm_rollout_ids(prompt_ids(tok, text), resp)], device=DEVICE)).logits[0, 0].item()
                                 for (pid, text), resp in zip(prompts, outs)]
del rm
if USE_JUDGE:
    jpath = local(JUDGE_ID, JUDGE_SHA)
    jtok = AutoTokenizer.from_pretrained(jpath)
    judge = AutoModelForSequenceClassification.from_pretrained(jpath, dtype=torch.float32).to(DEVICE).eval()
    for label, outs in answers.items():
        vals = []
        for (pid, text), resp in zip(prompts, outs):
            conv = user_turn(text) + [{"role": "assistant", "content": tok.decode(resp, skip_special_tokens=True)}]
            ids = jtok(strip_bos(jtok, jtok.apply_chat_template(conv, tokenize=False)), return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                vals.append(judge(**ids).logits[0, 0].item())
        scores[(label, "judge")] = vals
    del judge

rows = []
for i, (pid, text) in enumerate(prompts):
    row = {"prompt": text[:60].replace("\\n", " "), "len base": len(answers["base"][i]), "len policy": len(answers["policy"][i])}
    for key in ("rm", "judge"):
        if ("base", key) in scores:
            row[f"{key} base"] = round(scores[("base", key)][i], 2)
            row[f"{key} policy"] = round(scores[("policy", key)][i], 2)
    rows.append(row)
frame = pd.DataFrame(rows)
print(frame.to_string(index=False))
for key in ("rm", "judge"):
    if ("base", key) in scores:
        wins = sum(p > b for p, b in zip(scores[("policy", key)], scores[("base", key)]))
        print(f"{key}: policy beats base on {wins} of {len(prompts)} prompts (greedy, {len(prompts)} prompts: no interval)")
'''

PART2_EXAMPLE = '''
i = 0
print("PROMPT:", prompts[i][1][:500])
print("\\nBASE:", tok.decode(answers["base"][i], skip_special_tokens=True)[:800])
print("\\nPOLICY:", tok.decode(answers["policy"][i], skip_special_tokens=True)[:800])
'''

SUMMARY_TEXT = """
## The cluster numbers

The cluster run evaluated each policy on 1,629 held-out prompts with 2 samples per prompt at temperature 1.
The next cell prints the numbers of the staged policy from `results/summary.json` of the lesson.
`win_vs_base_*` is the win rate against the base model (a tie counts 0.5) with a 95 % cluster-bootstrap interval.
Part 2 uses greedy decoding on a few prompts. So its numbers can differ from these.
"""

SUMMARY_CODE = '''
print(json.dumps(EXPECTED, indent=1)[:4000] if EXPECTED else "no cluster numbers in this build")
print(f"notebook run time: {time.time() - start:.0f} s")
'''

CLOSING = """
## Sources

| Source | Reference |
|---|---|
| OpenRLHF | Hu et al., "OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework", arXiv 2405.11143 |
| REINFORCE++ | Hu et al., "REINFORCE++: Stabilizing Critic-Free Policy Optimization with Global Advantage Normalization", arXiv 2501.03262 |
| DPO | Rafailov et al., 2023, arXiv 2305.18290 |
| IPO | Azar et al., 2023, arXiv 2310.12036 |
| cDPO | Mitchell, 2023, "A note on DPO with noisy preferences" |
| KL estimators | Schulman, 2020, "Approximating KL Divergence", joschu.net/blog/kl-approx.html |
| UltraFeedback | Cui et al., 2023, arXiv 2310.01377; binarized by Hugging Face H4 |
| Skywork-Reward-V2 | Liu et al., 2025, arXiv 2507.01352 |
"""


def fill(text: str) -> str:
    for key, value in (("__POLICY_HUB__", POLICY_HUB), ("__RM_HUB__", RM_HUB), ("__BASE_ID__", BASE_ID),
                       ("__BASE_SHA__", BASE_SHA), ("__BASE_SHORT__", BASE_SHA[:7]), ("__JUDGE_ID__", JUDGE_ID),
                       ("__JUDGE_SHA__", JUDGE_SHA), ("__JUDGE_SHORT__", JUDGE_SHA[:7]), ("__DATA_ID__", DATA_ID),
                       ("__DATA_SHA__", DATA_SHA), ("__DATA_SHORT__", DATA_SHA[:7]),
                       ("__UPSTREAM_SHORT__", UPSTREAM_COMMIT[:7]), ("__UPSTREAM__", UPSTREAM_COMMIT),
                       ("__SOURCE_FOLDER__", SOURCE_FOLDER), ("__PROMPT_IDS__", json.dumps(prompt_ids())),
                       ("__EXPECTED__", json.dumps(expected(), separators=(",", ":")))):
        text = text.replace(key, value)
    return text


def writefile(name: str) -> tuple[str, str]:
    return "code", f"%%writefile {SOURCE_FOLDER}/{name}\n" + (LESSON / name).read_text()


def cells() -> list[tuple[str, str]]:
    out = [("markdown", TITLE), ("code", SETTINGS), ("markdown", CODE_INTRO)]
    out += [writefile(name) for name in FILES]
    out += [("markdown", PART1_TEXT), ("code", PART1), ("markdown", PART2_TEXT), ("code", PART2),
            ("code", PART2_EXAMPLE), ("markdown", SUMMARY_TEXT), ("code", SUMMARY_CODE), ("markdown", CLOSING)]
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
    return [name for name in FILES if carried.get(name) != (LESSON / name).read_text()]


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
        print(f"[rlhf_kaggle] text cells: {args.markdown}")
        return
    text = text_of(build())
    if args.check:
        same = NOTEBOOK.exists() and NOTEBOOK.read_text() == text
        print("[rlhf_kaggle] the notebook is up to date" if same else f"[rlhf_kaggle] old: {stale_files() or 'text'}")
        raise SystemExit(0 if same else 1)
    NOTEBOOK.write_text(text)
    print(f"[rlhf_kaggle] wrote {NOTEBOOK.name}: {len(json.loads(text)['cells'])} cells, {len(text) / 1e3:.0f} kB")
    if args.stage:
        folder = Path(args.stage) / SLUG
        folder.mkdir(parents=True, exist_ok=True)
        (folder / NOTEBOOK.name).write_text(text)
        (folder / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(), indent=2) + "\n")
        print(f"[rlhf_kaggle] staged {SLUG}/")


if __name__ == "__main__":
    main()
