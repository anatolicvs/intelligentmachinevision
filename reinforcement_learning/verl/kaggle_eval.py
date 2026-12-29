"""GSM8K test score of a base and a post-trained model with plain transformers (ours; for one T4, a CPU or any GPU).

The cluster evaluation (gsm8k_eval.py) uses vLLM and the verl environment. Kaggle has neither. This file repeats
the same protocol with transformers only:

  data     openai/gsm8k, config main, split test, pinned revision; the first N questions (a fixed subset)
  prompt   the question + the instruction of verl's examples/data_preprocess/gsm8k.py:57, one user message,
           the chat template of the model with add_generation_prompt=True
  decoding greedy, at most --max-new-tokens new tokens
  scores   strict and flexible: verl's compute_score, loaded from the upstream text at the pinned commit;
           last_number and format: gsm8k_rewards.py (ours)

A T4 has no bfloat16, so the model runs in float16 there (bfloat16 on newer GPUs, float32 on a CPU).
Another precision and another kernel can change a greedy answer. The notebook counts the answers that agree
with the cluster run.

Usage:
  python -m reinforcement_learning.verl.kaggle_eval --model Qwen/Qwen2.5-1.5B-Instruct --revision SHA \
      --label base --n 250 --out base.json [--source VERL_TREE]
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from reinforcement_learning.verl import gsm8k_rewards
from reinforcement_learning.verl.toy_core_algos import RAW, VERL_COMMIT

DATA_ID = "openai/gsm8k"
DATA_SHA = "740312add88f781978c0658806c59bc2815b9866"
DATA_FILE = "main/test-00000-of-00001.parquet"
BASE_ID = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_SHA = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SCORER = "verl/experimental/reward_loop/reward_score/gsm8k.py"
PREPROCESS = "examples/data_preprocess/gsm8k.py"
INSTRUCTION = 'Let\'s think step by step and output the final answer after "####".'


def upstream_text(rel: str, source: str | None = None) -> str:
    """A file of verl at the pinned commit: from a local tree or from GitHub."""
    if source:
        return (Path(source) / rel).read_text()
    with urllib.request.urlopen(RAW.format(commit=VERL_COMMIT, path=rel), timeout=60) as resp:
        return resp.read().decode()


def load_scorer(source: str | None = None) -> SimpleNamespace:
    """verl's GSM8K scorer. The upstream file imports only `re`, so it runs as it is."""
    namespace: dict = {"__name__": "verl_gsm8k"}
    exec(compile(upstream_text(SCORER, source), "<verl:gsm8k.py>", "exec"), namespace)
    return SimpleNamespace(compute_score=namespace["compute_score"], extract_solution=namespace["extract_solution"])


def ground_truth(answer_raw: str) -> str:
    """The reference number, as examples/data_preprocess/gsm8k.py:27-32 makes it."""
    import re

    found = re.search("#### (\\-?[0-9\\.\\,]+)", answer_raw)
    assert found is not None
    return found.group(0).split("#### ")[1].replace(",", "")


def load_questions(n: int, parquet: str | None = None) -> list[dict]:
    """The first n questions of the test split, with the verl prompt and the reference answer."""
    import pyarrow.parquet as pq

    if parquet is None:
        from huggingface_hub import hf_hub_download

        parquet = hf_hub_download(DATA_ID, DATA_FILE, repo_type="dataset", revision=DATA_SHA)
    rows = pq.read_table(parquet).to_pylist()
    rows = rows[:n] if n else rows
    return [{"i": i, "messages": [{"role": "user", "content": r["question"] + " " + INSTRUCTION}],
             "answer": ground_truth(r["answer"])} for i, r in enumerate(rows)]


def score_texts(texts: list[str], answers: list[str], scorer: SimpleNamespace) -> dict[str, list[int]]:
    """The four 0/1 scores of gsm8k_eval.py, with the scorer of the upstream text."""
    return {
        "strict": [int(scorer.compute_score(t, a, method="strict") == 1.0) for t, a in zip(texts, answers)],
        "flexible": [int(scorer.compute_score(t, a, method="flexible") == 1.0) for t, a in zip(texts, answers)],
        "last_number": [int(gsm8k_rewards.accuracy_reward(t, a, scorer.extract_solution))
                        for t, a in zip(texts, answers)],
        "format": [int(gsm8k_rewards.format_reward(t)) for t in texts],
    }


def pick_dtype(device: str):
    import torch

    if device == "cpu":
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def generate(model_id: str, revision: str | None, questions: list[dict], max_new_tokens: int, batch_size: int,
             device: str) -> tuple[list[dict], dict]:
    """Greedy answers, in the order of `questions`. Batches of similar prompt length, padding on the left."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tok.padding_side = "left"
    dtype = pick_dtype(device)
    try:  # transformers 4.56 and newer name the argument `dtype`, older versions `torch_dtype`
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype=dtype)
    model = model.to(device).eval()
    prompts = [tok.apply_chat_template(q["messages"], add_generation_prompt=True, tokenize=False) for q in questions]
    order = sorted(range(len(prompts)), key=lambda k: len(tok(prompts[k]).input_ids))
    out: list[dict | None] = [None] * len(prompts)
    gen_eos = model.generation_config.eos_token_id
    eos = {tok.eos_token_id, *(gen_eos if isinstance(gen_eos, list) else [gen_eos])} - {None}
    t0 = time.perf_counter()
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([prompts[k] for k in idx], return_tensors="pt", padding=True).to(device)
        with torch.inference_mode():
            gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                                 temperature=None, top_p=None, top_k=None)
        new = gen[:, enc.input_ids.shape[1]:].tolist()
        for k, ids in zip(idx, new):
            stop = next((j for j, t in enumerate(ids) if t in eos), None)
            body = ids if stop is None else ids[:stop]
            out[k] = {"text": tok.decode(body, skip_special_tokens=True), "tokens": len(body) + (stop is not None),
                      "finish": "length" if stop is None else "stop"}
        print(f"[kaggle_eval] {min(start + batch_size, len(order))}/{len(order)} answers, "
              f"{time.perf_counter() - t0:.0f} s", flush=True)
    seconds = time.perf_counter() - t0
    info = {"dtype": str(dtype).replace("torch.", ""), "device": device, "seconds": seconds,
            "torch": torch.__version__, "transformers": __import__("transformers").__version__}
    if device != "cpu":
        info["gpu"] = torch.cuda.get_device_name(0)
    return out, info  # type: ignore[return-value]


def mean_ci(xs: list[float]) -> dict:
    n = len(xs)
    m = sum(xs) / n
    half = 1.96 * math.sqrt(m * (1 - m) / n) if n else float("nan")
    return {"mean": m, "n": n, "ci95_normal": [m - half, m + half]}


def evaluate(model_id: str, revision: str | None, label: str, questions: list[dict], scorer: SimpleNamespace,
             max_new_tokens: int, batch_size: int, device: str) -> dict:
    rows, info = generate(model_id, revision, questions, max_new_tokens, batch_size, device)
    texts = [r["text"] for r in rows]
    scores = score_texts(texts, [q["answer"] for q in questions], scorer)
    tokens = sum(r["tokens"] for r in rows)
    return {"label": label, "questions": len(rows), "max_new_tokens": max_new_tokens,
            **{k: mean_ci([float(x) for x in v]) for k, v in scores.items()},
            "truncated_fraction": sum(r["finish"] == "length" for r in rows) / len(rows),
            "output_tokens_per_second": tokens / info["seconds"], "runtime": info, "per_question": scores,
            "example": {"index": questions[0]["i"], "greedy_completion": texts[0]}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hub id or local folder")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n", type=int, default=250, help="first N test questions (0: all 1319)")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--source", default=None, help="a local verl tree at the pinned commit (else GitHub)")
    ap.add_argument("--parquet", default=None, help="a local copy of the GSM8K test parquet (else the Hub)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    questions = load_questions(args.n, args.parquet)
    result = evaluate(args.model, args.revision, args.label, questions, load_scorer(args.source),
                      args.max_new_tokens, args.batch_size, device)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(f"[kaggle_eval] {args.label}: strict {result['strict']['mean']:.4f} flexible {result['flexible']['mean']:.4f} "
          f"last_number {result['last_number']['mean']:.4f} format {result['format']['mean']:.4f} "
          f"on {result['questions']} questions, {result['runtime']['seconds']:.0f} s on {device}")


if __name__ == "__main__":
    main()
