"""Score a model on the GSM8K test split with the prompt and the scorer of verl (ours; runs in the verl environment).

Protocol (fixed before any run, the same for every model):
  data      test.parquet of the upstream script examples/data_preprocess/gsm8k.py: 1319 questions, each with the
            suffix 'Let's think step by step and output the final answer after "####".' as one user message
  prompt    the chat template of the model, add_generation_prompt=True (as verl's RL dataset does)
  decoding  vLLM, greedy (temperature 0), at most 1024 new tokens, one answer for each question
  score     verl's GSM8K scorer, imported (verl/experimental/reward_loop/reward_score/gsm8k.py):
              strict    the number after the last "#### " equals the reference (the training reward)
              flexible  verl's flexible score: the last number of the answer, as text, equals the reference
              last_number  as flexible, but commas, "$" and a final "." go away first (our accuracy_reward)
            plus format_reward of gsm8k_rewards.py: the answer ends with the line "#### NUMBER"

The work is split over the GPUs: one process for each GPU (CUDA_VISIBLE_DEVICES), every N-th question.

Usage (verl environment, from the repository root):
  python -m reinforcement_learning.verl.gsm8k_eval --model MODEL_DIR --label base --data TEST_PARQUET \
      --out results.json --gpus 0,1,2,3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time

MAX_NEW_TOKENS = 1024


def mean_ci(values: list[float]) -> dict:
    """Mean and a normal 95 % interval of 0/1 or real values."""
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    half = 1.96 * math.sqrt(var / n)
    return {"mean": mean, "ci95_normal": [mean - half, mean + half], "n": n}


def public_model_name(model: str) -> str:
    """A Hub id stays. A local folder keeps only its last two parts: no machine paths in a result file."""
    if not model.startswith("/"):
        return model
    return "local:" + "/".join(model.rstrip("/").split("/")[-2:])


def load_prompts(data: str, limit: int = 0) -> tuple[list[list[dict]], list[str]]:
    import pyarrow.parquet as pq

    table = pq.read_table(data).to_pylist()
    if limit:
        table = table[:limit]
    prompts = [list(row["prompt"]) for row in table]
    answers = [row["reward_model"]["ground_truth"] for row in table]
    return prompts, answers


def score_texts(texts: list[str], answers: list[str]) -> dict[str, list[int]]:
    """The four 0/1 scores for each answer, in order."""
    from verl.experimental.reward_loop.reward_score import gsm8k

    from reinforcement_learning.verl.gsm8k_rewards import accuracy_reward, format_reward

    return {
        "strict": [int(gsm8k.compute_score(t, a, method="strict") == 1.0) for t, a in zip(texts, answers)],
        "flexible": [int(gsm8k.compute_score(t, a, method="flexible") == 1.0) for t, a in zip(texts, answers)],
        "last_number": [int(accuracy_reward(t, a)) for t, a in zip(texts, answers)],
        "format": [int(format_reward(t)) for t in texts],
    }


def run_worker(args: argparse.Namespace) -> None:
    """One GPU: generate the answers of every N-th question and write them to a shard file."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    prompts, _ = load_prompts(args.data, args.limit)
    idx = list(range(args.shard, len(prompts), args.num_shards))
    tok = AutoTokenizer.from_pretrained(args.model)
    texts = [tok.apply_chat_template(prompts[i], tokenize=False, add_generation_prompt=True) for i in idx]
    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_memory, max_model_len=512 + MAX_NEW_TOKENS,
              seed=args.seed, enable_prefix_caching=False)
    t0 = time.time()
    outs = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS, seed=args.seed))
    secs = time.time() - t0
    rows = []
    for i, out in zip(idx, outs):
        o = out.outputs[0]
        rows.append({"i": i, "text": o.text, "tokens": len(o.token_ids), "finish": o.finish_reason,
                     "last_is_eos": bool(len(o.token_ids)) and o.token_ids[-1] == tok.eos_token_id})
    with open(args.shard_out, "w") as f:
        json.dump({"seconds": secs, "rows": rows}, f)


def summarize(label: str, model: str, rows: list[dict], answers: list[str], seconds: list[float]) -> dict:
    rows = sorted(rows, key=lambda r: r["i"])
    texts = [r["text"] for r in rows]
    scores = score_texts(texts, answers)
    tokens = [r["tokens"] for r in rows]
    return {
        "label": label,
        "model": public_model_name(model),
        "protocol": "verl GSM8K prompt, chat template, greedy, max 1024 new tokens, full test split",
        "questions": len(rows),
        "strict": mean_ci([float(x) for x in scores["strict"]]),
        "flexible": mean_ci([float(x) for x in scores["flexible"]]),
        "last_number": mean_ci([float(x) for x in scores["last_number"]]),
        "format": mean_ci([float(x) for x in scores["format"]]),
        "completion_tokens_mean": sum(tokens) / len(tokens),
        "truncated_fraction": sum(r["finish"] == "length" for r in rows) / len(rows),
        "finish_reason_stop_fraction": sum(r["finish"] == "stop" for r in rows) / len(rows),
        "generation_seconds_per_shard": [round(s, 1) for s in seconds],
        "output_tokens_per_second": sum(tokens) / max(seconds),
        "per_question": scores,
        "example": {"index": rows[0]["i"], "greedy_completion": texts[0]},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model folder (Hugging Face format)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--data", required=True, help="test.parquet of examples/data_preprocess/gsm8k.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="0", help="comma-separated GPU indices, one process for each")
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (0: all 1319)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-memory", type=float, default=0.85)
    ap.add_argument("--shard", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--num-shards", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--shard-out", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.shard >= 0:
        run_worker(args)
        return

    gpus = [g for g in args.gpus.split(",") if g != ""]
    _, answers = load_prompts(args.data, args.limit)
    with tempfile.TemporaryDirectory() as tmp:
        procs = []
        for k, g in enumerate(gpus):
            out = os.path.join(tmp, f"shard{k}.json")
            cmd = [sys.executable, "-m", "reinforcement_learning.verl.gsm8k_eval", "--model", args.model,
                   "--label", args.label, "--data", args.data, "--out", args.out, "--limit", str(args.limit),
                   "--seed", str(args.seed), "--gpu-memory", str(args.gpu_memory), "--shard", str(k),
                   "--num-shards", str(len(gpus)), "--shard-out", out]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g)
            procs.append((subprocess.Popen(cmd, env=env), out))
        codes = [p.wait() for p, _ in procs]
        if any(codes):
            sys.exit(f"[gsm8k_eval] a shard failed: exit codes {codes}")
        rows, seconds = [], []
        for _, out in procs:
            shard = json.load(open(out))
            rows += shard["rows"]
            seconds.append(shard["seconds"])
    result = summarize(args.label, args.model, rows, answers, seconds)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    # All completions, so a later check can score them again without a new generation.
    with open(os.path.splitext(args.out)[0] + ".completions.jsonl", "w") as f:
        for r in sorted(rows, key=lambda r: r["i"]):
            f.write(json.dumps({"i": r["i"], "answer": answers[r["i"]], "text": r["text"], "tokens": r["tokens"],
                                "finish": r["finish"]}) + "\n")
    print(f"[gsm8k_eval] {args.label}: strict {result['strict']['mean']:.4f} flexible {result['flexible']['mean']:.4f} "
          f"last_number {result['last_number']['mean']:.4f} format {result['format']['mean']:.4f} "
          f"on {result['questions']} questions, {len(gpus)} GPUs")


if __name__ == "__main__":
    main()
