"""Sample answers of one policy on the held-out prompts with vLLM (ours, held-out evaluation, step 1 of 2).

    python reinforcement_learning/openrlhf/generate.py --model DIR --label NAME --prompts prompts_eval.jsonl \
        --out gen_NAME.jsonl

The sampling settings are the rollout settings of the RL runs: temperature 1.0, top-p 1.0, the prompt format of
OpenRLHF (chat.py). With temperature 1.0 the samples come from the policy itself, so the mean of
log pi(y|x) - log pi_base(y|x) over the samples estimates KL(pi || pi_base) (score.py).
One JSON object per answer: prompt_id, sample, prompt, prompt_ids, response_ids, response, finish_reason.
The last line of the log holds the generation throughput.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from chat import prompt_ids


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2, help="samples for each prompt")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--limit", type=int, default=0, help="first N prompts only (0 = all)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.35)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows = [json.loads(line) for line in open(args.prompts)]
    if args.limit:
        rows = rows[: args.limit]
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = [prompt_ids(tok, r["prompt"]) for r in rows]
    llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed, max_model_len=1024,
              gpu_memory_utilization=args.gpu_memory_utilization, enable_prefix_caching=True)
    sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=1.0, max_tokens=args.max_new_tokens,
                        seed=args.seed, skip_special_tokens=False)
    t0 = time.time()
    outs = llm.generate([{"prompt_token_ids": p} for p in ids], sp)
    dt = time.time() - t0
    n_tok = 0
    tmp = Path(args.out + ".part")  # renamed at the end: a stopped job leaves no half file that looks done
    with tmp.open("w") as f:
        for r, p, o in zip(rows, ids, outs):
            for k, c in enumerate(o.outputs):
                n_tok += len(c.token_ids)
                f.write(json.dumps({
                    "policy": args.label, "prompt_id": r["prompt_id"], "sample": k, "prompt": r["prompt"],
                    "prompt_ids": p, "response_ids": list(c.token_ids),
                    "response": tok.decode(c.token_ids, skip_special_tokens=True), "finish_reason": c.finish_reason,
                }, ensure_ascii=False) + "\n")
    tmp.replace(args.out)
    stats = {"policy": args.label, "prompts": len(rows), "samples": len(rows) * args.n, "seconds": round(dt, 2),
             "generated_tokens": n_tok, "tokens_per_s": round(n_tok / dt, 1)}
    Path(args.out).with_suffix(".stats.json").write_text(json.dumps(stats) + "\n")
    print("[generate]", json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
