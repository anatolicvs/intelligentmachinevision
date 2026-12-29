"""Load test of a vLLM OpenAI-compatible server with GSM8K prompts (ours; runs in the verl environment).

For each concurrency level C, the client keeps C requests in flight until it has sent N(C) = max(64, 4 C)
requests. Each request streams one chat completion (greedy, at most --max-tokens new tokens).
It measures, for each level:
  latency     end-to-end seconds of each request: p50, p95, p99
  ttft        seconds to the first streamed token: p50, p95
  throughput  requests/s and output tokens/s over the wall time of the level
After each level it reads /metrics (the Prometheus text of vLLM) and keeps the series of KEEP_METRICS.

Workloads:
  zero_shot  the verl GSM8K prompt alone (a short shared prefix: the system text of the chat template)
  few_shot   K solved train questions in front of each test question (a long shared prefix): the case
             where automatic prefix caching can skip prefill work

Usage (verl environment, the server runs already):
  python -m reinforcement_learning.verl.serve_bench --url http://127.0.0.1:8000 --model NAME \
      --data TEST_PARQUET --train TRAIN_PARQUET --workload few_shot --levels 1,8,32,128 --out bench.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time

import numpy as np

KEEP_METRICS = re.compile(
    r"^vllm:(prompt_tokens_total|generation_tokens_total|request_success_total|prefix_cache_queries_total|"
    r"prefix_cache_hits_total|num_preemptions_total|kv_cache_usage_perc|gpu_cache_usage_perc|"
    r"time_to_first_token_seconds_(sum|count)|e2e_request_latency_seconds_(sum|count)|"
    r"request_prefill_time_seconds_(sum|count)|request_decode_time_seconds_(sum|count))\b"
)


def build_prompts(data: str, train: str, workload: str, shots: int) -> list[list[dict]]:
    import pyarrow.parquet as pq

    test = pq.read_table(data).to_pylist()
    msgs = [list(row["prompt"]) for row in test]
    if workload == "zero_shot":
        return msgs
    rows = pq.read_table(train).to_pylist()[:shots]
    prefix = "\n\n".join(
        f"Question: {r['extra_info']['question']}\nAnswer: {r['extra_info']['answer']}" for r in rows
    )
    return [[{"role": "user", "content": prefix + "\n\nQuestion: " + m[0]["content"]}] for m in msgs]


def parse_metrics(text: str) -> dict[str, float]:
    """Sum each kept series of the Prometheus text over its labels."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#") or not KEEP_METRICS.match(line):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        try:
            value = float(line.rsplit(" ", 1)[1])
        except ValueError:
            continue
        out[name] = out.get(name, 0.0) + value
    return out


async def one_request(session, url, model, messages, max_tokens) -> dict:
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
            "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    ttft = None
    tokens = 0
    async with session.post(f"{url}/v1/chat/completions", json=body) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            if chunk.get("usage"):
                tokens = chunk["usage"]["completion_tokens"]
            if ttft is None and chunk.get("choices") and chunk["choices"][0]["delta"].get("content"):
                ttft = time.perf_counter() - t0
    return {"latency": time.perf_counter() - t0, "ttft": ttft if ttft is not None else float("nan"),
            "tokens": tokens}


async def run_level(url, model, prompts, concurrency, n_requests, max_tokens) -> tuple[dict, str]:
    import aiohttp

    timeout = aiohttp.ClientTimeout(total=None, sock_read=600)
    results: list[dict] = []
    queue = list(range(n_requests))

    # limit=0: without it aiohttp opens at most 100 connections, and a level above 100 would not be reached.
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
        async def worker():
            while queue:
                k = queue.pop(0)
                results.append(await one_request(session, url, model, prompts[k % len(prompts)], max_tokens))

        t0 = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall = time.perf_counter() - t0
        async with session.get(f"{url}/metrics") as resp:
            metrics_text = await resp.text()

    lat = np.array([r["latency"] for r in results])
    ttft = np.array([r["ttft"] for r in results])
    toks = np.array([r["tokens"] for r in results])
    pct = lambda a, q: float(np.nanpercentile(a, q))  # noqa: E731
    return {
        "concurrency": concurrency,
        "requests": len(results),
        "wall_seconds": wall,
        "requests_per_second": len(results) / wall,
        "output_tokens_per_second": float(toks.sum()) / wall,
        "output_tokens_mean": float(toks.mean()),
        "latency_seconds": {"p50": pct(lat, 50), "p95": pct(lat, 95), "p99": pct(lat, 99), "mean": float(lat.mean())},
        "ttft_seconds": {"p50": pct(ttft, 50), "p95": pct(ttft, 95), "mean": float(np.nanmean(ttft))},
        "tpot_seconds_mean": float(np.nanmean((lat - ttft) / np.maximum(toks - 1, 1))),
        "prometheus_after": parse_metrics(metrics_text),
    }, metrics_text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--data", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--workload", choices=["zero_shot", "few_shot"], default="zero_shot")
    ap.add_argument("--shots", type=int, default=8)
    ap.add_argument("--levels", default="1,8,32,128")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics-out", default="", help="raw Prometheus text after the last level")
    args = ap.parse_args()

    prompts = build_prompts(args.data, args.train, args.workload, args.shots)
    levels = [int(x) for x in args.levels.split(",")]
    # One warm-up request, so that the cost of the first request does not count.
    asyncio.run(run_level(args.url, args.model, prompts, 1, 1, args.max_tokens))
    out = {"label": args.label, "workload": args.workload, "shots": args.shots if args.workload == "few_shot" else 0,
           "max_tokens": args.max_tokens, "levels": []}
    text = ""
    offset = 0
    for c in levels:
        n = max(64, 4 * c)
        # Each level takes the next block of test prompts, so no question is in the prefix cache of an earlier
        # level. The solved examples of few_shot are: every request shares them.
        level_prompts = prompts[offset:] + prompts[:offset]
        offset = (offset + n) % len(prompts)
        res, text = asyncio.run(run_level(args.url, args.model, level_prompts, c, n, args.max_tokens))
        out["levels"].append(res)
        print(f"[serve_bench] {args.label} {args.workload} c={c}: {res['requests_per_second']:.2f} req/s "
              f"{res['output_tokens_per_second']:.0f} tok/s p50 {res['latency_seconds']['p50']:.2f} s "
              f"p95 {res['latency_seconds']['p95']:.2f} s ttft p50 {res['ttft_seconds']['p50'] * 1000:.0f} ms")
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    if args.metrics_out:
        with open(args.metrics_out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
