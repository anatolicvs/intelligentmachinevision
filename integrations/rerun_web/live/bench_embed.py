"""Throughput of the vLLM embedding server under concurrent requests (ours): what batching buys.

Backend environment, the vLLM server must run (serve_embed.sh):

  python -m integrations.rerun_web.live.bench_embed --out bench_embed.json [--url http://127.0.0.1:8100]

Three measurements, all with the instructions of paraphrases.json (short sentences, 8 to 17 tokens):
  concurrency  C clients, each sends single-instruction requests back to back for a fixed time. vLLM's scheduler
               puts the waiting requests of all clients into one forward pass (continuous batching), so the
               throughput grows with C until the GPU or the HTTP front end is full.
  batch        one request with B instructions (the client batches): no queueing, one pass.
  invariance   the same instruction alone and inside a batch of other instructions: the largest difference of
               the vectors. Without VLLM_BATCH_INVARIANT, kernels may reduce in another order for another batch.
The vLLM /metrics endpoint is read before and after each step (requests, prompt tokens).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import threading
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent


def wordings() -> list[str]:
    p = json.loads((HERE / "paraphrases.json").read_text())
    texts = [t.format(side=s) for t in p["templates"] for s in ("left", "right")]
    return texts + [a["text"] for a in p["adversarial"]]


def percentiles(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"n": len(a), "p50": round(float(np.percentile(a, 50)), 2), "p95": round(float(np.percentile(a, 95)), 2),
            "p99": round(float(np.percentile(a, 99)), 2), "max": round(float(a.max()), 2)}


def scrape(url: str) -> dict:
    """A few counters of the vLLM Prometheus endpoint (names of vLLM 0.35.0, docs/design/metrics.md)."""
    import httpx
    out = {}
    try:
        text = httpx.get(f"{url}/metrics", timeout=10).text
    except Exception:  # noqa: BLE001
        return out
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        for key in ("vllm:request_success_total", "vllm:prompt_tokens_total", "vllm:num_requests_running",
                    "vllm:num_requests_waiting"):
            if line.startswith(key):
                try:
                    out[key] = out.get(key, 0.0) + float(line.rsplit(" ", 1)[1])
                except ValueError:
                    pass
    return out


def concurrency(url: str, model: str, texts: list[str], c: int, seconds: float) -> dict:
    from integrations.rerun_web.live import protocol
    lat: list[float] = []
    errors = [0]
    lock = threading.Lock()
    stop = time.perf_counter() + seconds

    def client(k: int) -> None:
        enc = protocol.VLLMEncoder(url, model, timeout=120)
        i = k
        while time.perf_counter() < stop:
            t = time.perf_counter()
            try:
                enc.embed([texts[i % len(texts)]])
                with lock:
                    lat.append(1000 * (time.perf_counter() - t))
            except Exception:  # noqa: BLE001
                with lock:
                    errors[0] += 1
            i += c
        enc.close()

    before = scrape(url)
    t0 = time.perf_counter()
    threads = [threading.Thread(target=client, args=(k,)) for k in range(c)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall = time.perf_counter() - t0
    after = scrape(url)
    out = {"clients": c, "seconds": round(wall, 2), "requests": len(lat), "errors": errors[0],
           "per_second": round(len(lat) / wall, 1), "latency_ms": percentiles(lat) if lat else {}}
    if "vllm:prompt_tokens_total" in after:
        out["prompt_tokens_per_second"] = round((after["vllm:prompt_tokens_total"]
                                                 - before.get("vllm:prompt_tokens_total", 0.0)) / wall, 1)
    return out


def batches(url: str, model: str, texts: list[str], sizes: list[int], repeats: int) -> list[dict]:
    from integrations.rerun_web.live import protocol
    enc = protocol.VLLMEncoder(url, model, timeout=300)
    rows = []
    for b in sizes:
        items = [texts[i % len(texts)] for i in range(b)]
        enc.embed(items)
        ms = []
        for _ in range(repeats):
            t = time.perf_counter()
            enc.embed(items)
            ms.append(1000 * (time.perf_counter() - t))
        rows.append({"batch": b, "latency_ms": percentiles(ms), "per_second": round(b / (np.median(ms) / 1000), 1)})
    enc.close()
    return rows


def invariance(url: str, model: str, texts: list[str]) -> dict:
    from integrations.rerun_web.live import protocol
    enc = protocol.VLLMEncoder(url, model)
    alone = enc.embed(texts[:1])[0]
    diffs = []
    for b in (2, 8, 32):
        others = [texts[(i % (len(texts) - 1)) + 1] for i in range(b - 1)]
        for pos in (0, b - 1):
            items = others[:pos] + [texts[0]] + others[pos:]
            v = enc.embed(items)[pos]
            diffs.append({"batch": b, "position": pos, "max_abs_diff": float(np.abs(v - alone).max()),
                          "cosine": float(v @ alone / (np.linalg.norm(v) * np.linalg.norm(alone)))})
    again = enc.embed(texts[:1])[0]
    enc.close()
    return {"repeat_alone_max_abs_diff": float(np.abs(again - alone).max()), "in_batch": diffs,
            "max_abs_diff": max(d["max_abs_diff"] for d in diffs)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8100")
    parser.add_argument("--model", default="nemotron-nano-9b-v2-mean")
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 64, 256])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    texts = wordings()
    report = {"texts": len(texts), "invariance": invariance(args.url, args.model, texts)}
    print(f"[bench_embed] invariance: max abs diff {report['invariance']['max_abs_diff']:.3g}", flush=True)
    report["concurrency"] = []
    for c in args.clients:
        row = concurrency(args.url, args.model, texts, c, args.seconds)
        report["concurrency"].append(row)
        print(f"[bench_embed] {c:4d} clients: {row['per_second']:8.1f} requests/s, "
              f"p50 {row['latency_ms'].get('p50')} ms, p95 {row['latency_ms'].get('p95')} ms, "
              f"errors {row['errors']}", flush=True)
    report["batch"] = batches(args.url, args.model, texts, args.batches, args.repeats)
    for row in report["batch"]:
        print(f"[bench_embed] batch {row['batch']:4d}: {row['per_second']:8.1f} instructions/s, "
              f"p50 {row['latency_ms']['p50']} ms", flush=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
