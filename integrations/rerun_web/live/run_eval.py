"""Evaluations of the live service through its HTTP API (ours): policy parity, new wordings, load test.

Backend environment; backend.py must run. Every episode goes through POST /api/episodes like a visitor's, so
the numbers include the queue, the vLLM call, the wire.py hops and the Rerun logging.

  python -m integrations.rerun_web.live.run_eval parity      --out parity_policy.json [--seeds 10]
  python -m integrations.rerun_web.live.run_eval paraphrases --out paraphrases.json
  python -m integrations.rerun_web.live.run_eval load        --out load.json [--sessions 1 2 4 ...]

parity       the checkpoint's 4 instructions, the same seeds, once with the stored vector and once with the vLLM
             vector (centered with the checkpoint's text_center). Same seed, same GPU: a difference comes only
             from the vector.
paraphrases  the wordings of paraphrases.json (fixed before the first run), vLLM vectors.
load         N sessions submitted at the same moment, for each N: accepted, refused (429), queue wait, episode
             time, action latency, episodes per minute.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import threading
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
EVAL_SEED = 10_000                      # vla/nemotron_vla/pins.py SO101_EVAL_SEED


def eval_seeds(side: str, n: int) -> list[int]:
    """The lesson's evaluation plan: data.episode_plan(10000, n, ["left", "right"]) puts left on even seeds."""
    first = EVAL_SEED + (0 if side == "left" else 1)
    return [first + 2 * i for i in range(n)]


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def side_of(text: str) -> str:
    return "right" if "right" in text else "left"


class Client:
    def __init__(self, base: str):
        import httpx
        self.base = base.rstrip("/")
        self.http = httpx.Client(base_url=self.base, timeout=60)
        self.config = self.http.get("/api/config").json()

    def submit(self, instruction: str, goal: str | None, seed: int, source: str = "vllm") -> tuple[int, dict]:
        r = self.http.post("/api/episodes", json={"instruction": instruction, "goal": goal, "seed": seed,
                                                  "vector_source": source})
        return r.status_code, r.json()

    def wait(self, sid: str, poll: float = 0.5, timeout: float = 1800) -> dict:
        t0 = time.time()
        while time.time() - t0 < timeout:
            s = self.http.get(f"/api/episodes/{sid}").json()
            if s["status"] in ("done", "error", "timeout"):
                return s
            time.sleep(poll)
        raise TimeoutError(sid)

    def run_all(self, jobs: list[dict], in_flight: int) -> list[dict]:
        """Run jobs ({instruction, goal, seed, source, ...}) with at most `in_flight` sessions open at a time."""
        out: list[dict | None] = [None] * len(jobs)
        sem = threading.Semaphore(in_flight)
        lock = threading.Lock()
        done = [0]

        def one(i: int, job: dict) -> None:
            with sem:
                import httpx
                http = httpx.Client(base_url=self.base, timeout=60)
                while True:
                    r = http.post("/api/episodes", json={"instruction": job["instruction"], "goal": job["goal"],
                                                         "seed": job["seed"], "vector_source": job["source"]})
                    if r.status_code != 429:
                        break
                    time.sleep(2.0)
                r.raise_for_status()
                sid = r.json()["id"]
                while True:
                    s = http.get(f"/api/episodes/{sid}").json()
                    if s["status"] in ("done", "error", "timeout"):
                        break
                    time.sleep(0.5)
                http.close()
                out[i] = dict(job, session=s)
                with lock:
                    done[0] += 1
                    if done[0] % 10 == 0 or done[0] == len(jobs):
                        print(f"[run_eval] {done[0]}/{len(jobs)} episodes", flush=True)

        threads = [threading.Thread(target=one, args=(i, j)) for i, j in enumerate(jobs)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return out  # type: ignore[return-value]


def row(r: dict) -> dict:
    s = r["session"]
    o = s.get("outcome") or {}
    return {k: r[k] for k in r if k != "session"} | {
        "status": s["status"], "verdict": s.get("verdict"), "nearest": o.get("nearest"), "cube": o.get("cube"),
        "dist": o.get("dist"), "embed_ms": None if s.get("embed_s") is None else round(1000 * s["embed_s"], 2),
        "episode_s": s.get("episode_s"), "action_p50_ms": (s.get("action_ms") or {}).get("p50"),
        "slot": s.get("slot"), "text": s.get("text"), "error": s.get("error"), "id": s["id"]}


def tally(rows: list[dict]) -> dict:
    n = len(rows)
    k = sum(r["verdict"] == "success" for r in rows)
    left = sum(r["nearest"] == "left" for r in rows)
    return {"episodes": n, "success": k, "rate": round(k / n, 4) if n else None, "wilson95": wilson(k, n),
            "nearest_left": left, "nearest_right": sum(r["nearest"] == "right" for r in rows),
            "errors": sum(r["status"] != "done" for r in rows)}


def cmd_parity(c: Client, args) -> dict:
    texts = c.config["texts"]
    jobs = [{"instruction": t, "goal": side_of(t), "seed": s, "source": src, "repeat": False}
            for t in texts for s in eval_seeds(side_of(t), args.seeds) for src in ("stored", "vllm")]
    # The run-to-run noise: the stored vector a second time on the first 2 seeds (other slot, same GPU type).
    jobs += [{"instruction": t, "goal": side_of(t), "seed": s, "source": "stored", "repeat": True}
             for t in texts for s in eval_seeds(side_of(t), min(2, args.seeds))]
    rows = [row(r) for r in c.run_all(jobs, args.in_flight)]
    repeats = []
    for r in rows:
        if r["repeat"]:
            a = next((x for x in rows if not x["repeat"] and x["source"] == "stored"
                      and x["instruction"] == r["instruction"] and x["seed"] == r["seed"]), None)
            if a is not None and a["cube"] and r["cube"]:
                repeats.append({"instruction": r["instruction"], "seed": r["seed"], "slots": [a["slot"], r["slot"]],
                                "same_verdict": a["verdict"] == r["verdict"],
                                "cube_diff_m": float(np.linalg.norm(np.asarray(a["cube"]) - np.asarray(r["cube"])))})
    rows = [r for r in rows if not r["repeat"]]
    pairs = []
    for t in texts:
        for s in eval_seeds(side_of(t), args.seeds):
            a = next(r for r in rows if r["instruction"] == t and r["seed"] == s and r["source"] == "stored")
            b = next(r for r in rows if r["instruction"] == t and r["seed"] == s and r["source"] == "vllm")
            d = None if a["cube"] is None or b["cube"] is None else \
                float(np.linalg.norm(np.asarray(a["cube"]) - np.asarray(b["cube"])))
            pairs.append({"instruction": t, "seed": s, "stored": a["verdict"], "vllm": b["verdict"],
                          "same_verdict": a["verdict"] == b["verdict"], "cube_diff_m": d,
                          "max_abs_diff_vector": (b["text"] or {}).get("max_abs_diff_to_stored")})
    by_text = {}
    for t in texts:
        by_text[t] = {src: tally([r for r in rows if r["instruction"] == t and r["source"] == src])
                      for src in ("stored", "vllm")}
        diffs = [p["cube_diff_m"] for p in pairs if p["instruction"] == t and p["cube_diff_m"] is not None]
        by_text[t]["cube_diff_m"] = {"max": max(diffs), "mean": float(np.mean(diffs))} if diffs else None
        by_text[t]["same_verdict"] = sum(p["same_verdict"] for p in pairs if p["instruction"] == t)
    lesson = reference(args.deploy) if args.deploy else None
    if lesson:
        for r in rows:
            ref = lesson.get((r["instruction"], r["seed"]))
            if ref and r["cube"]:
                r["lesson_cube_diff_m"] = float(np.linalg.norm(np.asarray(r["cube"]) - np.asarray(ref["cube"])))
                r["lesson_verdict"] = "success" if ref["success"] else ("wrong side" if ref["nearest"] != ref["goal"]
                                                                        else "missed")
    return {"seeds_per_text": args.seeds, "by_text": by_text, "pairs": pairs, "episodes": rows, "repeats": repeats,
            "all_same_verdict": all(p["same_verdict"] for p in pairs)}


def reference(path: pathlib.Path) -> dict:
    """(instruction, seed) -> episode record of the lesson's deploy.json (vla/nemotron_vla so101_sim deploy)."""
    d = json.loads(path.read_text())
    out = {}
    for part in d["instruction_sets"].values():
        for e in part["episodes"]:
            out[(e["instruction"], e["seed"])] = e
    return out


def cmd_paraphrases(c: Client, args) -> dict:
    p = json.loads((HERE / "paraphrases.json").read_text())
    # The file fixes 4 seeds. --seeds-per-wording N runs the first N seeds of the same plan: more data, same rule.
    n = args.seeds_per_wording or p["seeds_per_wording"]
    jobs = []
    for i, t in enumerate(p["templates"]):
        for side in ("left", "right"):
            text = t.format(side=side)
            jobs += [{"instruction": text, "goal": side, "seed": s, "source": "vllm", "group": "paraphrase",
                      "template": i} for s in eval_seeds(side, n)]
    for a in p["adversarial"]:
        jobs += [{"instruction": a["text"], "goal": a["side"], "seed": s, "source": "vllm", "group": "adversarial",
                  "kind": a["kind"]} for s in eval_seeds(a["side"], n)]
    rows = [row(r) for r in c.run_all(jobs, args.in_flight)]
    out = {"seeds_per_wording": n, "episodes": rows}
    for g in ("paraphrase", "adversarial"):
        rs = [r for r in rows if r["group"] == g]
        out[g] = {"all": tally(rs), "left": tally([r for r in rs if r["goal"] == "left"]),
                  "right": tally([r for r in rs if r["goal"] == "right"])}
    out["by_wording"] = {}
    for r in rows:
        w = out["by_wording"].setdefault(r["instruction"], {"goal": r["goal"], "group": r["group"], "rows": []})
        w["rows"].append(r)
    for text, w in out["by_wording"].items():
        rs = w.pop("rows")
        w.update(tally(rs))
        w["side_axis"] = (rs[0]["text"] or {}).get("side")
    return out


def cmd_load(c: Client, args) -> dict:
    import httpx
    texts = c.config["texts"][:2]
    results = []
    for n in args.sessions:
        jobs = [{"instruction": texts[i % 2], "goal": side_of(texts[i % 2]),
                 "seed": eval_seeds(side_of(texts[i % 2]), i // 2 + 1)[-1]} for i in range(n)]
        barrier = threading.Barrier(n)
        out: list[dict | None] = [None] * n

        def one(i: int, job: dict, barrier=barrier, out=out) -> None:
            http = httpx.Client(base_url=c.base, timeout=60)
            barrier.wait()
            t = time.time()
            r = http.post("/api/episodes", json=dict(job, vector_source="vllm"))
            if r.status_code == 429:
                out[i] = {"refused": True}
                http.close()
                return
            sid = r.json()["id"]
            while True:
                s = http.get(f"/api/episodes/{sid}", params={"raw": True}).json()
                if s["status"] in ("done", "error", "timeout"):
                    break
                time.sleep(0.5)
            http.close()
            out[i] = {"refused": False, "session": s, "client_s": time.time() - t}

        t0 = time.time()
        threads = [threading.Thread(target=one, args=(i, j)) for i, j in enumerate(jobs)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        wall = time.time() - t0
        ok = [o for o in out if o and not o["refused"]]
        sessions = [o["session"] for o in ok]
        done = [s for s in sessions if s["status"] == "done"]
        actions = [1000 * a for s in done for a in s["action_s"]]
        compute = [1000 * a for s in done for a in s["compute_s"]]

        def pct(v):
            return {"p50": round(float(np.percentile(v, 50)), 2), "p95": round(float(np.percentile(v, 95)), 2)} \
                if len(v) else None
        metrics = c.http.get("/metrics").text
        gpu_mem = {}
        for line in metrics.splitlines():
            if line.startswith("vla_live_gpu_memory_used_bytes{"):
                gpu = line.split('gpu="')[1].split('"')[0]
                gpu_mem[gpu] = round(float(line.rsplit(" ", 1)[1]) / 2**30, 2)
        res = {"sessions": n, "refused": sum(1 for o in out if o and o["refused"]), "accepted": len(ok),
               "done": len(done), "errors": len(sessions) - len(done), "wall_s": round(wall, 2),
               "episodes_per_min": round(60 * len(done) / wall, 2),
               "queue_wait_s": pct([s["queue_wait_s"] for s in done]),
               "episode_s": pct([s["episode_s"] for s in done]),
               "request_s": pct([s["request_s"] for s in done]),
               "embed_ms": pct([1000 * s["embed_s"] for s in done if s.get("embed_s") is not None]),
               "action_ms": pct(actions), "policy_compute_ms": pct(compute),
               "success": sum(s["verdict"] == "success" for s in done), "gpu_memory_gib": gpu_mem}
        results.append(res)
        print(f"[run_eval] load {n:3d}: accepted {res['accepted']}, refused {res['refused']}, "
              f"{res['episodes_per_min']} episodes/min, episode p50 {(res['episode_s'] or {}).get('p50')} s, "
              f"queue p95 {(res['queue_wait_s'] or {}).get('p95')} s, action p95 {(res['action_ms'] or {}).get('p95')} ms",
              flush=True)
        time.sleep(2)
    return {"slots": c.config["slots"], "max_queue": c.config["max_queue"], "runs": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("parity", "paraphrases", "load"))
    parser.add_argument("--base", default="http://127.0.0.1:9300")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--seeds", type=int, default=10, help="parity: seeds for each instruction")
    parser.add_argument("--seeds-per-wording", type=int, default=0,
                        help="paraphrases: seeds for each wording (0: the value in paraphrases.json)")
    parser.add_argument("--in-flight", type=int, default=0, help="open sessions at a time (0: the slot count)")
    parser.add_argument("--deploy", type=pathlib.Path, default=None, help="parity: the lesson's deploy.json")
    parser.add_argument("--sessions", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16, 24, 32, 48])
    args = parser.parse_args()
    c = Client(args.base)
    if args.in_flight <= 0:
        args.in_flight = int(c.config["slots"])
    t0 = time.time()
    report = {"parity": cmd_parity, "paraphrases": cmd_paraphrases, "load": cmd_load}[args.what](c, args)
    report["wall_s"] = round(time.time() - t0, 1)
    report["config"] = c.config
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    summary = {k: v for k, v in report.items() if k in ("by_text", "paraphrase", "adversarial", "all_same_verdict",
                                                         "wall_s")}
    print(json.dumps(summary, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
