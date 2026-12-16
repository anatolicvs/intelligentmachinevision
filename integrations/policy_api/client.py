# SPDX-License-Identifier: Apache-2.0
"""Real-time multi-stream client: replays frame sources at camera pace and asks the served policy.

Each stream is one simulated machine camera. Stream i plays source i mod (number of sources) from a seeded
random start frame, at the source's frame rate (30 frames/s for the two videos), and loops at the end.
Every `fps / rate` frames it sends one clip: the frame and the frame CLIP_GAP_S earlier (same shot).
The capture time of a frame is its due time on the wall clock; the latency of an answer is arrival minus
capture, so it includes queueing, emulated network delay and inference.

Policies: "queue" sends every clip at once; "fresh" keeps one request in flight per stream and replaces a
waiting clip by a newer one (freshness.LatestSlot). Network emulation: each direction of a request sleeps
max(0, rtt/2 + N(0, jitter)) seconds in this process; the network of the node itself stays as it is.
An optional local endpoint (no emulated delay) gets every clip under the fresh policy: the fallback.

The client loads the frames once into memory as JPEG (cache file in the run folder), then starts
`--workers` processes; each runs an asyncio loop for its share of the streams. One JSON line per answer.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import multiprocessing as mp
import pathlib
import pickle
import random
import time

from integrations.policy_api import freshness, frames, pins
from integrations.policy_api.sources import Source, load_sources


def build_cache(sources: list[Source], size, path: pathlib.Path) -> dict:
    """JPEG (base64 text) of every frame of every source at `size`, the shot ids, and the frame rate."""
    if path.exists():
        return pickle.loads(path.read_bytes())
    cache = {}
    for src in sources:
        rate = src.rate()
        jpgs, diffs, prev = [], [0.0], None
        for _, _, rgb in src.frames(tuple(size)):
            jpgs.append(base64.b64encode(frames.jpeg_bytes(rgb)).decode())
            if prev is not None:
                diffs.append(frames.frame_difference(prev, rgb))
            prev = rgb
        shots = frames.shot_ids(len(jpgs), frames.detect_cuts(diffs))
        cache[src.name] = {"machine": src.machine, "fps": rate, "jpgs": jpgs, "shots": shots}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(cache))
    return cache


def clip_pair(shots: list[int], k: int, gap: int) -> int:
    j = max(0, k - gap)
    if shots[j] != shots[k]:
        j = shots.index(shots[k])
    return j


class Net:
    """Emulated network: one-way delay max(0, rtt/2 + N(0, jitter)) in seconds, seeded."""

    def __init__(self, rtt_s: float, jitter_s: float, seed: int):
        self.rtt, self.jitter, self.rng = rtt_s, jitter_s, random.Random(seed)

    def one_way(self) -> float:
        if self.rtt <= 0 and self.jitter <= 0:
            return 0.0
        return max(0.0, self.rtt / 2 + self.rng.gauss(0.0, self.jitter))


async def _post(session, url, body, net: Net | None, timeout_s):
    import aiohttp

    if net is not None:
        await asyncio.sleep(net.one_way())
    try:
        async with session.post(url, json=body, timeout=aiohttp.ClientTimeout(total=timeout_s)) as r:
            if r.status != 200:
                res = {"status": f"http_{r.status}"}
            else:
                res = await r.json()
    except asyncio.TimeoutError:
        res = {"status": "timeout"}
    except Exception as e:  # noqa: BLE001  (a refused or reset connection during a replica crash)
        res = {"status": "error", "error": type(e).__name__}
    if net is not None:
        await asyncio.sleep(net.one_way())
    return res


async def _run_streams(cfg: dict, stream_ids: list[int], cache: dict, out_path: str):
    import aiohttp

    names = list(cache)
    rng = random.Random(cfg["seed"])
    starts = {}
    for s in range(cfg["streams"]):            # same draw in every worker, so stream s gets the same start
        src = names[s % len(names)]
        starts[s] = (src, rng.randrange(len(cache[src]["jpgs"])))
    t0 = cfg["t_start"]
    end = t0 + cfg["duration_s"]
    records = []
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn) as session:
        async def one_stream(s: int):
            src, k0 = starts[s]
            c = cache[src]
            fps, n = c["fps"], len(c["jpgs"])
            step = fps / cfg["rate"]
            gap = int(round(pins.CLIP_GAP_S * fps))
            net = Net(cfg["rtt_s"], cfg["jitter_s"], cfg["seed"] * 100003 + s)
            slots = {"remote": freshness.LatestSlot(), "local": freshness.LatestSlot()}
            tasks = set()
            window = {"open": True}

            def body_of(m: int, cap_wall: float) -> dict:
                k = (k0 + m) % n
                j = clip_pair(c["shots"], k, gap)
                return {"stream": s, "frame": k, "seq": m, "machine": c["machine"], "capture_ts": cap_wall,
                        "images": [c["jpgs"][j], c["jpgs"][k]]}

            async def send(target: str, body: dict):
                url = cfg["urls"][target]
                net_t = net if target == "remote" else None
                t_send = time.time()
                res = await _post(session, url, body, net_t, cfg["timeout_s"])
                t_recv = time.time()
                rec = {"stream": s, "source": src, "frame": body["frame"], "seq": body["seq"], "target": target,
                       "capture_ts": body["capture_ts"], "send_ts": t_send, "recv_ts": t_recv,
                       "status": res.get("status"), "server_ms": res.get("server_ms"),
                       "engine_ms": res.get("engine_ms"), "queue_age_ms": res.get("queue_age_ms"),
                       "pid": res.get("pid"), "phase": (res.get("answer") or {}).get("phase"),
                       "target_point": (res.get("target") or {}).get("point"), "error": res.get("error")}
                records.append(rec)
                if cfg["policy"] == "fresh" or target == "local":
                    nxt = slots[target].done()
                    if nxt is not None and window["open"]:
                        spawn(target, nxt)
                    elif nxt is not None:          # the window is over: the waiting clip is not sent
                        slots[target].dropped += 1

            def spawn(target, body):
                t = asyncio.create_task(send(target, body))
                tasks.add(t)
                t.add_done_callback(tasks.discard)

            m = 0
            while True:
                due_mono = t0 + m * step / fps
                if due_mono >= end:
                    break
                delay = due_mono - time.time()
                if delay > 0:
                    await asyncio.sleep(delay)
                body = body_of(int(round(m * step)), due_mono)
                targets = ["remote"] + (["local"] if "local" in cfg["urls"] else [])
                for tg in targets:
                    if cfg["policy"] == "queue" and tg == "remote":
                        spawn(tg, body)
                    else:
                        b = slots[tg].offer(body)
                        if b is not None:
                            spawn(tg, b)
                m += 1
            # No new requests after the window; the answers in flight come back, up to the timeout.
            window["open"] = False
            stop = time.time() + cfg["timeout_s"]
            while tasks and time.time() < stop:
                await asyncio.wait(set(tasks), timeout=stop - time.time())
            return {"stream": s, "source": src, "due": m, "dropped_remote": slots["remote"].dropped,
                    "dropped_local": slots["local"].dropped}

        summaries = await asyncio.gather(*(one_stream(s) for s in stream_ids))
    with open(out_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    with open(out_path + ".streams.json", "w") as f:
        json.dump(summaries, f)


def _worker(args):
    cfg, ids, cache_path, out_path = args
    cache = pickle.loads(pathlib.Path(cache_path).read_bytes())
    asyncio.run(_run_streams(cfg, ids, cache, out_path))


def run(urls: dict, streams: int, rate: float, duration_s: float, policy: str, out_dir: pathlib.Path,
        cache_path: pathlib.Path, rtt_s: float = 0.0, jitter_s: float = 0.0, workers: int = 8, seed: int = 0,
        timeout_s: float = 30.0, start_in_s: float = 10.0, sources_json=None, t_start: float | None = None) -> dict:
    """Run one load level. Returns the run settings; the records are in out_dir/answers_*.jsonl."""
    out_dir.mkdir(parents=True, exist_ok=True)
    build_cache(load_sources(sources_json), pins.STUDENT_SIZE, cache_path)
    cfg = {"urls": urls, "streams": streams, "rate": rate, "duration_s": duration_s, "policy": policy,
           "rtt_s": rtt_s, "jitter_s": jitter_s, "seed": seed, "timeout_s": timeout_s,
           "t_start": t_start if t_start is not None else time.time() + start_in_s}
    workers = max(1, min(workers, streams))
    parts = [list(range(w, streams, workers)) for w in range(workers)]
    jobs = [(cfg, ids, str(cache_path), str(out_dir / f"answers_{w}.jsonl")) for w, ids in enumerate(parts)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        pool.map(_worker, jobs)
    (out_dir / "settings.json").write_text(json.dumps({k: v for k, v in cfg.items()}, indent=1))
    return cfg


def load_records(out_dir: pathlib.Path) -> tuple[list[dict], list[dict]]:
    recs, streams = [], []
    for p in sorted(out_dir.glob("answers_*.jsonl")):
        recs += [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    for p in sorted(out_dir.glob("answers_*.jsonl.streams.json")):
        streams += json.loads(p.read_text())
    return recs, streams


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", required=True, help="remote endpoint, e.g. http://127.0.0.1:8000/remote/infer")
    ap.add_argument("--local-url", help="fallback endpoint without emulated delay")
    ap.add_argument("--streams", type=int, default=4)
    ap.add_argument("--rate", type=float, default=5.0, help="clips per second for each stream")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--policy", choices=("queue", "fresh"), default="fresh")
    ap.add_argument("--rtt-ms", type=float, default=0.0)
    ap.add_argument("--jitter-ms", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sources", help="JSON list of sources (sources.py); default: the pinned videos")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--cache", type=pathlib.Path)
    args = ap.parse_args()
    urls = {"remote": args.url}
    if args.local_url:
        urls["local"] = args.local_url
    run(urls, args.streams, args.rate, args.duration, args.policy, args.out, args.cache or args.out / "frames.pkl",
        args.rtt_ms / 1e3, args.jitter_ms / 1e3, args.workers, sources_json=args.sources)
    recs, _ = load_records(args.out)
    ok = [r for r in recs if r["status"] == "ok"]
    print(json.dumps({"answers": len(recs), "ok": len(ok)}))


if __name__ == "__main__":
    main()
