# SPDX-License-Identifier: Apache-2.0
"""Pure functions that turn client records and GPU samples into the numbers of the results files.

A record is one answer line of client.py: capture_ts, send_ts, recv_ts (wall clock, s), status, target
(remote or local), stream, seq. Latency = recv_ts - capture_ts.
"""

from __future__ import annotations

import csv
import math

from integrations.policy_api import freshness, stats


def run_summary(recs: list[dict], streams: list[dict], duration_s: float, target: str = "remote") -> dict:
    """Answers, failures, drops and latency of one client run for one target."""
    rs = [r for r in recs if r["target"] == target]
    ok = [r for r in rs if r["status"] == "ok"]
    due = sum(s["due"] for s in streams)
    by = {}
    for r in rs:
        by[r["status"]] = by.get(r["status"], 0) + 1
    dropped_client = sum(s[f"dropped_{target}"] for s in streams)
    lat = [(r["recv_ts"] - r["capture_ts"]) * 1e3 for r in ok]
    srv = [r["server_ms"] for r in ok if r.get("server_ms") is not None]
    out = {"clips_due": due, "requests": len(rs), "status_counts": by, "dropped_client": dropped_client,
           "answered": len(ok), "answered_share": len(ok) / due if due else None,
           "answers_per_s": len(ok) / duration_s if duration_s else None,
           "latency_ms": stats.latency_summary(lat), "server_ms": stats.latency_summary(srv)}
    return out


def realtime_ok(summary: dict, deadline_ms: float, min_share: float = 0.95) -> bool:
    """A load level is real time if the policy answers at least min_share of the clips that were due and the
    p95 latency from capture to answer is at most the deadline."""
    lat = summary["latency_ms"]
    return bool(summary["answered_share"] is not None and summary["answered_share"] >= min_share
                and lat.get("count", 0) > 0 and lat["p95_ms"] <= deadline_ms)


def timeline(recs: list[dict], t0: float, t1: float, bin_s: float = 1.0, target: str = "remote") -> dict:
    """Per bin of the arrival time: answers, failures and the largest latency (ms)."""
    n = int(math.ceil((t1 - t0) / bin_s))
    ok, bad, worst = [0] * n, [0] * n, [0.0] * n
    for r in recs:
        if r["target"] != target:
            continue
        i = int((r["recv_ts"] - t0) / bin_s)
        if not 0 <= i < n:
            continue
        if r["status"] == "ok":
            ok[i] += 1
            worst[i] = max(worst[i], (r["recv_ts"] - r["capture_ts"]) * 1e3)
        elif r["status"] != "stale":
            bad[i] += 1
    return {"t0": t0, "bin_s": bin_s, "ok": ok, "failed": bad, "max_latency_ms": worst}


def decision_ages(recs: list[dict], rate: float, t0: float, t1: float, deadline_s: float,
                  use_local: bool) -> dict:
    """Age of the decision in use at each control tick (rate Hz) of each stream, pooled over the streams.

    Remote only: the newest remote answer that has arrived. With the fallback: the remote answer if its age is
    at most the deadline, else the newer of the remote and the local answer.
    """
    by_stream: dict = {}
    for r in recs:
        if r["status"] != "ok":
            continue
        by_stream.setdefault(r["stream"], {"remote": [], "local": []})[r["target"]].append(
            (r["recv_ts"], r["capture_ts"]))
    ages, used_local, ticks_total = [], 0, 0
    for s, d in by_stream.items():
        ticks = [t0 + k / rate for k in range(int((t1 - t0) * rate))]
        a_rem = freshness.decision_age(d["remote"], ticks)
        a_loc = freshness.decision_age(d["local"], ticks) if use_local else [None] * len(ticks)
        for ar, al in zip(a_rem, a_loc):
            ticks_total += 1
            if use_local and (ar is None or ar > deadline_s) and al is not None and (ar is None or al < ar):
                ages.append(al)
                used_local += 1
            elif ar is not None:
                ages.append(ar)
    ms = [a * 1e3 for a in ages]
    late = sum(a > deadline_s for a in ages)
    return {"ticks": ticks_total, "with_decision": len(ages), "age_ms": stats.latency_summary(ms),
            "over_deadline": stats.proportion(late, len(ages)) if ages else None,
            "local_share": used_local / len(ages) if ages else None}


def gpu_window(csv_path, t0: float, t1: float) -> dict:
    """Mean and max utilization and memory of each GPU between t0 and t1 (Unix s) from the nvidia-smi CSV.

    Columns: timestamp, index, utilization.gpu [%], memory.used [MiB], memory.total [MiB], power.draw [W],
    as written by `nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw
    --format=csv,noheader,nounits`. The timestamp is local time "YYYY/MM/DD HH:MM:SS.mmm".
    """
    import datetime

    per: dict = {}
    with open(csv_path) as f:
        for row in csv.reader(f):
            if len(row) < 6 or not row[1].strip().isdigit():
                continue
            ts = datetime.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
            if not t0 <= ts <= t1:
                continue
            g = int(row[1])
            d = per.setdefault(g, {"util": [], "mem": [], "total": float(row[4]), "power": []})
            d["util"].append(float(row[2]))
            d["mem"].append(float(row[3]))
            try:
                d["power"].append(float(row[5]))
            except ValueError:
                pass
    out = {}
    for g, d in sorted(per.items()):
        out[str(g)] = {"samples": len(d["util"]), "util_mean": sum(d["util"]) / len(d["util"]),
                       "util_max": max(d["util"]), "mem_used_mib_max": max(d["mem"]),
                       "mem_total_mib": d["total"], "mem_frac_max": max(d["mem"]) / d["total"],
                       "power_mean_w": sum(d["power"]) / len(d["power"]) if d["power"] else None}
    return out


METRIC_KEYS = ("kv_cache_usage", "num_requests_running", "num_requests_waiting", "gpu_cache_usage")


def metrics_window(jsonl_path, t0: float, t1: float, keys=METRIC_KEYS) -> dict:
    """vLLM gauges from the Ray metrics scrape (bench.py) between t0 and t1.

    Each scrape line is `name{labels} value`; one engine replica gives one label set. For each gauge whose name
    contains one of `keys`: the largest value of one replica, and the largest sum over the replicas in one scrape.
    """
    import json
    import re

    pat = re.compile(r"^([^{\s]+)(\{[^}]*\})?\s+([-+0-9.eE]+|NaN)$")
    out: dict = {}
    try:
        lines = open(jsonl_path).read().splitlines()
    except FileNotFoundError:
        return out
    for line in lines:
        rec = json.loads(line)
        if "lines" not in rec or not t0 <= rec["t"] <= t1:
            continue
        sums: dict = {}
        for ln in rec["lines"]:
            m = pat.match(ln.strip())
            if not m or m.group(3) == "NaN":
                continue
            name, v = m.group(1), float(m.group(3))
            if not any(k in name for k in keys):
                continue
            d = out.setdefault(name, {"max_replica": v, "max_sum": 0.0, "scrapes": 0})
            d["max_replica"] = max(d["max_replica"], v)
            sums[name] = sums.get(name, 0.0) + v
        for name, v in sums.items():
            out[name]["max_sum"] = max(out[name]["max_sum"], v)
            out[name]["scrapes"] += 1
    return out
