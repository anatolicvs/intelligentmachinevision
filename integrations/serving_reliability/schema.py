"""Checks a results file. `validate(result)` returns a list of problems; an empty list means the file is good.

The check is strict on purpose: the README and the portfolio page take each number from
these files, so a missing field or an impossible number must stop the report.
"""

import re

SCHEMA = "serving_reliability/1"
HOST = re.compile(r"^node-([0-9a-f]{4}|unknown)$")
PRIVATE = re.compile(r"/data/|/home/|/gpfs/|/beegfs/|[\w.+-]+@[\w-]+\.[a-z]{2,}")


def _strings(value, path=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(item, f"{path}.{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value[:50]):
            yield from _strings(item, f"{path}[{i}]")
    elif isinstance(value, str):
        yield path, value


def _latency(row, where, problems):
    if row.get("count", 0) <= 0:
        return
    order = [row.get(k) for k in ("min_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms")]
    if any(v is None for v in order):
        problems.append(f"{where}: latency fields are missing")
    elif any(a > b + 1e-9 for a, b in zip(order, order[1:])):
        problems.append(f"{where}: percentiles are not in ascending order: {order}")
    expected = row["count"] / row["duration_s"]
    if abs(row["throughput_rps"] - expected) > 1e-3 * max(expected, 1.0):
        problems.append(f"{where}: throughput {row['throughput_rps']} is not count / duration = {expected}")


def _paced(stage, where, problems):
    for key in ("requests", "requests_ok", "requests_failed", "skipped_ticks", "injections", "timeline", "clients"):
        if key not in stage:
            problems.append(f"{where}: field {key} is missing")
            return
    if stage["requests"] != stage["requests_ok"] + stage["requests_failed"]:
        problems.append(f"{where}: requests != ok + failed")
    line = stage["timeline"]
    if not len(line["ok"]) == len(line["failed"]) == len(line["max_latency_ms"]):
        problems.append(f"{where}: timeline lists differ in length")
    if sum(line["ok"]) + sum(line["failed"]) != stage["requests"]:
        problems.append(f"{where}: the timeline does not hold each request one time")
    for i, row in enumerate(stage["injections"]):
        tag = f"{where}.injections[{i}]"
        for key in ("signal", "t_inject_s", "failed_requests", "failed_attempts", "clients", "clients_recovered"):
            if key not in row:
                problems.append(f"{tag}: field {key} is missing")
        if row.get("clients_recovered", 0) > row.get("clients", 0):
            problems.append(f"{tag}: more clients recovered than exist")
        if "detect_ms" in row and row["detect_ms"] < 0:
            problems.append(f"{tag}: detection before the fault")
        if "inject_to_ready_ms" in row and row["inject_to_ready_ms"] < row.get("detect_ms", 0):
            problems.append(f"{tag}: ready before detection")


def validate(result):
    problems = []
    if result.get("schema") != SCHEMA:
        problems.append(f"schema is {result.get('schema')!r}, expected {SCHEMA!r}")
    for key in ("run", "meta", "model", "settings", "not_run", "events", "monitor"):
        if key not in result:
            problems.append(f"field {key} is missing")
    if problems:
        return problems
    meta = result["meta"]
    for key in ("host", "slurm_job", "date", "python", "numpy", "cpu", "cpus_allocated", "gpus", "device",
                "wall_seconds"):
        if key not in meta:
            problems.append(f"meta.{key} is missing")
    if not HOST.match(str(meta.get("host", ""))):
        problems.append(f"meta.host must be a pseudonym (node-xxxx), got {meta.get('host')!r}")
    for path, text in _strings({k: v for k, v in result.items() if k != "monitor"}):
        if PRIVATE.search(text):
            problems.append(f"{path} holds a private path or address: {text[:60]!r}")
    for i, row in enumerate(result.get("sweep", [])):
        where = f"sweep[{i}]"
        for key in ("mode", "clients", "count", "failed", "throughput_rps", "duration_s"):
            if key not in row:
                problems.append(f"{where}: field {key} is missing")
                break
        else:
            _latency(row, where, problems)
            if row["count"] > 0 and len(row.get("quantiles_ms", [])) != 101:
                problems.append(f"{where}: quantiles_ms must hold 101 values")
    for i, row in enumerate(result.get("scale", [])):
        if "replicas" not in row or "throughput_rps" not in row:
            problems.append(f"scale[{i}]: replicas or throughput_rps is missing")
        else:
            _latency(row, f"scale[{i}]", problems)
    for name in ("fault", "failover"):
        if name in result:
            _paced(result[name], name, problems)
    for index, series in result["monitor"].get("gpu", {}).items():
        sizes = {len(v) for v in series.values()}
        if len(sizes) != 1:
            problems.append(f"monitor.gpu[{index}]: series differ in length")
    for event in result["events"]:
        if not {"t_s", "replica", "kind"} <= set(event):
            problems.append("an event lacks t_s, replica or kind")
            break
    return problems
