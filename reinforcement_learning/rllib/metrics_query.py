"""Read time series of a run back from Prometheus and parse Prometheus text scrapes (ours).

  python -m reinforcement_learning.rllib.metrics_query --prometheus http://127.0.0.1:9090 --start T0 --end T1 \
      --out prometheus_series.json
The query keeps every metric whose name contains one of SELECT (RLlib metrics, our gauges, node CPU and GPU use).
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.parse
import urllib.request

SELECT = ("rllib", "ray_node_cpu_utilization", "ray_node_gpus_utilization", "ray_node_mem_used",
          "ray_node_gram_used", "ray_actors", "ray_tasks")

_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)")


def parse_text(text: str) -> dict[str, list[tuple[dict, float]]]:
    """Prometheus text format -> {metric name: [(labels, value), ...]}. Comment lines are skipped."""
    out: dict[str, list[tuple[dict, float]]] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        labels = dict(re.findall(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"', m.group(2) or ""))
        try:
            value = float(m.group(3))
        except ValueError:
            continue
        out.setdefault(m.group(1), []).append((labels, value))
    return out


def metric_sum(parsed: dict, name: str, **match) -> float:
    """Sum of all samples of `name` whose labels contain `match`."""
    return sum(v for labels, v in parsed.get(name, []) if all(labels.get(k) == w for k, w in match.items()))


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read().decode())


def query_range(base: str, start: float, end: float, step: float, out: str) -> dict:
    names = _get(f"{base}/api/v1/label/__name__/values")["data"]
    keep = sorted(n for n in names if any(s in n for s in SELECT))
    series = {}
    for name in keep:
        q = urllib.parse.urlencode({"query": name, "start": start, "end": end, "step": step})
        res = _get(f"{base}/api/v1/query_range?{q}")["data"]["result"]
        series[name] = [{"labels": r["metric"], "values": r["values"]} for r in res]
    doc = {"prometheus": base, "start": start, "end": end, "step_s": step, "metric_names_all": len(names),
           "series": series}
    with open(out, "w") as f:
        json.dump(doc, f)
    return doc


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--prometheus", default="http://127.0.0.1:9090")
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--end", type=float, required=True)
    p.add_argument("--step", type=float, default=10.0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    doc = query_range(args.prometheus, args.start, args.end, args.step, args.out)
    print(f"[metrics] {len(doc['series'])} selected of {doc['metric_names_all']} metric names -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
