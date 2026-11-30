"""Turn the JUnit XML file of one pytest run into a JSON summary without host names (ours). Standard library only.

pytest writes the host name into its JUnit XML file. This tool keeps only what the documentation needs:
the counts, the counts for each test file, the time, and the id and result of each test.

    python -I integrations/robotics_transformer/test_report.py RUN.xml OUT.json --label upstream_rt1
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

RESULTS = ("passed", "failed", "error", "skipped")


def outcome(case: ET.Element) -> str:
    """Result of one <testcase>: an error wins over a failure, a failure over a skip. No child means passed."""
    tags = {child.tag for child in case}
    for tag, name in (("error", "error"), ("failure", "failed"), ("skipped", "skipped")):
        if tag in tags:
            return name
    return "passed"


def summarize(xml_path: Path, label: str) -> dict:
    root = ET.parse(xml_path).getroot()
    suites = list(root.iter("testsuite"))
    total = Counter()
    per_file: dict[str, Counter] = defaultdict(Counter)
    tests = []
    for case in root.iter("testcase"):
        result = outcome(case)
        classname = case.get("classname", "")
        # pytest classname: package.module.Class -> group by module
        parts = classname.split(".")
        module = next((p for p in reversed(parts) if p.endswith("_test") or p.startswith("test_")), classname)
        total[result] += 1
        per_file[module][result] += 1
        entry = {"id": f"{classname}::{case.get('name', '')}", "result": result}
        if result in ("failed", "error", "skipped"):
            detail = next((c for c in case if c.tag in ("failure", "error", "skipped")), None)
            message = (detail.get("message") or "").strip() if detail is not None else ""
            entry["message"] = message.splitlines()[0][:200] if message else ""
        tests.append(entry)
    return {
        "label": label,
        "tests": sum(total.values()),
        **{r: total[r] for r in RESULTS},
        "seconds": round(sum(float(s.get("time") or 0.0) for s in suites), 2),
        "per_file": {m: {r: c[r] for r in RESULTS if c[r]} for m, c in sorted(per_file.items())},
        "skip_messages": sorted({t.get("message", "") for t in tests if t["result"] == "skipped"}),
        "test_results": tests,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("xml", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--label", default="pytest")
    ap.add_argument("--extra", default="{}", help="JSON object with more keys for the summary")
    args = ap.parse_args(argv)
    if not args.xml.is_file():
        print(f"[test_report] {args.xml} is missing: pytest wrote no result file", file=sys.stderr)
        return 1
    summary = summarize(args.xml, args.label)
    summary.update(json.loads(args.extra))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1) + "\n")
    line = ", ".join(f"{summary[r]} {r}" for r in RESULTS)
    print(f"[test_report] {args.label}: {summary['tests']} tests: {line}, {summary['seconds']} s -> {args.out.name}")
    return 0 if summary["failed"] == 0 and summary["error"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
