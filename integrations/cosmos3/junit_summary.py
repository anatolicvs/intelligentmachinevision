"""Count the results of pytest runs from their JUnit XML files (ours). Standard library only.

Plain words: pytest can write one XML file for each run. Each test is one ``<testcase>`` element.
A child element says what happened: ``<failure>``, ``<error>`` or ``<skipped>``. No child means "passed".
This tool counts the four results for each file and writes one table and one JSON file.

    python -I integrations/cosmos3/junit_summary.py --json OUT.json RUN1.xml RUN2.xml
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

RESULTS = ("passed", "failed", "error", "skipped")


def classify(testcase: ET.Element) -> str:
    """Result of one ``<testcase>``: an error wins over a failure, a failure over a skip."""
    children = {child.tag for child in testcase}
    if "error" in children:
        return "error"
    if "failure" in children:
        return "failed"
    if "skipped" in children:
        return "skipped"
    return "passed"


def read_junit(path: Path) -> dict:
    """Counts, run time and the names of the tests that did not pass, for one XML file."""
    root = ET.parse(path).getroot()
    counts = dict.fromkeys(RESULTS, 0)
    not_passed: list[dict] = []
    seconds = 0.0
    for suite in root.iter("testsuite"):
        seconds += float(suite.get("time") or 0.0)
    for case in root.iter("testcase"):
        result = classify(case)
        counts[result] += 1
        if result in ("failed", "error"):
            detail = next((child for child in case if child.tag in ("failure", "error")), None)
            message = (detail.get("message") or "").strip().splitlines()[0][:200] if detail is not None else ""
            not_passed.append({"test": f"{case.get('classname', '')}::{case.get('name', '')}", "result": result, "message": message})
    return {"file": path.name, "tests": sum(counts.values()), **counts, "seconds": round(seconds, 1), "not_passed": not_passed}


def summarize(rows: list[dict]) -> dict:
    """Totals over all runs."""
    total = {key: sum(row[key] for row in rows) for key in ("tests", *RESULTS)}
    total["seconds"] = round(sum(row["seconds"] for row in rows), 1)
    return total


def table(rows: list[dict], total: dict) -> str:
    """A markdown table with one row for each run and one row for the totals."""
    lines = ["| Run | Tests | Passed | Failed | Error | Skipped | Seconds |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        name = row["file"].removesuffix(".xml")
        lines.append(f"| `{name}` | {row['tests']} | {row['passed']} | {row['failed']} | {row['error']} | {row['skipped']} | {row['seconds']} |")
    lines.append(f"| **Total** | {total['tests']} | {total['passed']} | {total['failed']} | {total['error']} | {total['skipped']} | {total['seconds']} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("xml", type=Path, nargs="+", help="JUnit XML files of pytest (--junitxml)")
    parser.add_argument("--json", type=Path, default=None, help="write the counts to this file")
    args = parser.parse_args(argv)

    rows = []
    for path in args.xml:
        if not path.is_file():
            print(f"[junit_summary] MISSING {path}: the run wrote no result file", file=sys.stderr)
            rows.append({"file": path.name, "tests": 0, **dict.fromkeys(RESULTS, 0), "seconds": 0.0, "not_passed": [], "missing": True})
            continue
        rows.append(read_junit(path))
    total = summarize(rows)
    print(table(rows, total))
    for row in rows:
        for item in row["not_passed"][:20]:
            print(f"[junit_summary] {item['result']}: {item['test']}  {item['message']}")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"runs": rows, "total": total}, indent=2) + "\n")
    missing = any(row.get("missing") for row in rows)
    return 1 if missing or total["failed"] or total["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
