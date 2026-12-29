"""Turn the JUnit XML files of the TinyTorch and MLSys·im test runs into results/tinytorch_suite.json.

    python -m integrations.mlsysbook.suite_report --out results/tinytorch_suite.json \
        unit=RUN/unit.xml milestones_smoke=RUN/smoke.xml milestones_slow=RUN/slow.xml mlsysim=RUN/mlsysim.xml

Each argument NAME=FILE adds one row: tests, passed, failed, errors, skipped, seconds, and the ids of the tests
that did not pass. A missing file gives a row with "missing": true.
"""

import argparse
import pathlib
import xml.etree.ElementTree as ET

from .common import run_meta, write_json


def read(path):
    p = pathlib.Path(path)
    if not p.exists():
        return {"missing": True}
    root = ET.parse(p).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    row = {"tests": 0, "failed": 0, "errors": 0, "skipped": 0, "seconds": 0.0, "not_passed": []}
    for s in suites:
        row["tests"] += int(s.get("tests", 0))
        row["failed"] += int(s.get("failures", 0))
        row["errors"] += int(s.get("errors", 0))
        row["skipped"] += int(s.get("skipped", 0))
        row["seconds"] += float(s.get("time", 0.0))
        for case in s.iter("testcase"):
            if case.find("failure") is not None or case.find("error") is not None:
                row["not_passed"].append(f"{case.get('classname')}::{case.get('name')}")
    row["passed"] = row["tests"] - row["failed"] - row["errors"] - row["skipped"]
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", action="append", default=[], help="KEY=VALUE pairs for the settings block")
    ap.add_argument("files", nargs="+", help="NAME=FILE.xml")
    args = ap.parse_args()
    rows = {}
    for item in args.files:
        name, path = item.split("=", 1)
        rows[name] = read(path)
        r = rows[name]
        if not r.get("missing"):
            print(f"[suite] {name}: {r['passed']} passed, {r['failed']} failed, {r['errors']} errors, "
                  f"{r['skipped']} skipped, {r['seconds']:.0f} s")
        else:
            print(f"[suite] {name}: no file")
    settings = dict(kv.split("=", 1) for kv in args.extra)
    write_json(args.out, {"meta": run_meta("tinytorch_suite"), "settings": settings, "suites": rows})


if __name__ == "__main__":
    main()
