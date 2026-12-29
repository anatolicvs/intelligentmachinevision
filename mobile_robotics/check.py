"""Progress tool of the course part mobile_robotics/ (ours).

Commands (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/check.py status              # open functions in each exercise.py
  pixi run --frozen -e pora python mobile_robotics/check.py run                 # test your exercise.py files, write STATUS.md
  pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 04      # one sheet
  pixi run --frozen -e pora python mobile_robotics/check.py run --solution      # test the reference solutions
  pixi run --frozen -e pora python mobile_robotics/check.py show 04             # print our solution of sheet 04
  pixi run --frozen -e pora python mobile_robotics/check.py show 04 sample_odometry

Status of one sheet (exercise target):
  OPEN   one or more tests stop at NotImplementedError
  FAIL   no test is open, and one or more tests fail
  DONE   all tests pass
"""

from __future__ import annotations

import argparse
import ast
import inspect
import os
import pathlib
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO))
from mobile_robotics import course  # noqa: E402


def sheets(only: str | None = None) -> list[pathlib.Path]:
    """Lesson folders: sheetNN_* (one exercise sheet) and lectureNN_* (a lecture without a sheet)."""
    found = sorted(p for pattern in ("sheet[0-9][0-9]_*", "lecture[0-9][0-9]_*")
                   for p in ROOT.glob(pattern) if (p / "solution.py").is_file())
    if only is not None:
        found = [p for p in found if p.name.split("_")[0] in (f"sheet{int(only):02d}", f"lecture{int(only):02d}")]
        if not found:
            sys.exit(f"no lesson folder for number {only}")
    return found


def open_functions(path: pathlib.Path) -> list[str]:
    """Names of the functions of a file whose body raises NotImplementedError."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Raise) and sub.exc is not None:
                    exc = sub.exc.func if isinstance(sub.exc, ast.Call) else sub.exc
                    if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
                        names.append(node.name)
                        break
    return names


def run_tests(sheet: pathlib.Path, target: str) -> dict:
    """Run the tests of one sheet against one target. Count passed, failed, open and skipped tests."""
    with tempfile.TemporaryDirectory() as tmp:
        xml = pathlib.Path(tmp) / "report.xml"
        env = dict(os.environ, MR_TARGET=target)
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml}", str(sheet / "tests")]
        proc = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
        counts = {"passed": 0, "failed": 0, "open": 0, "skipped": 0, "exit": proc.returncode}
        if not xml.is_file():
            counts["failed"] = 1
            counts["error"] = proc.stdout[-2000:] + proc.stderr[-2000:]
            return counts
        for case in ET.parse(xml).getroot().iter("testcase"):
            failure = case.find("failure") if case.find("failure") is not None else case.find("error")
            skipped = case.find("skipped")
            if failure is not None:
                counts["failed"] += 1
            elif skipped is not None:
                key = "open" if (skipped.get("message") or "").startswith("OPEN") else "skipped"
                counts[key] += 1
            else:
                counts["passed"] += 1
    return counts


def status_of(c: dict) -> str:
    if c["open"]:
        return "OPEN"
    if c["failed"]:
        return "FAIL"
    return "DONE"


def write_status(rows: list[tuple[str, dict]], target: str) -> pathlib.Path:
    out = ROOT / ("STATUS.md" if target == "exercise" else "STATUS_solution.md")
    lines = [f"# Status of the exercises ({target})", "",
             "`check.py run` writes this file. Status: OPEN, FAIL or DONE (see `check.py`).", "",
             "| Sheet | Status | Passed | Failed | Open | Skipped |", "|---|---|---|---|---|---|"]
    for name, c in rows:
        lines.append(f"| `{name}` | {status_of(c)} | {c['passed']} | {c['failed']} | {c['open']} | {c['skipped']} |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def show(only: str, function: str | None) -> None:
    sheet = sheets(only)[0]
    module = course.load(sheet, "solution")
    if function is None:
        print((sheet / "solution.py").read_text(encoding="utf-8"))
        return
    if not hasattr(module, function):
        sys.exit(f"{sheet.name}/solution.py has no function {function!r}")
    print(inspect.getsource(getattr(module, function)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["status", "run", "show"])
    parser.add_argument("sheet", nargs="?", help="show: sheet number, for example 04")
    parser.add_argument("function", nargs="?", help="show: one function of the solution")
    parser.add_argument("--sheet", dest="only", help="status, run: one sheet number")
    parser.add_argument("--solution", action="store_true", help="run: test solution.py instead of exercise.py")
    args = parser.parse_args()
    if args.command == "show":
        if args.sheet is None:
            sys.exit("show needs a sheet number")
        show(args.sheet, args.function)
        return
    if args.command == "status":
        print("| Sheet | Open functions in exercise.py |")
        print("|---|---|")
        for sheet in sheets(args.only):
            names = open_functions(sheet / "exercise.py")
            print(f"| `{sheet.name}` | {len(names)}: {', '.join(names) if names else '-'} |")
        return
    target = "solution" if args.solution else "exercise"
    rows = []
    for sheet in sheets(args.only):
        c = run_tests(sheet, target)
        rows.append((sheet.name, c))
        print(f"{sheet.name:28} {status_of(c):5} passed {c['passed']:3}  failed {c['failed']:3}  "
              f"open {c['open']:3}  skipped {c['skipped']:3}")
        if "error" in c:
            print(c["error"])
    if args.only is None:
        print(f"wrote {write_status(rows, target).relative_to(REPO)}")
    if target == "solution" and any(c["failed"] or c["open"] for _, c in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
