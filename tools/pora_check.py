"""Work copy, progress count and headless run for the PoRA exercise notebooks.

The submodule third_party/pora-exercises stays unchanged. You edit a work copy
in pora_work/. This script compares each `YOUR CODE` block of the work copy
with the upstream block, runs the notebooks without a browser and writes
pora_work/STATUS.md.

Usage (from the repository root):
  pixi run -e pora pora-init                      # make or complete the work copy
  pixi run -e pora pora-status                    # count filled blocks, no run
  pixi run -e pora pora-run                       # run examples and filled exercises
  pixi run -e pora python tools/pora_check.py run --only ch03 --all

Solutions. The directory pora_solutions/ holds a solved copy of each exercise.
Try the exercise first. Then compare:
  pixi run -e pora pora-solution ch01/exercises/simulation.ipynb            # print the solved blocks
  pixi run -e pora pora-solution ch01/exercises/simulation.ipynb --block 2  # print one block
  pixi run -e pora pora-solution ch01/exercises/simulation.ipynb --apply    # copy into blocks that are still empty
  pixi run -e pora pora-sol-run                                             # prove that every solution runs
`--work DIR` selects the tree for `init`, `status`, `run` and `run-one` (default pora_work).

Status of an example notebook (no `YOUR CODE` block):
  PASS     the last run had no error
  FAIL     the last run had an error
  NOT RUN  no run is on record
Status of an exercise notebook:
  OPEN     one or more blocks are identical to upstream
  DONE     all blocks changed and the last run had no error
  ERROR    all blocks changed and the last run had an error
  FILLED   all blocks changed, no run is on record

DONE proves that the notebook runs to its end. It does not prove that the
result is correct. Compare the plots with the "Done when" column of
third_party/TEACHING.md.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import re
import shutil
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "third_party" / "pora-exercises"
WORK = ROOT / "pora_work"
SOLUTIONS = ROOT / "pora_solutions"
EXECUTED = WORK / "_executed"
STATUS_JSON = WORK / "status.json"
STATUS_MD = WORK / "STATUS.md"


def set_work(path: pathlib.Path) -> None:
    """Selects the tree that `init`, `status` and `run` use."""
    global WORK, EXECUTED, STATUS_JSON, STATUS_MD
    WORK = path if path.is_absolute() else ROOT / path
    EXECUTED = WORK / "_executed"
    STATUS_JSON = WORK / "status.json"
    STATUS_MD = WORK / "STATUS.md"

START = re.compile(r"YOUR CODE START")
END = re.compile(r"YOUR CODE END")
IMPORT = re.compile(r"^\s*(?:from|import)\s+([A-Za-z_][\w.]*)", re.M)


def code_of(path: pathlib.Path) -> str:
    """Returns the Python source of a .py file or of all code cells of a notebook."""
    text = path.read_text(encoding="utf-8")
    if path.suffix != ".ipynb":
        return text
    cells = json.loads(text)["cells"]
    return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")


def blocks_of(path: pathlib.Path) -> list[str]:
    """Returns the body of each `YOUR CODE` block, with whitespace removed."""
    blocks, body = [], None
    for line in code_of(path).splitlines():
        if body is None and START.search(line):
            body = []
        elif body is not None and END.search(line):
            blocks.append("".join("".join(body).split()))
            body = None
        elif body is not None:
            body.append(line)
    return blocks


def helpers_of(notebook: pathlib.Path) -> list[pathlib.Path]:
    """Returns the local .py files that the notebook imports and that hold blocks."""
    names = {m.split(".")[-1] for m in IMPORT.findall(code_of(notebook))}
    found = []
    for py in sorted(notebook.parent.glob("*.py")):
        if py.stem in names and blocks_of(py):
            found.append(py)
    return found


def _sources(path: pathlib.Path) -> tuple[object, list[list[str]]]:
    """Returns (document, list of line lists). A notebook gives one list for each code cell."""
    text = path.read_text(encoding="utf-8")
    if path.suffix != ".ipynb":
        return None, [text.splitlines(keepends=True)]
    doc = json.loads(text)
    cells = []
    for cell in doc["cells"]:
        if cell["cell_type"] == "code":
            src = cell["source"]
            cells.append(src if isinstance(src, list) else src.splitlines(keepends=True))
    return doc, cells


def raw_blocks(path: pathlib.Path) -> list[str]:
    """Returns the body of each `YOUR CODE` block with its original line breaks and indentation."""
    blocks, body = [], None
    for lines in _sources(path)[1]:
        for line in lines:
            if body is None and START.search(line):
                body = []
            elif body is not None and END.search(line):
                blocks.append("".join(body))
                body = None
            elif body is not None:
                body.append(line)
    return blocks


def replace_blocks(path: pathlib.Path, bodies: dict[int, str]) -> None:
    """Writes new bodies into the blocks of one file. `bodies` maps the block number (from 0) to its text."""
    doc, cells = _sources(path)
    index = -1
    new_cells = []
    for lines in cells:
        out, skipping = [], False
        for line in lines:
            if not skipping and START.search(line):
                index += 1
                out.append(line)
                if index in bodies:
                    body = bodies[index]
                    out.extend((body if body.endswith("\n") else body + "\n").splitlines(keepends=True))
                    skipping = True
            elif skipping and END.search(line):
                skipping = False
                out.append(line)
            elif not skipping:
                out.append(line)
        new_cells.append(out)
    if doc is None:
        path.write_text("".join(new_cells[0]), encoding="utf-8")
        return
    code_cells = [c for c in doc["cells"] if c["cell_type"] == "code"]
    for cell, lines in zip(code_cells, new_cells):
        cell["source"] = lines
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def solution(rel: pathlib.Path, block: int | None, apply: bool, force: bool) -> None:
    """Prints the solved blocks of one exercise, or copies them into the work copy."""
    if not (SRC / rel).exists():
        sys.exit(f"no such notebook: {rel}. Give a path such as ch01/exercises/simulation.ipynb")
    files = [rel] + [h.relative_to(SRC) for h in helpers_of(SRC / rel)]
    number = 0
    for f in files:
        if not (SOLUTIONS / f).exists():
            sys.exit(f"{SOLUTIONS / f} is missing. No solution exists for this file.")
        upstream, solved = raw_blocks(SRC / f), raw_blocks(SOLUTIONS / f)
        if len(solved) != len(upstream):
            sys.exit(f"{SOLUTIONS / f}: block markers differ from upstream")
        work_path = WORK / f
        mine = raw_blocks(work_path) if work_path.exists() else upstream
        to_write: dict[int, str] = {}
        for i, body in enumerate(solved):
            number += 1
            if block is not None and number != block:
                continue
            if not apply:
                print(f"\n===== {f}  block {number} =====")
                print(body.rstrip("\n"))
                continue
            untouched = len(mine) == len(upstream) and "".join(mine[i].split()) == "".join(upstream[i].split())
            if untouched or force:
                to_write[i] = body
            else:
                print(f"keep  {f} block {number}: you changed it already (use --force to replace it)")
        if apply and to_write:
            replace_blocks(work_path, to_write)
            print(f"wrote {len(to_write)} block(s) into {work_path}")
    if block is not None and not 1 <= block <= number:
        sys.exit(f"this exercise has blocks 1 to {number}")


def notebooks(only: str | None) -> list[pathlib.Path]:
    """Returns the upstream notebook paths, relative to SRC."""
    paths = sorted(p.relative_to(SRC) for p in SRC.rglob("*.ipynb"))
    return [p for p in paths if only is None or str(p).startswith(only)]


def count(rel: pathlib.Path) -> dict:
    """Counts the blocks of one notebook and of its helper files."""
    files = [rel] + [h.relative_to(SRC) for h in helpers_of(SRC / rel)]
    total = filled = 0
    for f in files:
        upstream = blocks_of(SRC / f)
        work = blocks_of(WORK / f) if (WORK / f).exists() else upstream
        total += len(upstream)
        if len(work) != len(upstream):
            continue  # markers were removed: count the file as open
        filled += sum(u != w for u, w in zip(upstream, work))
    return {"files": [str(f) for f in files], "blocks": total, "filled": filled}


def init() -> None:
    """Copies upstream files into the work copy. It never overwrites a file."""
    if not (SRC / "README.md").exists():
        sys.exit(f"{SRC} is empty. Run: git submodule update --init third_party/pora-exercises")
    copied = 0
    for src in sorted(SRC.rglob("*")):
        rel = src.relative_to(SRC)
        if rel.parts[0] == ".git" or src.is_dir():
            continue
        dst = WORK / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
    print(f"{WORK}: {copied} files copied, existing files kept")


def run_one(rel: pathlib.Path, timeout: int) -> dict:
    """Runs one notebook of the work copy. Returns the run record."""
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError, CellTimeoutError

    nb = nbformat.read(WORK / rel, as_version=4)
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",  # some notebooks name a `python2` kernel
        resources={"metadata": {"path": str((WORK / rel).parent)}},
    )
    record = {"ok": True, "error": "", "cell": None}
    start = time.time()
    try:
        client.execute()
    except CellExecutionError as err:
        record.update(ok=False, error=f"{err.ename}: {str(err.evalue)[:120]}")
    except CellTimeoutError:
        record.update(ok=False, error=f"timeout after {timeout} s in one cell")
    except Exception as err:  # kernel death, missing kernel
        record.update(ok=False, error=f"{type(err).__name__}: {str(err)[:120]}")
    if not record["ok"]:
        ran = [c for c in nb.cells if c.cell_type == "code" and c.get("execution_count")]
        record["cell"] = len(ran)
    record["seconds"] = round(time.time() - start, 1)
    record["date"] = datetime.date.today().isoformat()
    out = EXECUTED / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, out)
    return record


def status_of(entry: dict) -> str:
    run = entry.get("run")
    if entry["blocks"] == 0:
        return "NOT RUN" if run is None else ("PASS" if run["ok"] else "FAIL")
    if entry["filled"] < entry["blocks"]:
        return "OPEN"
    return "FILLED" if run is None else ("DONE" if run["ok"] else "ERROR")


def write_status(table: dict) -> None:
    STATUS_JSON.write_text(json.dumps(table, indent=1) + "\n")
    lines = [
        "# PoRA exercise status",
        "",
        f"Written by `tools/pora_check.py` on {datetime.date.today().isoformat()}. Do not edit.",
        "",
        "| Notebook | Type | Blocks filled | Status | Last run |",
        "|---|---|---|---|---|",
    ]
    tally: dict[str, int] = {}
    for rel, e in sorted(table.items()):
        s = status_of(e)
        tally[s] = tally.get(s, 0) + 1
        kind = "example" if e["blocks"] == 0 else "exercise"
        blocks = "-" if e["blocks"] == 0 else f"{e['filled']} of {e['blocks']}"
        run = e.get("run")
        if run is None:
            last = "-"
        elif run["ok"]:
            last = f"{run['date']}, {run['seconds']} s, no error"
        else:
            last = f"{run['date']}, stop at code cell {run['cell']}: `{run['error']}`"
        lines.append(f"| `{rel}` | {kind} | {blocks} | {s} | {last} |")
    lines += ["", "| Status | Notebooks |", "|---|---|"]
    lines += [f"| {s} | {n} |" for s, n in sorted(tally.items())]
    STATUS_MD.write_text("\n".join(lines) + "\n")
    print("  ".join(f"{s}: {n}" for s, n in sorted(tally.items())))
    print(f"wrote {STATUS_MD}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["init", "status", "run", "run-one", "solution"])
    parser.add_argument("notebook", nargs="?", help="run-one, solution: notebook path, for example ch03/exercises/pid_control.ipynb")
    parser.add_argument("--work", default="pora_work", help="tree for init, status, run, run-one (default pora_work)")
    parser.add_argument("--only", help="path prefix below the tree, for example ch03 or ch03/exercises/pid")
    parser.add_argument("--all", action="store_true", help="run OPEN exercises too")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds for one cell (default 1800)")
    parser.add_argument("--block", type=int, help="solution: only this block, counted from 1")
    parser.add_argument("--apply", action="store_true", help="solution: copy the solved blocks into empty blocks of the work copy")
    parser.add_argument("--force", action="store_true", help="solution --apply: replace blocks that you changed, too")
    args = parser.parse_args()
    set_work(pathlib.Path(args.work))

    if args.command == "init":
        init()
        return
    if args.command == "solution":
        if not args.notebook:
            parser.error("solution needs a notebook path")
        solution(pathlib.Path(args.notebook), args.block, args.apply, args.force)
        return
    if args.command == "run-one":
        # One notebook, no status table. Safe when many runs happen at the same time.
        if not args.notebook or not (WORK / args.notebook).exists():
            parser.error(f"run-one needs a notebook path below {WORK}")
        os.environ.setdefault("MPLBACKEND", "Agg")
        rel = pathlib.Path(args.notebook)
        record = run_one(rel, args.timeout)
        record.update(count(rel))
        print(json.dumps(record))
        sys.exit(0 if record["ok"] else 1)
    if not WORK.exists():
        sys.exit(f"{WORK} is missing. Run the `init` command first.")

    table = json.loads(STATUS_JSON.read_text()) if STATUS_JSON.exists() else {}
    for rel in notebooks(None):
        entry = table.get(str(rel), {})
        before = (entry.get("blocks"), entry.get("filled"))
        entry.update(count(rel))
        if before != (entry["blocks"], entry["filled"]) and entry["blocks"]:
            entry.pop("run", None)  # the code changed: the old run is no proof
        table[str(rel)] = entry

    if args.command == "run":
        os.environ.setdefault("MPLBACKEND", "Agg")
        for rel in notebooks(args.only):
            entry = table[str(rel)]
            is_open = entry["blocks"] and entry["filled"] < entry["blocks"]
            if is_open and not args.all:
                continue
            print(f"run {rel} ...", flush=True)
            entry["run"] = run_one(rel, args.timeout)
            print(f"    {status_of(entry)} {entry['run']['seconds']} s {entry['run']['error']}", flush=True)
            write_status(table)
    write_status(table)


if __name__ == "__main__":
    main()
