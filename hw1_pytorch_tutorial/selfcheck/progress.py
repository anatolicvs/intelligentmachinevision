#!/usr/bin/env python
"""How far through hw1 am I? Reads the notebooks; runs nothing, downloads nothing."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
import sys

sys.path.insert(0, str(HERE))
import nbload  # noqa: E402

TITLES = {
    "ex1": "Tensor basics",
    "ex2": "PyTorch core",
    "ex3": "Neural networks",
    "ex4": "ViT x GLU ablation",
}


def main() -> int:
    manifest = json.loads((HERE / "todo_manifest.json").read_text())
    grand_done = grand_total = 0
    print()
    for ex, todos in manifest.items():
        nb = nbload.load(ex)
        done = [s for s in todos if nb.has(s) and not nb.is_stub(s)]
        todo = [s for s in todos if nb.has(s) and nb.is_stub(s)]
        missing = [s for s in todos if not nb.has(s)]
        grand_done += len(done)
        grand_total += len(todos)

        width = 30
        filled = round(width * len(done) / len(todos)) if todos else 0
        bar = "#" * filled + "." * (width - filled)
        print(f"  {ex}  {TITLES.get(ex, ''):<20} [{bar}] {len(done):>2}/{len(todos)}")
        if missing:
            print(f"        !! not found (renamed or deleted?): {', '.join(missing)}")
        if todo:
            print(f"        next: {', '.join(todo[:5])}" + (f"  (+{len(todo) - 5} more)" if len(todo) > 5 else ""))
        for name, err in nb.load_errors.items():
            print(f"        !! {name}: {err}")
    print(f"\n  total {grand_done}/{grand_total} TODOs implemented")
    print("  run `pixi run hw1-check` to check the ones you've written\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
