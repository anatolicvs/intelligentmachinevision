# SPDX-License-Identifier: Apache-2.0
"""Tile figures inside the notebooks of interactive_math/real2sim2real/.

A notebook runs in the browser (Pyodide) and reads no file, so it holds each figure as a string
constant: the SVG that shared/flow_figure.py renders. This script writes that constant between the
two marker lines of a notebook. A test inside each notebook renders the figure again and compares.

    python interactive_math/real2sim2real/figures.py            # update every notebook listed below
    python interactive_math/real2sim2real/figures.py --check    # exit 1 if a constant is out of date
"""
from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "shared"))
import flow_figure as ff  # noqa: E402

BEGIN = "    # --- begin generated SVG: interactive_math/real2sim2real/figures.py ---"
END = "    # --- end generated SVG ---"

# notebook file -> figure names of shared/flow_figure.py, in the order of the generated functions
NOTEBOOKS = {
    "01_benchmark_map.py": ("r2s-chain",),
}


def block(name: str) -> str:
    """The generated lines for one figure: the SVG as a raw string."""
    svg = ff.render(ff.FIGURES[name][0])
    if "'''" in svg:
        raise ValueError(f"{name}: the SVG holds three single quotes")
    return f"{BEGIN}\n    return r'''{svg}'''\n{END}"


def update(path: pathlib.Path, names: tuple[str, ...], check: bool) -> bool:
    """Replace each generated block of `path` in order. Returns True when the file was current."""
    text = path.read_text(encoding="utf-8")
    parts, rest = [], text
    for name in names:
        i, j = rest.index(BEGIN), rest.index(END) + len(END)
        parts += [rest[:i], block(name)]
        rest = rest[j:]
    new = "".join(parts) + rest
    if new != text and not check:
        path.write_text(new, encoding="utf-8")
    return new == text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="only report; exit 1 if a notebook is out of date")
    args = ap.parse_args()
    stale = [nb for nb, names in NOTEBOOKS.items() if not update(HERE / nb, names, args.check)]
    for nb in stale:
        print(("out of date: " if args.check else "updated: ") + nb)
    return 1 if (args.check and stale) else 0


if __name__ == "__main__":
    sys.exit(main())
