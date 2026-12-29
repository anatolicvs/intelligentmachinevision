"""Entry point of a plugin run in a foreign environment: `python -m real2sim2real.core.worker`.

This module imports only the standard library and the plugin, so it works in every environment.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry", required=True)
    ap.add_argument("--scene", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--meta", required=True, type=Path)
    ap.add_argument("--params", default="{}")
    a = ap.parse_args(argv)
    module, _, fn = a.entry.partition(":")
    result = getattr(importlib.import_module(module), fn)(scene=a.scene, out=a.out, params=json.loads(a.params))
    if not isinstance(result, dict):
        raise TypeError(f"{a.entry} returned {type(result).__name__}, expected dict")
    (a.meta / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
