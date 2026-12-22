# SPDX-License-Identifier: Apache-2.0
"""Collect the Entry lists of all figure modules.

Two places hold figure modules. The public areas live in tools/readme_figures/areas/ (one module for
each area). A folder that the public copy leaves out keeps its figures in its own `flow_figures.py`,
so that the specs travel with the documents (`flow_figures_<part>.py` when one folder needs several
modules). Each module defines ENTRIES, a list of Entry objects.
"""
from __future__ import annotations

import importlib
import importlib.util
import pkgutil
import subprocess

from tools.readme_figures import icons  # noqa: F401  (registers the extra icons)
from tools.readme_figures.core import ROOT, Entry


def _local_modules() -> list[str]:
    """Paths of the `flow_figures.py` files of the working tree (tracked or new, not ignored)."""
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-co", "--exclude-standard", "--",
                              "flow_figures.py", "*/flow_figures.py", "flow_figures_*.py", "*/flow_figures_*.py"],
                             capture_output=True, text=True, check=True).stdout
        return sorted(set(out.split()))
    except (OSError, subprocess.CalledProcessError):
        return sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("flow_figures*.py"))


ERRORS: list[str] = []   # modules that failed to load: `--check` reports them


def load() -> dict[str, list[Entry]]:
    """Area name -> entries. Built-in areas are module names; local modules are their paths without suffix.

    A module that fails to load is reported in ERRORS and left out, so that one broken area does not
    stop the work on the others.
    """
    import sys
    import traceback
    from tools.readme_figures import areas
    found: dict[str, list[Entry]] = {}
    ERRORS.clear()
    for info in sorted(pkgutil.iter_modules(areas.__path__), key=lambda i: i.name):
        try:
            mod = importlib.import_module(f"tools.readme_figures.areas.{info.name}")
            found[info.name] = list(getattr(mod, "ENTRIES", []))
        except Exception:  # noqa: BLE001
            ERRORS.append(f"area {info.name}: {traceback.format_exc(limit=1).strip().splitlines()[-1]}")
    for rel in _local_modules():
        path = ROOT / rel
        name = "local_" + rel.replace("/", "_").replace(".", "_")
        try:
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            found[str(path.relative_to(ROOT).with_suffix(""))] = list(getattr(mod, "ENTRIES", []))
        except Exception:  # noqa: BLE001
            ERRORS.append(f"module {rel}: {traceback.format_exc(limit=1).strip().splitlines()[-1]}")
    seen: dict[str, str] = {}
    for area, entries in found.items():
        keep = []
        for e in entries:
            if e.slug in seen:
                ERRORS.append(f"slug {e.slug!r} twice: areas {seen[e.slug]} and {area} (the second is left out)")
                continue
            seen[e.slug] = area
            keep.append(e)
        found[area] = keep
    for err in ERRORS:
        print(f"[readme_figures] not loaded: {err}", file=sys.stderr)
    return found
