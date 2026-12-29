"""Shared helpers of the course part mobile_robotics/ (ours).

The course "Introduction to Mobile Robotics" (University of Freiburg, summer term 2023) has slides, exercise
sheets, official solutions and five Python frameworks. The course page gives no license for them. This package never copies them into the repository. It reads them at run time.

Each sheet folder has two modules with the same functions:
  exercise.py   the scaffold that you fill in (each task raises NotImplementedError)
  solution.py   our reference solution
The tests and run scripts load one of them. The environment variable MR_TARGET selects it:
  MR_TARGET=solution  (default)   MR_TARGET=exercise
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
from types import ModuleType

ROOT = pathlib.Path(__file__).resolve().parent              # mobile_robotics/
REPO = ROOT.parent
# IMV_SOURCES: local copies of course material that this repository may not hold (default ~/imv_sources).
SOURCES = pathlib.Path(os.environ.get("IMV_SOURCES", "~/imv_sources")).expanduser()
COURSE = SOURCES / "freiburg_ss23"                          # files of the SS23 course
FILES = COURSE / "files"
TARGETS = ("solution", "exercise")
FRAMEWORKS = ("pf_framework", "kf_framework", "fastSLAM_framework", "icp_framework", "planning_framework")


def have_private() -> bool:
    """True if the private course copy is on this machine."""
    return (FILES / "exercises").is_dir()


def sheet_pdf(n: int) -> pathlib.Path:
    """The exercise sheet n (0 to 10). Sheet 11 has no PDF: the course page links a missing file."""
    return FILES / "exercises" / f"sheet{n:02d}.pdf"


def official_solution_dir(n: int) -> pathlib.Path:
    """The folder of the official solution of sheet n (0 to 11)."""
    return FILES / "exercises" / "solutions" / f"{n:02d}"


def slides_pdf(stem: str) -> pathlib.Path:
    """A lecture deck, for example slides_pdf("06-motion-models")."""
    return FILES / "slides" / f"{stem}.pdf"


def framework_dir(name: str) -> pathlib.Path:
    """The unpacked course framework, for example framework_dir("pf_framework")."""
    if name not in FRAMEWORKS:
        raise ValueError(f"unknown framework {name!r}; known: {', '.join(FRAMEWORKS)}")
    return COURSE / "extracted" / name


def data_file(framework: str, name: str) -> pathlib.Path:
    """A data file of a framework, for example data_file("pf_framework", "world.dat")."""
    return framework_dir(framework) / "data" / name


def laserscan_file() -> pathlib.Path:
    """The laser scan of sheet 01, exercise 2."""
    return FILES / "exercises" / "download" / "laserscan.dat"


def target_name(target: str | None = None) -> str:
    """The module to load: the argument, else MR_TARGET, else "solution"."""
    name = target or os.environ.get("MR_TARGET", "solution")
    if name not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, not {name!r}")
    return name


def sheet_dir(path: str | os.PathLike) -> pathlib.Path:
    """The sheet folder that holds `path`: a sheet folder, a file in it, or a file in its tests/ folder."""
    p = pathlib.Path(path).resolve()
    d = p if p.is_dir() else p.parent
    if d.name == "tests":
        d = d.parent
    if not (d / "solution.py").is_file():
        raise FileNotFoundError(f"no lesson folder (with solution.py) at {d}")
    return d


def load(path: str | os.PathLike, target: str | None = None) -> ModuleType:
    """Import exercise.py or solution.py of one sheet folder under a unique module name.

    Every sheet has modules with the same file names. A unique name keeps them apart in sys.modules.
    """
    d = sheet_dir(path)
    which = target_name(target)
    name = f"mobile_robotics.{d.name}.{which}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, d / f"{which}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sibling(path: str | os.PathLike, name: str) -> ModuleType:
    """Import a helper module `name`.py of the same sheet folder, for example sibling(__file__, "helpers").

    exercise.py and solution.py use it for code that is not part of a task: data readers, plots, simulators.
    """
    d = sheet_dir(path)
    full = f"mobile_robotics.{d.name}.{name}"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, d / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


def figures_dir(path: str | os.PathLike, quick: bool = False) -> pathlib.Path:
    """The figures/ folder of a sheet. It holds the PNG files and results.json of run.py.

    quick=True gives figures/quick/ (git-ignored): a short run must never overwrite the numbers a README cites.
    """
    d = sheet_dir(path) / "figures"
    if quick:
        d = d / "quick"
    d.mkdir(parents=True, exist_ok=True)
    return d
