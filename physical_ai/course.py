"""Shared frame of the course part physical_ai/ (ours). Standard library only, Python 3.11 or newer.

The NVIDIA Physical AI learning paths (https://docs.nvidia.com/learning/physical-ai/) have no open license.
A local copy may sit in $IMV_SOURCES/physical_ai/ (default ~/imv_sources/physical_ai/). The lessons never copy it.
They cite a page by its folder, its page name and its public URL, and `check.py cite` reads the copy at run time.

Each lesson folder lessonNN_topic/ has two modules with the same functions:
  exercise.py   the scaffold that you fill in (each task raises NotImplementedError)
  solution.py   our reference solution
Tests and run.py load one of them. The environment variable PAI_TARGET selects it (default "solution").

Every lesson environment imports this file (pora, newton, ros, pai). Keep it free of third-party imports.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import functools
import getpass
import importlib.metadata
import importlib.util
import json
import os
import pathlib
import platform
import re
import shutil
import socket
import subprocess
import sys
import tomllib
import zlib
from types import ModuleType
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent              # physical_ai/
REPO = ROOT.parent
# IMV_SOURCES: local copies of course material that this repository may not hold (default ~/imv_sources).
SOURCES = pathlib.Path(os.environ.get("IMV_SOURCES", "~/imv_sources")).expanduser()
MIRROR = SOURCES / "physical_ai"                            # markdown copies of the NVIDIA pages
TARGETS = ("solution", "exercise")
TARGET_VAR = "PAI_TARGET"
STRICT_VAR = "PAI_STRICT"
MARKERS = ("private", "data", "gpu", "oracle", "slow")
MIN_CC = (8, 0)              # GPU tests need compute capability 8.0 or higher (A100, L40S, H100, H200)
PUBLIC_BASE = "https://docs.nvidia.com/learning/physical-ai/"

# Short codes of the nine learning paths and the hub (folder names of the public URLs).
PATH_CODES = {
    "SIM": "getting-started-with-isaac-sim",
    "LAB": "getting-started-with-isaac-lab",
    "ROS": "getting-started-with-isaac-ros",
    "NEW": "getting-started-with-newton",
    "MED": "getting-started-with-isaac-for-healthcare",
    "TWIN": "assembling-digital-twins",
    "GFR": "going-further-with-robotics",
    "BOOT": "physical-ai-agent-bootcamp",
    "S2R": "sim-to-real-so-101",
    "HUB": "hub",
}

# Extra interpreters for `oracle` tests, relative to $IMV_DATA. PAI_ORACLE_<NAME> overrides a path.
ORACLES = {
    "isaaclab": "rp1/train_ws/roboparty_train/.venv/bin/python",   # integrations/rp1/: Isaac Lab 3.0 without Kit
}

LESSON_DEFAULTS: dict[str, Any] = {
    "env": "pora", "tier": 1, "markers": [], "budget_tests_s": 120, "extra": [], "forbid": {},
}


# ----------------------------------------------------------------------------------------------- folders


def data_root() -> pathlib.Path:
    """$IMV_DATA/physical_ai (default ~/imv_data/physical_ai). Downloads and large outputs go here."""
    return pathlib.Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser() / "physical_ai"


def data_dir(lesson: str | int | os.PathLike | None = None) -> pathlib.Path:
    """The data folder of one lesson: $IMV_DATA/physical_ai/lessonNN/. Without an argument: data_root()."""
    if lesson is None:
        return data_root()
    return data_root() / f"lesson{lesson_number(lesson):02d}"


DATA = data_root()


def strict() -> bool:
    """True in strict mode (PAI_STRICT=1): a missing resource fails a test instead of skipping it."""
    return os.environ.get(STRICT_VAR, "") == "1"


def target_name(target: str | None = None) -> str:
    """The module to load: the argument, else PAI_TARGET, else "solution"."""
    name = target or os.environ.get(TARGET_VAR, "solution")
    if name not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, not {name!r}")
    return name


def lessons(only: str | int | None = None, root: pathlib.Path | None = None) -> list[pathlib.Path]:
    """Lesson folders lessonNN_topic/ that hold a solution.py, sorted. `only` keeps one lesson number."""
    base = root or ROOT
    found = sorted(p for p in base.glob("lesson[0-9][0-9]_*") if (p / "solution.py").is_file())
    if only is not None:
        found = [p for p in found if lesson_number(p.name) == lesson_number(only)]
    return found


def lesson_number(lesson: str | int | os.PathLike) -> int:
    """5, "05", "lesson05_urdf_to_usd" or a path inside the folder -> 5."""
    if isinstance(lesson, int):
        return lesson
    text = str(lesson)
    if re.fullmatch(r"\d{1,2}", text):
        return int(text)
    for part in reversed(pathlib.Path(text).parts):
        m = re.match(r"lesson(\d\d)_", part)
        if m:
            return int(m.group(1))
    raise ValueError(f"no lesson number in {lesson!r}")


def lesson_dir(lesson: str | int | os.PathLike) -> pathlib.Path:
    """The lesson folder for a number ("05", 5), a folder name, or a path inside the folder (also tests/)."""
    if isinstance(lesson, int) or re.fullmatch(r"\d{1,2}", str(lesson)):
        found = lessons(lesson)
        if not found:
            raise FileNotFoundError(f"no lesson folder for number {lesson}")
        return found[0]
    p = pathlib.Path(lesson)
    if not p.is_absolute() and not p.exists() and re.fullmatch(r"lesson\d\d_\w+", str(lesson)):
        p = ROOT / str(lesson)
    p = p.resolve()
    d = p if p.is_dir() else p.parent
    while d != d.parent:
        if (d / "solution.py").is_file() and re.match(r"lesson\d\d_", d.name):
            return d
        d = d.parent
    raise FileNotFoundError(f"no lesson folder (lessonNN_*/ with solution.py) at or above {p}")


def lesson_meta(lesson: str | int | os.PathLike) -> dict[str, Any]:
    """lesson.toml of a lesson, with the defaults of LESSON_DEFAULTS for missing keys."""
    d = lesson_dir(lesson)
    meta = dict(LESSON_DEFAULTS, id=d.name, title=d.name)
    path = d / "lesson.toml"
    if path.is_file():
        meta.update(tomllib.loads(path.read_text(encoding="utf-8")))
    return meta


def refs(lesson: str | int | os.PathLike) -> list[dict[str, Any]]:
    """The [[ref]] entries of refs.toml (path, page, section, facts, used_in, url)."""
    path = lesson_dir(lesson) / "refs.toml"
    if not path.is_file():
        return []
    return list(tomllib.loads(path.read_text(encoding="utf-8")).get("ref", []))


# ----------------------------------------------------------------------------------------------- modules


def load(path: str | int | os.PathLike, target: str | None = None) -> ModuleType:
    """Import exercise.py or solution.py of one lesson under the unique name physical_ai.<lesson>.<target>.

    `path` is a lesson number, a folder name or a path inside the lesson. Any lesson may load the solution of
    another lesson: course.load("05", "solution"). The module goes into sys.modules (dataclasses need it).
    """
    d = lesson_dir(path)
    which = target_name(target)
    return _import(d, which)


def sibling(path: str | int | os.PathLike, name: str) -> ModuleType:
    """Import the module name.py of the lesson that `path` names: sibling(__file__, "helpers"), sibling("07", "helpers")."""
    return _import(lesson_dir(path), name)


def _import(d: pathlib.Path, name: str) -> ModuleType:
    full = f"physical_ai.{d.name}.{name}"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, d / f"{name}.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {d / f'{name}.py'}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[full]
        raise
    return module


def seed(text: str) -> int:
    """A stable seed from a text (CRC-32). The `rng` fixture seeds each test from its name."""
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


# ----------------------------------------------------------------------------------------------- outputs


def figures_dir(path: str | int | os.PathLike, quick: bool = False, target: str | None = None) -> pathlib.Path:
    """The output folder of run.py: figures/, figures/quick/ (--quick), .../exercise/ (--target exercise).

    figures/quick/ and figures/exercise/ are git-ignored: a short run or a learner's run never overwrites the
    numbers that a README cites.
    """
    d = lesson_dir(path) / "figures"
    if quick:
        d = d / "quick"
    if target_name(target) == "exercise":
        d = d / "exercise"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_parser(doc: str | None, gpu: bool = False) -> argparse.ArgumentParser:
    """The standard options of run.py: --target, --quick and, for lessons with a GPU part, --gpu."""
    parser = argparse.ArgumentParser(description=(doc or "").split("\n")[0])
    parser.add_argument("--target", choices=TARGETS, default=None, help="default: PAI_TARGET or solution")
    parser.add_argument("--quick", action="store_true", help="a short run; writes to figures/quick/")
    if gpu:
        parser.add_argument("--gpu", action="store_true", help="the GPU part; writes figures/results_gpu.json")
    return parser


def versions(*dists: str) -> dict[str, str | None]:
    """Installed versions of distributions (importlib.metadata), None for a missing one."""
    out: dict[str, str | None] = {}
    for name in dists:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def git_revision() -> str | None:
    """Short commit hash of the repository, with "+dirty" when physical_ai/ has changes. None without git."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, timeout=10)
        if head.returncode != 0:
            return None
        dirty = subprocess.run(["git", "status", "--porcelain", "--", str(ROOT)], cwd=REPO, capture_output=True,
                               text=True, timeout=30)
        return head.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_model() -> str:
    """The CPU model name: Warp compiles CPU kernels for it, and timings depend on it."""
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return " ".join(line.split(":", 1)[1].split())
    except OSError:
        pass
    return platform.processor() or platform.machine()


def results_path(lesson: str | int | os.PathLike, target: str | None = None, quick: bool = False,
                 gpu: bool = False) -> pathlib.Path:
    """Where write_results() writes: figures/[quick/][exercise/]results[_gpu].json."""
    return figures_dir(lesson, quick=quick, target=target) / ("results_gpu.json" if gpu else "results.json")


def write_results(lesson: str | int | os.PathLike, results: dict[str, Any], sources: dict[str, str], *,
                  target: str | None = None, quick: bool = False, gpu: bool = False, device: str = "cpu",
                  versions: dict[str, Any] | None = None) -> pathlib.Path:
    """Write results.json: {"meta": ..., "sources": ..., **results}. Returns the path.

    sources  maps a dotted key of `results` to where its number comes from (closed form, test, page and
             section). Each key must exist in `results`.
    Rules    Paths inside the repository become relative. Paths below $IMV_DATA become "$IMV_DATA/...".
             Any other absolute path of two or more parts, the host name and the user name raise ValueError.
    """
    for key in ("meta", "sources"):
        if key in results:
            raise ValueError(f"results must not hold the reserved key {key!r}")
    for key in sources:
        lookup(results, key)                     # KeyError if the key does not exist
    d = lesson_dir(lesson)
    meta = {
        "lesson": d.name,
        "target": target_name(target),
        "date": dt.date.today().isoformat(),
        "git": git_revision(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "env": os.environ.get("PIXI_ENVIRONMENT_NAME"),
        "python": platform.python_version(),
        "device": device,
        "cpu": cpu_model(),
        "quick": quick,
        "versions": versions or {},
    }
    payload = scrub({"meta": meta, "sources": dict(sources), **results})
    out = results_path(d, target=target, quick=quick, gpu=gpu)
    out.write_text(json.dumps(payload, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    return out


def lookup(results: Any, key: str) -> Any:
    """The value at a dotted key, for example lookup(r, "free_fall.bias_m") or "rows.0.time_s"."""
    value = results
    for part in key.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and re.fullmatch(r"-?\d+", part) and -len(value) <= int(part) < len(value):
            value = value[int(part)]
        else:
            raise KeyError(f"results have no key {key!r} (stops at {part!r})")
    return value


_ABS_PATH = re.compile(r"(?<![\w.:/$~-])(~?/[\w.+@-]+(?:/[\w.+@-]*)*)")


def scrub(value: Any) -> Any:
    """Rewrite paths for a public results file; raise ValueError for a private path, host or user name."""
    if isinstance(value, dict):
        return {scrub(k): scrub(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(v) for v in value]
    if not isinstance(value, str):
        return value
    text = _ABS_PATH.sub(lambda m: _public_path(m.group(1)), value)
    for name in _private_names():
        if name.lower() in text.lower():
            raise ValueError(f"results must not name this host or user ({name!r}): {value!r}")
    return text


def _public_path(raw: str) -> str:
    p = pathlib.Path(os.path.expanduser(raw))
    candidates = {p}
    try:
        candidates.add(p.resolve())
    except OSError:
        pass
    roots = [(REPO, ""), (REPO.resolve(), "")]
    data = data_root().parent
    roots += [(data, "$IMV_DATA/"), (data.resolve(), "$IMV_DATA/")]
    for cand in candidates:
        for root, prefix in roots:
            try:
                rel = cand.relative_to(root)
            except ValueError:
                continue
            return prefix + rel.as_posix() if prefix else (rel.as_posix() or ".")
    if len(p.parts) <= 2 and not raw.startswith("~"):
        return raw                               # "/s", "/2": units and ratios, not paths
    raise ValueError(f"absolute path outside the repository and $IMV_DATA: {raw!r}")


# Accounts of containers and cloud images. Such a name is a common word and names no person.
_MACHINE_ACCOUNTS = ("root", "nobody", "ubuntu", "user", "jovyan", "runner")


@functools.lru_cache(maxsize=1)
def _private_names() -> tuple[str, ...]:
    names = []
    host = socket.gethostname()
    for name in (host, host.split(".")[0]):
        if len(name) >= 4 and name not in ("localhost", "localhost.localdomain"):
            names.append(name)
    try:
        user = getpass.getuser()
        if len(user) >= 3 and user.lower() not in _MACHINE_ACCOUNTS:
            names.append(user)
    except (KeyError, OSError):
        pass
    return tuple(dict.fromkeys(names))


# ----------------------------------------------------------------------------------------------- private copy


def have_private() -> bool:
    """True if the private copy of the learning paths is on this machine."""
    return MIRROR.is_dir() and any(MIRROR.glob("*/manifest.json"))


def path_folder(path: str) -> str:
    """A path code ("SIM") or a folder name ("getting-started-with-isaac-sim") -> the folder name."""
    return PATH_CODES.get(path, path)


@functools.lru_cache(maxsize=None)
def manifest(path: str) -> dict[str, Any]:
    """manifest.json of one path of the private copy: site, base, mirrored, pages."""
    file = MIRROR / path_folder(path) / "manifest.json"
    return json.loads(file.read_text(encoding="utf-8"))


def page_entry(path: str, page: str) -> dict[str, Any]:
    """The manifest entry of one page (docname, url, title, md, sha256 ...). KeyError if it is not there."""
    for entry in manifest(path)["pages"]:
        if entry["docname"] == page:
            return entry
    raise KeyError(f"{path_folder(path)} has no page {page!r}")


def page_path(path: str, page: str) -> pathlib.Path:
    """The local markdown copy of a page: $IMV_SOURCES/physical_ai/<path>/md/<page>.md."""
    return MIRROR / path_folder(path) / "md" / f"{page}.md"


def page_url(path: str, page: str) -> str:
    """The public URL of a page. From manifest.json when the private copy exists, else from the URL pattern."""
    if have_private():
        try:
            return page_entry(path, page)["url"]
        except (KeyError, OSError):
            pass
    return f"{PUBLIC_BASE}{path_folder(path)}/latest/{page}.html"


# ----------------------------------------------------------------------------------------------- devices


def cuda_devices() -> list[dict[str, Any]]:
    """Visible CUDA devices from nvidia-smi: [{"index", "name", "cc"}]. CUDA_VISIBLE_DEVICES="" hides all."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        return []
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return []
    try:
        out = subprocess.run([smi, "--query-gpu=index,name,compute_cap", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    if out.returncode != 0:
        return []
    devices = parse_smi(out.stdout)
    if visible:
        keep = [v.strip() for v in visible.split(",")]
        devices = [d for d in devices if str(d["index"]) in keep]
    return devices


def parse_smi(text: str) -> list[dict[str, Any]]:
    """Parse lines "0, NVIDIA A100-SXM4-80GB, 8.0" of nvidia-smi --query-gpu=index,name,compute_cap."""
    devices = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3 or not parts[0].isdigit():
            continue
        major, _, minor = parts[2].partition(".")
        if not (major.isdigit() and minor.isdigit()):
            continue
        devices.append({"index": int(parts[0]), "name": parts[1], "cc": (int(major), int(minor))})
    return devices


def have_gpu(min_cc: tuple[int, int] = MIN_CC) -> bool:
    """True if a visible CUDA device has compute capability min_cc or higher."""
    return any(tuple(d["cc"]) >= tuple(min_cc) for d in cuda_devices())


# ----------------------------------------------------------------------------------------------- interpreters


def pixi_exe() -> str | None:
    """The pixi binary: PIXI_EXE (set inside `pixi run`), else pixi on PATH."""
    exe = os.environ.get("PIXI_EXE")
    if exe and os.access(exe, os.X_OK):
        return exe
    return shutil.which("pixi")


def env_installed(env: str) -> bool:
    """True if the pixi environment exists in .pixi/envs/ (then `pixi run --frozen` installs nothing)."""
    return (REPO / ".pixi" / "envs" / env / "conda-meta" / "pixi").is_file()


def interpreter(env: str, *, install: bool = False, nested: bool = False) -> list[str] | None:
    """The command prefix that starts Python in an environment, or None if it is not available.

    env      "current"   the interpreter that runs this code
             "pixi:NAME" or a pixi environment name: pixi run --frozen -e NAME python
             "venv:REL"  the venv $IMV_DATA/REL (bin/python)
             an oracle name of ORACLES, or any NAME with PAI_ORACLE_<NAME> set to a Python path
    install  True: also a pixi environment that is not installed yet (pixi then installs it; needs network)
    nested   True: start the current pixi environment through pixi as well (its activation runs again)
    """
    if env == "current":
        return [sys.executable]
    override = os.environ.get(f"PAI_ORACLE_{env.upper().replace('-', '_').replace(':', '_')}")
    if override:
        return [override] if os.access(override, os.X_OK) else None
    if env.startswith("venv:"):
        py = data_root().parent / env[5:] / "bin" / "python"
        return [str(py)] if os.access(py, os.X_OK) else None
    if env in ORACLES:
        py = data_root().parent / ORACLES[env]
        return [str(py)] if os.access(py, os.X_OK) else None
    name = env[5:] if env.startswith("pixi:") else env
    if name == os.environ.get("PIXI_ENVIRONMENT_NAME") and not nested:
        return [sys.executable]
    exe = pixi_exe()
    if exe is None or not (install or env_installed(name)):
        return None
    return [exe, "run", "--frozen", "--manifest-path", str(REPO / "pixi.toml"), "-e", name, "python"]


def child_env(gpu: bool = False, unset: tuple[str, ...] = (), **extra: str) -> dict[str, str]:
    """Environment variables for a child process: no user site, no bytecode, and no GPU unless gpu=True.

    unset removes variables, for example unset=("PYTHONNOUSERSITE",) to see what an environment sets itself.
    """
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    env.update(extra)
    for key in unset:
        env.pop(key, None)
    return env


def run_python(env: str, args: list[str], *, timeout: float = 600, gpu: bool = False, nested: bool = False,
               extra_env: dict[str, str] | None = None, unset: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
    """Run `python ARGS` in an environment (see interpreter()) from the repository root. Captures the output."""
    prefix = interpreter(env, nested=nested)
    if prefix is None:
        raise RuntimeError(f"interpreter {env!r} is not available")
    return subprocess.run(prefix + list(args), cwd=REPO, capture_output=True, text=True, timeout=timeout,
                          env=child_env(gpu, unset, **(extra_env or {})))


def run_json(env: str, code: str, *, timeout: float = 600, gpu: bool = False, nested: bool = False,
             extra_env: dict[str, str] | None = None, unset: tuple[str, ...] = ()) -> Any:
    """Run Python code in an environment and return the JSON object on the last line of its stdout."""
    proc = run_python(env, ["-c", code], timeout=timeout, gpu=gpu, nested=nested, extra_env=extra_env,
                      unset=unset)
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if proc.returncode != 0 or not lines:
        raise RuntimeError(f"{env}: exit {proc.returncode}\n{tail(proc.stdout)}\n{tail(proc.stderr)}")
    return json.loads(lines[-1])


def tail(text: str, n: int = 25) -> str:
    """The last n lines of a text, without the manifest warnings of pixi."""
    keep = [line for line in text.splitlines() if not _PIXI_NOISE.search(line)]
    return "\n".join(keep[-n:])


_PIXI_NOISE = re.compile(r"WARN Encountered|system-requirements|declare these on|virtual\s*$|packages on "
                         r"`platforms`|^\s*[│╭├╰·⚠]|^\s*\d+ │|help: e\.g\.|= \"2\.34\" \}\]|macos = \"14\.0\"")


# ----------------------------------------------------------------------------------------------- oracle guard


def forbidden_uses(file: str | os.PathLike, function: str, forbidden: list[str]) -> list[str]:
    """Places where `function` of a Python file uses a forbidden module or name, directly or through other
    functions of the same file. Example: forbidden_uses("solution.py", "installable", ["packaging"]).

    A test compares a task with an oracle. A task that calls the oracle proves nothing: lesson.toml lists the
    oracle under [forbid], and check.py counts each use as a failed test.
    """
    tree = ast.parse(pathlib.Path(file).read_text(encoding="utf-8"))
    aliases: dict[str, str] = {}
    functions: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name not in functions:
            functions[node.name] = node
    for node in tree.body:
        for sub in ast.walk(node):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                break
            _add_aliases(sub, aliases)
    if function not in functions:
        raise KeyError(f"{file} has no function {function!r}")

    def bad(dotted: str) -> bool:
        return any(dotted == f or dotted.startswith(f + ".") for f in forbidden)

    hits: set[tuple[str, int, str, str]] = set()
    seen: set[str] = set()
    todo = [function]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        local = dict(aliases)
        for sub in ast.walk(functions[name]):
            _add_aliases(sub, local)
            if isinstance(sub, (ast.Import, ast.ImportFrom)):
                for alias in sub.names:
                    base = alias.name if isinstance(sub, ast.Import) else f"{sub.module}.{alias.name}"
                    if bad(base):
                        hits.add((name, sub.lineno, "imports", base))
            elif isinstance(sub, (ast.Name, ast.Attribute)):
                dotted = _dotted(sub, local)
                if dotted and bad(dotted) and not isinstance(getattr(sub, "ctx", None), ast.Store):
                    hits.add((name, sub.lineno, "uses", dotted))
                if isinstance(sub, ast.Name) and sub.id in functions and sub.id not in seen:
                    todo.append(sub.id)
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, str) and bad(sub.value):
                hits.add((name, sub.lineno, "names", repr(sub.value)))
    # `math.fsum` also visits its inner name `math`: keep the longest name of each line.
    keep = [h for h in hits if not any(o[:3] == h[:3] and o[3].startswith(h[3] + ".") for o in hits)]
    return sorted(f"{n}, line {line}: {kind} {what}" for n, line, kind, what in keep)


def _add_aliases(node: ast.AST, aliases: dict[str, str]) -> None:
    if isinstance(node, ast.Import):
        for a in node.names:
            aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
    elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
        for a in node.names:
            aliases[a.asname or a.name] = f"{node.module}.{a.name}"


def _dotted(node: ast.AST, aliases: dict[str, str]) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in aliases:
        return None
    return ".".join([aliases[node.id]] + parts[::-1])
