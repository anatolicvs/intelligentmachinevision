"""Runner of the Kaggle notebooks of physical_ai/ (ours). Standard library only, Python 3.10 or newer.

A notebook writes the lesson files below repo/ and calls these functions:

  make_env      a Python environment with pinned versions (uv), or an interpreter that you name
  fetch_asset   files of an open repository at a pinned commit (sparse git; Git LFS files by HTTPS)
  Session       a Python process of one environment that keeps its variables from cell to cell
  register_sim  the cell magic %%sim NAME: the cell runs in the Session NAME, its pictures show in the notebook
  run_lesson    run.py and the tests of one lesson in that environment
  compare       a new results.json against the committed one, value by value
  report        a text table and a JSON file for all lessons of the notebook

The lesson code never runs in the notebook kernel. It runs in a child process with the pinned versions, so
the numbers do not depend on the packages of the notebook image.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

# Keys of results.json that hold a wall time, a rate or a ratio of wall times: they depend on the machine.
MACHINE_KEY = re.compile(
    r"(^|[._])(seconds|second|sec|ms|us|wall|time_s|times_s|elapsed|duration|speedup|fps|hz|per_s|per_second|"
    r"steps_per_s|rate_hz|compile|cold|warm|budget)([._]|$)|(_s|_ms|_us|_seconds|_per_s|_fps|_speedup)$",
    re.IGNORECASE)
CLOSE_REL = 1e-9            # a float that differs by less than this relative amount counts as "close"
LFS_HEAD = b"version https://git-lfs.github.com/spec/v1"


def sh(cmd: list[str], *, cwd: str | os.PathLike | None = None, env: dict[str, str] | None = None,
       log: pathlib.Path | None = None, tail: int = 12, timeout: float | None = None) -> tuple[int, float, str]:
    """Run a command. Return (exit code, seconds, output). Print the last `tail` lines of the output."""
    start = time.time()
    try:
        proc = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, text=True, timeout=timeout,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        code, text = proc.returncode, proc.stdout or ""
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        code, text = 124, (out.decode(errors="replace") if isinstance(out, bytes) else out) + "\nTIMEOUT"
    seconds = time.time() - start
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(text, encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    if tail and lines:
        print("\n".join("    " + line[:200] for line in lines[-tail:]), flush=True)
    return code, seconds, text


# ----------------------------------------------------------------------------------------- environment


def heavy_folder(candidates: list[str | os.PathLike]) -> pathlib.Path:
    """The first folder of `candidates` that this process can make and write to.

    The environments and the data go there. On Kaggle the first choice is a folder outside the saved output.
    """
    for name in candidates:
        path = pathlib.Path(name)
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return path
        except OSError:
            continue
    raise OSError("no folder to write to: " + ", ".join(str(c) for c in candidates))


def uv_command() -> list[str]:
    """The uv command. Install uv with pip when the machine does not have it."""
    exe = shutil.which("uv")
    if exe:
        return [exe]
    probe = subprocess.run([sys.executable, "-m", "uv", "--version"], capture_output=True, text=True)
    if probe.returncode != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
    return [sys.executable, "-m", "uv"]


def make_env(name: str, python: str, requirements: list[str], root: str | os.PathLike,
             index_urls: tuple[str, ...] = ()) -> str:
    """Make the environment `root/name` with uv and return its interpreter.

    python        the Python version of the lesson environment, for example "3.12"
    requirements  pinned requirement lines ("numpy==2.5.5")
    index_urls    extra package indexes (the CPU wheels of PyTorch)
    The environment variable PAI_KAGGLE_PYTHON_<NAME> names an interpreter to use instead (no install).
    A second call with the same requirements does nothing.
    """
    override = os.environ.get(f"PAI_KAGGLE_PYTHON_{name.upper()}")
    if override:
        print(f"environment {name}: the interpreter of PAI_KAGGLE_PYTHON_{name.upper()}")
        return override
    folder = pathlib.Path(root).resolve() / name
    py = folder / "bin" / "python"
    stamp = folder / "requirements.sha256"
    digest = hashlib.sha256("\n".join([python, *requirements, *index_urls]).encode()).hexdigest()
    if py.exists() and stamp.exists() and stamp.read_text().strip() == digest:
        print(f"environment {name}: ready")
        return str(py)
    uv = uv_command()
    env = dict(os.environ, UV_LINK_MODE="copy", PYTHONNOUSERSITE="1")
    folder.parent.mkdir(parents=True, exist_ok=True)
    listing = folder.parent / f"{name}_requirements.txt"
    listing.write_text("\n".join(requirements) + "\n", encoding="utf-8")
    start = time.time()
    steps = [uv + ["venv", "--quiet", "--clear", "--managed-python", "--python", python, str(folder)],
             uv + ["pip", "install", "--quiet", "--python", str(py), "-r", str(listing)]
             + [arg for url in index_urls for arg in ("--extra-index-url", url)]
             + (["--index-strategy", "unsafe-best-match"] if index_urls else [])]
    for step in steps:
        code, _, text = sh(step, env=env, tail=0)
        if code != 0:
            raise RuntimeError(f"environment {name}: exit {code}\n{text[-3000:]}")
    stamp.write_text(digest + "\n")
    print(f"environment {name}: Python {python}, {len(requirements)} pinned packages, {time.time() - start:.0f} s")
    return str(py)


def versions(python: str, dists: list[str]) -> dict[str, str | None]:
    """Installed versions of distributions in an environment."""
    code = ("import importlib.metadata as m, json, sys\nout = {}\n"
            "for d in sys.argv[1:]:\n"
            "    try:\n        out[d] = m.version(d)\n"
            "    except m.PackageNotFoundError:\n        out[d] = None\n"
            "print(json.dumps(out))")
    proc = subprocess.run([python, "-c", code, *dists], capture_output=True, text=True,
                          env=dict(os.environ, PYTHONNOUSERSITE="1"))
    return json.loads(proc.stdout.strip().splitlines()[-1]) if proc.returncode == 0 else {}


# ----------------------------------------------------------------------------------------- assets


def fetch_asset(spec: dict[str, Any], repo: str | os.PathLike) -> pathlib.Path:
    """Get the files `spec["patterns"]` of a git repository at the commit `spec["commit"]`.

    spec keys: url, commit, dest (relative to `repo`), patterns (sparse checkout patterns), lfs (bool).
    With lfs, each Git LFS pointer file becomes the real file. The SHA-256 of the pointer checks the download.
    """
    dest = pathlib.Path(repo) / spec["dest"]
    stamp = dest / ".fetched"
    if stamp.exists() and stamp.read_text().strip() == spec["commit"]:
        print(f"asset {spec['dest']}: ready")
        return dest
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1", GIT_TERMINAL_PROMPT="0")
    start = time.time()
    for step in (["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", spec["url"], str(dest)],
                 ["git", "-C", str(dest), "sparse-checkout", "set", "--no-cone", *spec["patterns"]],
                 ["git", "-C", str(dest), "-c", "advice.detachedHead=false", "checkout", "--quiet", spec["commit"]]):
        code, _, text = sh(step, env=env, tail=0)
        if code != 0:
            raise RuntimeError(f"asset {spec['dest']}: exit {code}\n{text[-2000:]}")
    files = [p for p in dest.rglob("*") if p.is_file() and ".git" not in p.relative_to(dest).parts]
    size = sum(p.stat().st_size for p in files)
    if spec.get("lfs"):
        size = _lfs_pull(spec, dest, files)
    stamp.write_text(spec["commit"] + "\n")
    print(f"asset {spec['dest']}: {len(files)} files, {size / 1e6:.1f} MB, commit {spec['commit'][:7]}, "
          f"{time.time() - start:.0f} s")
    return dest


def _lfs_pull(spec: dict[str, Any], dest: pathlib.Path, files: list[pathlib.Path]) -> int:
    """Replace each Git LFS pointer below `dest` with its file. Return the total size in bytes."""
    slug = re.sub(r"\.git$", "", spec["url"].split("github.com/")[-1])
    base = f"https://media.githubusercontent.com/media/{slug}/{spec['commit']}/"

    def one(path: pathlib.Path) -> int:
        head = path.read_bytes()[:400]
        if not head.startswith(LFS_HEAD):
            return path.stat().st_size
        oid = re.search(rb"oid sha256:([0-9a-f]{64})", head).group(1).decode()
        url = base + urllib.request.quote(path.relative_to(dest).as_posix())
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=300) as response:
                    data = response.read()
                if hashlib.sha256(data).hexdigest() == oid:
                    path.write_bytes(data)
                    return len(data)
            except OSError:
                pass
            time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"download failed or the SHA-256 is wrong: {url}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        return sum(pool.map(one, files))


# ----------------------------------------------------------------------------------------- one lesson


def child_env(data: str | os.PathLike, target: str = "solution", gpu: bool = False) -> dict[str, str]:
    """The variables of a lesson process: no user site, no GPU by accident, data below `data`.

    PYTHONHASHSEED=0: Python changes hash() of text and bytes in each process. A lesson that seeds a random
    generator from hash() then gives other numbers in each run (helpers.reach of lesson 09 does this).
    IMV_SOURCES points to an empty folder: a notebook reads no private copy of course pages or course data, even on a
    machine that has one, so a proof run sees what a Kaggle machine sees.
    """
    data = pathlib.Path(data).resolve()
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", PYTHONHASHSEED="0",
               PAI_TARGET=target, PAI_STRICT="0", IMV_DATA=str(data), IMV_SOURCES=str(data / "no_private_sources"))
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("PIXI_ENVIRONMENT_NAME", "PYTHONPATH", "SLURM_JOB_ID", "PAI_PRIVATE_DATA"):
        env.pop(key, None)
    return env


# ----------------------------------------------------------------------------------------- live sessions

# The program of a Session process. It reads one JSON line {"code": ...} for each cell from standard input, runs the
# code in one namespace and answers with one line: the byte 0x1e, then JSON {"ok", "error", "shown"}. Everything
# that the code prints goes to standard output before that line, so the notebook can print it as it comes.
SESSION_SERVER = r'''
import ast, json, linecache, os, pathlib, sys, traceback
OUT = pathlib.Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, os.getcwd())
sys.stderr = sys.stdout       # Python warnings and messages show below the cell; native output of fd 2 goes to the log
_SHOWN, _COUNT = [], [0]


def _new_path(suffix):
    _COUNT[0] += 1
    return OUT / f"shown_{os.getpid()}_{_COUNT[0]:03d}{suffix}"


def show(item, width=None):
    """Show a Matplotlib figure, a PNG or GIF file, or an RGB array (H x W x 3) below the cell."""
    if hasattr(item, "savefig"):
        import matplotlib.pyplot as plt
        path = _new_path(".png")
        item.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(item)
    elif isinstance(item, (str, os.PathLike)):
        path = pathlib.Path(item)
    else:
        import numpy as np
        from PIL import Image
        a = np.asarray(item)
        if a.dtype != np.uint8:
            a = (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        path = _new_path(".png")
        Image.fromarray(a[..., :3]).save(path)
    _SHOWN.append({"path": str(pathlib.Path(path).resolve()), "width": width})
    return path


def show_gif(frames, fps=20, width=None):
    """Write RGB frames as a looping GIF and show it below the cell. Returns the path of the GIF."""
    from physical_ai.common import plots
    path = plots.gif(frames, _new_path(".gif"), fps=fps)
    _SHOWN.append({"path": str(path.resolve()), "width": width})
    return path


class _QuietWarp:
    """Sets warp.config.log_level to WARNING as soon as Warp loads it: no banner, no kernel load times."""

    def find_spec(self, name, path, target=None):
        if name != "warp.config":
            return None
        sys.meta_path.remove(self)
        import importlib.util
        spec = importlib.util.find_spec(name)
        if spec is not None and spec.loader is not None:
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                module.log_level = 30
            spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _QuietWarp())
NS = {"__name__": "__main__", "show": show, "show_gif": show_gif}
for number, line in enumerate(sys.stdin, 1):
    code = json.loads(line)["code"]
    _SHOWN.clear()
    ok, error = True, ""
    name = f"<cell {number}>"
    linecache.cache[name] = (len(code), None, code.splitlines(True), name)
    try:
        tree = ast.parse(code, name)
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = ast.Expression(tree.body.pop().value)
        exec(compile(tree, name, "exec"), NS)
        if last is not None:
            value = eval(compile(last, name, "eval"), NS)
            if hasattr(value, "savefig"):
                show(value)
            elif value is not None and not (isinstance(value, pathlib.PurePath)       # the path of show() itself
                                            and any(item["path"] == str(pathlib.Path(value).resolve())
                                                    for item in _SHOWN)):
                print(repr(value))
    except BaseException:
        kind, value, tb = sys.exc_info()
        ok, error = False, "".join(traceback.format_exception(kind, value, tb.tb_next))
    sys.stdout.flush()
    sys.stdout.write("\x1e" + json.dumps({"ok": ok, "error": error, "shown": list(_SHOWN)}) + "\n")
    sys.stdout.flush()
'''


# Lines of the lesson libraries that say nothing about the lesson: Warp's kernel load times and its probe for a CUDA
# device, which this CPU notebook hides on purpose.
NOISE = re.compile(r"^(Module \S+( [0-9a-f]{7})? load on device '[^']*' took [0-9.]+ ms.*|Warp CUDA error.*)$")


class SessionError(RuntimeError):
    """The code of a %%sim cell raised an exception in the Session process."""


class Session:
    """A Python process of one lesson environment. It keeps its variables from one notebook cell to the next.

    The process runs in the folder `repo` (so `from physical_ai import course` works) with the variables of
    child_env, and it writes the pictures of `show` and `show_gif` to `out`.
    """

    def __init__(self, name: str, python: str, repo: str | os.PathLike, data: str | os.PathLike,
                 out: str | os.PathLike, target: str = "solution") -> None:
        self.name = name
        pathlib.Path(out).mkdir(parents=True, exist_ok=True)
        self.log = pathlib.Path(out).resolve() / f"session_{name}_stderr.log"   # compiler and driver output of fd 2
        with open(self.log, "w", encoding="utf-8") as log:
            self.proc = subprocess.Popen([python, "-u", "-c", SESSION_SERVER, str(pathlib.Path(out).resolve())],
                                         cwd=str(pathlib.Path(repo).resolve()), env=child_env(data, target),
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                         text=True, bufsize=1)

    def run(self, code: str) -> list[dict[str, Any]]:
        """Run `code` in the process, print its output as it comes and return the list of pictures to show."""
        if self.proc.poll() is not None:
            raise SessionError(f"the {self.name} process has ended with exit {self.proc.returncode}")
        self.proc.stdin.write(json.dumps({"code": code}) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                tail = self.log.read_text(encoding="utf-8", errors="replace")[-3000:]
                raise SessionError(f"the {self.name} process ended with exit {self.proc.wait()}:\n{tail}")
            if "\x1e" in line:
                before, _, payload = line.partition("\x1e")
                if before:
                    print(before, flush=True)
                reply = json.loads(payload)
                break
            if not NOISE.match(line):
                print(line, end="", flush=True)
        if not reply["ok"]:
            raise SessionError(f"the cell failed in the {self.name} environment:\n{reply['error']}")
        return reply["shown"]

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def show_files(shown: list[dict[str, Any]]) -> None:
    """Show the pictures of a %%sim cell in the notebook: a PNG as an image, a GIF as an HTML image (it loops)."""
    import base64
    from IPython.display import HTML, Image, display
    for item in shown:
        path = pathlib.Path(item["path"])
        width = item.get("width")
        if path.suffix.lower() == ".gif":
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            size = f' width="{int(width)}"' if width else ""
            display(HTML(f'<img src="data:image/gif;base64,{data}"{size} style="max-width:100%"/>'))
        else:
            display(Image(filename=str(path), width=width))


def register_sim(sessions: dict[str, Session]) -> None:
    """Register the cell magic %%sim NAME. The cell runs in sessions[NAME]; its pictures show below it."""
    from IPython import get_ipython

    def sim(line: str, cell: str) -> None:
        name = line.strip()
        if name not in sessions:
            raise SessionError(f"no environment {name!r} in this notebook: {', '.join(sessions)}")
        show_files(sessions[name].run(cell))

    get_ipython().register_magic_function(sim, "cell", "sim")


def run_lesson(repo: str | os.PathLike, lesson: str, python: str, *, quick: bool = False,
               data: str | os.PathLike = "data", target: str = "solution", logs: str | os.PathLike = "logs",
               timeout: float = 3000.0) -> dict[str, Any]:
    """Run run.py and the tests of one lesson. Return the times, the test counts and the results path."""
    repo = pathlib.Path(repo).resolve()
    logs = pathlib.Path(logs).resolve()
    env = child_env(data, target)
    row: dict[str, Any] = {"lesson": lesson, "quick": quick, "target": target}

    print(f"{lesson}: run.py" + (" --quick" if quick else ""), flush=True)
    code, seconds, _ = sh([python, f"physical_ai/{lesson}/run.py"] + (["--quick"] if quick else []), cwd=repo,
                          env=env, log=logs / f"{lesson}_run.log", tail=4, timeout=timeout)
    row["run"] = {"exit": code, "seconds": round(seconds, 1)}
    figures = repo / "physical_ai" / lesson / "figures"
    if quick:
        figures = figures / "quick"
    if target == "exercise":
        figures = figures / "exercise"
    row["figures"] = str(figures)
    row["results"] = str(figures / "results.json") if (figures / "results.json").is_file() else None

    marks = "not gpu and not slow" if quick else "not gpu"
    xml = logs / f"{lesson}_tests.xml"
    print(f"{lesson}: tests ({marks})", flush=True)
    code, seconds, _ = sh([python, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", f"--junitxml={xml}", "-m",
                           marks,
                           f"physical_ai/{lesson}/tests"], cwd=repo, env=env, log=logs / f"{lesson}_tests.log",
                          tail=3, timeout=timeout)
    counts = {"exit": code, "seconds": round(seconds, 1), "passed": 0, "failed": 0, "skipped": 0, "open": 0,
              "skip_reasons": {}, "failures": []}
    if xml.is_file():
        for case in ET.parse(xml).getroot().iter("testcase"):
            failure = case.find("failure") if case.find("failure") is not None else case.find("error")
            skipped = case.find("skipped")
            if failure is not None:
                counts["failed"] += 1
                counts["failures"].append(f"{case.get('name')}: {(failure.get('message') or '')[:200]}")
            elif skipped is not None:
                reason = public_text(skipped.get("message") or "", repo, data)
                if reason.startswith("OPEN"):
                    counts["open"] += 1
                else:
                    counts["skipped"] += 1
                    counts["skip_reasons"][reason] = counts["skip_reasons"].get(reason, 0) + 1
            else:
                counts["passed"] += 1
    row["tests"] = counts
    return row


def public_text(text: str, repo: str | os.PathLike, data: str | os.PathLike) -> str:
    """A skip reason without the absolute folders of this machine."""
    for folder, name in ((pathlib.Path(data).resolve(), "$IMV_DATA"), (pathlib.Path(repo).resolve(), "repo")):
        text = text.replace(str(folder), name)
    return re.sub(r"\s+", " ", text).strip()[:160]


# ----------------------------------------------------------------------------------------- comparison


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """{"a": {"b": [1, 2]}} -> {"a.b.0": 1, "a.b.1": 2}."""
    out: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            out.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            out.update(flatten(item, f"{prefix}.{index}" if prefix else str(index)))
    else:
        out[prefix] = value
    return out


def classify(key: str, old: Any, new: Any, known: re.Pattern | None = None) -> str:
    """exact, close (floats within CLOSE_REL), machine (a time or a rate), known (a listed key) or different."""
    number = (int, float)
    if type(old) is type(new) and old == new:
        return "exact"
    if isinstance(old, number) and isinstance(new, number) and not isinstance(old, bool) and not isinstance(new, bool):
        if old == new or (isinstance(old, float) and isinstance(new, float) and math.isnan(old) and math.isnan(new)):
            return "exact"
        if MACHINE_KEY.search(key):
            return "machine"
        scale = max(abs(old), abs(new))
        if math.isfinite(scale) and abs(old - new) <= CLOSE_REL * scale:
            return "close"
    elif MACHINE_KEY.search(key):
        return "machine"
    return "known" if known is not None and known.search(key) else "different"


def compare(reference: str | os.PathLike, new: str | os.PathLike | None, known: str | None = None,
            limit: int = 14) -> dict[str, Any]:
    """Compare two results.json files. The keys meta and sources stay out.

    known  a regular expression for the keys of this lesson with a known cause of a difference: the rounding of
           the CPU, the PyTorch build, or data that the notebook does not download. The lesson text names the cause.
    Returns the count of each class and the first `limit` rows that are not exact.
    """
    ref = json.loads(pathlib.Path(reference).read_text(encoding="utf-8"))
    out: dict[str, Any] = {"values": 0, "exact": 0, "close": 0, "machine": 0, "known": 0, "different": 0, "missing": 0,
                           "extra": 0, "rows": [], "reference_meta": {k: ref.get("meta", {}).get(k) for k in
                                                                      ("date", "python", "versions", "cpu", "quick")}}
    old = flatten({k: v for k, v in ref.items() if k not in ("meta", "sources")})
    out["values"] = len(old)
    if new is None or not pathlib.Path(new).is_file():
        out["missing"] = len(old)
        return out
    got = json.loads(pathlib.Path(new).read_text(encoding="utf-8"))
    out["new_meta"] = {k: got.get("meta", {}).get(k) for k in ("date", "python", "versions", "cpu", "quick")}
    cur = flatten({k: v for k, v in got.items() if k not in ("meta", "sources")})
    pattern = re.compile(known) if known else None
    rows = []
    for key, value in old.items():
        if key not in cur:
            out["missing"] += 1
            rows.append((key, "missing", value, None))
            continue
        kind = "missing" if cur[key] is None and value is not None else classify(key, value, cur[key], pattern)
        out[kind] += 1
        if kind != "exact":
            rows.append((key, kind, value, cur[key]))
    for key in cur:
        if key not in old and cur[key] is not None:
            out["extra"] += 1
            rows.append((key, "extra", None, cur[key]))
    order = {"different": 0, "known": 1, "missing": 2, "extra": 3, "close": 4, "machine": 5}
    rows.sort(key=lambda r: order[r[1]])
    out["rows"] = [{"key": k, "class": c, "committed": a, "here": b} for k, c, a, b in rows[:limit]]
    out["rows_cut"] = max(0, len(rows) - limit)
    return out


# ----------------------------------------------------------------------------------------- report


def cpu_model() -> str:
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return " ".join(line.split(":", 1)[1].split())
    except OSError:
        pass
    return platform.processor() or platform.machine()


def show(row: dict[str, Any], diff: dict[str, Any]) -> None:
    """Print the result of one lesson: the tests, then the table of the values that are not exact."""
    t = row["tests"]
    print(f"{row['lesson']}: run.py exit {row['run']['exit']} in {row['run']['seconds']} s; tests "
          f"{t['passed']} passed, {t['failed']} failed, {t['skipped']} skipped, {t['open']} open in {t['seconds']} s")
    for reason, count in t["skip_reasons"].items():
        print(f"    skipped {count}: {reason}")
    for failure in t["failures"]:
        print(f"    FAILED {failure}")
    print(f"    {diff['values']} committed values: {diff['exact']} exact, {diff['close']} close, "
          f"{diff['machine']} machine, {diff['known']} known, {diff['different']} different, "
          f"{diff['missing']} missing, {diff['extra']} extra")
    if diff["rows"]:
        print(f"    {'key':58s} {'class':10s} {'committed':>22s} {'here':>22s}")
        for r in diff["rows"]:
            print(f"    {r['key'][:58]:58s} {r['class']:10s} {_short(r['committed']):>22s} {_short(r['here']):>22s}")
        if diff["rows_cut"]:
            print(f"    ... and {diff['rows_cut']} more rows (see the JSON file)")


def _short(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value)[:22]


def report(title: str, mode: str, rows: list[dict[str, Any]], diffs: list[dict[str, Any]],
           env_versions: dict[str, Any], out: str | os.PathLike, seconds: float) -> dict[str, Any]:
    """Print the summary table and write the JSON file. Return the payload."""
    print(f"{'lesson':28s} {'run s':>7s} {'tests s':>8s} {'pass':>5s} {'fail':>5s} {'skip':>5s} {'values':>7s} "
          f"{'exact':>6s} {'close':>6s} {'machine':>8s} {'known':>6s} {'differ':>7s} {'missing':>8s}")
    lessons = []
    for row, diff in zip(rows, diffs):
        t = row["tests"]
        print(f"{row['lesson']:28s} {row['run']['seconds']:7.1f} {t['seconds']:8.1f} {t['passed']:5d} "
              f"{t['failed']:5d} {t['skipped']:5d} {diff['values']:7d} {diff['exact']:6d} {diff['close']:6d} "
              f"{diff['machine']:8d} {diff['known']:6d} {diff['different']:7d} {diff['missing']:8d}")
        lessons.append({"lesson": row["lesson"], "run": row["run"],
                        "tests": {k: v for k, v in t.items()}, "comparison": diff})
    ok = all(r["run"]["exit"] == 0 and r["tests"]["failed"] == 0 and r["tests"]["exit"] in (0, 5) for r in rows)
    different = sum(d["different"] for d in diffs)
    missing = sum(d["missing"] for d in diffs)
    payload = {"notebook": title, "mode": mode, "python_of_the_kernel": platform.python_version(),
               "cpu": cpu_model(), "cpu_count": os.cpu_count(), "seconds": round(seconds, 1),
               "environments": env_versions, "all_runs_and_tests_passed": ok,
               "all_committed_values_repeat": (different == 0) if mode == "full" else None,
               "different_values": different, "missing_values": missing, "lessons": lessons}
    path = pathlib.Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"\nruns and tests passed: {ok}")
    if mode == "full":
        print(f"committed values that differ here: {different}; committed values that this run did not produce: "
              f"{missing}")
    else:
        print("reduced mode: run.py --quick uses smaller runs, so its numbers differ from the committed ones")
    print(f"total time: {seconds:.0f} s; wrote {path}")
    return payload
