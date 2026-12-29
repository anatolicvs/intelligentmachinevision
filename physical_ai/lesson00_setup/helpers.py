"""Lesson 00 helpers (ours): code that is not a task. Standard library at import time.

The lesson environments, the packages of the record, a reader of pixi.lock, the nested `pixi run` calls, a wheel
file name parser, the rule that decides whether a CUDA build runs on a GPU, and the figures (Matplotlib, lazy).
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import tempfile
import time

from physical_ai import course
from physical_ai.common import plots

LESSON_ENVS = ("pora", "newton", "ros", "pai")

# distribution name, module name, package name in pixi.lock
PACKAGES = (
    ("numpy", "numpy", "numpy"),
    ("pytest", "pytest", "pytest"),
    ("warp-lang", "warp", "warp-lang"),
    ("newton", "newton", "newton"),
    ("mujoco", "mujoco", "mujoco"),
    ("usd-core", "pxr", "usd-core"),
    ("torch", "torch", "torch"),
    ("pyarrow", "pyarrow", "pyarrow"),
    ("scikit-image", "skimage", "scikit-image"),
    ("rclpy", "rclpy", "ros2-rclpy"),        # RoboStack names the conda package ros2-rclpy
)
DISTS = [d for d, _, _ in PACKAGES]
MODULES = {d: m for d, m, _ in PACKAGES}
LOCK_NAMES = {d: n for d, _, n in PACKAGES}

# Wheel file names of Ex 3, read on 2026-11-30 from the public indexes
# https://pypi.nvidia.com/isaacsim/ and https://pypi.org/pypi/open3d/<version>/json.
WHEELS = {
    "isaacsim 5.1": "isaacsim-5.1.0.0-cp311-none-manylinux_2_35_x86_64.whl",
    "isaacsim 4.5": "isaacsim-4.5.0.0-cp310-none-manylinux_2_34_x86_64.whl",
    "open3d 0.20": "open3d-0.20.0-cp311-cp311-manylinux_2_35_x86_64.whl",
    "open3d 0.19": "open3d-0.19.0-cp311-cp311-manylinux_2_31_x86_64.whl",
}
EXAMPLE = "basic_pendulum"         # a Newton example with its own check (test_final)
NEWTON_ENV = "newton"


# ----------------------------------------------------------------------------------------------- Ex 1: the lock


def lock_versions(env: str, lock: pathlib.Path | None = None, platform: str = "linux-64") -> dict[str, str]:
    """name -> version of every package of one environment in pixi.lock (lock format version 7).

    The environment block lists package URLs for each platform. A conda URL ends in NAME-VERSION-BUILD.conda.
    A PyPI URL has its name and version in the top-level `packages:` list. YAML quotes a version such as
    '26.8' (else it would read a number), so the quotes go.
    """
    text = (lock or course.REPO / "pixi.lock").read_text(encoding="utf-8")
    env_block = re.search(rf"^  {re.escape(env)}:\n(.*?)(?=^  \S|^\S)", text, re.S | re.M)
    if env_block is None:
        raise KeyError(f"pixi.lock has no environment {env!r}")
    urls, active = [], False
    for line in env_block.group(1).splitlines():
        m = re.match(r"^      (\S+):\s*$", line)
        if m:
            active = m.group(1).startswith(platform)
            continue
        m = re.match(r"^      - (conda|pypi): (\S+)", line)
        if m and active:
            urls.append((m.group(1), m.group(2)))
    pypi: dict[str, tuple[str, str]] = {}
    for m in re.finditer(r"^- pypi: (\S+)\n  name: (\S+)\n  version: (\S+)", text, re.M):
        pypi[m.group(1)] = (m.group(2).strip("'\""), m.group(3).strip("'\""))
    out = {}
    for kind, url in urls:
        if kind == "conda":
            stem = re.sub(r"\.(conda|tar\.bz2)$", "", url.rsplit("/", 1)[-1])
            name, version, _build = stem.rsplit("-", 2)
        else:
            name, version = pypi[url]
        out[name] = version
    return out


def report(env: str, target: str | None = None, timeout: float = 900) -> dict:
    """The record of probe() in one pixi environment, through a nested `pixi run`.

    The child starts without PYTHONNOUSERSITE: the record shows what the environment of pixi.toml sets itself.
    """
    which = course.target_name(target)
    code = ("import json, sys; sys.path.insert(0, %r); from physical_ai import course; "
            "m = course.load('00', %r); print(json.dumps(m.probe(%r)))") % (str(course.REPO), which, DISTS)
    try:
        return course.run_json("pixi:" + env, code, timeout=timeout, nested=True, unset=("PYTHONNOUSERSITE",))
    except RuntimeError as exc:
        if "NotImplementedError" in str(exc):
            raise NotImplementedError(f"lesson 00, Ex 1: probe (seen in the environment {env})") from None
        raise


def fake_user_site(base: pathlib.Path, dist: str = "pytest", version: str = "0.0.1") -> pathlib.Path:
    """A user site folder below `base` that holds a fake `dist` package. PYTHONUSERBASE=base activates it."""
    py = "python%d.%d" % tuple(map(int, __import__("platform").python_version_tuple()[:2]))
    site = base / "lib" / py / "site-packages"
    module = site / MODULES.get(dist, dist)
    module.mkdir(parents=True, exist_ok=True)
    (module / "__init__.py").write_text(f"__version__ = {version!r}\n")
    info = site / f"{dist.replace('-', '_')}-{version}.dist-info"
    info.mkdir(exist_ok=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n")
    return site


def probe_with_user_site(base: pathlib.Path, nousersite: bool, target: str | None = None) -> dict:
    """probe() in a child of the current interpreter that sees the user site `base` (or not)."""
    code = ("import json, sys; sys.path.insert(0, %r); from physical_ai import course; "
            "m = course.load('00', %r); print(json.dumps(m.probe(%r)))") % (
        str(course.REPO), course.target_name(target), DISTS)
    extra = {"PYTHONUSERBASE": str(base)}
    unset: tuple[str, ...] = ()
    if nousersite:
        extra["PYTHONNOUSERSITE"] = "1"
    else:
        unset = ("PYTHONNOUSERSITE",)
    try:
        return course.run_json("current", code, extra_env=extra, unset=unset)
    except RuntimeError as exc:
        if "NotImplementedError" in str(exc):
            raise NotImplementedError("lesson 00, Ex 1: probe") from None
        raise


# ----------------------------------------------------------------------------------------------- Ex 2: a run


def newton_run(argv: list[str], *, cache_dir: str | os.PathLike | None = None, gpu: bool = True,
               timeout: float = 1800) -> dict:
    """Run `python ARGV` in the environment newton. Returns {"exit", "seconds", "log"}.

    gpu=True keeps the GPU visible (if the caller sees one), so that only the --device argument pins the device.
    cache_dir sets WARP_CACHE_PATH: an empty folder gives a cold kernel cache.
    """
    extra = {"WARP_CACHE_PATH": str(cache_dir)} if cache_dir else {}
    start = time.perf_counter()
    proc = course.run_python("pixi:" + NEWTON_ENV, argv, timeout=timeout, gpu=gpu, extra_env=extra)
    return {"exit": proc.returncode, "seconds": round(time.perf_counter() - start, 2),
            "log": proc.stdout + "\n" + proc.stderr}


def cold_and_warm(argv: list[str], gpu: bool = True) -> tuple[dict, dict]:
    """Run the same command twice with a fresh kernel cache: first cold, then warm."""
    tmp = tempfile.mkdtemp(prefix="warp_cache_")
    try:
        return newton_run(argv, cache_dir=tmp, gpu=gpu), newton_run(argv, cache_dir=tmp, gpu=gpu)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ----------------------------------------------------------------------------------------------- Ex 3: wheels


def parse_wheel(filename: str) -> tuple[str, str, str, frozenset[str]]:
    """Name, version, build tag and the tags "python-abi-platform" of a wheel file name (PEP 427).

    A compressed tag set such as py2.py3-none-any expands to one tag for each combination.
    """
    stem = filename[:-4] if filename.endswith(".whl") else filename
    parts = stem.split("-")
    if len(parts) not in (5, 6):
        raise ValueError(f"not a wheel file name: {filename!r}")
    name, version = parts[0], parts[1]
    build = parts[2] if len(parts) == 6 else ""
    py, abi, plat = (p.lower() for p in parts[-3:])
    tags = frozenset(f"{p}-{a}-{s}" for p in py.split(".") for a in abi.split(".") for s in plat.split("."))
    return name, version, build, tags


def host_tags() -> list[str]:
    """The tags that this interpreter accepts, best first (packaging.tags.sys_tags, the rule of pip)."""
    from packaging import tags
    return [str(t) for t in tags.sys_tags()]


def lock_wheels(lock: pathlib.Path | None = None) -> list[str]:
    """Every wheel file name in pixi.lock."""
    text = (lock or course.REPO / "pixi.lock").read_text(encoding="utf-8")
    return sorted(set(re.findall(r"/([A-Za-z0-9_.+!-]+\.whl)\b", text)))


def glibc() -> tuple[int, int]:
    """The version of the C library of this host, for example (2, 34)."""
    text = os.confstr("CS_GNU_LIBC_VERSION") or "glibc 0.0"
    major, minor = text.split()[1].split(".")[:2]
    return int(major), int(minor)


# ----------------------------------------------------------------------------------------------- GPU builds


def gpu_ok(cc: tuple[int, int], arch_list: list[str]) -> bool:
    """True if a CUDA build with these targets runs on a GPU of compute capability cc.

    sm_XY is machine code: it runs on a GPU with major X and minor Y or higher (sm_90a: exactly 9.0).
    compute_XY is PTX: the driver compiles it for any GPU with cc X.Y or higher.
    """
    for arch in arch_list:
        m = re.fullmatch(r"(sm|compute)_(\d+)(\d)([a-z]?)", arch)
        if m is None:
            continue
        major, minor, kind, suffix = int(m.group(2)), int(m.group(3)), m.group(1), m.group(4)
        if kind == "sm" and cc[0] == major and (cc[1] == minor if suffix else cc[1] >= minor):
            return True
        if kind == "compute" and tuple(cc) >= (major, minor):
            return True
    return False


def torch_build() -> dict:
    """The CUDA version and the GPU targets of the installed torch, read without a GPU."""
    import torch
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "arch": list(torch.cuda.get_arch_list())}


# ----------------------------------------------------------------------------------------------- figures


def plot_record(rows: dict, path: pathlib.Path) -> None:
    """A table: one row for each package, one column for each environment. Red: drift from pixi.lock."""
    envs = list(rows)
    cells, colors = [], []
    for dist in DISTS:
        line, shade = [], []
        for env in envs:
            r = rows[env]
            v = r["versions"].get(dist)
            line.append(v or "-")
            shade.append(plots.BAD if dist in r["drift"] else (plots.OK if v else plots.NONE))
        cells.append(line)
        colors.append(shade)
    cells.append([rows[e]["python"] for e in envs])
    colors.append(["#e8eaf6"] * len(envs))
    cells.append(["off" if not rows[e]["user_site"] else "ON" for e in envs])
    colors.append([plots.OK if not rows[e]["user_site"] else plots.BAD for e in envs])
    labels = DISTS + ["python", "user site"]
    fig, ax = plots.figure(1.9 + 1.6 * len(envs), 0.38 * len(labels) + 1.1)
    ax.axis("off")
    table = ax.table(cellText=cells, cellColours=colors, rowLabels=labels, colLabels=envs, loc="center",
                     cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.25)
    ax.set_title("Ex 1: the record of each lesson environment (green: equals pixi.lock, grey: not installed)",
                 fontsize=10)
    plots.save(fig, path)


def plot_runs(runs: dict, path: pathlib.Path) -> None:
    """Bars: wall time of the Newton check with a cold and a warm kernel cache; labels: compiled modules."""
    names = list(runs)
    secs = [runs[n]["seconds"] for n in names]
    fig, ax = plots.figure(6.4, 3.6)
    bars = ax.bar(names, secs, color=[plots.COLORS["uncertainty"] if "cold" in n else plots.COLORS["state"]
                                      for n in names])
    for bar, n in zip(bars, names):
        r = runs[n]
        ax.annotate(f"{r['compiled']} of {r['modules']} modules compiled\nexit {r['exit']}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()), ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("wall time [s] (includes the start of pixi)")
    ax.set_title(f"Ex 2: Newton's own check of {EXAMPLE}, device pinned")
    ax.set_ylim(0, max(secs) * 1.3)
    plots.save(fig, path)


def plot_wheels(verdicts: dict, host: dict, path: pathlib.Path) -> None:
    """A grid: one row for each wheel, one column for the python part and the platform part."""
    from matplotlib.patches import Rectangle
    names = list(verdicts)
    fig, ax = plots.figure(8.6, 0.55 * len(names) + 1.6)
    for i, n in enumerate(names):
        v = verdicts[n]
        for j, part in enumerate(("python", "platform")):
            ax.add_patch(Rectangle((j, i), 1, 1, color=plots.BAD if part in v["blocking"] else plots.OK))
            ax.text(j + 0.5, i + 0.5, v[part], ha="center", va="center", fontsize=8)
        ax.add_patch(Rectangle((2, i), 0.8, 1, color=plots.OK if v["installable"] else plots.BAD))
        ax.text(2.4, i + 0.5, "installs" if v["installable"] else "refused", ha="center", va="center", fontsize=8)
    ax.set_xlim(0, 2.8)
    ax.set_ylim(len(names), 0)
    ax.set_xticks([0.5, 1.5, 2.4], ["python and ABI tags", "platform tag", "verdict"])
    ax.set_yticks([i + 0.5 for i in range(len(names))], names)
    ax.set_title(f"Ex 3: wheels on this host: Python {host['python']}, glibc {host['glibc']} "
                 f"(red: the part that blocks)", fontsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    plots.save(fig, path)
