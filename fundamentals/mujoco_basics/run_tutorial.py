#!/usr/bin/env python3
"""Run every code cell of the MuJoCo tutorial notebook, headless, in one namespace.

Source: google-deepmind/mujoco, python/tutorial.ipynb, commit 4fd026999f64dc280c3e9de96d48d3a4527e211b
(2026-10-22), Apache-2.0. `tutorial.ipynb` next to this file is our copy: it runs in the pixi environment
"pora" and changes only cell 0 (a note), cell 2 (setup without installs) and cell 92 (one SHA-checked
file instead of `git clone`). NOTEBOOK_SHA256 pins our copy; UPSTREAM_NOTEBOOK_SHA256 records the upstream
file. This runner is ours.

The runner changes the notebook only as follows. Each change goes into report.json, cell by cell.
- It drops IPython lines: `!shell` commands and `%magic` lines. Our copy has none; the rules stay for the
  upstream file (--notebook).
- It drops `from google.colab import files` (upstream file only).
- Without EGL (MUJOCO_GL is not `egl`) it skips the nvidia-smi check and the EGL vendor file of the upstream cell 2.
- It replaces mediapy.show_image(s) and show_video(s) with functions that write PNG and MP4 files.
- It saves each open Matplotlib figure at the end of its cell, like the inline backend shows it.
- It gives cell 92 the humanoid model: through MUJOCO_TUTORIAL_HUMANOID for our copy, or at the path that
  `git clone` would create for the upstream file.
  Order: a local file with the pinned SHA-256, then the download cache, then one download.

A dropped line becomes `pass`, thus the line numbers in a traceback are the line numbers of the cell.
To run the notebook in a real Jupyter kernel instead, use run_notebook_jupyter.py.

Usage (from the repository root):
  MUJOCO_GL=egl pixi run --frozen -e pora python fundamentals/mujoco_basics/run_tutorial.py   # a GPU node, see slurms/mujoco_tutorial.sh
  pixi run --frozen -e pora python fundamentals/mujoco_basics/run_tutorial.py --prefetch      # login node: fill the download cache
  pixi run --frozen -e pora python fundamentals/mujoco_basics/run_tutorial.py --copy-figures RUN_DIR
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import datetime
import hashlib
import io
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
import traceback
import urllib.request
from collections.abc import Mapping
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NOTEBOOK = HERE / "tutorial.ipynb"
UPSTREAM = "google-deepmind/mujoco python/tutorial.ipynb"
UPSTREAM_COMMIT = "4fd026999f64dc280c3e9de96d48d3a4527e211b"
NOTEBOOK_SHA256 = "90227131add488e17eef6d15cf2b507bce26f5b3ecce388965e2828553e4cec7"  # our copy: upstream with cells 0, 2 and 92 changed
UPSTREAM_NOTEBOOK_SHA256 = "51f30737b96d649e68cf29a0f849851c0f4724edfd0891555fd50d37427cc083"  # the upstream file
OUT_ROOT = Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser() / "mujoco_tutorial"
FFMPEG = REPO / ".pixi" / "envs" / "media" / "bin" / "ffmpeg"
FIGURES = HERE / "figures"
FIGURE_BUDGET = 3 * 1024 * 1024  # bytes: the figures that go into git

# The one network file of the notebook. Cell 92 runs `!git clone https://github.com/google-deepmind/mujoco`
# and then opens mujoco/model/humanoid/humanoid.xml. The file has no include and no mesh.
HUMANOID_RELPATH = "mujoco/model/humanoid/humanoid.xml"
HUMANOID_URL = f"https://raw.githubusercontent.com/google-deepmind/mujoco/{UPSTREAM_COMMIT}/model/humanoid/humanoid.xml"
HUMANOID_SHA256 = "acc9167550bf20580717a551467e6e8d0d03d1916d24bbe4b734ce11afb99406"
HUMANOID_CACHE = OUT_ROOT / "_downloads" / f"mujoco_{UPSTREAM_COMMIT[:8]}" / "model" / "humanoid" / "humanoid.xml"

# Lines that the runner drops: (pattern on the stripped line, reason).
DROP_RULES = [
    (re.compile(r"^!"), "IPython shell command; the environment has the packages and ffmpeg"),
    (re.compile(r"^%env\s+MUJOCO_GL"), "IPython magic; the runner takes MUJOCO_GL from the environment"),
    (re.compile(r"^%"), "IPython magic"),
    (re.compile(r"^from google\.colab import files$"), "Colab-only module; the notebook never uses `files`"),
]
# Rewrites only for a run without EGL: (exact stripped line, replacement, reason).
NO_EGL_REWRITES = [
    ("if subprocess.run('nvidia-smi').returncode:", "if False:",
     "the Colab GPU check needs nvidia-smi; this backend renders without a GPU"),
    ("if not os.path.exists(NVIDIA_ICD_CONFIG_PATH):", "if False:",
     "the NVIDIA EGL vendor file is for EGL only"),
]
# A dropped line that downloads a file: (pattern, what the runner stages instead).
STAGE_RULES = [(re.compile(r"git clone https://github\.com/google-deepmind/mujoco"), "humanoid"),
               (re.compile(r"MUJOCO_TUTORIAL_HUMANOID"), "humanoid_env")]  # cell 92 of our copy

# Outputs of a run that the README shows: {name in media/ of the run directory: name in figures/}.
README_FIGURES: dict[str, str] = {
    "cell032_image1.png": "cell032_first_render.png",
    "cell052_video1_strip.png": "cell052_tippe_top_strip.png",
    "cell054_fig1.png": "cell054_tippe_top_plot.png",
    "cell061_fig1.png": "cell061_chaos.png",
    "cell063_fig1.png": "cell063_energy_vs_timestep.png",
    "cell065_fig1.png": "cell065_divergence.png",
    "cell071_fig1.png": "cell071_contact_forces.png",
    "cell073_video1_strip.png": "cell073_friction_strip.png",
    "cell079_fig1.png": "cell079_accelerometer.png",
    "cell084_image1.png": "cell084_depth.png",
    "cell085_image1.png": "cell085_segmentation.png",
    "cell088_fig1.png": "cell088_camera_matrix.png",
    "cell092_video1_strip.png": "cell092_ghost_humanoid_strip.png",
}


# --------------------------------------------------------------------------- helpers


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def command_output(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def humanoid_roots() -> list[Path]:
    """Where a local humanoid.xml could be: the Menagerie submodule and the installed mujoco package."""
    roots = [REPO / "third_party" / "mujoco_menagerie"]
    try:
        import importlib.util

        spec = importlib.util.find_spec("mujoco")
        if spec and spec.origin:
            roots.append(Path(spec.origin).parent)
    except (ImportError, ValueError):
        pass
    return roots


def resolve_humanoid(log: list[dict]) -> Path:
    """Path of a humanoid.xml with the pinned SHA-256. Downloads it once into the cache if no copy exists."""
    candidates = []
    for root in humanoid_roots():
        found = sorted(root.rglob("humanoid.xml")) if root.is_dir() else []
        log.append({"searched": str(root), "files_named_humanoid_xml": len(found)})
        candidates.extend(found)
    for path in candidates:
        digest = sha256(path)
        log.append({"candidate": str(path), "sha256": digest, "equivalent": digest == HUMANOID_SHA256})
        if digest == HUMANOID_SHA256:
            return path
    if HUMANOID_CACHE.exists():
        digest = sha256(HUMANOID_CACHE)
        log.append({"candidate": str(HUMANOID_CACHE), "sha256": digest, "equivalent": digest == HUMANOID_SHA256})
        if digest == HUMANOID_SHA256:
            return HUMANOID_CACHE
    HUMANOID_CACHE.parent.mkdir(parents=True, exist_ok=True)
    partial = HUMANOID_CACHE.with_suffix(".part")
    with urllib.request.urlopen(HUMANOID_URL, timeout=60) as response:
        partial.write_bytes(response.read())
    digest = sha256(partial)
    log.append({"download": HUMANOID_URL, "sha256": digest, "equivalent": digest == HUMANOID_SHA256})
    if digest != HUMANOID_SHA256:
        raise RuntimeError(f"{HUMANOID_URL}: SHA-256 {digest}, expected {HUMANOID_SHA256}")
    partial.replace(HUMANOID_CACHE)
    return HUMANOID_CACHE


def transform(source: str, gl: str) -> tuple[str, list[dict], list[str]]:
    """Apply DROP_RULES (and NO_EGL_REWRITES without EGL). Returns the new source, the changes, the stage requests."""
    lines, changes, stages = [], [], []
    for number, line in enumerate(source.splitlines(), start=1):
        stripped = line.strip()
        indent = line[: len(line) - len(line.lstrip())]
        new = line
        for pattern, reason in DROP_RULES:
            if pattern.search(stripped):
                new = f"{indent}pass  # dropped by run_tutorial.py"
                changes.append({"line": number, "action": "dropped", "text": stripped, "reason": reason})
                stages.extend(name for stage, name in STAGE_RULES if stage.search(stripped))
                break
        else:  # a kept line: our copy of cell 92 reads the pinned file from MUJOCO_TUTORIAL_HUMANOID
            stages.extend(name for stage, name in STAGE_RULES
                          if name == "humanoid_env" and name not in stages and stage.search(stripped))
        if gl != "egl":
            for old, replacement, reason in NO_EGL_REWRITES:
                if stripped == old:
                    new = f"{indent}{replacement}  # rewritten by run_tutorial.py"
                    changes.append({"line": number, "action": "rewritten", "text": stripped,
                                    "new": replacement, "reason": f"MUJOCO_GL={gl}: {reason}"})
        lines.append(new)
    return "\n".join(lines) + "\n", changes, stages


def split_last_expression(source: str, filename: str):
    """Like Jupyter: the value of a last bare expression is shown, unless the cell ends with ';'."""
    tree = ast.parse(source, filename)
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr) and not source.rstrip().endswith(";"):
        last = compile(ast.Expression(tree.body.pop().value), filename, "eval")
    return compile(tree, filename, "exec"), last


class Tee(io.TextIOBase):
    """Write to the real stream (the Slurm log) and keep a copy for report.json."""

    def __init__(self, stream):
        self.stream, self.copy = stream, io.StringIO()

    def write(self, text):
        self.stream.write(text)
        self.copy.write(text)
        return len(text)

    def flush(self):
        self.stream.flush()


class MediaSink:
    """Stand-ins for mediapy.show_*: they write files into the run directory instead of HTML."""

    def __init__(self, media, directory: Path):
        self.write_image, self.write_video = media.write_image, media.write_video
        self.directory = directory
        self.cell, self.count, self.outputs = -1, 0, []

    def begin(self, cell: int):
        self.cell, self.count, self.outputs = cell, 0, []

    def _path(self, kind: str, suffix: str) -> Path:
        self.count += 1
        return self.directory / f"cell{self.cell:03d}_{kind}{self.count}{suffix}"

    def _record(self, **entry):
        entry["path"] = str(Path(entry["path"]).relative_to(self.directory.parent))
        self.outputs.append(entry)

    def show_image(self, image, *, title=None, **kwargs):
        import numpy as np

        image = np.asarray(image)
        path = self._path("image", ".png")
        self.write_image(path, image)
        self._record(kind="image", path=path, shape=list(image.shape), dtype=str(image.dtype),
                     bytes=path.stat().st_size, title=title)

    def show_images(self, images, titles=None, **kwargs):
        if isinstance(images, Mapping):
            titles, images = list(images.keys()), list(images.values())
        images = list(images)
        for image, title in zip(images, list(titles) if titles is not None else [None] * len(images)):
            self.show_image(image, title=title)

    def show_video(self, images, *, title=None, fps=None, **kwargs):
        import numpy as np
        from PIL import Image

        frames = [np.asarray(frame) for frame in images]
        fps = 60.0 if fps is None else float(fps)  # 60: the mediapy default
        path = self._path("video", ".mp4")
        self.write_video(path, frames, fps=fps)
        strip = path.with_name(path.stem + "_strip.png")
        picks = sorted({int(i) for i in np.linspace(0, len(frames) - 1, 4)})
        tiles = []
        for i in picks:
            tile = Image.fromarray(frames[i])
            tiles.append(tile.resize((round(tile.width * 180 / tile.height), 180)))
        sheet = Image.new("RGB", (sum(t.width for t in tiles) + 4 * (len(tiles) - 1), 180), "white")
        x = 0
        for tile in tiles:
            sheet.paste(tile, (x, 0))
            x += tile.width + 4
        sheet.save(strip)
        self._record(kind="video", path=path, frames=len(frames), fps=fps, seconds=round(len(frames) / fps, 3),
                     shape=list(frames[0].shape), bytes=path.stat().st_size, title=title,
                     strip=str(strip.relative_to(self.directory.parent)), strip_frames=picks)

    def show_videos(self, videos, titles=None, **kwargs):
        if isinstance(videos, Mapping):
            titles, videos = list(videos.keys()), list(videos.values())
        videos = list(videos)
        for video, title in zip(videos, list(titles) if titles is not None else [None] * len(videos)):
            self.show_video(video, title=title, fps=kwargs.get("fps"))


def save_figures(sink: MediaSink):
    """Save and close each open Matplotlib figure, like the inline backend at the end of a cell."""
    plt = sys.modules.get("matplotlib.pyplot")
    if plt is None:
        return
    for number in plt.get_fignums():
        path = sink._path("fig", ".png")
        plt.figure(number).savefig(path, dpi=100, bbox_inches="tight")
        sink._record(kind="figure", path=path, bytes=path.stat().st_size)
    plt.close("all")


def section_titles(cells: list[dict]) -> list[str]:
    """For each cell: the text of the nearest markdown heading at or above it."""
    titles, current = [], ""
    for cell in cells:
        if cell["cell_type"] == "markdown":
            for line in "".join(cell["source"]).splitlines():
                if line.startswith("#"):
                    current = re.sub(r"<[^>]+>", "", line.lstrip("#").strip()).strip() or current
        titles.append(current)
    return titles


def gl_probe(mujoco) -> dict:
    """Which OpenGL implementation renders: vendor and renderer string of one small context."""
    try:
        from OpenGL import GL

        context = mujoco.GLContext(64, 64)
        context.make_current()
        raw = {name: GL.glGetString(getattr(GL, f"GL_{name.upper()}")) for name in ("vendor", "renderer", "version")}
        context.free()
        if any(value is None for value in raw.values()):
            # The pixi environment ships its own libglvnd: PyOpenGL then calls a GL dispatch library in which
            # MuJoCo's context is not current. MuJoCo renders through the system driver; the images are the same.
            return {"error": "glGetString returned NULL (PyOpenGL uses the environment's libglvnd); rendering is unaffected"}
        return {name: value.decode() for name, value in raw.items()}
    except Exception as error:  # noqa: BLE001  (a probe: record any failure)
        return {"error": f"{type(error).__name__}: {error}"}


def write_gallery(report: dict, run_dir: Path):
    meta, lines = report["meta"], []
    lines += [f"# MuJoCo tutorial run `{meta['run_id']}`", ""]
    lines += ["Generated by `fundamentals/mujoco_basics/run_tutorial.py`. Raw data: `report.json`.", ""]
    lines += ["| Item | Value |", "|---|---|"]
    for key in ("host", "slurm_job_id", "mujoco_gl", "gl_renderer", "mujoco", "python", "started", "seconds"):
        lines.append(f"| {key} | `{meta.get(key)}` |")
    summary = report["summary"]
    lines += [f"| code cells | {summary['code_cells']} ({summary['ok']} ok, {summary['error']} error) |", ""]
    lines += ["| Cell | Section | Status | Seconds | Outputs |", "|---:|---|---|---:|---|"]
    for cell in report["cells"]:
        names = ", ".join(Path(o["path"]).name for o in cell["outputs"]) or "-"
        lines.append(f"| {cell['index']} | {cell['section']} | {cell['status']} | {cell['seconds']:.2f} | {names} |")
    for cell in report["cells"]:
        lines += ["", f"## Cell {cell['index']}: {cell['section']}", "",
                  f"Status: **{cell['status']}**, {cell['seconds']:.2f} s.", ""]
        for change in cell["changes"]:
            lines.append(f"- Line {change['line']} {change['action']}: `{change['text']}`. {change['reason']}.")
        for stage in cell["staged"]:
            where = stage.get('path') or f"${stage['env']}"
            lines.append(f"- Staged `{where}` from `{stage['source']}`.")
        if cell["changes"] or cell["staged"]:
            lines.append("")
        text = (cell["stdout"] + (f"Out[{cell['index']}]: {cell['display']}\n" if cell["display"] else "")).rstrip()
        if text:
            shown = text.splitlines()
            lines += ["```text", *shown[:40], *(["..."] if len(shown) > 40 else []), "```", ""]
        if cell["error"]:
            lines += ["```text", cell["error"]["traceback"].rstrip(), "```", ""]
        for output in cell["outputs"]:
            if output["kind"] == "video":
                lines.append(f"Video [`{Path(output['path']).name}`]({output['path']}): {output['frames']} frames, "
                             f"{output['fps']:g} fps, {output['shape'][1]} x {output['shape'][0]} px, "
                             f"{output['bytes'] / 1e6:.2f} MB. Frames {output['strip_frames']}:")
                lines += ["", f"![{Path(output['strip']).name}]({output['strip']})", ""]
            else:
                lines += [f"![{Path(output['path']).name}]({output['path']})", ""]
    (run_dir / "gallery.md").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- the run


def run(args) -> int:
    gl = os.environ.setdefault("MUJOCO_GL", "egl").lower().strip()  # set before `import mujoco`
    gl_source = "environment" if args.gl_from_env else "default of the runner (the notebook sets egl)"
    os.environ.setdefault("MPLBACKEND", "Agg")

    run_id = args.run_id or (f"slurm{os.environ['SLURM_JOB_ID']}_{gl}" if os.environ.get("SLURM_JOB_ID")
                             else time.strftime("%Y%m%d_%H%M%S") + f"_{gl}")
    run_dir = Path(args.out_root) / run_id
    media_dir = run_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib
    import mediapy
    import mujoco
    import numpy as np

    notebook = json.loads(Path(args.notebook).read_text())
    cells = notebook["cells"]
    titles = section_titles(cells)

    if Path(args.ffmpeg).exists():
        mediapy.set_ffmpeg(str(args.ffmpeg))
    sink = MediaSink(mediapy, media_dir)
    for name in ("show_image", "show_images", "show_video", "show_videos"):
        setattr(mediapy, name, getattr(sink, name))

    meta = {
        "run_id": run_id, "run_dir": str(run_dir), "notebook": str(args.notebook),
        "notebook_sha256": sha256(args.notebook), "notebook_sha256_expected": NOTEBOOK_SHA256,
        "upstream": UPSTREAM, "upstream_commit": UPSTREAM_COMMIT,
        "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "mujoco_gl": gl, "mujoco_gl_source": gl_source,
        "python": sys.version.split()[0], "executable": sys.executable, "platform": platform.platform(),
        "mujoco": mujoco.__version__, "mediapy": mediapy.__version__, "numpy": np.__version__,
        "matplotlib": matplotlib.__version__, "matplotlib_backend": matplotlib.get_backend(),
        "ffmpeg": str(args.ffmpeg), "ffmpeg_version": command_output([str(args.ffmpeg), "-version"]).split("\n")[0],
        "gpu": command_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
        "cpu_count": os.cpu_count(), "seed": args.seed, "started": now(),
    }
    probe = gl_probe(mujoco)
    meta["gl"] = probe
    meta["gl_renderer"] = probe.get("renderer", probe.get("error"))
    print(f"[run_tutorial] run {run_id}: MUJOCO_GL={gl} ({gl_source}), GL renderer: {meta['gl_renderer']}")
    print(f"[run_tutorial] output: {run_dir}")

    np.random.seed(args.seed)  # the notebook draws from the global NumPy generator (cells 34, 61, 69, 71, 92)
    report = {"meta": meta, "cells": [], "summary": {}}
    namespace = {"__name__": "__main__", "__builtins__": __builtins__}
    os.chdir(run_dir)
    start = time.perf_counter()

    def finish():
        done = report["cells"]
        report["summary"] = {
            "code_cells": len(done), "ok": sum(c["status"] == "ok" for c in done),
            "error": sum(c["status"] == "error" for c in done),
            "failed_cells": [c["index"] for c in done if c["status"] == "error"],
            "seconds": round(time.perf_counter() - start, 2),
        }
        meta["finished"], meta["seconds"] = now(), report["summary"]["seconds"]
        (run_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")

    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code" or (args.max_cell is not None and index > args.max_cell):
            continue
        source, changes, stages = transform("".join(cell["source"]), gl)
        entry = {"index": index, "section": titles[index], "status": "ok", "seconds": 0.0, "changes": changes,
                 "staged": [], "stdout": "", "stderr": "", "display": None, "outputs": [], "error": None}
        sink.begin(index)
        out, err = Tee(sys.stdout), Tee(sys.stderr)
        print(f"\n[run_tutorial] ---- cell {index} ({titles[index]}) ----", flush=True)
        for change in changes:
            print(f"[run_tutorial] cell {index} line {change['line']} {change['action']}: {change['text']}")
        tic = time.perf_counter()
        try:
            for name in stages:
                if name == "humanoid":
                    checked: list[dict] = []
                    source_path = resolve_humanoid(checked)
                    target = run_dir / HUMANOID_RELPATH
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source_path, target)
                    entry["staged"].append({"path": HUMANOID_RELPATH, "source": str(source_path),
                                            "sha256": HUMANOID_SHA256, "checked": checked})
                if name == "humanoid_env":
                    checked = []
                    source_path = resolve_humanoid(checked)
                    os.environ["MUJOCO_TUTORIAL_HUMANOID"] = str(source_path)
                    entry["staged"].append({"env": "MUJOCO_TUTORIAL_HUMANOID", "source": str(source_path),
                                            "sha256": HUMANOID_SHA256, "checked": checked})
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                body, last = split_last_expression(source, f"<cell {index}>")
                exec(body, namespace)
                if last is not None:
                    value = eval(last, namespace)
                    if value is not None:
                        entry["display"] = repr(value)[:4000]
                        print(f"Out[{index}]: {entry['display']}")
        except BaseException as error:  # noqa: BLE001  (record every failure, then go on)
            if isinstance(error, KeyboardInterrupt):
                raise
            entry["status"] = "error"
            entry["error"] = {"type": type(error).__name__, "message": str(error)[:2000],
                              "traceback": traceback.format_exc()[-6000:]}
            print(f"[run_tutorial] cell {index} ERROR {type(error).__name__}: {error}", flush=True)
        try:
            save_figures(sink)
        except Exception as error:  # noqa: BLE001
            entry["status"] = "error"
            entry["error"] = entry["error"] or {"type": type(error).__name__, "message": str(error),
                                                "traceback": traceback.format_exc()}
        entry["seconds"] = round(time.perf_counter() - tic, 3)
        entry["stdout"], entry["stderr"] = out.copy.getvalue()[-20000:], err.copy.getvalue()[-20000:]
        entry["outputs"] = sink.outputs
        print(f"[run_tutorial] cell {index}: {entry['status']} in {entry['seconds']:.2f} s, "
              f"{len(entry['outputs'])} outputs", flush=True)
        report["cells"].append(entry)
        finish()

    finish()
    write_gallery(report, run_dir)
    summary = report["summary"]
    print(f"\n[run_tutorial] {summary['ok']}/{summary['code_cells']} code cells ok, "
          f"failed: {summary['failed_cells'] or 'none'}, {summary['seconds']:.1f} s")
    print(f"[run_tutorial] report: {run_dir / 'report.json'}\n[run_tutorial] gallery: {run_dir / 'gallery.md'}")
    return 0 if summary["error"] == 0 else 1


def copy_figures(run_dir: Path) -> int:
    """Copy README_FIGURES of one run into figures/. Refuse if they exceed FIGURE_BUDGET."""
    sources = {name: run_dir / "media" / name for name in README_FIGURES}
    missing = [str(p) for p in sources.values() if not p.exists()]
    if missing:
        print(f"[run_tutorial] missing: {missing}", file=sys.stderr)
        return 2
    total = sum(p.stat().st_size for p in sources.values())
    if total > FIGURE_BUDGET:
        print(f"[run_tutorial] {total} bytes exceed the budget of {FIGURE_BUDGET} bytes", file=sys.stderr)
        return 2
    FIGURES.mkdir(exist_ok=True)
    for name, path in sources.items():
        shutil.copyfile(path, FIGURES / README_FIGURES[name])
        print(f"[run_tutorial] {path} -> {FIGURES / README_FIGURES[name]}")
    print(f"[run_tutorial] {len(sources)} figures, {total / 1e6:.2f} MB")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--notebook", type=Path, default=NOTEBOOK)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT, help=f"parent of the run directories ({OUT_ROOT})")
    parser.add_argument("--run-id", default=None, help="default: slurm<job id>_<gl>, or a time stamp")
    parser.add_argument("--ffmpeg", type=Path, default=FFMPEG)
    parser.add_argument("--seed", type=int, default=0, help="seed of the global NumPy generator (default 0)")
    parser.add_argument("--max-cell", type=int, default=None, help="stop after this cell number (debugging)")
    parser.add_argument("--prefetch", action="store_true", help="only fill the download cache, then stop")
    parser.add_argument("--copy-figures", type=Path, metavar="RUN_DIR", help="copy README_FIGURES of RUN_DIR")
    args = parser.parse_args()
    args.gl_from_env = "MUJOCO_GL" in os.environ
    if args.prefetch:
        checked: list[dict] = []
        print(f"[run_tutorial] humanoid: {resolve_humanoid(checked)}")
        for item in checked:
            print(f"[run_tutorial]   {item}")
        return 0
    if args.copy_figures:
        return copy_figures(args.copy_figures)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
