# SPDX-License-Identifier: Apache-2.0
"""TensorBoard event files -> MLflow runs, and Hugging Face commits -> MLflow model versions.

    PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
    $PY -m integrations.mlflow_tracking.track status                        # live runs in the terminal, no server
    $PY -m integrations.mlflow_tracking.track sync [--match TEXT] [--watch 60]
    $PY -m integrations.mlflow_tracking.track sync --root DIR --experiment NAME   # event files in another folder
    $PY -m integrations.mlflow_tracking.track catalog FILE.toml             # published models -> model registry
    $PY -m integrations.mlflow_tracking.track register --run RUN --repo OWNER/NAME [--path seed0] [--data OWNER/DATA]
    $PY -m integrations.mlflow_tracking.track versions [NAME]
    $PY -m integrations.mlflow_tracking.track rerun RUN METRIC [--set NAME=VALUE]   # the same job again, both results side by side

The training code does not change and does not talk to the server. It writes event files to
$TENSORBOARD_ROOT/<lesson>/<run>, and `sync` reads them. The first folder becomes the experiment, the rest the run name.
A second `sync` sends only new points. The weights stay on the Hugging Face Hub: a model version holds the commit and
one SHA-256 over the hashes of the large files.

| Variable | Default |
|---|---|
| `TENSORBOARD_ROOT` | `$IMV_DATA/tensorboard` |
| `MLFLOW_TRACKING_URI` | `http://127.0.0.1:5050` |
| `IMV_MLFLOW` | `$IMV_DATA/mlflow` (database, artifacts, `jobs/<job id>/` with the code stamp of each job) |
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import contextlib
import dataclasses
import hashlib
import json
import math
import multiprocessing
import os
import pathlib
import posixpath
import re
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request

REPO = pathlib.Path(__file__).resolve().parents[2]
DATA = pathlib.Path(os.environ.get("IMV_DATA", pathlib.Path.home() / "imv_data"))
TB_ROOT = pathlib.Path(os.environ.get("TENSORBOARD_ROOT", DATA / "tensorboard"))
HOME = pathlib.Path(os.environ.get("IMV_MLFLOW", DATA / "mlflow"))
SETTINGS = re.compile(r"hparam|config|setting|flag|args", re.I)          # text summaries that hold hyperparameters
TOTAL = ("steps", "max_steps", "total_steps", "updates", "iterations", "num_steps", "train_steps")
MAX_POINTS = 1000      # for each curve; a longer one keeps each 2nd, 4th, 8th ... point. The event file keeps all.
OVERLAP_MS = 2000      # send the last 2 s again: a read can fall into a flush. The store drops points that it has.


# ------------------------------------------------------------------------------------------------ event files

@dataclasses.dataclass
class Events:
    points: list          # (tag, step, time in ms, value)
    params: dict
    start: int            # ms
    end: int


def event_dirs(root: pathlib.Path, match: str = "") -> dict[str, tuple[int, float]]:
    """Each folder with event files below root: relative path -> (bytes, time of the last write)."""
    out = {}
    for folder, _, files in os.walk(root, followlinks=True):
        stats = [os.stat(p) for f in files if "tfevents" in f and os.path.exists(p := os.path.join(folder, f))]   # a link can point to a deleted run
        rel = os.path.relpath(folder, root)
        if stats and match in rel:
            out[rel] = (sum(s.st_size for s in stats), max(s.st_mtime for s in stats))
    return dict(sorted(out.items()))


def parse_settings(text: str) -> dict:
    """Hyperparameters from a text summary: JSON, a Python dict, "key: value" lines, flags or a Markdown table."""
    text = re.sub(r"^```\w*\n|\n?```$", "", text.strip())
    for load in (json.loads, ast.literal_eval):
        try:
            value = load(text)
        except (ValueError, SyntaxError):
            continue
        if isinstance(value, dict):
            return value
    out = {}
    for line in text.splitlines():
        m = (re.match(r"\s*--([\w.\-]+)=(.*)$", line) or re.match(r"\s*\|([^|]+)\|([^|]*)\|\s*$", line)
             or re.match(r"\s*([\w.\-/]+):\s*(.*)$", line))
        if m and not set(m[1].strip()) <= set("-: "):
            out[m[1].strip()] = m[2].strip()
    return out


def flat(d: dict, prefix: str = "") -> dict[str, str]:
    out = {}
    for k, v in d.items():
        key = re.sub(r"[^\w\-. :/]", "_", f"{prefix}{k}")
        out.update(flat(v, key + ".") if isinstance(v, dict) and v else {key: str(v)})
    return out


def metric_name(tag: str) -> str:
    return posixpath.normpath(re.sub(r"[^\w\-. :/]", "_", tag)).strip("/")


def thin(series: list) -> list:
    """Each k-th point and the last one, with k a power of two, so that a growing curve keeps its earlier points."""
    k = 1
    while len(series) > MAX_POINTS * k:
        k *= 2
    return [p for i, p in enumerate(series) if i % k == 0 or i == len(series) - 1]


def read_events(folder: str, since: int = 0) -> Events:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from tensorboard.util import tensor_util

    acc = EventAccumulator(folder, size_guidance={"scalars": 0, "tensors": 0, "images": 1, "histograms": 1, "audio": 1})
    acc.Reload()
    tags, points, params = acc.Tags(), [], {}
    for t in tags["scalars"]:
        points += thin([(metric_name(t), e.step, int(e.wall_time * 1000), e.value) for e in acc.Scalars(t)])
    for t in tags["tensors"]:
        kind = acc.SummaryMetadata(t).plugin_data.plugin_name
        if kind == "scalars":
            points += thin([(metric_name(t), e.step, int(e.wall_time * 1000),
                             float(tensor_util.make_ndarray(e.tensor_proto))) for e in acc.Tensors(t)])
        elif kind == "text" and SETTINGS.search(t.removesuffix("/text_summary")):
            for raw in acc.Tensors(t)[0].tensor_proto.string_val[:1]:
                params |= flat(parse_settings(raw.decode("utf-8", "replace")))
    times = [p[2] for p in points] or [0]
    return Events(sorted((p for p in points if p[2] >= since), key=lambda p: p[2]), params, min(times), max(times))


def total_steps(params: dict) -> int:
    for key in TOTAL:
        value = str(params.get(key, ""))
        if value.isdigit() and int(value) > 0:
            return int(value)
    return 0


# ------------------------------------------------------------------------------------------------ jobs and code versions

def job_id(rel: str) -> str:
    """The Slurm job id in a run name: the last number of five or more digits between underscores."""
    ids = re.findall(r"(?:^|[_/])(\d{5,})(?=[_/]|$)", rel)
    return ids[-1] if ids else ""


def job_states(ids: set[str]) -> dict[str, str]:
    """State of each Slurm job; empty on a machine without Slurm."""
    if not ids:
        return {}
    try:
        out = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(sorted(ids)), "-o", "JobIDRaw,State"],
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    return {j: s.split()[0] for j, _, s in (line.partition("|") for line in out.splitlines()) if s}


def run_status(state: str, last_write: float, done: bool) -> str:
    if state in ("RUNNING", "COMPLETING", "SUSPENDED"):
        return "FINISHED" if done else "RUNNING"
    if state:
        return {"COMPLETED": "FINISHED", "CANCELLED": "KILLED"}.get(state, "FAILED")
    return "RUNNING" if time.time() - last_write < 600 and not done else "FINISHED"


def code_tags(job: str, start_ms: int) -> dict[str, str]:
    """The code version: the stamp that job_stamp.sh wrote at the job start, or the last commit before the start."""
    stamp = HOME / "jobs" / job / "stamp.json"
    if job and stamp.is_file():
        s = json.loads(stamp.read_text())
        return {"mlflow.source.git.commit": s["commit"], "mlflow.source.git.branch": s["branch"],
                "mlflow.source.name": s["script"], "mlflow.source.type": "JOB",
                "code.version": "stamp", "code.changed_files": str(s["changed_files"]), "code.submit": s.get("submit", "")}
    sha = subprocess.run(["git", "-C", str(REPO), "rev-list", "-1", f"--before={start_ms // 1000}", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    return {"code.version": "guess", "code.last_commit_before_start": sha} if sha else {}


# ------------------------------------------------------------------------------------------------ MLflow

def connect():
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
    import mlflow

    uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050")
    if uri.startswith("http"):
        try:
            urllib.request.urlopen(uri + "/health", timeout=10).read()
        except OSError as e:
            sys.exit(f"No MLflow server at {uri} ({e}). Start it: bash integrations/mlflow_tracking/serve.sh")
    mlflow.set_tracking_uri(uri)
    return mlflow.MlflowClient()


def run_row(r) -> dict:
    return {"id": r.info.run_id, "status": r.info.status, "params": dict(r.data.params),
            "bytes": int(r.data.tags.get("events.bytes", 0)), "until": int(r.data.tags.get("events.until_ms", 0))}


def known_runs(client, names: set[str]) -> dict[str, dict]:
    """Runs that an earlier sync made: event folder -> id, tags and parameters."""
    ids = [e.experiment_id for e in client.search_experiments() if e.name in names]
    out, token = {}, None
    while ids:
        page = client.search_runs(ids, "tags.`events.dir` != ''", max_results=1000, page_token=token)
        out |= {r.data.tags["events.dir"]: run_row(r) for r in page}
        token = page.token
        if not token:
            break
    return out


def push(client, experiment: str, rel: str, size: int, wrote: float, ev: Events, state: str, known: dict) -> dict:
    """Write one run. Creates it the first time, then adds new points only."""
    from mlflow.entities import Metric, Param

    old, job = known.get(rel), job_id(rel)
    if old is None:         # another sync may have made the run since this one started
        found = client.search_runs([experiment], f"tags.`events.dir` = '{rel}'", max_results=1)
        old = run_row(found[0]) if found else None
    if old is None:
        tags = {"events.dir": rel} | code_tags(job, ev.start)
        if job:
            tags["slurm.job"] = job
        parent = known.get(posixpath.dirname(rel))
        if parent:
            tags["mlflow.parentRunId"] = parent["id"]
        run = client.create_run(experiment, ev.start, tags, rel.split("/", 1)[-1])
        old = {"id": run.info.run_id, "status": "RUNNING", "params": {}}
        for f in sorted((HOME / "jobs" / job).glob("*")) if job else []:
            client.log_artifact(old["id"], str(f), "code")
    rid = old["id"]
    new = [Param(k, v[:6000]) for k, v in ev.params.items() if k not in old["params"]]
    for i in range(0, len(new), 100):
        client.log_batch(rid, params=new[i:i + 100])
    for i in range(0, len(ev.points), 1000):
        part = ev.points[i:i + 1000]
        client.log_batch(rid, metrics=[Metric(t, v, ms, s) for t, s, ms, v in part])
        if i % 10_000 == 9000:                  # the points are in time order, so a stopped import continues here
            client.set_tag(rid, "events.until_ms", part[-1][2])
    total = total_steps(ev.params)
    status = run_status(state, wrote, bool(total) and max((p[1] for p in ev.points), default=0) >= 0.99 * total)
    # The byte count goes last: a sync that stops early reads this run again.
    for k, v in {"slurm.state": state, "events.until_ms": ev.end, "events.bytes": size}.items():
        if v != "":
            client.set_tag(rid, k, v)
    if status == "RUNNING":
        client.update_run(rid, status="RUNNING")
    else:
        client.set_terminated(rid, status, ev.end)
    return {"id": rid, "status": status, "params": old["params"] | ev.params, "bytes": size, "until": ev.end}


def sync(client, root: pathlib.Path, match: str, experiment: str, workers: int, known: dict | None = None,
         seconds: float = 0) -> dict:
    """One pass. With `seconds`, it stops after this time, so that a long first import does not hold up the live runs."""
    begin = time.time()
    prefix = f"{experiment}/" if experiment else ""
    dirs = {prefix + rel if rel != "." else prefix + "run": (rel, *v) for rel, v in event_dirs(root, match).items()}
    names = {d.split("/")[0] for d in dirs}
    known = known_runs(client, names) if known is None else known
    states = job_states({job_id(d) for d in dirs if d not in known or known[d]["status"] == "RUNNING"} - {""})
    todo = [d for d, (_, size, _) in dirs.items()
            if d not in known or size != known[d]["bytes"] or known[d]["status"] == "RUNNING"]
    # Newest first, and a parent folder before its subfolders.
    top = {d: posixpath.dirname(d) if posixpath.dirname(d) in dirs else d for d in todo}
    todo.sort(key=lambda d: (-dirs[top[d]][2], d))
    ids = {e.name: e.experiment_id for e in client.search_experiments()}
    sent = empty = 0
    # spawn, not fork: the MLflow client has threads. A few folders need no pool.
    many = len(todo) > 16 and workers > 1
    pool = cf.ProcessPoolExecutor(workers, multiprocessing.get_context("spawn")) if many else contextlib.nullcontext()
    left = list(todo)
    with pool:
        while left and not (seconds and time.time() - begin > seconds):
            part = left[:2 * workers]
            folders = [str(root / dirs[d][0]) for d in part]
            since = [max(0, known[d]["until"] - OVERLAP_MS) if d in known else 0 for d in part]
            for d, ev in zip(part, (pool.map if many else map)(read_events, folders, since)):
                left.pop(0)
                if ev.end:
                    name = d.split("/")[0]
                    if name not in ids:
                        ids[name] = client.create_experiment(name)
                    known[d] = push(client, ids[name], d, dirs[d][1], dirs[d][2], ev, states.get(job_id(d), ""), known)
                    sent += len(ev.points)
                else:                   # an event file without a scalar
                    empty += 1
                if seconds and time.time() - begin > seconds:
                    break
    live = sum(known[d]["status"] == "RUNNING" for d in dirs if d in known)
    print(f"[sync] {time.strftime('%H:%M:%S')} {len(dirs)} event folders, {len(todo) - len(left) - empty} runs written, "
          f"{sent} points, {empty} without scalars, {live} live, {len(left)} folders left", flush=True)
    return known


# ------------------------------------------------------------------------------------------------ terminal view

def progress(rel: str, ev: Events) -> dict:
    series: dict[str, list] = {}
    for tag, step, ms, value in ev.points:
        series.setdefault(tag, []).append((step, ms, value))
    tag = max(series, key=lambda t: ("loss" in t, len(series[t])))
    s = sorted(series[tag])
    (a, t0, _), (b, t1, value) = s[max(0, len(s) - 20)], s[-1]
    rate = (b - a) / ((t1 - t0) / 60_000) if t1 > t0 else 0.0
    total = total_steps(ev.params)
    return {"run": rel, "step": b, "total": total, "metric": tag, "value": value, "per_min": rate,
            "eta_min": (total - b) / rate if rate > 0 and total > b else 0.0, "age_min": (time.time() * 1000 - t1) / 60_000}


def status(root: pathlib.Path, match: str, minutes: float) -> list[dict]:
    """The runs with a point in the last minutes, or with a Slurm job that still runs."""
    dirs = event_dirs(root, match)
    recent = {d for d, (_, wrote) in dirs.items() if time.time() - wrote < 86_400}
    states = job_states({job_id(d) for d in recent} - {""})
    live = [d for d in recent if time.time() - dirs[d][1] < minutes * 60 or states.get(job_id(d)) == "RUNNING"]
    rows = [progress(d, ev) for d in sorted(live) if (ev := read_events(str(root / d))).points]
    return [r for r in rows if r["age_min"] < minutes or states.get(job_id(r["run"])) == "RUNNING"]


def print_status(rows: list[dict]) -> None:
    if not rows:
        print("No live run.")
    for r in rows:
        done = f"{r['step']}/{r['total']} ({100 * r['step'] / r['total']:.0f} %)" if r["total"] else str(r["step"])
        eta = f"{int(r['eta_min'] // 60)} h {int(r['eta_min'] % 60):02d} min left" if r["eta_min"] else ""
        print(f"{r['run']}\n    step {done}   {r['metric']} {r['value']:.4g}   {r['per_min']:.1f} steps/min   {eta}"
              f"   last point {r['age_min']:.0f} min ago")


# ------------------------------------------------------------------------------------------------ versions

def hub_files(repo: str, revision: str = "main", kind: str = "models") -> tuple[str, dict[str, str]]:
    """The commit of a Hub repository and the SHA-256 of each large file."""
    req = urllib.request.Request(f"https://huggingface.co/api/{kind}/{repo}/revision/{revision}?blobs=true")
    if os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
    with urllib.request.urlopen(req, timeout=30) as r:
        info = json.load(r)
    return info["sha"], {f["rfilename"]: f["lfs"]["sha256"] for f in info["siblings"] if f.get("lfs")}


def digest(files: dict[str, str]) -> str:
    return hashlib.sha256("".join(f"{h}  {n}\n" for n, h in sorted(files.items())).encode()).hexdigest()


def add_version(client, repo: str, commit: str, files: dict[str, str], *, path: str = "", run_id: str | None = None,
                tags: dict | None = None, text: str = ""):
    """A new model version, or the existing one when the large files are the same."""
    from mlflow.exceptions import MlflowException

    name = repo.split("/")[1]
    files = {n: h for n, h in files.items() if n.startswith(path.rstrip("/") + "/")} if path else files
    if not files:
        raise ValueError(f"{repo} has no large file below '{path or '.'}'")
    try:
        client.create_registered_model(name, tags={"hub.repo": repo}, description=text)
    except MlflowException as e:
        if e.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    sha = digest(files)
    for v in client.search_model_versions(f"name='{name}'"):
        if v.tags.get("hub.files_sha256") == sha and (run_id is None or v.run_id == run_id):
            return v, False
    v = client.create_model_version(name, f"hf://{repo}@{commit}" + (f"/{path}" if path else ""), run_id,
                                    await_creation_for=0,
                                    tags={"hub.commit": commit, "hub.files_sha256": sha, "hub.files": str(len(files)),
                                          "hub.path": path} | (tags or {}), description=text)
    return v, True


def catalog(client, file: pathlib.Path) -> int:
    """One registry entry for each [[model]] of the file. The alias `published` marks the commit of today."""
    models = tomllib.loads(file.read_text())["model"]

    def fetch(m):
        try:
            return m, *hub_files(m["repo"])
        except (urllib.error.URLError, KeyError) as e:
            return m, "", {"error": str(e)}

    failed = 0
    with cf.ThreadPoolExecutor(8) as pool:
        for m, commit, files in pool.map(fetch, models):
            if not commit or not files:
                failed += 1
                print(f"skipped  {m['repo']}: {files.get('error', 'no large file')}")
                continue
            tags = {"license": m.get("license", ""), "code": m.get("code", ""), "data": ", ".join(m.get("uses", []))}
            v, new = add_version(client, m["repo"], commit, files, tags=tags, text=f"{m['title']}. {m['text']}")
            client.set_registered_model_alias(v.name, "published", v.version)
            print(f"{'new' if new else 'same':8} {v.name} version {v.version} @ {v.tags.get('hub.commit', commit)[:12]}")
    return failed


def register(client, run: str, repo: str, revision: str, path: str, data: list[str], alias: str, best: str = ""):
    from mlflow.data.huggingface_dataset_source import HuggingFaceDatasetSource
    from mlflow.data.meta_dataset import MetaDataset
    from mlflow.entities import DatasetInput, InputTag

    row = known_runs(client, {run.split("/")[0]}).get(run)
    if row is None:
        sys.exit(f"No run '{run}' in MLflow. Run `sync --match {run.split('/')[-1]}` first.")
    tags = {}
    for d in data:
        commit, files = hub_files(d, kind="datasets")
        source = MetaDataset(HuggingFaceDatasetSource(path=d, revision=commit), name=d.split("/")[1], digest=commit[:12])
        client.log_inputs(row["id"], [DatasetInput(source._to_mlflow_entity(), [InputTag("mlflow.data.context", "training")])])
        tags[f"data.{d.split('/')[1]}"] = commit
    commit, files = hub_files(repo, revision)
    v, new = add_version(client, repo, commit, files, path=path, run_id=row["id"], tags=tags)
    if alias:
        client.set_registered_model_alias(v.name, alias, v.version)
    if best:        # the alias `best` moves only to a version whose run has a higher value of this metric
        score = lambda version: client.get_run(client.get_model_version(v.name, version).run_id).data.metrics.get(best, -math.inf)
        holder = client.get_registered_model(v.name).aliases.get("best")
        if holder is None or score(v.version) > score(holder):
            client.set_registered_model_alias(v.name, "best", v.version)
    print(f"{'new' if new else 'same'}: {v.name} version {v.version} -> {v.source}, run {run}")
    return v


def with_settings(line: str, settings: list[str]) -> str:
    """The submit line of a job with other values in its --export list: STEPS=7000 becomes STEPS=15000."""
    for setting in settings:
        line, n = re.subn(rf"(?<=[,=]){re.escape(setting.split('=')[0])}=[^, ]*", lambda _: setting, line)
        if not n:
            line, n = re.subn(r"--export=(\S+)", lambda m: f"--export={m[1]},{setting}", line, count=1)
        if not n:
            line = line.replace("sbatch ", f"sbatch --export=ALL,{setting} ", 1)
    return line


def rerun(client, run: str, metric: str, settings: list[str]) -> None:
    """Submit the recorded job of a run again, wait for it, and print the metric of each old and new run."""
    row = known_runs(client, {run.split("/")[0]}).get(run) or sys.exit(f"No run '{run}' in MLflow.")
    then = client.get_run(row["id"]).data.tags
    line = then.get("code.submit") or sys.exit("This run has no submit line: only batch jobs since 2026-12-28 record one.")
    now = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"code then: {then['mlflow.source.git.commit'][:12]} and {then['code.changed_files']} changed files | code now: {now[:12]}")
    words = with_settings(line, settings).split()      # Slurm stores the words of the command with spaces between them
    words[1:1] = ["--parsable", "--wait"]
    print(" ".join(words))
    job = subprocess.run(words, cwd=REPO, capture_output=True, text=True).stdout.split(";")[0].strip()
    sync(client, TB_ROOT, job, "", 8)
    experiment = client.get_experiment_by_name(run.split("/")[0]).experiment_id
    value = {j: {r.info.run_name.replace(j, "JOB"): r.data.metrics.get(metric)
                 for r in client.search_runs([experiment], f"tags.`slurm.job` = '{j}'")} for j in (then["slurm.job"], job)}
    old, new = value[then["slurm.job"]], value[job]
    print(f"{'run':40}{'job ' + then['slurm.job']:>14}{'job ' + job:>14}{'difference':>12}   ({metric})")
    for name in sorted(old.keys() | new.keys()):
        a, b = old.get(name), new.get(name)
        print(f"{name:40}{a if a is None else round(a, 4)!s:>14}{b if b is None else round(b, 4)!s:>14}"
              f"{'' if None in (a, b) else format(b - a, '+.4f'):>12}")


def versions(client, name: str) -> None:
    for m in client.search_registered_models(f"name='{name}'" if name else None, max_results=1000):
        alias = {str(v): a for a, v in m.aliases.items()}
        for v in sorted(client.search_model_versions(f"name='{m.name}'"), key=lambda v: int(v.version)):
            repo, path = m.tags.get("hub.repo", ""), v.tags.get("hub.path", "")
            run = client.get_run(v.run_id).data.tags.get("events.dir", v.run_id) if v.run_id else ""
            print(" ".join(filter(None, (m.name, f"v{v.version}", alias.get(str(v.version)), run and f"run {run}"))))
            if repo:
                print(f"    hf download {repo} --revision {v.tags['hub.commit']}" + (f" --include '{path}/*'" if path else ""))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status", help="live runs in the terminal")
    s.add_argument("--minutes", type=float, default=30, help="a run is live if its last point is younger")
    y = sub.add_parser("sync", help="event files to MLflow runs")
    y.add_argument("--experiment", default="", help="experiment name for --root")
    y.add_argument("--watch", type=float, default=0, metavar="SECONDS", help="repeat until Ctrl+C")
    y.add_argument("--workers", type=int, default=8)
    for q in (s, y):
        q.add_argument("--root", type=pathlib.Path, default=TB_ROOT)
        q.add_argument("--match", default="", help="only folders whose path contains this text")
    c = sub.add_parser("catalog", help="published models to the registry")
    c.add_argument("file", type=pathlib.Path, help="TOML file with one [[model]] block (repo, title, text) for each model")
    r = sub.add_parser("register", help="link a run with a Hub commit")
    r.add_argument("--run", required=True, help="event folder, for example real2sim2real/NAME")
    r.add_argument("--repo", required=True)
    r.add_argument("--revision", default="main")
    r.add_argument("--path", default="", help="folder in the Hub repository, for one seed")
    r.add_argument("--data", action="append", default=[], help="Hub dataset of this run; repeat for more")
    r.add_argument("--alias", default="")
    r.add_argument("--best", default="", metavar="METRIC", help="move the alias `best` here if this metric of the run is higher")
    v = sub.add_parser("versions", help="versions with their download command")
    v.add_argument("name", nargs="?", default="")
    e = sub.add_parser("rerun", help="submit the job of a run again and compare")
    e.add_argument("run", help="event folder, for example real2sim2real/NAME")
    e.add_argument("metric", help="for example test/psnr_mean")
    e.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="another value in the --export list")
    a = p.parse_args()

    if a.cmd == "status":
        print_status(status(a.root, a.match, a.minutes))
        return 0
    if a.cmd == "sync" and a.root != TB_ROOT and not a.experiment:
        p.error("--root needs --experiment NAME")
    client = connect()
    if a.cmd == "sync":
        known = sync(client, a.root, a.match, a.experiment, a.workers, None, a.watch)
        while a.watch:
            time.sleep(a.watch)
            known = sync(client, a.root, a.match, a.experiment, a.workers, known, a.watch)
    elif a.cmd == "catalog":
        return 1 if catalog(client, a.file) else 0
    elif a.cmd == "register":
        register(client, a.run, a.repo, a.revision, a.path, a.data, a.alias, a.best)
    elif a.cmd == "rerun":
        rerun(client, a.run, a.metric, a.set)
    else:
        versions(client, a.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
