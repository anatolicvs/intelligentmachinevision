"""Tests of evidence.json, EVIDENCE.md and results/: the values match their sources, and nothing confidential is in them."""

from __future__ import annotations

import getpass
import json
import pathlib
import re
import socket
import statistics
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
DATA = json.loads((HERE / "evidence.json").read_text(encoding="utf-8"))
ROWS = [(g["id"], r) for g in DATA["groups"] for r in g["rows"]]
PUBLIC = [HERE / "evidence.json", HERE / "EVIDENCE.md", *sorted((HERE / "results").glob("*.json"))]


def read(ref):
    """Read one source value. This walk does not use the code of collect.py."""
    file, path = ref
    node = json.loads((ROOT / file).read_text(encoding="utf-8"))
    parts = path.split("/") if "/" in path else re.sub(r"\[(\d+)\]", r".\1", path).split(".")
    for part in parts:
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


@pytest.mark.parametrize("group,row", ROWS, ids=[f"{g}-{i}" for i, (g, _) in enumerate(ROWS)])
def test_each_value_equals_its_source(group, row):
    values = [read(ref) for ref in row["from"]]
    if row["combine"] == "value":
        assert len(values) == 1 and row["value"] == values[0]
    elif row["combine"] == "mean":
        assert row["value"] == pytest.approx(sum(values) / len(values), rel=1e-12)
    else:
        assert row["combine"] == "median" and row["value"] == statistics.median(values)
    if row["combine"] != "value":
        assert row["n"] == len(values)
    assert row["value"] > 0
    assert row["text"]


def test_schema_and_paths():
    ids = [g["id"] for g in DATA["groups"]]
    assert len(ids) == len(set(ids))
    for g in DATA["groups"]:
        assert g["kind"] in {"gpu_scale", "serving_latency", "throughput", "recovery", "deployment"}
        assert g["better"] in {"lower", "higher"} and len(g["rows"]) >= 2
        assert all(g[k].strip() for k in ("title", "question", "intuition", "conditions", "unit"))
        assert set(g["sources"]) == {f for r in g["rows"] for f, _ in r["from"]} <= set(DATA["generated_from"])
        assert (ROOT / g["lesson"]).is_dir()
        assert g["chapters"] and all((ROOT / c).is_file() for c in g["chapters"])


def test_files_are_up_to_date():
    p = subprocess.run([sys.executable, str(HERE / "collect.py"), "--check"], capture_output=True, text=True, check=False)
    assert p.returncode == 0, p.stdout + p.stderr


@pytest.mark.parametrize("path", PUBLIC, ids=lambda p: p.name)
def test_no_confidential_text(path):
    # The size of one benchmark call can have eight digits, like a job number.
    text = re.sub(r'"work_per_call": \d+', "", path.read_text(encoding="utf-8"))
    words = {getpass.getuser(), socket.gethostname().split(".")[0]}
    assert not [w for w in words if len(w) > 3 and w.lower() in text.lower()]
    for pattern in (r"\b\d{8}\b", r"(?i)slurm[_ ]?job", r"(?i)partition", r"(?i)\bnode-\w+", r"(?i)hostname",
                    r"(?<![\w.)\]])/(home|data|gpfs|scratch|tmp|beegfs|asap3)\b", r"[\w.+-]+@[\w-]+\.\w+", r"(?i)\b(max|hpc)[a-z]*(gpu|cpu|wn)\w*"):
        assert not re.search(pattern, text), pattern


def test_repository_leak_rules():
    """The rules of the public export (tools/public_export.py) find nothing in this folder and in the job script."""
    sys.path.insert(0, str(ROOT))
    export = pytest.importorskip("tools.public_export")
    rules = export.load_rules()
    for path in (*PUBLIC, HERE / "collect.py", HERE / "bench_perception.py", pathlib.Path(__file__), ROOT / "slurms/perception_bench.sh"):
        assert not export.scan(path.relative_to(ROOT).as_posix(), path.read_bytes(), rules)


def test_no_unfilled_placeholder():
    def texts(node):
        if isinstance(node, dict):
            node = list(node.values())
        if isinstance(node, list):
            return [t for child in node for t in texts(child)]
        return [node] if isinstance(node, str) else []
    assert not [t for t in texts(DATA) if "{" in t or "}" in t]
    assert not re.search(r"[{}]", PUBLIC[1].read_text(encoding="utf-8"))


def test_text_style():
    for path in PUBLIC[:2]:
        assert "\u2014" not in path.read_text(encoding="utf-8")


def test_perception_results_share_code_and_software():
    data = [json.loads(p.read_text(encoding="utf-8")) for p in PUBLIC[2:]]
    if not data:
        pytest.skip("no perception results")
    assert len({(d["torch"], d["numpy"], d["seed"], d["dtype"]) for d in data}) == 1
    assert len({json.dumps({k: v["work_per_call"] for k, v in d["kernels"].items()}) for d in data}) == 1
    assert all(e <= 2e-3 for d in data for e in d["max_abs_difference_to_numpy"].values())
