"""Tests of the public notebooks in reinforcement_learning/kaggle/.

Run from the repository root:  python -m pytest -q reinforcement_learning/kaggle/tests

What the tests prove:
- each notebook is the output of build_notebooks.py, without a stored output;
- each `%%writefile` cell holds one file of the repository, unchanged;
- no carried file is third-party material without a license (the list of NOTICE, the copies of the
  PoRA notebooks, sim/, PDF files, the Colab copy);
- the lines of course_fills.json turn each course file into the same program as the repository file;
- the reference record of the PPO runs has the form that the comparison reads.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

KAGGLE = Path(__file__).resolve().parents[1]
RL = KAGGLE.parent
REPO = RL.parent
PREFIX = "lesson_src/"


def load(name):
    spec = importlib.util.spec_from_file_location(f"rl_kaggle_{name}", KAGGLE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


builder = load("build_notebooks")
course_fill = load("course_fill")
compare = load("compare_results")
NAMES = sorted(builder.NOTEBOOKS)


def cells_of(name):
    return json.loads((KAGGLE / f"{name}.ipynb").read_text(encoding="utf-8"))["cells"]


def carried(name):
    """{repository path: cell body} of the `%%writefile` cells of one notebook."""
    out = {}
    for cell in cells_of(name):
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith("%%writefile "):
            first, _, body = source.partition("\n")
            path = first.split(None, 1)[1].strip()
            assert path.startswith(PREFIX), path
            out[path[len(PREFIX):]] = body
    return out


def course_list():
    notice = (REPO / "NOTICE").read_text(encoding="utf-8")
    marker = "Course base files (item 1):"
    return {line.strip().lstrip("- ").strip() for line in notice[notice.index(marker):].splitlines()[1:] if line.strip()}


@pytest.mark.parametrize("name", NAMES)
def test_the_notebook_is_the_output_of_the_builder(name):
    assert (KAGGLE / f"{name}.ipynb").read_text(encoding="utf-8") == builder.build(name)


@pytest.mark.parametrize("name", NAMES)
def test_the_notebook_has_no_stored_output(name):
    for cell in cells_of(name):
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None


@pytest.mark.parametrize("name", NAMES)
def test_each_carried_file_is_the_repository_file(name):
    files = carried(name)
    assert sorted(files) == sorted(builder.NOTEBOOKS[name]["files"])
    for path, body in files.items():
        assert body == (REPO / path).read_text(encoding="utf-8").rstrip("\n"), path
    for path in builder.NOTEBOOKS[name]["empty"]:
        assert (REPO / path).read_text(encoding="utf-8") == "", path


@pytest.mark.parametrize("name", NAMES)
def test_no_carried_file_is_material_without_a_license(name):
    course = course_list()
    assert len(course) == 152
    tracked = set(subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True).stdout.split())
    for path in list(builder.NOTEBOOKS[name]["files"]) + list(builder.NOTEBOOKS[name]["empty"]):
        assert path not in course, f"{path} is a course base file"
        assert not path.startswith(("pora_work/", "pora_solutions/", "sim/", "third_party/")), path
        assert not path.endswith((".pdf", ".ipynb")), path
        if tracked:  # a file of this folder is new before its first commit
            assert path in tracked or path.startswith("reinforcement_learning/kaggle/"), f"{path} is not in git"


@pytest.mark.parametrize("name", NAMES)
def test_the_text_cells_state_the_license(name):
    text = builder.markdown(name)
    assert "| License of the code | Apache-2.0 |" in text
    assert "github.com/" not in text  # the text names no web address of a repository


@pytest.mark.parametrize("name", NAMES)
def test_the_kernel_metadata_is_public_and_asks_for_no_accelerator(name):
    meta = builder.kernel_metadata(name, "KAGGLE_USER")
    assert meta["id"] == f"KAGGLE_USER/{builder.NOTEBOOKS[name]['slug']}"
    assert meta["is_private"] == "false" and meta["enable_gpu"] == "false" and meta["enable_tpu"] == "false"
    assert meta["title"].lower().replace(" ", "-") == builder.NOTEBOOKS[name]["slug"]


# ------------------------------------------------------------------ the fill table


def course_text(path):
    """One file of the course repository at the fixed commit: from git when the branch is there, else from the web."""
    spec = course_fill.load_fills()
    shown = subprocess.run(["git", "show", f"{spec['commit']}:{spec['folder']}/{path}"],
                           cwd=REPO, capture_output=True)
    if shown.returncode == 0:
        return shown.stdout.decode("utf-8")
    url = f"https://raw.githubusercontent.com/{spec['repository']}/{spec['commit']}/{spec['folder']}/{path}"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            return response.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError) as error:
        pytest.skip(f"the course file is not reachable: {error}")


@pytest.mark.parametrize("path", course_fill.FILLED_FILES)
def test_the_fill_table_gives_the_program_of_the_repository(path):
    entry = course_fill.load_fills()["files"][path]
    upstream = course_text(path)
    assert course_fill.sha256_text(upstream) == entry["upstream_sha256"]
    filled = course_fill.apply_fills(upstream, entry["fills"])
    assert course_fill.sha256_text(filled) == entry["filled_sha256"]
    assert course_fill.same_program(filled, (RL / path).read_text(encoding="utf-8"))
    assert entry["fills"] == course_fill.derive_fills(upstream, (RL / path).read_text(encoding="utf-8"))


def test_the_fill_table_holds_no_comment_line_of_the_course():
    for entry in course_fill.load_fills()["files"].values():
        for _, _, lines in entry["fills"]:
            assert not any(line.strip().startswith("#") for line in lines)


def test_apply_fills_replaces_inserts_and_removes():
    text = "a\nb\nc\nd"
    assert course_fill.apply_fills(text, [[2, 3, ["X"]]]) == "a\nX\nd"
    assert course_fill.apply_fills(text, [[2, 1, ["X", "Y"]]]) == "a\nX\nY\nb\nc\nd"
    assert course_fill.apply_fills(text, [[4, 4, []], [1, 1, ["A"]]]) == "A\nb\nc"


def test_derive_fills_drops_a_change_of_the_layout_only():
    upstream = "def f(x):\n    y = ...\n    z = 1\n    return g(x,\n             y)\n"
    ours = "def f(x):\n    y = x + 1\n    z = 1\n    return g(x, y)\n"
    fills = course_fill.derive_fills(upstream, ours)
    assert fills == [[2, 2, ["    y = x + 1"]]]
    assert course_fill.same_program(course_fill.apply_fills(upstream, fills), ours)


def test_build_lab_stops_on_a_changed_course_file(tmp_path):
    course = tmp_path / "course"
    for path in course_fill.FILLED_FILES:
        (course / path).parent.mkdir(parents=True, exist_ok=True)
        (course / path).write_text("changed = True\n")
    with pytest.raises(RuntimeError, match="not the file of the fixed commit"):
        course_fill.build_lab(tmp_path / "lab", course=course)


# ------------------------------------------------------------------ the comparison


def test_compare_numbers_counts_equal_numbers_and_leaves_run_times_out():
    new = {"a": 1.0, "rows": [{"x": 2.0, "seconds": 9.0}, {"x": 3.5}], "name": "n"}
    ref = {"a": 1.0, "rows": [{"x": 2.0, "seconds": 1.0}, {"x": 3.0}], "name": "m"}
    out = compare.compare_numbers(new, ref)
    assert out["numbers_compared"] == 3 and out["numbers_equal"] == 2
    assert out["largest_abs_difference"] == 0.5 and out["largest_difference_at"] == "/rows[1]/x"
    assert out["largest_relative_difference"] == pytest.approx(0.5 / 3.5) and out["numbers_within_1e-6_relative"] == 2


def test_compare_run_counts_the_equal_rows_from_the_start():
    data = {"Epoch": ["1", "2", "3"], "AverageEpRet": ["1.5", "2.5", "3.5"]}
    ref = {"rows": 3, "head": {"AverageEpRet": ["1.5", "2.5", "3.5"]},
           "sha256": {"AverageEpRet": compare.column_hash(["1.5", "2.5", "3.5"])}}
    assert compare.compare_run(data, ref)["all_rows_equal"] is True
    data["AverageEpRet"][1] = "2.6"
    out = compare.compare_run(data, ref)
    assert out["equal_rows_from_start"] == 1 and out["all_rows_equal"] is False
    assert out["largest_abs_difference_in_compared_rows"] == pytest.approx(0.1)


def test_window_stats_is_the_population_statistic_of_the_plot_script():
    runs = {"e_s0": {"R": ["1", "3"]}, "e_s10": {"R": ["5", "7"]}, "other_s0": {"R": ["100", "100"]}}
    out = compare.window_stats(runs, "e", "R", 1, 2)
    assert out == {"n_seeds": 2, "mean": 4.0, "std": 2.0}


def test_the_reference_record_has_the_48_runs_of_the_repository():
    reference = json.loads((KAGGLE / "reference" / "ppo_so100_runs.json").read_text())
    assert len(reference["runs"]) == 48 and reference["head"] == 20
    lengths = sorted({run["rows"] for run in reference["runs"].values()})
    assert lengths == [400, 489, 1000]
    for run in reference["runs"].values():
        assert all(len(values) == 20 for values in run["head"].values())
    logs = RL / "logs" / "experiments"
    if logs.is_dir():  # the run folders are not in git: compare when they are there
        assert compare.make_reference(logs) == reference


def test_the_tables_of_the_repository_come_from_the_reference_runs():
    """The summary file of the 2 million step sweep holds the means of the rows 991 to 1000."""
    logs = RL / "logs" / "experiments"
    if not logs.is_dir():
        pytest.skip("the run folders are not in git")
    runs = compare.collect_runs(logs)
    table = compare.read_summary_csv(RL / "experiments" / "figures" / "ppo_so100_clip_2m_summary.csv")
    for clip in ("0-1", "0-2", "0-3"):
        name = f"ppo_so100_clip_2m_cli{clip}"
        stats = compare.window_stats(runs, name, "AverageEpRet", 991, 1000)
        assert stats["mean"] == pytest.approx(table[f"AverageEpRet|{name}"]["final_mean"], rel=1e-12)
        assert stats["std"] == pytest.approx(table[f"AverageEpRet|{name}"]["final_std"], rel=1e-9)


# ------------------------------------------------------------------ the model folder


def synthetic_checkpoint(path, seed=0):
    """A checkpoint with the layout of the training: actor, critic, optimizer."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(seed)
    sizes = (19, 256, 128, 128, 6)
    actor = {"log_std": torch.zeros(6)}
    for index in range(4):
        actor[f"mu_net.{2 * index}.weight"] = 0.1 * torch.randn(sizes[index + 1], sizes[index])
        actor[f"mu_net.{2 * index}.bias"] = 0.1 * torch.randn(sizes[index + 1])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"actor": actor, "critic": {}, "optimizer": {}}, path)
    return actor


def test_the_loader_of_the_model_card_is_the_loader_of_the_staging_script(tmp_path, monkeypatch):
    """The code block of the model card runs, and it gives the actions of stage_model.load_actor."""
    torch = pytest.importorskip("torch")
    stage_model = load("stage_model")
    card = (KAGGLE / "model_card.md").read_text(encoding="utf-8")
    block = card.split("```python\n", 1)[1].split("```", 1)[0]
    actor = synthetic_checkpoint(tmp_path / "clip_0.2" / "seed_10" / "model.pt")
    monkeypatch.chdir(tmp_path)
    scope = {}
    exec(compile(block, "model_card.md", "exec"), scope)  # noqa: S102 - our own documentation
    observations = torch.randn(50, 19)
    net = stage_model.load_actor(tmp_path / "clip_0.2" / "seed_10" / "model.pt")
    with torch.no_grad():
        expected = torch.clamp(net(observations), -1.0, 1.0)
        hidden = observations
        for index in range(4):  # the same network written out by hand
            hidden = hidden @ actor[f"mu_net.{2 * index}.weight"].T + actor[f"mu_net.{2 * index}.bias"]
            if index < 3:
                hidden = torch.relu(hidden)
    assert torch.equal(scope["act"](observations), expected)
    assert torch.allclose(expected, torch.clamp(hidden, -1.0, 1.0), atol=1e-6)


def test_stage_model_finds_the_nine_runs_of_the_sweep(tmp_path):
    stage_model = load("stage_model")
    for clip in (1, 2, 3):
        for seed in (0, 10, 20):
            run = tmp_path / f"2026-11-28_ppo_so100_clip_2m_cli0-{clip}" / \
                f"2026-11-28_15-42-54-ppo_so100_clip_2m_cli0-{clip}_s{seed}"
            (run / "pyt_save").mkdir(parents=True)
            (run / "pyt_save" / "model.pt").write_bytes(b"")
            (run / "progress.txt").write_text("Epoch\n")
    other = tmp_path / "2026-11-28_ppo_so100_clip_fixedlr_cli0-1" / "2026-11-28_15-42-54-ppo_so100_clip_fixedlr_cli0-1_s0"
    (other / "pyt_save").mkdir(parents=True)
    (other / "pyt_save" / "model.pt").write_bytes(b"")
    (other / "progress.txt").write_text("Epoch\n")
    runs = stage_model.find_runs(tmp_path)
    assert sorted(runs) == [(f"0.{clip}", seed) for clip in (1, 2, 3) for seed in (0, 10, 20)]


def test_the_model_card_names_no_address_of_this_project_and_states_the_license():
    card = (KAGGLE / "model_card.md").read_text(encoding="utf-8")
    assert card.startswith("---\nlicense: apache-2.0\n")
    assert "github.com/" not in card and "http" not in card
