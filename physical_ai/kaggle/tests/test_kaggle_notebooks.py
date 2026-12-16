"""Tests of the Kaggle notebooks of physical_ai/ (ours).

Run from the repository root:
    pixi run --frozen -e pora python -m pytest -q physical_ai/kaggle/tests

The notebooks become public. So the tests check four gates: each notebook is a current build, its plumbing is hidden and
its checks come last, each carried file is our own tracked file, and no notebook holds an output, a private path or a
token.
"""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from physical_ai import course  # noqa: E402
from physical_ai.kaggle import build_notebooks as bn  # noqa: E402
from physical_ai.kaggle import harness  # noqa: E402

SLUGS = list(bn.NOTEBOOKS)
FORBIDDEN_PREFIXES = ("pora_work/", "pora_solutions/", "sim/", "third_party/")
FORBIDDEN_WORDS = ("rp1_description",)


def notebook(slug: str) -> dict:
    return json.loads(bn.notebook_path(slug).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------- current builds


@pytest.mark.parametrize("slug", SLUGS)
def test_notebook_is_a_current_build(slug):
    """The notebook file is equal to a new build: run `python -m physical_ai.kaggle.build_notebooks`."""
    assert bn.notebook_path(slug).read_text(encoding="utf-8") == bn.text_of(bn.build(slug))


@pytest.mark.parametrize("slug", SLUGS)
def test_each_carried_file_is_equal_to_the_repository_file(slug):
    """Each entry of the hidden FILES cell holds one repository file, byte for byte, and no file is missing."""
    assert bn.stale_files(slug) == []


@pytest.mark.parametrize("slug", SLUGS)
def test_the_plumbing_is_hidden_and_the_checks_are_an_appendix(slug):
    """The files and the environments come from hidden cells; the story runs in %%sim cells; the checks come last."""
    cells = notebook(slug)["cells"]
    sources = ["".join(c["source"]) for c in cells]
    hidden = [i for i, c in enumerate(cells) if c["metadata"].get("_kg_hide-input")]
    files = next(i for i, text in enumerate(sources) if "\nFILES = {" in text)
    setup = next(i for i, text in enumerate(sources) if "harness.register_sim(SIM)" in text)
    assert files in hidden and setup in hidden and cells[files]["metadata"].get("_kg_hide-output")
    appendix = next(i for i, text in enumerate(sources) if text.startswith("## Appendix: checks"))
    story = [i for i, text in enumerate(sources) if text.startswith("%%sim ")]
    assert len(story) >= 5 and setup < min(story) and max(story) < appendix
    names = {f"%%sim {bn.SIM_NAMES[e]}" for e in bn.envs_of(slug)}
    assert {sources[i].split("\n", 1)[0] for i in story} <= names
    assert not any(text.startswith("%%writefile") for text in sources)
    runs = [i for i, text in enumerate(sources) if "harness.run_lesson(" in text]
    assert len(runs) == len(bn.NOTEBOOKS[slug]["lessons"]) and min(runs) > appendix


# A bold lead-in label: "**Do.**", "**Decision:**", or a list item that opens with a bold phrase ending in . or :
LABELS = re.compile(r"(?m)^\s*(?:[-*]|\d+\.)?\s*\*\*[^*\n]+[.:]\*\*|\*\*(Do|Observe|Teach back|Gap check|Analogy)\b"
                    r"|Plain words|Teach back|Gap check")


@pytest.mark.parametrize("slug", SLUGS)
def test_the_text_has_no_labels_no_em_dash_and_no_private_folder(slug):
    """The owner's rules for public notebooks: no bold lead-in labels, no em dash, no folder that starts with "_"."""
    for cell in notebook(slug)["cells"]:
        text = "".join(cell["source"])
        assert "\u2014" not in text, cell["id"]
        assert re.search(r"third_party/_(web|digests)|_digests/", text) is None, cell["id"]   # also in carried files
        if cell["cell_type"] == "markdown":
            assert LABELS.search(text) is None, (cell["id"], LABELS.search(text).group(0))
            assert re.search(r"(?<![\w/.-])_[a-z]\w*/", text) is None, cell["id"]


def test_each_lesson_with_a_number_has_a_notebook_or_a_reason():
    """Lessons 00 and 12 have a row in the README table; each other numbered lesson is in one notebook."""
    in_notebooks = [name for spec in bn.NOTEBOOKS.values() for name in spec["lessons"]]
    assert len(in_notebooks) == len(set(in_notebooks))
    numbered = {p.name for p in course.lessons()}
    assert numbered - set(in_notebooks) == {"lesson00_setup", "lesson12_sim_time_ros2"}
    readme = (bn.HERE / "README.md").read_text(encoding="utf-8")
    for name in sorted(numbered):
        assert f"| {name[6:8]} |" in readme, name


# ------------------------------------------------------------------------------------------- license gate


def test_each_carried_file_is_our_own_tracked_file():
    """No course base file of NOTICE, no copy from pora_work/, pora_solutions/, sim/ or third_party/, no PDF."""
    rows = bn.file_table()
    assert len(rows) > 80
    for row in rows:
        assert row["tracked"] or row["file"].startswith("physical_ai/kaggle/"), row["file"]   # new files of this folder
        assert not row["course_list"], row["file"]
        assert not row["file"].startswith(FORBIDDEN_PREFIXES), row["file"]
        assert row["file"].endswith((".py", ".toml", ".txt", ".json")), row["file"]
    assert "Course base files (item 1):" in (REPO / "NOTICE").read_text(encoding="utf-8")


@pytest.mark.parametrize("slug", SLUGS)
def test_notebook_states_the_license_and_each_asset(slug):
    last = "".join(notebook(slug)["cells"][-1]["source"])
    assert last.startswith("## Credits, license and limits") and "| License of the code | Apache-2.0 |" in last
    text = "\n".join("".join(c["source"]) for c in notebook(slug)["cells"] if c["cell_type"] == "markdown")
    for name in bn.NOTEBOOKS[slug]["assets"]:
        asset = bn.ASSETS[name]
        assert asset["license"] in ("Apache-2.0", "MIT", "BSD-3-Clause")
        assert asset["commit"][:7] in text and asset["holder"] in text
        assert re.fullmatch(r"[0-9a-f]{40}", asset["commit"])
    for word in FORBIDDEN_WORDS:
        assert word not in json.dumps(notebook(slug))


def test_lesson_13_downloads_only_datasets_with_an_open_license():
    """The fetch code of the notebook takes the entries with an open license; two entries have no license tag."""
    fetch = course.sibling("13", "fetch")
    chosen = [name for name, spec in fetch.DATASETS.items() if spec[3]]
    assert "spec[3]" in bn.FETCH_13 and "fetch.main" not in bn.FETCH_13
    assert all(fetch.DATASETS[name][2] in ("mit", "apache-2.0") for name in chosen)
    assert sorted(set(fetch.DATASETS) - set(chosen)) == ["rack_left", "sim_and_real"]


def test_each_requirement_has_a_pinned_version():
    for env, spec in bn.ENVS.items():
        lines = (bn.HERE / "requirements" / f"{env}.txt").read_text(encoding="utf-8").split()
        assert len(lines) > 20
        assert all(re.fullmatch(r"[A-Za-z0-9_.\-]+==[A-Za-z0-9_.+!\-]+", line) for line in lines), env
        assert re.fullmatch(r"3\.\d+", spec["python"])


# ------------------------------------------------------------------------------------------- leak gate

PRIVATE = re.compile(r"(?<![\w./$}-])/(data|home|gpfs|beegfs|scratch)/|hf_[A-Za-z0-9]{20,}|KGAT_[A-Za-z0-9]{8,}|[\w.+-]+@[\w-]+\.(com|de|org)\b"
                     r"|\bsbatch\b|\bmodule load\b")


@pytest.mark.parametrize("slug", SLUGS)
def test_notebook_has_no_output_and_no_private_text(slug):
    for cell in notebook(slug)["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
        found = PRIVATE.search("".join(cell["source"]))
        assert found is None, (cell["id"], found.group(0))


@pytest.mark.parametrize("slug", SLUGS)
def test_notebook_passes_the_export_scan_of_the_repository(slug):
    """tools/public_export.py scans repository files for names of the home cluster; the same rules, on the notebook."""
    sys.path.insert(0, str(REPO / "tools"))
    try:
        import public_export
    except ImportError:
        pytest.skip("tools/public_export.py is not there")
    try:
        rules = public_export.load_rules()
    except (OSError, SystemExit, ValueError, RuntimeError):      # no private rule file on this machine
        rules = public_export.load_rules(require_private=False)
    name = bn.notebook_path(slug).relative_to(REPO).as_posix()
    assert public_export.scan(name, bn.notebook_path(slug).read_bytes(), rules) == []


@pytest.mark.parametrize("slug", SLUGS)
def test_kernel_metadata_is_public_and_asks_for_no_accelerator(slug):
    meta = bn.metadata(slug)
    assert meta["id"] == f"{bn.OWNER}/{slug}" and meta["code_file"] == bn.NOTEBOOKS[slug]["file"]
    assert meta["is_private"] == "false" and meta["enable_internet"] == "true"
    assert meta["enable_gpu"] == "false" and meta["enable_tpu"] == "false" and meta["machine_shape"] == ""
    assert re.fullmatch(r"[a-z0-9-]{5,50}", slug) and 5 <= len(meta["title"]) <= 50
    assert re.sub(r"[^a-z0-9]+", "-", meta["title"].lower()).strip("-") == slug     # Kaggle derives the slug so


# ------------------------------------------------------------------------------------------- the runner


def test_a_kaggle_t4_does_not_meet_the_gpu_rule_of_the_course():
    """The README row "GPU parts: not on Kaggle": a T4 has compute capability 7.5, the course needs 8.0."""
    devices = course.parse_smi("0, Tesla T4, 7.5\n1, Tesla T4, 7.5\n")
    assert [d["cc"] for d in devices] == [(7, 5), (7, 5)]
    assert all(tuple(d["cc"]) < course.MIN_CC for d in devices)


def test_classify_separates_exact_close_machine_and_different():
    assert harness.classify("a.b", 3, 3) == "exact"
    assert harness.classify("a.b", "x", "x") == "exact"
    assert harness.classify("a.b", 1.0, 1.0 + 1e-12) == "close"
    assert harness.classify("a.b", 1.0, 1.001) == "different"
    assert harness.classify("a.b", 3, 4) == "different"
    assert harness.classify("a.b", True, 1) == "different"
    assert harness.classify("fit.seconds", 1.0, 2.0) == "machine"
    assert harness.classify("render.time_s", 1.0, 2.0) == "machine"
    assert harness.classify("steps_per_s", 100.0, 250.0) == "machine"
    assert harness.classify("fit.seconds", 1.0, 1.0) == "exact"
    assert harness.classify("ppo.reward", 1.0, 2.0, re.compile(r"^ppo\.")) == "known"
    assert harness.classify("ppo.torch", "2.15.0+cu132", "2.15.0+cpu", re.compile(r"^ppo\.")) == "known"
    assert harness.classify("ppo.reward", 1.0, 1.0, re.compile(r"^ppo\.")) == "exact"


def test_compare_counts_each_class(tmp_path):
    old = {"meta": {"python": "3.12.1"}, "sources": {"a": "closed form"}, "a": 1.0, "b": [1, 2], "t": {"seconds": 3.0},
           "gone": 5}
    new = {"meta": {"python": "3.13.0"}, "sources": {}, "a": 1.0 + 1e-13, "b": [1, 3], "t": {"seconds": 9.0}, "more": 1}
    (tmp_path / "old.json").write_text(json.dumps(old))
    (tmp_path / "new.json").write_text(json.dumps(new))
    diff = harness.compare(tmp_path / "old.json", tmp_path / "new.json")
    assert (diff["values"], diff["exact"], diff["close"], diff["machine"], diff["different"], diff["missing"],
            diff["extra"]) == (5, 1, 1, 1, 1, 1, 1)
    assert diff["rows"][0] == {"key": "b.1", "class": "different", "committed": 2, "here": 3}
    assert harness.compare(tmp_path / "old.json", None)["missing"] == 5
    (tmp_path / "none.json").write_text(json.dumps(dict(new, a=None, oracle=None)))
    diff = harness.compare(tmp_path / "old.json", tmp_path / "none.json")
    assert (diff["close"], diff["missing"], diff["extra"]) == (0, 2, 1)          # a value of None counts as missing


def test_flatten_gives_dotted_keys():
    assert harness.flatten({"a": {"b": [1, {"c": 2}]}, "d": None}) == {"a.b.0": 1, "a.b.1.c": 2, "d": None}


def test_heavy_folder_takes_the_first_folder_that_it_can_write_to(tmp_path):
    """A folder below a plain file cannot exist: the next choice wins. No choice left: an error."""
    blocker = tmp_path / "a_file"
    blocker.write_text("x", encoding="utf-8")
    assert harness.heavy_folder([blocker / "sub", tmp_path / "second" / "deep"]) == tmp_path / "second" / "deep"
    assert harness.heavy_folder([tmp_path / "first", tmp_path / "second"]) == tmp_path / "first"
    with pytest.raises(OSError):
        harness.heavy_folder([blocker / "sub"])


def test_child_env_hides_the_gpu_and_the_user_site(tmp_path):
    env = harness.child_env(tmp_path)
    assert env["CUDA_VISIBLE_DEVICES"] == "" and env["PYTHONNOUSERSITE"] == "1" and env["PAI_STRICT"] == "0"
    assert env["IMV_DATA"] == str(tmp_path.resolve()) and "PIXI_ENVIRONMENT_NAME" not in env
    assert env["PYTHONHASHSEED"] == "0"          # lesson 09 seeds a generator from hash(): fixed here
    assert not pathlib.Path(env["IMV_SOURCES"]).exists()      # no private copy of course pages or data, as on Kaggle


def test_the_harness_uses_the_standard_library_only():
    """The notebook kernel imports harness.py, so it must not need a package of the lesson environments."""
    code = ("import sys, importlib.util as u\n"
            "before = set(sys.modules)\n"
            f"spec = u.spec_from_file_location('h', {str(bn.HERE / 'harness.py')!r})\n"
            "m = u.module_from_spec(spec); sys.modules['h'] = m; spec.loader.exec_module(m)\n"
            "names = {n.split('.')[0] for n in set(sys.modules) - before}\n"
            "print(sorted(n for n in names if n not in sys.stdlib_module_names and n != 'h'))\n")
    out = subprocess.run([sys.executable, "-I", "-S", "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "[]", out.stdout + out.stderr


def test_a_session_keeps_its_variables_shows_pictures_and_reports_errors(tmp_path):
    """harness.Session: the process behind %%sim cells. It runs in repo/ so that `physical_ai` imports."""
    session = harness.Session("test", sys.executable, REPO, tmp_path / "data", tmp_path / "shown")
    try:
        assert session.run("x = 21\nprint('x is', x)") == []
        shown = session.run("import numpy as np\nshow(np.zeros((4, 6, 3)))\nshow_gif([np.ones((4, 6, 3))] * 2)\nx * 2")
        assert [pathlib.Path(item["path"]).suffix for item in shown] == [".png", ".gif"]
        assert all(pathlib.Path(item["path"]).is_file() for item in shown)
        with pytest.raises(harness.SessionError, match="ZeroDivisionError"):
            session.run("1 / 0")
        assert session.run("from physical_ai import course\nassert x == 21") == []
    finally:
        session.close()


def test_readme_tables_hold_the_numbers_of_proof_json():
    """Each number of the two proof tables of the README comes from proof.json (build_notebooks --tables)."""
    readme = (bn.HERE / "README.md").read_text(encoding="utf-8")
    assert bn.overview_table() in readme
    assert bn.time_table() in readme
    assert bn.proof_table() in readme
    runs = json.loads((bn.HERE / "proof.json").read_text(encoding="utf-8"))["runs"]
    full = [r for r in runs if r["mode"] == "full"]
    assert {r["file"] for r in full} == {spec["file"] for spec in bn.NOTEBOOKS.values()}
    assert all(r["all_runs_and_tests_passed"] for r in runs)


def test_each_known_key_is_a_key_of_the_committed_results_and_has_a_cause_in_the_text():
    """A `known` pattern must match a committed key, and the note of the lesson in the appendix must name the cause."""
    for name, info in bn.LESSONS.items():
        if info["known"] is None:
            continue
        committed = json.loads((bn.ROOT / name / "figures" / "results.json").read_text(encoding="utf-8"))
        keys = harness.flatten({k: v for k, v in committed.items() if k not in ("meta", "sources")})
        hits = [k for k in keys if re.search(info["known"], k)]
        assert 1 <= len(hits) <= 12, (name, len(hits))
        assert info["note"].strip(), name
