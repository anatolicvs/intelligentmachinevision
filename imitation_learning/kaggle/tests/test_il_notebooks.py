"""Tests of the Kaggle notebooks of imitation_learning/kaggle/ (ours).

Run from the repository root:  pixi run --frozen -e pora python -m pytest -q imitation_learning/kaggle

The tests need no GPU and no network. They check that each notebook is the current build, that each carried file is
a file of ours with the text of the repository, and that a notebook is safe to publish.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import build_il_notebooks as builder  # noqa: E402
import compvla_hub_check as hub  # noqa: E402

NAMES = tuple(builder.NOTEBOOKS)


def notebook(name):
    return json.loads((HERE / f"{name}.ipynb").read_text())


def code_cells(name, carried=False):
    for cell in notebook(name)["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith("%%writefile") == carried:
            yield source


@pytest.mark.parametrize("name", NAMES)
def test_notebook_is_the_current_build(name):
    """A change of a lesson file or of an expected number must lead to a new build."""
    assert (HERE / f"{name}.ipynb").read_text() == builder.text_of(builder.build(name)), \
        "run `python imitation_learning/kaggle/build_il_notebooks.py`"


@pytest.mark.parametrize("name", NAMES)
def test_notebook_carries_the_code_of_the_repository(name):
    assert builder.stale_files(name) == []
    assert sorted(builder.carried_files(HERE / f"{name}.ipynb")) == sorted(builder.NOTEBOOKS[name]["files"])


@pytest.mark.parametrize("name", NAMES)
def test_carried_files_are_ours(name):
    """The license gate: tracked in git, not in the course list of NOTICE, not a private or third-party folder."""
    notice = (REPO / "NOTICE").read_text()
    course = notice.partition("Course base files (item 1):")[2]      # empty in a copy without the course files
    for path in builder.NOTEBOOKS[name]["files"]:
        assert path not in course, f"{path} is a course base file"
        assert not path.startswith(("pora_work/", "pora_solutions/", "sim/", "third_party/")), path
        assert not path.endswith(".pdf"), path
        tracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "--error-unmatch", path], capture_output=True)
        if tracked.returncode != 0 and not path.startswith("imitation_learning/kaggle/"):
            pytest.fail(f"{path} is not in git")


@pytest.mark.parametrize("name", NAMES)
def test_notebook_is_safe_to_publish(name):
    """No stored output, the license row, and no path, host name or token of a machine."""
    cells = notebook(name)["cells"]
    assert all(not cell.get("outputs") for cell in cells if cell["cell_type"] == "code")
    last = "".join(cells[-1]["source"])
    assert last.startswith("## Sources and licenses") and "Apache-2.0" in last
    text = (HERE / f"{name}.ipynb").read_text()
    assert not re.search(r"hf_[A-Za-z0-9]{20,}|KGAT_[A-Za-z0-9]{20,}", text)
    assert not re.search(r"/data/|/home/|/gpfs/|module load", text)
    # The repository of the lessons is private: a public notebook names no address of it and fetches nothing from it.
    assert "intelligentmachinevision" not in text
    assert set(re.findall(r"github\.com/([\w.-]+)/", text)) <= {"compvla", "huggingface"}  # the upstream projects


@pytest.mark.parametrize("name", NAMES)
def test_notebook_reads_as_a_story(name):
    """The text is a story: no lesson labels, no em dash, plumbing folded, checks in an appendix."""
    cells = notebook(name)["cells"]
    prose = "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown")
    for label in ("**Do.**", "**Observe.**", "**Analogy.**", "Teach back", "Gap check", "%%writefile", "\u2014"):
        assert label not in prose, label
    assert not re.search(r"^\*\*[A-Z][^*]{0,30}\.\*\*", prose, re.M), "a bold lead-in label"
    headings = [line for line in prose.splitlines() if line.startswith("## ")]
    assert headings[-2:] == ["## Appendix: checks", "## Sources and licenses"]
    for cell in cells:
        if cell["cell_type"] == "code" and "".join(cell["source"]).startswith("%%writefile"):
            assert cell["metadata"]["_kg_hide-input"] and cell["metadata"]["_kg_hide-output"]
    first_story = next(i for i, cell in enumerate(cells) if cell["cell_type"] == "markdown" and i > 1)
    assert all(not "".join(cell["source"]).startswith("%%writefile") for cell in cells[first_story:])


def test_token_comes_only_from_the_kaggle_secret_store():
    own = "\n".join(code_cells("compvla_hub_inference"))
    assert "UserSecretsClient().get_secret(\"HF_TOKEN\")" in own
    assert own.count("HF_TOKEN") == 2  # the secret name and the variable of the child process
    assert "print(token" not in own and "os.environ[\"HF_TOKEN\"]" not in own


@pytest.mark.parametrize("name", NAMES)
def test_kernel_metadata_is_public(name):
    meta = builder.kernel_metadata(name)
    assert meta["is_private"] == "false" and meta["id"] == f"aytacozkan/{builder.NOTEBOOKS[name]['slug']}"
    assert meta["id"].split("/")[1] == re.sub(r"[^a-z0-9]+", "-", meta["title"].lower()).strip("-")
    assert (meta["enable_gpu"] == "true") == (meta["machine_shape"] == "NvidiaTeslaT4")
    assert meta["enable_tpu"] == "false"  # PyTorch and NumPy code gain nothing from a TPU


def test_expected_numbers_are_the_numbers_of_the_repository():
    bc = next(source for source in code_cells("bc_dagger_compounding_error") if "EXPECTED = " in source)
    embedded = json.loads(bc.split('EXPECTED = json.loads(r"""', 1)[1].split('""")', 1)[0])
    assert embedded == json.loads(builder.BC_RESULTS.read_text())
    assert embedded["summary"]["bc_cost"]["loglog_slope"] == 1.822
    assert embedded["summary"]["dagger_cost"]["loglog_slope"] == 1.043

    vla = next(source for source in code_cells("compvla_hub_inference") if "EXPECTED = " in source)
    embedded = json.loads(vla.split('EXPECTED = json.loads(r"""', 1)[1].split('""")', 1)[0])
    for task in hub.TASKS:
        results = json.loads((builder.VLA_RESULTS / f"open_loop_full_{task}.json").read_text())
        row = results["checkpoints"][hub.CHECKPOINT_STEP]["heldout"]
        assert embedded[task]["heldout"]["force"] == {key: row["force"][key] for key in ("mean", "low", "high")}
        assert sorted(embedded[task]["heldout"]) == sorted(hub.COMPARED)


def test_compare_heldout_accepts_the_repository_and_rejects_a_shift():
    """The full mode passes when each error lies in the 95 % interval of the repository."""
    repository = json.loads((builder.VLA_RESULTS / "open_loop_full_Dispense.json").read_text())
    row = repository["checkpoints"][hub.CHECKPOINT_STEP]["heldout"]
    ours = {"checkpoint": {"heldout": row}, "baselines": repository["baselines"],
            "heldout": {"tested_frames": repository["heldout"]["tested_frames"]}}
    same = hub.compare_heldout(ours, repository)
    assert same["all_inside_interval"] and same["largest_relative_difference"] == 0.0
    assert same["baselines_largest_difference"] == 0.0 and same["tested_frames_equal"]

    shifted = json.loads(json.dumps(ours))
    shifted["checkpoint"]["heldout"]["force"]["mean"] = 2.0 * row["force"]["high"]
    worse = hub.compare_heldout(shifted, repository)
    assert not worse["all_inside_interval"] and not worse["errors"]["force"]["inside_interval"]


def test_source_label_hides_local_paths(tmp_path):
    assert hub.source_label(str(tmp_path)) == "local folder"
    assert hub.source_label(hub.MODEL_REPO) == "anatolicvs/compvla-pi0-finetune"


def test_readme_tables_are_the_numbers_of_the_proof_file():
    """The two proof tables of the README come from proof/proof.json, not from a hand."""
    import collect_proof

    proof = json.loads((HERE / "proof" / "proof.json").read_text())
    readme = (HERE / "README.md").read_text()
    assert collect_proof.readme_with_tables(readme, proof) == readme
    assert proof["bc_dagger_notebook"]["reproduced"] and proof["bc_dagger_notebook"]["comparison"]["numbers_equal"] == 118
