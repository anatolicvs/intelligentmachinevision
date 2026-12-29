"""Tests of the Colab notebook of integrations/openpi/colab/ (ours).

Run from the repository root:  pixi run --frozen -e pora python -m pytest -q integrations/openpi/colab/tests

The tests need no GPU and no network. They check that the notebook is the current build, that it carries our files
unchanged, that the plumbing stays out of the main flow, that its numbers are the numbers of the results file, and that
it is safe to publish.
"""

import ast
import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))

import build_colab as builder  # noqa: E402

NOTEBOOK = HERE / builder.NOTEBOOK


def notebook():
    return json.loads(NOTEBOOK.read_text())


def cells():
    return notebook()["cells"]


def code():
    return ["".join(c["source"]) for c in cells() if c["cell_type"] == "code"]


def test_notebook_is_the_current_build():
    """A change of a results file or of a text must lead to a new build."""
    assert NOTEBOOK.read_text() == builder.text_of_notebook(), "run `python integrations/openpi/colab/build_colab.py`"


def test_notebook_clones_what_it_uses():
    """The first code cell clones public folders that exist, and each linked file lies in one of them."""
    setup = code()[0]
    assert builder.REPOSITORY in setup and " ".join(builder.FOLDERS) in setup and "%%writefile" not in NOTEBOOK.read_text()
    assert all((REPO / folder).is_dir() for folder in builder.FOLDERS)
    for path, _ in builder.CODE:
        assert (REPO / path).is_file() and path.startswith(builder.FOLDERS), path


def test_notebook_opens_in_colab_with_a_gpu():
    first, meta = "".join(cells()[0]["source"]), notebook()["metadata"]
    assert f"]({builder.COLAB})" in first and builder.COLAB.endswith(str(NOTEBOOK.relative_to(REPO)))
    assert meta["accelerator"] == "GPU" and meta["colab"]["gpuType"] == "T4"


def test_plumbing_stays_out_of_the_main_flow():
    """The setup is one cell with a title at the start, and the checks sit in appendix A."""
    kinds = [(c["cell_type"], "".join(c["source"]), c["metadata"]) for c in cells()]
    setup = [i for i, (_, _, meta) in enumerate(kinds) if meta.get("cellView") == "form"]
    assert len(setup) == 1 and kinds[setup[0]][1].startswith("# @title ")
    appendix = next(i for i, (kind, text, _) in enumerate(kinds) if text.startswith("## Appendix A"))
    assert all('"-m", "pytest"' not in text for kind, text, _ in kinds[:appendix] if kind == "code")  # no test run in the main flow
    assert any('"-m", "pytest"' in text for kind, text, _ in kinds[appendix:] if kind == "code")
    titles = [text.splitlines()[0] for kind, text, _ in kinds if kind == "markdown" and text.startswith("#")]
    assert [t.split(".")[0] for t in titles if t.startswith("## ") and t[3].isdigit()] == [f"## {k}" for k in range(1, 9)]
    after = [i for i, (kind, text, _) in enumerate(kinds) if kind == "code" and i < appendix]
    assert all(kinds[i + 1][0] == "markdown" or kinds[i + 1][1].startswith(("figure", "good", "from matplotlib"))
               for i in after[1:]), "each main-flow code cell is followed by a text that says what to notice, or by its plot"


def test_each_code_cell_is_valid_python():
    for source in code():
        ast.parse(source)


def test_notebook_is_safe_to_publish():
    """No stored output, the license of the code, and no path, host name or token of a machine."""
    assert all(not c.get("outputs") and c.get("execution_count") is None for c in cells() if c["cell_type"] == "code")
    assert "| License of the code | Apache-2.0 |" in builder.markdown()
    text = NOTEBOOK.read_text()
    assert not re.search(r"hf_[A-Za-z0-9]{20,}|KGAT_[A-Za-z0-9]{20,}", text)
    assert not re.search(r"/data/|/home/|/gpfs/|module load|slurm", text, re.I)
    assert "\u2014" not in text and "_digests" not in text and "__STORED__" not in text
    assert not re.search(r"__[A-Z0-9_]+__", builder.markdown())  # each marker of the builder has its value


def embedded(name):
    source = next(s for s in code() if f"{name} = json.loads(" in s)
    return json.loads(source.split(f'{name} = json.loads(r"""', 1)[1].split('""")', 1)[0])


def test_stored_numbers_are_the_numbers_of_the_results_file():
    results, stored = builder.tiny(), embedded("STORED")
    budget = max(results["budgets"], key=int)
    assert stored["seeds"] == len(results["meta"]["seeds"]) and stored["answer_time"] == results["answer_time"]
    assert stored["updates"] == int(budget)
    for arm, data in results["budgets"][budget]["arms"].items():
        assert stored["arms"][arm]["success"]["mean"] == data["summary"]["success"]["mean"]
        assert stored["arms"][arm]["updates_to_half_of_each_seed"] == data["updates_to_half_of_each_seed"]
        assert len(stored["arms"][arm]["curve_of_each_seed"]) == stored["seeds"]
        assert [p[0] for p in stored["arms"][arm]["curve"]] == [p["updates"] for p in data["curve"]]


def test_findings_follow_the_results():
    """Each number in section 8 is a number of the results file, and the build stops when a stated direction flips."""
    text = builder.findings_text()
    n = builder.numbers()
    for arm in ("pi05_joint", "pi05", "pi05_insulated", "pi05_stop_only"):
        assert f"{100 * n['success'][arm]:.1f} %" in text, arm
    flipped = json.loads(json.dumps(builder.tiny()))
    arms = flipped["budgets"][max(flipped["budgets"], key=int)]["arms"]
    arms["pi05_stop_only"]["summary"]["success"]["mean"] = 0.9
    original = builder.tiny
    try:
        builder.tiny = lambda: flipped
        with pytest.raises(SystemExit):
            builder.numbers()
    finally:
        builder.tiny = original


def synthetic_run(folder, config, model, trials=4, **change):
    """A made-up facts file in the form of finetune_report.py. It exists only in the temporary folder of the test."""
    block = {"successes": 1, "trials": trials, "rate": 100 / trials, "wilson_95": [1.0, 60.0]}
    whole = {**block, "trials": 4 * trials}
    data = {"config": config, "model": model, "training": {"steps": 9, "hours": 0.1, "curve": [[0, 2.0, 1.0], [9, 1.0, 1.0]]},
            "success": {"ours": {**{suite: block for suite in builder.SUITES}, "all": whole, "errors": 0}}, **change}
    (folder / f"finetune_{config}.json").write_text(json.dumps(data))


def test_the_section_about_the_real_models_needs_all_three_complete_files(tmp_path, monkeypatch):
    names = dict(zip(builder.REAL_MODELS, ("pi0", "pi0-FAST", "pi0.5")))
    assert builder.real_facts(tmp_path, trials=4) == ([], [f"finetune_{c}.json" for c in names])
    for config, model in names.items():
        synthetic_run(tmp_path, config, model)
    synthetic_run(tmp_path, "pi05_libero", "pi0.5", success={})  # trained, but no trial yet
    assert builder.real_facts(tmp_path, trials=4)[1] == ["finetune_pi05_libero.json"]
    synthetic_run(tmp_path, "pi05_libero", "pi0.5", training={})  # evaluated, but the training facts are not there
    assert builder.real_facts(tmp_path, trials=4)[1] == ["finetune_pi05_libero.json"]
    synthetic_run(tmp_path, "pi05_libero", "pi0.5", trials=3)  # an evaluation that stopped early
    assert builder.real_facts(tmp_path, trials=4)[1] == ["finetune_pi05_libero.json"]
    (tmp_path / "finetune_pi05_libero.json").write_text('{"model": "pi0.5", "trai')  # a file that is being written
    assert builder.real_facts(tmp_path, trials=4)[1] == ["finetune_pi05_libero.json"]
    synthetic_run(tmp_path, "pi05_libero", "pi0.5")
    facts, missing = builder.real_facts(tmp_path, trials=4)
    assert missing == [] and [f["model"] for f in facts] == list(names.values())
    assert facts[0]["success"]["ours"]["all"]["trials"] == 16 and "errors" not in facts[0]["success"]["ours"]
    assert builder.real_facts(tmp_path)[1] == [f"finetune_{c}.json" for c in names]  # the plan has 500 trials for each suite

    for (result, with_numbers) in ((([], ["a file"]), False), ((facts, []), True)):
        monkeypatch.setattr(builder, "real_facts", lambda folder=None, result=result: result)
        sources = [text for _, text in builder.cells()]
        assert sum("REAL = json.loads(" in text for text in sources) == with_numbers
        assert sum(text.startswith("## 7. The real models") for text in sources) == 1
        assert any("not finished yet" in text for text in sources) != with_numbers
        assert any("real_models_section\": " + str(with_numbers) in text for text in sources)


def test_the_stored_notebook_has_the_numbers_only_with_all_facts():
    text = "\n".join(code())
    assert ("REAL = json.loads(" in text) == (not builder.real_facts()[1])


def test_proof_is_a_complete_run_also_as_root_on_a_gpu_and_on_a_cpu():
    if not builder.PROOF.exists():
        pytest.skip("no proof yet: run the notebook, then build_colab.py --collect")
    runs = json.loads(builder.PROOF.read_text())["runs"]
    assert {run["user_is_root"] for run in runs} == {True, False}
    assert {run["device"] for run in runs} == {"cuda", "cpu"}
    for run in runs:
        assert run["exit_status"] == 0 and run["errors"] == 0 and run["code_cells"] == run["code_cells_that_ran"]
        assert run["minutes"] < 20 and "failed" not in run["tests"]
