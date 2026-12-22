"""Tests of the Kaggle converter and its shim (ours).

    $IM/venv/bin/python -m pytest -q -p no:cacheprovider interactive_math/kaggle/tests

With IM_KAGGLE_PYTHON set to a Python that has numpy, scipy, ipykernel and nbclient, the last test also runs
the four pilot notebooks in a Jupyter kernel and reads their proof.json.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
KAGGLE = HERE.parent
sys.path.insert(0, str(KAGGLE))
import build_kaggle  # noqa: E402
import imshim  # noqa: E402

PILOT = ["foundations/04_bayes_rule", "robotics/06_kalman_1d", "rl/08_ppo_clip", "learning/04_success_rate_intervals"]
KALMAN = build_kaggle.APP / "robotics" / "06_kalman_1d.py"


def cell(code, params=("mo",), defs=()):
    return {"code": code, "params": list(params), "defs": list(defs)}


def test_parse_splits_setup_helpers_tests_and_ui_cells():
    nb = build_kaggle.parse(KALMAN.read_text())
    assert "import numpy as np" in nb["setup"]
    assert [n for n, _ in nb["helpers"]][:3] == ["gaussian_pdf", "kalman_update", "kalman_predict"]
    assert len(nb["tests"]) == 8 and all(n.startswith("test_") for n, _ in nb["tests"])
    names = [n for n, _ in nb["helpers"]]
    assert {"given_truths", "idea_map", "quiz_cards", "quiz_group", "quiz_feedback", "map_mermaid"} <= set(names)
    assert all(not c["code"].lstrip().startswith("return") for c in nb["cells"])
    widget = [c for c in nb["cells"] if build_kaggle.widget_names(c)]
    assert [sorted(build_kaggle.widget_names(c)) for c in widget] == [["belief"], ["noise"]]


def test_a_cell_with_a_string_line_at_column_zero_keeps_the_text_of_its_string():
    source = ('import marimo\napp = marimo.App()\n\n\n@app.cell\ndef _(mo, rows):\n    total = len(rows)\n'
              '    mo.md(rf"""\n    | a |\n    |---|\n{rows}\n    """)\n    return\n')
    code = build_kaggle.parse(source)["cells"][0]["code"]
    compile(code, "cell", "exec")
    assert code.startswith("total = len(rows)\nmo.md(rf")
    assert '\n    | a |\n    |---|\n{rows}\n    """)' in code


def test_a_widget_is_only_a_name_assigned_from_tangle_latex():
    code = "count = 3\nprior = mo.ui.anywidget(TangleLatex(latex='x', parameters={}))\n"
    assert build_kaggle.widget_names(cell(code)) == {"prior"}
    assert build_kaggle.widget_names(cell("total = len(rows)")) == set()


def test_fixed_text_needs_one_expression_of_mo_without_f_strings():
    assert build_kaggle._is_fixed_text(cell('mo.md(r"""\n# Title\n""")'))
    assert build_kaggle._is_fixed_text(cell('mo.accordion({"A": mo.md("text")})'))
    assert not build_kaggle._is_fixed_text(cell('mo.md(rf"""{gain:.2f}""")'))
    assert not build_kaggle._is_fixed_text(cell('mo.md(text_of(1))'))
    assert not build_kaggle._is_fixed_text(cell('x = 1\nmo.md("a")'))


def test_fixed_text_becomes_markdown_with_details_for_an_accordion():
    text = build_kaggle.fixed_text('mo.vstack([mo.md("## A"), mo.accordion({"Proof": mo.md("$x$")})])')
    assert text == "## A\n\n<details><summary>Proof</summary>\n\n$x$\n\n</details>"


def test_page_links_become_addresses_of_the_web_site():
    text = "[LQR](15_lqr.html) and [VI](../rl/02_value_iteration.html#bellman) and [web](https://example.org/a.html)"
    out = build_kaggle.absolute_page_links(text, "robotics/16_mpc.html")
    assert out == ("[LQR](https://intelligentmachinevision.xyz/robotics/15_lqr.html) and "
                   "[VI](https://intelligentmachinevision.xyz/rl/02_value_iteration.html#bellman) and "
                   "[web](https://example.org/a.html)")


def test_short_title_and_slug_fit_kaggle():
    long = "Landmark SLAM: correlations in EKF-SLAM and the Rao-Blackwellized factorization"
    assert len(build_kaggle.short_title(long)) <= 50
    assert build_kaggle.short_title(long) == "Landmark SLAM: correlations in EKF-SLAM"
    assert build_kaggle.slugify("PPO: the clipped objective") == "ppo-the-clipped-objective"


@pytest.mark.parametrize("rel", PILOT)
def test_built_notebook_has_the_layout_and_no_repository_address(rel):
    notebook, facts = build_kaggle.build(rel)
    cells = notebook["cells"]
    text = json.dumps(notebook)
    assert "github.com" not in text and "](../" not in text and "/data/" not in text
    code = [c for c in cells if c["cell_type"] == "code"]
    assert all(c["outputs"] == [] for c in code)
    assert code[0]["source"].startswith("%%writefile imshim.py") and code[0]["metadata"] == {"_kg_hide-input": True}
    assert any(c["source"].startswith(f"%%writefile {facts['module']}.py") for c in code)
    for widget in facts["widgets"]:
        plays = [i for i, c in enumerate(cells) if c["source"] == f"play({widget})"]
        reads = [i for i, c in enumerate(cells) if c["source"].startswith("%%experiment") and
                 widget in c["source"].split("\n")[0].split()]
        assert len(plays) == 1 and reads and plays[0] == max(reads) + 1
    assert cells[0]["cell_type"] == "markdown" and cells[0]["source"].startswith("# ")
    assert facts["expected"] and all(isinstance(v, float) for v in facts["expected"].values())
    assert len(facts["kaggle_title"]) <= 50


def test_dataflow_order_puts_a_reader_after_its_widget_and_keeps_the_rest():
    # marimo allows a reader above its widget (real2sim2real/54); Jupyter runs top down.
    cells = [cell("a", defs=("x",)), cell("b", params=("mo", "w")), cell("c", defs=("w",)), cell("d", params=("x",))]
    order = [c["code"] for c in build_kaggle.dataflow_order(cells)]
    assert order == ["a", "c", "b", "d"]
    loop = [cell("p", params=("q",), defs=("p",)), cell("q", params=("p",), defs=("q",))]
    assert [c["code"] for c in build_kaggle.dataflow_order(loop)] == ["p", "q"]


def test_html_shows_raw_html_in_the_tree():
    node = imshim.mo.Html("<svg></svg>").tree()
    assert node == {"t": "html", "text": "<svg></svg>"}
    assert imshim.mo.vstack([imshim.mo.Html("<b>x</b>")]).tree()["items"][0]["t"] == "html"


def test_grid_holds_the_start_value_and_stays_in_range_on_the_step():
    spec = {"value": 1.0, "min_value": 0.05, "max_value": 25, "step": 0.05, "digits": 2}
    values = imshim.grid(spec)
    assert 1.0 in values and min(values) >= 0.05 and max(values) <= 25
    assert all(abs(v / 0.05 - round(v / 0.05)) < 1e-6 for v in values)
    assert values[1] < 0.5                                   # a wide positive range is spread on a log scale


def test_formula_strips_notes_and_writes_the_values():
    widget = imshim.TangleLatex(latex=r"\note{m}{\mathcal{N}(\tangle{mu})} + \frac{1}{\tangle{r}}",
                                parameters={"mu": {"value": 0.0, "digits": 1, "color": {"light": "#246bce"}},
                                            "r": {"value": 0.5, "digits": 2}},
                                notes={"m": "where the robot thinks it is"})
    assert widget.formula(colored=False) == r"\mathcal{N}(\mathbf{0.0}) + \frac{1}{\mathbf{0.50}}"
    assert widget.formula(colored=True).startswith(r"\mathcal{N}(\textcolor{#246bce}{0.0})")
    assert widget.note_rows() == [["`mu` = 0.0", "where the robot thinks it is", "#246bce"]]
    with pytest.raises(ValueError):
        imshim.TangleLatex(latex=r"\tangle{a}", parameters={"a": {"value": 1, "min_value": 0, "max_value": 2}}).set(a=3)


def test_run_code_returns_the_last_expression_like_marimo():
    namespace = {}
    assert imshim.run_code("x = 2\nx * 3", namespace) == 6 and namespace["x"] == 2
    assert imshim.run_code("y = 1", namespace) is None


def test_plot_numbers_are_counted_in_order_without_booleans():
    assert imshim.numbers_of({"rows": [{"x": 1, "y": 2.5, "ok": True, "c": "a"}], "n": 3}) == [1.0, 2.5, 3.0]


@pytest.mark.skipif(not os.environ.get("IM_KAGGLE_PYTHON"), reason="set IM_KAGGLE_PYTHON to run the notebooks")
@pytest.mark.parametrize("rel", PILOT)
def test_pilot_notebook_runs_and_its_proof_agrees(rel, tmp_path):
    notebook, _ = build_kaggle.build(rel)
    source = tmp_path / "nb.ipynb"
    source.write_text(json.dumps(notebook))
    script = ("import nbformat, sys; from nbclient import NotebookClient; nb = nbformat.read(sys.argv[1], 4); "
              "NotebookClient(nb, timeout=600, kernel_name='python3', resources={'metadata': {'path': sys.argv[2]}})"
              ".execute()")
    subprocess.run([os.environ["IM_KAGGLE_PYTHON"], "-c", script, str(source), str(tmp_path)], check=True,
                   env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    proof = json.loads((tmp_path / "proof.json").read_text())
    assert proof["tests_passed"] == proof["tests_total"] >= 4
    assert proof["values_same"] == proof["values_total"] > 0
