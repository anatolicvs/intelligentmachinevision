"""Build a Kaggle notebook (.ipynb) from each interactive_math marimo notebook (ours, Apache-2.0).

    $IM/venv/bin/python interactive_math/kaggle/build_kaggle.py robotics/06_kalman_1d [...]   # some notebooks
    $IM/venv/bin/python interactive_math/kaggle/build_kaggle.py --all                         # all of curriculum.json
    $IM/venv/bin/python interactive_math/kaggle/build_kaggle.py --stage DIR robotics/06_kalman_1d   # + kernel-metadata.json

A marimo notebook of interactive_math has a fixed layout (AUTHORING.md): a setup block, `@app.function`
helpers with the mathematics, at least 4 `test_...` functions, and UI cells. The Kaggle notebook keeps it:

1. The page title and a short guide: predict, change a number, run, observe, teach back.
2. `%%writefile imshim.py`: the shim that gives `mo`, `TangleLatex` and `ObservablePlot` without marimo.
3. `%%writefile MODULE.py`: the setup block and the helpers, unchanged. Then the tests, unchanged, and their run.
4. The UI cells in their order. A cell with only fixed text becomes a Markdown cell. A cell that reads a formula
   widget starts with `%%experiment WIDGET`; after the last such cell, `play(WIDGET)` shows a slider.
5. The proof: the values of this run against the values of the marimo notebook (computed here, at build time),
   and `proof.json`.

Links: a link to another notebook points to its page on the web site; a link to a repository file becomes its label
(site_links.py). The notebook holds no address of a code repository.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import io
import json
import pathlib
import re
import sys
import textwrap
import tokenize

HERE = pathlib.Path(__file__).resolve().parent
APP = HERE.parent                                   # interactive_math/
REPO = APP.parent
sys.path.insert(0, str(APP))
import site_links  # noqa: E402

SITE = "https://intelligentmachinevision.xyz"
OWNER = "aytacozkan"                                # the Kaggle account
OUT = HERE / "notebooks"
TITLE_LIMIT = 50                                    # Kaggle titles have at most 50 characters
SHIM = HERE / "imshim.py"


# ---------------------------------------------------------------------------------------------------------------
# Read a marimo notebook
# ---------------------------------------------------------------------------------------------------------------

def _decorator(node) -> str:
    for d in node.decorator_list:
        target = d.func if isinstance(d, ast.Call) else d
        if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "app":
            return target.attr
    return ""


def _returned(node) -> list[str]:
    last = node.body[-1]
    if not isinstance(last, ast.Return) or last.value is None:
        return []
    value = last.value
    items = value.elts if isinstance(value, ast.Tuple) else [value]
    return [i.id for i in items if isinstance(i, ast.Name)]


def _string_lines(source: str) -> set[int]:
    """Numbers (1-based) of the lines that continue a multi-line string or f-string: its text, not code."""
    inside, starts = set(), []
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.STRING:
            inside.update(range(tok.start[0] + 1, tok.end[0] + 1))
        elif tok.type == getattr(tokenize, "FSTRING_START", None):
            starts.append(tok.start[0])
        elif tok.type == getattr(tokenize, "FSTRING_END", None) and starts:
            inside.update(range(starts.pop() + 1, tok.end[0] + 1))
    return inside


def _body(lines: list[str], node, string_lines: set[int] = frozenset()) -> str:
    """The code of a cell: the lines of the function body without the final return."""
    first = node.body[0].lineno - 1
    while first - 1 > node.lineno - 1 and lines[first - 1].strip().startswith("#"):
        first -= 1                                   # keep comments above the first statement
    body = node.body[:-1] if isinstance(node.body[-1], ast.Return) else node.body
    if not body:
        return ""
    last = body[-1].end_lineno
    code = textwrap.dedent("\n".join(lines[first:last])).strip("\n")
    if code[:1].isspace():
        # A line of a multi-line string starts left of the code (for example "{rows}" at column 0 in an f-string),
        # so textwrap.dedent removes nothing. Remove the indent of the code lines only; keep the text of the string.
        indent = node.body[0].col_offset
        code = "\n".join(line if number in string_lines else line[min(indent, len(line) - len(line.lstrip())):]
                         for number, line in enumerate(lines[first:last], first + 1)).strip("\n")
    return code


def parse(source: str) -> dict:
    """setup code, helper sources, test sources and UI cells (code, params, defs) of a marimo notebook."""
    tree, lines = ast.parse(source), source.split("\n")
    string_lines = _string_lines(source)
    out = {"setup": "", "helpers": [], "tests": [], "cells": []}
    for node in tree.body:
        if isinstance(node, ast.With) and any(isinstance(i.context_expr, ast.Attribute) and
                                              i.context_expr.attr == "setup" for i in node.items):
            first, last = node.body[0].lineno - 1, node.body[-1].end_lineno
            out["setup"] = textwrap.dedent("\n".join(lines[first:last])).strip("\n")
        elif isinstance(node, ast.FunctionDef):
            kind = _decorator(node)
            if kind == "function":
                code = "\n".join(lines[node.lineno - 1:node.end_lineno])
                (out["tests"] if node.name.startswith("test_") else out["helpers"]).append((node.name, code))
            elif kind == "cell":
                out["cells"].append({"code": _body(lines, node, string_lines), "params": [a.arg for a in node.args.args],
                                     "defs": _returned(node)})
    return out


def _is_widget(cell) -> bool:
    return bool(widget_names(cell))


def widget_names(cell) -> set:
    """The names that a cell assigns from an expression with a TangleLatex(...) call."""
    names = set()
    for node in ast.walk(ast.parse(cell["code"] or "pass")):
        if isinstance(node, ast.Assign) and any(isinstance(c, ast.Call) and getattr(c.func, "id", "") == "TangleLatex"
                                                for c in ast.walk(node.value)):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return names


def _is_import_cell(cell) -> bool:
    return "from wigglystuff import" in cell["code"]


def _is_fixed_text(cell) -> bool:
    """Only `mo` as input, one expression, and no f-string: the cell shows the same text each time."""
    if cell["params"] not in (["mo"], []) or cell["defs"]:
        return False
    tree = ast.parse(cell["code"])
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Expr):
        return False
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    return names <= {"mo"} and not any(isinstance(n, ast.JoinedStr) for n in ast.walk(tree))


# ---------------------------------------------------------------------------------------------------------------
# Text: links to pages of the web site, fixed text as Markdown
# ---------------------------------------------------------------------------------------------------------------

_TITLE_IN_CODE = re.compile(r'mo\.md\(\s*r?f?"""\s*\n\s*# ([^\n]+)\n')
_PAGE_LINK = re.compile(r"\]\(((?:\.\./)*[A-Za-z0-9_/]+\.html)(#[^)\s]*)?\)")


def absolute_page_links(text: str, page: str) -> str:
    """Relative links to pages (written by site_links.for_page) become addresses on the web site."""
    return _PAGE_LINK.sub(lambda m: f"]({SITE}/{site_links.resolve(page, m.group(1))}{m.group(2) or ''})", text)


def tree_to_markdown(node) -> str:
    kind = node["t"]
    if kind == "md":
        return node["text"]
    if kind == "stack":
        return "\n\n".join(tree_to_markdown(i) for i in node["items"])
    if kind == "acc":
        return "\n\n".join(f"<details><summary>{title}</summary>\n\n{tree_to_markdown(body)}\n\n</details>"
                           for title, body in node["items"])
    raise ValueError(f"no Markdown for a {kind} node")


def _load_shim():
    spec = importlib.util.spec_from_file_location("imshim_build", SHIM)
    shim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shim)
    return shim


def fixed_text(code: str) -> str:
    shim = _load_shim()
    return tree_to_markdown(shim.to_tree(eval(code, {"mo": shim.mo})))


# ---------------------------------------------------------------------------------------------------------------
# The values of the marimo notebook with the start values of all numbers
# ---------------------------------------------------------------------------------------------------------------

def marimo_values(path: pathlib.Path, names: list[str]) -> dict:
    spec = importlib.util.spec_from_file_location(f"nb_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import wigglystuff
    made, original = [], wigglystuff.ObservablePlot.__init__

    def recording(self, *args, **kwargs):          # the plots of the run, in the order of creation
        original(self, *args, **kwargs)
        made.append(self)

    wigglystuff.ObservablePlot.__init__ = recording
    try:
        _, defs = module.app.run()
    finally:
        wigglystuff.ObservablePlot.__init__ = original
    shim = _load_shim()
    out = {}
    for k, plot in enumerate(made, start=1):
        numbers = shim.numbers_of(plot.variables)
        out[f"plot{k}#count"], out[f"plot{k}#sum"] = float(len(numbers)), shim.math.fsum(numbers)
    for name in names:
        value = defs.get(name)
        if hasattr(value, "item") and getattr(value, "shape", None) == ():
            value = value.item()
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[name] = float(value)
    return out


# ---------------------------------------------------------------------------------------------------------------
# The notebook
# ---------------------------------------------------------------------------------------------------------------

def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def _code(text: str, hide_input: bool = False) -> dict:
    meta = {"_kg_hide-input": True} if hide_input else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [], "source": text.strip("\n")}


def short_title(title: str) -> str:
    if len(title) <= TITLE_LIMIT:
        return title
    words, out = title.split(), ""
    for w in words:
        if len(out) + len(w) + 1 > TITLE_LIMIT:
            break
        out = f"{out} {w}".strip()
    words = out.rstrip(":,;-").split()
    while words and words[-1].lower() in {"and", "the", "of", "a", "an", "in", "with", "for", "to"}:
        words.pop()
    return " ".join(words).rstrip(":,;-")


def slugify(title: str) -> str:
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", title.lower())).strip("-")


GUIDE = """
## How to learn with this notebook

This notebook is the Kaggle copy of the page [{title}]({url}).
On the page, you drag the numbers of a formula. Here, you change the numbers in code, or you move a slider.
The method is the Feynman technique: you learn an idea when you can explain it in simple words.

| Step | What you do |
|---|---|
| 1. Footing | Answer the questions under "Before you start", then open each answer. A wrong answer names the notebook to read first. |
| 2. Map | Read the facts that the notebook takes as given, and the map of the ideas that rest on them. |
| 3. Predict | Read a **Do.** item. Write down what you expect before you change a number. |
| 4. Change | In a formula cell, set a `"value"` of `parameters`. Then run that cell and the cells below it. |
| 5. Observe | Compare the plot and the numbers with your prediction. The slider under `play(...)` shows each number of the formula on a grid. |
| 6. Quiz | After each section, choose an answer for each question. Then open its answer. |
| 7. Teach back | Explain the result in two sentences, as to a friend. |
| 8. Gap check | The tests and the recall questions show what you still miss. |

Where the text says *drag*, change the number in the code cell, or use the slider.
Run all cells once first (**Run All**). The first cells write the lesson module and run its tests.
The last cell compares the values of your run with the values of the original notebook. It writes `proof.json`.
"""

FOOTER = """
## License and sources

The code and the text of this notebook are ours, under the Apache License 2.0.
The plots use Observable Plot, d3, KaTeX and marked from cdn.jsdelivr.net (ISC and MIT licenses).
Each formula names its source in the text above. Web page of this notebook: {url}
"""


def dataflow_order(cells: list[dict]) -> list[dict]:
    """The UI cells in file order, but each cell after the cells that define its parameters.

    marimo runs cells by data flow, so a notebook may read a widget above the cell that defines it. Jupyter runs top
    down. The sort is stable: a cell moves only when it reads a name that a later cell defines. A cycle keeps the order.
    """
    producer = {d: i for i, c in enumerate(cells) for d in c["defs"]}
    placed, order, remaining = set(), [], list(range(len(cells)))
    while remaining:
        for k, i in enumerate(remaining):
            if {producer[p] for p in cells[i]["params"] if p in producer and producer[p] != i} <= placed:
                break
        else:
            k = 0
        i = remaining.pop(k)
        placed.add(i)
        order.append(cells[i])
    return order


def build(rel: str) -> tuple[dict, dict]:
    """The notebook and its facts for `rel` = AREA/NAME (for example robotics/06_kalman_1d)."""
    area, stem = rel.split("/")
    path = APP / area / f"{stem}.py"
    curriculum = json.loads((APP / "curriculum.json").read_text())["notebooks"]
    pages = [n["path"] for n in curriculum]
    source, _ = site_links.for_page(path.read_text(), f"interactive_math/{rel}.py", pages)
    page = f"{area}/{stem}.html"
    source = absolute_page_links(source, page)
    nb = parse(source)
    module = f"{area}_{stem}"
    url = f"{SITE}/{page}"

    cells, widgets = dataflow_order(nb["cells"]), set()
    dependent = {}                                    # cell index -> widgets that it reads, directly or through others
    defined_by = {}
    for i, cell in enumerate(cells):
        reads = set()
        for p in cell["params"]:
            if p in widgets:
                reads.add(p)
            reads |= defined_by.get(p, set())
        widgets |= widget_names(cell)
        for d in cell["defs"]:
            defined_by[d] = reads
        if reads:
            dependent[i] = sorted(reads)
    last_reader = {}
    for i, ws in dependent.items():
        for w in ws:
            last_reader[w] = i

    # The title cell: the first text cell that starts with "# ". Fixed text becomes the first Markdown cell. A title
    # cell with computed numbers keeps its code below the module cells, without its title line.
    title, title_index, title_dynamic = None, None, False
    for i, cell in enumerate(cells):
        if _is_fixed_text(cell):
            text = fixed_text(cell["code"])
            if text.lstrip().startswith("# "):
                title, title_index = text.lstrip().split("\n")[0][2:].strip(), i
                break
        match = _TITLE_IN_CODE.search(cell["code"])
        if match and not _is_widget(cell):
            title, title_index, title_dynamic = match.group(1).strip(), i, True
            break
    if title is None:
        raise ValueError(f"{rel}: no text cell with a '# ' title")
    head = cells[title_index]
    out_cells: list[dict] = [_md(f"# {title}") if title_dynamic else _md(fixed_text(head["code"])),
                             _md(GUIDE.format(title=title, url=url)), *_module_cells(nb, module)]
    ui_defs: list[str] = []
    for i, cell in enumerate(cells):
        if i == title_index and not title_dynamic:
            continue
        if i == title_index:
            cell = dict(cell, code=_TITLE_IN_CODE.sub(lambda m: m.group(0)[:m.start(1) - m.start(0) - 2], cell["code"], 1))
        if _is_import_cell(cell):
            code = re.sub(r"^import marimo as mo\n", "", cell["code"], flags=re.M)
            code = re.sub(r"^from wigglystuff import [A-Za-z, ]+\n",
                          "from imshim import mo, ObservablePlot, TangleLatex, play\n", code, flags=re.M)
            out_cells.append(_code(code))
            continue
        if _is_fixed_text(cell):
            out_cells.append(_md(fixed_text(cell["code"])))
            continue
        code = cell["code"]
        if i in dependent:
            code = f"%%experiment {' '.join(dependent[i])} --cell {i}\n" + code
        elif _is_widget(cell):
            code = ("# A formula widget. Change a \"value\" below, then run this cell and the cells below it.\n" + code)
        out_cells.append(_code(code))
        ui_defs += [d for d in cell["defs"] if not d.startswith("_")]
        for w, j in last_reader.items():
            if j == i:
                out_cells.append(_code(f"play({w})"))
    expected = marimo_values(APP / area / f"{stem}.py", ui_defs)
    out_cells.append(_md("## Proof of this run\n\nThe table compares the values of this run with the values of the "
                         "marimo notebook, both with the start values of all numbers. Run all cells before this one."))
    out_cells.append(_code(
        f"EXPECTED = {json.dumps(expected, indent=1)}\n"
        f"VALUES = check_values(EXPECTED, globals())\n"
        f"PROOF = write_proof(\"proof.json\", \"{rel}\", TEST_RESULTS, VALUES, START)"))
    out_cells.append(_md(FOOTER.format(url=url)))

    notebook = {"cells": out_cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    facts = {"rel": rel, "title": title, "kaggle_title": short_title(title), "module": module, "url": url,
             "widgets": sorted(widgets), "experiment_cells": len(dependent), "expected": expected,
             "tests": len(nb["tests"]), "helpers": len(nb["helpers"])}
    facts["slug"] = slugify(facts["kaggle_title"])
    return notebook, facts


def _module_cells(nb: dict, module: str) -> list[dict]:
    helpers = "\n\n\n".join(code for _, code in nb["helpers"])
    tests = "\n\n\n".join(code for _, code in nb["tests"])
    head = (f'"""The mathematics of this notebook: the helper functions of the interactive_math notebook, unchanged.\n\n'
            f'Apache License 2.0. The UI cells of the notebook import this module."""\n\n')
    shim = SHIM.read_text()
    return [
        _code("%%writefile imshim.py\n" + shim, hide_input=True),
        _code("import time\n\nSTART = time.time()\nimport imshim\n\nimshim.PLOTS.clear()   # the proof counts the plots of one Run All\n"
              "from imshim import mo, ObservablePlot, TangleLatex, play, run_tests, check_values, write_proof"),
        _md("## The lesson module\n\nThe next cell writes the mathematics of this notebook to a Python file. "
            "Each function has a docstring. The cells below import the module and call its functions."),
        _code(f"%%writefile {module}.py\n" + head + nb["setup"] + "\n\n\n" + helpers + "\n"),
        _code(f"from {module} import *"),
        _md("## The tests\n\nEach test checks a formula against an independent computation, "
            "for example a closed form against a simulation. The file also runs with `pytest`."),
        _code(f"%%writefile test_{module}.py\nfrom {module} import *  # noqa: F401,F403\n\n\n" + tests + "\n"),
        _code(f"import test_{module}\n\nTEST_RESULTS = run_tests(test_{module})"),
    ]


def kernel_metadata(facts: dict, private: bool) -> dict:
    return {"id": f"{OWNER}/{facts['slug']}", "title": facts["kaggle_title"],
            "code_file": f"{facts['slug']}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": private, "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": [],
            "keywords": ["mathematics", "robotics"]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("notebooks", nargs="*", help="AREA/NAME, for example robotics/06_kalman_1d")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--stage", type=pathlib.Path, help="also write DIR/SLUG/{SLUG.ipynb,kernel-metadata.json}")
    parser.add_argument("--public", action="store_true", help="is_private false in kernel-metadata.json")
    args = parser.parse_args(argv)
    curriculum = json.loads((APP / "curriculum.json").read_text())["notebooks"]
    rels = [n["path"][len("interactive_math/"):-3] for n in curriculum] if args.all else args.notebooks
    OUT.mkdir(exist_ok=True)
    index = {}
    for rel in rels:
        notebook, facts = build(rel)
        text = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
        (OUT / f"{rel.replace('/', '__')}.ipynb").write_text(text)
        if args.stage:
            folder = args.stage / facts["slug"]
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{facts['slug']}.ipynb").write_text(text)
            (folder / "kernel-metadata.json").write_text(
                json.dumps(kernel_metadata(facts, private=not args.public), indent=1) + "\n")
        index[rel] = {k: facts[k] for k in ("title", "kaggle_title", "slug", "widgets", "experiment_cells",
                                            "tests", "helpers")} | {"values": len(facts["expected"])}
        print(f"{rel}: {facts['slug']} ({len(notebook['cells'])} cells, {facts['tests']} tests, "
              f"{len(facts['widgets'])} widgets, {len(facts['expected'])} values)")
    old = json.loads((OUT / "index.json").read_text()) if (OUT / "index.json").exists() else {}
    (OUT / "index.json").write_text(json.dumps(old | index, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
