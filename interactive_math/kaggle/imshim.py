"""Run the cells of an interactive_math notebook in Jupyter or on Kaggle, without marimo (ours, Apache-2.0).

The marimo notebooks of interactive_math use a small part of marimo and wigglystuff:
`mo.md`, `mo.vstack`, `mo.hstack`, `mo.accordion`, `mo.state`, `mo.mermaid`, `mo.ui.checkbox`, `mo.ui.radio`,
`mo.ui.array`, `mo.ui.anywidget`,
`TangleLatex` (a formula with draggable numbers) and `ObservablePlot` (Observable Plot code with Python data).
This module gives the same names, so the cells of a notebook run unchanged in a Jupyter kernel.

- Text and formulas show as Markdown outputs: they need no JavaScript.
- A plot shows as HTML that loads Observable Plot from cdn.jsdelivr.net in the browser.
- `%%experiment NAME ...` runs a cell and keeps its code for the formula widget NAME.
- `play(widget)` runs these cells again for a grid of values of each number of the formula.
  It shows the results with a slider. The slider works on a static notebook page too.
- `run_tests(module)` runs the `test_...` functions of the lesson module and shows a table.
- `write_proof(...)` writes the values, the test results and the versions to a JSON file.

Standard library and IPython only. The browser libraries have pinned versions (CDN below).
"""

from __future__ import annotations

import ast
import copy
import html
import json
import math
import platform
import re
import sys
import textwrap
import time
import uuid
from types import SimpleNamespace

from IPython import get_ipython
from IPython.display import HTML, Markdown, display

CDN = {
    "plot": "https://cdn.jsdelivr.net/npm/@observablehq/plot@0.6.19/+esm",
    "d3": "https://cdn.jsdelivr.net/npm/d3@7.9.2/+esm",
    "katex": "https://cdn.jsdelivr.net/npm/katex@0.19.1/+esm",
    "katex_css": "https://cdn.jsdelivr.net/npm/katex@0.19.1/dist/katex.min.css",
    "marked": "https://cdn.jsdelivr.net/npm/marked@18.4.1/+esm",
}
SIGNIFICANT_DIGITS = 5          # floats in the data of a slider: enough for a plot, small files
VALUES_PER_NUMBER = 7           # grid points of play() for each number of a formula


# ---------------------------------------------------------------------------------------------------------------
# The output tree: each shim object turns into a small JSON tree. Python shows it as Markdown and HTML outputs;
# the slider of play() draws the same tree in the browser.
# ---------------------------------------------------------------------------------------------------------------

def to_tree(obj) -> dict:
    """The output tree of a cell value."""
    if obj is None:
        return {"t": "none"}
    if hasattr(obj, "tree"):
        return obj.tree()
    if isinstance(obj, str):
        return {"t": "md", "text": obj}
    return {"t": "md", "text": html.escape(repr(obj))}


class Md:
    def __init__(self, text: str):
        self.text = textwrap.dedent(text).strip("\n")

    def tree(self):
        return {"t": "md", "text": self.text}

    def style(self, *_args, **_kwargs):
        """marimo `Html.style`: CSS of the page; here the text keeps the notebook style."""
        return self

    def _ipython_display_(self):
        show(self.tree())


class Html:
    """`mo.Html`: raw HTML, for example an inline SVG flow figure."""

    def __init__(self, text: str):
        self.text = str(text)

    def tree(self):
        return {"t": "html", "text": self.text}

    def style(self, *_args, **_kwargs):
        return self

    def _ipython_display_(self):
        show(self.tree())


class Stack:
    def __init__(self, items, direction: str, **_layout):
        self.items, self.direction = list(items), direction

    def tree(self):
        return {"t": "stack", "dir": self.direction, "items": [to_tree(i) for i in self.items]}

    def style(self, *_args, **_kwargs):
        return self

    def _ipython_display_(self):
        show(self.tree())


class Accordion:
    def __init__(self, items: dict, **_options):
        self.items = dict(items)

    def tree(self):
        return {"t": "acc", "items": [[str(k), to_tree(v)] for k, v in self.items.items()]}

    def _ipython_display_(self):
        show(self.tree())


class Checkbox:
    """`mo.ui.checkbox`: no click here. Set `.value = True` in the cell and run it again."""

    def __init__(self, label: str = "", value: bool = False, **_options):
        self.label, self.value = label, bool(value)

    def tree(self):
        mark = "x" if self.value else " "
        return {"t": "md", "text": f"[{mark}] {self.label} (set `.value = {not self.value}` and run the cells again)"}

    def _ipython_display_(self):
        show(self.tree())


class Radio:
    """`mo.ui.radio`: no click here. Set `.value` to one of the options in code and run the cells again."""

    def __init__(self, options, value=None, label: str = "", **_options):
        self.options = list(options.keys() if isinstance(options, dict) else options)
        self.label, self.value = label, value

    def tree(self):
        letters = "ABCDEFGH"
        rows = "\n".join(f"- {letters[i]}. {o}" for i, o in enumerate(self.options))
        return {"t": "md", "text": f"{self.label}\n\n{rows}"}

    def _ipython_display_(self):
        show(self.tree())


class Array:
    """`mo.ui.array`: a list of UI elements. `.value` is the list of their values."""

    def __init__(self, elements, label: str = "", **_options):
        self.elements, self.label = list(elements), label

    @property
    def value(self):
        return [e.value for e in self.elements]

    def __getitem__(self, i):
        return self.elements[i]

    def __len__(self):
        return len(self.elements)

    def tree(self):
        items = ([{"t": "md", "text": self.label}] if self.label else []) + [to_tree(e) for e in self.elements]
        return {"t": "stack", "dir": "v", "items": items}

    def _ipython_display_(self):
        show(self.tree())


_MERMAID_EDGE = re.compile(r"^(\w+)\s*-->\s*(\w+)$")
_MERMAID_NODE = re.compile(r'^(\w+)\(?\["(.*)"\]\)?$')


def mermaid_table(code: str) -> str:
    """The dependency map of `map_mermaid()` as a Markdown table: no JavaScript, so it shows on a static page.

    Other Mermaid code stays a code block.
    """
    labels, parents, order = {}, {}, []
    for line in code.splitlines()[1:]:
        line = line.strip()
        if m := _MERMAID_EDGE.match(line):
            parents.setdefault(m.group(2), []).append(m.group(1))
        elif m := _MERMAID_NODE.match(line):
            labels[m.group(1)] = m.group(2).replace("|", "\\|")
            order.append(m.group(1))
    if not order or not code.lstrip().startswith("graph"):
        return "```mermaid\n" + code + "\n```"
    needed = {p for ps in parents.values() for p in ps}
    short = {n: (n if re.match(r"T\d+:", labels[n]) else labels[n]) for n in order}   # a truth by its id
    rows = ["| Box of the map | Rests on |", "|:---|:---|"]
    for n in order:
        rests = ", ".join(short.get(p, p) for p in parents.get(n, [])) or "given"
        rows.append(f"| {labels[n]}{' (goal)' if n not in needed else ''} | {rests} |")
    return ("This page shows the map as a table. Each arrow of the map is one entry under *Rests on*.\n\n"
            + "\n".join(rows))


class Mermaid:
    """`mo.mermaid`: a dependency map shows as a Markdown table (`mermaid_table`), other diagrams as code."""

    def __init__(self, diagram: str):
        self.code = textwrap.dedent(diagram).strip()

    def tree(self):
        return {"t": "md", "text": mermaid_table(self.code)}

    def _ipython_display_(self):
        show(self.tree())


def _state(initial):
    """`mo.state`: a getter and a setter. Without marimo, a set does not run other cells."""
    box = {"value": initial}

    def get():
        return box["value"]

    def set_(value):
        box["value"] = value(box["value"]) if callable(value) else value

    return get, set_


mo = SimpleNamespace(
    md=Md,
    Html=Html,
    vstack=lambda items, **kw: Stack(items, "v", **kw),
    hstack=lambda items, **kw: Stack(items, "h", **kw),
    accordion=Accordion,
    state=_state,
    mermaid=Mermaid,
    ui=SimpleNamespace(anywidget=lambda widget: widget, checkbox=Checkbox, radio=Radio, array=Array),
)


# ---------------------------------------------------------------------------------------------------------------
# TangleLatex: a formula with numbers. Here a number changes in code (`"value"` in `parameters`, or `.set(...)`).
# ---------------------------------------------------------------------------------------------------------------

def _braced(text: str, start: int) -> int:
    """Index after the balanced {...} group that starts at text[start] == '{'."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    raise ValueError("unbalanced braces in the formula")


def _strip_notes(latex: str) -> str:
    """`\\note{id}{tex}` becomes `tex`."""
    out, i = [], 0
    while True:
        j = latex.find(r"\note{", i)
        if j < 0:
            return "".join(out) + latex[i:]
        out.append(latex[i:j])
        k = _braced(latex, j + len(r"\note"))           # after {id}
        end = _braced(latex, k)                          # after {tex}
        out.append(latex[k + 1:end - 1])
        i = end


def _note_targets(latex: str) -> dict:
    """The tangle names inside each `\\note{id}{...}`."""
    found, i = {}, 0
    while (j := latex.find(r"\note{", i)) >= 0:
        k = _braced(latex, j + len(r"\note"))
        end = _braced(latex, k)
        found[latex[j + len(r"\note{"):k - 1]] = re.findall(r"\\tangle\{([^}]*)\}", latex[k:end])
        i = end
    return found


def _color(spec) -> str:
    if isinstance(spec, dict):
        return spec.get("light", "#222222")
    return spec or "#222222"


class TangleLatex:
    def __init__(self, latex: str, parameters: dict, notes: dict | None = None, **_options):
        self.latex, self.parameters, self.notes = latex, {k: dict(v) for k, v in parameters.items()}, dict(notes or {})
        self.committed_values = {k: p["value"] for k, p in self.parameters.items()}
        self.values = dict(self.committed_values)

    def set(self, **values):
        """Set numbers of the formula, inside their ranges. The plots of a section show these values after a run."""
        for name, value in values.items():
            p = self.parameters[name]
            low, high = p.get("min_value", -math.inf), p.get("max_value", math.inf)
            if not low <= value <= high:
                raise ValueError(f"{name} = {value} is outside its range [{low}, {high}]")
            self.values[name] = value
        return self

    def with_value(self, name, value) -> "TangleLatex":
        twin = copy.copy(self)
        twin.values = dict(self.values)
        twin.values[name] = value
        return twin

    def text_of(self, name) -> str:
        p = self.parameters[name]
        return f"{self.values[name]:.{int(p.get('digits', 2))}f}"

    def formula(self, colored: bool) -> str:
        def number(match):
            value = self.text_of(match.group(1))
            if colored:
                return r"\textcolor{" + _color(self.parameters[match.group(1)].get("color")) + "}{" + value + "}"
            return r"\mathbf{" + value + "}"
        return re.sub(r"\\tangle\{([^}]*)\}", number, _strip_notes(self.latex))

    def note_rows(self) -> list:
        targets, rows = _note_targets(self.latex), []
        for note_id, text in self.notes.items():
            text = text.get("text", "") if isinstance(text, dict) else str(text)
            names = targets.get(note_id, [])
            rows.append([", ".join(f"`{n}` = {self.text_of(n)}" for n in names), text,
                         _color(self.parameters[names[0]].get("color")) if names else "#222222"])
        return rows

    def ranges(self) -> str:
        return ", ".join(f"`{n}` from {p.get('min_value')} to {p.get('max_value')}" for n, p in self.parameters.items())

    def tree(self):
        return {"t": "tex", "latex": self.formula(colored=True), "plain": self.formula(colored=False),
                "notes": self.note_rows()}

    def _ipython_display_(self):
        show(self.tree())


# ---------------------------------------------------------------------------------------------------------------
# ObservablePlot: the same JavaScript as on the web page, drawn in the browser.
# ---------------------------------------------------------------------------------------------------------------

def _plain(value):
    """JSON data with short floats: numpy scalars and arrays become Python numbers and lists."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, float):
        return float(f"{value:.{SIGNIFICANT_DIGITS}g}") if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    if hasattr(value, "item"):
        return _plain(value.item())
    return str(value)


PLOTS: list = []                 # the plots of a run, in the order of creation (play() adds none)
_RECORD = {"on": True}


class ObservablePlot:
    def __init__(self, code: str | None = None, *, src: str | None = None, variables: dict | None = None,
                 width: int = 500, height: int = 300, **_options):
        self.code, self.variables, self.width, self.height = code or src or "", dict(variables or {}), width, height
        if _RECORD["on"]:
            PLOTS.append(self)

    def tree(self):
        return {"t": "plot", "code": textwrap.dedent(self.code).strip(), "vars": _plain(self.variables),
                "width": int(self.width), "height": int(self.height)}

    def _ipython_display_(self):
        show(self.tree())


# ---------------------------------------------------------------------------------------------------------------
# Show a tree: Markdown outputs for text and formulas, HTML with JavaScript for plots.
# ---------------------------------------------------------------------------------------------------------------

def _tex_markdown(node) -> str:
    text = "$$\n" + node["plain"] + "\n$$"
    if node["notes"]:
        text += "\n\n| Number | Meaning |\n|---|---|\n" + "\n".join(f"| {n} | {t} |" for n, t, _ in node["notes"])
    return text


def show(node) -> None:
    kind = node["t"]
    if kind == "md":
        display(Markdown(node["text"]))
    elif kind == "tex":
        display(Markdown(_tex_markdown(node)))
    elif kind == "html":
        display(HTML(node["text"]))
    elif kind == "plot":
        display(HTML(browser_html({"t": "stack", "dir": "v", "items": [node]})))
    elif kind == "stack":
        for item in node["items"]:
            show(item)
    elif kind == "acc":
        for title, body in node["items"]:
            if body["t"] == "md":
                display(Markdown(f"<details><summary>{html.escape(title)}</summary>\n\n{body['text']}\n\n</details>"))
            else:
                display(Markdown(f"**{title}**"))
                show(body)


# The browser part: draws a tree (Markdown with KaTeX, formulas, Observable plots) and the slider of play().
_JS = r"""
(async () => {
  const root = document.getElementById(__ID__);
  const data = JSON.parse(document.getElementById(__ID__ + "-data").textContent);
  const cdn = __CDN__;
  try {
    if (!document.querySelector('link[data-imshim-katex]')) {
      const link = document.createElement("link");
      link.rel = "stylesheet"; link.href = cdn.katex_css; link.dataset.imshimKatex = "1";
      document.head.appendChild(link);
    }
    const [Plot, d3, katexModule, markedModule] = await Promise.all(
      [import(cdn.plot), import(cdn.d3), import(cdn.katex), import(cdn.marked)]);
    const katex = katexModule.default || katexModule;
    const marked = markedModule.marked || markedModule.default;
    const tex = (s, display) => katex.renderToString(s, {displayMode: display, throwOnError: false});
    const md = (text) => {
      const parts = [];
      const keep = (s, display) => { parts.push([s, display]); return "IMSHIMMATH" + (parts.length - 1) + "X"; };
      let t = text.replace(/\$\$([\s\S]+?)\$\$/g, (m, s) => keep(s, true));
      t = t.replace(/\$([^\$\n]+?)\$/g, (m, s) => keep(s, false));
      let out = marked.parse(t);
      return out.replace(/IMSHIMMATH(\d+)X/g, (m, i) => tex(parts[+i][0], parts[+i][1]));
    };
    const draw = async (node, el) => {
      if (node.t === "md") {
        const div = document.createElement("div"); div.innerHTML = md(node.text); el.appendChild(div);
      } else if (node.t === "html") {
        const div = document.createElement("div"); div.innerHTML = node.text; el.appendChild(div);
      } else if (node.t === "tex") {
        const div = document.createElement("div"); div.innerHTML = tex(node.latex, true);
        if (node.notes.length) {
          const ul = document.createElement("ul");
          for (const [num, text, color] of node.notes) {
            const li = document.createElement("li"); li.style.color = color;
            li.innerHTML = md(num + ": " + text).replace(/^<p>|<\/p>\s*$/g, ""); ul.appendChild(li);
          }
          div.appendChild(ul);
        }
        el.appendChild(div);
      } else if (node.t === "plot") {
        const names = Object.keys(node.vars);
        const args = ["Plot", "d3", "container", "width", "height", "model", ...names];
        let f;
        try { f = new Function(...args, "return (async () => (\n" + node.code + "\n))();"); }
        catch (e) { f = new Function(...args, "return (async () => {\n" + node.code + "\n})();"); }
        const box = document.createElement("div"); el.appendChild(box);
        const made = await f(Plot, d3, box, node.width, node.height, null, ...names.map(n => node.vars[n]));
        if (made instanceof Node) box.appendChild(made);
      } else if (node.t === "stack") {
        const div = document.createElement("div");
        div.style.display = "flex"; div.style.flexDirection = node.dir === "h" ? "row" : "column";
        div.style.gap = "0.6em"; div.style.flexWrap = "wrap";
        for (const item of node.items) await draw(item, div);
        el.appendChild(div);
      } else if (node.t === "acc") {
        for (const [title, body] of node.items) {
          const d = document.createElement("details"); const s = document.createElement("summary");
          s.textContent = title; d.appendChild(s); await draw(body, d); el.appendChild(d);
        }
      } else if (node.t === "error") {
        const pre = document.createElement("pre"); pre.textContent = node.text; el.appendChild(pre);
      }
    };
    const view = root.querySelector(".imshim-view");
    if (!data.frames) { view.innerHTML = ""; await draw(data, view); return; }
    const select = root.querySelector("select"), range = root.querySelector("input"), label = root.querySelector(".imshim-label");
    const groups = {};
    data.frames.forEach((f, i) => (groups[f.name] = groups[f.name] || []).push(i));
    for (const name of Object.keys(groups)) { const o = document.createElement("option"); o.value = name; o.textContent = name; select.appendChild(o); }
    let token = 0;
    const update = async () => {
      const list = groups[select.value];
      range.max = list.length - 1;
      const frame = data.frames[list[+range.value]];
      label.textContent = frame.name + " = " + frame.text;
      const mine = ++token, next = document.createElement("div");
      await draw(frame.tree, next);
      if (mine === token) view.replaceChildren(next);
    };
    select.addEventListener("change", () => {
      const list = groups[select.value];
      range.value = list.findIndex(i => data.frames[i].start); update(); });
    range.addEventListener("input", update);
    select.value = data.frames[0].name;
    range.max = groups[select.value].length - 1;
    range.value = groups[select.value].findIndex(i => data.frames[i].start);
    await update();
  } catch (error) {
    root.querySelector(".imshim-view").textContent =
      "This output needs JavaScript and the CDN cdn.jsdelivr.net (" + error + ").";
  }
})();
"""


def browser_html(data: dict, controls: bool = False) -> str:
    """HTML that draws `data` (a tree, or {"frames": [...]}) in the browser."""
    uid = "imshim-" + uuid.uuid4().hex[:12]
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    bar = ""
    if controls:
        bar = ('<div style="display:flex;gap:0.8em;align-items:center;margin:0.4em 0">'
               '<label>Number: <select></select></label>'
               '<input type="range" min="0" max="0" step="1" style="flex:1">'
               '<span class="imshim-label" style="font-family:monospace;min-width:12em"></span></div>')
    js = _JS.replace("__ID__", json.dumps(uid)).replace("__CDN__", json.dumps(CDN))
    return (f'<div id="{uid}" class="imshim">{bar}<div class="imshim-view"><em>The plot appears when JavaScript runs '
            f'in the browser.</em></div></div>'
            f'<script type="application/json" id="{uid}-data">{payload}</script>'
            f'<script>{js}</script>')


# ---------------------------------------------------------------------------------------------------------------
# Experiments: %%experiment keeps the code of a cell for its formula widgets; play() runs it for a grid.
# ---------------------------------------------------------------------------------------------------------------

EXPERIMENTS: dict[str, dict[str, str]] = {}      # widget name -> {cell label -> code}


def run_code(code: str, namespace: dict):
    """Run a cell like marimo: the value of the last expression is the output."""
    tree = ast.parse(code)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    exec(compile(tree, "<cell>", "exec"), namespace)
    if last is None:
        return None
    return eval(compile(ast.Expression(last.value), "<cell>", "eval"), namespace)


def experiment(line: str, cell: str):
    """%%experiment WIDGET [WIDGET ...] --cell LABEL: run the cell and keep its code for play()."""
    words = line.split()
    label = words[words.index("--cell") + 1] if "--cell" in words else str(len(EXPERIMENTS))
    widgets = [w for w in words if not w.startswith("--") and w != label]
    for widget in widgets:
        EXPERIMENTS.setdefault(widget, {})[label] = cell
    value = run_code(cell, get_ipython().user_ns)
    if hasattr(value, "tree"):
        show(value.tree())
    elif value is not None:
        display(value)


def grid(parameter: dict, count: int = VALUES_PER_NUMBER) -> list:
    """`count` values of a number in its range, on its step, with the start value."""
    low, high, step = parameter.get("min_value"), parameter.get("max_value"), parameter.get("step") or 0
    start = parameter["value"]
    if low is None or high is None or high <= low:
        return [start]
    if low > 0 and high / low >= 50:                 # a wide positive range: spread the values on a log scale
        raw = [low * (high / low) ** (i / (count - 1)) for i in range(count)]
    else:
        raw = [low + (high - low) * i / (count - 1) for i in range(count)]
    snapped = [min(high, max(low, round(v / step) * step)) if step else v for v in raw]
    digits = int(parameter.get("digits", 6))
    return sorted({round(v, digits) for v in snapped} | {start})


def play(widget: TangleLatex, count: int = VALUES_PER_NUMBER):
    """A slider over precomputed results: each number of the formula alone on a grid, the others at start."""
    shell = get_ipython()
    names = [k for k, v in shell.user_ns.items() if v is widget and not k.startswith("_")]
    if not names or names[0] not in EXPERIMENTS:
        raise ValueError("Run the %%experiment cells of this widget first.")
    name, cells = names[0], EXPERIMENTS[names[0]]
    frames, started = [], time.time()
    _RECORD["on"] = False
    try:
        _play_frames(widget, name, cells, frames, count)
    finally:
        _RECORD["on"] = True
    display(HTML(browser_html({"frames": frames}, controls=True)))
    print(f"play({name}): {len(frames)} precomputed results in {time.time() - started:.1f} s. "
          f"Choose a number, then move the slider. The other numbers keep their start values.")


def _play_frames(widget, name, cells, frames, count):
    shell = get_ipython()
    for parameter, spec in widget.parameters.items():
        for value in grid(spec, count):
            namespace = dict(shell.user_ns)
            twin = widget.with_value(parameter, value)
            namespace[name] = twin
            formula = twin.tree()
            items = [formula]
            for code in cells.values():
                try:
                    output = run_code(code, namespace)
                except Exception as error:                 # a frame shows its error, the others still work
                    output = None
                    items.append({"t": "error", "text": f"{type(error).__name__}: {error}"})
                if output is not None:
                    tree = to_tree(output)
                    if tree["t"] == "stack":               # this formula is already on top of the frame
                        tree["items"] = [i for i in tree["items"] if i != formula]
                    items.append(tree)
            frames.append({"name": parameter, "text": twin.text_of(parameter),
                           "start": value == spec["value"], "tree": {"t": "stack", "dir": "v", "items": items}})


# ---------------------------------------------------------------------------------------------------------------
# Tests and proof
# ---------------------------------------------------------------------------------------------------------------

def run_tests(module) -> dict:
    """Run each test_... function of `module`; show a table; return {name: "PASS" or the error}."""
    results, rows = {}, []
    for name in sorted(n for n in dir(module) if n.startswith("test_")):
        started = time.time()
        try:
            getattr(module, name)()
            results[name] = "PASS"
        except Exception as error:
            results[name] = f"FAIL: {type(error).__name__}: {error}"
        rows.append(f"| `{name}` | {results[name]} | {time.time() - started:.3f} |")
    passed = sum(r == "PASS" for r in results.values())
    display(Markdown(f"**{passed} of {len(results)} tests pass.**\n\n| Test | Result | Seconds |\n|---|---|---|\n"
                     + "\n".join(rows)))
    return results


def scalar_values(namespace: dict, names) -> dict:
    out = {}
    for name in names:
        value = namespace.get(name)
        if hasattr(value, "item") and getattr(value, "shape", None) == ():
            value = value.item()
        if isinstance(value, (bool, int, float)) and not isinstance(value, bool):
            out[name] = float(value)
    return out


def numbers_of(value) -> list:
    """All numbers in the data of a plot (dicts and lists walked in order), without booleans."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, dict):
        return [x for v in value.values() for x in numbers_of(v)]
    if isinstance(value, (list, tuple)):
        return [x for v in value for x in numbers_of(v)]
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return [float(value)]
    return []


def value_of(namespace: dict, name: str):
    """A scalar of the namespace, or `PLOT#count` / `PLOT#sum` of the numbers in the data of a plot."""
    if "#" in name:                                   # plotN#count or plotN#sum: the N-th plot of the run
        plot, kind = name.split("#")
        index = int(plot[len("plot"):]) - 1
        if index >= len(PLOTS):
            return None
        numbers = numbers_of(PLOTS[index].variables)
        return float(len(numbers)) if kind == "count" else math.fsum(numbers)
    return scalar_values(namespace, [name]).get(name)


def check_values(expected: dict, namespace: dict, rel: float = 1e-4, abs_: float = 1e-9) -> dict:
    """Compare the values of this run with the values of the marimo notebook (start values of all numbers).

    rel = 1e-4: ill-conditioned demos (normal equations) change in the fifth digit with the BLAS build.
    """
    rows, report = [], {}
    for name, want in expected.items():
        got = value_of(namespace, name)
        ok = got is not None and math.isclose(got, want, rel_tol=rel, abs_tol=abs_)
        report[name] = {"expected": want, "got": got, "same": ok}
        rows.append(f"| `{name}` | {want:.10g} | {'' if got is None else f'{got:.10g}'} | {'yes' if ok else 'NO'} |")
    same = sum(r["same"] for r in report.values())
    display(Markdown(f"**{same} of {len(report)} values agree with the marimo notebook.**\n\n"
                     "| Value | marimo notebook | This run | Same |\n|---|---|---|---|\n" + "\n".join(rows)))
    return report


def write_proof(path: str, notebook: str, tests: dict, values: dict, started: float) -> dict:
    import numpy
    try:
        import scipy
        scipy_version = scipy.__version__
    except ImportError:
        scipy_version = None
    proof = {
        "notebook": notebook, "seconds": round(time.time() - started, 1),
        "tests": tests, "tests_passed": sum(r == "PASS" for r in tests.values()), "tests_total": len(tests),
        "values": values, "values_same": sum(v["same"] for v in values.values()), "values_total": len(values),
        "python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy_version,
        "machine": platform.machine(),
    }
    with open(path, "w") as handle:
        json.dump(proof, handle, indent=1)
    print(f"Wrote {path}: {proof['tests_passed']}/{proof['tests_total']} tests pass, "
          f"{proof['values_same']}/{proof['values_total']} values agree, {proof['seconds']} s.")
    return proof


def load_ipython_extension(shell):
    shell.register_magic_function(experiment, "cell", "experiment")


if get_ipython() is not None:
    load_ipython_extension(get_ipython())
