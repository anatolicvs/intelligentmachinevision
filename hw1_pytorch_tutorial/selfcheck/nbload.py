"""Load definitions out of a homework notebook without running its demo cells.

The hw1 notebooks interleave three kinds of top-level code:

1. imports                          -> we want these
2. `def` / `class` definitions      -> we want these (that is what you implement)
3. demo calls, e.g. ``x = make_tensor([[1, 2]], ...)``, MNIST downloads and
   full training loops                -> we do NOT want these

If we simply exec'd a whole notebook, category 3 would blow up on the first
unimplemented TODO (or spend ten minutes downloading MNIST), and we would never
reach the later definitions. So we parse each cell with ``ast``, keep only the
statements from categories 1 and 2, and exec those one node at a time into a
shared namespace. One broken definition therefore cannot hide the rest.
"""

from __future__ import annotations

import ast
import json
import os
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

# Point HW1_NB_DIR at a copy of the notebooks to check them without touching yours
# (used by the harness's own tests; you will not normally need it).
SRC_DIR = Path(os.environ.get("HW1_NB_DIR") or (Path(__file__).resolve().parent.parent / "src"))

# Top-level statements that are safe and useful to execute.
_KEEP = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _has_call(node: ast.AST) -> bool:
    return any(isinstance(n, (ast.Call, ast.Await)) for n in ast.walk(node))


def _is_stub_body(body: list[ast.stmt]) -> bool:
    """True if a function/class body is still an unfilled TODO.

    Counts as a stub: an empty body, a body that is only a docstring and/or
    ``pass`` / ``...``, or any body that raises NotImplementedError.
    """
    if any(
        isinstance(n, ast.Raise)
        and (
            (isinstance(n.exc, ast.Name) and n.exc.id == "NotImplementedError")
            or (
                isinstance(n.exc, ast.Call)
                and isinstance(n.exc.func, ast.Name)
                and n.exc.func.id == "NotImplementedError"
            )
        )
        for n in ast.walk(ast.Module(body=body, type_ignores=[]))
    ):
        return True

    # `loss = ...` / `mlp=...` are unfilled TODOs too. Only these three positions
    # count, so that legitimate torch indexing like `x[..., None]` is not caught.
    for n in ast.walk(ast.Module(body=body, type_ignores=[])):
        ell = None
        if isinstance(n, ast.Assign):
            ell = n.value
        elif isinstance(n, ast.keyword):
            ell = n.value
        elif isinstance(n, ast.Expr):
            ell = n.value
        if isinstance(ell, ast.Constant) and ell.value is Ellipsis:
            return True

    meaningful = []
    for i, stmt in enumerate(body):
        if i == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue  # docstring
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and stmt.value.value is Ellipsis:
            continue
        meaningful.append(stmt)
    return not meaningful


@dataclass
class Notebook:
    """A loaded notebook: its namespace plus per-symbol source text."""

    name: str
    path: Path
    ns: dict = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    stubs: set[str] = field(default_factory=set)
    todo_symbols: list[str] = field(default_factory=list)
    load_errors: dict[str, str] = field(default_factory=dict)

    # -- lookups ---------------------------------------------------------
    def has(self, name: str) -> bool:
        return name in self.ns

    def is_stub(self, name: str) -> bool:
        return name in self.stubs

    def src(self, name: str) -> str:
        """Source text of a top-level definition (for 'you may not use X' checks)."""
        return self.sources.get(name, "")

    def raw(self, name: str):
        """The object as-is, with no skip-on-TODO behaviour. Rarely what you want."""
        return self.ns.get(name)

    def obj(self, name: str):
        """Return the callable/class, skipping the current test if it is still a TODO."""
        import pytest

        if name not in self.ns:
            err = self.load_errors.get(name)
            if err:
                pytest.fail(f"{self.name}: `{name}` failed to define: {err}")
            pytest.fail(
                f"{self.name}: `{name}` is not defined. Did you rename or delete it? "
                f"The autograder imports it by this exact name."
            )
        if name in self.stubs:
            pytest.skip(f"TODO: {self.name}.{name} not implemented yet")
        return self.ns[name]

    # aliases that read nicely in tests
    fn = obj
    cls = obj

    # -- progress --------------------------------------------------------
    @property
    def n_todo(self) -> int:
        return len(self.todo_symbols)

    @property
    def n_done(self) -> int:
        return sum(1 for s in self.todo_symbols if s not in self.stubs)


def _stub_symbols(node) -> bool:
    """Is this top-level def/class a TODO (itself or any of its methods)?"""
    if isinstance(node, ast.ClassDef):
        methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if not methods:
            return _is_stub_body(node.body)
        # A class counts as a stub while ANY of its own methods is still a stub.
        return any(_is_stub_body(m.body) for m in methods)
    return _is_stub_body(node.body)


def load(name: str, path: Path | None = None) -> Notebook:
    """Load ``ex1``..``ex4`` from the notebook of the same name."""
    path = path or (SRC_DIR / f"{name}.ipynb")
    nb = Notebook(name=name, path=path)
    if not path.exists():
        nb.load_errors["<file>"] = f"notebook not found: {path}"
        return nb

    doc = json.loads(path.read_text())
    # Give the notebook code a plausible __name__/__file__, exactly as Jupyter would.
    # It must be a real module in sys.modules: @dataclass resolves a class's globals
    # via sys.modules[cls.__module__], and gets AttributeError on a bare dict.
    mod = types.ModuleType(f"nb_{name}")
    mod.__file__ = str(path)
    sys.modules[mod.__name__] = mod
    nb.ns = mod.__dict__

    for cell_i, cell in enumerate(doc.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if not source.strip():
            continue
        try:
            tree = ast.parse(source)
        except SyntaxError as e:
            nb.load_errors[f"<cell {cell_i}>"] = f"SyntaxError: {e}"
            continue

        for node in tree.body:
            keep = isinstance(node, _KEEP) or (
                isinstance(node, (ast.Assign, ast.AnnAssign)) and not _has_call(node)
            )
            if not keep:
                continue  # demo call, MNIST download, training loop -> skip

            names = []
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names = [node.name]
                nb.todo_symbols.append(node.name)
                if _stub_symbols(node):
                    nb.stubs.add(node.name)
                else:
                    nb.stubs.discard(node.name)
                seg = ast.get_source_segment(source, node)
                if seg:
                    nb.sources[node.name] = seg

            try:
                mod = ast.Module(body=[node], type_ignores=[])
                exec(compile(ast.fix_missing_locations(mod), str(path), "exec"), nb.ns)
            except Exception as e:  # a broken def must not hide the rest
                for n in names or [f"<cell {cell_i} stmt>"]:
                    nb.load_errors[n] = f"{type(e).__name__}: {e}"

    # de-duplicate while preserving order (a symbol may be redefined in a later cell)
    seen, ordered = set(), []
    for s in nb.todo_symbols:
        if s not in seen:
            seen.add(s)
            ordered.append(s)
    nb.todo_symbols = ordered
    return nb
