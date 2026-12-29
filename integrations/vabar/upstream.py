"""Read the files of the VABAR submodule: the cells, the frozen instances, pure functions.

Nothing here imports upstream code as a package, so the lesson needs only the checkout
of third_party/VABAR (plain files), not its 12 GB environment. `load_functions` takes
single pure functions out of an upstream file by name. The tests use them as an oracle.
"""

import ast
import json
from functools import lru_cache
from pathlib import Path

from .taskdoc import TaskDoc

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "third_party" / "VABAR"
MANIFEST = ROOT / "benchmark" / "vabar_v1.json"


def available():
    return MANIFEST.is_file()


@lru_cache(maxsize=1)
def manifest():
    """benchmark/vabar_v1.json: the 12 cells and their 30 instances each."""
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def cells():
    return manifest()["cells"]


@lru_cache(maxsize=1)
def _documents_by_name():
    """Each .task file below benchmark/ and tasks/, by file name without the ending.

    A frozen copy below benchmark/ wins over the suite document of the same name.
    """
    found = {}
    for folder in ("tasks", "benchmark"):
        for path in sorted((ROOT / folder).rglob("*.task")):
            found[path.stem] = path
    return found


def document_path(instance):
    """The task document of one instance of a cell."""
    if instance.get("document"):
        return ROOT / instance["document"]
    return _documents_by_name()[instance["task"].split("/")[-1]]


def documents(cell_key):
    """The parsed documents of the 30 instances of one cell."""
    return [TaskDoc.from_file(document_path(inst)) for inst in cells()[cell_key]["instances"]]


def tool_hanging_rows(level):
    """The 100 frozen instances of tool hanging at one level: "easy" (L1) or "medium" (L2)."""
    path = ROOT / "benchmark" / "tool_hanging" / level / "manifest.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_functions(path, names, constants=(), extra=None):
    """Takes functions and constants out of one Python file, without an import of the file.

    path       file below the submodule, for example "tasks/tool_hanging/layouts.py"
    names      functions to load; they may call each other
    constants  module-level names that the functions read
    extra      more names for the functions, for example {"np": numpy}
    """
    source = (ROOT / path if not Path(path).is_absolute() else Path(path)).read_text(encoding="utf-8")
    tree = ast.parse(source)
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(getattr(t, "id", None) in constants for t in node.targets):
            keep.append(node)
    missing = set(names) - {n.name for n in keep if isinstance(n, ast.FunctionDef)}
    if missing:
        raise KeyError(f"{path} has no function {sorted(missing)}")
    namespace = dict(extra or {})
    module = ast.Module(body=keep, type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)  # noqa: S102 - code of the pinned submodule
    return namespace


def line_of(path, text):
    """The 1-based line of the first line of an upstream file that holds `text`. For the docs."""
    for number, line in enumerate((ROOT / path).read_text(encoding="utf-8").splitlines(), 1):
        if text in line:
            return number
    raise KeyError(f"{path} has no line with {text!r}")
