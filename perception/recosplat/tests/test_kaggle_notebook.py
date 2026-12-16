"""The Kaggle notebook is the current build, carries the lesson files unchanged, and holds no upstream code."""

import ast
import json
import re
from pathlib import Path

from perception.recosplat.kaggle import build_kaggle as B

REPO = Path(__file__).resolve().parents[3]


def cells() -> list[dict]:
    return json.loads((B.NOTEBOOKS / f"{B.SLUG}.ipynb").read_text())["cells"]


def test_the_folder_is_the_current_build():
    for name, text in B.outputs().items():
        assert (B.NOTEBOOKS / name).read_text() == text, "run python perception/recosplat/kaggle/build_kaggle.py"


def test_carried_files_are_the_files_of_the_repository():
    """One hidden cell carries the files. The magic of the notebook splits it as this test does."""
    (text,) = ["".join(c["source"]) for c in cells() if "".join(c["source"]).startswith("%%lesson_files")]
    carried = {}
    for part in ("\n" + text.split("\n", 1)[1]).split("\n" + B.FILE_MARK)[1:]:
        path, body = part.split("\n", 1)
        carried[path] = body.rstrip("\n")
    assert list(carried) == list(B.CARRIED)
    assert all(body == (REPO / path).read_text().rstrip("\n") for path, body in carried.items())
    assert all(B.FILE_MARK not in (REPO / path).read_text() for path in B.CARRIED)


def test_plumbing_is_hidden_and_text_surrounds_each_visible_cell():
    nb = cells()
    for i, c in enumerate(nb):
        hidden = c["metadata"].get("_kg_hide-input", False)
        text = "".join(c["source"])
        if c["cell_type"] == "code" and not hidden:
            assert len(text.splitlines()) <= 16, text
            assert nb[i - 1]["cell_type"] == "markdown" and nb[i + 1]["cell_type"] == "markdown", text
        if c["cell_type"] == "code" and ("import subprocess" in text or text.startswith("%%lesson_files")):
            assert hidden


def test_carried_files_import_only_carried_files():
    """A lazy import of another lesson file is legal only for a feature that the notebook does not use."""
    lazy = {"perception.recosplat.crosscheck"}  # the RealEstate10K cases of probe.py
    modules = {p[:-3].replace("/", ".") for p in B.CARRIED}
    for path in B.CARRIED:
        for node in ast.walk(ast.parse((REPO / path).read_text())):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(("perception", "integrations")):
                names = {f"{node.module}.{a.name}" for a in node.names}
                assert node.module in modules | lazy or names <= modules, f"{path}: {node.module}"


def test_code_cells_parse_and_have_no_outputs():
    for c in cells():
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
            text = "".join(c["source"])
            if text.startswith("%%lesson_files"):
                continue
            ast.parse(text.split("\n", 1)[1] if text.startswith("%%") else text)


def test_pins_agree_with_the_install_script():
    script = (REPO / "perception/recosplat/install_env.sh").read_text()
    from perception.recosplat import upstream as U

    assert B.UPSTREAM["commit"] in script and B.UPSTREAM["commit"] == U.COMMIT
    assert "gsplat==1.5.3+pt24cu124" in B.PINS["packages"]


def test_weights_come_from_the_hub():
    text = "\n".join("".join(c["source"]) for c in cells())
    w = B.PINS["weights"]
    assert f"https://huggingface.co/{{spec['repo']}}/resolve/{{spec['commit']}}/{{spec['file']}}" in text
    assert "/kaggle/input" not in text and w["sha256"] in text and w["commit"] in text


def test_no_upstream_code_and_no_private_path():
    text = "\n".join("".join(c["source"]) for c in cells())
    for marker in ("class KVCacheManager", "class GuidanceRenderer", "class ReCoSplatEncoder", "class ToTokens"):
        assert marker not in text
    assert not re.search(r"/data/|/home/\w", text) and "\u2014" not in text


def test_kernel_metadata():
    m = B.kernel_metadata()
    assert m["enable_internet"] == m["enable_gpu"] == m["is_private"] == "true"
    assert "model_sources" not in m  # the notebook downloads the weights from the Hugging Face Hub
    assert re.sub(r"[^a-z0-9]+", "-", m["title"].lower()) == m["id"].split("/")[1]
