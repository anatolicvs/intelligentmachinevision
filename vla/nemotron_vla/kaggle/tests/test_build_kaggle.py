"""Tests of the Kaggle notebook of vla/nemotron_vla/kaggle/ (ours).

Run from the repository root:  pixi run --frozen -e pora python -m pytest -q vla/nemotron_vla/kaggle/tests

The tests need no GPU and no network. They check that the notebook is the current build, that each carried file has
the text of the repository, that the pins agree with the lesson, and that the notebook is safe to publish.
"""

import ast
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import build_kaggle as builder  # noqa: E402
from vla.nemotron_vla import data, pins  # noqa: E402

NOTEBOOK = HERE / "notebooks" / f"{builder.SLUG}.ipynb"


def cells():
    return json.loads(NOTEBOOK.read_text())["cells"]


def test_notebook_folder_is_the_current_build():
    """A change of a carried file, a pin or a text must lead to a new build."""
    for name, text in builder.outputs().items():
        assert (HERE / "notebooks" / name).read_text() == text, "run `python vla/nemotron_vla/kaggle/build_kaggle.py`"


def test_notebook_carries_the_files_of_the_repository_unchanged():
    assert builder.stale_files() == []
    assert list(builder.carried_files(NOTEBOOK)) == [p for p in builder.CARRIED if p not in builder.empty_files()]


def test_carried_files_are_ours():
    """No third-party code in the notebook: upstream models.py, RADIO and Playground come from their own sources."""
    for path in builder.CARRIED:
        assert path.startswith(("vla/nemotron_vla/", "tools/")), path
        assert "third_party" not in path, path
    text = NOTEBOOK.read_text()
    assert "class NemotronVLA" not in text      # upstream models.py is fetched, never copied
    assert "def radio_model" not in text        # RADIO hubconf.py is fetched, never copied


def test_notebook_is_safe_to_publish():
    """No stored output, the license of the code, and no path, host name or token of a machine."""
    assert all(not cell.get("outputs") and cell.get("execution_count") is None
               for cell in cells() if cell["cell_type"] == "code")
    last = "".join(cells()[-1]["source"])
    assert last.startswith("## Sources and licenses") and "| Apache-2.0 |" in last
    text = NOTEBOOK.read_text()
    assert not re.search(r"hf_[A-Za-z0-9]{20,}|KGAT_[A-Za-z0-9]{20,}", text)
    assert not re.search(r"/data/|/home/|/gpfs/|module load|max-|desy", text)


def test_kernel_metadata():
    meta = json.loads((HERE / "notebooks" / "kernel-metadata.json").read_text())
    assert meta["id"] == "aytacozkan/nemotron-vla-so101-reproduce"
    assert meta["code_file"] == NOTEBOOK.name
    assert (meta["is_private"], meta["enable_gpu"], meta["enable_internet"]) == ("false", "true", "true")
    assert meta["machine_shape"] == "NvidiaTeslaT4"


def test_server_wheels_are_the_wheels_of_the_lesson_lock():
    lock = {(p["name"], p["version"]): p for p in tomllib.loads(builder.LOCK.read_text())["package"]}
    wheels = builder.serve_requirements()
    names = {name for name, *_ in wheels}
    assert {"torch", "torchvision", "timm", "einops", "safetensors", "numpy", "huggingface-hub"} <= names
    for name, version, url, digest in wheels:
        entry = lock[(name, version)]
        assert {"url": url, "hash": f"sha256:{digest}"} in [{"url": w["url"], "hash": w["hash"]} for w in entry["wheels"]]
        assert "cp312" in url or "py3" in url or "abi3" in url, url
        assert "aarch64" not in url and "win" not in url.rsplit("/", 1)[-1], url
    assert ("torch", "2.10.0+cu128") in {(n, v) for n, v, *_ in wheels}
    install = next("".join(c["source"]) for c in cells() if "".join(c["source"]).startswith("SERVE_REQUIREMENTS = "))
    first = ast.parse(install).body[0]
    assert first.targets[0].id == "SERVE_REQUIREMENTS"
    assert ast.literal_eval(first.value) == builder.requirements_text()


def test_pins_agree_with_the_lesson():
    notebook_pins = json.loads(builder.pins_literal())
    assert notebook_pins["upstream"]["commit"] == pins.UPSTREAM_COMMIT
    assert notebook_pins["playground"]["commit"] == pins.PLAYGROUND_COMMIT
    recorded = subprocess.run(["git", "-C", str(REPO), "ls-tree", "HEAD", "third_party/mujoco_menagerie"],
                              capture_output=True, text=True).stdout.split()
    if len(recorded) >= 3:                       # the public copy may have no submodule entry
        # The notebook clones the menagerie at its own pin. Its model folder must be the same git tree as at the
        # commit that this repository records, so both runs read the same SO-101 files.
        submodule, folder = REPO / "third_party" / "mujoco_menagerie", builder.MENAGERIE["folder"]
        trees = [subprocess.run(["git", "-C", str(submodule), "rev-parse", f"{commit}:{folder}"],
                                capture_output=True, text=True).stdout.strip()
                 for commit in (recorded[2], builder.MENAGERIE["commit"])]
        if not all(trees):
            pytest.skip("the menagerie checkout lacks one of the two commits")
        assert trees[0] == trees[1], (recorded[2], builder.MENAGERIE["commit"])


def test_reference_follows_the_evaluation_plan():
    """The reference rows are the episodes of so101_sim.py deploy, in its order."""
    reference = json.loads(builder.REFERENCE.read_text())
    assert reference["policy"] == "so101_state_centered"
    plan = data.episode_plan(pins.SO101_EVAL_SEED, pins.SO101_EVAL_EPISODES, list(pins.SO101_GOALS))
    texts = {"train": pins.SO101_INSTRUCTIONS, "paraphrase": pins.SO101_PARAPHRASES}
    for set_name, block in reference["instruction_sets"].items():
        episodes = block["episodes"]
        assert [(e["episode"], e["goal"], e["seed"]) for e in episodes] == plan
        assert all(e["instruction"] == texts[set_name][e["goal"]] for e in episodes)
        assert block["summary"]["all"]["success"] == sum(e["success"] for e in episodes)
    assert reference["instruction_sets"]["train"]["summary"]["all"]["success"] == 40
    assert reference["instruction_sets"]["paraphrase"]["summary"]["all"]["success"] == 20
    first = reference["instruction_sets"]["paraphrase"]["episodes"][:2]
    assert [e["nearest"] for e in first] == ["left", "left"]


def test_markdown_cells_have_no_meta_labels():
    text = builder.markdown()
    assert "Plain words" not in text
    assert "TODO" not in text


def test_notebook_reads_as_a_demo_with_hidden_plumbing():
    """The public notebook: no lesson labels, no em dash, no machine words, plumbing hidden, checks in an appendix."""
    text = builder.markdown()
    for label in ("**Do.**", "**Observe.**", "Teach back", "Gap check", "\u2014", "cluster", "__RUN_MINUTES__"):
        assert label not in text, label
    assert "## Appendix: checks" in text
    for cell in cells():
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and (source.startswith(("%%writefile", "SERVE_REQUIREMENTS = "))
                                            or "UV = WORK" in source):
            assert cell["metadata"].get("_kg_hide-input") and cell["metadata"].get("_kg_hide-output"), source[:60]
