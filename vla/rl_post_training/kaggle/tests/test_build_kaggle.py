"""Tests of the Kaggle notebook of vla/rl_post_training (ours). No GPU, no network.

    python -m pytest -q vla/rl_post_training/kaggle/tests
"""

import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))

import build_kaggle as builder  # noqa: E402


def notebook():
    return json.loads(builder.NOTEBOOK.read_text())


def test_notebook_is_the_current_build():
    """A change of a carried file, a pin or an expected number must lead to a new build."""
    assert builder.NOTEBOOK.read_text() == builder.text_of(builder.build()), \
        "run `python vla/rl_post_training/kaggle/build_kaggle.py`"


def test_notebook_carries_the_code_of_the_repository():
    assert builder.stale_files() == []
    assert sorted(builder.carried_files()) == sorted(builder.PACKAGES + builder.FILES)


def test_carried_files_are_ours_and_tracked_or_new():
    """No third-party folder, no course file; each file is in git or is a new file that git does not ignore."""
    notice = (REPO / "NOTICE").read_text()
    head = notice.find("Course base files (")          # the list of course files at the end of NOTICE
    course = notice[head:] if head >= 0 else ""
    for path in builder.PACKAGES + builder.FILES:
        assert not path.startswith(("third_party/", "sim/", "pora_work/", "pora_solutions/")), path
        assert path not in course, path
        tracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "--error-unmatch", path], capture_output=True)
        new = subprocess.run(["git", "-C", str(REPO), "ls-files", "--others", "--exclude-standard", path],
                             capture_output=True, text=True).stdout.strip()
        assert tracked.returncode == 0 or new == path, f"{path} is neither in git nor a new file"


def test_notebook_is_safe_to_publish():
    cells = notebook()["cells"]
    assert all(not cell.get("outputs") for cell in cells if cell["cell_type"] == "code")
    assert "| License of the code | Apache-2.0 |" in "".join(cells[0]["source"])
    text = builder.NOTEBOOK.read_text()
    assert not re.search(r"hf_[A-Za-z0-9]{20,}|KGAT_[A-Za-z0-9]{20,}", text)
    assert not re.search(r"/data/|/home/|/gpfs/|module load", text)
    assert "intelligentmachinevision" not in text            # the notebook runs without the repository
    assert set(re.findall(r"github\.com/([\w.-]+)/", text)) <= {"google-deepmind", "keivalya"}


def test_pins_in_the_notebook_are_the_pins_of_the_repository():
    text = builder.NOTEBOOK.read_text()
    assert builder.pin("PLAYGROUND_COMMIT") in text and builder.pin("UPSTREAM_COMMIT") in text
    assert builder.submodule_commit("third_party/mujoco_menagerie") in text
    assert builder.pin("HUB_REPO", "vla/rl_post_training/pins.py") in text


def test_download_cell_opens_the_files_of_the_hub_repository(tmp_path):
    """The Hub repository holds one folder for each run: policy.pt, config.json and run.json."""
    sources = ["".join(c["source"]).strip() for c in notebook()["cells"]]
    cell = next(source for source in sources if "def hub_token(" in source and not source.startswith("%%writefile"))
    name = builder.pin("HUB_RUN", "vla/rl_post_training/pins.py")
    record = {"config": {"algo": "grpo", "checkpoint": "so101_state.pt"}, "iterations": 200, "env_steps": 1920000,
              "trainable_parameters": 3372038}
    commands = []

    def download(command, **kwargs):
        commands.append(command[-1])
        folder = tmp_path / "work" / "checkpoint" / name
        folder.mkdir(parents=True)
        (folder / "policy.pt").touch()
        (folder / "run.json").write_text(json.dumps(record))

    scope = {"Path": Path, "json": json, "run": download, "WORK": tmp_path / "work", "ENV": {}, "PY": "python"}
    remote = {**scope, "SOURCE": "owner/repository"}
    exec(cell, remote)
    assert remote["CKPT"].name == "policy.pt" and remote["CKPT"].is_file()
    assert f"allow_patterns='{name}/*'" in commands[0] and re.search(r"revision='[0-9a-f]{40}'", commands[0])

    local = {**scope, "SOURCE": str(tmp_path / "work" / "checkpoint")}
    exec(cell, local)
    assert local["CKPT"] == remote["CKPT"] and len(commands) == 1


def test_text_gives_the_measured_result():
    """RL did not teach the side: the numbers before and after it are in the first cell."""
    s = json.loads(builder.SUMMARY.read_text())
    name = builder.pin("HUB_RUN", "vla/rl_post_training/pins.py")
    before, after = (s["evaluation"][run]["train"]["all"] for run in ("start_so101_state", name))
    text = ["".join(c["source"]) for c in notebook()["cells"] if c["cell_type"] == "markdown"]
    assert f"{before['success']} of {before['episodes']} episodes before RL" in text[0]
    assert f"{after['success']} of {after['episodes']} after it" in text[0]
    assert f"{s['runs'][name]['iterations']} updates" in "\n".join(text)
    assert not re.search(r"no pickle|model\.safetensors|head is Apache", "\n".join(text))


def test_run_time_is_the_measured_kaggle_run():
    run = json.loads((builder.HERE / "proof/proof.json").read_text())["kaggle"]["notebook_results"]
    assert run["device"] == "cuda" and run["source"] == builder.pin("HUB_REPO", "vla/rl_post_training/pins.py")
    text = "".join(notebook()["cells"][0]["source"])
    assert f"{run['total_seconds'] / 60:.0f} min on Kaggle" in text and "Not measured" not in text


def test_token_comes_only_from_the_kaggle_secret_store():
    own = "\n".join("".join(c["source"]) for c in notebook()["cells"]
                    if c["cell_type"] == "code" and not "".join(c["source"]).startswith("%%writefile"))
    assert 'UserSecretsClient().get_secret("HF_TOKEN")' in own
    assert "print(token" not in own and 'os.environ["HF_TOKEN"]' not in own


def test_kernel_metadata_is_public_with_a_gpu():
    meta = builder.kernel_metadata()
    assert meta["is_private"] == "false" and meta["id"] == f"aytacozkan/{builder.SLUG}"
    assert meta["id"].split("/")[1] == re.sub(r"[^a-z0-9]+", "-", meta["title"].lower()).strip("-")
    assert meta["enable_gpu"] == "true" and meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["enable_internet"] == "true" and meta["enable_tpu"] == "false"


def test_expected_numbers_come_from_the_summary():
    source = next("".join(c["source"]) for c in notebook()["cells"] if "EXPECTED = json.loads" in "".join(c["source"]))
    embedded = json.loads(source.split('EXPECTED = json.loads(r"""', 1)[1].split('""")', 1)[0])
    assert embedded == builder.expected()
    if builder.SUMMARY.is_file():
        s = json.loads(builder.SUMMARY.read_text())
        run = embedded["run"]
        assert embedded["published"]["summary"]["train"] == s["evaluation"][run]["train"]["all"]
