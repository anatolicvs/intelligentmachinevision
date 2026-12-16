"""Builds the Kaggle notebooks of physical_ai/ from the lesson files and the story modules (ours, Apache-2.0).

Each notebook tells one story: the problem, a look at the scene or the data, the method in a few lines, a live run in
the pinned simulators, and a rendered result. The story cells come from stories/<name>.py. Two hidden cells carry the
lesson files and make the pinned Python environments; cells that begin with `%%sim NAME` run in such an environment
(harness.Session). The appendix "Appendix: checks" runs `run.py` and the tests of each lesson and compares each number
with the committed `results.json`. Run from the repository root:

    pixi run --frozen -e pora python -m physical_ai.kaggle.build_notebooks                  # writes the notebooks
    pixi run --frozen -e pora python -m physical_ai.kaggle.build_notebooks --only p2_newton # writes one notebook
    pixi run --frozen -e pora python -m physical_ai.kaggle.build_notebooks --check          # exit 1: one is old
    pixi run --frozen -e pora python -m physical_ai.kaggle.build_notebooks --markdown F.md  # text cells, for the linter
    pixi run --frozen -e pora python -m physical_ai.kaggle.build_notebooks --stage DIR      # Kaggle folders in DIR
    pixi run --frozen -e pora python -m physical_ai.kaggle.build_notebooks --files          # the license table
    pixi run --frozen -e pora python -m physical_ai.kaggle.build_notebooks --collect RUNS   # writes proof.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent                      # physical_ai/
REPO = ROOT.parent
OWNER = "aytacozkan"                    # the Kaggle account of the notebooks
SOURCE = "repo"                         # the folder that the notebook writes the files to
REFERENCE = "reference"                 # the committed results.json files, one folder for each lesson

FRAME = ("physical_ai/__init__.py", "physical_ai/course.py", "physical_ai/conftest.py",
         "physical_ai/common/__init__.py", "physical_ai/common/plots.py",
         "physical_ai/kaggle/__init__.py", "physical_ai/kaggle/harness.py", "physical_ai/kaggle/render.py")
LESSON_FILES = ("lesson.toml", "helpers.py", "solution.py", "exercise.py", "run.py", "fetch.py")

# Python environments. requirements/NAME.txt is the frozen list of a uv environment built from these versions.
ENVS = {
    "newton": {"python": "3.12", "index_urls": [],
               "probe": ["numpy", "scipy", "usd-core", "newton", "warp-lang", "mujoco", "trimesh", "pyarrow",
                         "scikit-image"]},
    "pora": {"python": "3.11", "index_urls": ["https://download.pytorch.org/whl/cpu"],
             "probe": ["numpy", "scipy", "mujoco", "torch", "scikit-learn", "ultralytics"]},
}

# Asset files that a notebook downloads at a pinned commit. No asset file is part of a notebook.
ASSETS = {
    "robolab": {"url": "https://github.com/NVlabs/RoboLab.git", "commit": "dc3383888b7279b4256312268a35a5f9046c44d3",
                "dest": "third_party/RoboLab", "patterns": ["/assets/scenes/**/*.usda", "/assets/objects/ycb/bowl.usd", "/LICENSE"],
                "lfs": True,
                "license": "Apache-2.0", "holder": "NVIDIA CORPORATION & AFFILIATES",
                "what": "70 scene files (`.usda`, 656 MB) and one bowl", "lesson": "01"},
    "lime": {"url": "https://github.com/an-robotics/turtlebot3-lime-isaac-sim.git",
             "commit": "15eb2f6abe7946cb8f9ec387d403e49c1b228ae6", "dest": "third_party/turtlebot3-lime-isaac-sim",
             "patterns": ["/assets/urdf/", "/ros2_ws/src/turtlebot3_lime/turtlebot3_lime_description/meshes/",
                          "/LICENSE", "/NOTICE"], "lfs": False,
             "license": "Apache-2.0", "holder": "An (an-robotics); meshes: ROBOTIS CO., LTD. and ROBOTIS JAPAN",
             "what": "the TurtleBot3 Lime URDF and its meshes", "lesson": "05"},
    "so101": {"url": "https://github.com/google-deepmind/mujoco_menagerie.git",
              "commit": "79a68d43c43bf2a2b281495be4c0fe7759506db2", "dest": "third_party/mujoco_menagerie",
              "patterns": ["/robotstudio_so101/", "/LICENSE"], "lfs": False,
              "license": "Apache-2.0", "holder": "The Robot Studio; MuJoCo Menagerie authors",
              "what": "the SO-101 arm model (`robotstudio_so101/`, 20 MB)", "lesson": "09, 11, 14"},
}

# Data that a lesson downloads with its own fetch.py (pinned commits, a hash for each file).
FETCH_13 = ("import sys\nsys.path.insert(0, 'physical_ai/lesson13_lerobot_data')\nimport fetch\n"
            "bad = sum(not fetch.fetch(name) for name, spec in fetch.DATASETS.items() if spec[3])\n"
            "sys.exit(1 if bad else 0)\n")
FETCH_14 = ("import sys\nsys.path.insert(0, 'physical_ai/lesson14_actuation_gap')\nimport fetch\n"
            "sys.exit(fetch.main())\n")

# The lessons of the notebooks. `note`: the sentence of the appendix that explains each value that this machine does
# not repeat. `known`: a regular expression for the keys whose difference has the cause that `note` names.
LESSONS = {
    "lesson01_usd_stage": {
        "env": "newton", "number": "01", "title": "A USD number has no unit until the stage says so",
        "note": "", "known": None},
    "lesson02_usd_assets": {
        "env": "newton", "number": "02", "title": "The strongest opinion wins, and payloads and instances keep a stage small",
        "note": "", "known": None},
    "lesson03_frames": {
        "env": "newton", "number": "03", "title": "Four numbers of a rotation mean nothing without their order",
        "note": "Six values come from an Isaac Lab oracle that needs a second, 13 GB interpreter, so they stay "
                "`missing` here.", "known": None},
    "lesson04_drop_test": {
        "env": "newton", "number": "04", "title": "Drop test: a cube falls only if the stage says so",
        "note": "The GPU part of the lesson records a CUDA graph and does not run on a CPU machine.", "known": None},
    "lesson05_urdf_to_usd": {
        "env": "newton", "number": "05", "title": "URDF to USD: a joint is one frame written twice",
        "note": "", "known": None},
    "lesson06_joint_drives": {
        "env": "newton", "number": "06", "title": "Joint drives: a position drive is a spring, a velocity drive is a damper",
        "note": "", "known": None},
    "lesson07_sensors": {
        "env": "newton", "number": "07", "title": "Sensors: a depth pixel and a lidar beam are both one ray",
        "note": "The GPU part, which renders up to 4096 rooms in one call, does not run on a CPU machine.",
        "known": None},
    "lesson08_synthetic_data": {
        "env": "pora", "number": "08", "title": "Synthetic data: check the randomizer, label from IDs, score with AP",
        "note": "", "known": None},
    "lesson15_catheter_twin": {
        "env": "newton", "number": "15", "title": "Catheter twin: a CT label volume becomes a closed mesh in metres",
        "note": "The GPU part runs the X-ray kernel on a CUDA device and does not run here.", "known": None},
    "lesson09_grasps": {
        "env": "pora", "number": "09", "title": "A grasp is a pose in the object frame",
        "note": "The count `reach.ik_complete.random_found` can differ because the helper seeds its random starts "
                "from Python's `hash()`, which changes in each process; the notebook fixes `PYTHONHASHSEED=0`, and "
                "the committed count came from one such seed. One value of the Isaac Lab oracle stays `missing`.",
        "known": r"^reach\.ik_complete\.random_found$"},
    "lesson10_rl_environment": {
        "env": "pora", "number": "10", "title": "An RL environment is a fixed order of small terms",
        "note": "The returns of the two PPO runs below `extension.ppo` depend on the PyTorch build and the CPU: the "
                "committed run used the CUDA build, this notebook the CPU build. The Isaac Lab oracle needs a second "
                "interpreter, so its 15 values stay `missing`.",
        "known": r"^extension\.ppo\."},
    "lesson11_so101_task": {
        "env": "pora", "number": "11", "title": "The SO-101 vial task as a contract: action, observation, success",
        "note": "", "known": None},
    "lesson13_lerobot_data": {
        "env": "newton", "number": "13", "title": "The SO-101 data contract: LeRobot v3.0 layout, contract, schema diff",
        "note": "Two course datasets carry no license tag, so the notebook does not download them and their 74 values "
                "stay `missing`; for the same reason `download_megabytes` is smaller than the committed value.",
        "known": r"^download_megabytes$"},
    "lesson14_actuation_gap": {
        "env": "pora", "number": "14", "title": "The actuation gap: replay real SO-101 commands, fit the smooth part, model the structure",
        "note": "The keys `replay_check.max_error_rad_rk4_0p5ms` hold errors near 1e-10 rad, where the rounding of "
                "the CPU shows in the last digits.",
        "known": r"^replay_check\.max_error_rad_rk4_0p5ms\."},
}

NOTEBOOKS = {
    "physical-ai-openusd-stages-frames": {
        "file": "physical_ai_p1_openusd.ipynb", "path": "P1",
        "kaggle_title": "Physical AI OpenUSD Stages Frames",          # Kaggle derives the slug from this title
        "tools": "OpenUSD (`usd-core` 26.8), Newton 1.8.0, MuJoCo 3.17.0, SciPy, NumPy",
        "lessons": ["lesson01_usd_stage", "lesson02_usd_assets", "lesson03_frames"],
        "assets": ["robolab"], "extra_files": [], "fetch": [], "default_mode": "full",
    },
    "physical-ai-newton-drop-urdf-drives": {
        "file": "physical_ai_p2_newton.ipynb", "path": "P2",
        "kaggle_title": "Physical AI Newton Drop URDF Drives",          # Kaggle derives the slug from this title
        "tools": "Newton 1.8.0, Warp 1.19.0, MuJoCo 3.17.0, OpenUSD (`usd-core` 26.8), NumPy",
        "lessons": ["lesson04_drop_test", "lesson05_urdf_to_usd", "lesson06_joint_drives"],
        "assets": ["lime"], "extra_files": [], "fetch": [], "default_mode": "full",
    },
    "physical-ai-sensors-synthetic-data-twin": {
        "file": "physical_ai_p3_sensors.ipynb", "path": "P3",
        "kaggle_title": "Physical AI Sensors Synthetic Data Twin",          # Kaggle derives the slug from this title
        "tools": "Newton 1.8.0, Warp 1.19.0, MuJoCo, OpenUSD, scikit-image, scikit-learn, Ultralytics (test oracle), NumPy",
        "lessons": ["lesson07_sensors", "lesson08_synthetic_data", "lesson15_catheter_twin"],
        "assets": [], "extra_files": [], "fetch": [], "default_mode": "full",
    },
    "physical-ai-so101-grasps-rl-task": {
        "file": "physical_ai_p4_so101.ipynb", "path": "P4",
        "kaggle_title": "Physical AI SO101 Grasps RL Task",          # Kaggle derives the slug from this title
        "tools": "MuJoCo 4.0.1 with the Menagerie SO-101 model, PyTorch 2.15.0 (CPU), SciPy, NumPy",
        "lessons": ["lesson09_grasps", "lesson10_rl_environment", "lesson11_so101_task"],
        "assets": ["so101"], "fetch": [], "default_mode": "full",
        # lesson 11 reads the Wilson interval of vla_lab; a test of lesson 10 uses the GAE of ppo_reference as its oracle
        "extra_files": ["vla/vla_lab/benchmark_stats.py", "reinforcement_learning/rl/ppo_reference.py"],
    },
    "physical-ai-so101-data-actuation-gap": {
        "file": "physical_ai_p5_so101_data.ipynb", "path": "P5",
        "kaggle_title": "Physical AI SO101 Data Actuation Gap",          # Kaggle derives the slug from this title
        "tools": "PyArrow 26.0.1, MuJoCo 4.0.1 with the Menagerie SO-101 model, SciPy, NumPy",
        "lessons": ["lesson13_lerobot_data", "lesson14_actuation_gap"],
        "assets": ["so101"], "extra_files": [],
        "fetch": [("lesson13_lerobot_data", "newton", FETCH_13), ("lesson14_actuation_gap", "pora", FETCH_14)],
        "default_mode": "full",
    },
}

# The name of each environment in the cell magic %%sim NAME, and what it holds (for the text of the notebooks).
SIM_NAMES = {"newton": "newton", "pora": "mujoco"}
SIM_HOLDS = {"newton": "Python 3.12 with OpenUSD 26.8, Newton 1.8.0, Warp 1.19.0 and MuJoCo 3.17.0",
             "pora": "Python 3.11 with MuJoCo 4.0.1, PyTorch 2.15.0 (CPU build) and SciPy"}

DATA_ROWS = {
    "lesson13_lerobot_data": [
        ("`lerobot/pusht` (Hugging Face)", "MIT", "metadata and tables, no videos"),
        ("`sreetz-nv/so101_teleop_vials_rack_left_real_50`, `_real_2`, `_augment_02`, `_cosmos_70` (Hugging Face)",
         "Apache-2.0", "metadata and tables, no videos"),
    ],
    "lesson14_actuation_gap": [
        ("`isaac-sim2real/sage`, commit `5b31cfa` (GitHub)", "Apache-2.0", "50 logged SO-101 motions, 80 MB"),
        ("`isaac-sim/Sim-to-Real-SO-101-Workshop`, commit `ce807d9` (GitHub)", "Apache-2.0", "calibration files"),
    ],
}

LIMITS = {
    "gpu": ("The GPU part of lessons 04, 07 and 15 (`run.py --gpu`)",
            "The course runs GPU tests only on a device with compute capability 8.0 or higher. "
            "A Kaggle T4 has 7.5."),
    "isaaclab": ("The Isaac Lab oracle of lessons 03, 09 and 10",
                 "It needs a second interpreter with Isaac Lab 3.0. Those tests skip here."),
    "private": ("The `private` tests", "They read a private copy of the NVIDIA pages. The pages have no open license."),
    "nolicense": ("Two SO-101 datasets of lesson 13", "They have no license tag. The notebook does not download them."),
    "github": ("The download of lesson 14", "It calls the GitHub API two times without a token. "
               "GitHub limits such calls for each address."),
}
NOTEBOOK_LIMITS = {
    "physical-ai-openusd-stages-frames": ["isaaclab", "private"],
    "physical-ai-newton-drop-urdf-drives": ["gpu", "private"],
    "physical-ai-sensors-synthetic-data-twin": ["gpu", "private"],
    "physical-ai-so101-grasps-rl-task": ["isaaclab", "private"],
    "physical-ai-so101-data-actuation-gap": ["nolicense", "github", "private"],
}


# ----------------------------------------------------------------------------------------- files


def lesson_paths(lesson: str) -> list[str]:
    """The files of one lesson that a notebook carries, relative to the repository root."""
    folder = ROOT / lesson
    paths = [f"physical_ai/{lesson}/{name}" for name in LESSON_FILES if (folder / name).is_file()]
    paths += [p.relative_to(REPO).as_posix() for p in sorted((folder / "tests").glob("test_*.py"))]
    return paths


def needed_lessons(lessons: list[str]) -> list[str]:
    """The lessons whose code another lesson of the notebook loads (course.load, course.sibling)."""
    import re
    extra = []
    for lesson in lessons:
        for name in ("helpers.py", "solution.py", "run.py"):
            text = (ROOT / lesson / name).read_text(encoding="utf-8")
            for number in re.findall(r'course\.(?:load|sibling)\("(\d\d)"', text):
                found = sorted(ROOT.glob(f"lesson{number}_*"))[0].name
                if found not in lessons and found not in extra:
                    extra.append(found)
    return extra


def carried(slug: str) -> list[tuple[str, str]]:
    """(path in the notebook, path in the repository) of each file that a notebook carries."""
    spec = NOTEBOOKS[slug]
    envs = sorted({LESSONS[name]["env"] for name in spec["lessons"]})
    out = [(f"{SOURCE}/{p}", p) for p in FRAME]
    out += [(f"{SOURCE}/physical_ai/kaggle/requirements/{env}.txt", f"physical_ai/kaggle/requirements/{env}.txt")
            for env in envs]
    out += [(f"{SOURCE}/{p}", p) for p in spec["extra_files"]]
    for lesson in needed_lessons(spec["lessons"]):
        out += [(f"{SOURCE}/{p}", p) for p in lesson_paths(lesson) if not p.split("/")[-1].startswith("test_")
                and p.split("/")[-1] not in ("run.py", "fetch.py")]
    for lesson in spec["lessons"]:
        out += [(f"{SOURCE}/{p}", p) for p in lesson_paths(lesson)]
        out.append((f"{REFERENCE}/{lesson}/results.json", f"physical_ai/{lesson}/figures/results.json"))
    return out


# ----------------------------------------------------------------------------------------- cells


def story(slug: str):
    """The story module of a notebook: physical_ai/kaggle/stories/<short name>.py (TITLE, INTRO, CELLS)."""
    import importlib
    name = NOTEBOOKS[slug]["file"][len("physical_ai_"):-len(".ipynb")]
    return importlib.import_module(f"physical_ai.kaggle.stories.{name}")


def envs_of(slug: str) -> list[str]:
    """The environments of a notebook: those of its lessons and those of its %%sim cells."""
    spec = NOTEBOOKS[slug]
    used = {LESSONS[name]["env"] for name in spec["lessons"]}
    used |= {env for kind, *rest in story(slug).CELLS if kind == "sim" for env in rest[:1]}
    return sorted(used)


SETUP_NOTE = """
A word on the machinery before the story starts. Two hidden cells below prepare the machine: the first writes the
lesson code of the repository into the folder `repo/`, the second uses `uv` to build {holds}{fetches}. On a fresh
Kaggle CPU machine this takes one to three minutes; a second run finds everything in place.

Code cells that begin with {magics} run in {that}. It keeps its variables from one cell to the next,
just as the notebook does, and every picture it makes appears below the cell. This way each number you see comes
from the same package versions that produced the results in the repository.
"""

FILES_CELL = '''
# The lesson code of this notebook. Each entry is one file of the repository, unchanged (Apache-2.0).
import hashlib
import pathlib

FILES = {{
{entries}
}}
assert hashlib.sha256("".join(FILES).encode() + "".join(FILES.values()).encode()).hexdigest() == "{digest}"
for name, text in FILES.items():
    path = pathlib.Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
print(f"{{len(FILES)}} files written below {source}/ and {reference}/")
'''

SETUP = '''
import os
import pathlib
import sys
import time

MODE = os.environ.get("PAI_KAGGLE_MODE", "{mode}")     # "full": the numbers of results.json; "quick": a short check
TARGET = "solution"                                   # "exercise": run the checks on your own exercise.py files
KEEP_ASSETS = False                                   # True: keep the downloaded asset files in {source}/third_party/
assert MODE in ("full", "quick") and TARGET in ("solution", "exercise")
QUICK = MODE == "quick"
ON_KAGGLE = os.path.isdir("/kaggle/working")
# The environments and the data (some GB) go to the first of these folders that the notebook can write to.
HEAVY_CHOICES = ([os.environ["PAI_KAGGLE_HEAVY"]] if os.environ.get("PAI_KAGGLE_HEAVY") else
                 (["/kaggle/tmp/physical_ai", "/tmp/physical_ai"] if ON_KAGGLE else []) + ["pai_heavy"])
OUT = pathlib.Path("physical_ai_out")                 # the small files that the notebook keeps
START = time.time()
print(f"mode {{MODE}}, target {{TARGET}}, {{os.cpu_count()}} CPU cores, Python {{sys.version.split()[0]}} in the kernel")

sys.path.insert(0, os.path.abspath("{source}"))
from physical_ai.kaggle import harness

HEAVY = harness.heavy_folder(HEAVY_CHOICES)
ENVS = {envs}
PYTHON, VERSIONS = {{}}, {{}}
for name, spec in ENVS.items():
    lines = pathlib.Path("{source}/physical_ai/kaggle/requirements", name + ".txt").read_text().split()
    PYTHON[name] = harness.make_env(name, spec["python"], lines, HEAVY / "envs", tuple(spec["index_urls"]))
    VERSIONS[name] = harness.versions(PYTHON[name], spec["probe"])
    print("   ", ", ".join(f"{{k}} {{v}}" for k, v in VERSIONS[name].items()))
{assets}{fetch}
SIM = {{{sessions}}}
harness.register_sim(SIM)
print(f"ready after {{time.time() - START:.0f}} s")
'''

ASSET_LINES = '''
ASSETS = {assets}
for spec in ASSETS:
    if QUICK and spec.get("lfs"):
        print(f"asset {{spec['dest']}}: left out in the quick mode ({{spec['what']}})")
        continue
    harness.fetch_asset(spec, "{source}")
'''

FETCH_LINES = '''
FETCH = {fetch}
for lesson, env, code in FETCH:
    print(f"{{lesson}}: download with fetch.py")
    exit_code, seconds, _ = harness.sh([PYTHON[env], "-c", code], cwd="{source}",
                                       env=harness.child_env(HEAVY / "data"), tail=8)
    print(f"    exit {{exit_code}} in {{seconds:.0f}} s")
'''

APPENDIX = """
## Appendix: checks

Everything above called the lesson code directly. This appendix runs each lesson the way the repository runs it:
its `run.py` script and its test suite, in the same pinned environments, followed by a comparison of every number
with the `results.json` that the repository holds for that lesson. On a 4-core Kaggle CPU it takes a few minutes.

Each committed value lands in one class. `exact` values are equal. `close` floats differ by less than 1e-9 of their
size. `machine` values are wall times or rates, which depend on the computer. `known` values differ for a reason that
the line under the lesson names, and `missing` values need a part that a CPU notebook cannot run. A value in the class
`different` would be a real disagreement; the last cell fails if a run or a test fails.
"""

APPENDIX_START = '''
for session in SIM.values():                          # the story processes are done: free their memory
    session.close()
ROWS, DIFFS = [], []
'''

LESSON_CELL = '''
row = harness.run_lesson("{source}", "{lesson}", PYTHON["{env}"], quick=QUICK, target=TARGET,
                         data=HEAVY / "data", logs=OUT / "logs")
diff = harness.compare("{reference}/{lesson}/results.json", row["results"], known={known!r})
ROWS.append(row)
DIFFS.append(diff)
harness.show(row, diff)
'''

SUMMARY_CELL = '''
import shutil

payload = harness.report("{slug}", MODE, ROWS, DIFFS, VERSIONS, OUT / "comparison.json", time.time() - START)
for row in ROWS:                                      # keep the new results.json and the figures of each lesson
    target = OUT / row["lesson"]
    target.mkdir(parents=True, exist_ok=True)
    for file in pathlib.Path(row["figures"]).glob("*"):
        if file.is_file() and file.suffix in (".json", ".png", ".gif"):
            shutil.copy2(file, target / file.name)
if not KEEP_ASSETS:
    shutil.rmtree(pathlib.Path("{source}") / "third_party", ignore_errors=True)
assert payload["all_runs_and_tests_passed"], "a run or a test failed: see the table and physical_ai_out/logs/"
'''

REPOSITORY = "https://github.com/anatolicvs/intelligentmachinevision"


def credits_cell(slug: str) -> str:
    spec = NOTEBOOKS[slug]
    numbers = ", ".join(LESSONS[name]["number"] for name in spec["lessons"])
    rows = [(f"`{ASSETS[a]['url'][19:-4]}`, commit `{ASSETS[a]['commit'][:7]}` (GitHub)", ASSETS[a]["license"],
             f"{ASSETS[a]['what']}; copyright: {ASSETS[a]['holder']}") for a in spec["assets"]]
    for lesson, _, _ in spec["fetch"]:
        rows += DATA_ROWS[lesson]
    downloads = ("\n\nThe notebook downloads these files at pinned commits and checks each one against a hash. "
                 "They are not part of the notebook, and the last cell deletes them.\n\n"
                 "| Source | License | Content |\n|---|---|---|\n"
                 + "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows)) if rows else ""
    limits = "\n".join(f"| {LIMITS[k][0]} | {LIMITS[k][1]} |" for k in NOTEBOOK_LIMITS[slug])
    return f"""
## Credits, license and limits

This notebook runs lessons {numbers} of the folder [`physical_ai/`]({REPOSITORY}/tree/main/physical_ai) of the
repository [intelligentmachinevision]({REPOSITORY}). The lessons restate ideas of the NVIDIA Physical AI learning
paths in their own words; the notebook holds no text, code or figure of those pages.

| Item | Value |
|---|---|
| License of the code | Apache-2.0 |
| Tools | {spec['tools']} |
| Machine | A Kaggle CPU machine with 4 cores; the notebook asks for no accelerator |{downloads}

| Not in this notebook | Reason |
|---|---|
{limits}
"""


def py_string(text: str) -> str:
    """A Python literal of `text` that a reader can still read: a raw triple-quoted string where possible."""
    import ast
    for quote in ("'''", '"""'):
        if quote not in text and not text.endswith("\\") and "\r" not in text:
            literal = f"r{quote}{text}{quote}"
            break
    else:
        literal = repr(text)
    assert ast.literal_eval(literal) == text
    return literal


def public_text(source: str) -> str:
    """The text of a carried repository file in its public form.

    The private repository's export tool (tools/public_export.py) removes each statement that points to a private
    folder before a file goes public. The notebook applies the same rule to the files it carries, so the hidden
    FILES cell names no private folder and its hash still holds after the export. The public copy has no export tool
    and needs none: its files are already in that form.
    """
    text = (REPO / source).read_text(encoding="utf-8")
    tool = REPO / "tools" / "public_export.py"
    if not tool.is_file():
        return text
    if str(tool.parent) not in sys.path:
        sys.path.insert(0, str(tool.parent))
    import public_export
    rules = public_export.load_rules(require_private=False)
    ptr = public_export.Pointers(public_export.digest_names(REPO), rules.pointer_replace)
    return public_export.clean_pointers(source, text, ptr)


def files_cell(slug: str) -> str:
    import hashlib
    files = [(target, public_text(source)) for target, source in carried(slug)]
    digest = hashlib.sha256("".join(t for t, _ in files).encode() + "".join(x for _, x in files).encode()).hexdigest()
    entries = "\n".join(f"    {target!r}: {py_string(text)}," for target, text in files)
    return FILES_CELL.format(entries=entries, digest=digest, source=SOURCE, reference=REFERENCE)


def setup_cell(slug: str) -> str:
    spec = NOTEBOOKS[slug]
    envs = envs_of(slug)
    assets = ""
    if spec["assets"]:
        keys = ("url", "commit", "dest", "patterns", "lfs", "what")
        assets = ASSET_LINES.format(source=SOURCE, assets=_literal([{k: ASSETS[a][k] for k in keys}
                                                                    for a in spec["assets"]]))
    fetch = FETCH_LINES.format(source=SOURCE, fetch=_literal([list(f) for f in spec["fetch"]])) if spec["fetch"] else ""
    sessions = ", ".join(f'"{SIM_NAMES[e]}": harness.Session("{SIM_NAMES[e]}", PYTHON["{e}"], "{SOURCE}", '
                         f'HEAVY / "data", OUT / "shown", TARGET)' for e in envs)
    return SETUP.format(mode=spec["default_mode"], source=SOURCE, envs=json.dumps({e: ENVS[e] for e in envs}, indent=4),
                        assets=assets, fetch=fetch, sessions=sessions)


def setup_note(slug: str) -> str:
    spec = NOTEBOOKS[slug]
    envs = envs_of(slug)
    if len(envs) > 1:
        holds = "two separate Pythons (" + ", and ".join(f"{SIM_HOLDS[e]}, for `%%sim {SIM_NAMES[e]}`"
                                                          for e in envs) + ")"
    else:
        holds = "a separate " + SIM_HOLDS[envs[0]]
    things = [ASSETS[a]["what"] for a in spec["assets"]] + [row[2] for lesson, _, _ in spec["fetch"]
                                                             for row in DATA_ROWS[lesson][:1]]
    fetches = (" and downloads the open files that the lessons read: " + "; ".join(things)) if things else ""
    magics = " or ".join(f"`%%sim {SIM_NAMES[e]}`" for e in envs)
    that = "the matching separate Python" if len(envs) > 1 else "that separate Python"
    return SETUP_NOTE.format(holds=holds, fetches=fetches, magics=magics, that=that)


def cells(slug: str) -> list[tuple[str, str]]:
    """(kind, text) of each cell. Kinds: markdown, code, hidden (code with hidden input and output), helper (code
    with hidden input)."""
    spec = NOTEBOOKS[slug]
    module = story(slug)
    out: list[tuple[str, str]] = [("markdown", f"# {module.TITLE}\n{module.INTRO}"),
                                  ("markdown", setup_note(slug)),
                                  ("hidden", files_cell(slug)),
                                  ("hidden", setup_cell(slug))]
    for kind, *rest in module.CELLS:
        if kind in ("sim", "helper"):                  # helper: a %%sim cell with hidden code and visible output
            env, text = rest
            out.append(("code" if kind == "sim" else "helper", f"%%sim {SIM_NAMES[env]}\n" + text.strip("\n")))
        else:
            out.append((kind, rest[0]))
    out.append(("markdown", APPENDIX))
    out.append(("code", APPENDIX_START))
    for lesson in spec["lessons"]:
        info = LESSONS[lesson]
        out.append(("markdown", f"### Lesson {info['number']}: {info['title']}\n\n{info['note']}"))
        out.append(("code", LESSON_CELL.format(source=SOURCE, reference=REFERENCE, lesson=lesson, env=info["env"],
                                               known=info["known"])))
    out.append(("code", SUMMARY_CELL.format(slug=slug, source=SOURCE)))
    out.append(("markdown", credits_cell(slug)))
    return [(kind, text.strip("\n")) for kind, text in out]


def _literal(value) -> str:
    """A Python literal of a JSON-like value (True and False, not true and false)."""
    return json.dumps(value, indent=4).replace(": true", ": True").replace(": false", ": False")


def build(slug: str) -> dict:
    """The notebook as a dict in the nbformat 4 form."""
    out = []
    for index, (kind, text) in enumerate(cells(slug)):
        cell = {"cell_type": "markdown" if kind == "markdown" else "code", "metadata": {}, "id": f"cell-{index:03d}",
                "source": text.splitlines(keepends=True)}
        if kind != "markdown":
            cell.update(outputs=[], execution_count=None)
        if kind == "hidden":
            cell["metadata"] = {"jupyter": {"source_hidden": True, "outputs_hidden": True},
                                "_kg_hide-input": True, "_kg_hide-output": True}
        elif kind == "helper":
            cell["metadata"] = {"jupyter": {"source_hidden": True}, "_kg_hide-input": True}
        out.append(cell)
    return {"cells": out,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def text_of(notebook: dict) -> str:
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def notebook_path(slug: str) -> pathlib.Path:
    return HERE / NOTEBOOKS[slug]["file"]


def carried_in(notebook: dict) -> dict[str, str]:
    """{path: text} of the FILES cell of a notebook."""
    import ast
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and "\nFILES = {" in source:
            tree = ast.parse(source)
            node = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "FILES")
            return ast.literal_eval(node.value)
    return {}


def stale_files(slug: str) -> list[str]:
    """Files whose entry in the FILES cell differs from the public form of the repository file, and files that the
    notebook lacks."""
    path = notebook_path(slug)
    if not path.is_file():
        return [f"{path.name} is missing"]
    wanted = dict(carried(slug))
    stale = []
    for target, text in carried_in(json.loads(path.read_text(encoding="utf-8"))).items():
        origin = wanted.pop(target, None)
        if origin is None or text != public_text(origin):
            stale.append(target)
    return stale + sorted(wanted)


def metadata(slug: str) -> dict:
    """kernel-metadata.json of the Kaggle CLI: a public notebook on a CPU machine with internet."""
    spec = NOTEBOOKS[slug]
    return {"id": f"{OWNER}/{slug}", "title": spec["kaggle_title"], "code_file": spec["file"], "language": "python",
            "kernel_type": "notebook", "is_private": "false", "enable_gpu": "false", "enable_tpu": "false",
            "enable_internet": "true", "machine_shape": "", "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [], "model_sources": []}


def stage(folder: pathlib.Path, slugs: list[str] | None = None) -> list[pathlib.Path]:
    """Write FOLDER/SLUG/ with the notebook and kernel-metadata.json for each notebook (or each of `slugs`)."""
    out = []
    for slug in slugs or NOTEBOOKS:
        target = folder / slug
        target.mkdir(parents=True, exist_ok=True)
        (target / NOTEBOOKS[slug]["file"]).write_text(text_of(build(slug)), encoding="utf-8")
        (target / "kernel-metadata.json").write_text(json.dumps(metadata(slug), indent=2) + "\n", encoding="utf-8")
        out.append(target)
    return out


def file_table() -> list[dict]:
    """One row for each carried file: tracked in git, in the course list of NOTICE, and the notebooks that hold it."""
    notice = (REPO / "NOTICE").read_text(encoding="utf-8")
    course = notice[notice.index("Course base files (item 1):"):] if "Course base files (item 1):" in notice else ""
    course_files = {line.strip() for line in course.splitlines()}
    tracked = set(subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True).stdout.split("\n"))
    rows: dict[str, dict] = {}
    for slug in NOTEBOOKS:
        for _, source in carried(slug):
            row = rows.setdefault(source, {"file": source, "tracked": source in tracked,
                                           "course_list": source in course_files, "notebooks": []})
            row["notebooks"].append(NOTEBOOKS[slug]["path"])
    return [rows[key] for key in sorted(rows)]


def collect(runs: pathlib.Path) -> dict:
    """Read RUNS/physical_ai_<name>_<mode>_<tag>/physical_ai_out/comparison.json of each proof run."""
    import re
    rows = []
    for file in sorted(runs.glob("physical_ai_*/physical_ai_out/comparison.json")):
        m = re.fullmatch(r"physical_ai_(.+)_(full|quick)_(\w+)", file.parents[1].name)
        if not m:
            continue
        payload = json.loads(file.read_text(encoding="utf-8"))
        rows.append({"file": f"physical_ai_{m.group(1)}.ipynb", "machine": m.group(3), **payload})
    return {"note": "Headless runs of the notebooks in empty folders (slurms/kaggle_physical_ai.sh). "
                    "comparison: each value of the committed results.json against the value of the run.",
            "classes": {"exact": "equal", "close": "a float within 1e-9 of its size",
                        "machine": "a wall time or a rate",
                        "known": "a difference with a cause that the lesson text names", "different": "another value",
                        "missing": "the run did not produce the key"},
            "runs": rows}


def proof_table() -> str:
    """The Markdown rows of the README proof table, from proof.json."""
    data = json.loads((HERE / "proof.json").read_text(encoding="utf-8"))
    lines = ["| Notebook | Machine | Mode | Lesson | `run.py` | Tests: passed, skipped, failed | Time of the tests "
             "| Values | Exact | Close | Machine | Known | Different | Missing |", "|" + "---|" * 14]
    for run in data["runs"]:
        for row in run["lessons"]:
            t, c = row["tests"], row["comparison"]
            lines.append(f"| `{run['file'][12:-6]}` | {run['machine']} | {run['mode']} | {row['lesson'][6:8]} "
                         f"| {row['run']['seconds']} s | {t['passed']}, {t['skipped']}, {t['failed']} "
                         f"| {t['seconds']} s | {c['values']} | {c['exact']} | {c['close']} | {c['machine']} "
                         f"| {c.get('known', 0)} | {c['different']} | {c['missing']} |")
    return "\n".join(lines)


def time_table() -> str:
    """The Markdown rows of the README time table, from proof.json."""
    data = json.loads((HERE / "proof.json").read_text(encoding="utf-8"))
    lines = ["| Notebook | Machine | CPU | Mode | Total time | Runs and tests passed |", "|---|---|---|---|---|---|"]
    for run in data["runs"]:
        lines.append(f"| `{run['file'][12:-6]}` | {run['machine']} | {run['cpu']} | {run['mode']} "
                     f"| {run['seconds']} s | {'yes' if run['all_runs_and_tests_passed'] else 'no'} |")
    return "\n".join(lines)


def _span(values: list, unit: str = "") -> str:
    """One number, or the range of the numbers of several machines."""
    low, high = min(values), max(values)
    return f"{low}{unit}" if low == high else f"{low}{unit} to {high}{unit}"


def overview_table() -> str:
    """The Markdown rows of the README overview table: one row for each numbered lesson, numbers from proof.json."""
    data = json.loads((HERE / "proof.json").read_text(encoding="utf-8"))
    full = [r for r in data["runs"] if r["mode"] == "full"]
    home = {name: slug for slug, spec in NOTEBOOKS.items() for name in spec["lessons"]}
    lines = ["| # | Lesson | Notebook | Kaggle slug | Accelerator | Default run time of the notebook "
             "| Proof: values of `results.json` in the full mode |", "|" + "---|" * 7]
    for folder in sorted(p.name for p in ROOT.glob("lesson[0-9][0-9]_*") if p.is_dir()):
        if folder not in home:
            lines.append(f'| {folder[6:8]} | `{folder}` | none | none | none | none | See "Not on Kaggle". |')
            continue
        slug = home[folder]
        spec, meta = NOTEBOOKS[slug], metadata(slug)
        runs = [r for r in full if r["file"] == spec["file"]]
        counts = [next(row["comparison"] for row in r["lessons"] if row["lesson"] == folder) for r in runs]
        parts = [f"{_span([c.get(k, 0) for c in counts])} {k}"
                 for k in ("exact", "close", "machine", "known", "different", "missing")
                 if any(c.get(k, 0) for c in counts)]
        accelerator = "GPU" if meta["enable_gpu"] == "true" else "TPU" if meta["enable_tpu"] == "true" else "none"
        lines.append(f"| {folder[6:8]} | `{folder}` | `{spec['file']}` | `{slug}` | {accelerator} "
                     f"| {_span([round(r['seconds']) for r in runs], ' s')} "
                     f"| {_span([c['values'] for c in counts])} values: {', '.join(parts)} |")
    return "\n".join(lines)


README_TABLES = {"overview": overview_table, "proof": lambda: time_table() + "\n\n" + proof_table()}


def write_readme() -> None:
    """Put the tables of proof.json between their two marker comments of the README."""
    path = HERE / "README.md"
    text = path.read_text(encoding="utf-8")
    for name, table in README_TABLES.items():
        start, end = f"<!-- {name} tables of proof.json: start -->", f"<!-- {name} tables of proof.json: end -->"
        a, z = text.index(start) + len(start), text.index(end)
        text = text[:a] + "\n" + table() + "\n" + text[z:]
    path.write_text(text, encoding="utf-8")


def markdown() -> str:
    """All text cells of all notebooks, for the documentation linters."""
    parts = []
    for slug in NOTEBOOKS:
        parts += [text for kind, text in cells(slug) if kind == "markdown"]
    return "\n\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 when a notebook differs from a new build")
    parser.add_argument("--markdown", help="write the text cells to this file")
    parser.add_argument("--stage", help="write a Kaggle folder for each notebook below this folder")
    parser.add_argument("--files", action="store_true", help="print the table of the carried files")
    parser.add_argument("--collect", help="read the proof runs below this folder and write proof.json")
    parser.add_argument("--tables", action="store_true", help="print the README tables of proof.json")
    parser.add_argument("--readme", action="store_true", help="write the tables of proof.json into the README")
    parser.add_argument("--only", help="build or stage only this notebook: a slug or a short name such as p2_newton")
    args = parser.parse_args(argv)
    slugs = [slug for slug, spec in NOTEBOOKS.items()
             if not args.only or args.only in (slug, spec["file"][len("physical_ai_"):-len(".ipynb")])]
    if not slugs:
        parser.error(f"no notebook {args.only!r}")
    if args.collect:
        payload = collect(pathlib.Path(args.collect))
        (HERE / "proof.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        print(f"wrote physical_ai/kaggle/proof.json: {len(payload['runs'])} runs")
        return 0
    if args.tables:
        print("\n\n".join(table() for table in README_TABLES.values()))
        return 0
    if args.readme:
        write_readme()
        print("wrote the tables of proof.json into physical_ai/kaggle/README.md")
        return 0
    if args.markdown:
        pathlib.Path(args.markdown).write_text(markdown(), encoding="utf-8")
        return 0
    if args.files:
        for row in file_table():
            print(f"{row['file']:62s} tracked={row['tracked']!s:5s} course_list={row['course_list']!s:5s} "
                  f"{','.join(row['notebooks'])}")
        return 0
    if args.stage:
        for target in stage(pathlib.Path(args.stage), slugs):
            print(f"staged {target.name}")
        return 0
    old = []
    for slug in slugs:
        text, path = text_of(build(slug)), notebook_path(slug)
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                old.append(path.name)
        else:
            path.write_text(text, encoding="utf-8")
            code = sum(c["cell_type"] == "code" for c in json.loads(text)["cells"])
            print(f"wrote {path.relative_to(REPO)}: {len(json.loads(text)['cells'])} cells, {code} code cells, "
                  f"{len(text) / 1e3:.0f} kB")
    if old:
        print("old notebooks: " + ", ".join(old) + "; run python -m physical_ai.kaggle.build_notebooks")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
