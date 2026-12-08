"""Builds the Kaggle notebooks of physical_ai/ from the lesson files (ours).

Each notebook carries its lesson files in `%%writefile` cells, so it runs without a clone of this repository.
It makes a Python environment with pinned versions, runs `run.py` and the tests of each lesson, and compares
each number with the committed `results.json`. Run from the repository root:

    pixi run --frozen -e pora python -m physical_ai.kaggle.build_notebooks                  # writes the notebooks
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
         "physical_ai/kaggle/__init__.py", "physical_ai/kaggle/harness.py")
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

LESSONS = {
    "lesson01_usd_stage": {
        "env": "newton", "number": "01", "title": "A USD number has no unit until the stage says so",
        "text": """
A USD file stores plain numbers. The stage metadata `metersPerUnit` and `upAxis` give them a unit and a direction.
`run.py` reads one cube of 120 units under four stage settings. It resolves 24 references between unit systems.
It diagnoses five broken scenes, and it scans the metadata of the 70 RoboLab scene files.
""", "known": None},
    "lesson02_usd_assets": {
        "env": "newton", "number": "02", "title": "The strongest opinion wins, and payloads and instances keep a stage small",
        "text": """
A stage composes many layers. For each attribute, the strongest layer wins.
`run.py` checks our layer order against OpenUSD on random layer trees. It loads a line of 5 stations as payloads.
It counts the prims of a 51-prim prop for 1 to 1000 copies, with and without instances.
""", "known": None},
    "lesson03_frames": {
        "env": "newton", "number": "03", "title": "Four numbers of a rotation mean nothing without their order",
        "text": """
A quaternion has two common orders, `wxyz` and `xyzw`. A wrong order gives a valid but different rotation.
`run.py` reads the same tuples in both orders. It compares our products with MuJoCo, OpenUSD and SciPy.
It shows a turn in the tool frame and in the world frame.
The Isaac Lab oracle needs a second interpreter. It does not run here, so its keys are `missing`.
""", "known": None},
    "lesson04_drop_test": {
        "env": "newton", "number": "04", "title": "Drop test: a cube falls only if the stage says so",
        "text": """
A cube falls only when the stage has a physics scene, a rigid body, a collider and a mass.
`run.py` breaks the stage in several ways and names each cause from the schemas.
It measures the fall, the impact step and the rest height in Newton and in MuJoCo.
The GPU part of the lesson records a CUDA graph. It does not run here (see the Limits table).
""", "known": None},
    "lesson05_urdf_to_usd": {
        "env": "newton", "number": "05", "title": "URDF to USD: a joint is one frame written twice",
        "text": """
A USD joint stores its frame two times: one time in each body. The two copies must agree.
`run.py` converts four robots from URDF to USD and reads each one with two importers of Newton.
It audits one correct conversion and four conversions with one fault each.
""", "known": None},
    "lesson06_joint_drives": {
        "env": "newton", "number": "06", "title": "Joint drives: a position drive is a spring, a velocity drive is a damper",
        "text": """
A joint drive applies the torque `stiffness * position error + damping * velocity error`.
`run.py` steps a wheel with three damping ratios and compares three solvers with the same gains.
It finds the largest stable gain of one explicit drive step.
""", "known": None},
    "lesson07_sensors": {
        "env": "newton", "number": "07", "title": "Sensors: a depth pixel and a lidar beam are both one ray",
        "text": """
A camera and a lidar both cast rays. Only the ray pattern and the returned value differ.
`run.py` builds the rays of a camera from its focal length and apertures.
It compares the depth image of our ray caster with Newton and with MuJoCo. It scans a room with two lidar models.
The GPU part renders up to 4096 rooms in one call. It does not run here (see the Limits table).
""", "known": None},
    "lesson08_synthetic_data": {
        "env": "pora", "number": "08", "title": "Synthetic data: check the randomizer, label from IDs, score with AP",
        "text": """
A synthetic dataset is only as good as its randomizer and its labels.
`run.py` checks the randomizer values in closed form and by Monte Carlo. It renders 50 random scenes with lesson 07.
It derives boxes, occlusion and truncation from the ID images, and it scores a detector model with average precision.
""", "known": None},
    "lesson15_catheter_twin": {
        "env": "newton", "number": "15", "title": "Catheter twin: a CT label volume becomes a closed mesh in metres",
        "text": """
A CT label volume is a grid of integers in millimetres. A simulator needs a closed mesh in metres.
`run.py` builds a phantom, extracts closed meshes and checks each volume against the voxel count.
It writes a USD stage, drops a sphere on it in Newton, and computes an X-ray image of the phantom.
The GPU part runs the X-ray kernel on a CUDA device. It does not run here (see the Limits table).
""", "known": None},
    "lesson09_grasps": {
        "env": "pora", "number": "09", "title": "A grasp is a pose in the object frame",
        "text": """
A grasp is one transform from the object frame to the gripper frame. A set of grasps reaches more object poses.
`run.py` composes the grasp frames and compares them with MuJoCo sites of the SO-101 arm.
It measures the share of random box poses that sets of 1, 3 and 5 grasps can pick.
It finds the heaviest box that the gripper holds, against the friction limit.
Known difference: `reach.ik_complete.random_found` counts solved cases. The helper seeds its random starts from Python's `hash()`.
That seed changes in each process, so the committed count came from one random seed. The notebook sets `PYTHONHASHSEED=0`.
""", "known": r"^reach\.ik_complete\.random_found$"},
    "lesson10_rl_environment": {
        "env": "pora", "number": "10", "title": "An RL environment is a fixed order of small terms",
        "text": """
One environment step is a fixed order of small terms: action, physics, termination, reward, reset, observation.
`run.py` logs this order for a toy cart-pole. It builds the reward ledger of four scripted SO-101 behaviors.
It computes return targets with a time-out for three rules, and it trains two short PPO runs on the CPU.
The Isaac Lab oracle does not run here. The time of a PPO run depends on the machine.
Known difference: the keys below `extension.ppo` hold the returns of the two PPO runs. They depend on the PyTorch build and on the CPU.
""", "known": r"^extension\.ppo\."},
    "lesson11_so101_task": {
        "env": "pora", "number": "11", "title": "The SO-101 vial task as a contract: action, observation, success",
        "text": """
A task is a contract. It fixes the meaning of an action, the content of the observation and the success rule.
`run.py` holds the SO-101 arm under zero action and compares drift and sag with closed forms.
It swaps two observation blocks and measures the effect on a scripted policy.
It computes Fisher's p and Wilson intervals for the success counts of the course.
""", "known": None},
    "lesson13_lerobot_data": {
        "env": "newton", "number": "13", "title": "The SO-101 data contract: LeRobot v3.0 layout, contract, schema diff",
        "text": """
A policy and a dataset must agree on names, shapes, units and rates. This agreement is the data contract.
`run.py` writes a synthetic LeRobot v3.0 dataset and reads the tables of five open datasets.
It checks the statistics against `meta/stats.json` and prints the schema difference between the datasets.
Two course datasets have no license tag. The notebook does not download them, so their values are `missing`.
Known difference: `download_megabytes` is smaller, because the notebook downloads five of the seven datasets.
""", "known": r"^download_megabytes$"},
    "lesson14_actuation_gap": {
        "env": "pora", "number": "14", "title": "The actuation gap: replay real SO-101 commands, fit the smooth part, model the structure",
        "text": """
A simulated servo follows a command faster and more exactly than a real one. The difference is the actuation gap.
`run.py` replays 50 logged motions of a real SO-101 arm in MuJoCo and measures lag, sag and error.
It fits a first-order actuator model for each joint and tests it on held-out motions.
Known difference: the keys `replay_check.max_error_rad_rk4_0p5ms` hold errors near 1e-10 rad. At this size the rounding of the CPU shows.
""", "known": r"^replay_check\.max_error_rad_rk4_0p5ms\."},
}

NOTEBOOKS = {
    "physical-ai-openusd-stages-frames": {
        "file": "physical_ai_p1_openusd.ipynb", "path": "P1",
        "kaggle_title": "Physical AI OpenUSD Stages Frames",          # Kaggle derives the slug from this title
        "title": "Physical AI Lessons 01 to 03: OpenUSD Stages, Assets and Frames",
        "intro": """
These three lessons rebuild ideas of the NVIDIA Physical AI learning paths with open tools.
The topics are the units of a USD stage, the composition of assets, and the order of rotation numbers.
Each lesson tests our code against a second library: OpenUSD, Newton, MuJoCo or SciPy.
""",
        "tools": "OpenUSD (`usd-core` 26.8), Newton 1.8.0, MuJoCo 3.17.0, SciPy, NumPy",
        "lessons": ["lesson01_usd_stage", "lesson02_usd_assets", "lesson03_frames"],
        "assets": ["robolab"], "extra_files": [], "fetch": [], "default_mode": "full",
    },
    "physical-ai-newton-drop-urdf-drives": {
        "file": "physical_ai_p2_newton.ipynb", "path": "P2",
        "kaggle_title": "Physical AI Newton Drop URDF Drives",          # Kaggle derives the slug from this title
        "title": "Physical AI Lessons 04 to 06: Drop Test, URDF to USD, Joint Drives",
        "intro": """
These three lessons rebuild ideas of the NVIDIA Physical AI learning paths with open tools.
The topics are the physics schemas of a USD stage, the conversion of a robot from URDF, and joint drives.
Each lesson tests our code against Newton, MuJoCo or the physics parser of OpenUSD.
""",
        "tools": "Newton 1.8.0, Warp 1.19.0, MuJoCo 3.17.0, OpenUSD (`usd-core` 26.8), NumPy",
        "lessons": ["lesson04_drop_test", "lesson05_urdf_to_usd", "lesson06_joint_drives"],
        "assets": ["lime"], "extra_files": [], "fetch": [], "default_mode": "full",
    },
    "physical-ai-sensors-synthetic-data-twin": {
        "file": "physical_ai_p3_sensors.ipynb", "path": "P3",
        "kaggle_title": "Physical AI Sensors Synthetic Data Twin",          # Kaggle derives the slug from this title
        "title": "Physical AI Lessons 07, 08 and 15: Sensors, Synthetic Data, Catheter Twin",
        "intro": """
These three lessons rebuild ideas of the NVIDIA Physical AI learning paths with open tools.
The topics are sensor rays, labels and scores of synthetic data, and a mesh from a CT volume.
Each lesson tests our code against Newton, MuJoCo, OpenUSD, SciPy, scikit-learn, Ultralytics or trimesh.
""",
        "tools": "Newton 1.8.0, Warp 1.19.0, MuJoCo, OpenUSD, scikit-image, scikit-learn, Ultralytics (test oracle), NumPy",
        "lessons": ["lesson07_sensors", "lesson08_synthetic_data", "lesson15_catheter_twin"],
        "assets": [], "extra_files": [], "fetch": [], "default_mode": "full",
    },
    "physical-ai-so101-grasps-rl-task": {
        "file": "physical_ai_p4_so101.ipynb", "path": "P4",
        "kaggle_title": "Physical AI SO101 Grasps RL Task",          # Kaggle derives the slug from this title
        "title": "Physical AI Lessons 09 to 11: Grasps, RL Environment, SO-101 Task",
        "intro": """
These three lessons rebuild ideas of the NVIDIA Physical AI learning paths with open tools.
The topics are grasp frames, the step order of a reinforcement learning environment, and the SO-101 vial task.
Each lesson tests our code against MuJoCo, SciPy or a closed form.
""",
        "tools": "MuJoCo 4.0.1 with the Menagerie SO-101 model, PyTorch 2.15.0 (CPU), SciPy, NumPy",
        "lessons": ["lesson09_grasps", "lesson10_rl_environment", "lesson11_so101_task"],
        "assets": ["so101"], "fetch": [], "default_mode": "full",
        # lesson 11 reads the Wilson interval of vla_lab; a test of lesson 10 uses the GAE of ppo_reference as its oracle
        "extra_files": ["vla/vla_lab/benchmark_stats.py", "reinforcement_learning/rl/ppo_reference.py"],
    },
    "physical-ai-so101-data-actuation-gap": {
        "file": "physical_ai_p5_so101_data.ipynb", "path": "P5",
        "kaggle_title": "Physical AI SO101 Data Actuation Gap",          # Kaggle derives the slug from this title
        "title": "Physical AI Lessons 13 and 14: LeRobot Data Contract, Actuation Gap",
        "intro": """
These two lessons rebuild ideas of the NVIDIA Physical AI learning paths with open tools.
The topics are the layout of a LeRobot v3.0 dataset and the gap between a simulated and a real servo.
The lessons read open data of the SO-101 arm: five datasets and 50 logged motions.
""",
        "tools": "PyArrow 26.0.1, MuJoCo 4.0.1 with the Menagerie SO-101 model, SciPy, NumPy",
        "lessons": ["lesson13_lerobot_data", "lesson14_actuation_gap"],
        "assets": ["so101"], "extra_files": [],
        "fetch": [("lesson13_lerobot_data", "newton", FETCH_13), ("lesson14_actuation_gap", "pora", FETCH_14)],
        "default_mode": "full",
    },
}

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

HOW_TO_RUN = """
## How to run it

| Place | Steps |
|---|---|
| Kaggle | Open the notebook, switch the internet on and select "Run All". It needs no accelerator. |
| Colab or a laptop | Open the notebook and run all cells. Linux with `git` is necessary. |
| Cluster node | `jupyter nbconvert --to notebook --execute NOTEBOOK.ipynb --output run.ipynb` |

## What the notebook does

1. It writes the lesson files to the folder `repo/`.
2. It makes a Python environment with pinned versions. The tool is `uv`.
3. It downloads the asset files at pinned commits.
4. For each lesson, it runs `run.py` and the tests in that environment.
5. It compares each number with the committed `results.json` of the lesson.

The lesson code runs in a child process. So the packages of the notebook image do not change the numbers.

| Class | Meaning |
|---|---|
| `exact` | The value is equal to the committed value. |
| `close` | A float differs by less than 1e-9 of its size. |
| `machine` | The key holds a wall time or a rate. It depends on the machine. |
| `known` | The value differs, and the lesson text names the cause. |
| `different` | The value differs. The table of the lesson shows the two values. |
| `missing` | The run did not produce the key. The lesson text gives the reason. |
"""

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


def title_cell(slug: str) -> str:
    spec = NOTEBOOKS[slug]
    numbers = ", ".join(LESSONS[name]["number"] for name in spec["lessons"])
    attribution = "; ".join(f"{ASSETS[a]['what']} of `{ASSETS[a]['url'][19:-4]}` ({ASSETS[a]['license']})"
                            for a in spec["assets"]) or "none"
    mode = spec["default_mode"]
    rows = [
        ("Lessons", f"{numbers} of the course part `physical_ai/` (path {spec['path']})"),
        ("Tools", spec["tools"]),
        ("Code", "Our own. The notebook holds no text, code or figure of the NVIDIA pages."),
        ("License of the code", "Apache-2.0"),
        ("Asset files", f"The notebook downloads them at pinned commits. Content: {attribution}"),
        ("Machine", "A CPU with 4 cores is sufficient. The notebook asks for no accelerator."),
        ("Mode", f'The default is `MODE = "{mode}"`. `MODE = "quick"` uses smaller runs and leaves the slow tests out.'),
    ]
    table = "| Item | Value |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)
    return f"# {spec['title']}\n{spec['intro']}\n{table}\n{HOW_TO_RUN}"


SETUP = '''
import os
import pathlib
import sys
import time

MODE = os.environ.get("PAI_KAGGLE_MODE", "{mode}")     # "full": the numbers of results.json; "quick": a short check
TARGET = "solution"                                   # "exercise": test your own exercise.py files
KEEP_ASSETS = False                                   # True: keep the downloaded asset files in repo/third_party/

assert MODE in ("full", "quick") and TARGET in ("solution", "exercise")
QUICK = MODE == "quick"
ON_KAGGLE = os.path.isdir("/kaggle/working")
# The environments and the data (some GB) go to the first of these folders that the notebook can write to.
HEAVY_CHOICES = ([os.environ["PAI_KAGGLE_HEAVY"]] if os.environ.get("PAI_KAGGLE_HEAVY") else
                 (["/kaggle/tmp/physical_ai", "/tmp/physical_ai"] if ON_KAGGLE else []) + ["pai_heavy"])
OUT = pathlib.Path("physical_ai_out")                 # the small files that the notebook keeps
START = time.time()
print(f"mode {{MODE}}, target {{TARGET}}, {{os.cpu_count()}} CPU cores, Python {{sys.version.split()[0]}} in the kernel")
'''

ENVIRONMENT = '''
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
'''

ASSET_CELL = '''
ASSETS = {assets}
for spec in ASSETS:
    if QUICK and spec.get("lfs"):
        print(f"asset {{spec['dest']}}: left out in the quick mode ({{spec['what']}})")
        continue
    harness.fetch_asset(spec, "{source}")
'''

FETCH_CELL = '''
FETCH = {fetch}
for lesson, env, code in FETCH:
    print(f"{{lesson}}: download with fetch.py")
    exit_code, seconds, _ = harness.sh([PYTHON[env], "-c", code], cwd="{source}",
                                       env=harness.child_env(HEAVY / "data"), tail=8)
    print(f"    exit {{exit_code}} in {{seconds:.0f}} s")
'''

LESSON_CELL = '''
row = harness.run_lesson("{source}", "{lesson}", PYTHON["{env}"], quick=QUICK, target=TARGET,
                         data=HEAVY / "data", logs=OUT / "logs")
diff = harness.compare("{reference}/{lesson}/results.json", row["results"], known={known!r})
ROWS.append(row)
DIFFS.append(diff)
harness.show(row, diff)
'''

FIGURES_CELL = '''
from IPython.display import Image, display

for picture in sorted(pathlib.Path(ROWS[-1]["figures"]).glob("*.png")):
    print(picture.name)
    display(Image(filename=str(picture), width=820))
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


def cells(slug: str) -> list[tuple[str, str]]:
    spec = NOTEBOOKS[slug]
    envs = sorted({LESSONS[name]["env"] for name in spec["lessons"]})
    out: list[tuple[str, str]] = [("markdown", title_cell(slug)),
                                  ("code", SETUP.format(mode=spec["default_mode"]))]
    out.append(("markdown", f"""
## 1. The lesson files

The next cells write the files of the lessons to `{SOURCE}/`. Each cell is equal to one file of the repository.
The cells below `{REFERENCE}/` hold the committed `results.json` of each lesson.
All files are our own work under the Apache-2.0 license.
"""))
    files = carried(slug)
    folders = sorted({pathlib.PurePosixPath(target).parent.as_posix() for target, _ in files})
    out.append(("code", f"FOLDERS = {json.dumps(folders, indent=4)}\nfor folder in FOLDERS:\n"
                        "    os.makedirs(folder, exist_ok=True)\nprint(len(FOLDERS), \"folders\")"))
    for target, source in files:
        out.append(("code", f"%%writefile {target}\n" + (REPO / source).read_text(encoding="utf-8")))
    out.append(("markdown", """
## 2. The Python environment

`uv` makes one environment for each Python version that the lessons use. Each package has a pinned version.
The first run downloads the packages. A second run finds the environment and installs nothing.
"""))
    out.append(("code", ENVIRONMENT.format(source=SOURCE, envs=json.dumps({e: ENVS[e] for e in envs}, indent=4))))
    section = 3
    if spec["assets"] or spec["fetch"]:
        rows = [(f"`{ASSETS[a]['url'][19:-4]}`, commit `{ASSETS[a]['commit'][:7]}` (GitHub)", ASSETS[a]["license"],
                 f"{ASSETS[a]['what']}; copyright: {ASSETS[a]['holder']}") for a in spec["assets"]]
        for lesson, _, _ in spec["fetch"]:
            rows += DATA_ROWS[lesson]
        table = "| Source | License | Content |\n|---|---|---|\n" + "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows)
        out.append(("markdown", f"""
## {section}. The asset files

The notebook downloads these files at pinned commits. It checks each download against a hash.
The files are not part of the notebook. The last cell deletes the files below `{SOURCE}/third_party/`.

{table}
"""))
        if spec["assets"]:
            keys = ("url", "commit", "dest", "patterns", "lfs", "what")
            assets = [{k: ASSETS[a][k] for k in keys} for a in spec["assets"]]
            out.append(("code", ASSET_CELL.format(source=SOURCE, assets=_literal(assets))))
        if spec["fetch"]:
            out.append(("code", FETCH_CELL.format(source=SOURCE, fetch=_literal([list(f) for f in spec["fetch"]]))))
        section += 1
    out.append(("code", "ROWS, DIFFS = [], []"))
    for lesson in spec["lessons"]:
        info = LESSONS[lesson]
        out.append(("markdown", f"## {section}. Lesson {info['number']}: {info['title']}\n{info['text']}"))
        out.append(("code", LESSON_CELL.format(source=SOURCE, reference=REFERENCE, lesson=lesson, env=info["env"],
                                               known=info["known"])))
        out.append(("code", FIGURES_CELL))
        section += 1
    limits = "| Not in this notebook | Reason |\n|---|---|\n" + "\n".join(
        f"| {LIMITS[k][0]} | {LIMITS[k][1]} |" for k in NOTEBOOK_LIMITS[slug])
    out.append(("markdown", f"""
## {section}. Summary

The next cell prints one row for each lesson and writes `physical_ai_out/comparison.json`.
It copies the new `results.json` and the figures of each lesson to `physical_ai_out/`.
The cell fails when a run or a test fails.

### Limits

{limits}
"""))
    out.append(("code", SUMMARY_CELL.format(slug=slug, source=SOURCE)))
    return [(kind, text if text.startswith("%%writefile") else text.strip("\n")) for kind, text in out]


def _literal(value) -> str:
    """A Python literal of a JSON-like value (True and False, not true and false)."""
    return json.dumps(value, indent=4).replace(": true", ": True").replace(": false", ": False")


def build(slug: str) -> dict:
    """The notebook as a dict in the nbformat 4 form."""
    out = []
    for index, (kind, text) in enumerate(cells(slug)):
        cell = {"cell_type": kind, "metadata": {}, "id": f"cell-{index:03d}",
                "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
            if text.startswith("%%writefile"):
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


def stale_files(slug: str) -> list[str]:
    """Files whose `%%writefile` cell differs from the repository file, and files that the notebook lacks."""
    path = notebook_path(slug)
    if not path.is_file():
        return [f"{path.name} is missing"]
    wanted = dict(carried(slug))
    stale = []
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and source.startswith("%%writefile"):
            head, _, body = source.partition("\n")
            target = head.split(None, 1)[1].strip()
            origin = wanted.pop(target, None)
            if origin is None or body != (REPO / origin).read_text(encoding="utf-8"):
                stale.append(target)
    return stale + sorted(wanted)


def metadata(slug: str) -> dict:
    """kernel-metadata.json of the Kaggle CLI: a public notebook on a CPU machine with internet."""
    spec = NOTEBOOKS[slug]
    return {"id": f"{OWNER}/{slug}", "title": spec["kaggle_title"], "code_file": spec["file"], "language": "python",
            "kernel_type": "notebook", "is_private": "false", "enable_gpu": "false", "enable_tpu": "false",
            "enable_internet": "true", "machine_shape": "", "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [], "model_sources": []}


def stage(folder: pathlib.Path) -> list[pathlib.Path]:
    """Write FOLDER/SLUG/ with the notebook and kernel-metadata.json for each notebook."""
    out = []
    for slug in NOTEBOOKS:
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
    args = parser.parse_args(argv)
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
        for target in stage(pathlib.Path(args.stage)):
            print(f"staged {target.name}")
        return 0
    old = []
    for slug in NOTEBOOKS:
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
