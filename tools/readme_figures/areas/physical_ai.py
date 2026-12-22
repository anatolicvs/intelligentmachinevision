# SPDX-License-Identifier: Apache-2.0
"""Figures of the Physical AI course: physical_ai/README.md, the Kaggle README and the lesson READMEs.

Regenerate: python3 -m tools.readme_figures all --area physical_ai
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, S, grid
from tools.readme_figures.render import Loop

PAI = "physical_ai"


def _doc(lesson: str) -> str:
    return f"{PAI}/{lesson}/README.md"


ENTRIES = [
    Entry(
        f"{PAI}/README.md",
        grid(
            "pai-lesson-loop", "The work loop of one lesson",
            "Start from an idea and a section of an NVIDIA page. The lesson README explains the idea with an "
            "analogy. You fill in exercise.py and run check.py. OPEN or FAIL sends you back to the exercise; DONE "
            "lets run.py write the figures and results.json. Then teach the idea back, check for gaps and go to the "
            "next lesson.",
            (
                S("page", "NVIDIA page", "input", "browser", "idea, section", col=0, row=0),
                S("readme", "Lesson README", "step", "book", "idea, analogy", col=1, row=0),
                S("ex", "exercise.py", "step", "exercise", "you fill in", col=2, row=0),
                S("check", "check.py", "guard", "question", "run the tests", col=3, row=0),
                S("run", "run.py", "step", "chart", "figures, results.json", col=4, row=0),
                S("teach", "Teach back", "guard", "chat", "gap check", col=5, row=0),
                S("next", "Next lesson", "step", "flag", col=6, row=0),
            ),
            (
                E("page", "readme"), E("readme", "ex"), E("ex", "check"), E("check", "run", "DONE"),
                E("run", "teach"), E("teach", "next"),
            ),
        ),
        caption="Read from left to right; the dashed arrow under the row sends an OPEN or FAIL result back to "
                "the exercise.",
        note="Mermaid block 0",
        loops=(Loop("check", "ex", "OPEN or FAIL"),),
    ),
    Entry(
        f"{PAI}/kaggle/README.md",
        grid(
            "pai-kaggle-notebook", "How a Kaggle notebook of the course is built and checked",
            "stories/NAME.py holds the text and the story code. build_notebooks.py turns it into a notebook. The "
            "hidden cells of the notebook carry the lesson files, the uv environment and the asset files. The story "
            "cells run %%sim NAME in a harness.Session and show pictures and GIFs of render.py and the lessons. The "
            "appendix runs run.py and the tests of each lesson; harness.compare checks the numbers against the "
            "committed results.json and writes physical_ai_out/comparison.json.",
            (
                S("story", "Story file", "input", "doc", "text and story code", col=0, row=0, sub2="stories/NAME.py"),
                S("build", "Build", "step", "code", "build_notebooks.py", col=1, row=0),
                S("nb", "Notebook", "step", "book", col=2, row=0),
                S("hidden", "Hidden cells", "step", "lock", "lesson files, uv, assets", col=3, row=0),
                S("cells", "Story cells", "step", "terminal", "%%sim NAME", col=4, row=0, sub2="harness.Session"),
                S("pics", "Pictures, GIFs", "data", "film", "render.py, the lessons", col=5, row=0),
                S("app", "Appendix", "step", "cube_check", "run.py, lesson tests", col=4, row=1),
                S("cmp", "Compare", "guard", "shield", "with results.json", col=5, row=1, sub2="harness.compare"),
                S("json", "comparison.json", "data", "database", "physical_ai_out/", col=6, row=1),
            ),
            (
                E("story", "build"), E("build", "nb"), E("nb", "hidden"), E("hidden", "cells"),
                E("cells", "pics"), E("hidden", "app"), E("app", "cmp"), E("cmp", "json"),
            ),
        ),
        caption="Read from left to right: the hidden cells feed the story cells (top row) and the appendix that "
                "checks each number (lower row).",
        note="Mermaid block 0",
    ),
    Entry(
        _doc("lesson00_setup"),
        grid(
            "pai-l00-records", "Lesson 00: records of an environment and of a run",
            "The host (Python, glibc) decides in Ex 3 which wheels install, and that decides what can go into an "
            "environment (pora, newton, ros, pai). Ex 1 makes a record of an environment from pixi.lock and the "
            "environment. Ex 2 makes a record of a run from the environment and the device (cpu or cuda:0). Both "
            "records end as a number in results.json.",
            (
                S("lock", "pixi.lock", "data", "doc", col=2, row=0),
                S("host", "Host", "input", "server", "Python, glibc", col=0, row=1),
                S("wheels", "Ex 3", "step", "search", "which wheels install", col=1, row=1),
                S("env", "Environment", "step", "box", "pora, newton, ros, pai", col=2, row=1),
                S("dev", "Device", "input", "cpu", "cpu or cuda:0", col=2, row=2),
                S("r1", "Ex 1", "step", "doc", "record of an environment", col=3, row=0),
                S("r2", "Ex 2", "step", "terminal", "record of a run", col=3, row=2),
                S("num", "Number", "data", "database", "in results.json", col=4, row=1),
            ),
            (
                E("host", "wheels"), E("wheels", "env", "decides"), E("lock", "r1"), E("env", "r1"),
                E("env", "r2"), E("dev", "r2"), E("r1", "num"), E("r2", "num"),
            ),
            pitch=270,
        ),
        caption="Read from left to right: Ex 3 decides what can go into an environment; Ex 1 and Ex 2 record "
                "the environment and the run as numbers.",
        note="Mermaid block 0",
    ),
    Entry(
        _doc("lesson01_usd_stage"),
        grid(
            "pai-l01-units", "Lesson 01: from bare numbers to a metric size",
            "A USD file holds bare numbers. The stage metadata metersPerUnit and upAxis turn them into a metric "
            "size in metres (Ex 1). An asset file with its own units and up axis enters through a reference on a "
            "prim; the unitsResolve ops of Ex 2 bring it to the same metric size. Ex 3 compares the size with the "
            "expected size and names the cause: ok, units, up axis or stage units.",
            (
                S("file", "File", "input", "doc", "bare numbers", col=0, row=0),
                S("meta", "Stage metadata", "step", "tags", "metersPerUnit, upAxis", col=1, row=0),
                S("size", "Metric size", "data", "ruler", "in metres", col=2, row=0),
                S("cause", "Cause or ok", "guard", "search", "units, up axis, stage units", col=3, row=0),
                S("asset", "Asset file", "input", "box", "own units, own up axis", col=0, row=1),
                S("prim", "Referencing prim", "step", "layers", col=1, row=1),
            ),
            (
                E("file", "meta"), E("meta", "size", "Ex 1"), E("size", "cause", "Ex 3: compare"),
                E("asset", "prim", "reference"),
            ),
            pitch=290,
        ),
        caption="Read the top row from left to right; the lower row reaches the same metric size through the "
                "unitsResolve ops of Ex 2.",
        note="Mermaid block 0",
        loops=(Loop("prim", "size", "Ex 2: unitsResolve ops", dashed=False, via="above"),),
    ),
    Entry(
        _doc("lesson02_usd_assets"),
        grid(
            "pai-l02-layers", "Lesson 02: the layer stack from the strongest to the weakest",
            "The session layer is the strongest, then the app layer with your edits, then the protected source "
            "file, then its sublayers (the first listed is the first), then references and payloads. From them "
            "a variant composes one choice, and instances share one prototype. Ex 1 shows that the strongest "
            "layer wins each value. Ex 2 shows that payloads load on request into a load set. Ex 3 shows that the "
            "prim count grows with n, not with n times P.",
            (
                S("session", "Session layer", "input", "layers", col=0, row=0),
                S("app", "App layer", "step", "exercise", "your edits", col=1, row=0),
                S("src", "Source file", "step", "lock", "protected", col=2, row=0),
                S("sub", "Sublayers", "step", "stack", "first listed first", col=3, row=0),
                S("ref", "References", "step", "file_out", "and payloads", col=4, row=0),
                S("var", "Variant", "step", "tags", "one choice composes", col=5, row=0),
                S("inst", "Instances", "step", "box", "one shared prototype", col=5, row=1),
                S("count", "Prim count", "data", "chart", "grows with n, not n times P", col=6, row=1),
                S("load", "Load set", "data", "database", "Ex 2: load on request", col=5, row=2),
            ),
            (
                E("session", "app", "Ex 1"), E("app", "src"), E("src", "sub"), E("sub", "ref"),
                E("ref", "var"), E("ref", "inst"), E("ref", "load", dashed=True),
                E("inst", "count", "Ex 3", dashed=True),
            ),
            margin=150,
        ),
        caption="Read from the strongest layer on the left to the weakest on the right; the dashed arrows lead "
                "to the results of Ex 2 and Ex 3.",
        note="Mermaid block 0",
    ),
    Entry(
        _doc("lesson03_frames"),
        grid(
            "pai-l03-questions", "Lesson 03: three questions before a rotation means something",
            "Numbers on a page need three answers. Is the scalar first or last? Ex 1 answers it and gives the "
            "quaternion w, x, y, z. Which angle turns first? Ex 2 answers it and gives the rotation matrix, which "
            "the quaternion also gives. Own frame or world frame? Ex 3 answers it and gives the pose, T D or D T.",
            (
                S("nums", "Numbers", "input", "doc", "on a page", col=0, row=1),
                S("c1", "Scalar first?", "guard", "question", "or last", col=1, row=0),
                S("q", "Quaternion", "step", "formula", "w, x, y, z", col=2, row=0),
                S("c2", "Which angle first?", "guard", "question", "turn order", col=1, row=1),
                S("rot", "Rotation matrix", "step", "matrix", col=2, row=1),
                S("c3", "Own or world?", "guard", "question", "frame of the product", col=3, row=1),
                S("pose", "Pose", "step", "axes", "T D or D T", col=4, row=1),
            ),
            (
                E("nums", "c1"), E("nums", "c2"), E("c1", "q", "Ex 1"), E("c2", "rot", "Ex 2"),
                E("rot", "c3"), E("c3", "pose", "Ex 3"),
            ),
            pitch=270,
        ),
        caption="Read from left to right; the vertical arrow shows that the quaternion also gives the rotation "
                "matrix.",
        note="Mermaid block 0",
        loops=(Loop("q", "rot", dashed=False),),
    ),
    Entry(
        _doc("lesson04_drop_test"),
        grid(
            "pai-l04-drop-test", "Lesson 04: the drop test from a stage to the Euler check",
            "A stage holds prims and schemas. Ex 1 writes a stage_report and diagnoses the first missing part. "
            "Newton add_usd imports the stage into a model of bodies, shapes and gravity; the loop clears, "
            "collides, steps and swaps, and gives the height of the cube, which Ex 2 checks against the Euler "
            "closed form. Ex 3 reads the gravity in stage units, and to_si brings the stage to metres before the "
            "import.",
            (
                S("report", "Ex 1: report", "step", "doc", "stage_report", col=1, row=0),
                S("diag", "Diagnose", "guard", "search", "the first missing part", col=2, row=0),
                S("stage", "Stage", "input", "layers", "prims and schemas", col=0, row=1),
                S("imp", "Import", "step", "file_out", "Newton add_usd", col=1, row=1),
                S("model", "Model", "step", "box", "bodies, shapes, gravity", col=2, row=1),
                S("loop", "Loop", "step", "refresh", "clear, collide, step, swap", col=3, row=1),
                S("z", "Cube height", "data", "ruler", "over time", col=4, row=1),
                S("euler", "Ex 2", "guard", "formula", "Euler closed form", col=5, row=1),
                S("grav", "Ex 3: gravity", "step", "weight", "in stage units", col=0, row=2),
                S("si", "to_si", "step", "ruler", "the stage in metres", col=1, row=2),
            ),
            (
                E("stage", "report"), E("report", "diag"), E("stage", "imp"), E("imp", "model"),
                E("model", "loop"), E("loop", "z"), E("z", "euler"), E("grav", "si"),
            ),
        ),
        caption="Read the middle row from left to right; Ex 1 branches up, and Ex 3 brings the stage to metres "
                "before the import.",
        note="Mermaid block 0",
        loops=(Loop("stage", "grav", dashed=False), Loop("si", "imp", dashed=False, via="above")),
    ),
    Entry(
        _doc("lesson05_urdf_to_usd"),
        grid(
            "pai-l05-two-paths", "Lesson 05: one URDF file, two import paths, one audit",
            "helpers.parse_urdf reads the URDF file. Ex 1 (local_frames) and the parsed file feed Ex 2 (usd_joint, "
            "mass_spec), and helpers.convert writes a USD file that Newton add_usd imports. The same URDF file also "
            "goes straight into Newton add_urdf. Each path gives a table and poses, and Ex 3 audits the two.",
            (
                S("frames", "Ex 1: frames", "step", "axes", "local_frames", col=1, row=0),
                S("urdf", "URDF file", "input", "doc", col=0, row=1),
                S("parse", "Parse", "step", "code", "helpers.parse_urdf", col=1, row=1),
                S("joint", "Ex 2: joints", "step", "gear", "usd_joint, mass_spec", col=2, row=1),
                S("conv", "Convert", "step", "file_out", "helpers.convert: USD", col=3, row=1),
                S("nu", "Import USD", "step", "layers", "Newton add_usd", col=4, row=1),
                S("t1", "Table, poses", "data", "table", col=5, row=1),
                S("audit", "Ex 3: audit", "guard", "search", col=6, row=1),
                S("nr", "Import URDF", "step", "doc", "Newton add_urdf", col=4, row=2),
                S("t2", "Table, poses", "data", "table", col=5, row=2),
            ),
            (
                E("urdf", "parse"), E("parse", "joint"), E("frames", "joint"), E("joint", "conv"),
                E("conv", "nu"), E("nu", "t1"), E("t1", "audit"), E("urdf", "nr", bend="src"),
                E("nr", "t2"), E("t2", "audit"),
            ),
        ),
        caption="Read from left to right: the middle row converts the URDF file to USD first, the lower row "
                "imports it straight; Ex 3 audits both results.",
        note="Mermaid block 0",
    ),
    Entry(
        _doc("lesson06_joint_drives"),
        grid(
            "pai-l06-drives", "Lesson 06: one joint drive in three solvers",
            "Ex 2 (pd_gains) sets the USD drive, which counts per degree. Ex 1 (drive_si) converts it; the Newton "
            "importer reads it per radian. The rig is one SimpleRobot wheel. Featherstone steps it explicitly, "
            "MuJoCo C with an implicit damper, and XPBD as a constraint. step_metrics and velocity_step measure "
            "Featherstone and MuJoCo; the extension finds the spectral radius of Featherstone.",
            (
                S("si", "Ex 1", "step", "ruler", "drive_si", col=2, row=0),
                S("gains", "Ex 2", "input", "dial", "pd_gains", col=0, row=1),
                S("usd", "USD drive", "step", "gear", "per degree", col=1, row=1),
                S("imp", "Newton importer", "step", "file_out", "per radian", col=2, row=1),
                S("rig", "Rig", "step", "base", "one SimpleRobot wheel", col=3, row=1),
                S("fs", "Featherstone", "step", "formula", "explicit", col=4, row=0),
                S("mj", "MuJoCo C", "step", "cube_check", "implicit damper", col=4, row=1),
                S("xpbd", "XPBD", "step", "lock", "drive as a constraint", col=4, row=2),
                S("ext", "Extension", "step", "sigma", "spectral radius", col=5, row=0),
                S("met", "Step metrics", "data", "chart", "and velocity_step", col=5, row=1),
            ),
            (
                E("gains", "usd"), E("usd", "si"), E("usd", "imp"), E("imp", "rig"), E("rig", "fs"),
                E("rig", "mj"), E("rig", "xpbd"), E("fs", "ext"), E("fs", "met"), E("mj", "met"),
            ),
        ),
        caption="Read from left to right: the rig fans out to three solvers; Featherstone and MuJoCo go on to "
                "the step metrics.",
        note="Mermaid block 0",
    ),
    Entry(
        _doc("lesson07_sensors"),
        grid(
            "pai-l07-rays", "Lesson 07: a camera and a lidar share one ray cast",
            "A USD camera with a focal length and apertures gives one ray per pixel (Ex 1). Ex 2 finds the first "
            "surface of each ray in a scene of planes, spheres and boxes with visual and collider flags, and gives "
            "a depth image and a shape-index image. A lidar with beams in a plane uses the same cast with other "
            "rays (Ex 3) and gives a scan of ranges, +inf where a beam has no return.",
            (
                S("cam", "USD camera", "input", "camera", "focal length, apertures", col=0, row=0),
                S("rays", "Ex 1: rays", "step", "points", "one ray per pixel", col=1, row=0),
                S("hit", "Ex 2: first hit", "step", "bullseye", "first surface of each ray", col=2, row=0),
                S("depth", "Depth image", "data", "layers", "and shape-index image", col=3, row=0),
                S("scene", "Scene", "input", "box", "planes, spheres, boxes", col=1, row=1),
                S("lidar", "Lidar", "input", "lidar", "beams in a plane", col=1, row=2),
                S("cast", "Ex 3: same cast", "step", "bullseye", "other rays", col=2, row=2),
                S("scan", "Scan", "data", "chart", "ranges, +inf: no return", col=3, row=2),
            ),
            (
                E("cam", "rays"), E("rays", "hit"), E("scene", "hit"), E("hit", "depth"),
                E("lidar", "cast"), E("scene", "cast"), E("cast", "scan"),
            ),
            pitch=270,
        ),
        caption="Read the top row (camera) and the lower row (lidar) from left to right; the scene in the middle "
                "feeds both casts.",
        note="Mermaid block 0",
    ),
    Entry(
        _doc("lesson08_synthetic_data"),
        grid(
            "pai-l08-labels-to-map", "Lesson 08: from a randomizer to mAP",
            "A randomizer of distributions makes scenes; Ex 1 checks it before you render. The render of lesson "
            "07 gives an ID image, and Ex 2 makes the labels from the IDs: boxes, occlusion and truncation in "
            "KITTI form. A detector runs on them. Ex 3 matches its boxes and draws the PR curve; AP is an area. "
            "Ex 4 computes the other forms and sweeps the IoU threshold to give mAP.",
            (
                S("rand", "Randomizer", "input", "dice", "distributions", col=0, row=0),
                S("scenes", "Scenes", "step", "layers", "check before you render", col=1, row=0),
                S("render", "Render", "step", "camera", "lesson 07: ID image", col=2, row=0),
                S("labels", "Labels from IDs", "data", "tags", "boxes, occlusion, truncation", col=3, row=0,
                  sub2="KITTI"),
                S("det", "Detector", "step", "eye", col=4, row=0),
                S("ap", "AP", "step", "chart", "match, PR curve: an area", col=5, row=0),
                S("map", "mAP", "step", "chart", "other forms, IoU sweep", col=6, row=0),
            ),
            (
                E("rand", "scenes", "Ex 1"), E("scenes", "render"), E("render", "labels", "Ex 2"),
                E("labels", "det"), E("det", "ap", "Ex 3"), E("ap", "map", "Ex 4"),
            ),
        ),
        caption="Read from left to right; each label on an arrow names the exercise of that step.",
        note="Mermaid block 0",
    ),
    Entry(
        _doc("lesson09_grasps"),
        grid(
            "pai-l09-grasp", "Lesson 09: from a grasp set to a pick",
            "A grasp set holds tool frames in the box frame. Ex 1 puts the box pose into the world, which gives the "
            "target in the base frame and its pre-grasp. Ex 2 asks whether the approach gap is small. If not, skip "
            "the grasp: no joint vector reaches it. If yes, inverse kinematics solves the grasp and the pre-grasp. "
            "When both are reached, Ex 3 closes, lifts and holds; when friction holds, the result is a pick. When "
            "one is missed, try the next grasp of the set.",
            (
                S("set", "Grasp set", "input", "gripper", "tool frames in box frame", col=0, row=0),
                S("world", "Ex 1: box pose", "step", "axes", "in the world", col=1, row=0),
                S("target", "Target", "step", "bullseye", "base frame, pre-grasp", col=2, row=0),
                S("gap", "Ex 2: gap small?", "guard", "question", "the approach gap", col=3, row=0),
                S("skip", "Skip", "step", "scissors", "no joint vector reaches it", col=3, row=1),
                S("ik", "Inverse kinematics", "step", "arm", "grasp and pre-grasp", col=4, row=0),
                S("next", "Next grasp", "step", "refresh", "of the set", col=4, row=1),
                S("hold", "Ex 3: hold", "step", "gripper", "close, lift, hold", col=5, row=0),
                S("pick", "Pick", "step", "flag", col=6, row=0),
            ),
            (
                E("set", "world"), E("world", "target"), E("target", "gap"), E("gap", "ik", "yes"),
                E("ik", "hold", "both reached"), E("hold", "pick", "friction holds"),
            ),
            pitch=280,
        ),
        caption="Read the top row from left to right; the arrows down lead to a skipped grasp and to the next "
                "grasp of the set.",
        note="Mermaid block 0",
        loops=(Loop("gap", "skip", "no", dashed=False), Loop("ik", "next", "missed", dashed=False)),
    ),
    Entry(
        _doc("lesson10_rl_environment"),
        grid(
            "pai-l10-env-step", "Lesson 10: one step of the RL environment",
            "A raw action is processed once. Then the decimation loop applies it and steps the physics, decimation "
            "times. The step is counted, the endings (terminated, time-out) are found, and the rewards are summed as "
            "weight x term x dt. The ended environments reset, and the observations come out. Ex 2 keeps a ledger "
            "of the reward terms; Ex 3 checks the time-out rule of the return.",
            (
                S("act", "Raw action", "input", "bolt", col=0, row=0),
                S("proc", "Process once", "step", "funnel", col=1, row=0),
                S("dec", "Decimation loop", "step", "refresh", "apply, physics step", col=2, row=0),
                S("count", "Count the step", "step", "clock", col=3, row=0),
                S("end", "Endings", "guard", "flag", "terminated, time-out", col=4, row=0),
                S("tout", "Ex 3: time-out", "step", "formula", "rule of the return", col=5, row=0),
                S("rew", "Rewards", "step", "sigma", "weight x term x dt, summed", col=4, row=1),
                S("ledger", "Ex 2: ledger", "data", "table", "the reward terms", col=5, row=1),
                S("reset", "Reset", "step", "wand", "the ended environments", col=3, row=1),
                S("obs", "Observations", "data", "eye", col=2, row=1),
            ),
            (
                E("act", "proc"), E("proc", "dec"), E("dec", "count"), E("count", "end"), E("end", "tout"),
                E("rew", "ledger"), E("rew", "reset"), E("reset", "obs"),
            ),
        ),
        caption="Read the top row from left to right, then the lower row from right to left; the decimation loop "
                "repeats its physics step decimation times.",
        note="Mermaid block 0",
        loops=(Loop("end", "rew", dashed=False),),
    ),
    Entry(
        _doc("lesson11_so101_task"),
        grid(
            "pai-l11-task", "Lesson 11: the three contracts of the SO-101 task",
            "The policy weights give 6 values. Ex 1 fixes their meaning: relative joint targets. The SO-101 with "
            "its servos, gravity and contacts moves, and Ex 2 fixes the observation layout (names, sizes, order) "
            "that goes back to the policy. Ex 3 fixes the success rule (latched milestones, 10 steps), and the "
            "count gives m of n with its interval.",
            (
                S("pol", "Policy weights", "input", "network", col=0, row=0),
                S("act", "Ex 1: action", "step", "dial", "relative joint targets", col=1, row=0),
                S("arm", "SO-101", "step", "arm", "servos, gravity, contacts", col=2, row=0),
                S("obs", "Ex 2: observation", "step", "eye", "names, sizes, order", col=3, row=0),
                S("succ", "Ex 3: success rule", "guard", "flag", "latched milestones, 10 steps", col=3, row=1),
                S("count", "Count", "data", "chart", "m of n, with its interval", col=4, row=1),
            ),
            (
                E("pol", "act", "6 values"), E("act", "arm"), E("arm", "obs"), E("arm", "succ"),
                E("succ", "count"),
            ),
            pitch=280,
        ),
        caption="Read the top row from left to right; the arrow above the row takes the observation back to the "
                "policy, and the lower row counts the successes.",
        note="Mermaid block 0",
        loops=(Loop("obs", "pol", dashed=False, via="above"),),
    ),
    Entry(
        _doc("lesson12_sim_time_ros2"),
        grid(
            "pai-l12-sim-time", "Lesson 12: simulation time between two ROS 2 nodes",
            "The simulator node at step k sends /clock, odom and /tf stamped k dt to the controller node, which "
            "uses use_sim_time. The controller sends cmd_vel stamped k dt back, and the simulator waits for it at "
            "each control step. The applied commands and the odometry go into an MCAP bag. A replay simulates "
            "again and gives the same odometry, bit for bit.",
            (
                S("sim", "Simulator, step k", "input", "cube_check", "waits at each control step", col=0, row=0),
                S("ctl", "Controller node", "step", "server", "use_sim_time", col=1, row=0),
                S("bag", "MCAP bag", "data", "database", "applied commands, odom", col=0, row=1),
                S("same", "Same odom", "guard", "shield", "bit for bit", col=1, row=1),
            ),
            (E("sim", "ctl", "/clock, odom, /tf at k dt"), E("bag", "same", "replay: simulate again")),
            pitch=400,
        ),
        caption="Solid arrows run between the two nodes and into the bag; the bottom row replays the bag and "
                "compares.",
        note="Mermaid block 0",
        loops=(Loop("ctl", "sim", "cmd_vel stamped k dt", dashed=False, via="above"),
               Loop("sim", "bag", dashed=False)),
    ),
    Entry(
        _doc("lesson13_lerobot_data"),
        grid(
            "pai-l13-dataset", "Lesson 13: one LeRobot data layout, three exercises",
            "A scripted SO-101 demo and the course datasets on Hugging Face share the v3.0 layout: data files and "
            "an episode index. Ex 1 turns it into one table per episode, as in v2.1. Ex 2 checks the contract: "
            "if it keeps, merge and train; if it breaks, fix it first (rename, retag, rebuild the index). Ex 3 "
            "gives the schema diff and the camera routes.",
            (
                S("demo", "Scripted demo", "input", "arm", "SO-101", col=0, row=0),
                S("hub", "Course datasets", "input", "cloud", "on Hugging Face", col=0, row=2),
                S("v3", "v3.0 layout", "data", "database", "data files, episode index", col=1, row=1),
                S("v21", "Ex 1: v2.1", "step", "table", "one table per episode", col=2, row=0),
                S("contract", "Ex 2: contract", "guard", "question", col=2, row=1),
                S("diff", "Ex 3: schema diff", "step", "search", "and camera routes", col=2, row=2),
                S("merge", "Merge and train", "step", "stack", col=3, row=1),
                S("fix", "Breaks: fix first", "step", "wand", "rename, retag, rebuild index", col=3, row=2),
            ),
            (
                E("demo", "v3"), E("hub", "v3"), E("v3", "v21"), E("v3", "contract"), E("v3", "diff"),
                E("contract", "merge", "keeps"), E("contract", "fix"),
            ),
            pitch=280,
        ),
        caption="Read from left to right: two sources share one layout, which feeds the three exercises; a "
                "broken contract goes to the fix first.",
        note="Mermaid block 0",
    ),
    Entry(
        _doc("lesson14_actuation_gap"),
        grid(
            "pai-l14-gap", "Lesson 14: measure, fit and model the actuation gap",
            "50 real motions hold commands and joint angles. The same commands drive the Menagerie SO-101 in "
            "MuJoCo, and Ex 1 measures the gap per joint: lag, sag and RMSE. Ex 2 fits the smooth part (time "
            "constant, offset) on the motions, Ex 3 models the structure (dead time, play), and the gap ledger "
            "scores it on 46 held-out motions.",
            (
                S("mot", "50 real motions", "data", "database", "commands, joint angles", col=0, row=0),
                S("sim", "SO-101 in MuJoCo", "step", "cube_check", "Menagerie model", col=1, row=0),
                S("gap", "Ex 1: gap", "guard", "chart", "per joint: lag, sag, RMSE", col=2, row=0),
                S("fit", "Ex 2: fit", "step", "formula", "time constant, offset", col=1, row=1),
                S("struct", "Ex 3: structure", "step", "gear", "dead time, play", col=2, row=1),
                S("ledger", "Gap ledger", "data", "table", "46 held-out motions", col=3, row=1),
            ),
            (
                E("mot", "sim", "same commands"), E("sim", "gap"), E("mot", "fit"), E("fit", "struct"),
                E("struct", "ledger"),
            ),
            pitch=290,
        ),
        caption="Read both rows from left to right: the top row measures the gap, the lower row fits and models "
                "it.",
        note="Mermaid block 0",
    ),
    Entry(
        _doc("lesson15_catheter_twin"),
        grid(
            "pai-l15-twin", "Lesson 15: from a label volume to a twin and an X-ray",
            "A label volume holds one number per voxel. Ex 1 groups the labels; Ex 2 builds a closed, outward mesh "
            "in metres with the affine from index to millimetres; Ex 3 writes a USD stage with Z up in metres; in "
            "Newton a sphere rests on the body. Ex 4 takes the CT values in HU and the affine and computes the line "
            "integral of each X-ray.",
            (
                S("vol", "Label volume", "input", "matrix", "one number per voxel", col=0, row=0),
                S("groups", "Ex 1: groups", "step", "tags", col=1, row=0),
                S("mesh", "Ex 2: mesh", "step", "box", "closed, outward, metres", col=2, row=0),
                S("usd", "Ex 3: USD stage", "step", "layers", "Z up, metres", col=3, row=0),
                S("newton", "Newton", "step", "weight", "a sphere rests on the body", col=4, row=0),
                S("aff", "Affine", "input", "axes", "index to millimetres", col=1, row=1),
                S("ct", "CT values", "input", "eye", "in HU", col=2, row=2),
                S("xray", "Ex 4: X-ray", "step", "light", "line integral per X-ray", col=3, row=2),
            ),
            (
                E("vol", "groups"), E("groups", "mesh"), E("aff", "mesh"), E("mesh", "usd"), E("usd", "newton"),
                E("ct", "xray"), E("aff", "xray"),
            ),
            pitch=270,
        ),
        caption="Read the top row from left to right; the affine feeds both the mesh and the X-ray of the lower "
                "row.",
        note="Mermaid block 0",
    ),
    Entry(
        _doc("lessonS1_isaaclab_cartpole"),
        grid(
            "pai-s1-cartpole", "Lesson S1: train the Isaac Lab cartpole, then check it in a closed-form model",
            "Our wrapper layer goes over the Newton asset cartpole_single_pendulum.usda. Isaac Lab 3.0 train.py "
            "trains the task Isaac-Cartpole with RSL-RL PPO and Newton MuJoCo-Warp on an H200 GPU; it writes "
            "TensorBoard reward curves and a checkpoint of the actor MLP. Our rollout in Isaac Lab runs 1024 "
            "worlds and keeps every transition. Ex 1 and Ex 2 build a closed-form model from it, and Ex 3 a reward "
            "ledger. The replay runs the actor in the closed-form model, and the verdict asks whether the outcome "
            "is the same in every episode.",
            (
                S("asset", "Newton asset", "input", "cube_check", "the cartpole", col=0, row=0,
                  sub2="cartpole_single_pendulum.usda"),
                S("wrap", "Wrapper layer", "step", "layers", "ours", col=1, row=0),
                S("train", "Train", "step", "network", "Isaac Lab 3.0, RSL-RL PPO", col=2, row=0, gpu=True,
                  sub2="train.py"),
                S("ckpt", "Checkpoint", "data", "database", "actor MLP", col=3, row=0),
                S("replay", "Replay", "step", "refresh", "actor in closed-form model", col=4, row=0),
                S("tb", "TensorBoard", "data", "chart", "reward curves", col=2, row=1),
                S("roll", "Rollout, Isaac Lab", "step", "film", "1024 worlds, every transition", col=3, row=1,
                  gpu=True),
                S("model", "Closed-form model", "step", "formula", col=4, row=1),
                S("verdict", "Verdict", "guard", "question", "same outcome each episode?", col=5, row=1),
                S("ledger", "Reward ledger", "data", "table", col=3, row=2),
            ),
            (
                E("asset", "wrap"), E("wrap", "train"), E("train", "ckpt"), E("ckpt", "replay"),
                E("roll", "model", "Ex 1, Ex 2"), E("replay", "verdict"),
            ),
            pitch=290,
            margin=160,
        ),
        caption="Read the top row from left to right; the vertical arrows lead down to the logs, the rollout and "
                "the ledger, and the model feeds the replay.",
        note="Mermaid block 0",
        loops=(Loop("train", "tb", dashed=False), Loop("ckpt", "roll", dashed=False),
               Loop("model", "replay", dashed=False, via="above"), Loop("roll", "ledger", "Ex 3", dashed=False),
               Loop("roll", "verdict", dashed=False)),
    ),
    Entry(
        f"{PAI}/stretch/s2_isaac_sim_image/README.md",
        grid(
            "pai-s2-isaac-image", "Stretch S2: the Isaac Sim image behind a license gate",
            "inspect_meta.py reads the registry facts without a pull. Then you read the license and decide. If you "
            "do not accept it, stop: nothing is pulled and nothing runs. If you accept, the pull job with "
            "ACCEPT_EULA=Y writes image.sif and an inspection log, and the smoke job with ACCEPT_EULA=Y runs "
            "license.sh, then python.sh smoke.py on a GPU. It writes results/smoke.json and smoke_rgb.png. "
            "newton_drop.py runs the same USD scene in Newton, and the two drop curves are compared.",
            (
                S("meta", "Inspect", "input", "search", "registry facts, no pull", col=0, row=0,
                  sub2="inspect_meta.py"),
                S("lic", "Accept license?", "guard", "question", "you read it first", col=1, row=0),
                S("stop", "Stop", "step", "lock", "nothing pulled, nothing run", col=1, row=1),
                S("pull", "Pull job", "step", "cloud", "image.sif, inspection log", col=2, row=0,
                  sub2="ACCEPT_EULA=Y"),
                S("smoke", "Smoke job", "step", "terminal", "license.sh, then smoke.py", col=3, row=0, gpu=True,
                  sub2="ACCEPT_EULA=Y"),
                S("res", "Results", "data", "database", "smoke.json, smoke_rgb.png", col=4, row=0),
                S("newton", "Newton drop", "input", "weight", "same USD scene", col=4, row=1,
                  sub2="newton_drop.py"),
                S("cmp", "Compare", "step", "chart", "the two drop curves", col=5, row=0),
            ),
            (
                E("meta", "lic"), E("lic", "pull", "yes"), E("pull", "smoke"), E("smoke", "res"),
                E("res", "cmp"), E("newton", "cmp"),
            ),
            pitch=290,
        ),
        caption="Read the top row from left to right; a no at the license gate stops everything, and the Newton "
                "drop joins at the comparison.",
        note="Mermaid block 0",
        loops=(Loop("lic", "stop", "no", dashed=False),),
    ),
]
