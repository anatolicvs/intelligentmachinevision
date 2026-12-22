# SPDX-License-Identifier: Apache-2.0
"""Figures of single documents: .devcontainer, agents/spatialclaw_workflow, assets/readme/CREDITS.md, benchmarks,
hardware/rebot_b601_dm, isaac-sim and research.

Regenerate: python3 -m tools.readme_figures all --area misc
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, G, S, grid
from tools.readme_figures.render import Loop

ENTRIES = [
    Entry(
        ".devcontainer/README.md",
        grid(
            "devc-codespace", "From a Codespace link to a running notebook or lesson",
            "The codespaces.new link starts the image devcontainers/python 3.12. setup.sh installs pixi, then the "
            "notebook environment. Then marimo edit NOTEBOOK.py serves a notebook on port 2718, and pixi run "
            "--frozen TASK runs a lesson; the lesson environment installs on first use.",
            (
                S("link", "Codespace link", "input", "browser", "codespaces.new", col=0, row=0),
                S("image", "Image", "step", "box", "devcontainers/python 3.12", col=1, row=0),
                S("setup", "setup.sh", "step", "terminal", "pixi, then notebook env", col=2, row=0),
                S("nb", "Notebook", "step", "exercise", "marimo edit, port 2718", col=3, row=0),
                S("lesson", "Lesson task", "step", "gear", "env installs on first use", col=3, row=1,
                  sub2="pixi run --frozen TASK"),
            ),
            (E("link", "image"), E("image", "setup"), E("setup", "nb"), E("setup", "lesson")),
            pitch=270,
        ),
        caption="Read from left to right; after the setup, the Codespace opens a notebook or runs a lesson task.",
        note="Mermaid block 0",
    ),
    Entry(
        "agents/spatialclaw_workflow/README.md",
        grid(
            "spatialclaw-kernel-turns", "Three turns of the stateful robotics kernel",
            "A hand-made scene (1 of 8) passes the ASTSafetyGuard, whose deny list blocks imports, built-in calls "
            "and dunder attributes. The StatefulRoboticsKernel keeps one Python namespace across turns and calls "
            "five tools: inspect_candidates() with built-in errors, build_nvblox_esdf() on a NumPy TSDF/ESDF, "
            "refine_click3r_target(K=4) as a stub, bispectrum_classify_part() on the upstream SO2onDisk, and "
            "plan_b601_grasp() on the MuJoCo model. Turn 1 prints max_depth_unc=0.068m. Turn 2 is a fixed cell: "
            "the bispectrum label check, the Click3R stub and the ESDF clearance. Turn 3 returns "
            "ReturnAnswer(plan): a plan on the MuJoCo model with IK, the ESDF clearance and one supervisor step.",
            (
                S("scene", "Hand-made scene", "input", "box", "1 of 8", col=0, row=0),
                S("guard", "Safety guard", "guard", "shield", "imports, built-ins, dunders", col=1, row=0,
                  sub2="ASTSafetyGuard"),
                S("kernel", "Turn 1: kernel", "step", "terminal", "one Python namespace", col=2, row=0,
                  sub2="StatefulRoboticsKernel"),
                S("tools", "Five tools", "step", "gear", "perception and grasp plan", col=2, row=1),
                S("adapt", "Turn 2: fixed cell", "step", "code", "label check, Click3R, ESDF", col=3, row=0),
                S("plan", "Plan on the model", "step", "arm", "IK, ESDF, supervisor step", col=4, row=0),
            ),
            (
                E("scene", "guard"), E("guard", "kernel"), E("kernel", "adapt", "max_depth_unc=0.068m"),
                E("adapt", "plan", "Turn 3: ReturnAnswer(plan)"), E("tools", "kernel", "output", side="left"),
            ),
            pitch=360,
        ),
        caption="Read the top row from left to right; the kernel calls the tools below it and reads their output.",
        note="Mermaid block 0",
        loops=(Loop("kernel", "tools", "call", dashed=False),),
    ),
    Entry(
        "assets/readme/CREDITS.md",
        grid(
            "credits-hero-picture", "How the picture of the arm and the apple is made",
            "tools/hero_arm_apple.py simulates 11.7 s of MuJoCo physics and writes so100_apple_scene.npz with the "
            "meshes and poses of each frame, and the JSON files so100_apple_grasp.json and so100_apple_sweep.json. "
            "tools/hero_render_blender.py renders the last frame with Blender Cycles into "
            "assets/readme/so100_apple.jpg.",
            (
                S("sim", "Simulate", "input", "arm", "MuJoCo, 11.7 s simulated", col=0, row=0,
                  sub2="tools/hero_arm_apple.py"),
                S("npz", "Scene file", "data", "database", "meshes, poses of each frame", col=1, row=0,
                  sub2="so100_apple_scene.npz"),
                S("render", "Render", "step", "camera", "Blender Cycles, last frame", col=2, row=0,
                  sub2="tools/hero_render_blender.py"),
                S("jpg", "Picture", "data", "film", "so100_apple.jpg", col=3, row=0),
                S("json", "JSON results", "data", "doc", "grasp and sweep", col=1, row=1,
                  sub2="so100_apple_*.json"),
            ),
            (E("sim", "npz"), E("npz", "render"), E("render", "jpg"), E("sim", "json")),
            pitch=300,
        ),
        caption="Read from left to right: the simulation writes the scene file and the JSON results; Blender "
                "renders the picture.",
        out="assets/readme/flow_credits-hero-picture",
        note="Mermaid block 0",
    ),
    Entry(
        "benchmarks/README.md",
        grid(
            "bench-pipeline", "The benchmark pipeline",
            "A scripted expert gives 240 episodes. They train 6 small networks, in seconds each and without a GPU. "
            "Each network is evaluated in 4 regimes with 48 episodes each, and profiled for FLOPs, latency and the "
            "RoboDojo msgpack loopback. Both write figures/benchmark_results.json and 2 figures.",
            (
                S("exp", "Scripted expert", "input", "person", "240 episodes", col=0, row=0),
                S("train", "Train 6 networks", "step", "network", "seconds each, no GPU", col=1, row=0),
                S("eval", "Evaluate", "step", "bullseye", "4 regimes, 48 episodes each", col=2, row=0),
                S("prof", "Profile", "step", "clock", "FLOPs, latency, loopback", col=2, row=1,
                  sub2="RoboDojo msgpack"),
                S("out", "Results", "data", "database", "JSON file and 2 figures", col=3, row=0,
                  sub2="benchmark_results.json"),
            ),
            (E("exp", "train"), E("train", "eval"), E("train", "prof"), E("eval", "out"), E("prof", "out")),
            pitch=280,
        ),
        caption="Read from left to right: the trained networks go to evaluation (top) and to profiling (bottom), "
                "and both feed one results file.",
        note="Mermaid block 0",
    ),
    Entry(
        "hardware/rebot_b601_dm/README.md",
        grid(
            "b601-supervisor", "A policy target passes the safety supervisor before it becomes a command",
            "A policy joint target from the simulation and the gravity and payload torque of the ReBotB601Twin "
            "(MuJoCo, vendor MJCF) go into the B601SafetySupervisor: step clamp, joint limits, and stale, "
            "overspeed and NaN checks. It writes 7 DamiaoMITCommand records, which are Python objects and no CAN "
            "frames. The next step sends them to the real arm through the vendor LeRobot plugin.",
            (
                S("pol", "Policy target", "input", "network", "joint target, simulation", col=0, row=0),
                S("twin", "Twin, MuJoCo", "step", "cube_check", "gravity + payload torque", col=0, row=1,
                  sub2="ReBotB601Twin"),
                S("sup", "Safety supervisor", "guard", "shield", "step clamp, joint limits", col=1, row=0,
                  sub2="B601SafetySupervisor"),
                S("cmd", "7 commands", "data", "database", "Python objects, no CAN", col=2, row=0,
                  sub2="DamiaoMITCommand"),
                S("arm", "Real arm", "step", "arm", "vendor LeRobot plugin", col=3, row=0),
            ),
            (
                E("pol", "sup"), E("twin", "sup"), E("sup", "cmd"),
                E("cmd", "arm", "next step", dashed=True),
            ),
            pitch=290,
        ),
        caption="Read from left to right; the supervisor also checks for stale, overspeed and NaN input, and the "
                "dashed arrow is the next step.",
        note="Mermaid block 0",
    ),
    Entry(
        "isaac-sim/README.md",
        grid(
            "isaac-dual-backend", "Two backends behind one Lime API",
            "Four learned modules feed the unified TurtleBot3 Lime API (URDF/USD geometry and lime_room): "
            "fundamentals/closed_loop (PID, flat tracking, LQR), PoRA chapters 12 to 15 (bias-aware EKF, "
            "EKF-SLAM, NIS and NEES), fundamentals/tsdf_mapping (TSDF and ESDF depth fusion) and "
            "reinforcement_learning/ (PPOAgent, SACAgent, DQN). The API runs on two backends: --backend twin, a "
            "fast CPU or GPU digital twin in pixi, and --backend isaac, Isaac Sim 6.2 with ROS 2 Jazzy in "
            "Singularity on an RTX GPU node. The twin shows in the Rerun 3D web viewer (:9100). Isaac Sim shows "
            "in Rerun, in its WebRTC stream (:8211, :49100) and in noVNC RViz2 (:6080) or Foxglove (:8765), "
            "all seen on macOS through an SSH tunnel.",
            (
                S("cl", "Closed loop", "input", "dial", "PID, flat tracking, LQR", col=0, row=0),
                S("fu", "PoRA Ch. 12-15", "input", "book", "EKF, EKF-SLAM, NIS, NEES", col=0, row=1),
                S("mp", "TSDF mapping", "input", "map", "TSDF + ESDF depth fusion", col=0, row=2),
                S("rl", "RL agents", "input", "network", "PPO, SAC, DQN", col=0, row=3),
                S("api", "Lime API", "step", "plug", "TurtleBot3, URDF/USD", col=1, row=1, sub2="lime_room"),
                S("twin", "Twin backend", "step", "cube_check", "fast, CPU or GPU, pixi", col=2, row=0,
                  sub2="--backend twin"),
                S("isaac", "Isaac backend", "step", "server", "Isaac Sim 6.2, ROS 2 Jazzy", col=2, row=2,
                  gpu=True, sub2="--backend isaac"),
                S("rr", "Rerun", "step", "browser", "3D web viewer, :9100", col=3, row=0),
                S("wr", "WebRTC", "step", "film", "Isaac Sim, :8211, :49100", col=3, row=2),
                S("nv", "RViz2, Foxglove", "step", "eye", "noVNC :6080, :8765", col=3, row=3),
            ),
            (
                E("cl", "api"), E("fu", "api"), E("mp", "api"), E("rl", "api"), E("api", "twin"),
                E("api", "isaac"), E("twin", "rr"), E("isaac", "wr"), E("isaac", "nv"),
            ),
            (
                G("cl fu mp rl", "Learned modules"), G("api twin isaac", "lime_lab and tutorials"),
                G("rr wr nv", "Viewers on macOS"),
            ),
            pitch=300,
            margin=170,
        ),
        caption="Read from left to right: the learned modules feed one API, the API runs on two backends, and "
                "each backend streams to viewers on macOS through an SSH tunnel.",
        note="Mermaid block 0",
        loops=(Loop("isaac", "rr", dashed=False, via="above"),),
    ),
    Entry(
        "research/README.md",
        grid(
            "research-dataflow", "From the research papers to the robot",
            "Geometric and equivariant perception: MetricTrail (2611.07555, streaming metric SLAM) feeds Nvblox "
            "(2211.00714, GPU TSDF, ESDF and decay). Nvblox and Click3R (2611.12875, one-click stereo correction) "
            "feed SpatialClaw (2606.13673, a stateful Python action loop). SpatialClaw and Bispectrum (2605.07270, "
            "SO(2) and SO(3) invariants) feed NFE-distilled action chunks of Nemotron-Sigma, GR00T and ACT. These "
            "go to RoboDojo and RoboLab (staged score, ISJ, SPARC, perturbations), then to the Seeed reBot-Arm "
            "B601-DM, a 6+1 DoF Damiao QDD arm with a model and a safety supervisor.",
            (
                S("mt", "MetricTrail", "input", "map", "streaming metric SLAM", col=0, row=0, sub2="2611.07555"),
                S("nv", "Nvblox", "step", "layers", "GPU TSDF, ESDF, decay", col=1, row=0, sub2="2211.00714"),
                S("c3", "Click3R", "input", "stereo", "1-click stereo correction", col=1, row=1,
                  sub2="2611.12875"),
                S("bs", "Bispectrum", "input", "refresh", "SO(2), SO(3) invariants", col=1, row=2,
                  sub2="2605.07270"),
                S("sc", "SpatialClaw", "step", "terminal", "stateful Python action loop", col=2, row=1,
                  sub2="2606.13673"),
                S("sg", "NFE-distilled chunks", "step", "network", "Nemotron-Sigma, GR00T, ACT", col=3, row=1),
                S("rd", "RoboDojo, RoboLab", "guard", "chart", "staged score, ISJ, SPARC", col=4, row=1),
                S("rb", "reBot-Arm B601-DM", "step", "arm", "6+1 DoF Damiao QDD arm", col=5, row=1),
            ),
            (
                E("mt", "nv"), E("nv", "sc"), E("c3", "sc"), E("bs", "sg"), E("sc", "sg"), E("sg", "rd"),
                E("rd", "rb"),
            ),
            (
                G("mt nv c3 bs", "Geometric, equivariant perception"), G("sc sg", "Agentic and VLA control"),
                G("rd rb", "Benchmarks and hardware"),
            ),
            pitch=290, margin=150,
        ),
        caption="Read from left to right: perception papers feed the agent and the action chunks, which go to "
                "the benchmarks and the arm.",
        note="Mermaid block 0",
    ),
]
