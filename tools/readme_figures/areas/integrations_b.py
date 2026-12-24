# SPDX-License-Identifier: Apache-2.0
"""Figures of the integration lessons, part B: the READMEs of integrations/mujofil to integrations/xsoma.

Regenerate: python3 -m tools.readme_figures all --area integrations_b
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, G, S, grid, row
from tools.readme_figures.render import Loop


def _doc(folder: str) -> str:
    return f"integrations/{folder}/README.md"


MUJOFIL = _doc("mujofil")
OPENPI = _doc("openpi")
PLAIN_SLAM = _doc("plain_slam")
R2W2R = _doc("real2worlds2real")
RERUN_WEB = _doc("rerun_web")
ROBODOJO = _doc("robodojo")
RT1 = _doc("robotics_transformer")
ROS2SRRC = _doc("ros2srrc")
RP1 = _doc("rp1")
RUA = _doc("rua")
SERVING = _doc("serving_reliability")
LIME = _doc("turtlebot3_lime")
VABAR = _doc("vabar")
REAL_AGENTS = _doc("real_agents")
V2D = _doc("video_to_data")
VIPE = _doc("vipe")
VLSPLAT = _doc("vlsplat")
XSOMA = _doc("xsoma")

ENTRIES = [
    # ---------------------------------------------------------------- mujofil
    Entry(
        MUJOFIL,
        grid(
            "int-mujofil-stages", "The stages of the mujofil lesson",
            "install.sh builds a uv venv from env/uv.lock and a copy of the upstream tree. upstream_check.py runs "
            "doctor, minimal_render, test_layered and 2 benchmarks on a GPU and writes results/upstream_TAG.json. "
            "bench_course.py renders the X2 course with 7 renderers, N = 1 to 2048 worlds, at 128 and 256 px on a "
            "GPU. It writes results/course_fps_TAG.json and gives the hybrid_pbr foreground to the splat lesson.",
            (
                S("install", "Install", "input", "terminal", "install.sh, uv venv", col=0, row=0,
                  sub2="env/uv.lock, upstream copy"),
                S("check", "Upstream checks", "step", "cube_check", "upstream_check.py", gpu=True, col=1, row=0,
                  sub2="doctor, render, 2 benchmarks"),
                S("up", "Upstream results", "data", "database", "upstream_TAG.json", col=2, row=0),
                S("bench", "Course benchmark", "step", "chart", "bench_course.py", gpu=True, col=1, row=1,
                  sub2="7 renderers, N = 1 to 2048"),
                S("fps", "Course results", "data", "database", "course_fps_TAG.json", col=2, row=1),
                S("splat", "Splat lesson", "step", "splat", "hybrid_pbr foreground", col=3, row=1),
            ),
            (
                E("install", "check"), E("install", "bench"), E("check", "up"), E("bench", "fps"),
            ),
            pitch=270,
        ),
        caption="Read from left to right: install.sh prepares both scripts, each script writes its results file, "
                "and the arrow under the lower row takes the course benchmark to the splat lesson.",
        note="Mermaid block 0",
        loops=(Loop("bench", "splat", dashed=False),),
    ),
    Entry(
        MUJOFIL,
        grid(
            "int-mujofil-frame-path", "The path of one frame through mujofil",
            "MuJoCo Warp steps N worlds on the GPU. geom_xpos and geom_xmat go to N host MjData through .numpy(), "
            "from the GPU to the CPU. A C++ loop over the worlds fills the SceneBridge, which folds the view of "
            "each world into the instance transforms. Filament draws all worlds in one instanced draw through EGL "
            "on one GPU. After one flushAndWait, CUDA-GL interop copies the images from device to device, and "
            "DLPack hands them to torch.cuda as one (N, H, W, 4) tensor.",
            (
                S("warp", "MuJoCo Warp step", "input", "cube_check", "N worlds", gpu=True, col=0, row=0,
                  sub2="geom_xpos, geom_xmat"),
                S("host", "Host MjData", "data", "database", "N copies on the CPU", col=1, row=0),
                S("bridge", "SceneBridge", "step", "layers", "view folding", col=2, row=0),
                S("draw", "Filament draw", "step", "eye", "instanced, EGL", gpu=True, col=3, row=0,
                  sub2="one GPU"),
                S("interop", "CUDA-GL interop", "step", "plug", "device-to-device copy", gpu=True, col=4, row=0),
                S("out", "torch.cuda", "data", "matrix", "(N, H, W, 4)", col=5, row=0),
            ),
            (
                E("warp", "host", ".numpy()"), E("host", "bridge", "C++ loop"), E("bridge", "draw"),
                E("draw", "interop", "flushAndWait"), E("interop", "out", "DLPack"),
            ),
            pitch=270,
        ),
        caption="Read from left to right. The labels on the arrows name the call that moves the data; only the "
                "host MjData step leaves the GPU.",
        note="Mermaid block 1",
    ),
    # ---------------------------------------------------------------- openpi
    Entry(
        OPENPI,
        grid(
            "int-openpi-one-call", "One call of pi05_libero, with the measured numbers",
            "2 camera images and 1 empty slot, 224 x 224 x 3 each, go through the SigLIP image encoder: 3 x 256 "
            "tokens. The prompt has 20 real tokens in 200 slots and goes through the token embedding. Both form "
            "the prefix: 968 tokens, 532 real, width 2048. The VLM expert, 18 layers, reads the prefix once in "
            "18.6 ms and keeps the keys and values of the prefix in a cache. Noise of 10 x 32 numbers forms the "
            "suffix: 10 action tokens of width 1024. The action expert, 18 layers, reads the suffix and the cache "
            "in 2.17 ms for each step and gives the velocity v. The Euler step x = x - 0.1 v goes back to the "
            "suffix for 10 steps; then the chunk of 10 actions goes back to robot units.",
            (
                S("img", "Camera images", "input", "camera", "2 images, 1 empty slot", col=0, row=0,
                  sub2="224 x 224 x 3 each"),
                S("sig", "SigLIP encoder", "step", "eye", "3 x 256 tokens", gpu=True, col=1, row=0),
                S("pre", "Prefix", "data", "stack", "968 tokens, 532 real", col=2, row=0, sub2="width 2048"),
                S("vlm", "VLM expert", "step", "network", "18 layers", gpu=True, col=3, row=0,
                  sub2="one pass: 18.6 ms"),
                S("kv", "Cache", "data", "database", "keys and values", col=4, row=0, sub2="of the prefix"),
                S("txt", "Prompt", "input", "chat", "20 real tokens", col=0, row=1, sub2="in 200 slots"),
                S("emb", "Token embedding", "step", "matrix", "", col=1, row=1),
                S("noise", "Noise", "input", "dice", "10 x 32 numbers", col=0, row=2),
                S("suf", "Suffix", "data", "stack", "10 action tokens", col=1, row=2, sub2="width 1024"),
                S("act", "Action expert", "step", "network", "18 layers", gpu=True, col=2, row=2,
                  sub2="one step: 2.17 ms"),
                S("vel", "Velocity v", "data", "wave", "", col=3, row=2),
                S("euler", "Euler step", "step", "formula", "x = x - 0.1 v", col=4, row=2),
                S("out", "Chunk", "data", "arm", "10 actions", col=5, row=2, sub2="back to robot units"),
            ),
            (
                E("img", "sig"), E("sig", "pre"), E("txt", "emb"), E("emb", "pre"), E("pre", "vlm"),
                E("vlm", "kv"), E("noise", "suf"), E("suf", "act"), E("act", "vel"), E("vel", "euler"),
                E("euler", "out"),
            ),
        ),
        caption="Read the top two rows from left to right: the prefix runs once and fills the cache. The cache "
                "drops into the action expert; the dashed arrow repeats the Euler step 10 times.",
        note="Mermaid block 0",
        loops=(Loop("kv", "act", dashed=False), Loop("euler", "suf", "10 steps")),
    ),
    Entry(
        OPENPI,
        grid(
            "int-openpi-files", "The scripts of the openpi lesson and their result files",
            "The GPU job slurms/openpi_lesson.sh runs scripts on the classes and methods of third_party/openpi: "
            "real_model.py runs one call in steps and the experiments, data_path.py sends one frame through each "
            "transform, finetune_probe.py runs 200 LoRA steps with two schedules. One CPU core runs the small "
            "model: toy_task.py gives the picture, sentence, state and chunk, tiny_pi.py is the small model built "
            "on fundamentals/flow_matching (time draw, block mask, Euler), and train_tiny.py trains and tests it. "
            "Each script writes one JSON file in results/; figures.py draws 5 figures from real_model.json, "
            "finetune_probe.json and tiny_pi.json.",
            (
                S("up", "Upstream openpi", "input", "book", "third_party/openpi", col=0, row=1,
                  sub2="classes and methods"),
                S("rm", "Real model", "step", "network", "real_model.py", gpu=True, col=1, row=0,
                  sub2="one call in steps"),
                S("dp", "Data path", "step", "funnel", "data_path.py", col=1, row=1,
                  sub2="one frame, each transform"),
                S("fp", "Fine-tune probe", "step", "dial", "finetune_probe.py", gpu=True, col=1, row=2,
                  sub2="200 LoRA steps"),
                S("r1", "real_model.json", "data", "database", "results/", col=2, row=0),
                S("r2", "data_path.json", "data", "database", "results/", col=2, row=1),
                S("r3", "finetune_probe.json", "data", "database", "results/", col=2, row=2),
                S("fm", "Flow matching", "input", "formula", "fundamentals lesson", col=0, row=4,
                  sub2="time draw, mask, Euler"),
                S("tk", "Toy task", "input", "dice", "toy_task.py", col=1, row=3,
                  sub2="picture, sentence, state"),
                S("tp", "Small model", "step", "network", "tiny_pi.py", col=1, row=4),
                S("tt", "Train tiny", "step", "exercise", "train_tiny.py", col=2, row=3,
                  sub2="trains and tests"),
                S("r4", "tiny_pi.json", "data", "database", "results/", col=3, row=3),
                S("fig", "Figures", "step", "chart", "figures.py", col=3, row=2, sub2="5 figures"),
            ),
            (
                E("up", "rm"), E("up", "dp"), E("up", "fp"), E("rm", "r1"), E("dp", "r2"), E("fp", "r3"),
                E("fm", "tp"), E("tk", "tt"), E("tp", "tt"), E("tt", "r4"), E("r1", "fig"), E("r3", "fig"),
            ),
            (G("rm dp fp", "GPU job"), G("tk tp tt", "One CPU core")),
            pitch=270,
        ),
        caption="Read from left to right: the upper frame is the GPU job, the lower frame runs on one CPU core, "
                "and figures.py reads the result files of the real model, the probe and the small model.",
        note="Mermaid block 1",
        loops=(Loop("r4", "fig", dashed=False, via="above"),),
    ),
    # ---------------------------------------------------------------- plain_slam
    Entry(
        PLAIN_SLAM,
        row(
            "int-plain-slam-loop", "The learning loop of the plain_slam lesson",
            "Explain: read this file and its notes. Do: make a bag, start the nodes, change one parameter. "
            "Observe: ATE, RPE, the time for each scan, the figures and Rerun. The exercises teach back and start "
            "the loop again.",
            S("explain", "Explain", "input", "book", "this file"),
            S("do", "Do", "step", "terminal", "bag, nodes, one parameter"),
            S("observe", "Observe", "step", "chart", "ATE, RPE, time, Rerun"),
            feedback=("observe", "explain", "teach back: exercises"),
            pitch=320,
        ),
        caption="Read from left to right; the dashed arrow takes the exercises back to the start.",
        note="Mermaid block 0",
    ),
    Entry(
        PLAIN_SLAM,
        grid(
            "int-plain-slam-files", "Files and data flow of the plain_slam lesson",
            "rig.py gives the true path, the IMU model and the LiDAR pattern. cast_scans() casts the rays in the "
            "MuJoCo scene of scene.py (55 static geoms) with one mj_multiRay call for each column and caches clean "
            "scans without noise. make_bag.py adds the noise for one seed and writes an MCAP bag with "
            "/sim/lidar/points, /sim/imu and /sim/truth/pose. replay.py, a locked player and recorder, sends IMU "
            "and cloud to lio_3d_node, the unchanged upstream binary, which answers with /pslam/imu_pose and sends "
            "the pose and the deskewed cloud to the optional slam_3d_node, which answers with the TF map to odom "
            "and the pose graph. replay.py writes run.json and run.npz. experiments.py adds seeds, ablations and "
            "statistics and writes figures/plain_slam_results.json and the figures; to_rerun.py writes one .rrd "
            "recording.",
            (
                S("rig", "Sensor rig", "input", "lidar", "rig.py", col=0, row=0, sub2="path, IMU, LiDAR pattern"),
                S("cast", "Cast scans", "step", "points", "cast_scans()", col=1, row=0,
                  sub2="mj_multiRay per column"),
                S("clean", "Clean scans", "data", "database", "cache, no noise", col=2, row=0),
                S("make", "Make bag", "step", "dice", "make_bag.py", col=3, row=0, sub2="noise for one seed"),
                S("bag", "MCAP bag", "data", "film", "lidar, imu, truth", col=4, row=0),
                S("scene", "Scene", "input", "cube_check", "scene.py", col=0, row=1, sub2="55 static geoms"),
                S("exp", "Experiments", "step", "sigma", "experiments.py", col=0, row=2,
                  sub2="seeds, ablations, stats"),
                S("run", "Run files", "data", "database", "run.json, run.npz", col=1, row=2),
                S("replay", "Replay", "step", "refresh", "replay.py", col=2, row=2, sub2="locked player"),
                S("lio", "LIO node", "step", "track", "lio_3d_node", col=3, row=2, sub2="upstream, unchanged"),
                S("slam", "SLAM node", "step", "map", "slam_3d_node", col=4, row=2, sub2="optional"),
                S("res", "Results", "data", "chart", "figures/*.png, JSON", col=0, row=3),
                S("rrd", "Rerun recording", "step", "eye", "to_rerun.py, one .rrd", col=1, row=3),
            ),
            (
                E("rig", "cast"), E("scene", "cast"), E("cast", "clean"), E("clean", "make"), E("make", "bag"),
                E("replay", "lio", "IMU, cloud"), E("lio", "slam", "pose, cloud"),
                E("replay", "run"), E("run", "exp"),
            ),
            pitch=270,
        ),
        caption="Read the top row from left to right, then the replay row: the solid arrows on the right go to "
                "the nodes, the dashed arrows bring their answers back, and the left side stores and studies "
                "each run.",
        note="Mermaid block 1",
        loops=(
            Loop("rig", "make", dashed=False, via="above"),
            Loop("bag", "replay", dashed=False),
            Loop("lio", "replay", "/pslam/imu_pose"),
            Loop("slam", "replay", "TF, pose graph", lane=1),
            Loop("exp", "res", dashed=False),
            Loop("run", "rrd", dashed=False),
        ),
    ),
    # ---------------------------------------------------------------- real2worlds2real
    Entry(
        R2W2R,
        grid(
            "int-real2worlds2real-flow", "Data flow from the real world to a policy and back",
            "A camera tracks the real world, which has a hidden friction and a hidden length, and gives an observed "
            "track with noise. A closed form finds the values with one formula. The twin loop starts from a prior, "
            "a default or handbook value, and simulates, compares and refines; it applies the values and reads them "
            "back. Both give the calibrated twin. The twin gives cousins with the same structure and new physics, "
            "and a task program that searches the shove in simulation and then does the shove in the real world. "
            "Cousins and the task program give demonstrations; behavior cloning turns them into a policy, and the "
            "success rate of the policy in unseen worlds is the result.",
            (
                S("real", "Real world", "input", "balance", "hidden friction", col=0, row=0,
                  sub2="hidden length"),
                S("track", "Observed track", "data", "track", "camera, with noise", col=1, row=0),
                S("closed", "Closed form", "step", "formula", "one formula", col=2, row=0),
                S("twin", "Calibrated twin", "data", "cube_check", "", col=3, row=0),
                S("task", "Task program", "step", "code", "search the shove", col=4, row=0,
                  sub2="in simulation"),
                S("demo", "Demonstrations", "data", "film", "", col=5, row=0),
                S("prior", "Prior", "input", "book", "default or handbook", col=1, row=1),
                S("loop", "Twin loop", "step", "refresh", "simulate, compare, refine", col=2, row=1,
                  sub2="apply and read back"),
                S("cousins", "Cousins", "step", "layers", "same structure", col=4, row=1,
                  sub2="new physics"),
                S("policy", "Policy", "step", "network", "behavior cloning", col=5, row=1),
                S("rate", "Success rate", "data", "chart", "", col=5, row=2),
            ),
            (
                E("real", "track"), E("track", "closed"), E("track", "loop"), E("prior", "loop"),
                E("closed", "twin"), E("loop", "twin"), E("twin", "task"), E("twin", "cousins"),
                E("task", "demo"), E("cousins", "demo"),
            ),
            margin=170,
        ),
        caption="Read from left to right: the closed form and the twin loop both calibrate the twin, the twin "
                "feeds the task program and the cousins, and the arrow over the top row is the shove in the real world.",
        note="Mermaid block 0",
        loops=(Loop("task", "real", "do the shove", dashed=False, via="above"), Loop("demo", "policy", dashed=False),
               Loop("policy", "rate", "unseen worlds", dashed=False)),
    ),
    # ---------------------------------------------------------------- rerun_web
    Entry(
        RERUN_WEB,
        grid(
            "int-rerun-web-flow", "From a rollout to a recording in the browser",
            "Stage 1, rollout.py in the Playground environment: a PPO expert on the CPU or a VLA server from "
            "vla/nemotron_vla/serve.py, one for each GPU, drives SO101PickCube in CPU MuJoCo (so101_sim.Scene). "
            "Each episode becomes an .npz file with body poses, camera poses, joints, actions, images and meshes. "
            "Stage 2, write_rrd.py with rerun-sdk 0.37.1, writes an .rrd recording with static meshes, poses for "
            "each step and a blueprint. Option A puts it in an HF dataset with an app.rerun.io/version/0.37.1 link; "
            "option B serves it on a build_site.py page with @rerun-io/web-viewer 0.37.1. check_browser.py opens "
            "both in headless Chrome and takes screenshots at two steps.",
            (
                S("ppo", "PPO expert", "input", "network", "on the CPU", col=0, row=0),
                S("vla", "VLA server", "input", "server", "one for each GPU", gpu=True, col=0, row=1,
                  sub2="nemotron_vla/serve.py"),
                S("sim", "SO101PickCube", "step", "cube_check", "CPU MuJoCo", col=1, row=0,
                  sub2="so101_sim.Scene"),
                S("npz", "Episode .npz", "data", "database", "poses, joints, actions", col=2, row=0,
                  sub2="images, meshes"),
                S("rrd", ".rrd recording", "data", "film", "meshes, poses per step", col=3, row=0,
                  sub2="blueprint"),
                S("a", "Option A", "step", "cloud", "HF dataset + link", col=4, row=0,
                  sub2="app.rerun.io 0.37.1"),
                S("b", "Option B", "step", "browser", "build_site.py page", col=4, row=1,
                  sub2="web-viewer 0.37.1"),
                S("check", "Browser check", "guard", "eye", "check_browser.py", col=5, row=0,
                  sub2="headless Chrome, 2 steps"),
            ),
            (
                E("ppo", "sim"), E("vla", "sim"), E("sim", "npz"), E("npz", "rrd"), E("rrd", "a"),
                E("rrd", "b"), E("a", "check"), E("b", "check"),
            ),
            (G("ppo vla sim npz", "Stage 1: rollout.py"), G("rrd", "Stage 2")),
        ),
        caption="Read from left to right: stage 1 records an episode, stage 2 (write_rrd.py) turns it into an .rrd "
                "file, and both ways to the browser end in the same check.",
        note="Mermaid block 0",
    ),
    Entry(
        RERUN_WEB,
        grid(
            "int-rerun-web-live", "The live service: page, backend and workers",
            "The page live/site/index.html with web viewer 0.37.1 sends POST /api/episodes and GET "
            "/api/episodes/ID to backend.py (FastAPI, live_venv). In the backend a queue with a limit and timeouts "
            "feeds the slot threads, and /metrics serves Prometheus. A slot asks vLLM 0.35.0 (Nemotron Nano 9B v2, "
            "MEAN pooling, GPU 0) over HTTP /v1/embeddings, the policy server policy_server.py (RADIO and a DDPM "
            "head, on all GPUs, several on each GPU) with wire.py reset and act, and the simulator sim_worker.py "
            "(SO101PickCube, CPU MuJoCo, EGL cameras) with wire.py reset and step. LiveEpisode logs with rerun-sdk "
            "0.37.1 to one .rrd file for each session and to a Rerun gRPC server on 127.0.0.1:9876. The page reads "
            "the file through transport http (GET /api/episodes/ID/rrd) or the stream through transport grpc "
            "(rerun+http://HOST:9876/proxy).",
            (
                S("page", "Page", "input", "browser", "index.html + viewer", col=0, row=2,
                  sub2="POST, GET /api/episodes"),
                S("q", "Queue", "step", "stack", "limit, timeouts", col=1, row=1),
                S("slot", "Slot threads", "step", "gear", "", col=2, row=1),
                S("m", "/metrics", "step", "chart", "Prometheus", col=1, row=2),
                S("log", "LiveEpisode", "step", "film", "rerun-sdk 0.37.1", col=2, row=2),
                S("file", ".rrd file", "data", "file_out", "one for each session", col=1, row=3,
                  sub2="http: GET .../rrd"),
                S("grpc", "gRPC server", "step", "wifi", "127.0.0.1:9876", col=1, row=4,
                  sub2="grpc: rerun+http proxy"),
                S("vllm", "vLLM 0.35.0", "step", "chat", "Nemotron Nano 9B v2", gpu=True, col=4, row=0,
                  sub2="HTTP /v1/embeddings"),
                S("ps", "Policy server", "step", "network", "policy_server.py", gpu=True, col=4, row=1,
                  sub2="RADIO + DDPM head"),
                S("sw", "Simulator", "step", "cube_check", "sim_worker.py, CPU MuJoCo", col=4, row=2,
                  sub2="wire.py: reset, step"),
            ),
            (
                E("q", "slot"), E("slot", "vllm"), E("slot", "ps", "wire.py: reset, act"), E("slot", "sw"),
                E("log", "file"), E("log", "grpc"), E("file", "page"), E("grpc", "page"),
            ),
            (G("q slot m log", "backend.py: FastAPI"),),
            pitch=300,
        ),
        caption="Start at the page on the left: the request goes into the backend frame, a slot calls the workers "
                "on the right, and LiveEpisode returns the recording to the page as a file or as a stream.",
        note="Mermaid block 1",
        loops=(Loop("slot", "log", dashed=False), Loop("page", "q", dashed=False, via="above")),
    ),
    # ---------------------------------------------------------------- robodojo
    Entry(
        ROBODOJO,
        grid(
            "int-robodojo-bridge", "One policy server for simulators and real robots",
            "The policy server process runs on a GPU, a cluster or an edge computer. RL checkpoints (PPO, SAC) and "
            "VLA checkpoints (ACT, GR00T, SigmaDistilled, Bispectrum) go into UnifiedRoboDojoModel with reset(), "
            "update_obs() and get_action(). Three clients talk to it in both directions over WebSocket and "
            "msgpack_numpy, about 0.8 to 2.5 ms on localhost, with the same wire contract: 1. the plain CPU MuJoCo "
            "client so101_client.py, 2. the Isaac Sim, RoboDojo-18 and RoboLab-120 evaluators, 3. the physical "
            "robot bridge for the SO-101 or the reBot-Arm B601-DM (ReBotB601PolicyBridge).",
            (
                S("ppo", "RL checkpoints", "data", "database", "PPO, SAC", col=0, row=0),
                S("vla", "VLA checkpoints", "data", "database", "ACT, GR00T", col=0, row=2,
                  sub2="SigmaDistilled, Bispectrum"),
                S("adp", "Adapter", "step", "plug", "UnifiedRoboDojoModel", col=1, row=1,
                  sub2="update_obs, get_action"),
                S("c1", "1. CPU MuJoCo", "step", "cube_check", "so101_client.py", col=2, row=0,
                  sub2="0.8 to 2.5 ms, localhost"),
                S("c2", "2. Isaac Sim", "step", "eye", "RoboDojo-18, RoboLab-120", col=2, row=1,
                  sub2="evaluators"),
                S("c3", "3. Robot bridge", "step", "arm", "SO-101 or B601-DM", col=2, row=2,
                  sub2="ReBotB601PolicyBridge"),
            ),
            (
                E("ppo", "adp"), E("vla", "adp"), E("adp", "c1"), E("adp", "c2"), E("adp", "c3"),
            ),
            (G("ppo vla adp", "Policy server process"),),
            pitch=340, margin=170,
        ),
        caption="Read from left to right. Each arrow to a client is the same two-way WebSocket link with "
                "msgpack_numpy: observations come in, actions go out.",
        note="Mermaid block 0",
    ),
    # ---------------------------------------------------------------- robotics_transformer
    Entry(
        RT1,
        grid(
            "int-rt1-network", "How RT-1 turns one camera frame into one action",
            "A camera image of 256 x 320 x 3 uint8 and an instruction embedding of 512 numbers go into "
            "EfficientNet-B3 with FiLM, which gives 9 x 9 x 512 features. TokenLearner reduces the 81 tokens to 8. "
            "The window of the last 6 steps holds 6 x (8 + 11) = 114 positions. The Transformer, 8 layers of width "
            "512, gives 11 tokens, integers from 0 to 255, which become the action: 1 mode and 10 numbers.",
            (
                S("img", "Camera image", "input", "camera", "256 x 320 x 3, uint8", col=0, row=0),
                S("enc", "EfficientNet-B3", "step", "network", "with FiLM", col=1, row=0,
                  sub2="9 x 9 x 512 features"),
                S("tl", "TokenLearner", "step", "funnel", "81 tokens to 8", col=2, row=0),
                S("win", "Window", "data", "stack", "last 6 steps", col=3, row=0,
                  sub2="6 x (8 + 11) = 114"),
                S("tr", "Transformer", "step", "network", "8 layers, width 512", col=4, row=0),
                S("txt", "Instruction", "input", "chat", "embedding, 512 numbers", col=0, row=1),
                S("act", "Action", "data", "arm", "1 mode, 10 numbers", col=3, row=1),
                S("tok", "11 tokens", "data", "tags", "integers 0 to 255", col=4, row=1),
            ),
            (
                E("img", "enc"), E("txt", "enc"), E("enc", "tl"), E("tl", "win"), E("win", "tr"),
                E("tok", "act"),
            ),
        ),
        caption="Read the top row from left to right, then down from the Transformer and to the left to the action.",
        note="Mermaid block 0",
        loops=(Loop("tr", "tok", dashed=False),),
    ),
    Entry(
        RT1,
        grid(
            "int-rt1-scripts", "How the scripts of the RT-1 lesson work",
            "The submodule third_party/robotics_transformer is read only: Python code (tokenizers, film_efficientnet, "
            "transformer), 10 *_test.py files and trained_checkpoints/ (rt1main, rt1simreal, rt1multirobot). "
            "install_env.sh writes $RT1_HOME outside git: the venv and uv_python with Python 3.10 and TF 2.11.1, "
            "and the patched t2r/tensor2robot with t2r_pb2.py; $RT1_HOME also holds the tfhub_cache with the "
            "sentence encoder. The Slurm job slurms/robotics_transformer.sh runs these steps: run_upstream_tests.sh on "
            "the test files, pytest tests/ on the code, inspect_checkpoints.py, checkpoint_architecture.py and "
            "network_checks.py on the code and the checkpoints, checkpoint_infer.py on the checkpoints and the "
            "frames of oxe_frames.py and use_embed.py, which use the sentence encoder, and disk_usage.py. All of "
            "them write results/*.json.",
            (
                S("tests", "Upstream tests", "input", "exercise", "10 *_test.py files", col=1, row=0),
                S("code", "Upstream code", "input", "code", "tokenizers, FiLM", col=1, row=1,
                  sub2="EfficientNet, transformer"),
                S("ckpt", "Checkpoints", "data", "database", "rt1main, rt1simreal", col=1, row=3,
                  sub2="rt1multirobot"),
                S("hub", "tfhub_cache", "data", "database", "sentence encoder", col=1, row=4),
                S("venv", "venv", "data", "box", "Python 3.10, TF 2.11.1", col=1, row=5),
                S("t2r", "tensor2robot", "data", "box", "patched, t2r_pb2.py", col=1, row=6),
                S("install", "install_env.sh", "input", "terminal", "", col=0, row=5),
                S("s2", "Upstream tests", "step", "terminal", "run_upstream_tests.sh", col=2, row=0),
                S("s3", "Lesson tests", "step", "shield", "pytest tests/", col=2, row=1),
                S("s4", "Inspect", "step", "search", "inspect_checkpoints.py", col=2, row=2,
                  sub2="architecture, network"),
                S("s5", "Inference", "step", "arm", "checkpoint_infer.py", col=2, row=3),
                S("s6", "Frames, text", "step", "camera", "oxe_frames.py", col=2, row=4,
                  sub2="use_embed.py"),
                S("s7", "Disk usage", "step", "folder", "disk_usage.py", col=2, row=5),
                S("res", "Results", "data", "chart", "results/*.json", col=3, row=2),
            ),
            (
                E("tests", "s2"), E("code", "s3"), E("code", "s4"), E("ckpt", "s4"), E("ckpt", "s5"),
                E("hub", "s6"), E("install", "venv"), E("install", "t2r"),
                E("s2", "res"), E("s3", "res"), E("s4", "res"), E("s5", "res"), E("s7", "res"),
            ),
            (
                G("tests code ckpt", "Upstream"), G("hub venv t2r", "$RT1_HOME"),
                G("s2 s3 s4 s5 s6 s7", "Slurm job, CPU"),
            ),
            pitch=330,
        ),
        caption="The middle frame is the Slurm job robotics_transformer.sh: read each step from its inputs on the "
                "left (the upstream frame is read only) to results/*.json; the frames step feeds the inference step.",
        note="Mermaid block 1",
        loops=(Loop("s6", "s5", dashed=False, via="above"),),
    ),
    # ---------------------------------------------------------------- ros2srrc
    Entry(
        ROS2SRRC,
        grid(
            "int-ros2srrc-arch", "From the client scripts to the hardware and back",
            "The clients of this directory: check_motion.py sends 6 requests and measures the joint error and the "
            "time; run_program.py runs the upstream ExecuteProgram.py with 17 steps. The upstream C++ package "
            "ros2srrc_execution has the nodes move (action /Move), robmove (action /Robmove) and robpose (topic "
            "/Robpose at 20 Hz). check_motion.py sends MoveJ, MoveR and MoveL to move and a PTP pose to robmove; "
            "run_program.py sends to move. move and robmove call move_group (MoveIt 2.12.4, Pilz planner with PTP "
            "and LIN) through MoveGroupInterface. move_group sends a FollowJointTrajectory to the "
            "joint_trajectory_controller at 250 Hz, which runs in the controller manager (ros2_control 4.49.0). "
            "The argument hardware:= selects mock (mock_components/GenericSystem: the command becomes the state) or "
            "gz (gz_ros2_control in gz sim -s, Gz Harmonic 8.10.0 with DART physics). Both feed the "
            "joint_state_broadcaster on /joint_states, which goes back to move_group and, as measured joints, to "
            "check_motion.py; robpose goes to check_motion.py too. The xacro of the robot package, with "
            "to_mock_hardware() for mock, goes to robot_state_publisher (/robot_description) and from there to the "
            "controller manager.",
            (
                S("prg", "Program", "input", "doc", "run_program.py", col=0, row=0,
                  sub2="ExecuteProgram, 17 steps"),
                S("chk", "Motion check", "input", "cube_check", "check_motion.py", col=0, row=1,
                  sub2="6 requests, joint error"),
                S("move", "move", "step", "arm", "action /Move", col=1, row=0, sub2="MoveJ, MoveR, MoveL"),
                S("robmove", "robmove", "step", "pin", "action /Robmove", col=1, row=1, sub2="PTP pose"),
                S("robpose", "robpose", "step", "wifi", "topic /Robpose, 20 Hz", col=1, row=2),
                S("mg", "move_group", "step", "map", "MoveIt 2.12.4, Pilz", col=2, row=0,
                  sub2="MoveGroupInterface"),
                S("jsb", "State broadcaster", "step", "wave", "topic /joint_states", col=2, row=2,
                  sub2="measured joints"),
                S("jtc", "Trajectory controller", "step", "track", "joint_trajectory_controller", col=3, row=0,
                  sub2="250 Hz"),
                S("mock", "Mock hardware", "step", "box", "GenericSystem", col=3, row=1,
                  sub2="command becomes state"),
                S("gz", "Gz sim", "step", "cube_check", "gz_ros2_control", col=3, row=2,
                  sub2="Harmonic 8.10.0, DART"),
                S("cm", "Controller manager", "step", "gear", "ros2_control 4.49.0", col=4, row=0),
                S("hw", "hardware:=", "guard", "question", "mock or gz", col=4, row=1),
                S("rsp", "State publisher", "step", "doc", "/robot_description", col=5, row=0),
                S("urdf", "Robot xacro", "input", "code", "robot package", col=5, row=1,
                  sub2="+ to_mock_hardware()"),
            ),
            (
                E("prg", "move"), E("chk", "move"), E("chk", "robmove"),
                E("move", "mg"), E("robmove", "mg"),
                E("mg", "jtc", "FollowJointTrajectory"), E("jtc", "cm"), E("rsp", "cm"),
                E("hw", "mock", "mock"), E("hw", "gz"), E("mock", "jsb"), E("gz", "jsb"),
            ),
            (G("prg chk", "Clients"), G("move robmove robpose", "Upstream C++")),
            pitch=290, margin=160,
        ),
        caption="Read the top row from left to right. The controller manager picks the hardware below it; both "
                "kinds feed the state broadcaster, whose measured joints go back up to move_group and to the "
                "motion check.",
        note="Mermaid block 0",
        loops=(
            Loop("cm", "hw", dashed=False), Loop("urdf", "rsp", dashed=False, via="above"),
            Loop("jsb", "mg", dashed=False, via="above"),
            Loop("jsb", "chk", dashed=False, via="above"),
            Loop("robpose", "chk", dashed=False, via="above"),
        ),
    ),
    # ---------------------------------------------------------------- rp1
    Entry(
        RP1,
        grid(
            "int-rp1-arch", "The files of RoboParty and the scripts of the RP1 lesson",
            "The lesson reads the files of RoboParty at run time: rp1_description (4 MJCF, 4 URDF, STL meshes), "
            "the configs robots/NAME/configs/*.yaml and the models robots/NAME/models/*.onnx of "
            "roboparty_inference, and roboparty_train with robolab and the task RP1-Flat. Our rp1_common.py reads "
            "the variants, the configs and the loaders. audit_models.py writes results/model_audit.json and "
            "figures/rp1_*.png. mjwarp_check.py runs the model in MuJoCo Warp on a GPU and writes "
            "results/mjwarp_check.json. policy_runner.py (Rp1Simulation) runs an ONNX policy; eval_policy.py writes "
            "results/policy_eval.json and a trace .npz, which rerun_log.py turns into rp1_24dof_walk.rrd. "
            "slurms/rp1_train.sh trains and exports on a GPU: train_report.py writes results/train_proof.json, "
            "and the new exported/policy.onnx goes to eval_policy.py.",
            (
                S("desc", "rp1_description", "input", "humanoid", "4 MJCF, 4 URDF, STL", col=0, row=0),
                S("cfg", "Configs", "input", "doc", "configs/*.yaml", col=0, row=1),
                S("onnx", "ONNX models", "input", "network", "models/*.onnx", col=0, row=2),
                S("train", "Training code", "input", "code", "roboparty_train, robolab", col=0, row=4,
                  sub2="task RP1-Flat"),
                S("common", "rp1_common.py", "step", "gear", "variants, configs", col=1, row=1,
                  sub2="loaders"),
                S("job", "Train job", "step", "terminal", "slurms/rp1_train.sh", gpu=True, col=1, row=4,
                  sub2="train, export"),
                S("audit", "Model audit", "step", "search", "audit_models.py", col=2, row=0),
                S("warp", "MuJoCo Warp check", "step", "cube_check", "mjwarp_check.py", gpu=True, col=2, row=1),
                S("runner", "Policy runner", "step", "humanoid", "policy_runner.py", col=2, row=2,
                  sub2="Rp1Simulation"),
                S("report", "Train report", "step", "chart", "train_report.py", col=2, row=4),
                S("a1", "Audit results", "data", "database", "model_audit.json, figures", col=3, row=0),
                S("w1", "Warp results", "data", "database", "mjwarp_check.json", col=3, row=1),
                S("eval", "Evaluation", "step", "bullseye", "eval_policy.py", col=3, row=2),
                S("new", "New policy", "data", "file_out", "exported/policy.onnx", col=3, row=3),
                S("t1", "Train proof", "data", "database", "train_proof.json", col=3, row=4),
                S("e1", "Eval results", "data", "database", "policy_eval.json", col=4, row=2),
                S("trace", "Trace", "data", "track", "trace .npz", col=4, row=3),
                S("rrd", "Rerun recording", "data", "film", "rp1_24dof_walk.rrd", col=5, row=2),
                S("rr", "Rerun log", "step", "eye", "rerun_log.py", col=5, row=3),
            ),
            (
                E("desc", "common"), E("cfg", "common"), E("common", "audit"), E("common", "warp"),
                E("common", "runner"), E("onnx", "runner"), E("audit", "a1"), E("warp", "w1"),
                E("runner", "eval"), E("eval", "e1"), E("eval", "trace"), E("trace", "rr"),
                E("train", "job"), E("job", "report"), E("job", "new", bend="src"), E("report", "t1"),
            ),
            (G("desc cfg onnx train", "RoboParty files"),),
            pitch=270,
        ),
        caption="Read from left to right. The frame holds the RoboParty files that the lesson reads at run time; "
                "all scripts to the right of it are ours, and the new exported policy goes up into the evaluation.",
        note="Mermaid block 0",
        loops=(Loop("new", "eval", dashed=False, via="above"), Loop("rr", "rrd", dashed=False, via="above")),
    ),
    # ---------------------------------------------------------------- rua
    Entry(
        RUA,
        grid(
            "int-rua-arch", "Our Python agent and plant around the upstream Rust server",
            "Ours, in Python: agent.py with 4 fixed rules, jobs.py for the compiler rebuild, and plant.py with "
            "MuJoCo and the Menagerie SO-101. Upstream, in Rust (third_party/rua): the agent sends a preview or a "
            "job in mm and deg to the command-line client hebbian-rua, which calls the server HTTP interface with "
            "a lease. The Robot Use Compiler (stage 1: structure) makes an immutable compiled job; the Robot Use "
            "Runtime (stage 2: live state) passes it to admission (lease, revision) and then to the motor "
            "controller process (50 Hz, guards). The controller sends a step (targets, seconds, powered) to the "
            "plant and gets the state back (positions, velocities, efforts). The outcome goes back to the server, "
            "and the agent gets a typed outcome and a trace. jobs.py tests whether the compiler gives the same "
            "decision.",
            (
                S("jb", "Compiler test", "input", "exercise", "jobs.py", col=3, row=0,
                  sub2="same decision?"),
                S("ag", "Agent", "input", "chat", "agent.py, 4 fixed rules", col=0, row=1,
                  sub2="preview, job (mm, deg)"),
                S("cli", "hebbian-rua", "step", "terminal", "command-line client", col=1, row=1),
                S("api", "Server", "step", "server", "HTTP interface", col=2, row=1),
                S("cmp", "Compiler", "step", "gear", "stage 1: structure", col=3, row=1),
                S("art", "Compiled job", "data", "lock", "immutable", col=4, row=1),
                S("pl", "Plant", "step", "arm", "plant.py: MuJoCo", col=0, row=2, sub2="Menagerie SO-101"),
                S("ctl", "Motor controller", "step", "dial", "50 Hz, guards", col=2, row=2),
                S("adm", "Admission", "guard", "shield", "lease, revision", col=3, row=2),
                S("run", "Runtime", "step", "refresh", "stage 2: live state", col=4, row=2),
            ),
            (
                E("ag", "cli"), E("cli", "api", "HTTP, lease"), E("api", "cmp"), E("cmp", "art"),
                E("run", "adm"), E("adm", "ctl"), E("ctl", "pl", "step: targets, seconds"),
            ),
            (G("cli api cmp art ctl adm run", "Upstream (Rust)"),),
            pitch=270, margin=160,
        ),
        caption="Read the middle row from left to right, then the lower row from right to left. Dashed arrows "
                "carry outcomes back; the plant answers with its state. Agent, plant and compiler test are ours.",
        note="Mermaid block 0",
        loops=(
            Loop("art", "run", dashed=False), Loop("pl", "ctl", "state: positions, velocities", dashed=False),
            Loop("ctl", "api", "outcome", via="above"), Loop("api", "ag", "typed outcome, trace", via="above"),
            Loop("jb", "cmp"),
        ),
    ),
    # ---------------------------------------------------------------- serving_reliability
    Entry(
        SERVING,
        grid(
            "int-serving-architecture", "One Slurm job: load, fleet, faults and monitor",
            "One Slurm job on one node. experiment.py runs the stages and injects faults: it starts the clients and "
            "sends SIGKILL or SIGSTOP to the servers. The client processes of loadgen.py run a closed loop or a "
            "paced loop with retry and failover and send POST /act. monitor.py samples nvidia-smi, /proc and "
            "/metrics of the servers. The fleet has one replica for each GPU: supervisor.py probes /readyz, starts "
            "and kills server.py, which has an event loop, a model worker and dynamic batching. experiment.py, "
            "the clients and monitor.py write results/*.json, and report.py makes the figures, summary.md and "
            "portfolio.html.",
            (
                S("exp", "Experiment", "input", "flag", "experiment.py, stages", col=0, row=0,
                  sub2="faults: SIGKILL, SIGSTOP"),
                S("c1", "Clients", "step", "person", "loadgen.py, POST /act", col=0, row=1,
                  sub2="closed loop or paced"),
                S("mon", "Monitor", "step", "chart", "monitor.py, samples", col=1, row=2,
                  sub2="nvidia-smi, /proc, /metrics"),
                S("srv", "Server", "step", "server", "server.py, one per GPU", gpu=True, col=1, row=1,
                  sub2="dynamic batching"),
                S("sup", "Supervisor", "guard", "shield", "supervisor.py", col=2, row=1,
                  sub2="probe, start, kill"),
                S("res", "Results", "data", "database", "results/*.json", col=1, row=3),
                S("rep", "Report", "step", "doc", "report.py", col=2, row=3,
                  sub2="figures, summary, HTML"),
            ),
            (
                E("exp", "srv"), E("c1", "srv"), E("exp", "res"), E("c1", "res"),
                E("srv", "sup", "/readyz"), E("res", "rep"),
            ),
            (G("exp c1 mon srv sup", "One Slurm job, one node"),),
            pitch=320, margin=170,
        ),
        caption="Read from the left: the experiment, the clients and the monitor each act on the server and write "
                "the results; the supervisor and the server form one replica for each GPU.",
        note="Mermaid block 0",
        loops=(Loop("exp", "c1", dashed=False), Loop("sup", "srv", "spawn, SIGKILL", dashed=False),
               Loop("mon", "srv", dashed=False, via="above"), Loop("mon", "res", dashed=False)),
    ),
    Entry(
        SERVING,
        grid(
            "int-serving-supervisor-states", "The states of the supervisor",
            "spawn starts a replica in STARTING. When /readyz answers 200, it goes to READY. A process that ends, "
            "or a start timeout (kill), goes from STARTING to BACKOFF. From READY, a process that ends (crash) or 3 "
            "failed probes in a row (hang, kill) go to BACKOFF. When the wait is over, BACKOFF spawns again and "
            "goes to STARTING. More than 5 restarts in 60 s go from BACKOFF to FAILED, the end.",
            (
                S("start", "start", "input", "flag", "", col=0, row=0),
                S("starting", "STARTING", "step", "bolt", "", col=1, row=0),
                S("ready", "READY", "step", "server", "", col=2, row=0),
                S("backoff", "BACKOFF", "step", "clock", "", col=3, row=0),
                S("failed", "FAILED", "guard", "lock", "", col=3, row=1),
                S("end", "end", "data", "flag", "", col=4, row=1),
            ),
            (
                E("start", "starting", "spawn"), E("starting", "ready", "/readyz answers 200"),
                E("ready", "backoff", "crash, or 3 failed probes"), E("failed", "end"),
            ),
            pitch=330, margin=160,
        ),
        caption="Read from left to right. The arrow above the row is a failed start, the arrow under it is the "
                "next spawn after the wait, and more than 5 restarts in 60 s end in FAILED.",
        note="Mermaid block 1",
        loops=(
            Loop("starting", "backoff", "process ends or start timeout", dashed=False, via="above"),
            Loop("backoff", "starting", "wait is over: spawn", dashed=False),
            Loop("backoff", "failed", "over 5 restarts in 60 s", dashed=False),
        ),
    ),
    # ---------------------------------------------------------------- turtlebot3_lime
    Entry(
        LIME,
        grid(
            "int-lime-arch", "The modules of the TurtleBot3 Lime lesson",
            "urdf.py reads the upstream URDF into model/upstream_facts.json; model.py and room.py (walls, objects) "
            "build the MuJoCo model. sim.py (LimeSim) runs it and gives the wheel angles to diffdrive.py "
            "(odometry), the depth image to perception.py, the scan to navigation.py (cost map, A*, MPPI) and to "
            "mapping.py, and its topics to ros_bridge.py. skills.py uses arm.py (inverse kinematics), perception "
            "and navigation; mission.py runs pick and place with the skills and a patrol with bt.py (behavior "
            "tree) and navigation.",
            (
                S("u", "Upstream URDF", "input", "doc", "", col=0, row=2),
                S("f", "Facts", "data", "database", "upstream_facts.json", col=1, row=2),
                S("r", "Room", "input", "layers", "room.py: walls, objects", col=1, row=3),
                S("m", "MuJoCo model", "step", "cube_check", "model.py", col=2, row=2),
                S("s", "Simulator", "step", "refresh", "sim.py: LimeSim", col=3, row=2),
                S("d", "Odometry", "step", "car", "diffdrive.py", col=4, row=0, sub2="wheel angles"),
                S("p", "Perception", "step", "eye", "perception.py", col=4, row=1, sub2="depth image"),
                S("n", "Navigation", "step", "map", "scan, navigation.py", col=4, row=2,
                  sub2="cost map, A*, MPPI"),
                S("g", "Mapping", "step", "lidar", "mapping.py", col=4, row=3, sub2="scan"),
                S("o", "ROS 2 bridge", "step", "wifi", "ros_bridge.py", col=4, row=4, sub2="ROS 2 topics"),
                S("a", "Arm", "input", "arm", "arm.py: inverse kinematics", col=5, row=0),
                S("k", "Skills", "step", "gripper", "skills.py", col=5, row=1),
                S("b", "Behavior tree", "input", "graph", "bt.py", col=5, row=3),
                S("x", "Pick and place", "step", "box", "mission.py", col=6, row=1),
                S("y", "Patrol", "step", "base", "mission.py", col=6, row=2),
            ),
            (
                E("u", "f", "urdf.py"), E("f", "m", "model.py"), E("r", "m"), E("m", "s"),
                E("s", "d"), E("s", "p"), E("s", "n"), E("s", "g"), E("s", "o"),
                E("p", "k"), E("n", "k"), E("k", "x"), E("n", "y"), E("b", "y"),
            ),
            pitch=250,
        ),
        caption="Read from left to right: the URDF and the room become the MuJoCo model, the simulator feeds the "
                "modules in the middle column, and the skills and the behavior tree end in the missions.",
        note="Mermaid block 0",
        loops=(Loop("a", "k", dashed=False),),
    ),
    Entry(
        LIME,
        grid(
            "int-lime-behavior-tree", "The patrol behavior tree of Lime",
            "The root is the sequence Lime patrol, which asks again at each tick. Its children: Battery, which "
            "drains 5 % for each meter, and the selector What now?. The selector tries the sequence Recharge first: "
            "Battery below 30 %?, Go to the charger, Charge. Then the sequence Patrol: For each lookout, the "
            "selector Visit it with Been there? and the sequence go there, look around, check it off; then Go home.",
            (
                S("r", "Lime patrol", "input", "refresh", "sequence", col=0, row=2,
                  sub2="asks again at each tick"),
                S("b", "Battery", "step", "bolt", "drain 5 % for each meter", col=1, row=0),
                S("w", "What now?", "guard", "question", "selector", col=1, row=3),
                S("c", "Recharge", "step", "bolt", "sequence", col=2, row=1),
                S("p", "Patrol", "step", "map", "sequence", col=2, row=4),
                S("c1", "Battery below 30 %?", "guard", "question", "", col=3, row=0),
                S("c2", "Go to the charger", "step", "pin", "", col=3, row=1),
                S("c3", "Charge", "step", "bolt", "", col=3, row=2),
                S("f", "For each lookout", "step", "refresh", "", col=3, row=3),
                S("h", "Go home", "step", "base", "", col=3, row=4),
                S("v", "Visit it", "guard", "question", "selector", col=4, row=3),
                S("v1", "Been there?", "guard", "question", "", col=5, row=3),
                S("v2", "Go and look", "step", "eye", "sequence: go there,", col=5, row=4,
                  sub2="look around, check it off"),
            ),
            (
                E("r", "b"), E("r", "w"), E("w", "c"), E("w", "p"), E("c", "c1"), E("c", "c2"), E("c", "c3"),
                E("p", "f"), E("p", "h"), E("f", "v"), E("v", "v1"), E("v", "v2"),
            ),
            pitch=260,
        ),
        caption="Read the tree from the root on the left. The children of each node run from top to bottom in "
                "their order; a selector takes the first child that does not fail.",
        note="Mermaid block 1",
    ),
    # ---------------------------------------------------------------- vabar
    Entry(
        VABAR,
        grid(
            "int-vabar-loop", "The VABAR loop from a task class to a success rate",
            "A task class (E, R, A, O, p, S) goes to the sampler, which uses a level and a seed to make 30 frozen "
            "instances. The robot program, code or a skill graph, runs each instance and writes an execution "
            "record: s, o, the estimate, a, contacts and the event. The success condition S turns the records into "
            "a success rate with an interval. The failure source of a record goes to an editor, a person or an "
            "agent, who changes the robot program.",
            (
                S("task", "Task class", "input", "book", "(E, R, A, O, p, S)", col=0, row=0),
                S("samp", "Sampler", "step", "dice", "level + seed", col=1, row=0),
                S("inst", "30 instances", "data", "stack", "frozen", col=2, row=0),
                S("prog", "Robot program", "step", "code", "code or skill graph", col=3, row=0),
                S("rec", "Execution record", "data", "film", "s, o, estimate, a", col=4, row=0,
                  sub2="contacts, event"),
                S("cond", "Success condition", "guard", "shield", "S", col=5, row=0),
                S("rate", "Success rate", "data", "chart", "with an interval", col=5, row=1),
                S("fail", "Failure source", "step", "search", "", col=4, row=1),
                S("ed", "Editor", "step", "person", "person or agent", col=3, row=1),
            ),
            (
                E("task", "samp"), E("samp", "inst"), E("inst", "prog"), E("prog", "rec"), E("rec", "cond"),
                E("fail", "ed"),
            ),
            pitch=260,
        ),
        caption="Read the top row from left to right. The lower row is the repair loop: the failure source goes to "
                "an editor, who changes the robot program.",
        note="Mermaid block 0",
        loops=(Loop("cond", "rate", dashed=False), Loop("rec", "fail", dashed=False),
               Loop("ed", "prog", dashed=False, via="above")),
    ),
    Entry(
        VABAR,
        grid(
            "int-vabar-files", "Upstream files and the files of the VABAR lesson",
            "The upstream submodule third_party/VABAR stays unchanged: 1,096 task documents, layouts.py with the "
            "sampler of tool hanging, and the command python -m vabar bench, which runs on a GPU. Our taskdoc.py "
            "reads the task documents. Our sampler.py (levels, rejection sampling) uses layouts.py as a test "
            "oracle and feeds world.py (toy workcell, record, diagnosis) and feedback.py (three editors). "
            "slurms/vabar_routine.sh runs the upstream bench, and upstream_runs.py collects its output. "
            "experiments.py (E1 to E8) uses taskdoc.py, feedback.py, scoring.py (units, Wilson interval, Fisher "
            "test), goal.py (leaves, hold) and upstream_runs.py, and writes results/*.json and figures/*.png; "
            "report.py makes the tables of the README.",
            (
                S("docs", "Task documents", "input", "doc", "1,096 documents", col=0, row=0),
                S("lay", "layouts.py", "input", "code", "tool hanging sampler", col=0, row=1,
                  sub2="test oracle"),
                S("run", "vabar bench", "input", "terminal", "python -m vabar bench", gpu=True, col=0, row=4),
                S("td", "Task reader", "step", "book", "taskdoc.py", col=1, row=0),
                S("sm", "Sampler", "step", "dice", "sampler.py", col=1, row=1, sub2="levels, rejection"),
                S("wd", "Toy world", "step", "cube_check", "world.py", col=2, row=1,
                  sub2="workcell, record, diagnosis"),
                S("ur", "Collector", "step", "folder", "upstream_runs.py", col=2, row=4),
                S("fb", "Feedback", "step", "person", "feedback.py", col=3, row=1, sub2="three editors"),
                S("sc", "Scoring", "step", "sigma", "scoring.py", col=3, row=2,
                  sub2="Wilson interval, Fisher"),
                S("gl", "Goal", "step", "bullseye", "goal.py", col=3, row=3, sub2="leaves, hold"),
                S("ex", "Experiments", "step", "exercise", "experiments.py", col=4, row=1, sub2="E1 to E8"),
                S("res", "Results", "data", "chart", "results/*.json", col=5, row=1, sub2="figures/*.png"),
                S("rp", "Report", "step", "table", "report.py", col=5, row=2, sub2="tables of the README"),
            ),
            (
                E("docs", "td"), E("lay", "sm", dashed=True), E("sm", "wd"), E("wd", "fb"),
                E("run", "ur", "vabar_routine.sh"), E("td", "ex"), E("fb", "ex"), E("sc", "ex"), E("gl", "ex"),
                E("ur", "ex"), E("ex", "res"),
            ),
            (G("docs lay run", "Upstream"),),
            pitch=270, margin=160,
        ),
        caption="Read from left to right. The frame holds the unchanged upstream files, the dashed arrow is a test "
                "oracle, and all other tiles are files of the lesson; experiments.py gathers their output.",
        note="Mermaid block 1",
        loops=(Loop("res", "rp", dashed=False),),
    ),
    # ---------------------------------------------------------------- video_to_data
    Entry(
        V2D,
        grid(
            "int-video-to-data-stages", "Six stages from a video of a person to robot data",
            "A video of a person goes through six stages. 1 Cut the clip: upstream a vision language model, here a "
            "distance rule. 2 Pixels to 3D: upstream MoGe, SAM2, SAM3D, FoundationPose and a hand tracker, here "
            "color markers and depth. 3 Retarget: upstream pink and daqp, here damped least squares. 4 Contact "
            "fingerprint: upstream a Warp kernel, here the same math in NumPy. 5 Ground in physics: upstream an RL "
            "policy with 250 M steps, here a sweep of one correction, then PPO on 6 outputs. 6 Export: the LeRobot "
            "layout, upstream and here. The result is robot data.",
            (
                S("v", "Video", "input", "film", "of a person", col=0, row=0),
                S("s1", "1 Cut the clip", "step", "scissors", "upstream: VLM", col=1, row=0,
                  sub2="here: distance rule"),
                S("s2", "2 Pixels to 3D", "step", "points", "upstream: MoGe, SAM2, ...", col=2, row=0,
                  sub2="here: markers and depth"),
                S("s3", "3 Retarget", "step", "arm", "upstream: pink and daqp", col=3, row=0,
                  sub2="here: damped least squares"),
                S("s4", "4 Contact fingerprint", "step", "hand", "upstream: Warp kernel", col=0, row=1,
                  sub2="here: same math in NumPy"),
                S("s5", "5 Ground in physics", "step", "balance", "upstream: RL, 250 M steps", col=1, row=1,
                  sub2="here: sweep, then PPO"),
                S("s6", "6 Export", "step", "file_out", "LeRobot layout", col=2, row=1,
                  sub2="upstream and here"),
                S("d", "Robot data", "data", "database", "", col=3, row=1),
            ),
            (
                E("v", "s1"), E("s1", "s2"), E("s2", "s3"), E("s4", "s5"), E("s5", "s6"), E("s6", "d"),
            ),
            pitch=290,
        ),
        caption="Read the top row from left to right, then the lower row from left to right. Each tile names the "
                "upstream tool first and the small version of this lesson second.",
        note="Mermaid block 0",
        loops=(Loop("s3", "s4", dashed=False),),
    ),
    # ---------------------------------------------------------------- vipe
    Entry(
        VIPE,
        grid(
            "int-vipe-stages", "The ViPE pipeline, stages 1 to 5",
            "A video goes through the stages. 1 First focal length: upstream GeoCalib, here a guess 20 % too long. "
            "2 Keyframes: upstream flow motion, here 8 fixed keyframes. 3 Frontend: keyframes one by one, focal "
            "length fixed. 4 Backend: all keyframes, focal length free. 5 Dense depth: scale and offset, Eq. 6. The "
            "output is the poses, the focal length and the metric depth. The mask of moving objects and the metric "
            "depth prior go into the frontend and the backend.",
            (
                S("v", "Video", "input", "film", "", col=0, row=1),
                S("i", "1 First focal length", "step", "camera", "upstream: GeoCalib", col=1, row=1,
                  sub2="here: guess 20 % too long"),
                S("k", "2 Keyframes", "step", "stack", "upstream: flow motion", col=2, row=1,
                  sub2="here: 8 fixed keyframes"),
                S("m", "Moving objects", "input", "mask", "mask", col=2, row=0),
                S("p", "Depth prior", "input", "layers", "metric", col=2, row=2),
                S("f", "3 Frontend", "step", "track", "keyframes one by one", col=3, row=1,
                  sub2="focal length fixed"),
                S("b", "4 Backend", "step", "graph", "all keyframes", col=4, row=1, sub2="focal length free"),
                S("d", "5 Dense depth", "step", "layers", "scale and offset, Eq. 6", col=5, row=1),
                S("o", "Output", "data", "database", "poses, focal length", col=5, row=2,
                  sub2="metric depth"),
            ),
            (
                E("v", "i"), E("i", "k"), E("k", "f"), E("f", "b"), E("b", "d"),
                E("m", "f"), E("m", "b"), E("p", "f"), E("p", "b"),
            ),
            pitch=270,
        ),
        caption="Read the middle row from left to right. The mask from above and the depth prior from below go "
                "into both the frontend and the backend; the output sits under the last stage.",
        note="Mermaid block 0",
        loops=(Loop("d", "o", dashed=False),),
    ),
    Entry(
        VIPE,
        grid(
            "int-vipe-drone-task", "Task 11: drone videos with ground truth for ViPE",
            "Flights of the PPO policy and 4 scripted motions, 16 seeds each, are rendered in MuJoCo in a plain and "
            "a textured scene. The render gives video.mp4 at 640 x 480 and gt.npz with the pose, K and the depth. "
            "The real ViPE runs on the videos in the settings dense, fixedK and gtK on a GPU; its errors in focal "
            "length, ATE, RPE, scale and depth come from a comparison with gt.npz. gt.npz also feeds the lesson "
            "bundle adjustment (true flow plus noise), and the video and gt.npz feed the feature tracks "
            "(Shi-Tomasi and Lucas-Kanade).",
            (
                S("fl", "Flights", "input", "drone", "PPO + 4 scripted motions", col=0, row=1,
                  sub2="16 seeds each"),
                S("r", "MuJoCo render", "step", "camera", "plain and textured", col=1, row=1),
                S("v", "video.mp4", "data", "film", "640 x 480", col=2, row=0),
                S("gt", "gt.npz", "data", "database", "pose, K, depth", col=2, row=2),
                S("vp", "Real ViPE", "step", "eye", "dense, fixedK, gtK", gpu=True, col=3, row=0),
                S("ft", "Feature tracks", "step", "track", "Shi-Tomasi", col=3, row=1,
                  sub2="Lucas-Kanade"),
                S("lb", "Lesson BA", "step", "graph", "true flow + noise", col=3, row=3),
                S("ev", "Errors", "guard", "chart", "focal, ATE, RPE", col=4, row=2, sub2="scale, depth"),
            ),
            (
                E("fl", "r"), E("r", "v"), E("r", "gt"), E("v", "vp"), E("gt", "ft"),
                E("gt", "ev"), E("gt", "lb"), E("vp", "ev"),
            ),
            pitch=270,
        ),
        caption="Read from left to right: the render gives a video and its ground truth; the video goes to the "
                "real ViPE and down to the feature tracks, and the ground truth feeds the tracks, the errors of "
                "ViPE and the lesson BA.",
        note="Mermaid block 1",
        loops=(Loop("v", "ft", dashed=False),),
    ),
    # ---------------------------------------------------------------- vlsplat
    Entry(
        VLSPLAT,
        grid(
            "int-vlsplat-pipeline", "The VL-Splat pipeline from step 0 to step 3",
            "RGB images with camera poses go to step 0, the masks: upstream SAM3 and SAM2, here Grounding DINO and "
            "SAM2. Step 1, the lifting, trains 3DGS with a 16-dim feature for each Gaussian and a codebook of "
            "256 x 16 from the images and the masks. Step 2 turns groups into scene graph nodes with a class, a box "
            "and a prompt. Step 3, the refinement, runs every 500 iterations with the CLIP gate and Eq. 6, for 30 "
            "rounds. The output, the features and scene_graph.json, gives the render-level mIoU and the point-level "
            "mIoU.",
            (
                S("i", "RGB images", "input", "camera", "+ camera poses", col=0, row=0),
                S("m", "Step 0: masks", "step", "mask", "upstream: SAM3 + SAM2", gpu=True, col=1, row=0,
                  sub2="here: Grounding DINO + SAM2"),
                S("l", "Step 1: lifting", "step", "splat", "3DGS + 16-dim feature", gpu=True, col=2, row=0,
                  sub2="codebook 256 x 16"),
                S("g", "Step 2: scene graph", "step", "graph", "groups to nodes", gpu=True, col=3, row=0,
                  sub2="class, box, prompt"),
                S("r", "Step 3: refinement", "step", "refresh", "every 500 iterations", gpu=True, col=4, row=0,
                  sub2="CLIP gate, Eq. 6; 30 rounds"),
                S("o", "Output", "data", "database", "features", col=5, row=0, sub2="scene_graph.json"),
                S("e3", "Point-level mIoU", "guard", "chart", "", col=4, row=1),
                S("e2", "Render-level mIoU", "guard", "chart", "", col=5, row=1),
            ),
            (E("i", "m"), E("m", "l"), E("l", "g"), E("g", "r"), E("r", "o")),
            pitch=280, margin=150,
        ),
        caption="Read from left to right; the arrow over the row gives the images to step 1 too, and the output "
                "is scored twice below.",
        note="Mermaid block 0",
        loops=(Loop("i", "l", dashed=False, via="above"), Loop("o", "e2", dashed=False),
               Loop("o", "e3", dashed=False)),
    ),
    Entry(
        VLSPLAT,
        grid(
            "int-vlsplat-steps", "Inside steps 0 to 3 of VL-Splat",
            "Step 0: images/ give sam3_masks/ and sam3_json/ with the labels of 14 prompts, and sam2_masks/ with "
            "automatic masks; merge_sam2_sam3.py merges them into object_mask/ and object_mask_json/. Step 1, "
            "iterations 0 to 15000: 3DGS with a feature f for each Gaussian, render F and compare it with "
            "object_mask, then ProtoNCE on f with Hungarian labels, CE and clustering on C. Step 2: group = "
            "argmax f . C_k; a group is eligible with at least 100 Gaussians at cos >= 0.9; the anisotropic graph "
            "of Eq. 1 gives pieces, 90 % mass and a box; view votes give the class and a target for a thing class. "
            "Step 3, iterations 15000 to 30000: every 500 iterations refit the boxes, then intra (G_in, G_add in the "
            "box), inter (groups of no node in the expanded box), and the CLIP gate of Eq. 5 with the feature update "
            "of Eq. 6.",
            (
                S("a1", "images/", "input", "camera", "", col=0, row=0),
                S("a2", "SAM3 masks", "data", "mask", "sam3_masks/, sam3_json/", col=1, row=0,
                  sub2="labels of 14 prompts"),
                S("a3", "SAM2 masks", "data", "mask", "sam2_masks/", col=1, row=1, sub2="automatic masks"),
                S("a4", "Object masks", "data", "mask", "object_mask/ + json", col=2, row=0,
                  sub2="merge_sam2_sam3.py"),
                S("b1", "3DGS + feature", "step", "splat", "f per Gaussian", col=1, row=2),
                S("b2", "Render F", "step", "eye", "compare with object_mask", gpu=True, col=2, row=2),
                S("b3", "ProtoNCE on f", "step", "sigma", "Hungarian labels, CE", col=3, row=2,
                  sub2="clustering on C"),
                S("c1", "Groups", "step", "stack", "argmax f . C_k", col=3, row=3),
                S("c2", "Eligible", "guard", "funnel", ">= 100 Gaussians", col=2, row=3,
                  sub2="with cos >= 0.9"),
                S("c3", "Anisotropic graph", "step", "graph", "Eq. 1: pieces, 90 % mass", col=1, row=3,
                  sub2="box"),
                S("c4", "View votes", "step", "tags", "class", gpu=True, col=0, row=3,
                  sub2="target if thing class"),
                S("d1", "Refit boxes", "step", "refresh", "every 500 it.", col=0, row=4),
                S("d2", "Intra", "step", "search", "G_in, G_add in box", col=1, row=4),
                S("d3", "Inter", "step", "points", "groups of no node", col=2, row=4,
                  sub2="in the expanded box"),
                S("d4", "CLIP gate", "guard", "shield", "Eq. 5", gpu=True, col=3, row=4,
                  sub2="feature update, Eq. 6"),
            ),
            (
                E("a1", "a2"), E("a1", "a3"), E("a2", "a4"), E("a3", "a4"),
                E("b1", "b2"), E("b2", "b3"),
                E("c1", "c2"), E("c2", "c3"), E("c3", "c4"),
                E("d1", "d2"), E("d2", "d3"), E("d3", "d4"),
            ),
            (
                G("a1 a2 a3 a4", "Step 0"), G("b1 b2 b3", "Step 1: 0 to 15000", "start"), G("c1 c2 c3 c4", "Step 2"),
                G("d1 d2 d3 d4", "Step 3: 15000 to 30000"),
            ),
            pitch=280, margin=150,
        ),
        caption="Read each frame in the direction of its arrows: step 0 and step 1 from left to right, step 2 from "
                "right to left, step 3 from left to right. The arrows between the frames carry the masks and the "
                "groups on.",
        note="Mermaid block 1",
        loops=(Loop("a4", "b2", dashed=False), Loop("b3", "c1", dashed=False), Loop("c4", "d1", dashed=False)),
    ),
    # ---------------------------------------------------------------- xsoma
    Entry(
        XSOMA,
        grid(
            "int-xsoma-loop", "The XSoma loop: simulator, world model, imagination, policy",
            "The simulator (ToySim or MuJoCo Warp) runs 1 step of each robot into the replay buffer of 200 steps. "
            "Windows of 8 steps train the world model wm_step; the buffer also gives start states to the "
            "imagination of 48 steps. The world model, the policy and the task code (reward, fall rule) run the "
            "imagination, which returns G; the gradient of G flows back through all steps into the policy. The "
            "policy sends actions, half with noise, to the simulator, and the task code also runs in the simulator.",
            (
                S("t", "Task code", "input", "code", "reward, fall rule", col=2, row=0),
                S("s", "Simulator", "input", "cube_check", "ToySim / MuJoCo Warp", col=0, row=1),
                S("b", "Replay buffer", "data", "database", "200 steps", col=1, row=1),
                S("w", "World model", "step", "network", "wm_step", col=2, row=1),
                S("i", "Imagination", "step", "light", "48 steps", col=3, row=1),
                S("p", "Policy", "step", "network", "", col=2, row=2),
                S("d", "Gradient of G", "step", "formula", "through all steps", col=3, row=2),
            ),
            (
                E("s", "b", "1 step of each robot"), E("b", "w", "windows of 8 steps"), E("w", "i"), E("p", "i"),
            ),
            pitch=310, margin=150,
        ),
        caption="Read the middle row from left to right; the imagination returns G, the gradient goes to the "
                "policy, and the policy acts in the simulator. The task code on top feeds the simulator and the "
                "imagination.",
        note="Mermaid block 0",
        loops=(
            Loop("b", "i", "start states", dashed=False, via="above"),
            Loop("t", "i", dashed=False), Loop("t", "s", dashed=False),
            Loop("i", "d", "return G", dashed=False), Loop("d", "p", dashed=False),
            Loop("p", "s", "actions, half with noise", dashed=False, via="above"),
        ),
    ),
]

# ---------------------------------------------------------------- internnav (InternData-N1)
INTERNNAV = _doc("internnav")
ENTRIES += [
    Entry(
        INTERNNAV,
        row(
            "int-internnav-pipeline", "From the InternData-N1 download to a navigation benchmark",
            "install.sh downloads 34 scenes of InternData-N1 from the Hugging Face Hub at a pinned commit and "
            "unpacks them. data.py reads the frames, poses, actions and instructions. features.py turns each "
            "frame into ResNet-18 numbers and a depth grid on a GPU. bench.py trains small policies on the "
            "training scenes and scores them on held-out scenes, also without text, vision or depth. The result "
            "files go to results/.",
            S("hub", "InternData-N1", "input", "cloud", "Hub, pinned commit"),
            S("read", "Read", "step", "table", "data.py"),
            S("feat", "Features", "step", "camera", "ResNet-18, depth grid", gpu=True),
            S("train", "Train", "step", "network", "policy.py, 5 seeds", gpu=True),
            S("score", "Score", "step", "chart", "held-out scenes"),
            S("res", "Results", "data", "database", "results/*.json"),
            group=("feat", "score", "Slurm job: internnav_bench.sh"),
            pitch=230,
        ),
        caption="Read from left to right; the dashed frame is the GPU job, the other steps run once on any machine.",
        note="new figure",
    ),
]

ENTRIES += [
    Entry(
        REAL_AGENTS,
        grid(
            "int-real-loop", "The REAL loop: ask, act, compare the world with the goal",
            "The user gives a vague task to the agent. The agent calls one of twelve tools. The world, Isaac Sim, a "
            "real robot or the text twin of this lesson, runs the call and returns an observation to the agent. The "
            "world also updates the world graph. The reward compares the world graph with the goal, and group "
            "reinforcement learning uses the reward to update the agent.",
            (
                S("user", "User", "input", "person", "vague task, answers", col=0, row=0),
                S("agent", "Agent", "step", "network", "memory, next tool call", col=1, row=0),
                S("tools", "12 tools", "step", "code", "navigate, find, ask, pick", col=2, row=0),
                S("world", "World", "step", "stack", "simulator or robot", col=3, row=0),
                S("graph", "World graph", "data", "table", "furniture: contents", col=4, row=0),
                S("reward", "Reward", "guard", "shield", "difference to the goal", col=4, row=1),
                S("rl", "Group RL", "step", "chart", "8 episodes compared", col=1, row=1),
            ),
            (E("user", "agent"), E("agent", "tools"), E("tools", "world"), E("world", "graph"), E("reward", "rl")),
            pitch=250,
        ),
        caption="Read from left to right. The dashed arrows are the two loops: observations return in each step, "
                "updates return after each batch of episodes.",
        note="new figure",
        loops=(Loop("graph", "reward", dashed=False), Loop("rl", "agent", via="above"),
               Loop("world", "agent", "observation", via="above")),
    ),
]
