# SPDX-License-Identifier: Apache-2.0
"""Figures of the integration lessons, part A: ai4animation, anyflow, anysplat, asimov_1, compvla, cosmos3,
dimos, drone_mujoco (perception, rl, safe_offline, splat), exploy and modelopt_inference.

Regenerate: python3 -m tools.readme_figures all --area integrations_a
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, G, S, grid, row  # noqa: F401
from tools.readme_figures.render import Loop

AI4 = "integrations/ai4animation/README.md"
ANYFLOW = "integrations/anyflow/README.md"
ANYSPLAT = "integrations/anysplat/README.md"
ASIMOV = "integrations/asimov_1/README.md"
COMPVLA = "integrations/compvla/README.md"
COSMOS = "integrations/cosmos3/README.md"
DIMOS = "integrations/dimos/README.md"
PERCEPTION = "integrations/drone_mujoco/perception/README.md"
DRONE_RL = "integrations/drone_mujoco/rl/README.md"
SAFE = "integrations/drone_mujoco/safe_offline/README.md"
SPLAT = "integrations/drone_mujoco/splat/README.md"
EXPLOY = "integrations/exploy/README.md"
MODELOPT = "integrations/modelopt_inference/README.md"

ENTRIES = [
    Entry(
        AI4,
        grid(
            "int-ai4animation-overview", "From scripted clips to a robot that must follow them",
            "Scripted trot clips hold 12 joint angles at 60 Hz. A Fourier transform finds their phase. The "
            "generator reads a pose and a command and writes the next 0.5 s; it feeds on its own output. Its poses "
            "go two ways: as animation playback, where the poses are the result, and to the robot in MuJoCo, where "
            "they are motor targets. The robot run is measured: speed, foot sliding, tilt and torque at the limit.",
            (
                S("c", "Trot clips", "input", "legs", "12 joint angles at 60 Hz", col=0, row=0),
                S("g", "Generator", "step", "network", "next 0.5 s from own output", col=1, row=0),
                S("r", "Robot in MuJoCo", "step", "quad", "poses are motor targets", col=2, row=0),
                S("m", "Measured", "data", "chart", "speed, sliding, tilt, torque", col=3, row=0),
                S("p", "Phase", "step", "wave", "Fourier transform", col=1, row=1),
                S("a", "Animation", "step", "film", "poses are the result", col=2, row=1),
            ),
            (E("c", "g"), E("c", "p"), E("g", "r"), E("g", "a"), E("r", "m")),
            pitch=280,
        ),
        caption="Read the top row from left to right: the generator drives the robot. The lower row shows the "
                "phase of the clips and the animation playback of the same poses.",
        note="Mermaid block 0",
    ),
    Entry(
        AI4,
        grid(
            "int-ai4animation-architecture", "Core architecture of the ai4animation lesson",
            "In the data part, gaits.py scripts 80 trot clips and generator.samples cuts them into inputs X (pose, "
            "velocity, command) and outputs Y (the next 16 poses). In the learn part, models.Regressor is the plain "
            "network, models.CodebookMatching has an encoder, an estimator and a decoder, and "
            "models.PeriodicAutoencoder finds the phase of the gait from the clips. In the run part, "
            "generator.rollout predicts each 0.1 s and blends; track.playback shows the animation and track.track "
            "drives the MuJoCo robot with motor targets. track.metrics writes results/results.json for both.",
            (
                S("s", "Trot clips", "input", "legs", "gaits.py, 80 clips", col=0, row=0),
                S("x", "Samples", "step", "table", "generator.samples", sub2="X: pose, Y: next 16 poses",
                  col=0, row=1),
                S("pa", "Phase", "step", "wave", "PeriodicAutoencoder", sub2="phase of the gait", col=1, row=0),
                S("pn", "Plain network", "step", "network", "models.Regressor", col=1, row=1),
                S("cm", "Codebook matching", "step", "tags", "CodebookMatching",
                  sub2="encoder, estimator, decoder", col=1, row=2),
                S("ro", "Rollout", "step", "refresh", "generator.rollout", sub2="predict each 0.1 s, blend",
                  col=2, row=1),
                S("pb", "Playback", "step", "film", "track.playback", sub2="animation", col=3, row=1),
                S("tr", "Track", "step", "quad", "track.track", sub2="MuJoCo, motor targets", col=3, row=2),
                S("me", "Metrics", "data", "chart", "track.metrics", sub2="results/results.json", col=4, row=1),
            ),
            (
                E("s", "pa"), E("x", "pn"), E("x", "cm"), E("pn", "ro"), E("cm", "ro"),
                E("ro", "pb"), E("ro", "tr"), E("pb", "me"), E("tr", "me"),
            ),
            (G("s x", "Data"), G("pa pn cm", "Learn"), G("ro pb tr", "Run")),
            pitch=280,
        ),
        caption="Read the columns from left to right: data, learn, run. The dark line under a tile names the code, "
                "the blue line says what it does.",
        note="Mermaid block 1",
        loops=(Loop("s", "x", dashed=False),),
    ),
    Entry(
        ANYFLOW,
        grid(
            "int-anyflow-architecture", "One AnyFlow clip: student and teacher share the encoder and the decoder",
            "A prompt and a CPU seed go to the UMT5 text encoder (timer text_encoding). The student WanAnyFlow2 "
            "samples with 4 network calls and a 128-basis head; the teacher WanPipeline uses 50 CFG steps, that is "
            "100 calls (timer sampling_step). Both decode with the shared Wan VAE (vae_decode). The MP4 writer "
            "saves the clip with its SHA-256 (postprocess, video_write). OpenCLIP ViT-H-14 scores 16 frames into "
            "clip_scores.json, site_clips.py merges the clips into manifest.json, and summarize.py writes "
            "results/repro_*.json.",
            (
                S("p", "Prompt", "input", "chat", "and a CPU seed", col=0, row=0),
                S("e", "Text encoder", "step", "doc", "UMT5, text_encoding", gpu=True, col=1, row=0),
                S("s", "Student", "step", "network", "WanAnyFlow2, 4 NFE", gpu=True, col=2, row=0),
                S("t", "Teacher", "step", "network", "WanPipeline, 100 NFE", gpu=True, col=2, row=1),
                S("v", "VAE decode", "step", "layers", "shared Wan VAE", gpu=True, col=3, row=0),
                S("m", "MP4 writer", "step", "film", "SHA-256, video_write", col=4, row=0),
                S("c", "CLIP score", "step", "eye", "ViT-H-14, 16 frames", gpu=True, col=5, row=0),
                S("j", "Merge", "step", "folder", "site_clips.py, manifest", col=5, row=1),
                S("r", "Results", "data", "doc", "summarize.py, repro_*.json", col=6, row=0),
            ),
            (
                E("p", "e"), E("e", "s"), E("e", "t"), E("s", "v"), E("t", "v"), E("v", "m"),
                E("m", "c"), E("m", "j"), E("c", "r"), E("j", "r"),
            ),
        ),
        caption="Read the top row from left to right. The lower row holds the teacher, which shares the encoder "
                "and the decoder, and the merge of the clips for the web page.",
        note="Mermaid block 0",
    ),
    Entry(
        ANYSPLAT,
        grid(
            "int-anysplat-stages", "The stages of the AnySplat pipeline on one node",
            "On the CPU: scenes makes 112 MuJoCo scenes with 80 views each and the true K, poses and depth; "
            "fetch_eyeful.py gets a VR-NeRF subset of 786 images; the proof data runs in the background. On GPU 0, "
            "before the parallel stages: the pytest tests, also against gsplat; the bank of AnySplat backgrounds "
            "from 3 training scenes and 1 held-out scene; the bench of fit views per second against batch and "
            "processes. On GPUs 0 to 3 in parallel: the experiment (N = 2 to 64, 3 processes per GPU; K, pose, "
            "depth and held-out views), the VR-NeRF Table 1 rows, the fit of AnySplat against per-scene gsplat with "
            "the batch from the bench, and the proof: gate-corner training with 2 backgrounds and 10 seeds, 5 "
            "processes per GPU. summarize.py writes results/summary.json and the figures.",
            (
                S("sc", "Scenes", "input", "cube_check", "112 scenes, 80 views each", col=0, row=0),
                S("ey", "VR-NeRF subset", "input", "camera", "fetch_eyeful.py, 786 images", col=0, row=3),
                S("be", "Bench", "step", "clock", "fit views per second", gpu=True, col=1, row=1),
                S("te", "Tests", "guard", "shield", "pytest, also gsplat", gpu=True, col=1, row=2),
                S("ba", "Bank", "step", "splat", "AnySplat backgrounds", gpu=True, col=1, row=3),
                S("pd", "Proof data", "data", "database", "in the background", col=2, row=3),
                S("ex", "Experiment", "step", "axes", "N = 2..64, 3 per GPU", gpu=True, col=3, row=0),
                S("fi", "Fit", "step", "splat", "AnySplat against gsplat", gpu=True, col=3, row=1),
                S("pr", "Proof", "step", "bullseye", "gate-corner training", gpu=True, col=3, row=3),
                S("vr", "VR-NeRF", "step", "table", "Table 1 rows", gpu=True, col=3, row=4),
                S("su", "Summary", "data", "doc", "summarize.py, figures", col=4, row=2),
            ),
            (
                E("sc", "ex"), E("sc", "be"), E("sc", "fi"), E("be", "fi", "batch"),
                E("ey", "ba"), E("ey", "vr", bend="src"), E("ba", "pd"), E("pd", "pr"),
                E("ex", "su"), E("fi", "su"), E("pr", "su"), E("vr", "su"),
            ),
            (G("be te ba", "GPU 0, first"), G("ex fi pr vr", "GPU 0..3")),
            pitch=280,
        ),
        caption="Read from left to right. Tiles without the GPU badge run on the CPU; the first frame runs on GPU 0 "
                "before GPUs 0 to 3 run the second frame in parallel.",
        note="Mermaid block 0",
    ),
    Entry(
        ANYSPLAT,
        grid(
            "int-anysplat-model", "The AnySplat model, as upstream builds it",
            "N images of 448 x 448 pixels with values 0 to 1 go through the DINOv2 ViT-L patch embedding (p = 14, "
            "1024 tokens per image, d = 1024), then 24 alternating attention layers (frame attention, then global "
            "attention, with 1 camera token and 4 register tokens per image). The camera head (4 blocks, 4 "
            "iterations) gives 9 numbers: t (3), a quaternion (4), fov_h and fov_w; K follows from "
            "f = (H/2) / (tan(fov/2) + 0.001) with cx = W/2 and cy = H/2 fixed. The DPT depth head gives depth and "
            "confidence per pixel; back-projection makes X = T_wc (d K^-1 [u, v, 1]). The Gaussian head (DPT "
            "features and a 7 x 7 convolution on the image) gives 83 values and 1 confidence per pixel. "
            "Voxelization with eps = 0.002 takes the softmax of the confidence in each voxel and the weighted mean "
            "of centres and values. The adapter applies the opacity sigmoid, the scale 0.001 softplus (max 0.3), "
            "a unit quaternion and SH degree 4. gsplat rasterizes with the covariances given, on a white "
            "background.",
            (
                S("i", "Images", "input", "camera", "N x 448 x 448, values 0..1", col=0, row=0),
                S("pe", "Patch embed", "step", "matrix", "DINOv2 ViT-L, p = 14", col=1, row=0),
                S("aa", "Attention", "step", "network", "24 layers, frame + global", col=2, row=0),
                S("ch", "Camera head", "step", "axes", "t, quaternion, 2 fov", col=3, row=0),
                S("kp", "K from fov", "step", "formula", "cx = W/2, cy = H/2 fixed", col=4, row=0),
                S("dh", "Depth head", "step", "layers", "DPT, depth + confidence", col=3, row=1),
                S("bp", "Back-project", "step", "points", "X = T_wc d K^-1 [u, v, 1]", col=4, row=1),
                S("gh", "Gaussian head", "step", "splat", "83 values + 1 confidence", col=3, row=2),
                S("vx", "Voxelize", "step", "stack", "eps = 0.002, softmax", col=4, row=2),
                S("ad", "Adapter", "step", "wand", "opacity, scale, SH 4", col=5, row=2),
                S("ra", "Rasterize", "step", "eye", "gsplat, white background", col=6, row=2),
            ),
            (
                E("i", "pe"), E("pe", "aa"), E("aa", "ch"), E("aa", "dh"), E("aa", "gh"), E("ch", "kp"),
                E("dh", "bp"), E("gh", "vx"), E("vx", "ad"), E("ad", "ra"),
            ),
        ),
        caption="Read the top row from left to right; the attention output splits into three heads. The vertical "
                "arrows give K to the back-projection and the points to the voxelization.",
        note="Mermaid block 1",
        loops=(Loop("kp", "bp", dashed=False), Loop("bp", "vx", dashed=False)),
    ),
    Entry(
        ANYSPLAT,
        grid(
            "int-anysplat-bank", "AnySplat as a background provider for the gate-corner network",
            "32 photos of a room (Eyeful Tower, MIT) go through one AnySplat forward pass, 1 s on an H200. The "
            "AnySplatScene holds the Gaussians and the predicted cameras. build_bank renders from random poses "
            "near the cameras (shift 0.15 x spread, turn up to 10 deg, roll up to 20 deg) and draws again when the "
            "mean alpha is under 0.9. bank.npz holds N images of 256 x 192. keypoint_data.build_split puts a bank "
            "image into the sky pixels (segment id -1), and train_keypoints.train learns the gate-corner heatmaps.",
            (
                S("p", "32 photos", "input", "camera", "a room, Eyeful Tower", col=0, row=0),
                S("a", "AnySplat", "step", "network", "1 s on an H200", gpu=True, col=1, row=0),
                S("s", "AnySplatScene", "data", "splat", "Gaussians, cameras", col=2, row=0),
                S("b", "Build bank", "step", "dice", "random poses near cameras", gpu=True, col=3, row=0),
                S("k", "bank.npz", "data", "database", "N images, 256 x 192", col=4, row=0),
                S("d", "Build split", "step", "mask", "sky pixels := bank image", col=5, row=0),
                S("t", "Train", "step", "network", "gate-corner heatmaps", gpu=True, col=6, row=0),
            ),
            tuple(E(a, b) for a, b in zip("pasbkd", "asbkdt")),
        ),
        caption="Read from left to right: photos of a room become a 3D scene, the scene gives background images, "
                "and the backgrounds replace the sky of the training images.",
        note="Mermaid block 2",
    ),
    Entry(
        ASIMOV,
        grid(
            "int-asimov-1-architecture", "Core architecture of the Asimov-1 lesson",
            "model.py loads the upstream MJCF and URDF from third_party/asimov-1 and the numbers of the manual "
            "pages (with links); it audits the model and adds the actuators. actuators.py computes the inertia, "
            "damping and delay; kinematics.py the leg chain, the ankle map and the torques; balance.py the stand, "
            "the capture point and LQR; gait.py, from kinematics.py, the LIP walk and the inverse dynamics. "
            "experiments.py runs E1 to E8 from all four and writes results/*.json, which figures.py draws. demo.py "
            "renders MuJoCo images of the model. On the training side, mjlab_task.py defines a velocity task from "
            "the upstream model, train_asimov.py trains it with PPO on a GPU, and eval_asimov.py writes its results "
            "to the same folder.",
            (
                S("u", "Upstream model", "input", "humanoid", "MJCF, URDF: asimov-1", col=0, row=0),
                S("t", "mjlab_task.py", "step", "bullseye", "velocity task", col=1, row=0),
                S("tr", "train_asimov.py", "step", "network", "PPO", gpu=True, col=2, row=0),
                S("ev", "eval_asimov.py", "step", "eye", "policy rollouts", gpu=True, col=3, row=0),
                S("ac", "actuators.py", "step", "dial", "inertia, damping, delay", col=2, row=1),
                S("man", "Manual pages", "input", "book", "numbers with links", col=0, row=2),
                S("mo", "model.py", "step", "doc", "load, audit, add actuators", col=1, row=2),
                S("ki", "kinematics.py", "step", "legs", "chain, ankle map, torques", col=2, row=2),
                S("ex", "experiments.py", "step", "cube_check", "E1 to E8", col=4, row=2),
                S("r", "Results", "data", "database", "results/*.json", col=5, row=2),
                S("f", "figures.py", "step", "chart", "draws the figures", col=6, row=2),
                S("d", "demo.py", "step", "camera", "MuJoCo images", col=1, row=3),
                S("ga", "gait.py", "step", "track", "LIP walk, inverse dynamics", col=3, row=3),
                S("ba", "balance.py", "step", "balance", "stand, capture point, LQR", col=2, row=4),
            ),
            (
                E("u", "t"), E("u", "mo"), E("t", "tr"), E("tr", "ev"), E("ev", "r"),
                E("man", "mo"), E("mo", "ac"), E("mo", "ki"), E("mo", "ba"),
                E("ki", "ex"), E("ki", "ga"), E("ac", "ex"), E("ga", "ex"), E("ba", "ex"),
                E("ex", "r"), E("r", "f"),
            ),
        ),
        caption="Read the middle row from left to right: model.py feeds the lesson modules, experiments.py writes "
                "the results. The top row trains the velocity task; demo.py renders images from model.py.",
        note="Mermaid block 0",
        loops=(Loop("mo", "d", dashed=False),),
    ),
    Entry(
        COMPVLA,
        grid(
            "int-compvla-architecture", "Core architecture of the CompVLA reproduction",
            "convert.sh runs the official conversion code on the CPU over the released demonstrations (4 tasks, "
            "442 episodes). It writes the training sets (the first 100 episodes of a task) and the held-out sets "
            "(the other 7 to 15 episodes). slurms/compvla_train.sh runs the official train.py on one GPU for each "
            "task, from the training set, the start weights lerobot/pi0_base and the gated PaliGemma tokenizer. "
            "The job writes a checkpoint each 10,000 steps, and train_report.py reports loss, speed and memory. "
            "open_loop_eval.py compares the predicted chunk of each checkpoint against the held-out "
            "demonstration. Both write results/*.json and figures/*.png.",
            (
                S("pi0", "Start weights", "input", "weight", "lerobot/pi0_base", col=2, row=0),
                S("rep", "train_report.py", "step", "chart", "loss, speed, memory", col=4, row=0),
                S("zip", "Demonstrations", "input", "film", "4 tasks, 442 episodes", col=0, row=1),
                S("conv", "convert.sh", "step", "file_out", "official code, CPU", col=1, row=1),
                S("ts", "Training sets", "data", "database", "first 100 episodes", col=2, row=1),
                S("job", "compvla_train.sh", "step", "network", "train.py, 1 GPU per task", gpu=True,
                  col=3, row=1),
                S("ckpt", "Checkpoints", "data", "stack", "each 10,000 steps", col=4, row=1),
                S("eval", "open_loop_eval.py", "step", "cube_check", "chunk against the demo", gpu=True,
                  col=5, row=1),
                S("res", "Results", "data", "doc", "results/*.json, figures/", col=6, row=1),
                S("tok", "Tokenizer", "input", "lock", "PaliGemma, gated", col=2, row=2),
                S("held", "Held-out sets", "data", "database", "other 7 to 15 episodes", col=2, row=3),
            ),
            (
                E("zip", "conv"), E("conv", "ts"), E("conv", "held"), E("pi0", "job"), E("ts", "job"),
                E("tok", "job"), E("job", "ckpt"), E("job", "rep"), E("ckpt", "eval"), E("held", "eval"),
                E("eval", "res"), E("rep", "res"),
            ),
        ),
        caption="Read the middle row from left to right. The start weights and the tokenizer join the training "
                "job; the held-out sets go straight to the open-loop test.",
        note="Mermaid block 0",
    ),
    Entry(
        COSMOS,
        grid(
            "int-cosmos3-cluster", "The Cosmos 3 lesson on the cluster",
            "On the login node, with internet: install_env.sh runs uv sync and installs the hf command and FFmpeg, "
            "then the glibc audit; install_libero_env.sh installs Python 3.10, robosuite and LIBERO; "
            "fetch_assets.py checks the size, then downloads; fetch_inputs.sh gets 3 sample files with SHA-256. "
            "They write into the data directory: venv (Python 3.13, torch 2.10), libero_venv (Python 3.10, mujoco "
            "2.3.7), and hf_home, checkpoints, data and inputs. The Slurm jobs need no internet: cosmos3_tests.sh "
            "on a CPU node without GPU, cosmos3_infer.sh on a GPU node with 1 GPU, cosmos3_libero_eval.sh on a GPU "
            "node with 1 GPU with 80 GB. All three use the venv; the inference and the LIBERO evaluation also use "
            "the downloads, and the evaluation uses libero_venv. Dashed arrows: each job reads the code of "
            "third_party/cosmos-framework, read only. The jobs write outputs, libero_eval and logs into the data "
            "directory, and the lesson keeps JSON, JSONL and PNG files in integrations/cosmos3/results.",
            (
                S("i1", "install_env.sh", "input", "terminal", "uv sync, hf, FFmpeg, audit", col=0, row=0),
                S("f1", "fetch_assets.py", "input", "cloud", "size check, download", col=0, row=1),
                S("f2", "fetch_inputs.sh", "input", "cloud", "3 samples with SHA-256", col=0, row=2),
                S("i2", "install_libero_env.sh", "input", "terminal", "Python 3.10, LIBERO", col=0, row=3),
                S("v", "venv", "data", "box", "Python 3.13, torch 2.10", col=1, row=0),
                S("hf", "Downloads", "data", "database", "checkpoints, data, inputs", col=1, row=1),
                S("lv", "libero_venv", "data", "box", "Python 3.10, mujoco 2.3.7", col=1, row=3),
                S("sub", "cosmos-framework", "input", "code", "submodule, read only", col=1.6, row=4),
                S("t", "cosmos3_tests.sh", "guard", "shield", "CPU node, no GPU", col=2.8, row=0),
                S("n", "cosmos3_infer.sh", "step", "network", "GPU node, 1 GPU", gpu=True, col=2.8, row=1),
                S("e", "cosmos3_libero_eval.sh", "step", "arm", "1 GPU with 80 GB", gpu=True, col=2.8, row=3),
                S("out", "Outputs", "data", "folder", "outputs, libero_eval, logs", col=3.8, row=1),
                S("res", "Results", "data", "doc", "JSON, JSONL, PNG", col=4.8, row=1),
            ),
            (
                E("i1", "v"), E("f1", "hf"), E("f2", "hf"), E("i2", "lv"),
                E("v", "t", bend="src"), E("v", "n", bend="src"), E("v", "e", bend="src"),
                E("hf", "n", bend="src"), E("hf", "e", bend="src"), E("lv", "e", bend="src"),
                E("sub", "t", dashed=True, bend="src"), E("sub", "n", dashed=True, bend="src"),
                E("sub", "e", dashed=True, bend="src"),
                E("t", "out"), E("n", "out"), E("e", "out"), E("out", "res"),
            ),
            (G("i1 f1 f2 i2", "Login node"), G("v hf lv", "Data directory"), G("t n e", "Slurm jobs")),
            pitch=320, margin=170,
        ),
        caption="Read from left to right: the login node fills the data directory, and the Slurm jobs run "
                "without internet. Dashed arrows carry the framework code that each job reads.",
        note="Mermaid block 0",
    ),
    Entry(
        COSMOS,
        grid(
            "int-cosmos3-action-numbers", "From a recorded action to model numbers",
            "A stored LIBERO action has 7 numbers: position 3, axis-angle 3, gripper 1. The rotation becomes a "
            "matrix; rot6d keeps its first 2 columns, so the action has 10 numbers. Each number is scaled with q01 "
            "and q99 to -1 ... 1 and clamped, then padded to 64 slots. Row 5 of the action table maps the 64 "
            "numbers to 4,096. Each step becomes one token: 16 tokens.",
            (
                S("a", "Stored action", "input", "database", "7 numbers", col=0, row=0),
                S("b", "Rotation", "step", "axes", "as a matrix", col=1, row=0),
                S("c", "rot6d", "step", "matrix", "2 columns, 10 numbers", col=2, row=0),
                S("d", "Scale", "step", "ruler", "q01, q99 to -1 ... 1, clamp", col=3, row=0),
                S("e", "Pad", "step", "stack", "to 64 slots", col=4, row=0),
                S("f", "Action table", "step", "table", "row 5: 64 to 4,096", col=5, row=0),
                S("g", "Tokens", "data", "tags", "one for each step: 16", col=6, row=0),
            ),
            tuple(E(a, b) for a, b in zip("abcdef", "bcdefg")),
        ),
        caption="Read from left to right: each step changes the 7 numbers of a recorded action until they are "
                "16 tokens of the model.",
        note="Mermaid block 1",
    ),
    Entry(
        COSMOS,
        row(
            "int-cosmos3-closed-loop", "The LIBERO policy in a closed loop",
            "The client (Python 3.10, MuJoCo, 8 simulators) first sends GET / and waits until the model is in "
            "memory. Then, until success or 520 steps: it sends POST /predict_batch with one picture of 256 x 512 "
            "for each simulator and the instruction; the policy server (Python 3.13, 1 GPU) runs 30 denoising "
            "steps and answers with one chunk of 16 actions x 10 numbers for each simulator; the client turns "
            "rot6d into axis-angle and the gripper into -1 ... 1, then runs 16 simulator steps.",
            S("s1", "1. Wait", "input", "clock", "GET /: model in memory"),
            S("s2", "2. Send pictures", "step", "camera", "POST /predict_batch"),
            S("s3", "3. Denoise", "step", "network", "30 steps", gpu=True),
            S("s4", "4. Action chunk", "data", "file_out", "16 actions, 10 numbers"),
            S("s5", "5. Execute", "step", "arm", "16 simulator steps"),
            group=("s3", "s4", "Policy server"),
            feedback=("s5", "s2", "until success or 520 steps"),
        ),
        caption="Read the numbered steps from left to right. The frame holds the server side, the other steps run "
                "in the client; the dashed arrow repeats steps 2 to 5.",
        note="Mermaid block 2",
    ),
    Entry(
        DIMOS,
        grid(
            "int-dimos-architecture", "Two paths from an agent to the simulated SO-101",
            "Two agents send JSON-RPC requests: the ScriptedAgent of agent.py and the DimOS Agent, which replays "
            "fixtures/move_box.json. Path A is our model in one process: the ScriptedAgent calls the Endpoint of "
            "mechanism.py as a function, and the Endpoint calls TableSkills of skills.py. Path B is the real DimOS "
            "in three processes: both agents reach the McpServer over HTTP, on the port from the Session; the "
            "McpServer calls the So101Skills module of dimos_app.py by RPC over Zenoh, and So101Skills streams "
            "joint_state to the JointLogger module. Both paths drive the TableRobot of skills.py, which acts in "
            "the TableWorld: the MuJoCo SO-101 and a box.",
            (
                S("sa", "ScriptedAgent", "input", "code", "agent.py, JSON-RPC", col=0, row=0),
                S("da", "DimOS Agent", "input", "chat", "replays move_box.json", col=0, row=1),
                S("ep", "Endpoint", "step", "plug", "mechanism.py, function call", col=1, row=0),
                S("ts", "TableSkills", "step", "tags", "skills.py", col=2, row=0),
                S("mcp", "McpServer", "step", "server", "HTTP, port from Session", col=1, row=1),
                S("sk", "So101Skills", "step", "gear", "module, dimos_app.py", col=2, row=1),
                S("jl", "JointLogger", "step", "chart", "module, reads the stream", col=2, row=2),
                S("tr", "TableRobot", "step", "arm", "skills.py", col=3, row=0),
                S("w", "TableWorld", "step", "cube_check", "MuJoCo SO-101 and box", col=4, row=0),
            ),
            (
                E("sa", "ep"), E("ep", "ts"), E("ts", "tr"), E("sa", "mcp"), E("da", "mcp"),
                E("mcp", "sk", "RPC over Zenoh"), E("sk", "tr"), E("tr", "w"),
            ),
            (G("sa da", "Agents"), G("ep ts", "Path A: our model, one process"),
             G("mcp sk jl", "Path B: real DimOS, 3 processes")),
            pitch=300, margin=150,
        ),
        caption="Read from left to right. The top frame is path A in one process, the lower frame is path B in "
                "three processes; both end at the same TableRobot.",
        note="Mermaid block 0",
        loops=(Loop("sk", "jl", "joint_state", dashed=False),),
    ),
    Entry(
        PERCEPTION,
        grid(
            "int-drone-perception-stages", "Stage map of the drone perception lesson",
            "scene/course.py builds the X2 drone and 3 gates. Every part starts from this scene: part 1, the camera "
            "model (K, MuJoCo to OpenCV); part 2, calibration (checkerboard, distortion); part 3, frames (SE(3), "
            "quaternions); part 4, features (ORB, SIFT, E, H), which also uses part 3; part 5, the gate pose "
            "(colour detector and PnP), which also uses part 1; and the data of part 6 (domain randomization and a "
            "background provider). The part 6 sweep trains on the GPU: 135 runs in 3 jobs. Part 7 exports ONNX "
            "and JSON for the edge and ROS 2 stages in other folders.",
            (
                S("s", "Course scene", "input", "drone", "course.py: X2 + 3 gates", col=2.5, row=0),
                S("p1", "1. Camera model", "step", "camera", "K, MuJoCo to OpenCV", col=0, row=1),
                S("p2", "2. Calibration", "step", "table", "checkerboard, distortion", col=1, row=1),
                S("p3", "3. Frames", "step", "axes", "SE(3), quaternions", col=2, row=1),
                S("p4", "4. Features", "step", "points", "ORB, SIFT, E, H", col=3, row=1),
                S("p5", "5. Gate pose", "step", "bullseye", "colour detector + PnP", col=4, row=1),
                S("d", "6. Data", "step", "dice", "randomization, backgrounds", col=5, row=1),
                S("t", "6. Sweep", "step", "network", "135 runs, 3 jobs", gpu=True, col=5, row=2),
                S("o", "7. Export", "step", "file_out", "ONNX + JSON", col=4, row=2),
                S("e", "Edge, ROS 2", "step", "cpu", "other folders", col=3, row=2),
            ),
            (E("p3", "p4"), E("t", "o"), E("o", "e")),
        ),
        caption="Read the scene first: it feeds all parts in the middle row. The arrow under the row joins part 1 "
                "to part 5; part 6 turns down and the bottom row runs from right to left.",
        note="Mermaid block 0",
        loops=tuple(Loop("s", k, dashed=False) for k in ("p1", "p2", "p3", "p4", "p5", "d"))
        + (Loop("p1", "p5", dashed=False), Loop("d", "t", dashed=False)),
    ),
    Entry(
        PERCEPTION,
        grid(
            "int-drone-perception-frames", "The frames of one camera image",
            "The world frame W has z up. T_WB, from the freejoint qpos (wxyz), gives the body frame B of the X2. "
            "T_BC, from pos and xyaxes of the camera 'front', gives the MuJoCo camera frame C: -z forward, y up. "
            "diag(1, -1, -1) turns it into the OpenCV camera frame: +z forward, y down. K maps it to the pixel "
            "(u, v), with pixel centres at integers.",
            (
                S("w", "World W", "input", "axes", "z up", col=0, row=0),
                S("b", "Body B", "step", "drone", "X2", col=1, row=0),
                S("c", "MuJoCo camera C", "step", "camera", "-z forward, y up", col=2, row=0),
                S("o", "OpenCV camera", "step", "eye", "+z forward, y down", col=3, row=0),
                S("p", "Pixel (u, v)", "data", "points", "centres at integers", col=4, row=0),
            ),
            (
                E("w", "b", "T_WB: qpos (wxyz)"), E("b", "c", "T_BC: pos, xyaxes"),
                E("c", "o", "diag(1, -1, -1)"), E("o", "p", "K"),
            ),
            pitch=340,
        ),
        caption="Read from left to right: each arrow names the transform from one frame to the next.",
        note="Mermaid block 1",
    ),
    Entry(
        DRONE_RL,
        grid(
            "int-drone-rl-stages", "Stage map of the drone RL lesson",
            "scene/course.py builds the X2 with 3 mocap gates and the front and chase cameras. x2_gate_env.py adds "
            "the CTBR action, the rate loop and the mixer, wind, model errors and noise. Three trainings start "
            "from the environment: pid_baseline.py (a cascade PID), PPO stage A (nominal model, fixed track) and PPO "
            "from scratch in the stage B conditions. PPO stage B continues stage A on random tracks and "
            "conditions. evaluate.py tests all four policies on heldout_v1, 256 episodes. dataset.py records 1M "
            "transitions with h from stage A and the PID. export.py writes stage B as safetensors and ONNX for "
            "the CPU notebook in kaggle/ and for the Hugging Face staging folder with the model card.",
            (
                S("s", "Course scene", "input", "drone", "X2 + 3 mocap gates", col=0, row=1),
                S("e", "x2_gate_env.py", "step", "gear", "CTBR, rate loop, mixer", col=1, row=1),
                S("sc", "PPO from scratch", "step", "network", "stage B conditions", col=2, row=0),
                S("pid", "pid_baseline.py", "step", "dial", "cascade PID", col=2, row=1),
                S("a", "PPO stage A", "step", "network", "nominal, fixed track", col=2, row=2),
                S("b", "PPO stage B", "step", "network", "random tracks, conditions", col=2, row=3),
                S("d", "dataset.py", "data", "database", "1M transitions + h", col=3, row=1),
                S("ev", "evaluate.py", "step", "cube_check", "heldout_v1, 256 episodes", col=4, row=2),
                S("x", "export.py", "step", "file_out", "safetensors, ONNX", col=2, row=4),
                S("k", "kaggle/", "data", "book", "CPU notebook", col=3, row=4),
                S("h", "HF staging", "data", "cloud", "folder, model card", col=4, row=4),
            ),
            (
                E("s", "e"), E("e", "sc"), E("e", "pid"), E("e", "a"),
                E("pid", "d"), E("a", "d"), E("a", "ev"),
                E("sc", "ev"), E("b", "ev"), E("x", "k"),
            ),
            pitch=280,
        ),
        caption="Read from left to right: the environment trains three policies, stage A goes on to stage B. "
                "evaluate.py tests all four, dataset.py records stage A and the PID, export.py ships stage B.",
        note="Mermaid block 0",
        loops=(Loop("a", "b", dashed=False), Loop("b", "x", dashed=False), Loop("pid", "ev", dashed=False),
               Loop("x", "h", dashed=False)),
    ),
    Entry(
        DRONE_RL,
        grid(
            "int-drone-rl-rates", "Control loop rates of the drone environment",
            "The policy runs at 50 Hz and sends the action a_t (CTBR) to the latency buffer. The buffer passes "
            "a_(t - latency), with a latency of 0 to 40 ms, to the rate loop and mixer at 250 Hz. For 5 ticks, the "
            "rate loop computes tau = J K (omega_des - omega_gyro) + omega x J omega and sends 4 desaturated rotor "
            "thrust commands to MuJoCo, which runs 2 physics steps at 500 Hz with a first-order motor lag. Then "
            "MuJoCo returns a noisy observation to the policy.",
            (
                S("p", "Policy", "input", "network", "50 Hz", col=0, row=0),
                S("l", "Latency buffer", "step", "clock", "0 to 40 ms", col=1, row=0),
                S("r", "Rate loop, mixer", "step", "dial", "250 Hz, desaturated", col=2, row=0),
                S("m", "MuJoCo", "step", "drone", "500 Hz, motor lag", col=3, row=0),
            ),
            (
                E("p", "l", "a_t (CTBR)"), E("l", "r", "a_(t - latency)"), E("r", "m", "4 rotor thrusts"),
            ),
            pitch=320,
        ),
        caption="Read from left to right. The inner dashed arrow repeats 5 ticks of 2 physics steps; the outer "
                "dashed arrow returns the noisy observation to the policy.",
        note="Mermaid block 1",
        loops=(Loop("m", "r", "5 ticks"), Loop("m", "p", "noisy observation", lane=1)),
    ),
    Entry(
        SAFE,
        grid(
            "int-drone-safe-offline-architecture", "Safe offline RL on the X2 gate course",
            "scripted.py flies a gate pilot with noise and random actions and writes an HDF5 data set with the "
            "schema of rl/dataset.py; rl/dataset.py of the drone RL lesson (PPO, PID, random) gives the second data "
            "set. data.py adds the l(x) labels and the z range. run.py train trains EpiFlow, BC or IQL, one process "
            "for each run, round robin over the GPUs. export.py writes ONNX and JSON. heldout.py runs the "
            "run_shard of rl/evaluate.py in 16 CPU processes, run.py summary computes Wilson intervals, and "
            "stage_hf.py fills the Hugging Face folder, for EpiFlow only.",
            (
                S("s", "scripted.py", "input", "drone", "gate pilot, noise, random", col=0, row=0),
                S("rl", "rl/dataset.py", "input", "database", "PPO, PID, random", col=0, row=1),
                S("h5", "HDF5 data set", "data", "database", "schema of rl/dataset.py", col=1, row=0),
                S("l", "data.py", "step", "tags", "l(x) labels, z range", col=2, row=0),
                S("t", "run.py train", "step", "network", "EpiFlow, BC, IQL", gpu=True, col=3, row=0),
                S("e", "heldout.py", "step", "cube_check", "16 CPU processes", col=4, row=0),
                S("sum", "run.py summary", "step", "chart", "Wilson intervals", col=5, row=0),
                S("hf", "stage_hf.py", "data", "cloud", "HF folder, EpiFlow only", col=6, row=0),
                S("x", "export.py", "step", "file_out", "ONNX + JSON", col=4, row=1),
            ),
            (
                E("s", "h5"), E("rl", "h5", dashed=True), E("h5", "l"), E("l", "t"), E("t", "e"), E("t", "x"),
                E("e", "sum"), E("sum", "hf"),
            ),
        ),
        caption="Read the top row from left to right. The dashed arrow brings the shared data of the drone RL "
                "lesson; export.py branches off after training.",
        note="Mermaid block 0",
    ),
    Entry(
        SPLAT,
        grid(
            "int-drone-splat-stages", "Stage map of the splat lesson",
            "Part 1, splats: fetch_scenes.py gets the Mip-NeRF 360 scenes garden and room, and train_splat.py "
            "trains gsplat for 7k and 30k steps; an own video (ViPE, prepare_vipe.py) can replace the download. "
            "Part 2, composite and experiments: align.py finds gravity, scale and origin; background.py renders "
            "gsplat RGB, depth and alpha; foreground.py renders raycaster RGB and depth; composite() makes a "
            "per-pixel depth test. bench_composite.py measures frames per second, and rl_budget.py turns them "
            "into the wall time of pixel PPO. perception_data.py builds the banks and the hybrid data, and "
            "perception_exp.py runs 4 conditions x 10 seeds.",
            (
                S("f", "fetch_scenes.py", "input", "cloud", "Mip-NeRF 360 scenes", col=0, row=0),
                S("v", "Own video", "input", "film", "ViPE, prepare_vipe.py", col=0, row=1),
                S("t", "train_splat.py", "step", "splat", "gsplat, 7k and 30k steps", gpu=True, col=1, row=0),
                S("a", "align.py", "step", "axes", "gravity, scale, origin", col=2, row=0),
                S("bg", "background.py", "step", "splat", "gsplat RGB, depth, alpha", gpu=True, col=3, row=0),
                S("fg", "foreground.py", "step", "drone", "raycaster RGB, depth", gpu=True, col=3, row=1),
                S("c", "composite()", "step", "layers", "per-pixel depth test", gpu=True, col=4, row=0),
                S("bc", "bench_composite.py", "step", "clock", "frames/s", gpu=True, col=5, row=0),
                S("rb", "rl_budget.py", "step", "chart", "pixel PPO wall time", gpu=True, col=6, row=0),
                S("pd", "perception_data.py", "step", "database", "banks, hybrid data", gpu=True, col=5, row=1),
                S("pe", "perception_exp.py", "step", "network", "4 conditions x 10 seeds", gpu=True,
                  col=6, row=1),
            ),
            (
                E("f", "t"), E("v", "t", dashed=True), E("t", "a"), E("a", "bg"), E("bg", "c"), E("fg", "c"),
                E("c", "bc"), E("c", "pd"), E("bc", "rb"), E("pd", "pe"),
            ),
            (G("f v t", "Part 1: splats"), G("a bg fg c bc rb pd pe", "Part 2: composite and experiments")),
            pitch=270, margin=170,
        ),
        caption="Read from left to right. The dashed arrow is the optional own video; in part 2 the background "
                "and the foreground meet in the depth composite, which feeds the benchmark and the perception data.",
        note="Mermaid block 0",
    ),
    Entry(
        SPLAT,
        grid(
            "int-drone-splat-composite", "The depth composite of splat and MuJoCo Warp",
            "A physics step of N worlds runs in MuJoCo Warp as a CUDA graph. cam_xpos and cam_xmat stay on the GPU; "
            "viewmats_torch turns them from the course frame into the COLMAP frame, and gsplat rasterizes RGB, "
            "depth times s, and alpha. The raycaster renders the gates and the X2, with the floor in geom group 3. "
            "The depth test asks: fg depth > 0 and (alpha < 0.5 or fg depth < bg depth)? Yes gives the foreground "
            "pixel, no gives the background pixel.",
            (
                S("s", "Physics step", "input", "drone", "N worlds, CUDA graph", gpu=True, col=0, row=0),
                S("cp", "Camera pose", "step", "camera", "cam_xpos, cam_xmat", gpu=True, col=1, row=0),
                S("vm", "viewmats_torch", "step", "axes", "course to COLMAP frame", gpu=True, col=2, row=0),
                S("gs", "gsplat", "step", "splat", "RGB, depth x s, alpha", gpu=True, col=3, row=0),
                S("rc", "Raycaster", "step", "eye", "gates, X2; floor group 3", gpu=True, col=3, row=1),
                S("d", "Depth test", "guard", "question", "fg in front of the splat?", gpu=True, col=4, row=0),
                S("fgp", "Foreground pixel", "data", "points", "when the test says yes", col=5, row=0),
                S("bgp", "Background pixel", "data", "points", "when the test says no", col=5, row=1),
            ),
            (
                E("s", "cp"), E("cp", "vm"), E("vm", "gs"), E("s", "rc", bend="src"), E("gs", "d"), E("rc", "d"),
                E("d", "fgp"), E("d", "bgp"),
            ),
            pitch=280,
        ),
        caption="Read the top row from left to right. The depth test keeps the foreground pixel when fg depth > 0 "
                "and (alpha < 0.5 or fg depth < bg depth); otherwise the splat pixel stays.",
        note="Mermaid block 1",
    ),
    Entry(
        EXPLOY,
        grid(
            "int-exploy-architecture", "Export of the Digit V3 policy with exploy, and its checks",
            "The checkpoint model_11999.pt holds the trained actor (84 -> 128 -> 128 -> 128 -> 20). With the mjlab "
            "play environment Mjlab-Velocity-Flat-Digit-V3 (1 world, CPU), digit_export.build_policy_bundle "
            "loads it with runner.load and a weight check. export_trained_policy.py calls exploy "
            "export_environment_as_onnx and writes digit_v3_flat_policy.onnx: 217 kB, 9 inputs, 7 outputs. Seven "
            "checks use the file: the exploy evaluate() with 2 episodes x 100 steps; parity on N states, PyTorch "
            "against ONNX Runtime; rollouts with the same seed, where PyTorch and ONNX drive the simulator; "
            "latency on 1 CPU thread; a cross-check of the obs output against the mjlab policy-only file; the C++ "
            "OnnxRLController in a loopback of 100 cycles, which check_cpp_loopback.py compares with Python; and "
            "tests/test_exported_artifact.py with ONNX Runtime only.",
            (
                S("ckpt", "Checkpoint", "input", "weight", "model_11999.pt", col=0, row=0),
                S("env", "Play environment", "input", "humanoid", "Digit V3 flat, 1 world, CPU", col=0, row=1),
                S("load", "Load bundle", "step", "plug", "runner.load, weight check", col=1, row=0),
                S("exp", "Export", "step", "file_out", "export_trained_policy.py", col=2, row=0),
                S("onnx", "ONNX file", "data", "doc", "217 kB, 9 in, 7 out", col=3, row=0),
                S("ev", "exploy evaluate()", "guard", "shield", "2 episodes x 100 steps", col=4, row=0),
                S("v1", "Parity", "guard", "balance", "N states, against ORT", col=1, row=1),
                S("v2", "Rollouts", "guard", "humanoid", "same seed, both drive", col=2, row=1),
                S("v3", "Latency", "guard", "clock", "1 CPU thread", col=3, row=1),
                S("v4", "Cross-check", "guard", "search", "mjlab policy-only file", col=4, row=1),
                S("cpp", "C++ controller", "step", "code", "loopback, 100 cycles", col=5, row=1),
                S("chk", "C++ check", "guard", "shield", "check_cpp_loopback.py", col=5, row=2),
                S("t", "Artifact tests", "guard", "shield", "ONNX Runtime only", col=6, row=1),
            ),
            (E("ckpt", "load"), E("env", "load"), E("load", "exp"), E("exp", "onnx"), E("onnx", "ev")),
        ),
        caption="Read the top row from left to right. The arrows under the ONNX file fan out to the checks in the "
                "middle row; the C++ controller has its own check below.",
        note="Mermaid block 0",
        loops=tuple(Loop("onnx", k, dashed=False) for k in ("v1", "v2", "v3", "v4", "cpp", "t"))
        + (Loop("cpp", "chk", dashed=False),),
    ),
    Entry(
        MODELOPT,
        grid(
            "int-modelopt-architecture", "From a training checkpoint to INT8 files and their measurement",
            "policies.py rebuilds the original model of the training checkpoint of the actor in plain PyTorch. "
            "optimize.quantize applies ModelOpt INT8 with max calibration on observations that record_rp1.py and "
            "rollout_so101.py take from simulation. It writes three files: mto.save gives policy.modelopt.pth, a "
            "split save gives modelopt_state.pth and weights.pth, and the ONNX export gives policy_int8.onnx with "
            "Q/DQ nodes. The original model also goes to an ONNX export, policy_fp32.onnx. checks.py restores both "
            "saves into a new model and compares the bits. runtime.build_engine makes a TensorRT engine with INT8 "
            "layers from the INT8 ONNX file, and a TensorRT engine in FP32 comes from the FP32 file. runtime.load "
            "and predict run the ModelOpt file, the INT8 ONNX file and both engines; measure.py records latency, "
            "throughput and error. rollout_rp1.py and rollout_so101.py run the INT8 ONNX file for the task result "
            "in simulation.",
            (
                S("o", "Observations", "input", "film", "record_rp1, rollout_so101", col=1, row=0),
                S("a", "Checkpoint", "input", "database", "actor from training", col=0, row=1),
                S("b", "policies.py", "step", "network", "original, plain PyTorch", col=1, row=1),
                S("c", "optimize.quantize", "step", "funnel", "ModelOpt INT8, max calib.", col=2, row=1),
                S("g", "FP32 ONNX", "data", "file_out", "policy_fp32.onnx", col=1, row=4),
                S("e", "Split save", "data", "doc", "modelopt_state, weights", col=3, row=0),
                S("d", "mto.save", "data", "doc", "policy.modelopt.pth", col=3, row=1),
                S("f", "INT8 ONNX", "data", "file_out", "policy_int8.onnx, Q/DQ", col=3, row=2),
                S("m", "Rollouts", "step", "arm", "task result in simulation", col=2, row=3),
                S("j", "FP32 engine", "step", "bolt", "TensorRT", gpu=True, col=3, row=4),
                S("h", "checks.py", "guard", "shield", "restore, compare the bits", col=4, row=0),
                S("i", "INT8 engine", "step", "bolt", "runtime.build_engine", gpu=True, col=4, row=3),
                S("k", "runtime", "step", "plug", "load and predict", col=5, row=2),
                S("l", "measure.py", "step", "clock", "latency, throughput, error", col=6, row=2),
            ),
            (
                E("a", "b"), E("o", "c"), E("b", "c"), E("c", "e"), E("c", "d"), E("c", "f"),
                E("e", "h"), E("d", "h"), E("f", "i"), E("g", "j"),
                E("d", "k"), E("f", "k"), E("i", "k"), E("j", "k"), E("k", "l"),
            ),
        ),
        caption="Read from left to right: quantize writes three INT8 files, the checks restore two of them, and "
                "runtime runs the files and both engines for measure.py.",
        note="Mermaid block 0",
        loops=(Loop("b", "g", dashed=False), Loop("f", "m", dashed=False)),
    ),
]
