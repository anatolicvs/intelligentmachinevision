# SPDX-License-Identifier: Apache-2.0
"""Figures of vla/: flow RL steering, FLUX 3 Action, the LIBERO evaluation, LingBot-VLA, Nemotron-VLA, SketchVLM.

Regenerate: python3 -m tools.readme_figures all --area vla
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, G, S, grid
from tools.readme_figures.render import Loop

FRS = "vla/flow_rl_steering/README.md"
F3 = "vla/flux3_action/README.md"
LIB = "vla/libero_eval/README.md"
LB = "vla/lingbot_vla/README.md"
NV = "vla/nemotron_vla/README.md"
SK = "vla/sketchvlm.md"

ENTRIES = [
    Entry(
        FRS,
        grid(
            "vla-flow-rl-steering-pipeline", "Pipeline and chunk adapters of the flow RL steering lesson",
            "A scripted expert in the nominal scene (h = 0.25) with narrow or wide noise gives the demonstrations. "
            "pretrain.py trains a flow-matching behavior cloning policy for 30k steps and freezes it as base.pt. "
            "oracle.py tests the noise and residual feasibility for box heights 0.25 to 0.60. sweep.py and run.py "
            "run 288 RL runs of 2M steps each, nominal and blocked (h = 0.55), through the chunk adapters of "
            "steering.py: the residual a = clip(Phi(s, w) + beta y, -1, 1) and the noise (DSRL) a = Phi(s, b y) "
            "with b y in [-b, b]^16. NavBatch (env.py) rolls out MuJoCo 3.5 in C threads. probe.py inverts the flow "
            "and refines the box with Adam to get the distance e_b(s, a). report.py writes results/summary.json, "
            "figures and tables from the oracle and the probe. tb.py writes TensorBoard events for 290 run dirs.",
            (
                S("exp", "Scripted expert", "input", "person", "h = 0.25, narrow or wide", col=0, row=1),
                S("bc", "Pretrain", "step", "network", "flow BC, 30k steps", sub2="pretrain.py -> base.pt",
                  gpu=True, col=1, row=1),
                S("ora", "Oracle", "step", "bullseye", "box heights 0.25 to 0.60", sub2="oracle.py",
                  gpu=True, col=2, row=0),
                S("rl", "RL sweep", "step", "refresh", "288 runs, 2M steps each", sub2="sweep.py + run.py",
                  gpu=True, col=2, row=1),
                S("tb", "TensorBoard", "data", "chart", "events, 290 run dirs", sub2="tb.py", col=2, row=2),
                S("res", "Residual", "step", "plug", "a = clip(Φ(s, w) + βy, -1, 1)", col=3, row=1),
                S("noi", "Noise (DSRL)", "step", "dice", "a = Φ(s, by), by in [-b, b]¹⁶", col=3, row=2),
                S("sim", "NavBatch", "step", "cube_check", "MuJoCo 3.5, C threads", sub2="env.py", col=4, row=1),
                S("prb", "Probe", "step", "search", "flow inversion, e_b(s, a)", sub2="probe.py",
                  gpu=True, col=5, row=1),
                S("rep", "Report", "step", "doc", "summary, figures, tables", sub2="report.py", col=5, row=0),
            ),
            (
                E("exp", "bc"), E("bc", "ora"), E("bc", "rl"), E("rl", "res"), E("rl", "noi"),
                E("res", "sim"), E("noi", "sim"), E("sim", "prb"), E("ora", "rep"),
            ),
            (G("res noi", "Chunk adapters"),),
            pitch=280,
        ),
        caption="Read from left to right along the middle row. The oracle in the top row and the probe both feed "
                "the report; the frame holds the two chunk adapters of steering.py.",
        note="Mermaid block 0",
        loops=(Loop("rl", "tb", dashed=False), Loop("prb", "rep", dashed=False, via="above")),
    ),
    Entry(
        F3,
        grid(
            "vla-flux3-action-loop", "The collect, train, evaluate and serve loop",
            "collect1 records scripted expert demonstrations on the CPU. train1 trains a LoRA on 4 GPUs. eval1 runs "
            "the test seeds and the mining seeds. The failed mining seeds go to collect2: round 1 plus failure "
            "demonstrations. The control arm takes the same count of fresh seeds: random demonstrations, a LoRA and "
            "an evaluation. train2 trains a LoRA on 4 GPUs; eval2 runs the test seeds, and serve puts the adapter "
            "behind a WebSocket gateway (sync, rt 0, 50 and 150 ms).",
            (
                S("c1", "collect1", "input", "person", "scripted expert, CPU", col=0, row=0),
                S("t1", "train1", "step", "network", "LoRA, 4 GPUs", gpu=True, col=1, row=0),
                S("e1", "eval1", "step", "bullseye", "test + mining seeds", gpu=True, col=2, row=0),
                S("c2", "collect2", "step", "film", "round 1 + failure demos", col=3, row=0),
                S("ctrl", "control", "step", "dice", "random demos, LoRA, eval", gpu=True, col=3, row=1),
                S("t2", "train2", "step", "network", "LoRA, 4 GPUs", gpu=True, col=4, row=0),
                S("e2", "eval2", "step", "bullseye", "test seeds", gpu=True, col=5, row=0),
                S("srv", "serve", "step", "server", "WebSocket, rt 0/50/150 ms", gpu=True, col=5, row=1),
            ),
            (
                E("c1", "t1"), E("t1", "e1"), E("e1", "c2", "failed mining seeds"), E("c2", "t2"),
                E("t2", "e2"), E("t2", "srv"),
            ),
            pitch=300,
        ),
        caption="Read the top row from left to right. The arrow under eval1 starts the control arm with the same "
                "count of fresh seeds; train2 feeds both eval2 and the gateway.",
        note="Mermaid block 0",
        loops=(Loop("e1", "ctrl", "same count, fresh seeds", dashed=False),),
    ),
    Entry(
        LIB,
        grid(
            "vla-libero-eval-job", "One Slurm job of the LIBERO evaluation",
            "The Slurm job slurms/vla_libero_eval.sh runs one task suite on one GPU. It holds two processes. The "
            "client (LIBERO environment, Python 3.8) has the LIBERO simulator (MuJoCo, EGL rendering), which sends "
            "2 images of 256 x 256 and the gripper pose to libero_eval_client.py and gets 1 action of 7 numbers "
            "back. The policy server (openpi environment, Python 3.11, JAX) loads the checkpoint pi05_libero "
            "(12.44 GB) into libero_policy_server.py (pi0.5, flow matching). Over a websocket on 127.0.0.1 the "
            "client sends 2 images of 224 x 224, 8 state numbers and the task sentence, and gets an action chunk of "
            "10 actions. The client writes episodes_SUITE_JOB.jsonl (one line for each trial) and failure videos "
            "in the IMV_DATA folder; the job writes run_SUITE_JOB.json and gpu_SUITE_JOB.csv. "
            "libero_eval_report.py takes the episodes, the run files and the published rates of the openpi README, "
            "computes the statistics of lesson A and writes vla/figures/libero/: libero_eval.json and 2 figures.",
            (
                S("job", "Slurm job", "input", "terminal", "one task suite, one GPU", sub2="vla_libero_eval.sh",
                  col=0, row=0),
                S("sim", "LIBERO simulator", "step", "cube_check", "MuJoCo, EGL rendering", col=1, row=0),
                S("cl", "Eval client", "step", "plug", "sends images, state, task", sub2="libero_eval_client.py",
                  col=2, row=0),
                S("pol", "pi0.5", "step", "network", "flow matching, JAX", sub2="libero_policy_server.py",
                  gpu=True, col=3, row=0),
                S("ckpt", "Checkpoint", "data", "database", "pi05_libero, 12.44 GB", col=4, row=0),
                S("run", "Run files", "data", "doc", "run_SUITE_JOB.json", sub2="gpu_SUITE_JOB.csv", col=0, row=1),
                S("ep", "Episodes", "data", "doc", "one line for each trial", sub2="episodes_SUITE_JOB.jsonl",
                  col=2, row=1),
                S("vid", "Failure videos", "data", "film", "IMV_DATA folder", col=3, row=1),
                S("pub", "Published rates", "input", "book", "openpi README", col=0, row=2),
                S("rep", "Report", "step", "chart", "statistics of lesson A", sub2="libero_eval_report.py",
                  col=2, row=2),
                S("out", "Results", "data", "chart", "libero_eval.json, 2 figures", sub2="vla/figures/libero/",
                  col=3, row=2),
            ),
            (
                E("sim", "cl", "images, gripper pose"), E("cl", "pol"),
                E("ckpt", "pol"), E("run", "rep"), E("pub", "rep"), E("rep", "out"),
            ),
            (G("sim cl", "Client: Python 3.8"), G("pol ckpt", "Server: Python 3.11")),
            pitch=330, margin=190,
        ),
        caption="The Slurm job (top left) runs the client and the policy server of the top row; the arrows under "
                "the row carry the actions back and the files down to the report.",
        note="Mermaid block 0",
        loops=(
            Loop("pol", "cl", "action chunk: 10 actions", dashed=False, via="above"),
            Loop("cl", "sim", "1 action = 7 numbers", dashed=False),
            Loop("cl", "ep", dashed=False), Loop("cl", "vid", dashed=False),
            Loop("job", "run", dashed=False), Loop("ep", "rep", dashed=False),
        ),
    ),
    Entry(
        LB,
        grid(
            "vla-lingbot-vla-call", "The path of one LingBot-VLA call",
            "3 camera images of 480 x 640, squashed to 224 x 224, go through the Qwen2.5-VL vision tower: 256 "
            "patches become 64 tokens per image. With the text '<bos>' + task + newline (16 real tokens in 72 "
            "slots) they form the prefix: 264 tokens, 208 real, width 2048. The VLM expert (36 layers) runs one "
            "pass in 0.059 s and keeps the keys and values of the prefix in a cache. The state (14 joints in 75 "
            "slots) and the noise (50 x 75) form the suffix: 1 state token and 50 action tokens, width 768. The "
            "action expert (36 layers, AdaRMSNorm) reads the suffix and the cache in 0.036 s per step. An Euler "
            "step x = x + dt v with dt = -0.1 updates the chunk; after 10 steps the chunk of 50 x 75 gives 14 real "
            "joints, back in robot units.",
            (
                S("img", "3 camera images", "input", "camera", "480 x 640 to 224 x 224", col=0, row=0),
                S("vit", "Vision tower", "step", "eye", "256 patches to 64 tokens", sub2="Qwen2.5-VL",
                  gpu=True, col=1, row=0),
                S("txt", "Task text", "input", "chat", "16 real tokens in 72 slots", col=1, row=1),
                S("pre", "Prefix", "step", "layers", "264 tokens, 208 real", col=2, row=0),
                S("vlm", "VLM expert", "step", "network", "36 layers, 0.059 s a pass", gpu=True, col=3, row=0),
                S("kv", "KV cache", "data", "database", "keys, values of prefix", col=4, row=0),
                S("sta", "State", "input", "dial", "14 joints in 75 slots", col=1, row=2),
                S("noi", "Noise", "input", "dice", "50 x 75", col=1, row=3),
                S("suf", "Suffix", "step", "tags", "1 state + 50 action tokens", col=2, row=2),
                S("act", "Action expert", "step", "network", "36 layers, 0.036 s a step", gpu=True, col=3, row=2),
                S("eul", "Euler step", "step", "formula", "x = x + dt v, dt = -0.1", col=4, row=2),
                S("out", "Chunk", "data", "arm", "50 x 75 to 14 joints", col=5, row=2),
            ),
            (
                E("img", "vit"), E("vit", "pre"), E("txt", "pre"), E("pre", "vlm"), E("vlm", "kv"),
                E("sta", "suf"), E("noi", "suf"), E("suf", "act"), E("act", "eul"), E("eul", "out"),
            ),
        ),
        caption="Read the top row (prefix) and the lower row (suffix) from left to right. The cache feeds the "
                "action expert; the dashed arrow repeats the Euler step 10 times.",
        note="Mermaid block 0",
        loops=(Loop("kv", "act", dashed=False), Loop("eul", "suf", "10 steps")),
    ),
    Entry(
        LB,
        grid(
            "vla-lingbot-vla-files", "The files of the LingBot-VLA lesson",
            "mechanisms.py holds the NumPy formulas: masks, time, flow, norms, data. tiny_lingbot.py builds the "
            "PyTorch model on them. toy_task.py gives the toy task: 3 cameras, 2 arms, 2 bells. train.py trains 7 "
            "variants and writes results/*.json and tiny_lingbot_base.npz. tiny_numpy.py mirrors the model in "
            "NumPy for the marimo notebook explore.py. real_model.py opens the released model of "
            "third_party/lingbot-vla and writes results too. figures.py draws figures/ from the results. tests/ "
            "check mechanisms.py against the upstream functions.",
            (
                S("mech", "Mechanisms", "input", "formula", "masks, time, flow, norms", sub2="mechanisms.py",
                  col=0, row=0),
                S("tiny", "Small model", "step", "network", "PyTorch", sub2="tiny_lingbot.py", col=1, row=0),
                S("toy", "Toy task", "input", "cube_check", "3 cameras, 2 arms, 2 bells", sub2="toy_task.py",
                  col=1, row=1),
                S("train", "Train", "step", "network", "7 variants", sub2="train.py", col=2, row=0),
                S("res", "Results", "data", "database", "results/*.json", sub2="tiny_lingbot_base.npz", col=3, row=0),
                S("np", "NumPy mirror", "step", "matrix", "", sub2="tiny_numpy.py", col=4, row=0),
                S("nb", "Notebook", "step", "hand", "marimo", sub2="explore.py", col=5, row=0),
                S("fig", "Figures", "data", "chart", "figures/", sub2="figures.py", col=4, row=1),
                S("test", "Tests", "guard", "shield", "against upstream", sub2="tests/", col=0, row=1),
                S("up", "Upstream", "input", "book", "third_party/lingbot-vla", col=0, row=2),
                S("real", "Real model", "step", "eye", "the released model, opened", sub2="real_model.py",
                  gpu=True, col=1, row=2),
            ),
            (
                E("mech", "tiny"), E("tiny", "train"), E("toy", "train"), E("train", "res"), E("res", "np"),
                E("np", "nb"), E("res", "fig"), E("up", "real"), E("real", "res"),
            ),
            pitch=270, margin=150,
        ),
        caption="Read the top row from left to right. The upstream code feeds the real model and, with the "
                "mechanisms, the tests in the left column.",
        note="Mermaid block 1",
        loops=(Loop("mech", "test", dashed=False), Loop("up", "test", dashed=False, via="above")),
    ),
    Entry(
        NV,
        grid(
            "vla-nemotron-vla-stages", "Stage map of the Nemotron-VLA lesson",
            "fetch.py downloads RADIO and Nemotron and checks the SHA-256 of each file. The collect stage runs on "
            "the CPU: MetaWorld with 8 tasks x 30 episodes of scripted experts, and the SO-101 in MuJoCo with "
            "2 goals x 50 episodes of a PPO expert, trained with MuJoCo Warp on a GPU. The features stage (GPU) "
            "runs RADIO for each frame and Nemotron for each text. The train stage (GPU) trains 4 models, each 2 "
            "times. The eval stage runs MetaWorld in closed loop and the SO-101 with a VLA server and a MuJoCo "
            "client. The report gives tables, figures and videos.",
            (
                S("f", "Fetch", "input", "cloud", "RADIO, Nemotron, SHA-256", sub2="fetch.py", col=0, row=0),
                S("e", "Expert", "input", "network", "PPO, MuJoCo Warp", gpu=True, col=0, row=1),
                S("mw", "MetaWorld", "step", "arm", "8 x 30 episodes, scripted", col=1, row=0),
                S("so", "SO-101 in MuJoCo", "step", "cube_check", "2 x 50 episodes, PPO", col=1, row=1),
                S("x", "Features", "step", "layers", "RADIO frame, Nemotron text", gpu=True, col=2, row=0),
                S("t", "Train", "step", "network", "4 models, each 2 times", gpu=True, col=3, row=0),
                S("v", "Eval", "step", "bullseye", "closed loop, VLA server", gpu=True, col=4, row=0),
                S("r", "Report", "step", "chart", "tables, figures, videos", col=5, row=0),
            ),
            (
                E("f", "mw"), E("f", "so"), E("e", "so"), E("mw", "x"), E("so", "x"), E("x", "t"),
                E("t", "v"), E("v", "r"),
            ),
            (G("mw so", "Collect (CPU)"),),
            pitch=280,
        ),
        caption="Read from left to right; the frame holds the two collect jobs, and the PPO expert feeds the "
                "SO-101 demonstrations.",
        note="Mermaid block 0",
    ),
    Entry(
        NV,
        grid(
            "vla-nemotron-vla-model", "The Nemotron-VLA model as upstream builds it",
            "The image (224 x 224) goes through RADIO v2.5-B, frozen, to a summary of 2304 numbers, and vision_proj "
            "(Linear + LayerNorm) makes 256. The instruction goes through Nemotron Nano 9B v2, frozen: the mean of "
            "the last hidden states has 4480 numbers, and text_proj (Linear + LayerNorm) makes 256. The robot state "
            "goes through the StateEncoder (MLP) to 256. CrossAttentionFusion takes the 3 tokens, runs "
            "self-attention with 4 heads and takes the mean of the 3 tokens: 256. The DiffusionPolicyHead (DDPM, "
            "T = 20, MLP denoiser) makes one action.",
            (
                S("i", "Image", "input", "camera", "224 x 224", col=0, row=0),
                S("w", "Instruction", "input", "doc", col=0, row=1),
                S("s", "Robot state", "input", "dial", col=0, row=2),
                S("r", "RADIO v2.5-B", "step", "eye", "frozen, summary: 2304", col=1, row=0),
                S("n", "Nemotron Nano 9B v2", "step", "chat", "frozen, mean hidden: 4480", col=1, row=1),
                S("vp", "Vision projection", "step", "matrix", "Linear + LayerNorm: 256", sub2="vision_proj",
                  col=2, row=0),
                S("tp", "Text projection", "step", "matrix", "Linear + LayerNorm: 256", sub2="text_proj",
                  col=2, row=1),
                S("se", "State encoder", "step", "network", "MLP: 256", sub2="StateEncoder", col=2, row=2),
                S("fu", "Fusion", "step", "graph", "3 tokens, 4 heads, mean", sub2="CrossAttentionFusion",
                  col=3, row=1),
                S("d", "Diffusion head", "step", "wave", "DDPM, T = 20, MLP", sub2="DiffusionPolicyHead",
                  col=4, row=1),
                S("a", "One action", "data", "arm", col=5, row=1),
            ),
            (
                E("i", "r"), E("r", "vp"), E("w", "n"), E("n", "tp"), E("s", "se"),
                E("vp", "fu"), E("tp", "fu"), E("se", "fu"), E("fu", "d"), E("d", "a"),
            ),
            pitch=270,
        ),
        caption="Read from left to right: three inputs, each projected to 256 numbers, meet in the fusion; the "
                "diffusion head turns the fused token into one action. Blue lines name the upstream classes.",
        note="Mermaid block 1",
    ),
    Entry(
        NV,
        grid(
            "vla-nemotron-vla-deploy", "Deployment: the simulator asks the VLA server for actions",
            "The server serve.py runs in the lesson environment on a GPU; the client so101_sim.py deploy runs in "
            "the Playground environment with CPU MuJoCo. 1. The server loads the checkpoint and RADIO, binds "
            "127.0.0.1:0 and writes a port file. 2. The client sends hello. For each episode: 3. the client sends "
            "reset(instruction, seed). For 300 control steps (6 s at 50 Hz): 4. the client sends act(side image, "
            "wrist image, state), 5. the server answers with an action (6 joint targets), 6. the client runs a "
            "MuJoCo step. 7. At the end the client sends bye.",
            (
                S("load", "1. Load", "input", "database", "checkpoint, RADIO, port", gpu=True, col=0, row=0),
                S("act_s", "5. Action", "step", "network", "6 joint targets", gpu=True, col=4, row=0),
                S("hello", "2. hello", "step", "chat", col=1, row=1),
                S("reset", "3. reset", "step", "refresh", "instruction, seed", col=2, row=1),
                S("act", "4. act", "step", "camera", "side, wrist image, state", col=3, row=1),
                S("step", "6. MuJoCo step", "step", "cube_check", "50 Hz", col=5, row=1),
                S("bye", "7. bye", "step", "flag", col=6, row=1),
            ),
            (
                E("load", "hello"), E("hello", "reset"), E("reset", "act"), E("act", "act_s"),
                E("act_s", "step"), E("step", "bye"),
            ),
            (G("load act_s", "Server: serve.py, lesson env"),
             G("hello reset act step bye", "Client: so101_sim.py deploy, CPU MuJoCo", "start")),
        ),
        caption="Read the numbers in order: the top frame is the server, the lower frame the client. The dashed "
                "arrows repeat the control step and the episode.",
        note="Mermaid block 2 (sequence diagram)",
        loops=(
            Loop("step", "act", "300 control steps, 6 s at 50 Hz"),
            Loop("step", "reset", "each episode", lane=1),
        ),
    ),
    Entry(
        SK,
        grid(
            "vla-sketchvlm-flow", "SketchVLM and our path from strokes to the robot",
            "SketchVLM puts a grid on the image of the task, asks a VLM (no training) for stroke text with grid "
            "cells and t values, fits Bezier curves and draws an SVG overlay that a person checks. Our example "
            "turns the Bezier curves into waypoints, then into action chunks for the robot.",
            (
                S("i", "Image and task", "input", "camera", col=0, row=0),
                S("g", "Image with a grid", "step", "table", col=1, row=0),
                S("v", "VLM", "step", "chat", "no training", col=2, row=0),
                S("x", "Stroke text", "data", "doc", "cells and t values", col=3, row=0),
                S("b", "Bezier fit", "step", "track", col=4, row=0),
                S("o", "SVG overlay", "data", "eye", "a person checks it", col=5, row=0),
                S("w", "Waypoints", "step", "pin", col=4, row=1),
                S("a", "Action chunks", "step", "stack", col=3, row=1),
                S("r", "Robot", "step", "arm", col=2, row=1),
            ),
            (
                E("i", "g"), E("g", "v"), E("v", "x"), E("x", "b"), E("b", "o"),
                E("w", "a", "ours", dashed=True), E("a", "r", "ours", dashed=True),
            ),
        ),
        caption="Read the top row from left to right, then the lower row from right to left.",
        note="Mermaid block 0",
        loops=(Loop("b", "w", "ours"),),
    ),
]
