# SPDX-License-Identifier: Apache-2.0
"""Figures of the guides: third_party/NAVIGATION.md, TEACHING.md, SIM2REAL.md and interactive_math/README.md.

Regenerate: python -m tools.readme_figures all --area guides
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, G, S, grid, row
from tools.readme_figures.render import Loop

NAV = "third_party/NAVIGATION.md"
TEACH = "third_party/TEACHING.md"
S2R = "third_party/SIM2REAL.md"
IM = "interactive_math/README.md"

ENTRIES = [
    Entry(
        NAV,
        row(
            "nav-practice-loop", "The practice loop of the navigation guide",
            "Read a PoRA chapter, do the exercises, look at the model in the live viewer, train in a Slurm job on a "
            "GPU, inspect the run in TensorBoard and Rerun, cross-check the checkpoint in CPU MuJoCo, then deploy "
            "on the real SO-101 arm and record LeRobot data. Failures become new data and new randomization.",
            S("read", "Read", "input", "book", "PoRA chapter"),
            S("exercise", "Exercise", "step", "exercise", "pora-exercises, gtbook"),
            S("look", "Look", "step", "eye", "live viewer, menagerie"),
            S("train", "Train", "step", "network", "Slurm job", gpu=True),
            S("inspect", "Inspect", "step", "chart", "TensorBoard, Rerun"),
            S("check", "Cross-check", "step", "cube_check", "checkpoint, CPU MuJoCo"),
            S("arm", "Real SO-101 arm", "target", sub="deploy, LeRobot data"),
            group=("train", "check", "Simulation"),
            feedback=("arm", "train", "failures become new data and new randomization"),
        ),
        caption="Read from left to right. The dashed arrow brings the failures of the real arm back into training.",
        note="Mermaid block 0",
    ),
    Entry(
        NAV,
        grid(
            "nav-so101-viewer", "Train the SO-101 arm and watch it in a browser",
            "playground_rl.sh trains SO101PickCube or SO101PickCubeVision on a GPU and writes model_N.pt. "
            "playground_view.sh plays the checkpoint in the live web viewer on port 8080, or records it in plain "
            "MuJoCo as MCAP. Leader-arm episodes from teleop.py --sim are MCAP files too. view_log --save turns "
            "MCAP into a Rerun .rrd file, and rerun --web-viewer shows it.",
            (
                S("train", "Train", "input", "network", "playground_rl.sh", gpu=True, col=0, row=0),
                S("ckpt", "Checkpoint", "data", "database", "model_N.pt", col=1, row=0),
                S("play", "Play", "step", "browser", "web viewer, port 8080", col=2, row=0),
                S("record", "Record", "step", "film", "plain MuJoCo, MCAP", col=2, row=1),
                S("convert", "Convert", "step", "file_out", "view_log --save: .rrd", col=3, row=1),
                S("web", "Web viewer", "step", "eye", "rerun --web-viewer", col=4, row=1),
                S("leader", "Leader arm", "input", "arm", "teleop.py --sim", col=0, row=2),
                S("episodes", "Episodes", "data", "database", "MCAP files", col=1, row=2),
            ),
            (
                E("train", "ckpt"), E("ckpt", "play"), E("ckpt", "record"), E("record", "convert"),
                E("convert", "web"), E("leader", "episodes"), E("episodes", "convert"),
            ),
        ),
        caption="Read from left to right. The top row plays a checkpoint live; the two lower rows turn "
                "recordings into a Rerun file for the browser.",
        note="Mermaid block 1",
    ),
    Entry(
        NAV,
        grid(
            "nav-robodojo-eval", "Evaluation with RoboDojo",
            "RoboDojo LeRobot v3 data and SO-101 teleoperation episodes train ACT or SmolVLA with physical-ai-studio. "
            "That policy or a playground PPO checkpoint goes behind a policy adapter and a policy server "
            "(update_obs, get_action, reset). The RoboDojo simulator client (needs Isaac Sim) and our SO-101 client "
            "(MuJoCo, then the real arm) both ask the server and report success_rate and a staged score.",
            (
                S("d1", "RoboDojo data", "data", "database", "LeRobot v3", col=0, row=0),
                S("d2", "SO-101 episodes", "data", "database", "teleoperation", col=0, row=1),
                S("ppo", "PPO checkpoint", "data", "database", "playground", col=0, row=2),
                S("train", "Train", "step", "network", "ACT or SmolVLA", gpu=True, col=1, row=0),
                S("adapter", "Policy adapter", "step", "plug", "policy/NAME/model.py", col=2, row=1),
                S("server", "Policy server", "step", "server", "update_obs, get_action", col=3, row=1),
                S("c1", "RoboDojo client", "step", "cube_check", "needs Isaac Sim", col=4, row=0),
                S("c2", "SO-101 client", "step", "arm", "MuJoCo, then real arm", col=4, row=2),
                S("score", "Score", "step", "chart", "success_rate, stages", col=5, row=1),
            ),
            (
                E("d1", "train"), E("d2", "train"), E("train", "adapter"), E("ppo", "adapter"),
                E("adapter", "server"), E("server", "c1"), E("server", "c2"), E("c1", "score"), E("c2", "score"),
            ),
        ),
        caption="Read from left to right: two data sets train a policy, an adapter puts it or a PPO checkpoint "
                "behind one server, and two simulator clients score it.",
        note="Mermaid block 2",
    ),
    Entry(
        NAV,
        grid(
            "nav-sim2real-method", "The sim-to-real method",
            "Identify the servo gains, friction and delay; update the MJCF model; train with domain randomization; "
            "cross-check in CPU MuJoCo, not in MuJoCo Warp; run the real arm at low speed with a Rerun log. If the "
            "task fails, compare the real and the simulated logs joint by joint and start again. If it succeeds, "
            "record episodes, train ACT or SmolVLA and compare with the RL policy.",
            (
                S("s1", "Identify", "input", "dial", "gains, friction, delay", col=0, row=0),
                S("s2", "Model", "step", "doc", "update the MJCF", col=1, row=0),
                S("s3", "Train", "step", "network", "domain randomization", gpu=True, col=2, row=0),
                S("s4", "Cross-check", "step", "cube_check", "CPU MuJoCo, not Warp", col=3, row=0),
                S("s5", "Real arm", "step", "arm", "low speed, Rerun log", col=4, row=0),
                S("s6", "Task succeeds?", "guard", "question", col=4, row=1),
                S("s7", "Compare logs", "step", "chart", "joint by joint", col=0, row=1),
                S("s8", "Imitate", "step", "film", "record, ACT or SmolVLA", col=5, row=1),
            ),
            (
                E("s1", "s2"), E("s2", "s3"), E("s3", "s4"), E("s4", "s5"),
                E("s6", "s7", "no"), E("s6", "s8", "yes"),
            ),
        ),
        caption="Read the top row from left to right. A failed task goes back through the log comparison to "
                "system identification; a success goes on to imitation learning.",
        note="Mermaid block 3",
        loops=(Loop("s5", "s6", dashed=False), Loop("s7", "s1", dashed=False, via="above")),
    ),
    Entry(
        TEACH,
        row(
            "teach-pora-loop", "The learning loop for one PoRA chapter",
            "Read the chapter, run the example notebook, fill the exercise blocks, let pora-status and pora-run "
            "check them, compare with the lesson code in fundamentals/, see the idea on the SO-101 in SIM2REAL.md, "
            "then start the next chapter.",
            S("read", "1. Read", "input", "book", "the chapter"),
            S("run", "2. Run", "step", "terminal", "example notebook"),
            S("fill", "3. Fill", "step", "exercise", "exercise blocks"),
            S("check", "4. Check", "guard", "shield", "pora-status, pora-run"),
            S("compare", "5. Compare", "step", "code", "lesson in fundamentals/"),
            S("arm", "6. See it on SO-101", "target", sub="SIM2REAL.md"),
            feedback=("arm", "read", "next chapter"),
        ),
        caption="Read the six steps from left to right; the dashed arrow starts the next chapter.",
        note="Mermaid block 0",
    ),
    Entry(
        TEACH,
        grid(
            "teach-pora-files", "Upstream notebooks, work copy and the checks",
            "pora-init copies the missing files from the read-only upstream submodule third_party/pora-exercises "
            "into pora_work/, your work copy in git, where you edit them. tools/pora_check.py compares each block "
            "of the upstream and the work copy. pora-run executes the work copy headless and keeps notebooks with "
            "outputs. Both write pora_work/STATUS.md and status.json. Both run in the pixi environment pora "
            "(Python 3.11).",
            (
                S("up", "Upstream", "input", "book", "pora-exercises, read only", col=0, row=0),
                S("work", "Work copy", "step", "exercise", "pora_work/, you edit", col=0, row=1),
                S("cmp", "Compare blocks", "guard", "question", "tools/pora_check.py", col=1, row=0),
                S("ex", "Run headless", "step", "terminal", "pora-run, with outputs", col=1, row=1),
                S("st", "Status", "data", "doc", "STATUS.md, status.json", col=2, row=0),
                S("env", "pixi env pora", "input", "box", "Python 3.11", col=1, row=2),
            ),
            (
                E("up", "cmp", "block text"), E("work", "cmp"), E("work", "ex"),
                E("cmp", "st"), E("ex", "st"), E("env", "cmp", side="left"),
            ),
        ),
        caption="Read from top left: the upstream and your work copy feed the block comparison, the work copy "
                "also goes to the headless run, and both write the status files.",
        note="Mermaid block 1",
        loops=(Loop("up", "work", "pora-init", dashed=False), Loop("env", "ex", dashed=False, via="above")),
    ),
    Entry(
        S2R,
        grid(
            "s2r-three-worlds", "Three worlds from the simulator to the real arm",
            "World 1 trains in MuJoCo Warp on the GPU with 4096 arms at once. World 2 replays the policy in plain "
            "MuJoCo on the CPU with one arm. World 3 is the real SO-101 arm. When the logs show a gap, measure the "
            "arm, correct the model, widen the randomization and train again in world 1.",
            (
                S("w1", "World 1", "input", "network", "MuJoCo Warp, 4096 arms", gpu=True, col=0, row=0),
                S("w2", "World 2", "step", "cube_check", "CPU MuJoCo, 1 arm", col=1, row=0),
                S("w3", "World 3", "target", "arm", "real SO-101 arm", col=2, row=0),
                S("fix", "Fix", "step", "wand", "measure, correct, widen", col=3, row=0),
            ),
            (E("w1", "w2"), E("w2", "w3"), E("w3", "fix", "logs show a gap")),
            pitch=300,
        ),
        caption="Read from left to right; the dashed arrow under the row takes the fix back into training.",
        note="Mermaid block 0",
        loops=(Loop("fix", "w1"),),
    ),
    Entry(
        S2R,
        grid(
            "s2r-eleven-stages", "The SO-101 pipeline in eleven stages",
            "On the real arm, once: 1 calibrate the servos and 2 identify the motors. The identified numbers go to "
            "the simulation on the cluster: 3 build the task, 4 randomize, 5 train with PPO, 6 sim-to-sim check, "
            "7 serve the policy. On the real arm, for each policy: 8 deploy and 9 log and compare. A gap goes back "
            "to stage 2. 10 teleoperate and record, then 11 train an imitation policy, which stage 7 serves too.",
            (
                S("s1", "1. Calibrate", "input", "dial", "the servos", col=0, row=0),
                S("s2", "2. Identify", "step", "chart", "motor numbers", col=0, row=1),
                S("s3", "3. Build task", "step", "cube_check", "MJCF, constants", col=1, row=0),
                S("s4", "4. Randomize", "step", "dice", "ranges", col=2, row=0),
                S("s5", "5. Train", "step", "network", "PPO", gpu=True, col=3, row=0),
                S("s6", "6. Sim-to-sim", "guard", "shield", "CPU check", col=4, row=0),
                S("s7", "7. Serve", "step", "server", "policy server", col=5, row=0),
                S("s8", "8. Deploy", "step", "arm", "real arm", col=5, row=1),
                S("s9", "9. Log, compare", "step", "track", "real against sim", col=4, row=1),
                S("s10", "10. Teleoperate", "step", "hand", "and record", col=3, row=1),
                S("s11", "11. Imitate", "step", "network", "train a policy", gpu=True, col=2, row=1),
            ),
            (
                E("s2", "s3"), E("s3", "s4"), E("s4", "s5"), E("s5", "s6"), E("s6", "s7"),
                E("s7", "s8"), E("s8", "s9"), E("s9", "s10"), E("s10", "s11"),
            ),
            (
                G("s1 s2", "Real arm, once"), G("s3 s4 s5 s6 s7", "Simulation, on the cluster"),
                G("s8 s9", "Real arm, each policy"),
            ),
            margin=160,
        ),
        caption="Read the top row from left to right, then the lower row from right to left. The dashed arrow "
                "returns a gap to stage 2; stage 11 gives stage 7 a second policy to serve.",
        note="Mermaid block 1",
        loops=(Loop("s1", "s2", dashed=False), Loop("s9", "s2", "gap found"),
               Loop("s11", "s7", dashed=False, via="above")),
    ),
    Entry(
        S2R,
        grid(
            "s2r-policy-server", "One policy server for the simulator and the real arm",
            "A client with the SO-101 in CPU MuJoCo and a client with the real SO-101 (the next step) both send "
            "observations to one policy server (update_obs, get_action, reset) and get actions back.",
            (
                S("c1", "Simulated SO-101", "input", "cube_check", "client, CPU MuJoCo", col=0, row=0),
                S("server", "Policy server", "step", "server", "update_obs, get_action", col=1, row=0),
                S("c2", "Real SO-101", "input", "arm", "client, next step", col=2, row=0),
            ),
            (E("c1", "server", "observation"), E("c2", "server", "observation")),
            pitch=320,
        ),
        caption="Solid arrows carry observations to the server; dashed arrows carry its actions back.",
        note="Mermaid block 2",
        loops=(Loop("server", "c1", "action"), Loop("server", "c2", "action")),
    ),
    Entry(
        IM,
        row(
            "im-learning-loop", "The learning loop of one notebook",
            "Start with the idea and its formula, drag a number in the formula, watch the plot and the live numbers "
            "change, work through Analogy, Do and Observe, open the derivation and its test, then Teach back and "
            "Gap check. A gap sends you back to the idea; the recall cards (recall app or Anki) come last.",
            S("idea", "Idea", "input", "formula", "and its formula"),
            S("drag", "Drag", "step", "hand", "a number"),
            S("plot", "Plot", "step", "chart", "live numbers change"),
            S("tasks", "Tasks", "step", "exercise", "Analogy, Do, Observe"),
            S("proof", "Derivation", "step", "sigma", "and its test"),
            S("teach", "Teach back", "guard", "chat", "then Gap check"),
            S("recall", "Recall", "data", "tags", "recall app or Anki"),
            feedback=("teach", "idea", "a gap"),
        ),
        caption="Read from left to right; a gap found in the teach-back step sends you back to the idea.",
        note="Mermaid block 0",
    ),
    Entry(
        IM,
        grid(
            "im-architecture", "How the notebook collection is built",
            "curriculum.json holds the paths, titles, lesson links and status of the notebooks in 7 areas. "
            "check.py runs the checks of a notebook (PASS or FAIL); check.py --wasm builds one HTML page for each "
            "notebook; recall/build_deck.py writes recall/deck.json and deck.tsv for the recall app and Anki; "
            "deploy/build_site.py builds the static web site. site_links.py gives the links of a page.",
            (
                S("cur", "curriculum.json", "input", "doc", "paths, titles, status", col=0, row=1),
                S("nb", "Notebooks", "step", "book", "7 areas", col=1, row=1),
                S("checks", "Checks", "guard", "shield", "check.py: PASS, FAIL", col=2, row=0),
                S("pages", "Pages", "data", "browser", "check.py --wasm", col=2, row=1),
                S("deck", "Deck", "data", "tags", "build_deck.py", col=2, row=2),
                S("app", "Recall app", "step", "refresh", "recall/recall.py", col=3, row=2),
                S("anki", "Anki", "step", "flag", "import", col=4, row=2),
                S("links", "site_links.py", "input", "code", "links of a page", col=3, row=0),
                S("site", "Web site", "data", "browser", "static", col=4, row=1),
            ),
            (
                E("cur", "nb"), E("nb", "checks"), E("nb", "pages"), E("nb", "deck"),
                E("deck", "app"), E("links", "pages"), E("links", "site"),
            ),
        ),
        caption="Read from left to right: the notebooks give the checks, the pages and the recall deck; "
                "curriculum.json and site_links.py also feed the web site.",
        note="Mermaid block 1",
        loops=(Loop("deck", "anki", dashed=False), Loop("cur", "site", "deploy/build_site.py", dashed=False)),
    ),
]
