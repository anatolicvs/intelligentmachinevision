# SPDX-License-Identifier: Apache-2.0
"""Figures of the imitation learning lessons in imitation_learning/.

Regenerate: python3 -m tools.readme_figures all --area il
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, S, grid, row
from tools.readme_figures.render import Loop

IL = "imitation_learning/README.md"
PUSHT = "imitation_learning/diffusion_pusht_rerun/README.md"
L07 = "imitation_learning/diffusion_pusht_rerun/lerobot07/README.md"
KAG = "imitation_learning/kaggle/README.md"
ICML = "imitation_learning/tutorials/icml2018_il/README.md"

ENTRIES = [
    Entry(
        IL,
        grid(
            "il-main-dagger-loop", "From your demonstrations to a policy, and the DAgger loop",
            "configure_keys.py sets your key map. record_teleop_demos.py records your demonstrations into the raw "
            "store datasets/raw/.../teleop/. compute_actions.py turns the states into actions and writes the "
            "processed store. train.py trains your policy with your loop and saves the checkpoint "
            "best_model_*.pt. eval.py measures the success rate. When the policy fails in new situations, "
            "dagger_eval.py lets you take over; your corrections go to the raw store datasets/raw/.../dagger/ and "
            "back into compute_actions.py.",
            (
                S("k", "Key map", "input", "terminal", "configure_keys.py", col=0, row=0),
                S("t", "Demonstrate", "step", "hand", "record_teleop_demos.py", col=1, row=0),
                S("r", "Raw store", "data", "database", "datasets/raw/.../teleop/", col=2, row=0),
                S("c", "States to actions", "step", "formula", "compute_actions.py", col=3, row=0),
                S("p", "Processed store", "data", "database", "datasets/processed/...", col=4, row=0),
                S("tr", "Train", "step", "network", "train.py, your loop", col=5, row=0),
                S("ck", "Checkpoint", "data", "file_out", "best_model_*.pt", col=5, row=1),
                S("e", "Evaluate", "step", "bullseye", "eval.py, success rate", col=4, row=1),
                S("dg", "You take over", "step", "hand", "dagger_eval.py", col=3, row=1),
                S("rd", "Raw store", "data", "database", "datasets/raw/.../dagger/", col=2, row=1),
            ),
            (
                E("k", "t"), E("t", "r"), E("r", "c"), E("c", "p"), E("p", "tr"),
                E("ck", "e"), E("e", "dg", "fails in new situations"), E("dg", "rd"),
            ),
            pitch=320,
        ),
        caption="Read the top row from left to right, then the lower row from right to left. The DAgger loop "
                "returns your corrections to compute_actions.py.",
        note="Mermaid block 0",
        loops=(Loop("tr", "ck", dashed=False), Loop("rd", "c", dashed=False, via="above")),
    ),
    Entry(
        PUSHT,
        grid(
            "il-pusht-pipeline", "The PushT pipeline of the fork lesson",
            "install_env.sh builds the uv environment with the fork exported from the pinned commit. fetch.py "
            "gets the data set and the reference policy at pinned commits and checks their SHA-256. The check "
            "stage tests the manifests, the hash of the fork and the tests. The train stage uses all GPUs at once: "
            "GPU 0 trains seed 100000 and writes train.rrd; GPUs 1 to 3 train seeds 100001 to 100003, run the repeat "
            "check and the reference evaluation. The eval stage runs eval.py of the fork in shards over seeds "
            "100000 to 100499 on 4 GPUs. The report writes results/summary.json, figures and a video. "
            "stage_release.py writes the model folder and its card, with no upload.",
            (
                S("i", "Install", "input", "box", "uv env, pinned fork", col=0, row=0),
                S("f", "Fetch", "step", "cloud", "data, policy, SHA-256", col=1, row=0),
                S("c", "Check", "guard", "shield", "manifests, tests", col=2, row=0),
                S("t", "Train", "step", "network", "4 seeds on 4 GPUs", gpu=True, col=3, row=0),
                S("e", "Evaluate", "step", "bullseye", "500 seeds in shards", gpu=True, col=4, row=0),
                S("p", "Report", "step", "chart", "summary.json, video", col=5, row=0),
                S("h", "Stage release", "step", "file_out", "model card, no upload", col=6, row=0),
            ),
            (E("i", "f"), E("f", "c"), E("c", "t"), E("t", "e"), E("e", "p"), E("p", "h")),
        ),
        caption="Read from left to right: each tile is one stage of the job, from the environment to the staged "
                "model folder.",
        note="Mermaid block 0",
    ),
    Entry(
        PUSHT,
        grid(
            "il-pusht-wrapper", "How run_upstream.py sends the Rerun log of the fork to a file",
            "1. The Slurm stage calls run_upstream.py train with --rrd train.rrd, --deterministic and the "
            "overrides. 2. The wrapper replaces rr.init of the rerun module: spawn=False, then rr.save(train.rrd). "
            "3. It wraps Logger.log_dict, so that each dict goes to train_log.jsonl. 4. It sets deterministic "
            "kernels and ignores the benchmark switch. 5. It starts lerobot.scripts.train of the fork with runpy "
            "and the overrides as sys.argv. 6. The fork calls rr.init(\"lerobot\", spawn=True) at L468. 7. No "
            "viewer starts; every rr.log goes to train.rrd. 8. The fork calls rr.log during training and "
            "evaluation.",
            (
                S("j", "Slurm stage", "input", "terminal", "train or eval", col=0, row=0),
                S("w", "run_upstream.py", "step", "plug", "3. log_dict to jsonl",
                  sub2="4. deterministic kernels", col=1, row=0),
                S("f", "Fork script", "step", "code", "train.py or eval.py", col=2, row=0),
                S("rr", "rerun module", "step", "film", "rr.init, rr.log", col=3, row=0),
            ),
            (
                E("j", "w", "1. train --rrd"), E("w", "f", "5. runpy"), E("f", "rr", "6. rr.init"),
            ),
            pitch=380,
        ),
        caption="Follow the numbers: the solid arrows are calls, the dashed arrow is the reply of the patched "
                "rerun module; steps 3 and 4 stay inside the wrapper.",
        note="Mermaid block 1 (sequence diagram)",
        loops=(
            Loop("w", "rr", "2. patch rr.init: save to file", dashed=False, lane=1, via="above"),
            Loop("f", "rr", "8. rr.log", dashed=False, lane=0, via="above"),
            Loop("rr", "f", "7. no viewer: to train.rrd"),
        ),
    ),
    Entry(
        L07,
        grid(
            "il-lerobot07-pipeline", "The PushT pipeline on LeRobot 0.7",
            "install_env.sh runs uv sync --frozen and writes ENV_MANIFEST.json. fetch07.py gets the dataset v3.0 "
            "and the published main policy, checks SHA-256 and writes FETCH_MANIFEST.json. The check stage tests "
            "the manifests and the dataset hashes and runs 87 pytest checks. The train stage (pool07.py calls "
            "run07.py) puts NSEEDS runs across all GPUs, with one AV1 thread and no optimizer save. The eval stage "
            "(eval07.py) runs lerobot-eval shards across the GPUs over seeds 100000 to 100499 and merges them. "
            "report07.py writes summary.json, 3 figures and 1 video.",
            (
                S("i", "Install", "input", "box", "uv sync --frozen", col=0, row=0),
                S("f", "Fetch", "step", "cloud", "fetch07.py, SHA-256", col=1, row=0),
                S("c", "Check", "guard", "shield", "87 pytest checks", col=2, row=0),
                S("t", "Train", "step", "network", "NSEEDS runs, all GPUs", gpu=True, col=3, row=0),
                S("e", "Evaluate", "step", "bullseye", "eval07.py, in shards", gpu=True, col=4, row=0),
                S("p", "Report", "step", "chart", "3 figures, 1 video", col=5, row=0),
            ),
            (E("i", "f"), E("f", "c"), E("c", "t"), E("t", "e"), E("e", "p")),
        ),
        caption="Read from left to right: each tile is one stage of the job, from the locked environment to the "
                "report.",
        note="Mermaid block 0",
    ),
    Entry(
        KAG,
        grid(
            "il-kaggle-build", "How the two imitation learning notebooks are built and run",
            "build_il_notebooks.py reads the lesson files and the results files of the repository and writes two "
            "notebooks: the code sits in %%writefile cells and the expected numbers are inside. A notebook runs on "
            "Kaggle with Run All, with the weights, samples and held-out episodes from the Hugging Face Hub. On "
            "the cluster, jupyter nbconvert runs it in an empty folder and the result goes to proof/proof.json.",
            (
                S("f", "Lesson files", "input", "folder", "of the repository", col=0, row=0),
                S("r", "Results files", "data", "chart", "of the repository", col=0, row=1),
                S("b", "Build", "step", "code", "build_il_notebooks.py", col=1, row=0),
                S("n", "Two notebooks", "data", "doc", "%%writefile cells", col=2, row=0),
                S("k", "Kaggle", "step", "cloud", "Run All", col=3, row=0),
                S("h", "Hugging Face Hub", "data", "database", "weights, episodes", col=4, row=0),
                S("c", "Cluster", "step", "terminal", "nbconvert, empty folder", col=3, row=1),
                S("p", "Proof", "data", "cube_check", "proof/proof.json", col=4, row=1),
            ),
            (
                E("f", "b"), E("r", "b"), E("b", "n"), E("n", "k"), E("n", "c"), E("h", "k"), E("c", "p"),
            ),
            pitch=270,
        ),
        caption="Read from left to right: the builder writes two notebooks with the expected numbers inside; "
                "Kaggle runs them with files from the Hub, the cluster writes the proof file.",
        note="Mermaid block 0",
    ),
    Entry(
        ICML,
        row(
            "il-icml-idea", "Imitation learning in one line",
            "An expert shows the task by teleoperation or video. The demonstrations are pairs of state and "
            "action. Learning fits a policy to the pairs. The policy maps a state to an action, and the robot "
            "does the task alone.",
            S("e", "Expert", "input", "person", "teleoperation, video"),
            S("d", "Demonstrations", "data", "database", "state, action pairs"),
            S("l", "Learning", "step", "network", "fit a policy"),
            S("p", "Policy", "step", "formula", "state to action"),
            S("r", "Robot", "target", sub="does the task alone"),
        ),
        caption="Read from left to right: from the expert to the robot that does the task alone.",
        note="Mermaid block 0",
    ),
    Entry(
        ICML,
        grid(
            "il-icml-choose-method", "Which imitation learning method fits the task",
            "Can the expert label the states that the learner reaches? Yes: DAgger aggregates expert labels on "
            "the learner states (S32). No: do small mistakes stay small (S21)? Yes, for a reactive task where the "
            "demonstrations cover the states: behavioral cloning (S17-S21). No, the errors compound: inverse RL "
            "learns the reward, then runs RL (S41-S73). With known dynamics and a small MDP: model-given IRL, "
            "max-margin or MaxEnt (S45-S60). Otherwise: model-free IRL, guided cost learning or GAIL (S61-S72).",
            (
                S("q1", "Expert can label?", "guard", "question", "states the learner reaches", col=0, row=0),
                S("da", "DAgger", "step", "refresh", "aggregate labels (S32)", col=0, row=1),
                S("q2", "Mistakes stay small?", "guard", "question", "(S21)", col=1, row=0),
                S("bc", "Behavioral cloning", "step", "film", "reactive task (S17-S21)", col=1, row=1),
                S("irl", "Inverse RL", "step", "bullseye", "reward, then RL (S41-S73)", col=2, row=0),
                S("q3", "Known dynamics?", "guard", "question", "and a small MDP", col=3, row=0),
                S("mg", "Model-given IRL", "step", "formula", "max-margin, MaxEnt", col=3, row=1),
                S("mf", "Model-free IRL", "step", "network", "guided cost learning, GAIL", col=4, row=0),
            ),
            (
                E("q1", "q2", "no"), E("q2", "irl", "no: errors compound"), E("irl", "q3"),
                E("q3", "mf", "no"),
            ),
            pitch=320,
        ),
        caption="Answer each dark question: \"no\" leads to the right, \"yes\" leads down to the method.",
        note="Mermaid block 1",
        loops=(
            Loop("q1", "da", "yes", dashed=False),
            Loop("q2", "bc", "yes: demos cover the states", dashed=False),
            Loop("q3", "mg", "yes", dashed=False),
        ),
    ),
]
