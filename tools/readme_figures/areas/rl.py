# SPDX-License-Identifier: Apache-2.0
"""Figures of the reinforcement learning laboratory in reinforcement_learning/.

Regenerate: python3 -m tools.readme_figures all --area rl
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, G, S, grid
from tools.readme_figures.render import Loop

RL = "reinforcement_learning/README.md"
EPI = "reinforcement_learning/epiflow/README.md"
EXP = "reinforcement_learning/experiments/README.md"
GDPO = "reinforcement_learning/gdpo/README.md"
KAG = "reinforcement_learning/kaggle/README.md"
LLM = "reinforcement_learning/llm_agent_rl/README.md"
OAC = "reinforcement_learning/offline_actor_critic/README.md"
ORL = "reinforcement_learning/offline_rl/README.md"
O2O = "reinforcement_learning/offline_to_online/README.md"
HF = "reinforcement_learning/openrlhf/README.md"
PT = "reinforcement_learning/post_training/README.md"
RLLIB = "reinforcement_learning/rllib/README.md"

ENTRIES = [
    # reinforcement_learning/README.md
    Entry(
        RL,
        grid(
            "rl-main-three-stages", "Learn, understand, develop: the research loop of the laboratory",
            "1. Learn: write the algorithm in exercises/. 2. Understand: test it against the paper and sweep over "
            "seeds. An observation is a measured surprise. A hypothesis comes with a number that can refute it. "
            "3. Develop: the smallest change, a variant in algorithms/. A test shows that a special case equals "
            "the baseline. A grid on Slurm runs baseline and variant with the same seeds. Is the variant better "
            "than the seed spread? Yes or no, write it down; it becomes the next observation.",
            (
                S("l", "1. Learn", "input", "exercise", "write it: exercises/", col=0, row=0),
                S("u", "2. Understand", "step", "book", "paper tests, seed sweeps", col=1, row=0),
                S("o", "Observation", "step", "eye", "a measured surprise", col=2, row=0),
                S("h", "Hypothesis", "step", "light", "a number can refute it", col=3, row=0),
                S("v", "3. Develop", "step", "code", "variant in algorithms/", col=4, row=0),
                S("t", "Tests", "guard", "shield", "special case = baseline", col=4, row=1),
                S("g", "Grid on Slurm", "step", "table", "baseline, variant, seeds", col=3, row=1),
                S("d", "Beats the spread?", "guard", "question", "better than seed spread", col=2, row=1),
            ),
            (E("l", "u"), E("u", "o"), E("o", "h"), E("h", "v"), E("t", "g"), E("g", "d")),
            pitch=270,
        ),
        caption="Read the top row from left to right, then the lower row from right to left. Every answer of the "
                "last check goes back up to a new observation.",
        note="Mermaid block 0",
        loops=(Loop("v", "t", dashed=False), Loop("d", "o", "yes or no: write it down", dashed=False, via="above")),
    ),
    Entry(
        RL,
        grid(
            "rl-main-exercises", "From the reading to the four exercises and beyond",
            "Read in third_party: PoRA chapters 17 and 18 and the pora-exercises for ch17 and ch18. Write in this "
            "directory: ex1 policy and value iteration, ex2 DQN, ex3 PPO, ex4 SAC, each one after the other. "
            "Check in the pixi environment: Stable-Baselines3 PPO and SAC against ex3 and ex4. Scale in "
            "third_party: playground PPO on SO101PickCube, then mjlab-agility PPO on Digit V3.",
            (
                S("r1", "PoRA", "input", "book", "chapters 17 and 18", col=0, row=0),
                S("r2", "pora-exercises", "input", "exercise", "ch17, ch18", col=0, row=1),
                S("e1", "ex1: MDP", "step", "formula", "policy, value iteration", col=1, row=0),
                S("e2", "ex2: DQN", "step", "network", col=2, row=0),
                S("e3", "ex3: PPO", "step", "network", col=3, row=0),
                S("e4", "ex4: SAC", "step", "network", col=4, row=0),
                S("s", "Stable-Baselines3", "guard", "shield", "PPO and SAC", col=5, row=0),
                S("p", "playground", "step", "arm", "PPO, SO101PickCube", col=3, row=1),
                S("m", "mjlab-agility", "step", "legs", "PPO, Digit V3", col=4, row=1),
            ),
            (
                E("r1", "e1"), E("r2", "e1"), E("r2", "e2"), E("e1", "e2"), E("e2", "e3"), E("e3", "e4"),
                E("e4", "s"), E("p", "m"),
            ),
            (
                G("r1 r2", "Read"), G("e1 e2 e3 e4", "Write: this directory"), G("s", "Check"),
                G("p m", "Scale"),
            ),
            pitch=270,
        ),
        caption="Read from left to right. Read and Scale use third_party; Check runs in the pixi environment. "
                "From ex3, one arrow goes on to the check and one goes down to the larger code.",
        note="Mermaid block 1",
        loops=(Loop("e3", "s", dashed=False), Loop("e3", "p", dashed=False)),
    ),
    Entry(
        RL,
        grid(
            "rl-main-kl-stop-protocol", "A worked example: two hypotheses for the PPO collapse at clip 0.3",
            "Observation: at clip 0.3 the return is 8.5, not 33.4. Hypothesis 1: the step-size rule is the cause, "
            "a KL stop repairs it. Variant: algorithms/ppo_kl_stop.py, one method changed. Tests: a special case "
            "equals the baseline. Grid 1 on Slurm: 2 agents x 2 clips x 3 seeds. Better than the seed spread? No, "
            "worse in both cases. Diagnosis from the logs: the KL limit acts below the KL scale of the clip range. "
            "Hypothesis 2: a matched target_kl removes the collapse. Grid 2 on Slurm: 3 settings x 3 seeds. "
            "Prediction correct? Yes, 8.2 becomes 39.7. Write down what is proven and what is open.",
            (
                S("o", "Observation", "input", "eye", "clip 0.3: 8.5, not 33.4", col=0, row=0),
                S("h1", "Hypothesis 1", "step", "light", "step-size rule; KL stop", col=1, row=0),
                S("v", "Variant", "step", "code", "ppo_kl_stop.py", col=2, row=0),
                S("t", "Tests", "guard", "shield", "special case = baseline", col=3, row=0),
                S("g1", "Grid 1 on Slurm", "step", "table", "2 agents, 2 clips, 3 seeds", col=3, row=1),
                S("r1", "Beats the spread?", "guard", "question", "better than seed spread", col=2, row=1),
                S("d", "Diagnosis", "step", "search", "KL limit below clip scale", col=1, row=1),
                S("h2", "Hypothesis 2", "step", "light", "matched target_kl", col=0, row=1),
                S("g2", "Grid 2 on Slurm", "step", "table", "3 settings x 3 seeds", col=0, row=2),
                S("r2", "Prediction correct?", "guard", "question", col=1, row=2),
                S("w", "Write it down", "data", "doc", "proven and open", col=2, row=2),
            ),
            (
                E("o", "h1"), E("h1", "v"), E("v", "t"), E("g1", "r1"), E("r1", "d", "no: worse in both cases"),
                E("d", "h2"), E("g2", "r2"), E("r2", "w", "yes: 8.2 becomes 39.7"),
            ),
            pitch=330,
        ),
        caption="Follow the snake: the top row from left to right, the middle row from right to left, the bottom "
                "row from left to right.",
        note="Mermaid block 2",
        loops=(Loop("t", "g1", dashed=False), Loop("h2", "g2", dashed=False)),
    ),
    # reinforcement_learning/epiflow/README.md
    Entry(
        EPI,
        grid(
            "rl-epiflow-architecture", "EpiFlow: from offline data to a one-step actor",
            "Offline data (x, a, r, l, x') trains three things. Q_r and V_r with IQL (Eq. 30-31). Q_s and V_s with "
            "a safety backup and an expectile (Eq. 32-33). And the epigraph value: z is sampled uniformly in "
            "[z_min, z_max] and moves as z' = (z - r) / gamma (Eq. 4); Q_hat(x, z, a) has the target "
            "min{l, gamma V_hat(x', z')} (Eq. 8-9); V_hat(x, z) is its expectile (Eq. 10). The regularizer "
            "relu(V_hat - min{V_r - z, V_s}) (Eq. 11-12) joins Q_r and Q_s into the V_hat loss. Bisection finds "
            "z*(x) (Eq. 13). A flow teacher (Eq. 15) learns from the data. The one-step actor minimizes "
            "-Q_hat(x, z*, a) plus alpha times the distillation from the teacher (Eq. 16-17). Deployment needs "
            "one forward pass.",
            (
                S("d", "Offline data", "input", "database", "(x, a, r, l, x')", col=0, row=1),
                S("qr", "Q_r, V_r", "step", "network", "IQL (Eq. 30-31)", col=1, row=0),
                S("qs", "Q_s, V_s", "step", "shield", "safety backup (Eq. 32-33)", col=1, row=1),
                S("z", "Return target z", "step", "dice", "z' = (z - r) / gamma, Eq. 4", col=1, row=2),
                S("te", "Flow teacher", "step", "wave", "Eq. 15", col=1, row=3),
                S("reg", "Regularizer", "step", "ruler", "min{V_r - z, V_s}, Eq. 11-12", col=2, row=0),
                S("qh", "Q_hat(x, z, a)", "step", "network", "min{l, gamma V_hat'}, Eq. 8-9", col=2, row=2),
                S("vh", "V_hat(x, z)", "step", "formula", "expectile (Eq. 10)", col=3, row=1),
                S("bs", "Bisection", "step", "search", "z*(x), Eq. 13", col=4, row=1),
                S("ac", "One-step actor", "step", "bolt", "Q_hat, distill: Eq. 16-17", col=5, row=1),
                S("run", "Deployment", "step", "arm", "one forward pass", col=5, row=2),
            ),
            (
                E("d", "qr"), E("d", "qs"), E("d", "z"), E("d", "te"), E("qr", "reg"), E("qs", "reg"),
                E("z", "qh"), E("reg", "vh"), E("qh", "vh"), E("vh", "bs"), E("bs", "ac"), E("qh", "ac"),
                E("te", "ac"),
            ),
            pitch=270,
        ),
        caption="Read from left to right: the data trains four parts, the regularizer and Q_hat feed V_hat, and "
                "the actor takes z*, Q_hat and the teacher. Deployment sits under the actor.",
        note="Mermaid block 0",
        loops=(Loop("ac", "run", dashed=False),),
    ),
    # reinforcement_learning/experiments/README.md
    Entry(
        EXP,
        grid(
            "rl-experiments-pipeline", "From a command line to a plot over seeds",
            "A command line such as --clip_ratio 0.1 0.2 0.3 --seed 0 10 20 is parsed (eval, shortcuts, "
            "shorthands); a script calls ExperimentGrid.add() instead. The ExperimentGrid holds 3 x 3 = 9 "
            "experiments and writes a manifest TIME-NAME.json. The local backend runs one process after another; "
            "the Slurm backend runs one array task for each. Both call run_entrypoint, which calls "
            "call_experiment(thunk). Each run writes an output folder with config.json, progress.txt and "
            "pyt_save/model.pt. The plot groups by exp_name and shows the mean and std over the seeds.",
            (
                S("cli", "Command line", "input", "terminal", "--clip_ratio, --seed", col=0, row=0),
                S("s", "Script", "input", "code", "ExperimentGrid.add()", col=0, row=1),
                S("p", "Parse", "step", "funnel", "eval, shortcuts, shorthands", col=1, row=0),
                S("g", "ExperimentGrid", "step", "table", "3 x 3 = 9 experiments", col=2, row=0),
                S("m", "Manifest", "data", "doc", "TIME-NAME.json", col=3, row=0),
                S("l", "Local backend", "step", "cpu", "one process after another", col=4, row=0),
                S("a", "Slurm backend", "step", "server", "one array task each", col=4, row=1),
                S("e", "run_entrypoint", "step", "gear", "call_experiment(thunk)", col=5, row=0),
                S("d", "Output folder", "data", "folder", "config.json, progress.txt", col=6, row=0),
                S("pl", "Plot", "step", "chart", "mean, std over seeds", col=6, row=1),
            ),
            (
                E("cli", "p"), E("s", "g"), E("p", "g"), E("g", "m"), E("m", "l"), E("m", "a"),
                E("l", "e"), E("a", "e"), E("e", "d"),
            ),
        ),
        caption="Read from left to right: two ways in, one grid and one manifest, two backends, one entry point, "
                "then the folder and the plot.",
        note="Mermaid block 0",
        loops=(Loop("d", "pl", dashed=False),),
    ),
    Entry(
        EXP,
        grid(
            "rl-experiments-product", "Several values start every combination",
            "--clip_ratio 0.1 0.2 0.3, --seed 0 10 20 and --total_iterations 1000 combine as a product: "
            "3 x 3 x 1 = 9 experiments, that is 3 variants (names) with 3 seeds each.",
            (
                S("a", "--clip_ratio", "input", "dial", "0.1 0.2 0.3", col=0, row=0),
                S("b", "--seed", "input", "dice", "0 10 20", col=0, row=1),
                S("c", "--total_iterations", "input", "clock", "1000", col=0, row=2),
                S("x", "Product", "step", "table", "3 x 3 x 1", col=1, row=1),
                S("n", "9 experiments", "data", "stack", "3 variants x 3 seeds", col=2, row=1),
            ),
            (E("a", "x"), E("b", "x"), E("c", "x"), E("x", "n")),
            pitch=290,
        ),
        caption="Read from left to right: the value lists of the three flags multiply.",
        note="Mermaid block 1",
    ),
    Entry(
        EXP,
        grid(
            "rl-experiments-parser", "The six passes of the parser",
            "The tokens after ALGO go through six passes. 1. --key starts a key; each later token is a value, "
            "through eval(). 2. A key without values gets True. 3. --key[sh] keeps the shorthand sh. 4. The "
            "shortcuts env, hid, act, cpu, dt become env_name, ac_kwargs:..., num_cpu, datestamp. 5. The config "
            "flags num_cpu, data_dir, datestamp, exp_name (ours: backend, sbatch_args) take one value each. "
            "6. Check: each key is an argument of the thunk, each env_name is in the Gymnasium registry. Then "
            "ExperimentGrid.add(key, values, shorthand).",
            (
                S("t", "Tokens", "input", "terminal", "after ALGO", col=0, row=0),
                S("p1", "1. Keys, values", "step", "tags", "values through eval()", col=1, row=0),
                S("p2", "2. Bare key", "step", "flag", "no values: True", col=2, row=0),
                S("p3", "3. Shorthand", "step", "scissors", "--key[sh] keeps sh", col=3, row=0),
                S("p4", "4. Shortcuts", "step", "bolt", "env, hid, act, cpu, dt", col=3, row=1),
                S("p5", "5. Config flags", "step", "gear", "one value each", col=2, row=1),
                S("p6", "6. Check", "guard", "shield", "thunk args, Gymnasium", col=1, row=1),
                S("g", "ExperimentGrid.add", "step", "table", "key, values, shorthand", col=0, row=1),
            ),
            (E("t", "p1"), E("p1", "p2"), E("p2", "p3"), E("p4", "p5"), E("p5", "p6"), E("p6", "g")),
            pitch=270,
        ),
        caption="Read the top row from left to right, then the lower row from right to left.",
        note="Mermaid block 2",
        loops=(Loop("p3", "p4", dashed=False),),
    ),
    Entry(
        EXP,
        grid(
            "rl-experiments-folders", "How the folder names of a run are built",
            "The exp_name ppo_so100_clip_2m gets a suffix: shorthand plus value for each key with several values, "
            "here _cli0-1. That gives the outer folder [YYYY-MM-DD_]ppo_so100_clip_2m_cli0-1. With seed 10, the "
            "inner folder is [YYYY-MM-DD_HH-MM-SS-]ppo_so100_clip_2m_cli0-1_s10. It holds config.json, "
            "progress.txt and pyt_save/model.pt.",
            (
                S("n", "exp_name", "input", "tags", "ppo_so100_clip_2m", col=0, row=0),
                S("v", "+ Suffix", "step", "scissors", "shorthand + value: _cli0-1", col=1, row=0),
                S("o", "Outer folder", "data", "folder", "ppo_so100_clip_2m_cli0-1", col=2, row=0),
                S("i", "Inner folder", "data", "folder", "..._clip_2m_cli0-1_s10", col=3, row=0),
                S("s", "Seed", "input", "dice", "10", col=3, row=1),
                S("f", "Run files", "data", "doc", "config.json, progress.txt", col=4, row=0),
            ),
            (E("n", "v"), E("v", "o"), E("o", "i"), E("i", "f")),
            pitch=280,
        ),
        caption="Read from left to right; the seed joins at the inner folder. An optional date prefix comes "
                "before each folder name.",
        note="Mermaid block 3",
        loops=(Loop("s", "i", dashed=False, via="above"),),
    ),
    Entry(
        EXP,
        grid(
            "rl-experiments-slurm", "One Slurm array task for each experiment",
            "1. You call experiments.run on the login node: ppo --clip_ratio 0.1 0.2 0.3 --seed 0 10 20 --backend "
            "slurm. 2. It builds the grid: 9 experiments, one clock. 3. It writes the manifest JSON. 4. It calls "
            "sbatch --array=0-8 --cpus-per-task=1 with the manifest and rl_experiment_grid.sh. 5. Slurm answers: "
            "Submitted batch job 26009180. 6. Slurm starts array task i with SLURM_ARRAY_TASK_ID=i on a compute "
            "node. 7. The task runs pixi shell-hook --frozen, then python -m experiments.run_entrypoint MANIFEST i. "
            "8. call_experiment runs experiment i and writes config.json, progress.txt and model.pt.",
            (
                S("u", "You", "input", "person", "login node", col=0, row=0),
                S("r", "experiments.run", "step", "terminal", "2. grid: 9 experiments",
                  sub2="3. write the manifest", col=1, row=0),
                S("s", "Slurm", "step", "server", "the scheduler", col=2, row=0),
                S("t", "Array task i", "step", "cpu", "7. pixi, run_entrypoint",
                  sub2="8. call_experiment(i)", col=3, row=0),
            ),
            (E("u", "r", "1. ppo ... --backend slurm"), E("r", "s", "4. sbatch --array=0-8"),
             E("s", "t", "6. SLURM_ARRAY_TASK_ID=i")),
            pitch=360,
        ),
        caption="Follow the numbers: solid arrows are calls, the dashed arrow is the answer of Slurm; steps 2, 3, "
                "7 and 8 stay inside one participant.",
        note="Mermaid block 4 (sequence diagram)",
        loops=(Loop("s", "u", "5. Submitted batch job 26009180"),),
    ),
    # reinforcement_learning/gdpo/README.md
    Entry(
        GDPO,
        grid(
            "rl-gdpo-normalization", "GRPO and GDPO: where the normalization happens",
            "The rewards r_k,j come for B groups, G rollouts and n rewards. GRPO first sums them with weights, "
            "r = sum_k w_k r_k (Eq. 1), then normalizes in the group: (r - group mean) / group std (Eq. 2). GDPO "
            "first normalizes each reward in its group: (r_k - group mean_k) / group std_k (Eq. 4), then sums the "
            "advantages, A_sum = sum_k w_k A_k (Eq. 5, Eq. 7), then normalizes over the batch: "
            "(A_sum - batch mean) / (batch std + eps) (Eq. 6). Both feed the clipped objective with the token mean "
            "(Eq. 3).",
            (
                S("r", "Rewards r_k,j", "input", "bullseye", "groups, rollouts, rewards", col=0, row=0),
                S("s", "Weighted sum", "step", "sigma", "r = sum_k w_k r_k, Eq. 1", col=1, row=0),
                S("gn", "Group norm", "step", "balance", "(r - mean) / std, Eq. 2", col=2, row=0),
                S("pn", "Norm each reward", "step", "balance", "in its group, Eq. 4", col=1, row=1),
                S("as", "Weighted sum", "step", "sigma", "A_sum, Eq. 5 and Eq. 7", col=2, row=1),
                S("bn", "Batch norm", "step", "balance", "over the batch, Eq. 6", col=3, row=1),
                S("l", "Clipped objective", "step", "formula", "token mean, Eq. 3", col=4, row=0),
            ),
            (
                E("r", "s"), E("s", "gn"), E("r", "pn"), E("pn", "as"), E("as", "bn"), E("gn", "l"),
                E("bn", "l"),
            ),
            (G("s gn", "GRPO"), G("pn as bn", "GDPO")),
            pitch=270,
        ),
        caption="Read from left to right: GRPO sums first and normalizes once; GDPO normalizes each reward, sums, "
                "then normalizes over the batch.",
        note="Mermaid block 0",
    ),
    # reinforcement_learning/kaggle/README.md
    Entry(
        KAG,
        grid(
            "rl-kaggle-build", "How the reinforcement learning notebooks get their files",
            "build_notebooks.py reads files of the repository (ours, Apache-2.0) and writes a notebook with "
            "%%writefile cells and no stored output. The notebook writes our files to lesson_src/, which goes into "
            "the laboratory folder in the temporary folder. The course repository, at one fixed commit and with no "
            "license, is downloaded at run time into the same folder; course_fills.json adds our lines. The "
            "laboratory runs the tests, grids and reports. compare_results.py compares them with the numbers of "
            "the repository and writes results/: summary JSON, figures and progress files.",
            (
                S("r", "Repository files", "input", "folder", "ours, Apache-2.0", col=0, row=0),
                S("b", "Build", "step", "code", "build_notebooks.py", col=1, row=0),
                S("n", "Notebook", "data", "doc", "%%writefile, no output", col=2, row=0),
                S("w", "lesson_src/", "data", "folder", "our files", col=3, row=0),
                S("l", "Laboratory folder", "step", "stack", "in the temporary folder", col=4, row=0),
                S("t", "Run", "step", "terminal", "tests, grids, reports", col=5, row=0),
                S("k", "Compare", "guard", "shield", "compare_results.py", col=6, row=0),
                S("o", "results/", "data", "chart", "summary JSON, figures", col=7, row=0),
                S("f", "course_fills.json", "data", "doc", "our lines", col=3, row=1),
                S("c", "Course repository", "input", "cloud", "fixed commit, no license", col=4, row=1),
            ),
            (
                E("r", "b"), E("b", "n"), E("n", "w"), E("w", "l"), E("f", "l"), E("l", "t"), E("t", "k"),
                E("k", "o"),
            ),
        ),
        caption="Read the top row from left to right: it holds only our files. The lower row adds the course "
                "files for the PPO notebook.",
        note="Mermaid block 0",
        loops=(Loop("c", "l", "download at run time", dashed=False, via="above"),),
    ),
    # reinforcement_learning/llm_agent_rl/README.md
    Entry(
        LLM,
        grid(
            "rl-llm-agent-rl-update", "One update of the language model agent: PPO branch and GRPO branch",
            "Sample 32 starts x 8 episodes, 256 episodes per update. Run a batched multi-turn rollout with "
            "model.generate and grid_task.py. Mask the generated action tokens and skip the environment tokens. "
            "The PPO branch uses the critic V, GAE and whitening; the GRPO branch normalizes with the group mean "
            "and std. Both feed the clipped surrogate with the k3 KL, minibatch 64, 1 epoch. Every 10 updates a "
            "greedy evaluation runs on 200 fixed starts. report.py writes summary.json, curves.csv, examples.json "
            "and the figures.",
            (
                S("s", "Sample starts", "input", "dice", "32 starts x 8 episodes", col=0, row=0),
                S("r", "Rollout", "step", "chat", "batched, multi-turn", gpu=True, col=1, row=0),
                S("m", "Mask", "step", "mask", "action tokens only", col=2, row=0),
                S("p", "PPO branch", "step", "network", "critic V, GAE, whiten", gpu=True, col=3, row=0),
                S("g", "GRPO branch", "step", "layers", "group mean, std", col=3, row=1),
                S("u", "Update", "step", "gear", "clipped surrogate, k3 KL", gpu=True, col=4, row=0),
                S("e", "Greedy eval", "step", "bullseye", "200 fixed starts", gpu=True, col=5, row=0),
                S("rep", "Report", "step", "chart", "report.py, figures", col=5, row=1),
            ),
            (
                E("s", "r"), E("r", "m"), E("m", "p"), E("m", "g"), E("p", "u"), E("g", "u"), E("u", "e"),
            ),
        ),
        caption="Read from left to right: the mask feeds one of the two branches, and the evaluation every 10 "
                "updates goes to the report.",
        note="Mermaid block 0",
        loops=(Loop("e", "rep", dashed=False),),
    ),
    # reinforcement_learning/offline_actor_critic/README.md
    Entry(
        OAC,
        grid(
            "rl-offline-actor-critic-sweep", "Three offline agents, one sweep, held-out report seeds",
            "The OGBench offline dataset has 1M transitions per task. Three agents learn from it: SAC+BC (Q max + "
            "alpha * BC MSE), IQL (expectile V and an AWR actor) and FQL (a 10-step flow and a 1-step distill). "
            "experiments.py launch runs them on 4 GPUs with CUDA MPS. experiments.py select picks the best alpha "
            "on seeds 0 and 1. report.py uses the held-out seeds 10 to 15, the cluster bootstrap and the figures.",
            (
                S("d", "OGBench data", "input", "database", "1M transitions per task", col=0, row=1),
                S("a1", "SAC+BC", "step", "network", "Q max + alpha BC MSE", col=1, row=0),
                S("a2", "IQL", "step", "network", "expectile V, AWR actor", col=1, row=1),
                S("a3", "FQL", "step", "wave", "10-step flow, distill", col=1, row=2),
                S("l", "Launch", "step", "server", "4 GPUs with CUDA MPS", gpu=True, col=2, row=1),
                S("sel", "Select alpha", "guard", "funnel", "best on seeds 0, 1", col=3, row=1),
                S("rep", "Report", "step", "chart", "held-out seeds 10 to 15", col=4, row=1),
            ),
            (
                E("d", "a1"), E("d", "a2"), E("d", "a3"), E("a1", "l"), E("a2", "l"), E("a3", "l"),
                E("l", "sel"), E("sel", "rep"),
            ),
        ),
        caption="Read from left to right: one dataset, three agents, one launch, then the selection seeds and "
                "the report seeds.",
        note="Mermaid block 0",
    ),
    # reinforcement_learning/offline_rl/README.md
    Entry(
        ORL,
        grid(
            "rl-offline-rl-overestimation", "Why fitted Q-iteration overestimates offline, and how CQL repairs it",
            "A fixed dataset D of (s, a, r, s') comes from pi_beta. The Bellman target is y = r + gamma max_a' "
            "Q(s', a'). Q is regressed onto y on the (s, a) in D. Does max_a' pick an action that is not in D? "
            "Yes: no data corrects it, and the overestimation grows each iteration (S24, S40); the policy follows "
            "the fantasy. CQL pushes down logsumexp Q and pushes up Q on the data (S56): the conservative Q stays "
            "below Q* (S55), and the policy stays near the data.",
            (
                S("d", "Fixed dataset D", "input", "database", "(s, a, r, s') from pi_beta", col=0, row=0),
                S("b", "Bellman target", "step", "formula", "y = r + gamma max Q(s', a')", col=1, row=0),
                S("r", "Regress Q", "step", "axes", "onto y, on (s, a) in D", col=2, row=0),
                S("m", "Action not in D?", "guard", "question", "max_a' picks it", col=3, row=0),
                S("o", "Overestimation", "step", "chart", "grows each iteration", sub2="S24, S40", col=4, row=0),
                S("p1", "Policy", "step", "wand", "follows the fantasy", col=5, row=0),
                S("c", "Conservative Q", "step", "shield", "below Q* (S55)",
                  sub2="down: logsumexp Q, up: data", col=3, row=1),
                S("p2", "Policy", "step", "pin", "stays near the data", col=4, row=1),
            ),
            (E("d", "b"), E("b", "r"), E("r", "m"), E("m", "o", "yes: no data corrects it"), E("o", "p1"),
             E("c", "p2")),
            pitch=340,
        ),
        caption="Read the top row from left to right: the yes branch is the failure. The arrow down is the CQL "
                "repair.",
        note="Mermaid block 0",
        loops=(Loop("m", "c", "CQL (S56)", dashed=False),),
    ),
    # reinforcement_learning/offline_to_online/README.md
    Entry(
        O2O,
        grid(
            "rl-offline-to-online-waves", "From the offline phase to the online phase, in three waves",
            "The OGBench dataset has 1M transitions. The offline phase runs 500k updates and writes "
            "agent_offline.pt. The online phase runs 100k env steps from it, directly or through the wave 2 "
            "variants (retain K, WSRL W). It writes eval.csv, agent.pt and done.json. Wave 3 runs 8 fresh seeds "
            "and an ablation; report.py makes the tables and plots in results/, deploy.py tests unseen seeds, "
            "the latency and makes GIFs.",
            (
                S("d", "OGBench dataset", "input", "database", "1M transitions", col=0, row=0),
                S("off", "Offline phase", "step", "network", "500k updates", gpu=True, col=1, row=0),
                S("ck", "Checkpoint", "data", "file_out", "agent_offline.pt", col=2, row=0),
                S("w2", "Wave 2 variants", "step", "layers", "retain K, WSRL W", col=3, row=0),
                S("on", "Online phase", "step", "refresh", "100k env steps", gpu=True, col=4, row=0),
                S("out", "Run files", "data", "folder", "eval.csv, agent.pt", col=4, row=1),
                S("w3", "Wave 3", "step", "dice", "8 fresh seeds, ablation", gpu=True, col=3, row=1),
                S("rep", "Report", "step", "chart", "tables and plots", col=2, row=1),
                S("dep", "Deploy", "step", "film", "unseen seeds, latency", col=2, row=2),
            ),
            (
                E("d", "off"), E("off", "ck"), E("ck", "w2"), E("w2", "on"), E("out", "w3"), E("w3", "rep"),
                E("w3", "dep"),
            ),
        ),
        caption="Read the top row from left to right, then the lower rows from right to left. The arrow over "
                "wave 2 is the direct way to the online phase.",
        note="Mermaid block 0",
        loops=(Loop("ck", "on", dashed=False, via="above"), Loop("on", "out", dashed=False)),
    ),
    # reinforcement_learning/openrlhf/README.md
    Entry(
        HF,
        grid(
            "rl-openrlhf-pipeline", "Reward model, DPO and three RL runs, judged on held-out prompts",
            "UltraFeedback binarized gives 30,000 train pairs, 16,384 RL prompts, 1,621 test pairs and 1,629 test "
            "prompts. The reward model (Bradley-Terry, GPUs 0-1) and DPO (beta 0.1, GPUs 2-3) train on the "
            "preferences. The reward model drives three RL runs: rl_reinforce (REINFORCE++, hybrid engine, 4 "
            "GPUs), rl_ppo (PPO with a GAE critic, hybrid engine, 4 GPUs) and rl_async (REINFORCE++, async, 2 GPUs "
            "train and 2 GPUs vLLM). The evaluation runs 1,629 held-out prompts x 2 samples for 6 policies on 4 "
            "GPUs. The scores are judge 1, judge 2, our RM, KL to base and length. report.py gives win rates with "
            "cluster-bootstrap intervals.",
            (
                S("d", "UltraFeedback", "input", "database", "binarized, 30,000 pairs", col=0, row=1),
                S("rm", "Reward model", "step", "bullseye", "Bradley-Terry, GPUs 0-1", gpu=True, col=1, row=1),
                S("dpo", "DPO", "step", "balance", "beta 0.1, GPUs 2-3", gpu=True, col=1, row=3),
                S("r1", "rl_reinforce", "step", "network", "REINFORCE++, 4 GPUs", gpu=True, col=2, row=0),
                S("r2", "rl_ppo", "step", "network", "PPO + critic, 4 GPUs", gpu=True, col=2, row=1),
                S("r3", "rl_async", "step", "network", "2 train, 2 vLLM GPUs", gpu=True, col=2, row=2),
                S("e", "Evaluate", "step", "chat", "1,629 prompts x 2", gpu=True, col=3, row=1),
                S("j", "Scores", "step", "balance", "judges, our RM, KL", col=4, row=1),
                S("rep", "Report", "step", "chart", "win rates, bootstrap", col=5, row=1),
            ),
            (
                E("d", "rm"), E("d", "dpo"), E("rm", "r1"), E("rm", "r2"), E("rm", "r3"), E("dpo", "e"),
                E("r1", "e"), E("r2", "e"), E("r3", "e"), E("e", "j"), E("j", "rep"),
            ),
        ),
        caption="Read from left to right: one data set, two preference models, three RL runs, then one "
                "evaluation of all six policies.",
        note="Mermaid block 0",
    ),
    Entry(
        HF,
        grid(
            "rl-openrlhf-hybrid-step", "One RL global step on the hybrid engine",
            "The PPOTrainer is a Ray single controller. 1. It wakes the 4 vLLM engines (0.2 GPU each), they "
            "generate 1,024 answers and sleep. 2. It reloads the policy, reference, reward model and critic "
            "(DeepSpeed ZeRO-3, 0.2 GPU each) and runs the forward pass: log-probs, reference log-probs, rewards, "
            "values. 3. It puts the KL in the reward and computes advantages with whitening. 4. The models fit "
            "(8 optimizer steps of 128 answers) and are offloaded. 5. It wakes the vLLM engines with the weights, "
            "sent over CUDA IPC in 512 MiB chunks.",
            (
                S("v", "4 vLLM engines", "step", "chat", "0.2 GPU each", gpu=True, col=0, row=0),
                S("c", "PPOTrainer", "input", "server", "Ray, single controller",
                  sub2="3. KL, advantages, whiten", col=1, row=0),
                S("m", "Four models", "step", "layers", "policy, ref, RM, critic",
                  sub2="ZeRO-3, 0.2 GPU each", gpu=True, col=2, row=0),
            ),
            (E("c", "v", "1. generate 1,024"), E("c", "m", "2. forward")),
            pitch=380,
        ),
        caption="Follow the numbers from the controller in the middle; step 3 stays inside the controller.",
        note="Mermaid block 1 (sequence diagram)",
        loops=(Loop("c", "m", "4. fit 8 x 128, offload", dashed=False, via="above"),
               Loop("c", "v", "5. weights over CUDA IPC", dashed=False, via="above")),
    ),
    # reinforcement_learning/post_training/README.md
    Entry(
        PT,
        grid(
            "rl-post-training-local-session", "The unchanged cookbook loop on one local GPU",
            "The loop of the cookbook stays unchanged: the dataset gives prompts, the score gives advantages, the "
            "advantages give samples. local_session.py puts the work on one GPU. The prompts go to the vLLM "
            "generator (sample), which returns tokens and log-probabilities for the score. The samples go to the "
            "PyTorch trainer with LoRA and AdamW (forward_backward); the trainer runs optim_step on itself and "
            "sends the weights to the generator as an adapter file (weights_sync).",
            (
                S("d", "Dataset", "input", "database", col=0, row=0),
                S("p", "Prompts", "step", "chat", "call: sample", col=1, row=0),
                S("s", "Score", "step", "bullseye", col=3, row=0),
                S("a", "Advantages", "step", "sigma", col=4, row=0),
                S("b", "Samples", "step", "stack", col=5, row=0),
                S("g", "Generator", "step", "bolt", "vLLM", gpu=True, col=2, row=1),
                S("t", "Trainer", "step", "network", "PyTorch, LoRA, AdamW", sub2="optim_step", gpu=True,
                  col=5, row=1),
            ),
            (E("d", "p"), E("p", "g"), E("s", "a"), E("a", "b")),
            (G("d p s a b", "cookbook, unchanged: the loop"), G("g t", "local_session.py: one GPU")),
            pitch=270, margin=220,
        ),
        caption="The top frame is the cookbook loop, the lower frame the local GPU. Follow the arrows from the "
                "prompts down to the generator and round the circle.",
        note="Mermaid block 0",
        loops=(Loop("g", "s", "tokens and log-probabilities", dashed=False, via="above"),
               Loop("b", "t", "forward_backward", dashed=False),
               Loop("t", "g", "weights_sync: adapter file", dashed=False)),
    ),
    # reinforcement_learning/rllib/README.md
    Entry(
        RLLIB,
        grid(
            "rl-rllib-architecture", "RLlib on Slurm: driver, env runners, learners and the metrics",
            "One Slurm job holds one Ray cluster. The driver runs Algorithm.train() and training_step(). It asks "
            "the env runners (1 CPU each: a MuJoCo env, the RLModule for inference and the MeanStdFilter "
            "connector) for samples: PPO and SAC wait for them, APPO does not wait. It also sends them the "
            "weights. The env runners send episodes to the learners of the LearnerGroup (1 GPU each): learner 1 "
            "has the loss and the optimizer, learner M is a DDP copy, and the learners all-reduce their "
            "gradients. Learner 1 sends the weights and weights_seq_no back to the driver. The Ray metrics agent "
            "on port 8090 gives the metrics of env runners and learners to Prometheus (Bearer token), and the "
            "Grafana dashboard grafana/rllib_dashboard.json shows them.",
            (
                S("ts", "Driver", "input", "server", "training_step()", sub2="Algorithm.train()", col=0, row=0),
                S("e1", "Env runner 1", "step", "cpu", "MuJoCo env, RLModule", sub2="MeanStdFilter",
                  col=1, row=0),
                S("e2", "Env runner N", "step", "cpu", "1 CPU each", col=1, row=1),
                S("l1", "Learner 1", "step", "network", "loss, optimizer", gpu=True, col=2, row=0),
                S("l2", "Learner M", "step", "network", "DDP copy", gpu=True, col=2, row=1),
                S("p", "Prometheus", "data", "database", "Ray metrics :8090", sub2="Bearer token", col=1.5, row=2),
                S("g", "Grafana", "step", "chart", "rllib_dashboard.json", col=2.5, row=2),
            ),
            (
                E("ts", "e1", "sample, weights"), E("ts", "e2"), E("e1", "l1", "episodes"),
                E("e2", "l2", "episodes"), E("l2", "l1", "all-reduce", side="right"), E("p", "g"),
            ),
            (G("ts e1 e2 l1 l2", "Slurm job: one Ray cluster"),),
            pitch=300, margin=170,
        ),
        caption="Solid arrows run inside the Slurm job; dashed arrows carry the metrics of env runners and "
                "learners. PPO and SAC wait for the samples, APPO does not.",
        note="Mermaid block 0",
        loops=(
            Loop("l1", "ts", "weights + weights_seq_no", dashed=False, via="above"),
            Loop("l1", "l2", "all-reduce", dashed=False),
            Loop("e2", "p"), Loop("l2", "p"),
        ),
    ),
]
