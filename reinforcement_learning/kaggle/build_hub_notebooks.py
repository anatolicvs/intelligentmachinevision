"""Builds three Kaggle notebooks that demonstrate released policies end to end (ours, Apache-2.0).

  offline_rl_ogbench_hub.ipynb          reinforcement_learning/offline_actor_critic
  offline_to_online_ogbench_hub.ipynb   reinforcement_learning/offline_to_online
  grid_agent_ppo_grpo_hub.ipynb         reinforcement_learning/llm_agent_rl

Each notebook follows one story: the problem, a look at the data, the model in a few lines, a small live training
run, the published weights from the Hugging Face Hub, the policy acting (an animation), an evaluation with an
interval and the comparison with the number of the repository. The loader comes from the model repository on the
Hub, so the notebook carries no lesson file. Helper cells are hidden on Kaggle (cell metadata "_kg_hide-input").
The episode-by-episode parity check is an appendix.

Run from the repository root:

    python reinforcement_learning/kaggle/build_hub_notebooks.py                 # writes the notebooks
    python reinforcement_learning/kaggle/build_hub_notebooks.py --check         # exit 1: a notebook is old
    python reinforcement_learning/kaggle/build_hub_notebooks.py --markdown DIR  # the text cells, for review
    python reinforcement_learning/kaggle/build_hub_notebooks.py --stage DIR --user KAGGLE_USER

Environment variables of the notebooks, for a run before the upload or without internet:
  RL_HUB_SOURCE       a local model folder in place of the Hub repository
  RL_HUB_BASE_MODEL   a local copy of the base model (language model notebook)
  OGBENCH_DATA_DIR    a folder with the OGBench datasets (else OGBench downloads them to ~/.ogbench/data)
  RL_HUB_EPISODES     episodes for each policy in the evaluation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RL = "reinforcement_learning"
HIDDEN = {"_kg_hide-input": True, "jupyter": {"source_hidden": True}}
QUIET = {"_kg_hide-output": True, "jupyter": {"outputs_hidden": True}}


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text: str, metadata: dict | None = None) -> dict:
    return {"cell_type": "code", "metadata": dict(metadata or {}), "execution_count": None, "outputs": [],
            "source": text.strip("\n")}


def hidden(text: str) -> dict:
    return code(text, HIDDEN)


def load_json(repo_path: str):
    return json.loads((REPO / repo_path).read_text(encoding="utf-8"))


# ======================================================================================== shared cells

INSTALL = '''
# Kaggle already has PyTorch, NumPy and Matplotlib. This cell adds the packages that the notebook needs.
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version


def install(packages, no_deps=False):
    """Installs each package whose installed version differs from the wanted one (None: any version)."""
    need = []
    for name, want in packages.items():
        try:
            have = version(name)
        except PackageNotFoundError:
            have = None
        if have is None or (want and have != want):
            need.append(f"{name}=={want}" if want else name)
    if need:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *(["--no-deps"] if no_deps else []), *need],
                       check=True)
    return need
'''

OGBENCH_PACKAGES = '''
PACKAGES = {"mujoco": "3.4.0", "gymnasium": "1.2.3", "imageio": None, "absl-py": None, "dm-env": None, "dm-tree": None,
            "glfw": None, "lxml": None, "pyopengl": None, "pyparsing": None, "safetensors": None, "huggingface_hub": None}
# dm-control lists labmaze, a maze generator for other tasks. labmaze has no ready build for new Python versions, and
# OGBench never calls it. So dm-control and OGBench come without their listed dependencies; the line above has the rest.
WITHOUT_DEPENDENCIES = {"dm-control": "1.0.34", "ogbench": "1.2.0"}
installed = install(PACKAGES) + install(WITHOUT_DEPENDENCIES, no_deps=True)
print("installed:", installed or "nothing, all packages were there")
'''

LLM_PACKAGES = '''
PACKAGES = {"transformers": None, "safetensors": None, "huggingface_hub": None}
print("installed:", install(PACKAGES) or "nothing, all packages were there")
'''

FETCH_OGBENCH = '''
import os
import sys
import time
from pathlib import Path

import warnings

os.environ.setdefault("MUJOCO_GL", "disable")  # we draw our own pictures, so MuJoCo needs no graphics library
warnings.filterwarnings("ignore", message=".*precision lowered.*")  # a harmless note of Gymnasium on each new task
SOURCE = os.environ.get("RL_HUB_SOURCE", "@REPO@")
t0 = time.time()
if Path(SOURCE).is_dir():
    folder = Path(SOURCE)
else:
    from huggingface_hub import snapshot_download
    folder = Path(snapshot_download(SOURCE, revision="@COMMIT@"))
sys.path.insert(0, str(folder))  # the repository carries its own loader, ogbench_policy.py
sys.dont_write_bytecode = True  # leave the model folder as it is, also in the worker processes
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning"  # the worker processes skip the same note of Gymnasium
import ogbench_policy as op

manifest = op.manifest(folder)
damaged = op.verify(folder)
print(f"{len(manifest['policies'])} policies, {sum(p['bytes'] for p in manifest['policies']) / 1e6:.0f} MB, "
      f"loaded in {time.time() - t0:.0f} s; files with a wrong SHA-256: {damaged or 'none'}")
'''

# A hidden helper: one episode as positions, and an animation of it seen from above.
ANIMATE = '''
import base64
import multiprocessing
import tempfile
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML
from matplotlib import animation

TRACK = """
import sys

import numpy as np


def track(folder, name, seeds):
    # Plays the seeds in order until one episode succeeds. Returns its positions, the goal, the success, the seed.
    sys.path.insert(0, folder)
    import ogbench
    import ogbench_policy as op
    import torch

    torch.set_num_threads(1)
    policy = op.load_policy(folder, name)
    env = ogbench.make_env_and_datasets(policy.config["env_name"], env_only=True)
    for seed in seeds:
        np.random.seed(seed)
        env.action_space.seed(seed)
        obs, _ = env.reset(seed=seed)
        policy.reset(seed)
        task = getattr(env.unwrapped, "cur_task_info", None)
        cube = task is not None and "goal_xyzs" in task
        if cube:  # cube tasks: follow the cube that has to move
            moved = int(np.argmax(np.abs(task["goal_xyzs"] - task["init_xyzs"]).sum(axis=1)))
            goal = np.asarray(task["goal_xyzs"][moved])
        else:  # antsoccer: the ball has to reach the goal
            goal = np.asarray([*env.unwrapped.cur_goal_xy, 0.0])
        points, done = [], False
        while not done:
            obs, _, terminated, truncated, info = env.step(policy.act(obs))
            done = terminated or truncated
            if cube:
                points.append([*info["proprio/effector_pos"], *info[f"privileged/block_{moved}_pos"]])
            else:
                points.append([*info["qpos"][:2], 0.0, *info["qpos"][15:17], 0.0])
        if info["success"]:
            break
    return np.asarray(points), goal, bool(info["success"]), seed
"""
helper_dir = tempfile.mkdtemp()
with open(os.path.join(helper_dir, "episode_track.py"), "w") as f:
    f.write(TRACK)
sys.path.insert(0, helper_dir)
import episode_track


def record(name, seeds):
    """Episodes exactly as the evaluation plays them (a new process with the same number settings), seed after seed
    until one succeeds."""
    old = {k: os.environ.get(k) for k in op.EXACT_ENV}
    os.environ.update(op.EXACT_ENV)
    try:
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
            return pool.submit(episode_track.track, str(folder), name, list(seeds)).result()
    finally:
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)


def animate(track, goal, title, labels, frames=60):
    """A GIF of the episode from above. Grey: the robot. Blue: the object. Orange star: the goal."""
    idx = np.linspace(0, len(track) - 1, min(frames, len(track))).astype(int)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    pts = np.vstack([track[:, :2], track[:, 3:5], goal[None, :2]])
    pad = 0.15 * (pts.max(0) - pts.min(0)).max() + 1e-3
    ax.set(xlim=(pts[:, 0].min() - pad, pts[:, 0].max() + pad), ylim=(pts[:, 1].min() - pad, pts[:, 1].max() + pad),
           xlabel="x (m)", ylabel="y (m)", title=title)
    ax.set_aspect("equal")
    ax.scatter(*goal[:2], marker="*", s=260, color="#bd601c", label="goal", zorder=3)
    robot_line, = ax.plot([], [], color="0.6", lw=1)
    thing_line, = ax.plot([], [], color="#246bce", lw=2)
    robot_dot, = ax.plot([], [], "o", color="0.4", label=labels[0])
    thing_dot, = ax.plot([], [], "o", color="#246bce", ms=9, label=labels[1])
    step = ax.text(0.02, 0.96, "", transform=ax.transAxes, va="top")
    ax.legend(loc="lower right", fontsize=8, frameon=False)

    def draw(k):
        i = idx[k]
        robot_line.set_data(track[: i + 1, 0], track[: i + 1, 1])
        thing_line.set_data(track[: i + 1, 3], track[: i + 1, 4])
        robot_dot.set_data([track[i, 0]], [track[i, 1]])
        thing_dot.set_data([track[i, 3]], [track[i, 4]])
        step.set_text(f"step {i + 1} of {len(track)}")
        return robot_line, thing_line, robot_dot, thing_dot, step

    anim = animation.FuncAnimation(fig, draw, frames=len(idx), interval=80, blit=True)
    with tempfile.NamedTemporaryFile(suffix=".gif") as f:
        anim.save(f.name, writer=animation.PillowWriter(fps=12))
        data = base64.b64encode(open(f.name, "rb").read()).decode()
    plt.close(fig)
    return HTML(f'<img src="data:image/gif;base64,{data}">')
'''

COMPARE_HELPER = '''
import json
import platform


def parity(result, names_of_row):
    """For each row: the success here and in the repository for the same episode seeds, and equal outcomes."""
    rows = []
    for row, r in result["rows"].items():
        names = names_of_row(row)
        here = "".join(result["policies"][n]["outcomes"] for n in names)
        stored = "".join(EXPECTED["outcomes"][n][: result["episodes_per_policy"]] for n in names)
        lo, hi = op.wilson(stored.count("1"), len(stored))
        rows.append({"row": row, "here": here.count("1") / len(here), "stored": stored.count("1") / len(stored),
                     "same_outcome": sum(a == b for a, b in zip(here, stored)), "episodes": len(stored),
                     "inside_stored_interval": bool(lo <= here.count("1") / len(here) <= hi)})
    return rows
'''

OGBENCH_PARITY = '''
rows = parity(result, lambda row: [p["name"] for p in op.select(folder, [row])])
print(f"{'row':28s} {'here':>7s} {'repository':>11s} {'same outcome':>16s}")
for r in rows:
    print(f"{r['row']:28s} {100 * r['here']:6.1f}% {100 * r['stored']:10.1f}% {r['same_outcome']:6d} of {r['episodes']:4d}")
same, total = sum(r["same_outcome"] for r in rows), sum(r["episodes"] for r in rows)
print(f"\\n{same} of {total} episodes end as in the repository. Versions here: {result['versions']}")
os.makedirs("results", exist_ok=True)
with open("results/@RESULT@", "w") as f:
    json.dump({"source": "local folder" if os.path.isdir(SOURCE) else SOURCE, "rows": rows,
               "episodes_per_policy": result["episodes_per_policy"], "seconds": round(seconds, 1),
               "processes": CORES, "machine": platform.processor() or platform.machine(),
               "versions": result["versions"], "passed": all(r["inside_stored_interval"] for r in rows)}, f, indent=1)
print("each rate inside the 95 % interval of the repository:", all(r["inside_stored_interval"] for r in rows))
'''


def ogbench_expected(lesson: str, names) -> dict:
    """A hidden cell with the stored outcome of each episode: one character for each episode, 1 = success."""
    ev = load_json(f"{RL}/{lesson}/results/hub_evaluation.json")["evaluation"]["policies"]
    lines = ["# The evaluation of the repository: one character for each episode, 1 = success.", "EXPECTED = {",
             '    "outcomes": {']
    lines += [f"        {json.dumps(k)}: {json.dumps(v['outcomes'])}," for k, v in ev.items() if names(k)]
    lines += ["    },", "}"]
    return hidden("\n".join(lines))


def success_seeds(lesson: str, name: str, count: int = 10) -> list[int]:
    """The episode seeds of the first stored successes of one policy: 100000 + 1000 k + i (ogbench_policy.py)."""
    ev = load_json(f"{RL}/{lesson}/results/hub_evaluation.json")["evaluation"]
    outcomes, k = ev["policies"][name]["outcomes"], int(name.rsplit("_", 1)[1])
    return [ev["first_seed"] + ev["seeds_per_policy"] * k + i for i, o in enumerate(outcomes) if o == "1"][:count]


def fill(cells: list[dict], values: dict) -> list[dict]:
    for cell in cells:
        for key, value in values.items():
            cell["source"] = cell["source"].replace(key, str(value))
    return cells


def runtime_sentence(name: str) -> str:
    """One sentence with the measured run time of the notebook, from proof/hub_notebooks.json; empty without it."""
    path = HERE / "proof" / "hub_notebooks.json"
    if not path.is_file() or name not in json.loads(path.read_text(encoding="utf-8")):
        return ""
    run = json.loads(path.read_text(encoding="utf-8"))[name]
    if run.get("gpu"):
        where = (f"one {run['gpu']} held to float32 and 14.5 GiB of memory, as on a T4" if run.get("emulated_t4")
                 else f"one {run['gpu']}")
    else:
        where = f"{run['cores']} processor cores"
    downloads = "with" if run.get("source") == "hub" else "without"
    python = f", with {run['python']}" if run.get("python") else ""
    return (f" We ran it on {where}{python}: the complete run took "
            f"{max(1, round(run['seconds'] / 60))} minutes {downloads} the downloads.")


def parity_sentence(name: str) -> str:
    """The measured episode parity of a notebook run with other package versions, from proof/hub_notebooks.json."""
    path = HERE / "proof" / "hub_notebooks.json"
    run = json.loads(path.read_text(encoding="utf-8")).get(name) if path.is_file() else None
    if not run or "parity" not in run:
        return ""
    p = run["parity"]
    return (f" In our test with PyTorch {p['torch'].split('+')[0]} in place of {p['torch_repository']}, {p['same']:,} of "
            f"{p['episodes']:,} episodes ended as in the repository, and each rate stayed inside its interval.")


def llm_parity_sentence() -> str:
    """The measured outcome parity of the language model notebook, from proof/hub_notebooks.json."""
    path = HERE / "proof" / "hub_notebooks.json"
    run = json.loads(path.read_text(encoding="utf-8")).get("grid_agent_ppo_grpo_hub") if path.is_file() else None
    if not run:
        return ""
    same = {m: sum(r["same_outcome"] for r in run["rows"] if r["model"] == m) for m in ("ppo", "grpo")}
    total = {m: sum(r["episodes"] for r in run["rows"] if r["model"] == m) for m in ("ppo", "grpo")}
    dtype = run["rows"][0]["dtype"]
    return (f" In our test in {dtype} with PyTorch {run['torch'].split('+')[0]}, {same['ppo']} of {total['ppo']} "
            f"PPO episodes and {same['grpo']} of {total['grpo']} GRPO episodes ended as in the repository.")


def cpu_sentence(lesson: str) -> str:
    c = load_json(f"{RL}/{lesson}/results/hub_evaluation.json")["cpu_types"]
    return (f"{c['equal_episodes']:,} of {c['episodes']:,} stored episodes ended in the same way on "
            f"{len(c['types'])} different x86 processor types.")


# ======================================================================================== notebook 1: offline RL

OAC_REPO = "anatolicvs/ogbench-offline-actor-critic"
OAC_COMMIT = "ad7c97586eb7ae6daf35be0211b939b58db15cd9"


def oac_cells() -> list[dict]:
    return fill(oac_cell_list(), {"@SEED_CUBE@": success_seeds("offline_actor_critic", "cube-single/fql/seed_10"),
                                  "@SEED_ANT@": success_seeds("offline_actor_critic", "antsoccer/fql/seed_10")})


def oac_cell_list() -> list[dict]:
    final = load_json(f"{RL}/offline_actor_critic/results/summary.json")["final"]
    table = {f"{t2}/{a}": [final[f"{a}/{t}"]["success"], *final[f"{a}/{t}"]["ci95"]]
             for t, t2 in (("cube", "cube-single"), ("antsoccer", "antsoccer")) for a in ("fql", "sacbc", "iql")}
    return [
        md(f'''
# Offline RL on OGBench: Teach a Robot Arm from Old Recordings

Imagine that all you have is a large recording of a robot arm that played with a cube, without any goal.
You cannot run the robot again. Can you still turn those recordings into a policy that puts the cube on a target?
That question is offline reinforcement learning, and the hard part hides in one word: *offline*.
A critic network can only judge actions it has seen in the data, yet the policy always wants the action that the critic
likes best. Where the critic has seen nothing, it guesses, and the policy happily follows the guess.

In this notebook we walk through the whole pipeline once, end to end. We look at the recorded data, write a small
offline actor-critic in a few lines and train it live for a short while. Then we load fully trained policies of three
methods (SAC+BC, IQL and FQL) from the Hugging Face Hub, watch one of them work and measure all of them with an
interval. At the end we compare our measurement with the numbers that the repository reports.

The weights live in [`{OAC_REPO}`](https://huggingface.co/{OAC_REPO}), and the training code lives in the lesson
`reinforcement_learning/offline_actor_critic` of [intelligentmachinevision](https://github.com/anatolicvs/intelligentmachinevision).
A CPU is enough for everything here.{runtime_sentence("offline_rl_ogbench_hub")}
'''),
        md('''
## Setup

The first cell installs the simulator: OGBench brings MuJoCo and the tasks, and `safetensors` reads the weight files.
It skips labmaze, a maze generator that dm-control lists but that these tasks never use and that has no ready build
for the Python version of Kaggle.
The second cell downloads the model repository from the Hub. Besides the weights it holds `ogbench_policy.py`, a small
loader that we import, and it checks the SHA-256 of every weight file.
'''),
        code(INSTALL.strip("\n") + "\n\n" + OGBENCH_PACKAGES.strip("\n"), QUIET),
        code(FETCH_OGBENCH.replace("@REPO@", OAC_REPO).replace("@COMMIT@", OAC_COMMIT)),
        md('''
## 1. A look at the data

The task is `cube-single`: a UR5e arm with a gripper stands at a table with one cube. In task 1, the cube starts at one
side and has to end at the other side. The dataset holds 1,000 episodes of *play*: a scripted policy picked up the
cube and put it down at random places, with no task in mind. OGBench labels each step with a reward of -1, or 0 when the cube sits at the goal of task 1.
The next cell downloads the dataset (about 280 MB, once) and prints its parts.
'''),
        code('''
import numpy as np
import ogbench

DATA_DIR = os.environ.get("OGBENCH_DATA_DIR", "~/.ogbench/data")
env, data, _ = ogbench.make_env_and_datasets("cube-single-play-singletask-task1-v0", dataset_dir=DATA_DIR, add_info=True)
for key in ("observations", "actions", "rewards", "masks", "qpos"):
    print(f"{key:13s} {str(data[key].shape):14s} {data[key].dtype}")
print(f"\\nsteps at the goal: {np.mean(data['rewards'] == 0):.2%} of all steps")
'''),
        md('''
Each observation has 28 numbers (joint angles, gripper state, the pose of the cube), and each action has 5 (a move of
the hand, a turn and the gripper). Only a small share of the steps has the cube at the goal.
To see what "play" means, the next plot draws where the cube travelled in 30 episodes, seen from above.
'''),
        code('''
import matplotlib.pyplot as plt

env.reset(seed=0)
task = env.unwrapped.cur_task_info
ends = np.flatnonzero(data["terminals"])[:30]
starts = np.r_[0, ends[:-1] + 1]
fig, ax = plt.subplots(figsize=(7, 4.5))
for s, e in zip(starts, ends):
    cube = data["qpos"][s:e + 1, 14:16]  # x and y of the cube
    ax.plot(cube[:, 0], cube[:, 1], lw=0.8, alpha=0.7)
ax.scatter(*task["init_xyzs"][0][:2], color="0.2", s=110, edgecolor="white", zorder=5, label="start of task 1")
ax.scatter(*task["goal_xyzs"][0][:2], color="#bd601c", marker="*", s=360, edgecolor="white", zorder=5,
           label="goal of task 1")
ax.set(xlabel="x (m)", ylabel="y (m)", title="Paths of the cube in 30 recorded episodes")
ax.set_aspect("equal")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
plt.show()
'''),
        md('''
The paths cover the whole table, yet nobody recorded them with the goal of task 1 in mind. So copying the
recorded actions would not solve the task. The policy has to *stitch* together pieces of many episodes, and only a critic
that predicts the future reward can tell which pieces lead to the goal.
'''),
        md(r'''
## 2. The core idea in one dimension

Before we train on the robot, here is the trap of offline RL in a picture you can take in at once. One state, one
action $a$ from -1 to 1, and a true reward $r(a) = 1 - 4\,(a - 0.3)^2$ whose best action is 0.3. The dataset only holds
actions between -0.5 and 0.2. A small network learns $Q(a)$ from the data, and the policy then minimizes

$$L(a) = -Q(a) + \alpha \, \frac{1}{n}\sum_i (a - a_i)^2 .$$

The first term follows the critic; the second pulls the action back toward the data. Watch what the weight $\alpha$ does.
'''),
        code('''
import torch

rng = np.random.default_rng(0)
true_reward = lambda a: 1 - 4 * (a - 0.3) ** 2
data_a = rng.uniform(-0.5, 0.2, 400)
data_r = true_reward(data_a) + rng.normal(0, 0.1, 400)

torch.manual_seed(0)
critic = torch.nn.Sequential(torch.nn.Linear(1, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(),
                             torch.nn.Linear(64, 1))
adam = torch.optim.Adam(critic.parameters(), lr=3e-3)
x, y = (torch.tensor(v, dtype=torch.float32)[:, None] for v in (data_a, data_r))
for _ in range(1500):
    loss = ((critic(x) - y) ** 2).mean()
    adam.zero_grad()
    loss.backward()
    adam.step()

grid = np.linspace(-1, 1, 2001)
with torch.no_grad():
    q = critic(torch.tensor(grid, dtype=torch.float32)[:, None])[:, 0].numpy()
distance = ((grid[:, None] - data_a[None]) ** 2).mean(axis=1)
ALPHAS = [0, 1, 3, 10, 30, 1000]
chosen = [int(np.argmin(-q + alpha * distance)) for alpha in ALPHAS]

fig, ax = plt.subplots(figsize=(8, 3.8))
ax.axvspan(-0.5, 0.2, color="0.92", label="actions in the dataset")
ax.plot(grid, true_reward(grid), color="0.45", ls="--", label="true reward")
ax.plot(grid, q, color="#246bce", label="Q of the critic")
ax.scatter(grid[chosen], q[chosen], color="#bd601c", zorder=3)
for alpha, i in zip(ALPHAS, chosen):
    ax.annotate(f"{alpha}", (grid[i], q[i]), xytext=(0, 8), textcoords="offset points", ha="center", color="#bd601c")
ax.set(xlabel="action", ylabel="reward", ylim=(-3, 4), title="The action that each weight alpha picks (orange)")
ax.legend(loc="lower right", frameon=False)
plt.show()
for alpha, i in zip(ALPHAS, chosen):
    print(f"alpha {alpha:5d}: action {grid[i]:5.2f}, true reward {true_reward(grid[i]):5.2f}")
'''),
        md('''
With $\\alpha = 0$ the policy runs to the edge of the plot, where the critic only extrapolates, and the true reward
there is poor. With a huge $\\alpha$ it copies the average of the data. In between, the policy finds a good action
just beyond the data, where the critic is still roughly right. The three methods of this notebook are three answers to the same question:
SAC+BC adds the squared distance to the data action, IQL only imitates data actions and weights the better ones
more, and FQL first learns the data with a flow model and keeps a fast one-step policy close to it.
'''),
        md('''
## 3. The model in a few lines

Now the real thing, on the robot data. The next cell is a compact offline actor-critic in the spirit of SAC+BC.
Two critics learn the return with the Bellman equation, and the actor maximizes the critics while a weight of 300
(the value that the lesson selected for SAC+BC on this task) keeps its actions near the recorded ones.
The networks are small multilayer perceptrons, the same family as in the lesson.
'''),
        code('''
import copy
import time

import torch.nn as nn

torch.manual_seed(0)
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
O, A, R, O2, M = (torch.as_tensor(data[k]) for k in ("observations", "actions", "rewards", "next_observations", "masks"))


def mlp(n_in, n_out, width=256, depth=3):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.LayerNorm(width), nn.Tanh()]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, n_out))


actor = mlp(O.shape[1], A.shape[1])
critics = nn.ModuleList([mlp(O.shape[1] + A.shape[1], 1) for _ in range(2)])
targets = copy.deepcopy(critics)
actor_opt, critic_opt = (torch.optim.Adam(n.parameters(), lr=3e-4) for n in (actor, critics))
ALPHA, GAMMA, TAU = 300.0, 0.99, 0.005


def q_values(nets, obs, act):
    return torch.stack([n(torch.cat([obs, act], -1)).squeeze(-1) for n in nets])


def update(batch):
    o, a, r, o2, m = (x[batch] for x in (O, A, R, O2, M))
    with torch.no_grad():  # Bellman target: reward now, plus the discounted value of the next state
        target = r + GAMMA * m * q_values(targets, o2, torch.tanh(actor(o2))).mean(0)
    critic_loss = ((q_values(critics, o, a) - target) ** 2).mean()
    critic_opt.zero_grad()
    critic_loss.backward()
    critic_opt.step()
    pi = torch.tanh(actor(o))  # the actor: high Q, but close to the data action
    actor_loss = -q_values(critics, o, pi).mean() + ALPHA * ((pi - a) ** 2).mean()
    actor_opt.zero_grad()
    actor_loss.backward()
    actor_opt.step()
    with torch.no_grad():
        for p, tp in zip(critics.parameters(), targets.parameters()):
            tp.lerp_(p, TAU)  # slow copy of the critics for stable targets
    return critic_loss.item(), actor_loss.item()
'''),
        md('''
## 4. A small live training run

We train for 3,000 updates with batches of 256 transitions. That is 0.3 % of the 1,000,000 updates of the published
policies, so do not expect a skilled robot. The point is to see the machinery move: the critic loss should settle, and
the actor term should drop as the actor finds actions that the critics rate higher.
'''),
        code('''
STEPS = int(os.environ.get("RL_HUB_LIVE_STEPS", 3000))
gen = torch.Generator().manual_seed(0)
history, t0 = [], time.time()
for step in range(STEPS):
    history.append(update(torch.randint(0, len(O), (256,), generator=gen)))
history = np.array(history)
print(f"{STEPS} updates in {time.time() - t0:.0f} s")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
for ax, k, name in zip(axes, (0, 1), ("critic loss", "actor loss")):
    ax.plot(np.convolve(history[:, k], np.ones(50) / 50, mode="valid"), color="#246bce")
    ax.set(title=name, xlabel="update")
plt.tight_layout()
plt.show()
'''),
        md('''
Let us put the young policy on the robot. The next cell plays 10 episodes of task 1, each with its own start seed.
'''),
        code('''
class LivePolicy:
    """The same interface as the released policies: reset(seed), then act(observation)."""

    def reset(self, seed=None):
        pass

    @torch.no_grad()
    def act(self, observation):
        return torch.tanh(actor(torch.as_tensor(observation, dtype=torch.float32)[None]))[0].numpy()


live = [op.play(LivePolicy(), env, seed) for seed in range(10)]
print("live policy, successes in 10 episodes:", sum(e["success"] for e in live))
'''),
        md('''
After this short training the arm finishes the task in few of the 10 episodes, if any; that is expected. The published policies
are the same idea grown up: 1,000,000 updates, six training seeds for each method, and the weight $\\alpha$ chosen on
two other seeds. Let us load them.
'''),
        md('''
## 5. The trained policies from the Hub

The model repository that we downloaded at the start holds 36 small weight files: 3 methods x 2 tasks x 6 training
seeds. Each file contains only the network that acts, without critics or optimizer state. The next cell lists them
with the success that each one reached at the end of its own training.
'''),
        code('''
rows = {}
for p in manifest["policies"]:
    rows.setdefault(p["row"], []).append(100 * p["success_in_training"])
for row, rates in rows.items():
    print(f"{row:22s} seeds 10 to 15, success at the end of training (%): {', '.join(f'{r:.0f}' for r in rates)}")
'''),
        hidden(ANIMATE),
        md('''
## 6. Watch a policy act

Numbers come later; first we watch. The next cell plays one episode with the FQL policy of training seed 10 and draws
it from above: the grey line is the hand of the robot, the blue line the cube, and the orange star the goal.
The second animation shows the harder task, `antsoccer`, where a four-legged robot must dribble a ball to a goal.
For each task the cell replays the evaluation seeds on which the policy succeeded in the repository's evaluation and
shows the first one that succeeds here too; section 7 counts all episodes, the failures too.
'''),
        code('''
track, goal, success, seed = record("cube-single/fql/seed_10", seeds=@SEED_CUBE@)
print(f"cube-single, FQL, episode seed {seed}: {len(track)} steps, success {success}")
animate(track, goal, "FQL moves the cube", ("hand", "cube"))
'''),
        code('''
track, goal, success, seed = record("antsoccer/fql/seed_10", seeds=@SEED_ANT@)
print(f"antsoccer, FQL, episode seed {seed}: {len(track)} steps, success {success}")
animate(track, goal, "FQL dribbles the ball", ("robot", "ball"))
'''),
        md('''
In the cube episode the hand first travels to the cube; from the moment of the grasp the grey and the blue line move
together toward the star. In `antsoccer` the robot has to reach the ball before it can push it, which takes many
more steps and fails more often. The seed fixes everything, so each run of the cell shows the same episode.
'''),
        md('''
## 7. Measure every policy, with an interval

One episode is an anecdote. The next cell plays 20 episodes with each of the 36 policies, spread over all processor
cores. Each episode has a fixed seed for its start state and for the noise of the policy, so the run is repeatable.
The interval is a 95 % bootstrap over the six training seeds: the seeds are the real unit of repetition here, because
the episodes of one seed share one set of weights.
'''),
        code('''
EPISODES = int(os.environ.get("RL_HUB_EPISODES", 20))  # at most 50: the repository stored 50 for each policy
CORES = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
t0 = time.time()
result = op.evaluate(folder, None, episodes=EPISODES, workers=CORES)
seconds = time.time() - t0
print(f"{sum(r['episodes'] for r in result['rows'].values())} episodes in {seconds:.0f} s with {CORES} processes\\n")
for row, r in result["rows"].items():
    lo, hi = r["ci95_seeds"]
    print(f"{row:22s} {100 * r['success']:5.1f} %   95 % interval [{100 * lo:5.1f}, {100 * hi:5.1f}]")
'''),
        md('''
## 8. Compare with the repository

The lesson reports the success at the end of training (50 episodes per seed, other start states) with its own
interval. The next plot puts both side by side: filled dots are this run, open squares the lesson table.
'''),
        code('''
LESSON = @TABLE@  # success and 95 % interval of the lesson table, from the repository

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
names = {"fql": "FQL", "iql": "IQL", "sacbc": "SAC+BC"}
for ax, task in zip(axes, ("cube-single", "antsoccer")):
    for x, method in enumerate(("fql", "iql", "sacbc")):
        row = f"{task}/{method}"
        r, (m, lo, hi) = result["rows"][row], LESSON[row]
        mean, (a, b) = 100 * r["success"], (100 * v for v in r["ci95_seeds"])
        ax.errorbar(x - 0.1, mean, yerr=[[mean - a], [b - mean]], fmt="o", ms=8, capsize=5, color="#246bce")
        ax.errorbar(x + 0.1, 100 * m, yerr=[[100 * (m - lo)], [100 * (hi - m)]], fmt="s", mfc="white", capsize=5,
                    color="#bd601c")
    ax.set(title=task, xticks=range(3), xticklabels=[names[m] for m in ("fql", "iql", "sacbc")], ylim=(-3, 103))
axes[0].set_ylabel("success rate (%)")
fig.suptitle("This run (blue dots) against the lesson table (orange squares), 95 % intervals")
plt.tight_layout()
plt.show()
'''.replace("@TABLE@", json.dumps(table))),
        md('''
On `cube-single` all three methods solve the task most of the time, and their intervals overlap: this task does not
rank them. On `antsoccer` the picture changes. In the repository's evaluation, FQL succeeds about twice as often as
IQL and three times as often as SAC+BC, and its interval lies above theirs. A likely reason is the policy class: the
flow model of FQL can represent several distinct ways of acting in the data, while the Gaussian policies of SAC+BC and
IQL have to average them.

Two lessons carry over to any offline RL work. First, the spread between training seeds is large on the harder task,
so a single seed is never a result. Second, staying close to the data is not a detail of these methods; it is the
method. Try `ALPHAS` in section 2 with other values, or set `RL_HUB_EPISODES=50` before the run for the full count.
'''),
        md(f'''
## Appendix: episode-by-episode parity

The repository stored the outcome of every episode of its own evaluation. Because the seeds are fixed, this run
should repeat them. {cpu_sentence("offline_actor_critic")} Another version of PyTorch, NumPy or MuJoCo can still
change the last bit of an action, and then single episodes can end differently.{parity_sentence("offline_rl_ogbench_hub")}
The cell also writes `results/ogbench_offline_actor_critic.json`.
'''),
        hidden(COMPARE_HELPER),
        ogbench_expected("offline_actor_critic", lambda k: True),
        code(OGBENCH_PARITY.replace("@RESULT@", "ogbench_offline_actor_critic.json")),
        md('''
## Licenses

The notebook code and the weights have the Apache-2.0 license. The training code starts from the
Berkeley CS 185/285 starter code (MIT). OGBench (Park et al. 2024, arXiv 2410.20092) has the MIT license.
Methods: SAC+BC (arXiv 2106.06860), IQL (arXiv 2110.06169), FQL (arXiv 2502.02538).
'''),
    ]


# ======================================================================================== notebook 2: offline to online

O2O_REPO = "anatolicvs/ogbench-offline-to-online"
O2O_COMMIT = "041f2d838daeba65d0f3c1ef45492f62ff9be8ce"
O2O_SHOWN = ("qcfql", "fql-offline-data", "fql-wsrl")


def o2o_cells() -> list[dict]:
    return fill(o2o_cell_list(), {"@SEED_CUBE@": success_seeds("offline_to_online", "cube-double/qcfql/seed_2"),
                                  "@SEED_ANT@": success_seeds("offline_to_online", "antsoccer/qcfql/seed_2")})


def o2o_cell_list() -> list[dict]:
    res = load_json(f"{RL}/offline_to_online/results/results.json")["s3_compare"]
    rows = hub_rows()
    table = {row: [res[n.split("_", 1)[0]][n.split("_", 1)[1]]["final_mean"],
                   res[n.split("_", 1)[0]][n.split("_", 1)[1]]["final_ci95"]] for row, n in rows.items()}
    shown = lambda name: name.split("/")[1] in O2O_SHOWN
    return [
        md(f'''
# Offline to Online RL: Keep What You Learned When You Start to Practice

A policy that learned from recordings is a good start, but practice makes it better: let it act in the simulator and
keep learning from its own experience. The surprise is what happens at the switch. The critic suddenly sees the
policy's own actions instead of the recorded ones, its estimates shift, and many methods *lose* a large part of their
success in the first steps of practice before they recover, if they recover at all. The lesson calls this the
unlearning dip.

This notebook tells that story end to end with real results: we look at the recorded data and at the training curves
of 112 runs, try the key idea of our own method in a tiny live experiment, load the trained policies from the Hugging
Face Hub, watch them act, measure them with intervals and compare with the repository.

The weights live in [`{O2O_REPO}`](https://huggingface.co/{O2O_REPO}); the training code lives in the lesson
`reinforcement_learning/offline_to_online` of [intelligentmachinevision](https://github.com/anatolicvs/intelligentmachinevision).
A CPU is enough.{runtime_sentence("offline_to_online_ogbench_hub")}
'''),
        md("## Setup\n\nThe first cell installs the simulator and the file tools. It skips labmaze, a maze generator that\n"
           "dm-control lists but that these tasks never use."),
        code(INSTALL.strip("\n") + "\n\n" + OGBENCH_PACKAGES.strip("\n"), QUIET),
        md('''
## 1. A look at the data

The task `cube-double` has two cubes on the table. In task 1 one cube stays where it is and the other has to move to
the opposite side. The dataset holds 1,000 episodes of undirected play with both cubes, 1,000,000 steps in total.
The next cell downloads it (about 330 MB, once) and draws where the moving cube travelled in 30 episodes.
'''),
        code('''
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import ogbench

warnings.filterwarnings("ignore", message=".*precision lowered.*")  # a harmless note of Gymnasium on each new task
os.environ.setdefault("MUJOCO_GL", "disable")  # we draw our own pictures, so MuJoCo needs no graphics library
DATA_DIR = os.environ.get("OGBENCH_DATA_DIR", "~/.ogbench/data")
env, data, _ = ogbench.make_env_and_datasets("cube-double-play-singletask-task1-v0", dataset_dir=DATA_DIR, add_info=True)
env.reset(seed=0)
task = env.unwrapped.cur_task_info
print(f"{len(data['observations']):,} steps, observation {data['observations'].shape[1]} numbers, "
      f"action {data['actions'].shape[1]} numbers; steps at the goal: {np.mean(data['rewards'] == 0):.2%}")

ends = np.flatnonzero(data["terminals"])[:30]
starts = np.r_[0, ends[:-1] + 1]
fig, ax = plt.subplots(figsize=(7, 4.5))
for s, e in zip(starts, ends):
    ax.plot(data["qpos"][s:e + 1, 21], data["qpos"][s:e + 1, 22], lw=0.8, alpha=0.7)  # x, y of the second cube
ax.scatter(*task["init_xyzs"][1][:2], color="0.2", s=110, edgecolor="white", zorder=5, label="start of the moving cube")
ax.scatter(*task["goal_xyzs"][1][:2], color="#bd601c", marker="*", s=360, edgecolor="white", zorder=5, label="its goal")
ax.set(xlabel="x (m)", ylabel="y (m)", title="Paths of the second cube in 30 recorded episodes")
ax.set_aspect("equal")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
plt.show()
'''),
        md('''
As in any play dataset, the cube wanders everywhere, and the steps that count as success are rare. Offline training
alone gets a method part of the way. The online phase then lets the policy practice exactly the task it is rewarded for.
'''),
        md('''
## 2. The unlearning dip, in the real training curves

Every published policy keeps its own training record: the success rate every 50,000 offline updates and every 10,000
online steps. The next cell fetches the model repository (it holds the weights, these records and the loader) and
plots the mean curve of each method over its 8 training seeds on `cube-double`. The dashed line marks the switch.
'''),
        code(FETCH_OGBENCH.replace("@REPO@", O2O_REPO).replace("@COMMIT@", O2O_COMMIT)),
        code('''
import json

colors = {"qcfql": "#246bce", "fql-offline-data": "#168874", "fql-wsrl": "#8a5cc2", "sacbc": "#bd601c",
          "ifql": "0.55", "dsrl": "0.75", "qsm": "0.35"}
fig, ax = plt.subplots(figsize=(9, 4))
for method, color in colors.items():
    curves = []
    for p in op.select(folder, [f"cube-double/{method}"]):
        config = json.load(open(folder / "policies" / p["name"] / "config.json"))
        curves.append(np.array(config["training"]["success_curve"], dtype=float))
    steps, mean = curves[0][:, 0], np.mean([c[:, 1] for c in curves], axis=0)
    ax.plot(steps / 1000, 100 * mean, color=color, lw=2.2 if method == "qcfql" else 1.3, label=method)
ax.axvline(500, color="0.3", ls="--", lw=1)
ax.text(505, 3, "offline -> online", fontsize=9)
ax.set(xlabel="training step (thousands)", ylabel="success rate (%)", ylim=(-2, 102),
       title="cube-double: mean of 8 training seeds per method")
ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper left")
plt.show()
'''),
        md('''
Look right after the dashed line. Several methods drop sharply in the first online evaluations, and some never return
to their offline level. Two methods behave differently: FQL that keeps offline data in every online batch, and QCFQL,
the own method of the lesson. QCFQL even improves through the switch and ends close to 100 %.
QCFQL combines three ideas: it plans chunks of 5 actions, it samples 16 candidate chunks and lets the critics pick
the best one, and it keeps offline data in each online batch so the critic never forgets what the recordings taught it.
'''),
        md(r'''
## 3. Why chunks help, in a tiny live experiment

The reward of `cube-double` arrives only at the end of a long sequence of moves, and a critic has to carry that
information back to the first move, one Bellman backup at a time. A chunk of $h$ actions lets one backup jump $h$ steps:

$$Q(s_t, a_t \ldots a_{t+h-1}) \leftarrow \sum_{k=0}^{h-1} r_{t+k} + V(s_{t+h}).$$

The next cell trains a value function on a corridor of 40 cells, where each step costs 1 and the goal is at the end,
and counts how many sweeps it needs until the first cell knows its true value.
'''),
        code('''
CELLS = 40
true_value = -np.arange(CELLS, -1, -1.0)  # the last cell is the goal


def sweeps_until_correct(h):
    v, after5 = np.zeros(CELLS + 1), None
    for sweep in range(1, 1000):
        ahead = np.minimum(np.arange(CELLS) + h, CELLS)
        v[:-1] = -(ahead - np.arange(CELLS)) + v[ahead]  # one backup of every cell, from the old values
        if sweep == 5:
            after5 = v.copy()
        if v[0] == true_value[0]:
            return sweep, (after5 if after5 is not None else v)


fig, ax = plt.subplots(figsize=(8, 3.4))
ax.plot(true_value, color="0.45", ls="--", label="true value")
for h, color in ((1, "#bd601c"), (5, "#246bce"), (10, "#168874")):
    sweeps, after5 = sweeps_until_correct(h)
    print(f"chunk of {h:2d} actions: the first cell is correct after {sweeps:2d} sweeps")
    ax.plot(after5, color=color, label=f"h = {h}, after 5 sweeps")
ax.set(xlabel="cell", ylabel="value", title="Each sweep carries the reward h cells back")
ax.legend(frameon=False)
plt.show()
'''),
        md('''
A chunk of 5 actions needs a fifth of the sweeps. The price is that the robot plays 5 actions without looking again,
so the chunk must be good, which is where the 16 candidates and the critic come in. The lesson tested each part:
without chunks, QCFQL ends at 1 % on `antsoccer` instead of 60 %, and without offline data in the online batches it
ends there at 0 % for each of 8 seeds. Here is how the policy picks a chunk, in the words of the loader:
'''),
        code('''
import inspect

source = inspect.getsource(op.Policy.act)
print(source[source.index("else:  # qcfql"):])
'''),
        md('''
## 4. Watch the trained policies act

Now the trained QCFQL policies of training seed 2. Grey is the robot, blue the object that has to move and the orange
star the goal. As before, the cell replays evaluation seeds on which the policy succeeded in the repository and shows the
first one that succeeds here too.
'''),
        hidden(ANIMATE),
        code('''
track, goal, success, seed = record("cube-double/qcfql/seed_2", seeds=@SEED_CUBE@)
print(f"cube-double, QCFQL, episode seed {seed}: {len(track)} steps, success {success}")
animate(track, goal, "QCFQL moves the second cube", ("hand", "cube"))
'''),
        code('''
track, goal, success, seed = record("antsoccer/qcfql/seed_2", seeds=@SEED_ANT@)
print(f"antsoccer, QCFQL, episode seed {seed}: {len(track)} steps, success {success}")
animate(track, goal, "QCFQL dribbles the ball", ("robot", "ball"))
'''),
        md('''
In the cube episode the hand has to pick the right one of the two cubes and carry it to the star. On `antsoccer` the
robot first walks to the ball and then pushes it toward the goal. The policy plans 5 actions at a time and plays each
chunk without looking again.
'''),
        md('''
## 5. Measure the three strongest methods

The full table has 14 rows. To keep the run short, the default plays 8 episodes with each of the 8 training
seeds of the three strongest methods: 48 policies and 384 episodes. The interval is a 95 % bootstrap over the training
seeds. Set `RL_HUB_EPISODES` and `ROWS = None` for more.
'''),
        code('''
import time

EPISODES = int(os.environ.get("RL_HUB_EPISODES", 8))  # at most 50: the repository stored 50 for each policy
ROWS = [f"{task}/{method}" for task in ("cube-double", "antsoccer") for method in @SHOWN@]
CORES = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
t0 = time.time()
result = op.evaluate(folder, ROWS, episodes=EPISODES, workers=CORES)
seconds = time.time() - t0
print(f"{sum(r['episodes'] for r in result['rows'].values())} episodes in {seconds:.0f} s with {CORES} processes\\n")
for row, r in result["rows"].items():
    lo, hi = r["ci95_seeds"]
    print(f"{row:28s} {100 * r['success']:5.1f} %   95 % interval [{100 * lo:5.1f}, {100 * hi:5.1f}]")
'''.replace("@SHOWN@", json.dumps(list(O2O_SHOWN)))),
        md('''
## 6. Compare with the repository

The lesson table reports the success at the end of training (100 episodes per seed, other start states) as a mean
with the half width of its 95 % interval. Blue dots are this run, orange squares the lesson.
'''),
        code('''
LESSON = @TABLE@  # mean and half width of the 95 % interval of the lesson table (Part III)

order = list(result["rows"])
fig, ax = plt.subplots(figsize=(8, 0.5 * len(order) + 1.2))
for y, row in enumerate(order):
    r, (m, half) = result["rows"][row], LESSON[row]
    mean, (a, b) = 100 * r["success"], (100 * v for v in r["ci95_seeds"])
    ax.errorbar(mean, y - 0.12, xerr=[[mean - a], [b - mean]], fmt="o", capsize=4, color="#246bce")
    ax.errorbar(100 * m, y + 0.12, xerr=100 * half, fmt="s", mfc="white", capsize=4, color="#bd601c")
ax.set(yticks=range(len(order)), yticklabels=order, xlim=(-3, 103), xlabel="success rate (%)",
       title="This run (blue) against the lesson table (orange), 95 % intervals")
ax.invert_yaxis()
plt.tight_layout()
plt.show()
'''.replace("@TABLE@", json.dumps(table))),
        md('''
With only 8 episodes per policy the blue intervals are wide. In our test runs each of them overlapped the orange
interval of the lesson. The story
of the training curves holds in the final policies: QCFQL solves `cube-double` almost always, it shares the lead on
`antsoccer` with FQL with offline data, and WSRL, which drops the offline data and warms up instead, stays behind.

If you take one thing away, let it be this: when a policy moves from recordings to practice, keep the recordings in
the loop. Try adding `"antsoccer/ifql"` to `ROWS` to see a method that loses almost everything in the online phase.
'''),
        md(f'''
## Appendix: episode-by-episode parity

The repository stored the outcome of every episode of its own evaluation, with the same seeds. {cpu_sentence("offline_to_online")}
Another version of PyTorch, NumPy or MuJoCo can change the last bit of an action. On the long `antsoccer` episodes such
a difference grows, so many single episodes can end differently while the rates stay close.{parity_sentence("offline_to_online_ogbench_hub")}
The cell writes `results/ogbench_offline_to_online.json`.
'''),
        hidden(COMPARE_HELPER),
        ogbench_expected("offline_to_online", lambda k: k.split("/")[1] in O2O_SHOWN),
        code(OGBENCH_PARITY.replace("@RESULT@", "ogbench_offline_to_online.json")),
        md('''
## Licenses

The notebook code and the weights have the Apache-2.0 license. The training code starts from the
Berkeley CS 185/285 starter code (MIT). OGBench (arXiv 2410.20092) has the MIT license. Methods: FQL (arXiv 2502.02538),
action chunking (arXiv 2507.07969), offline data in online batches (arXiv 2302.02948), WSRL (arXiv 2412.07762).
'''),
    ]


def hub_rows() -> dict:
    """ROWS of offline_to_online/hub.py, read from its source: an import needs PyTorch."""
    import ast

    tree = ast.parse((REPO / RL / "offline_to_online" / "hub.py").read_text(encoding="utf-8"))
    return next(ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "ROWS")


# ======================================================================================== notebook 3: LLM agent

LLM_REPO = "anatolicvs/qwen2.5-0.5b-grid-agent-rl"
LLM_COMMIT = "47b5d14c6ade7936e33a431da8b791eac8708d94"
BASE_MODEL, BASE_REVISION = "Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"

LLM_FETCH = '''
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

SOURCE = os.environ.get("RL_HUB_SOURCE", "@REPO@")
if Path(SOURCE).is_dir():
    folder = Path(SOURCE)
else:
    from huggingface_hub import snapshot_download
    folder = Path(snapshot_download(SOURCE, revision="@COMMIT@"))
sys.path.insert(0, str(folder))  # the repository carries the task and the loader
sys.dont_write_bytecode = True  # leave the model folder as it is
import grid_agent
from grid_task import GridEpisode, MOVES, sample_instances, system_prompt

BASE = os.environ.get("RL_HUB_BASE_MODEL", "")
if not BASE:
    from huggingface_hub import snapshot_download
    BASE = snapshot_download("@BASE@", revision="@REVISION@")
print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
'''

# A hidden helper: one model on the GPU at a time, and the evaluation of grid_agent.py in chunks of tasks.
LLM_GPU = '''
from contextlib import contextmanager


@contextmanager
def on_gpu(name):
    """One model on the GPU for the time of the block. The others wait in main memory."""
    model, tok = models[name]
    model.to(DEVICE)
    try:
        yield model, tok
    finally:
        model.to("cpu")
        if DEVICE == "cuda":
            torch.cuda.empty_cache()


def evaluate(name, which, chunk=104):
    """grid_agent.evaluate in chunks of tasks: 520 long conversations at once need more memory than a T4 has."""
    t0, instances = time.time(), grid_agent.pairs(which)
    with on_gpu(name) as (model, tok):
        episodes = [ep for i in range(0, len(instances), chunk)
                    for ep in grid_agent.play(model, tok, instances[i:i + chunk])]
    k = sum(e.success for e in episodes)
    return {"pairs": which, "episodes": len(episodes), "successes": k, "success": k / len(episodes),
            "invalid": sum(e.invalid for e in episodes), "mean_turns": float(np.mean([e.turns for e in episodes])),
            "outcomes": "".join("01"[e.success] for e in episodes), "dtype": str(DTYPE).split(".")[-1],
            "device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", "seconds": round(time.time() - t0, 1)}
'''

LLM_ANIMATE = '''
import base64
import tempfile

import matplotlib.pyplot as plt
from IPython.display import HTML
from matplotlib import animation


def walk(model, tok, start, goal):
    """The cells that the robot visits and the words of the model, for one episode."""
    episode = grid_agent.play(model, tok, [(start, goal)])[0]
    replay, cells = GridEpisode(5, start, goal), [tuple(start)]
    for reply in episode.replies:
        replay.step(reply)
        cells.append(replay.pos)
    return cells, episode.replies, episode.success


def animate_walks(walks, start, goal):
    """One panel for each model; each frame adds one turn."""
    fig, axes = plt.subplots(1, len(walks), figsize=(3.3 * len(walks), 3.6))
    turns = max(len(w[0]) for w in walks.values())
    artists = []
    for ax, (name, (cells, replies, success)) in zip(axes, walks.items()):
        ax.set(xlim=(-0.5, 4.5), ylim=(4.5, -0.5), xticks=range(5), yticks=range(5), title=name)
        ax.grid(True, color="0.85")
        ax.scatter(goal[1], goal[0], marker="*", s=420, color="#bd601c", zorder=2)
        ax.scatter(start[1], start[0], s=120, color="0.75", zorder=1)
        line, = ax.plot([], [], color="#246bce", lw=2)
        dot, = ax.plot([], [], "o", color="#246bce", ms=14)
        word = ax.text(0.5, -0.12, "", transform=ax.transAxes, ha="center")
        artists.append((cells, replies, success, line, dot, word))

    def draw(k):
        out = []
        for cells, replies, success, line, dot, word in artists:
            i = min(k, len(cells) - 1)
            line.set_data([c[1] for c in cells[: i + 1]], [c[0] for c in cells[: i + 1]])
            dot.set_data([cells[i][1]], [cells[i][0]])
            text = f'says "{replies[i - 1]}"' if 0 < i <= len(replies) else ""
            if k >= len(cells) - 1:
                text = "goal reached" if success else "failed"
            word.set_text(text)
            out += [line, dot, word]
        return out

    anim = animation.FuncAnimation(fig, draw, frames=turns + 3, interval=700, blit=True)
    with tempfile.NamedTemporaryFile(suffix=".gif") as f:
        anim.save(f.name, writer=animation.PillowWriter(fps=1.5))
        data = base64.b64encode(open(f.name, "rb").read()).decode()
    plt.close(fig)
    return HTML(f'<img src="data:image/gif;base64,{data}">')
'''

LLM_TABULAR = '''
import matplotlib.pyplot as plt

SIZE, WORDS = 5, list(MOVES)
ALL_PAIRS = grid_agent.pairs("all")


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def run(table, start, goal, rng=None):
    """One episode of the tabular policy; rng=None plays greedily. Returns the episode and the (cell, move) pairs."""
    ep, visits = GridEpisode(SIZE, start, goal), []
    while not ep.done:
        key = (*ep.pos, *goal)
        k = int(np.argmax(table[key])) if rng is None else int(rng.choice(4, p=softmax(table[key])))
        visits.append((key, k))
        ep.step(WORDS[k])
    return ep, visits


def train(method, updates=60, starts=32, group=8, lr=2.0, seed=0):
    """GRPO: the baseline is the mean of the group. Critic: the baseline is a learned value of the cell."""
    rng = np.random.default_rng(seed)
    table, value, curve = np.zeros((SIZE,) * 4 + (4,)), np.zeros((SIZE,) * 4), []
    for update in range(updates + 1):
        curve.append(np.mean([run(table, s, g)[0].success for s, g in ALL_PAIRS]))  # greedy success on all pairs
        if update == updates:
            return curve
        grad = np.zeros_like(table)
        for start, goal in sample_instances(rng, starts, SIZE):
            episodes = [run(table, start, goal, rng) for _ in range(group)]
            rewards = np.array([ep.reward for ep, _ in episodes])
            for (ep, visits), r in zip(episodes, rewards):
                for key, k in visits:
                    if method == "GRPO":
                        advantage = (r - rewards.mean()) / (rewards.std() + 1e-6)
                    else:
                        advantage = r - value[key]
                        value[key] += 0.1 * (r - value[key])
                    g = -softmax(table[key])
                    g[k] += 1.0  # gradient of log pi(k) with respect to the logits
                    grad[key] += advantage * g
        table += lr * grad / (starts * group)
'''


def llm_cells() -> list[dict]:
    ev = load_json(f"{RL}/llm_agent_rl/results/hub_evaluation.json")
    summary = load_json(f"{RL}/llm_agent_rl/results/summary.json")["methods"]
    lesson = {m: [summary[m]["final"]["mean"], *summary[m]["final"]["ci95"]] for m in ("ppo", "grpo")}
    expected = {"sha256": {k: ev["policies"][k]["model_safetensors_sha256"] for k in ("ppo", "grpo")},
                "outcomes": {k: {w: ev["policies"][k]["evaluation"][w]["outcomes"] for w in ("fixed", "all")}
                             for k in ("ppo", "grpo")}}
    base_all = ev["base"]["all"]["success"]
    # The intro says "fewer than 1 task of 10": true for bfloat16 (repository, 7.3 %) and float32 (T4, 5.6 % in the proof).
    assert base_all < 0.1, base_all
    memory = {f"@MEM_{m.upper()}@": f"{summary[m]['throughput']['max_torch_mem_gib_per_run']:.1f}" for m in ("ppo", "grpo")}
    return fill(llm_cell_list(lesson, expected, base_all), memory)


def llm_cell_list(lesson, expected, base_all) -> list[dict]:
    return [
        md(f'''
# Teach a Small Language Model to Walk a Robot, with PPO and GRPO

Language models are turning into agents: they read what the world says, reply with an action, and read again.
Training them with reinforcement learning means rewarding whole conversations, not single words. In this notebook a
model with half a billion parameters, `{BASE_MODEL}`, walks a robot across a 5 by 5 grid, one word per turn.
The only feedback is a reward of 1 if the robot reaches the goal. Out of the box the model reaches the goal in fewer
than 1 task of 10. After 25,600 practice episodes it almost always arrives.

Two methods did that training, and comparing them is the heart of the lesson. PPO learns a *critic*, a second network
that predicts the outcome before each word. GRPO needs no critic: it plays 8 episodes from the same start and praises
the ones that did better than their group. We will look at the task the model sees, train both ideas live on a tiny
tabular agent, then load the two trained language models from the Hugging Face Hub, watch them walk, and measure them
on every possible task of the grid.

The weights live in [`{LLM_REPO}`](https://huggingface.co/{LLM_REPO}), the training code in the lesson
`reinforcement_learning/llm_agent_rl` of [intelligentmachinevision](https://github.com/anatolicvs/intelligentmachinevision).
Turn on a GPU accelerator for this notebook. On a GPU without bfloat16 units, such as the T4, the models run in float32.{runtime_sentence("grid_agent_ppo_grpo_hub")}
'''),
        md("## Setup\n\nThe first cell adds the packages that Kaggle may lack, the second fetches the models and the task code."),
        code(INSTALL.strip("\n") + "\n\n" + LLM_PACKAGES.strip("\n"), QUIET),
        code(LLM_FETCH.replace("@REPO@", LLM_REPO).replace("@COMMIT@", LLM_COMMIT)
             .replace("@BASE@", BASE_MODEL).replace("@REVISION@", BASE_REVISION)),
        md('''
## 1. What the model sees

There is no dataset in this task; the data is the conversation itself. The environment sends a system message with
the rules and then the state of the robot. The model has to answer with one word. The next cell prints the opening of
one episode and plays a few scripted replies, so you can see how the environment answers, including a bump into the
border.
'''),
        code('''
episode = GridEpisode(5, start=(0, 0), goal=(2, 3))
print("SYSTEM:", system_prompt(5), "\\n")
print("USER:  ", episode.first_observation())
for reply in ["up", "down", "right", "right"]:
    answer = episode.step(reply)
    print(f"MODEL:  {reply}\\nUSER:   {answer}")
'''),
        md('''
The step budget is the shortest path plus 2, so a few wrong turns cost the episode. A reply that is not one of the
four words ends the episode at once with reward 0.
'''),
        md(r'''
## 2. The two learning signals in a few lines

Both methods push up the probability of the words in good episodes and push down the others. They differ in how they
decide what "good" means, which is the advantage $A$ of each word.

GRPO compares an episode with its group of $G$ episodes from the same start: $A_i = (R_i - \mathrm{mean}(R)) / \mathrm{std}(R)$.
PPO asks its critic for the value $V$ before each word and uses GAE: $\delta_t = r_t + V_{t+1} - V_t$ and
$A_t = \delta_t + \lambda A_{t+1}$.
'''),
        code('''
def grpo_advantages(rewards):
    r = np.asarray(rewards, float)
    return (r - r.mean()) / (r.std() + 1e-6)


def gae(values, reward, lam=0.95):
    """Advantages of the words of one episode. The reward arrives with the last word."""
    v, a, out = [*values, 0.0], 0.0, []
    for t in reversed(range(len(values))):
        delta = (reward if t == len(values) - 1 else 0.0) + v[t + 1] - v[t]
        a = delta + lam * a
        out.append(a)
    return np.array(out[::-1])


print("GRPO, 2 of 8 episodes arrive:", grpo_advantages([1, 1, 0, 0, 0, 0, 0, 0]).round(2))
print("GRPO, 8 of 8 episodes arrive:", grpo_advantages([1] * 8).round(2), "<- no signal at all")
values = [0.5, 0.6, 0.2, 0.7]  # the critic expects less after the second word
print("GAE, the episode arrives:    ", gae(values, 1.0).round(2))
print("GAE, the episode fails:      ", gae(values, 0.0).round(2))
'''),
        md('''
Notice the second line: when every episode of a group succeeds, GRPO has nothing to learn from that group. The critic
of PPO can still say which word mattered, but only once its predictions are good.

## 3. A small live training run

Training the language model takes a large GPU, so here we train the same two ideas on a tiny agent: a table that
holds a preference for each word in each cell, for each goal. It plays the very same grid task with the same reward.
GRPO uses the group mean as its baseline; the critic variant learns a table of values. After each update we measure
the greedy success on all 520 tasks of the grid. This takes well under a minute.
'''),
        code(LLM_TABULAR),
        code('''
t0 = time.time()
curves = {method: train(method) for method in ("GRPO", "Critic")}
print(f"trained both in {time.time() - t0:.0f} s")
fig, ax = plt.subplots(figsize=(7, 3.4))
for (method, curve), color in zip(curves.items(), ("#246bce", "#bd601c")):
    ax.plot(100 * np.array(curve), color=color, lw=2, label=method)
ax.set(xlabel="update", ylabel="greedy success on all 520 tasks (%)", ylim=(-2, 102),
       title="Tabular agent on the grid task: GRPO against a learned critic")
ax.legend(frameon=False)
plt.show()
'''),
        md('''
Both learn the task from nothing but the final reward, and they end close together. GRPO gets no signal from a group
whose episodes all end alike; the critic variant first has to learn its values. Both mechanisms carry over to the
language model, where the "table" is a transformer that already knows the words but not the directions.

## 4. Load the trained language models

The model repository holds two folders, `ppo` and `grpo`, each a complete model in bfloat16 (about 1 GB). Both were
trained with seed 0, a choice fixed before the training. The next cell loads the base model and both trained models.
On a GPU without bfloat16 units, such as the T4, they run in float32. All three wait in main memory, and each one
moves to the GPU only for its turn. Together with the chunks of the evaluation below, this keeps the run inside the
memory of a T4.
'''),
        code('''
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float32
models = {}
for name, path in (("base", BASE), ("ppo", grid_agent.fetch(str(folder), "ppo")), ("grpo", grid_agent.fetch(str(folder), "grpo"))):
    models[name] = grid_agent.load(path, "cpu", DTYPE)
    print(f"{name:5s} {DTYPE}, runs on {DEVICE}")
'''),
        hidden(LLM_GPU),
        md('''
## 5. Watch them walk

All three models get the same task: start in the top left corner, reach the star. Each frame adds one turn, and the
word under each grid is the reply of that model.
'''),
        hidden(LLM_ANIMATE),
        code('''
start, goal = (0, 0), (3, 2)
walks = {}
for name in models:
    with on_gpu(name) as (model, tok):
        walks[name] = walk(model, tok, start, goal)
for name, (cells, replies, success) in walks.items():
    print(f"{name:5s} {' '.join(replies):40s} {'goal reached' if success else 'failed'}")
animate_walks(walks, start, goal)
'''),
        md('''
The base model knows the four words and follows the format, but it has no reliable sense of which word moves the
robot toward the goal. Count the moves of the trained models: a shortest path needs 5, and the budget allows 7.
Change `start` and `goal` and run the cell again; try a goal in another corner.

## 6. Measure them on every task

A task is a pair of start and goal cells at least 2 steps apart; the 5 by 5 grid has exactly 520 of them. The models
answer greedily, so playing all 520 gives the exact success rate of each model, with no sampling error. We also play
the 200 fixed tasks of the training log; for those we give a 95 % Wilson interval.
'''),
        code('''
from math import sqrt


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


t0 = time.time()
result = {name: {which: evaluate(name, which) for which in ("all", "fixed")} for name in models}
print(f"evaluated in {time.time() - t0:.0f} s" + (f", at most {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB "
      "of GPU memory" if DEVICE == "cuda" else "") + "\\n")
print(f"{'model':6s} {'all 520 tasks':>14s} {'200 fixed tasks':>16s} {'95 % interval':>16s} {'mean turns':>11s}")
for name, r in result.items():
    lo, hi = wilson(r["fixed"]["successes"], r["fixed"]["episodes"])
    print(f"{name:6s} {100 * r['all']['success']:13.1f}% {100 * r['fixed']['success']:15.1f}% "
          f"{f'[{100 * lo:.1f}, {100 * hi:.1f}]':>16s} {r['all']['mean_turns']:11.2f}")

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, name in zip(axes, result):
    wins, games = np.zeros((5, 5)), np.zeros((5, 5))
    for (start, goal), won in zip(grid_agent.pairs("all"), result[name]["all"]["outcomes"]):
        wins[goal] += won == "1"
        games[goal] += 1
    ax.imshow(100 * wins / games, vmin=0, vmax=100, cmap="Blues")
    for r_ in range(5):
        for c in range(5):
            share = 100 * wins[r_, c] / games[r_, c]
            ax.text(c, r_, f"{share:.0f}", ha="center", va="center", color="white" if share > 55 else "black")
    ax.set(title=f"{name}: {100 * result[name]['all']['success']:.1f} %", xlabel="goal column", xticks=range(5),
           yticks=range(5))
axes[0].set_ylabel("goal row")
fig.suptitle("Success rate (%) for each goal cell, over all start cells")
plt.tight_layout()
plt.show()
'''),
        md('''
The maps show where the base model struggles and how evenly the trained models cover the grid.

## 7. Compare with the repository

The lesson trained 12 seeds of each method and reports the final success on the 200 fixed tasks with a 95 % bootstrap
interval over the seeds. One seed per method cannot rank the methods, but it should land among the lesson's seeds.
'''),
        code('''
LESSON = @LESSON@  # mean and 95 % interval over 12 seeds, from the repository

for name in ("ppo", "grpo"):
    m, lo, hi = LESSON[name]
    here = result[name]["fixed"]["success"]
    print(f"{name:5s} this model {100 * here:5.1f} %   lesson, 12 seeds: {100 * m:5.1f} % [{100 * lo:.1f}, {100 * hi:.1f}]")
'''.replace("@LESSON@", json.dumps(lesson))),
        md('''
Over 12 seeds the intervals of PPO and GRPO overlap, so the lesson does not declare a winner on this task. The practical
difference lies elsewhere: the critic of PPO is a second copy of the model with a value head, so PPO needed
@MEM_PPO@ GiB of GPU memory per run in the lesson, against @MEM_GRPO@ GiB for GRPO. Try `grid_agent.play(*models["grpo"], [((0, 0), (6, 6))], size=7)[0].replies`
to give a trained model a 7 by 7 grid it never saw.
'''),
        md(f'''
## Appendix: file and episode parity

The repository stored the SHA-256 of both weight files and the outcome of each task in its own evaluation. With the
same GPU type, number format and package versions, greedy answers repeat exactly. Another GPU, float32 in place of
bfloat16 or another version of PyTorch can flip a close decision between two words, and then an outcome can differ.{llm_parity_sentence()}
The cell writes `results/grid_agent_ppo_grpo.json`.
'''),
        hidden("# From the repository: the SHA-256 of each weight file and one character for each task, 1 = success.\n"
               "EXPECTED = " + json.dumps(expected, indent=1)),
        code('''
import hashlib
import json


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


rows = []
for name in ("ppo", "grpo"):
    same_file = sha256(grid_agent.fetch(str(folder), name) / "model.safetensors") == EXPECTED["sha256"][name]
    for which in ("fixed", "all"):
        here, stored = result[name][which]["outcomes"], EXPECTED["outcomes"][name][which]
        rows.append({"model": name, "tasks": which, "file_sha256_equal": same_file, "here": here.count("1") / len(here),
                     "stored": stored.count("1") / len(stored), "same_outcome": sum(a == b for a, b in zip(here, stored)),
                     "episodes": len(stored), "dtype": result[name][which]["dtype"]})
        print(f"{name:5s} {which:6s} file equal {same_file}, {rows[-1]['same_outcome']} of {len(stored)} outcomes equal")
os.makedirs("results", exist_ok=True)
with open("results/grid_agent_ppo_grpo.json", "w") as f:
    json.dump({"rows": rows, "device": result["ppo"]["all"]["device"], "torch": torch.__version__}, f, indent=1)
'''),
        md(f'''
## Licenses

The notebook code and the weights have the Apache-2.0 license. The base model `{BASE_MODEL}` has the
Apache-2.0 license. Methods: PPO (arXiv 1707.06347), GAE (arXiv 1506.02438), GRPO (arXiv 2402.03300).
'''),
    ]


# ======================================================================================== build, check, stage

NOTEBOOKS = {
    "offline_rl_ogbench_hub": {
        "cells": oac_cells, "title": "Offline RL on OGBench FQL IQL SACBC", "slug": "offline-rl-on-ogbench-fql-iql-sacbc",
        "gpu": False},
    "offline_to_online_ogbench_hub": {
        "cells": o2o_cells, "title": "Offline to Online RL on OGBench", "slug": "offline-to-online-rl-on-ogbench",
        "gpu": False},
    "grid_agent_ppo_grpo_hub": {
        "cells": llm_cells, "title": "PPO Against GRPO for an LLM Grid Agent",
        "slug": "ppo-against-grpo-for-an-llm-grid-agent", "gpu": True},
}


def build(name: str) -> str:
    """The notebook as text. The same input gives the same text."""
    cells = NOTEBOOKS[name]["cells"]()
    for index, cell in enumerate(cells):
        cell["id"] = f"cell-{index:03d}"
        cell["source"] = cell["source"].splitlines(keepends=True)
    notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                             "language_info": {"name": "python"}}}
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def markdown(name: str) -> str:
    """The text cells of one notebook as one markdown document, for review."""
    return "\n\n".join(c["source"] for c in NOTEBOOKS[name]["cells"]() if c["cell_type"] == "markdown") + "\n"


def kernel_metadata(name: str, user: str) -> dict:
    """The file kernel-metadata.json of the Kaggle command line tool."""
    spec = NOTEBOOKS[name]
    return {"id": f"{user}/{spec['slug']}", "title": spec["title"], "code_file": f"{spec['slug']}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": "false",
            "enable_gpu": "true" if spec["gpu"] else "false", "enable_tpu": "false", "enable_internet": "true",
            "machine_shape": "NvidiaTeslaT4" if spec["gpu"] else "", "dataset_sources": [],
            "competition_sources": [], "kernel_sources": [], "model_sources": []}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--check", action="store_true", help="exit 1 when a notebook differs from a new build")
    p.add_argument("--markdown", metavar="DIR", help="write the text cells of each notebook to DIR/NAME.md")
    p.add_argument("--stage", metavar="DIR", help="write DIR/SLUG/ with the notebook and kernel-metadata.json")
    p.add_argument("--user", default="KAGGLE_USER", help="the Kaggle user name for --stage")
    p.add_argument("--only", nargs="*", choices=sorted(NOTEBOOKS), help="default: all notebooks")
    a = p.parse_args(argv)
    old = 0
    for name in a.only or NOTEBOOKS:
        spec, text, path = NOTEBOOKS[name], build(name), HERE / f"{name}.ipynb"
        if a.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                print(f"{path.name}: differs from a new build")
                old += 1
            continue
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.name}: {len(json.loads(text)['cells'])} cells, {len(text) // 1024} KiB")
        if a.markdown:
            Path(a.markdown).mkdir(parents=True, exist_ok=True)
            (Path(a.markdown) / f"{name}.md").write_text(markdown(name), encoding="utf-8")
        if a.stage:
            folder = Path(a.stage) / spec["slug"]
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{spec['slug']}.ipynb").write_text(text, encoding="utf-8")
            (folder / "kernel-metadata.json").write_text(
                json.dumps(kernel_metadata(name, a.user), indent=2) + "\n", encoding="utf-8")
            print(f"staged {folder}")
    return 1 if old else 0


if __name__ == "__main__":
    sys.exit(main())
