# SPDX-License-Identifier: Apache-2.0
"""Writes and runs real_agents.ipynb.

    python -m integrations.real_agents.build_notebook             # write and run (about two minutes)
    python -m integrations.real_agents.build_notebook --no-run    # write only
    python -m integrations.real_agents.build_notebook --markdown F.md     # the text cells, for the linters
"""
import argparse
import pathlib

import nbformat as nbf

HERE = pathlib.Path(__file__).resolve().parent
CELLS = []


def md(text):
    CELLS.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    CELLS.append(nbf.v4.new_code_cell(text.strip()))


md("""
# Explore, ask, act: the REAL agent, opened up

"Bring me a fruit from the couch." Three fruits lie there. A good helper asks which one. A robot policy that only
copies demonstrations often grabs one and hopes.

[REAL](https://arxiv.org/abs/2607.13653) (ECCV 2026) trains a vision-language model to explore, ask and act through
twelve tools. This notebook runs the ideas on the 241 released benchmark episodes. It needs a CPU and a few minutes.

You will see four things:

1. what makes each task family hard, read from the episode files;
2. how one question lifts the success on vague tasks from one in three to almost nine in ten;
3. how a small policy learns to ask by reinforcement learning, although its teacher rarely asks;
4. what a reward can see, and why it matters if it compares categories or single objects.

The original runs on Isaac Sim with an 8B model. Here a text twin replaces the simulator, and a small network
replaces the model. The task files are the originals. So is the reward code in the audit. The tool rules and the score
follow the original code, and tests compare the score with it.
""")
code("""
import os, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""        # a CPU is enough
START = time.time()

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "integrations/real_agents").exists())
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
if not (ROOT / "third_party/REAL/benchmark").exists():
    subprocess.run(["git", "submodule", "update", "--init", "third_party/REAL"], check=True)

import json
import matplotlib.pyplot as plt
import torch
from IPython.display import Markdown, display

from integrations.real_agents import audit, experiments, paper_data, upstream, viz
from integrations.real_agents.planner import run
from integrations.real_agents.tasks import FAMILIES, load_raw, load_tasks, survey
from integrations.real_agents.world import PERFECT, World

torch.set_num_threads(1)
commit = subprocess.run(["git", "-C", "third_party/REAL", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
print("Python", sys.version.split()[0], "| torch", torch.__version__, "| REAL", commit)

def table(rows, head):
    lines = ["| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head), *rows]]
    display(Markdown("\\n".join(lines)))
""")
md("""
## The 241 episodes

Each episode names a source, a destination and one object to move. The families differ in what can go wrong.
""")
code("""
tasks = load_tasks()
info = survey(tasks)
keys = list(info["FDP"])
table([[k, *(f"{info[f][k]:.3g}" for f in FAMILIES)] for k in keys], ["per family", *FAMILIES])
for fam in FAMILIES:
    print(f"{fam:5}", next(t.instruction for t in tasks if t.family == fam))
""")
md("""
FDP hides the right table among similar tables. FODP puts similar objects side by side. FDO adds a door that must be
opened and closed again. SUL gives a vague word, such as "a fruit", and three objects that fit it.

## One episode, call by call

The agent never sees a list of objects or a position. It gets the names of the furniture, and then only what its tools
return. A marker number is valid until the next observation. Below, a scripted agent solves one SUL episode.
""")
code("""
task = next(t for t in tasks if t.family == "SUL")
print("USER:", task.instruction, "\\n")
trace = []
ok = run(World(task, seed=1), ask=True, trace=trace)
for tool, arg, text in trace:
    print(f"  {tool}({arg or ''})".ljust(34), text)
print("\\nsuccess:", ok)
""")
md("""
## What a question and a second look are worth

The twin replaces the camera with a match score. The right object gets 1, a wrong one 0, and noise comes on top. From the edge
of the table the noise is large (standard deviation 0.8). After `focus_on` it is small (0.2). These two numbers are
our choice, not a measurement of a real model.

Two choices give four habits. The agent asks, or never asks. It accepts the first close look, or it checks the next
object when the first does not fit.
""")
code("""
scripted = experiments.scripted()
fig = viz.scripted(scripted)
fig.savefig("integrations/real_agents/figures/01_habits.png", dpi=130)
plt.show()
""")
md("""
On SUL, looking does not help. All three objects fit the word, so a guess is right one time in three. One
question removes that ceiling. On FODP the instruction is complete, and the second look is what counts.

## The reward: pay for changes of the world

REAL describes the house as a **world graph**: each piece of furniture with its contents. The difference between
the start and the goal is a to-do list. Here it says: remove the apple from the couch, add the apple to the table.
Each finished entry pays 1.5, plus a share of 2.0 for progress. The full list adds 2.0. Everything else is shaping:
a small cost for time, penalties for failed calls, and 1.0 for a useful question.

A reward can ask two questions about an object. Is it the right kind? Is it the right one? Here is a test that shows
the difference. A robot moves another teddy bear, book or clock from the right source to the right destination.
The next cell runs the upstream reward code twice. First each object keeps its identity, which is our reading of the
paper. Then each object gets the name of its category, which is the setting of the training code.
""")
code("""
def running_reward(task, episode, picked, by_category):
    total, out = 0.0, [0.0]
    frames = audit.rollout(task, picked)
    for k in range(1, len(frames) + 1):
        out.append(audit.upstream_return(task, episode, frames[:k], by_category)[0])
    return out

fam, doc = next((f, d) for f, d in load_raw() if d["episodes"][0]["benchmark_task_id"] == "FODP/verify_task_0")
t, ep = audit.parse(fam, doc), doc["episodes"][0]
rival = next(i for i in t.items if i.place == t.src and i.name != t.target and i.category == t.target_item.category)
print("task :", t.instruction)
print("right:", t.target_item.caption)
print("wrong:", rival.caption)
fig = viz.reward_steps({name: tuple(running_reward(t, ep, n, cat) for n in (t.target, rival.name))
                        for name, cat in (("Objects keep their identity", False), ("Objects become categories", True))},
                       ["start", "pick", "place"])
fig.savefig("integrations/real_agents/figures/02_reward.png", dpi=130)
plt.show()
""")
md("""
On the right the two lines coincide. With category names both figurines are the same thing, so the reward is the same.
The next cell runs both settings on all 241 episodes.
""")
code("""
report = audit.audit()
checks = sorted({k for f in FAMILIES for k in report[f]}, key=lambda k: [k != "tasks", k])
table([[k, *(report[f].get(k, "") for f in FAMILIES)] for k in checks], ["episodes where ...", *FAMILIES])
print("scenes:", len(report["scenes"]))
""")
md("""
What the table says:

- 50 FODP episodes have another object of the same category at the source. With category names it earns the same reward
  in all 50, with identities in none.
- In the training code the task counts as complete before the door is closed, in all 48 door episodes. The score of the
  benchmark asks for a closed door.
- The episode files hold no answers for the `ask` tool. This notebook answers with the caption of the target object.
- Build the goal from the source, the destination and the target, as the server does. The goal graph stored in the FDP
  files accepts the correct final state in 1 of 72 cases.

So choose the setting by the task. If the user means one exact teddy bear, the reward must know which one.
These points describe the version of the code that we used. The release does not name the version that trained the
published model, so they say nothing about the results of the paper.

## Learning to ask

The policy is a small network. One decision is one or two tokens: a tool, then its argument. First it copies 400
demonstrations. The teacher asks in only 15 % of the vague tasks, and checks a second object in 15 % of the tasks.

Then comes group reinforcement learning. Eight episodes of the same task form a group. An episode counts as good when
it beats its group. GSPO (Group Sequence Policy Optimization) raises the probability of good episodes and limits the
change for the whole episode:
$$s_i = \\\\exp\\\\Big(\\\\frac{1}{|z_i|}\\\\sum_k \\\\log\\\\frac{\\\\pi_\\\\theta(z_{i,k})}{\\\\pi_{old}(z_{i,k})}\\\\Big),\\\\qquad
L = -\\\\frac{1}{G}\\\\sum_i \\\\min\\\\big(s_i A_i,\\\\ \\\\text{clip}(s_i, 1-\\\\epsilon, 1+\\\\epsilon)\\\\, A_i\\\\big)$$

Here $z_i$ holds all tokens of episode $i$. $A_i$ is its return minus the group mean, divided by the group standard
deviation. All training tasks are generated. No benchmark episode is used for training.

The cell trains the same cloned policy twice. The first run uses the instance reward. The second uses the settings of
the training code: objects become categories, each of three questions pays, and doors do not count.
""")
code("""
import concurrent.futures as cf
import multiprocessing as mp

t0 = time.time()
names = ["clone only", "RL, instance reward", "RL, release reward"]
with cf.ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as pool:
    live = dict(zip(names, pool.map(experiments.one, [(n, 0, 150) for n in names])))
print(f"trained in {time.time() - t0:.0f} s")
fig = viz.curves({"instance reward": live[names[1]]["history"], "settings of the training code": live[names[2]]["history"]})
fig.savefig("integrations/real_agents/figures/03_training.png", dpi=130)
plt.show()
table([[n, *(f"{100 * r['eval'][f]['success'] / r['eval'][f]['n']:.0f} % ({r['eval'][f]['asks']:.1f})" for f in FAMILIES)]
       for n, r in live.items()], ["success (questions per episode)", *FAMILIES])
""")
md("""
The instance reward teaches one question, and only when the instruction is vague. With the other settings the policy
asks three questions in every task, because each one pays.

Look at the door tasks (FDO), but do not trust one run. CPUs round the last digits differently, and training amplifies
that. We ran this cell with the same seed on two machines. On one the second policy solved 0 of 240 door tasks, on the
other 193.

## Sixteen seeds

So one run proves little. The file `results/sweep.json` holds 8 variants with 16 seeds each, made by
`slurms/real_agents.sh`. Each trained policy ran the 241 episodes with five noise draws.
""")
code("""
sweep = json.loads(Path("integrations/real_agents/results/sweep.json").read_text())
fig = viz.sweep(sweep["runs"], list(experiments.VARIANTS))
fig.savefig("integrations/real_agents/figures/04_sweep.png", dpi=130)
plt.show()
table([[v, *(f"{s[f]['mean']} ± {s[f]['sd']}" for f in FAMILIES), s["SUL"]["asks"], s["FDP"]["asks"]]
       for v, s in sweep["summary"].items()], ["variant", *FAMILIES, "questions, SUL", "questions, FDP"])
stored = next(r for r in sweep["runs"] if r["variant"] == names[1] and r["seed"] == 0)
same = stored["eval"] == live[names[1]]["eval"]
print("live run equals the stored run of seed 0:", same)
""")
md("""
- The last printed line says True only on a CPU that rounds like the one of the stored runs, an AMD EPYC 9374F.
- With the settings of the training code, doors stay open in most seeds: FDO falls from 97.3 % to 15.1 %, with a standard
  deviation of 32 points. Nothing in that reward asks for a closed door, so chance decides.
- Reinforcement learning more than doubles SUL, from 34.8 % to 81.5 %. Without answers from the user it stays at 34.6 %.
- With category names in the reward (one change, all else equal), FODP gains 1.6 points over the clone. With identities it gains 7.0 points.
- GSPO is not the best choice here. The token ratio of GRPO and the NGRPO advantage score a few points higher. Our
  episodes have about sixteen tokens. GSPO was made for responses with thousands of tokens, so this result says
  little about the 8B model.

## The published numbers, with error bars

The table of the paper gives percentages. The counts behind them are small, so intervals help.
""")
code("""
models = ["gemini-3-pro-preview", "gemini-2.5-pro", "gpt-5", "claude-haiku-4-5", "REAL 8B, SFT 1 epoch",
          "REAL 8B, SFT 2 epochs", "REAL 8B, SFT + RL"]
fig = viz.paper(models)
fig.savefig("integrations/real_agents/figures/05_paper.png", dpi=130)
plt.show()
n, best = 65, paper_data.count("REAL 8B, SFT + RL", "SUL")
for other in ("REAL 8B, SFT 1 epoch", "REAL 8B, SFT 2 epochs", "gemini-3-pro-preview"):
    k = paper_data.count(other, "SUL")
    print(f"SUL: SFT + RL {best}/{n} against {other} {k}/{n}: Fisher p = {paper_data.fisher(best, n, k, n):.3f}")
print(f"notebook time: {time.time() - START:.0f} s")
""")
md("""
On SUL the gain over the one-epoch clone (37 against 24 of 65) is unlikely to be chance. The best commercial model is
two episodes behind, 35 against 37. With 65 episodes, that is too close to say which one is better.

## Try it

1. Set `Vision(look=0.2)` in `world.py`. Does the second look still pay?
2. Pay for no question at all: set `W["ask"] = 0` in `reward.py`. Does the policy still learn to ask?
3. Raise `ask_rate` of the demonstrations to 1. How much is left for reinforcement learning?

This notebook does not test images, physics, language understanding or the 8B model. The paper also
reports memory loss. It cannot occur here, because the policy gets a perfect summary of the past.
""")


def build():
    nb = nbf.v4.new_notebook(cells=CELLS)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for k, c in enumerate(nb.cells):
        c["id"] = f"cell-{k:02d}"
        if c.cell_type == "markdown":
            c.source = c.source.replace("\\\\", "\\")
    return nb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-run", action="store_true")
    ap.add_argument("--markdown")
    a = ap.parse_args()
    nb = build()
    if a.markdown:
        pathlib.Path(a.markdown).write_text("\n\n".join(c.source for c in nb.cells if c.cell_type == "markdown"))
        return
    if not a.no_run:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=900, resources={"metadata": {"path": str(HERE)}}).execute()
    nbf.write(nb, HERE / "real_agents.ipynb")


if __name__ == "__main__":
    main()
