# Lesson: VABAR, a benchmark that gives a robot program the same job on many layouts (`integrations/vabar/`)

Source: `BerkeleyAutomation/VABAR`, commit `64b594e` (2026-11-09, "VABAR 1.0 release"), Apache-2.0 license, in the submodule [`third_party/VABAR`](https://github.com/BerkeleyAutomation/VABAR/tree/64b594ed2e1ae25e431d235de086c7cfd99d9aaf).
Paper: Xie, Chen, Yoo and others, "VABAR: Variational Automation Benchmark for Agentic Robotics", [arXiv 2611.06881](https://arxiv.org/abs/2611.06881).
Paper version 1 of 4 Nov 2026, license CC BY 4.0.
Page: <https://berkeleyautomation.github.io/vabar-website/index.html>, read on 2026-12-08.
"Upstream" in this lesson means the source repository. A line number after an upstream file is a line of that commit.
"Paper III-B" means section III-B of the paper. "Page" means the project page.

## 1. Overview

### 1.1 One-page summary

A factory robot does one job. The parts do not arrive at the same place each time.
VABAR measures how well a robot program does one job when the layout changes inside fixed bounds.
The paper calls this variational automation. It lies between fixed automation and a general robot (paper I).

The benchmark does not test a trained policy. An AI agent writes each program as code or as a graph of skills.
The paper calls this agentic robotics (paper I).

| Item | Value | Source |
|---|---|---|
| Task classes | 6: tool sorting, tool hanging, gear meshing, syringe packing, cable insertion, cable routing | paper V, Table I |
| Levels | 2 for each task class: 12 cells | paper V, Table I |
| Instances | 30 frozen instances for each cell | upstream [`benchmark/vabar_v1.json`](https://github.com/BerkeleyAutomation/VABAR/blob/64b594ed2e1ae25e431d235de086c7cfd99d9aaf/benchmark/vabar_v1.json) |
| Robots | a single-arm Franka and a two-arm YAM | paper IV |
| Simulator | Newton physics, through RoboSimStudio | paper VII-A |
| Skills | 33 in the library of the paper | paper VI, Fig. 4 |
| Systems in the paper | a graph that a person wrote, Claude Code, and GaP with a graph of its own | paper VII-C, Table II |
| Outputs | success rate, cycle time, and the source of each failure | paper VII-B |

<p align="center">
  <img src="assets/flow_int-vabar-loop.png" alt="A task class (E, R, A, O, p, S) goes to the sampler, which uses a level and a seed to make 30 frozen instances. The robot program, code or a skill graph, runs each instance and writes an execution record: s, o, the estimate, a, contacts and the event. The success condition S turns the records into a success rate with an interval. The failure source of a record goes to an editor, a person or an agent, who changes the robot program." width="920">
</p>

*Read the top row from left to right. The lower row is the repair loop: the failure source goes to an editor, who changes the robot program.*

This lesson builds each box of the diagram in small Python files and runs it on a CPU.
It reads the real task documents of upstream. It runs the upstream code on a GPU node.
It then sets the statements of the paper beside the numbers.

### 1.2 Quick reference

| Step | Our file | Upstream file |
|---|---|---|
| Read a task document | [`taskdoc.py`](taskdoc.py) | [`tasks/tool_hanging/wrenches_level1.task`](https://github.com/BerkeleyAutomation/VABAR/blob/64b594ed2e1ae25e431d235de086c7cfd99d9aaf/tasks/tool_hanging/wrenches_level1.task#L43) |
| Draw an admissible layout | [`sampler.py`](sampler.py) | [`tasks/tool_hanging/layouts.py`](https://github.com/BerkeleyAutomation/VABAR/blob/64b594ed2e1ae25e431d235de086c7cfd99d9aaf/tasks/tool_hanging/layouts.py#L69) |
| Test two footprints for overlap | `sampler.overlap` | [`layouts.py`, `_overlap`](https://github.com/BerkeleyAutomation/VABAR/blob/64b594ed2e1ae25e431d235de086c7cfd99d9aaf/tasks/tool_hanging/layouts.py#L40) |
| Check a frozen instance against its seed | test `test_plain_numpy_repeats_the_upstream_level_one_draws` | [`vabar/benchmark.py`, `verify`](https://github.com/BerkeleyAutomation/VABAR/blob/64b594ed2e1ae25e431d235de086c7cfd99d9aaf/vabar/benchmark.py#L254) |
| Evaluate the goal | [`goal.py`](goal.py) | the goal block of each task document |
| Count trials, give an interval | [`scoring.py`](scoring.py) | `wilson_interval` of the package `robosimstudio_bench` |
| Record an attempt and name the failure source | [`world.py`](world.py) | paper III-C |
| Edit the program from feedback | [`feedback.py`](feedback.py) | page, section on feedback rounds |
| Published numbers | [`paper_data.py`](paper_data.py) | paper Tables II and III, upstream [`docs/benchmark.md`](https://github.com/BerkeleyAutomation/VABAR/blob/64b594ed2e1ae25e431d235de086c7cfd99d9aaf/docs/benchmark.md) |
| Run upstream on a GPU node | [`slurms/vabar_routine.sh`](../../slurms/vabar_routine.sh), [`upstream_runs.py`](upstream_runs.py) | `python -m vabar bench` |

### 1.3 Source rule

Three kinds of content are in this lesson. Each statement names its kind.

| Kind | What it is | How you see it |
|---|---|---|
| Upstream | the task documents, the sampler of tool hanging, the runner, the simulator | a link to the pinned commit, or a Slurm job number |
| Paper and page | definitions, tables, statements | "paper III-B", "paper Table II", "page" |
| Ours | the reader, the small sampler, the toy workcell, the editors, each test | "ours", or one of our file names |

The toy workcell in [`world.py`](world.py) is ours. Upstream has no such model.
Its constants make each failure type occur, independent of the results of the paper.
Each number in a table below comes from a file in [`results/`](results/). [`report.py`](report.py) makes the tables.

## 2. Terms

### 2.1 Words

| Word | Meaning |
|---|---|
| Task class | one job with its bounds of variation, for example "hang the tools" |
| Instance | one layout of a task class: each object with its start pose |
| Level | a set of bounds. Level 2 has wider bounds than level 1. |
| Cell | one task class at one level. The benchmark has 12 cells. |
| Frozen instance | an instance that a file stores. Each system gets the same 30. |
| Admissible | inside the bounds, free of collision, and in reach of the robot |
| Task document | a text file that holds one instance and its success condition |
| Leaf | one comparison in a goal, for example "speed of the wrench is at most 0.15" |
| Hold | a time during which the goal must stay true |
| Routine | a scripted solution of upstream. It reads the simulator state. It is not an agent. |
| Graph | a program made of skills. This is what the benchmark scores. |
| Execution record | the stored values of one attempt: state, observation, estimate, action, contacts, event |
| Privileged | known only to the simulator, not to the program |
| Trial | the unit that the success rate counts: one object or one instance |

### 2.2 Symbols

| Symbol | Meaning | Source |
|---|---|---|
| $`\mathcal{T}`$ | task class | paper III-B |
| $`\mathcal{E}, \mathcal{R}, \mathcal{A}`$ | environment frames, robot, assets | paper III-B |
| $`\mathcal{O}`$, $`p_{\mathcal{O}}`$ | space of admissible layouts, and the distribution over it | paper III-B |
| $`\mathcal{S}`$ | success condition | paper III-B |
| $`\tau_i`$ | instance number $`i`$ | paper III-B |
| $`s_t, o_t, \hat{s}_t, a_t`$ | true state, observation, estimate, action | paper III-C |
| $`\mathcal{C}_t, e_{t+1}`$ | contacts, and the event that the program gets | paper III-C |
| $`k, n, \hat{p}`$ | successes, trials, and the rate $`k/n`$ | ours |

## 3. Core Architecture

<p align="center">
  <img src="assets/flow_int-vabar-files.png" alt="The upstream submodule third_party/VABAR stays unchanged: 1,096 task documents, layouts.py with the sampler of tool hanging, and the command python -m vabar bench, which runs on a GPU. Our taskdoc.py reads the task documents. Our sampler.py (levels, rejection sampling) uses layouts.py as a test oracle and feeds world.py (toy workcell, record, diagnosis) and feedback.py (three editors). slurms/vabar_routine.sh runs the upstream bench, and upstream_runs.py collects its output. experiments.py (E1 to E8) uses taskdoc.py, feedback.py, scoring.py (units, Wilson interval, Fisher test), goal.py (leaves, hold) and upstream_runs.py, and writes results/*.json and figures/*.png; report.py makes the tables of the README." width="920">
</p>

*Read from left to right. The frame holds the unchanged upstream files, the dashed arrow is a test oracle, and all other tiles are files of the lesson; experiments.py gathers their output.*

| File | Content |
|---|---|
| [`taskdoc.py`](taskdoc.py) | reader of the task documents; `TaskDoc.tuple_view()` gives the six parts |
| [`upstream.py`](upstream.py) | paths into the submodule; loads pure upstream functions for tests |
| [`sampler.py`](sampler.py) | two levels, footprints, overlap test, rejection sampling, the seed rule |
| [`goal.py`](goal.py) | truth of a leaf, the reward `fraction`, the hold |
| [`scoring.py`](scoring.py) | two units of a trial, Wilson interval, Fisher exact test, rank correlation |
| [`world.py`](world.py) | toy workcell: one attempt, its record, three diagnoses, the edits |
| [`feedback.py`](feedback.py) | the loop: run, read failures, edit, run again |
| [`paper_data.py`](paper_data.py) | the published numbers, typed from the paper, the page and upstream |
| [`experiments.py`](experiments.py) | experiments E1 to E8; writes [`results/vabar_results.json`](results/vabar_results.json) and the figures |
| [`upstream_runs.py`](upstream_runs.py) | reads the run folders of upstream; writes `results/upstream_*.json` |
| [`report.py`](report.py) | builds the tables of this file from the results |
| [`demo.py`](demo.py) | one document, one instance, one record |
| [`tests/test_vabar.py`](tests/test_vabar.py) | the tests |

## 4. Prerequisites

| Need | For | Note |
|---|---|---|
| the `pora` environment of this repository | demo, tests, experiments | CPU only |
| the submodule `third_party/VABAR` | E2, the oracle tests | without it, these tests skip |
| the upstream environment in `third_party/VABAR/.venv` | the GPU runs | the install line is in [`slurms/vabar_routine.sh`](../../slurms/vabar_routine.sh) |
| one NVIDIA GPU | the GPU runs | the seed check runs on a CPU |

## 5. Quickstart

1. Get the submodule.

   ```bash
   git submodule update --init third_party/VABAR
   ```

2. Run the demo.

   ```bash
   pixi run --frozen -e pora python -m integrations.vabar.demo
   ```

3. Run the tests.

   ```bash
   pixi run --frozen -e pora python -m pytest integrations/vabar -q
   ```

4. Run the experiments. They use six processes.

   ```bash
   pixi run --frozen -e pora python -m integrations.vabar.experiments
   ```

5. Run upstream on a GPU node, then build the tables again.

   ```bash
   tools/submit.sh slurms/vabar_routine.sh
   pixi run --frozen -e pora python -m integrations.vabar.report --write
   ```

![One instance of level 2 with the result of each attempt](figures/00_demo.png)

The demo draws one instance of level 2 and runs the base program on it.
The cross is the estimate of the tool center. Stage 5 explains the three diagnoses that the demo prints.

## 6. Stage 1: a task class is six things

A benchmark must say what stays the same and what can change.
VABAR writes this down as one list of six parts. The list is the task class.

The six parts tell a robot program what job it has and inside which bounds the world can differ.

```math
\mathcal{T} = (\textcolor{#3078db}{\mathcal{E}},\ \textcolor{#3078db}{\mathcal{R}},\ \textcolor{#168874}{\mathcal{A}},\ \textcolor{#7d6cc4}{\mathcal{O}},\ \textcolor{#bd601c}{p_{\mathcal{O}}},\ \textcolor{#c05192}{\mathcal{S}})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\mathcal{E}} &\quad \textcolor{#3078db}{\textbf{environment}\text{: the frames of the workcell}}
\\ \textcolor{#3078db}{\mathcal{R}} &\quad \textcolor{#3078db}{\textbf{robot}\text{: the arm and its gripper}}
\\ \textcolor{#168874}{\mathcal{A}} &\quad \textcolor{#168874}{\textbf{assets}\text{: objects with mass and collision mesh}}
\\ \textcolor{#7d6cc4}{\mathcal{O}} &\quad \textcolor{#7d6cc4}{\textbf{admissible space}\text{: the layouts that the job permits}}
\\ \textcolor{#bd601c}{p_{\mathcal{O}}} &\quad \textcolor{#bd601c}{\textbf{distribution}\text{: how often each layout occurs}}
\\ \textcolor{#c05192}{\mathcal{S}} &\quad \textcolor{#c05192}{\textbf{success condition}\text{: a test that a machine can measure}}
\end{aligned}
```

Source: paper III-B. The paper gives five rules for the space $`\mathcal{O}`$.

| Rule (paper III-B) | Meaning | Where the lesson shows it |
|---|---|---|
| Task invariance | each instance is the same job | one goal text for each task of a cell |
| Physical feasibility | no object starts in collision | the overlap test in stage 2 |
| Robot feasibility | each object starts in reach | the tray bounds in stage 2 |
| Controlled difficulty | levels widen the bounds | L1 and L2 in stage 2 |
| Skill preservation | the same skills solve each instance of a level | one program for each level in stages 5 and 6 |

**Analogy (ours).** A driving test has a fixed form: the car, the roads of one town, the rules, the pass mark.
The examiner picks a new route for each candidate. The route changes. The test stays the same test.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.vabar.demo
```

**Observe.** The demo prints the six parts of the upstream document `tool_hanging/wrenches_level1`.
Its success condition has four leaves. All four must stay true for 1.0 s.
Experiment E2 reads each task document of upstream with [`taskdoc.py`](taskdoc.py).

<!-- begin:cells -->
| Cell | Objects | Sub-goals | Leaves | Hold | Reward | Documents with a routine |
|---|---|---|---|---|---|---|
| `tool_sorting/L1` | 140 | 140 | 140 | none | none | 30 of 30 |
| `tool_sorting/L2` | 303 | 273 | 273 | none | none | 30 of 30 |
| `tool_hanging/L1` | 30 | 30 | 120 | 1.0 s | `fraction` | 30 of 30 |
| `tool_hanging/L2` | 150 | 60 | 240 | 1.0 s | `fraction` | 30 of 30 |
| `gear_meshing/L1` | 60 | 30 | 30 | 1.0 s | `progress` | 0 of 30 |
| `gear_meshing/L2` | 90 | 30 | 30 | 1.0 s | `progress` | 0 of 30 |
| `syringe_packing/L1` | 60 | 60 | 60 | none | none | 30 of 30 |
| `syringe_packing/L2` | 176 | 176 | 176 | none | none | 30 of 30 |
| `cable_insertion/L1` | 90 | 150 | 150 | none | `progress` | 0 of 30 |
| `cable_insertion/L2` | 120 | 150 | 150 | none | `progress` | 0 of 30 |
| `cable_routing/L1` | 30 | 30 | 30 | none | `fraction` | 30 of 30 |
| `cable_routing/L2` | 30 | 30 | 30 | none | `fraction` | 30 of 30 |
<!-- end:cells -->

"Objects" is the sum over the 30 frozen instances of a cell. A sub-goal is one part of the top `And` of a goal.
The 176 objects of `syringe_packing/L2` agree with the "176 syringes" of the page.
E2 read 1,096 task documents. 25 of them have one `)` too many; our reader counts it and reads on.
These 25 are the screwdriver documents of level 1 of tool hanging. 7 of them are instances of the benchmark.
The level-2 documents of tool hanging name a level-1 routine. The upstream runner does not accept it (section 13).

**Teach back.**
1. Name the six parts of a task class and say which of them the sampler uses.
2. Why is "random scenes" not the same as "admissible variation"?

**Gap check.**
- The paper gives no formula for $`p_{\mathcal{O}}`$. The code is its definition: bounds, a seed, and a rejection loop.
- A task document holds one instance, not a task class. The class is the document set plus the sampler.
- The paper names a Franka and a YAM (paper IV). The frozen documents name their own embodiments, for example `yam_tool_hanging`.

## 7. Stage 2: the sampler and the two levels

An instance is one draw from the distribution. The sampler rejects a draw that breaks a rule, and draws again.
The level sets the bounds. The seed makes the draw repeatable.

The instance lists each object with its start pose. The robot program meets it as its world.

```math
\tau_i = \{(\textcolor{#168874}{a_j},\ \textcolor{#3078db}{\mathbf{x}_j})\}_{j=1}^{N_i} \in \textcolor{#7d6cc4}{\mathcal{O}}, \qquad \tau_i \sim \textcolor{#bd601c}{p_{\mathcal{O}}}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{a_j} &\quad \textcolor{#168874}{\textbf{asset}\text{: which object}}
\\ \textcolor{#3078db}{\mathbf{x}_j} &\quad \textcolor{#3078db}{\textbf{pose}\text{: where the object starts}}
\\ \textcolor{#7d6cc4}{\mathcal{O}} &\quad \textcolor{#7d6cc4}{\textbf{admissible space}\text{: the gate for each draw}}
\\ \textcolor{#bd601c}{p_{\mathcal{O}}} &\quad \textcolor{#bd601c}{\textbf{distribution}\text{: set by the level and the seed}}
\end{aligned}
```

Source: paper III-B. The upstream sampler of tool hanging is the model for ours:

| Property | Upstream level 1 | Upstream level 2 | Source |
|---|---|---|---|
| Moved objects | 1 tool | 2 tools, the hooks, 1 to 3 more tools | [`layouts.py` L60 to L120](https://github.com/BerkeleyAutomation/VABAR/blob/64b594ed2e1ae25e431d235de086c7cfd99d9aaf/tasks/tool_hanging/layouts.py#L60) |
| Shift of a tool | uniform, ±0.02 m | uniform, ±0.05 m, and a turn | the same file, L65 and L84 |
| Collision test | none | rectangles with a clearance, at most 4,096 draws | the same file, L32 to L48 and L83 |
| Seed of an instance | seed of the task + number of the episode | the same | `episodes.py` of the package `robosimstudio_bench` |

Our sampler in [`sampler.py`](sampler.py) uses the same three ideas on a tray of 0.36 m by 0.46 m.
It draws a pose, tests it against the tray and against each placed tool, and draws again after a failure.

**Analogy (ours).** A teacher writes exam questions from a syllabus.
A question outside the syllabus goes into the bin. A harder exam has a wider syllabus, not other subjects.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.vabar.experiments --only E1 E2
```

**Observe.** E1, our sampler, 30 instances for each level:

<!-- begin:sampler -->
| Level | Tools to move | Tools to leave | Clearance | Largest turn | Draws for each tool | Median gap to the nearest tool | Least gap |
|---|---|---|---|---|---|---|---|
| L1 | 2 | 0 | 40 mm | 10 deg | 1.97 | 130.7 mm | 87.3 mm |
| L2 | 4 to 8 | 1 to 3 | 1 mm | 180 deg | 3.68 | 17.4 mm | 2.5 mm |
<!-- end:sampler -->

![Four instances of each level from our sampler](figures/01_levels.png)

Level 2 needs about two times the draws for each tool, and the tools lie much nearer to each other.
The same seed gives 30 of 30 equal instances. Another seed gives 0 of 30.

E2, the frozen draws of upstream for tool hanging:

<!-- begin:frozen -->
| Level | Frozen draws | Largest range in x | Largest range in y | Largest range of the turn | Tools to leave | Draws with moved hooks |
|---|---|---|---|---|---|---|
| L1 | 100 | 39.7 mm | 39.2 mm | 0.0 deg | 0 | 0 |
| L2 | 100 | 99.4 mm | 98.1 mm | 9.8 deg | 1 to 3 | 100 |
<!-- end:frozen -->

![The frozen draws of upstream inside the bounds of the code](figures/02_upstream_draws.png)

The ranges stay below the bounds of the code: 40 mm for level 1 and 100 mm for level 2.
Plain NumPy with the seed rule gives the 100 level-1 poses again, to 12 decimal places.
Our overlap test agrees with the upstream function `_overlap` on 600 random pairs of rectangles.
Both checks are tests in [`tests/test_vabar.py`](tests/test_vabar.py).

**Teach back.**
1. What does the sampler do with a pose that overlaps another tool?
2. Which two numbers make an instance repeatable?
3. Level 2 changes five bounds at the same time. What can a lower score at level 2 then not tell you?

**Gap check.**
- "Level 2 is harder" is a design decision, not a measured quantity. The levels of the six task classes differ in different ways (paper Table I).
- Our tray and our footprints are ours. Only the method follows upstream.

## 8. Stage 3: when is a run a success

The success condition is a tree of comparisons on the simulator state. A machine evaluates it at each control step.
A goal that is true for one moment does not count. It must stay true for the hold time.

The hold stops a lucky pass. A tool that swings through the right place is not on the hook.

```math
\text{success}(t) \iff \textcolor{#7d6cc4}{g}(\textcolor{#3078db}{s_u}) = 1 \ \ \text{for each}\ u \in [\,t - \textcolor{#c05192}{T_h},\ t\,], \qquad r(t) = \frac{1}{K}\sum_{k=1}^{K} \textcolor{#168874}{\ell_k}(s_t)
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{g} &\quad \textcolor{#7d6cc4}{\textbf{goal}\text{: 1 when each leaf is true}}
\\ \textcolor{#3078db}{s_u} &\quad \textcolor{#3078db}{\textbf{state}\text{: the simulator state at time } u}
\\ \textcolor{#c05192}{T_h} &\quad \textcolor{#c05192}{\textbf{hold time}\text{: 1.0 s in tool hanging}}
\\ \textcolor{#168874}{\ell_k} &\quad \textcolor{#168874}{\textbf{leaf}\text{: 1 when one comparison is true}}
\end{aligned}
```

The formula is ours. It states what the goal block and the reward `fraction` of the upstream documents do.
The [task document, L43](https://github.com/BerkeleyAutomation/VABAR/blob/64b594ed2e1ae25e431d235de086c7cfd99d9aaf/tasks/tool_hanging/wrenches_level1.task#L43) of `tool_hanging/wrenches_level1` has four leaves.
The ring encloses the hook. The contact force is at least 0.2. The speed is at most 0.15. The hands are farther than 0.21.

**Analogy (ours).** A weightlifter must hold the bar still above the head until the referee gives the signal.
A bar that only passes the top position is no lift.

**Do.**

```bash
tools/submit.sh slurms/vabar_routine.sh
pixi run --frozen -e pora python -m integrations.vabar.experiments --only E8
```

**Observe.** One recorded episode of the upstream routine on our cluster, evaluated again by [`goal.py`](goal.py):

<!-- begin:episode -->
| Quantity | Value |
|---|---|
| task and episode | `tool_hanging/wrenches_level1`, episode 1, job 26172071 |
| control steps | 1,043 |
| simulated time | 17.383 s |
| time on the clock | 28.8 s |
| values of the reward | 0, 0.25, 0.5, 0.75, 1 |
| all four leaves true from | 16.383 s |
| hold complete, our evaluation | 17.383 s |
| first success step of upstream | 17.383 s |
| `held_s` of upstream | 1.0167 s |
<!-- end:episode -->

![Height, speed, hand distance and reward of one upstream episode](figures/08_upstream_episode.png)

The reward rises in steps of one quarter: one step for each leaf.
The four leaves become true, the hold of 1 s runs, and then upstream reports success.
Our hold evaluation and the first success step of upstream give the same time.
We plot data, not video frames: upstream marks the mesh licences of this suite as not yet confirmed.

**Teach back.**
1. Why is the reward 0.5 at the start, before the robot moves?
2. A wrench hangs on the hook but still swings fast. Which leaf is false?

**Gap check.**
- The evaluator reads the privileged state. A real cell needs sensors for each leaf.
- The limits 0.15, 0.2 and 0.21 are choices of the task author. Another limit gives another success rate.

## 9. Stage 4: what one trial is, and how sure a rate is

A success rate is successes divided by trials. The paper uses two units for a trial (paper VII-B).
For independent objects, each object is one trial. For steps that depend on each other, the instance is one trial.
The two units give different numbers for the same runs.

A rate from 30 trials is an estimate. The interval says where the true rate can lie.

```math
\frac{\textcolor{#168874}{\hat{p} + \frac{z^2}{2n}}\ \pm\ \textcolor{#bd601c}{z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}}{\textcolor{#7d6cc4}{1 + \frac{z^2}{n}}}, \qquad \hat{p} = \frac{k}{n}, \quad z = 1.96
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\hat{p} + \frac{z^2}{2n}} &\quad \textcolor{#168874}{\textbf{center}\text{: the measured rate, moved toward one half}}
\\ \textcolor{#bd601c}{z\sqrt{\cdots}} &\quad \textcolor{#bd601c}{\textbf{half width}\text{: smaller when } n \text{ is larger}}
\\ \textcolor{#7d6cc4}{1 + \frac{z^2}{n}} &\quad \textcolor{#7d6cc4}{\textbf{scale}\text{: keeps the interval between 0 and 1}}
\end{aligned}
```

This is the Wilson interval. The upstream runner prints it for each run.
Our `scoring.wilson` agrees with the upstream function `wilson_interval` to 12 decimal places (a test).

**Analogy (ours).** A teacher can mark a spelling test by the word or by the page.
Ten words with one error give 90 % by the word and 0 % by the page. Both marks are correct. They answer different questions.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.vabar.experiments --only E3
```

**Observe.** E3 runs the base program of our toy workcell 60 times on the same 30 frozen instances:

<!-- begin:units -->
| Level | Unit of a trial | Trials | Successes in the first run | 95 % interval | 60 runs: mean (least to largest) |
|---|---|---|---|---|---|
| L1 | object | 60 | 57 (95.0 %) | 86.3 to 98.3 % | 90.9 % (85.0 % to 96.7 %) |
| L1 | instance | 30 | 27 (90.0 %) | 74.4 to 96.5 % | 24.8 solved (21 to 28) |
| L2 | object | 198 | 125 (63.1 %) | 56.2 to 69.5 % | 59.6 % (52.5 % to 65.7 %) |
| L2 | instance | 30 | 3 (10.0 %) | 3.5 to 25.6 % | 2.0 solved (0 to 6) |
<!-- end:units -->

![Object rate and instance rate of the same runs](figures/03_units.png)

At level 2 the program puts most tools in the box but solves few instances.
The frozen instances are the same in each run. The noise of the run still moves the count of solved instances.
Section 13 shows the same effect in the upstream simulator.

**Teach back.**
1. An instance has 8 tools, and each tool succeeds with probability 0.9. How often does the whole instance succeed?
2. Two systems score 14 of 30 and 18 of 30. Use the interval to say what you can conclude.

**Gap check.**
- The object unit needs independent objects. In our toy, a jam stops the instance, so the tools are not independent.
- The interval treats each trial as an independent draw. 30 frozen instances are one fixed sample, not 30 new draws.

## 10. Stage 5: the execution record finds the source of a failure

A success rate says how often a program fails. It does not say where.
The paper stores one chain of values for each step of a run (paper III-C).
Each arrow of the chain is one place where a failure can start.

The chain lets you find the first arrow that went wrong, not only the last thing that the program saw.

```math
\textcolor{#3078db}{s_t} \rightarrow \textcolor{#168874}{o_t} \rightarrow \textcolor{#bd601c}{\hat{s}_t} \rightarrow \textcolor{#7d6cc4}{a_t} \rightarrow (s_{t+1},\ \textcolor{#c05192}{\mathcal{C}_t}) \rightarrow \textcolor{#168874}{e_{t+1}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{s_t} &\quad \textcolor{#3078db}{\textbf{true state}\text{: known only to the simulator}}
\\ \textcolor{#168874}{o_t} &\quad \textcolor{#168874}{\textbf{observation}\text{: what the sensors give}}
\\ \textcolor{#bd601c}{\hat{s}_t} &\quad \textcolor{#bd601c}{\textbf{estimate}\text{: what the program believes}}
\\ \textcolor{#7d6cc4}{a_t} &\quad \textcolor{#7d6cc4}{\textbf{action}\text{: what the program commands}}
\\ \textcolor{#c05192}{\mathcal{C}_t} &\quad \textcolor{#c05192}{\textbf{contacts}\text{: what touched what}}
\\ \textcolor{#168874}{e_{t+1}} &\quad \textcolor{#168874}{\textbf{event}\text{: what the program is told}}
\end{aligned}
```

| Arrow | Failure that starts there (paper III-C) | In our toy workcell |
|---|---|---|
| $`o_t \rightarrow \hat{s}_t`$ | perception, state estimation | a near tool confuses the detector |
| $`\hat{s}_t \rightarrow a_t`$ | planning, skill choice, decision | not modeled |
| $`a_t \rightarrow (s_{t+1}, \mathcal{C}_t)`$ | grasp, motion, collision, contact | the jaws close on a neighbor; the placement misses the slot |
| $`(s_{t+1}, \mathcal{C}_t) \rightarrow e_{t+1}`$ | verification, failure detection, recovery | a tool blocks the slot of the box |

The paper assigns a failure to the earliest source that the evidence supports (paper VII-B).

The toy workcell in [`world.py`](world.py) has a tray, a camera, a gripper and a box with a slot.
One attempt is: look, estimate the tool center, grasp, place. The function `attempt` stores the chain in a `Step`.
The program sees only the event: `grasp_failed`, `place_failed` or `blocked`.
A simulator can do one thing that a real cell cannot: replay the attempt with the same random numbers.
`true_cause` makes one stage perfect at a time and replays. The earliest stage that repairs the attempt is the true source.

**Analogy (ours).** A flight recorder stores what the instruments showed, what the pilots did and what the aircraft did.
The last alarm in the cockpit is only the end of the chain. The recorder shows where the chain started.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.vabar.demo
pixi run --frozen -e pora python -m integrations.vabar.experiments --only E4
```

**Observe.** The last line of the demo table is the case that matters.
The program reports a failed grasp. No tool touched the gripper. The estimate was too far off for the jaws.
The message says "grasp". The record says "perception". The replay confirms the record.

E4 counts this on 900 instances for each level (3 seeds):

<!-- begin:attribution -->
| Level | Failed attempts | True source: perception / grasp / motion / jam / several | Error message right | Record right | Perception failures found: message / record |
|---|---|---|---|---|---|
| L1 | 159 | 2 / 50 / 105 / 0 / 2 | 97.5 % | 98.7 % | 0 % / 100.0 % |
| L2 | 1673 | 428 / 639 / 221 / 240 / 145 | 65.8 % | 81.7 % | 0 % / 94.6 % |
<!-- end:attribution -->

![True source of the failures beside two diagnoses](figures/04_attribution.png)

At level 1 the error message is almost always right, because tools are far from each other.
At level 2 a quarter of the failures start in perception, and the error message finds none of them.
The record finds most of them, because it holds the true pose and the contacts.

**Teach back.**
1. A grasp fails and the contact list is empty. Which two values of the record do you compare next?
2. Why can a real cell not compute `true_cause`?

**Gap check.**
- The record is not perfect either. When two stages fail in one attempt, it names one.
- The diagnosis rule in `diagnose_record` is ours and uses limits of our toy. The paper gives the principle, not a rule.
- Paper Table III has three sources: perception, grasp, motion. Our toy adds the jam, after the case on the page.

## 11. Stage 6: the feedback loop

An agent can read the failures of its program and change the program. The page calls this a feedback round.
The page reports that feedback raises the score of eight coding models, by different amounts.

Our loop in [`feedback.py`](feedback.py) is small. A program has five switches.
An editor runs the program on 30 instances, picks one switch, and the loop repeats.
Three editors differ in what they read:

| Editor | Reads | Picks |
|---|---|---|
| `record` | the execution records | the switch for the most frequent source in the records |
| `event` | only the events | the switch for the most frequent event |
| `blind` | nothing | a switch by chance |

The loop scores each editor on 30 instances that the editor did not see.

**Analogy (ours).** A mechanic can read the fault memory of a car, listen to the driver, or change parts by chance.
The fault memory names the right part more often. It does not help when the spare part is weak.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.vabar.experiments --only E5 E6
```

**Observe.** E5, two rounds of edits at level 2, 6 seeds:

<!-- begin:loop -->
| Workcell | Editor | Runs | Tools in the box at the start | After 1 edit | After 2 edits (least to largest) | Instances solved | Cycle time | Most frequent edits (runs) |
|---|---|---|---|---|---|---|---|---|
| base | record | 6 | 63.2 % | 68.2 % | 72.0 % (68.1 % to 77.9 %) | 8.9 % to 18.9 % | 24.2 s to 44.8 s | perception then grasp (3); grasp then motion (1) |
| base | event | 6 | 63.2 % | 69.3 % | 73.0 % (70.2 % to 75.5 %) | 8.9 % to 20.0 % | 24.2 s to 37.8 s | grasp then grasp (5); grasp then jam (1) |
| base | blind | 18 | 63.2 % | 68.4 % | 71.9 % (68.1 % to 75.5 %) | 8.9 % to 19.8 % | 24.2 s to 45.7 s | perception then grasp (3); motion then perception (3) |
| hidden source | record | 6 | 52.3 % | 52.0 % | 56.8 % (53.6 % to 59.7 %) | 4.4 % to 8.3 % | 25.4 s to 41.3 s | perception then motion (5); perception then jam (1) |
| hidden source | event | 6 | 52.3 % | 52.4 % | 65.8 % (62.1 % to 70.7 %) | 4.4 % to 10.0 % | 25.4 s to 35.7 s | grasp then grasp (6) |
| hidden source | blind | 18 | 52.3 % | 53.7 % | 58.3 % (48.9 % to 68.7 %) | 4.4 % to 8.9 % | 25.4 s to 42.0 s | perception then grasp (3); motion then perception (3) |
<!-- end:loop -->

![Share of the tools in the box after each edit, for three editors](figures/05_feedback.png)

Each editor raises the score. In the base workcell the three editors end within about one point of each other.
The second workcell, "hidden source", has a camera that mixes near tools often and a narrow gripper.
There the `record` editor names perception first in each run, and it still ends below the `event` editor.
Its repair is a median of three looks. A median helps only when one look is wrong less than half the time.
The `event` editor arrives at a new grasp attempt. That attempt looks again and so repairs both sources.
So a right diagnosis is not enough. The repair must also work.
Each edit also costs time: the cycle time rises in each row.

E6, the jam case. The page describes a syringe that blocks the box, and a recovery skill that pushes it free.
Our toy has the same event: a tool can block the slot, and then the program stops.

<!-- begin:jam -->
| Program | Trays solved of 30 | Items in the box | Trays stopped by a jam |
|---|---|---|---|
| ours, no push | 7.35 (4 to 12) | 71.7 % | 18.6 |
| ours, one push | 15.85 (12 to 20) | 85.6 % | 7.7 |
| page, sweep `s6`: before the unjam recovery | 8 | 64 % | not given |
| page, sweep `s7`: unjam recovery, half-turn grasp, tilt-check fix | 13 | 137 of 176 (78 %) | not given |
| page, sweep `s8`: stricter blocked threshold, stricter candidate filter, slower turns | 16 | 152 of 176 (86 %) | not given |
<!-- end:jam -->

![Solved trays with and without the push](figures/06_jam.png)

One push about doubles the count of solved trays in our toy. The page reports a rise from 8 to 13 of 30 for its change.
The two systems are not the same. Only the direction agrees.

**Teach back.**
1. The `record` editor found the right source and lost. Explain why in two sentences.
2. Why do the editors get a score on instances that they did not see?

**Gap check.**
- Our editors pick from five fixed switches. A coding agent writes new code.
- With 30 instances and 6 seeds, a difference of one point between editors is inside the noise.
- The hidden-source constants are ours. They show that the effect can occur, not how often it occurs.

## 12. The statements of the paper beside the numbers

E7 does arithmetic on the published numbers.
The numbers are paper Table II, paper Table III, the chart of the page and the upstream document.
It runs no robot. It asks if each statement follows from the numbers.

```bash
pixi run --frozen -e pora python -m integrations.vabar.experiments --only E7
```

<!-- begin:claims -->
| Statement | Where | What the published numbers give | Verdict |
|---|---|---|---|
| GaP is above Claude Code in 11 of 12 cells | paper VIII, Table II | higher in 11 of 12, equal in `tool_hanging/L2` | holds |
| the same comparison, one cell at a time | our test, Table II | Fisher p < 0.05 in 7 of the 11 cells with whole counts | 4 cells do not separate the two systems |
| the graph of a person is above GaP | paper Table II | higher in 12 of 12; p < 0.05 in 5 of the 7 cells with whole counts | holds as an order |
| success falls when the level rises | paper VII-D, Table II | lower at L2: person 5 of 6 tasks, GaP 6, Claude Code 2 (equal in 4) | holds; no rate rises |
| most errors are due to motion planning | paper VIII (b), Table III | motion is the largest source in 6 of 11 rows, tied in 1 | holds for the count of rows |
| one object is one trial for sorting and hanging | paper VII-B | of 36 printed rates: 28 fit both units, 2 only instances, 3 only objects, 3 no whole count | the unit is not the same in each column |
| models that start equal end 30 points apart | page, chart of the feedback rounds | 4 models start within 2 points and end 28 points apart | the chart gives 28, not 30 |
| the start does not tell the gain | page, the same chart | rank correlation of start and end 0.58, of start and gain 0.04; mean gain 12.2 points | holds for the gain |
| rates come from 30 instances | paper VII-B | the 95 % interval at 14 of 30 is about +/- 16.8 points | close rates do not separate |
| the release repeats the paper | upstream `docs/benchmark.md` | the rate of the paper is outside the range of the release in 7 of 12 cells | upstream states this itself |
<!-- end:claims -->

![Published success rates with 95 % intervals](figures/07_paper_intervals.png)

What we take from this:

- The order of the three systems holds in the table. With 30 trials, 4 of 11 cell comparisons do not separate GaP from Claude Code.
- The paper says that objects are trials for sorting and hanging. Three rates of the person column fit only object counts.
  The two GaP rates of tool sorting fit only instance counts. Three syringe rates fit no whole count at one decimal place.
  We cannot tell the unit of each column from the paper. Upstream reads its gear-meshing measure from the mean reward (`docs/benchmark.md`).
- The numbers of the chart are our reading of the circle positions, to about half a point.
- A test compares the typed numbers in [`paper_data.py`](paper_data.py) with the table in upstream `docs/benchmark.md`.

## 13. The upstream code on a GPU node

[`slurms/vabar_routine.sh`](../../slurms/vabar_routine.sh) runs the upstream code, not changed, in four phases.
The phases are the seed check, the scripted routines, one recorded episode and the collector.
A routine is a script that a person wrote. It reads the simulator state. It is not one of the systems of the paper.

The seed check draws each frozen instance again and compares the poses:

<!-- begin:verify -->
| Cells | Instances | Instances with recorded poses | Equal after a new draw | Different | Largest difference | Job |
|---|---|---|---|---|---|---|
| 12 | 360 | 120 | 120 | 0 | 4.7e-17 m | 26172071 |
<!-- end:verify -->

Eight cells store no poses in the manifest, so the check has nothing to compare there.

The routines on frozen cells:

<!-- begin:routine -->
| Job | GPU | Cell | Episode records | Instances solved | 95 % interval | Objects in place | Median cycle time | Episodes with an error | Exit code of upstream | Time of the phase |
|---|---|---|---|---|---|---|---|---|---|---|
| 26172071 | L40S | `tool_hanging/L1` | 30 | 22 (73.3 %) | 55.6 to 85.8 % | 22 of 30 (73.3 %) | 15.4 s | 1 | 1 | 286 s |
| 26172071 | L40S | `tool_hanging/L2` | 0 | - | - | - | - | 0 | 0 | 24 s |
| 26172240 | A100-PCIE-40GB | `tool_hanging/L1` | 30 | 20 (66.7 %) | 48.8 to 80.8 % | 20 of 30 (66.7 %) | 15.4 s | 3 | 1 | 309 s |
| 26172195 | A100 80GB PCIe | `tool_hanging/L1` | 2 | 2 (100.0 %) | 34.2 to 100.0 % | 2 of 2 (100.0 %) | 17.1 s | 0 | 1 | 42 s |
| 26172190 | A100 80GB PCIe | `syringe_packing/L1` | 30 | 3 (10.0 %) | 3.5 to 25.6 % | 16 of 60 (26.7 %) | 42.2 s | 0 | 1 | 1128 s |
| 26172190 | A100-SXM4-40GB | `syringe_packing/L1` | 30 | 4 (13.3 %) | 5.3 to 29.7 % | 13 of 60 (21.7 %) | 42.2 s | 0 | 1 | 1038 s |
| 26172190 | A100-SXM4-40GB | `syringe_packing/L2` | 30 | 0 (0.0 %) | 0.0 to 11.4 % | 26 of 176 (14.8 %) | - | 0 | 1 | 3921 s |
| 26172190 | A100-SXM4-40GB | `tool_sorting/L1` | 30 | 7 (23.3 %) | 11.8 to 40.9 % | 86 of 140 (61.4 %) | 43.7 s | 0 | 1 | 859 s |
<!-- end:routine -->

Job 26172190 has two starts. Slurm stopped it after 30 minutes and started it again on another node.
The first start finished `syringe_packing/L1`: that is the row with the A100 80GB.
The second start ran this cell one more time, and then the two other cells.
Upstream appends the records of a second run to the same file.
Thus `upstream_runs.py` counts the newest record of each instance and gives the older ones as `earlier_records`.

The same frozen instance in more than one run:

<!-- begin:repeats -->
| Frozen instance | Job | Kind of run | Verdict | Control steps |
|---|---|---|---|---|
| `tool_hanging/wrenches_level1#1` | 26172006 | recorded | success | 1,057 |
| `tool_hanging/wrenches_level1#1` | 26172071 | recorded | success | 1,043 |
| `tool_hanging/wrenches_level1#1` | 26172071 | routine | success | 1,015 |
| `tool_hanging/wrenches_level1#1` | 26172195 | routine | success | 1,051 |
| `tool_hanging/wrenches_level1#1` | 26172240 | routine | success | 1,043 |
| all instances that ran in two or more runs: 30 | - | - | same verdict: 28 | same step count: 13; largest spread 42 |
<!-- end:repeats -->

What these runs show:

- A frozen instance fixes the start of a run, not the run. Jobs 26172071 and 26172240 ran the same cell with the same settings.
  They solved 22 and 20 of 30 instances. Two wrench instances changed their verdict.
- Most instances need a different count of control steps in each run.
- In job 26172071, seven failures of `tool_hanging/L1` are the screwdriver documents: the tip leaf stays false. Upstream lists the same result in [`docs/validation/tool_hanging.md`](https://github.com/BerkeleyAutomation/VABAR/blob/64b594ed2e1ae25e431d235de086c7cfd99d9aaf/docs/validation/tool_hanging.md).
- The wrench routine can stop with an error of its inverse kinematics. With a pool of processes, that is one failed episode.
  With one process, the error ends the whole run (job 26172195).
- Our reading of each goal leaf agrees with upstream for each episode record of job 26172071 (a test).
- The syringe routine solves few instances. Upstream writes in `docs/VALIDATION.md` that this routine fails.
  The rows show the two units on real data: the object rate is much higher than the instance rate.
- The two starts of job 26172190 ran `syringe_packing/L1` with the same settings. They solved 3 and 4 of 30 instances.
  1 instance changed its verdict, and 3 instances were a success in both starts.
- `syringe_packing/L2` has no solved instance in 30, but 26 of its 176 syringes are in place.
  `tool_sorting/L1` has 7 solved instances in 30, and 86 of its 140 tools are in place.
  Upstream ended each of these three phases with exit code 1.

## 14. Scope and requirements

| Item | Note |
|---|---|
| The graphs, which are what the benchmark scores | they need a key for a vision-language model and a gated perception model |
| Claude Code and GaP as agents | section 12 checks their published numbers by arithmetic |
| The RTX renderer | its wheel needs glibc 2.35 or newer; the recorded episode used the tiled renderer |
| Routines of `tool_hanging/L2` | the runner stops with "ships no scripted routine" (job 26172071) |
| Routines of gear meshing and cable insertion | their documents name no routine |
| Routines in a batched run | a routine drives one world, so the script sets one world for each process |
| Job 26172195, one process | the error of the wrench routine ends the run at the third episode |
| The page statement on coding models | our loop has fixed switches, not a coding model |
| Video frames in this file | upstream marks the mesh licences of the suite as not yet confirmed |

## 15. API/Interface

### Command lines

| Command | Result |
|---|---|
| `python -m integrations.vabar.demo [--level 1\|2] [--episode N] [--run-seed N]` | prints one document, one instance, one record; saves `figures/00_demo.png` |
| `python -m integrations.vabar.experiments [--only E1 ... E8]` | writes `results/vabar_results.json` and the figures |
| `python -m integrations.vabar.report [--write]` | prints the tables, or puts them into this file |
| `python -m integrations.vabar.upstream_runs collect RUN --job ID --host LABEL ...` | reads one run folder of upstream; writes `results/upstream_routine.json` |
| `python -m integrations.vabar.upstream_runs repeats RUN RUN ...` | sets several run folders side by side; writes `results/upstream_repeats.json` |
| `tools/submit.sh slurms/vabar_routine.sh` | the GPU job; variables `CELLS`, `LIMIT`, `WORKERS`, `RECORD`, `NAME` |

### Functions

| Function | Input | Output |
|---|---|---|
| `taskdoc.TaskDoc.from_file(path)` | a task document | objects, fixtures, goal, reward, layout |
| `sampler.sample_instance(level, seed, episode)` | level 1 or 2, two integers | an `Instance` with its tools and the count of draws |
| `goal.first_hold(t, ok, seconds)` | times, truth values, hold time | the first time at which the hold is complete |
| `scoring.rates(episodes)` | a list of `{"done", "total"}` | object rate and instance rate with intervals |
| `scoring.wilson(k, n)` | successes, trials | the 95 % interval |
| `world.run_episode(instance, policy, cell, rng, with_truth)` | an instance and a program | the steps, the score, the true sources |
| `world.diagnose_event(step)`, `world.diagnose_record(step, cell)` | one `Step` | the failure source by the message, by the record |
| `feedback.improve(editor, level, rounds)` | `"record"`, `"event"` or `"blind"` | the score after each round |

### Files

| File | Content |
|---|---|
| [`results/vabar_results.json`](results/vabar_results.json) | E1 to E8, and the constants of the toy workcell |
| [`results/upstream_routine.json`](results/upstream_routine.json) | seed check and routines of the GPU job, each episode with its goal values |
| [`results/upstream_episode.json`](results/upstream_episode.json) | the recorded episode: times, tool position, hand positions, reward |
| [`results/upstream_repeats.json`](results/upstream_repeats.json) | the same instance in several runs |
| `results/upstream_routine_repeat.json`, `upstream_routine_one_worker.json`, `upstream_routine_other_cells.json` | the other GPU jobs of section 13 |
| `figures/00_demo.png` to `figures/08_upstream_episode.png` | the figures of this file |

## 16. Verification

| Check | Command | Expected |
|---|---|---|
| Tests | `pixi run --frozen -e pora python -m pytest integrations/vabar -q` | each test passes; tests of the submodule skip without it |
| Tables of this file | `pixi run --frozen -e pora python -m integrations.vabar.report --write` | `git diff` shows no change |
| Experiments | `pixi run --frozen -e pora python -m integrations.vabar.experiments` | the same `results/vabar_results.json`, apart from the run times |
| Formula cards | `python3 tools/formula_check.py check integrations/vabar/README.md` | 0 errors |
| Public form | `python tools/public_export.py check integrations/vabar` | 0 findings |

The experiments use fixed seeds. The test `test_readme_tables_follow_the_results` compares each table of this file with the results.
The GPU runs are not bit-repeatable (section 13), so their numbers change from job to job.
