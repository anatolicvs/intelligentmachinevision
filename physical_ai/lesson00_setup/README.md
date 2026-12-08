# Lesson 00: a simulator number needs the record of what made it

## Overview

A number from a simulator depends on the package versions, the host and the device that made it.
Without that record, nobody can repeat the number or explain a different one.
This lesson writes three records. They cover each lesson environment, one Newton run and the wheels that this host accepts.

| Item | Value |
|---|---|
| Sources | NVIDIA Newton course, [Getting Started](https://docs.nvidia.com/learning/physical-ai/getting-started-with-newton/latest/getting-started/setup.html): sections "Tested Versions" and "Newton Fundamentals" |
| | Sim-to-Real SO-101, [Get the Code and Models](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/06-get-the-code.html): the pinned versions at the top |
| | Isaac Lab, [Project Generation](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/isaac-lab-basics/02-isaac-lab-projects.html): section "Prerequisites" |
| | Isaac for Healthcare, [Setup and Environments](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-for-healthcare/latest/agentic-workflows/02-setup-and-environments.html): section "What Happens Under the Hood?" |
| | Physical AI Agent Bootcamp, [Get Started](https://docs.nvidia.com/learning/physical-ai/physical-ai-agent-bootcamp/latest/get-started.html): section "How We Structure the Prompts" |
| Your file | [`exercise.py`](exercise.py): 6 functions in 3 tasks |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): a reader of `pixi.lock`, the nested `pixi run`, a wheel name parser, the GPU build rule, the figures |
| Time | About 1 hour |
| After this lesson | You can show that an environment imports what the lock pins. You can name the device and the kernel cache state of a run. You can tell why a wheel does not install. |

The NVIDIA pages have no open license. This lesson states their ideas in its own words and cites each page by its URL and section.

```mermaid
flowchart LR
    L[pixi.lock] --> R1[Ex 1: record of an environment]
    E[environment: pora, newton, ros, pai] --> R1
    E --> R2[Ex 2: record of a run]
    D[device: cpu or cuda:0] --> R2
    H[host: Python, glibc] --> W[Ex 3: which wheels install]
    W -->|decides what can go into| E
    R1 --> N[a number in results.json]
    R2 --> N
```

| Term | Meaning in this lesson |
|---|---|
| environment | A pixi environment of `pixi.toml`, for example `pora`: one Python with its packages |
| lock | The file `pixi.lock`: the exact version of each package of each environment |
| record | The facts that make a number repeatable: versions, Python, user site, device, kernel cache |
| drift | A package whose import differs from the lock: another version, or a module from outside the environment |
| user site | The folder `~/.local/lib/pythonX.Y/site-packages`. The command `pip install --user` writes there. |
| device | Where Warp runs a kernel: `cpu` or `cuda:0` |
| kernel cache | The folder where Warp keeps compiled kernels. The variable `WARP_CACHE_PATH` moves it. |
| wheel | A built Python package. Its file name ends in three tags: python, ABI and platform. |
| host tags | The tags that this interpreter accepts, best first |
| compute capability | The GPU generation as a number, for example 8.0 for an A100 |

## Prerequisites

| Item | Value |
|---|---|
| Environments | `pora` runs the tests. They reach `newton`, `ros` and `pai` through a nested `pixi run`. Install each one once with `pixi install --frozen -e ENV` (needs internet). |
| Working directory | The repository root |
| Private copy of the NVIDIA pages | Not needed. Only `check.py cite` and `check.py copycheck` read it. |
| GPU | Not needed. The tests marked `gpu` run in `slurms/physical_ai_gpu.sh`. |
| Background | Python and a shell |

## Quickstart

```bash
pixi run --frozen -e pora python physical_ai/check.py run --lesson 00
pixi run --frozen -e pora python physical_ai/lesson00_setup/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 15 open tests.
A task ends when that command reports `DONE`. The bootcamp page also ends each step with an observable check, "Done when".
The second command writes your figures and results to `figures/quick/exercise/`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
All numbers come from [`figures/results.json`](figures/results.json) (Slurm job 26040868, 2026-11-30) or from the test that the text names.
The GPU numbers come from [`figures/results_gpu.json`](figures/results_gpu.json) (Slurm job 26040905).

### Ex 1: the record of an environment

The lock pins each version. Python can still import another copy of a package.
Python searches the user site before the site folder of the environment, so a copy from `pip install --user` wins.
The record therefore holds two facts for each package: the version that Python imports, and the folder it comes from.
A package drifts if one of them disagrees with the lock.

**Analogy.** A recipe names the brand of the flour. A bag from a neighbor stands in front of yours on the shelf. You bake with it and do not notice.

**Do.** Fill in `probe(dists)` and `drift(record, locked)`.
Three traps. `importlib.util.find_spec` finds a module without importing it. Compare resolved paths. A package that is neither installed nor locked does not drift.

**Observe.** Each lesson environment imports what the lock pins, and none of them searches the user site (key `record`):

![The record of each lesson environment](figures/lesson00_record.png)

| Environment | Python | User site | Drift |
|---|---|---|---|
| `pora` | 3.11.18 | off | none |
| `newton` | 3.12.16 | off | none |
| `ros` | 3.12.16 | off | none |
| `pai` | 3.12.16 | off | none |

The table also shows two MuJoCo versions: 3.17.0 in `newton` and `pai`, and 4.0.1 in `pora` and `ros` (key `record`).
A test with a fake pytest 0.0.1 in a user site shows the leak (key `user_site`). Without `PYTHONNOUSERSITE`, Python imports the fake copy, and `drift` reports `pytest`.
With `PYTHONNOUSERSITE=1`, Python imports the locked pytest 9.2.0, and nothing drifts.
`pixi.toml` sets this variable for every environment.

**Teach back.** Your script gives another number on a colleague's computer with the same commit. Which three facts of the record do you compare first?

<details>
<summary>Model answer</summary>

The Python version, the version of each package that the number depends on, and the folder of each import.
The third fact finds a copy in the user site, which the lock never shows.

</details>

**Gap check.** Count the environments that hold MuJoCo 3.17.0 and those that hold 4.0.1 (key `record`): two and two.
Can a test compare a MuJoCo number of `newton` with one of `pora` to the last digit? Then reread "Tested Versions" of the Newton course page.
It names Newton 1.5.x on Python 3.10 or 3.11. This repository runs Newton 1.8.0 on Python 3.12.16 (key `record`).

### Ex 2: the record of a run

The same command can run on another device, and with a cold or a warm kernel cache.
Warp compiles each kernel once for each device and CPU model, and keeps it in the kernel cache.
So the record of a run names the device, the cache state and the time.
Pin the device in the command. Code that takes "CUDA if it is available" moves to a GPU by surprise.

**Analogy.** A runner's first lap includes the warm-up. A lap time without that fact misleads.

**Do.** Fill in `check_command(example, device)` and `read_run(log)`.
The command runs Newton's own example `basic_pendulum` without a window, in test mode, on one device. Keep the default number of frames.
`read_run` reads the Warp lines of the log: the version, the device list and one line for each module load.

**Observe.** Newton's own check passes on the pinned CPU device (key `newton_check`):

![Wall time of the Newton check with a cold and a warm kernel cache](figures/lesson00_newton_check.png)

| Kernel cache | Exit status | Modules compiled | Compile time | Wall time |
|---|---|---|---|---|
| cold (empty `WARP_CACHE_PATH`) | 0 | 13 of 13 | 53.3 s | 57.55 s |
| warm (second run) | 0 | 0 of 13 | 0 s | 3.93 s |

The wall time includes the start of `pixi run`. The cold run compiles the kernels for this CPU model only.
On a GPU node the same check passes on `cuda:0` (key `newton_check` of `results_gpu.json`).
There a cold cache compiles 13 of 13 modules, and a warm one compiles 0.
With the GPU visible, the pin `--device cpu` still loads every module on `cpu` (key `cpu_pin_with_gpu`).

The GPU rule of the helpers explains the "by surprise" above (key `gpu_rule`).
The torch build of `pora` (2.15.0+cu132, CUDA 13.2) holds machine code for compute capabilities 7.5 to 12.0.
A GPU with compute capability 7.0, such as a V100, gets no kernel from this build: `gpu_ok` gives false.
Then `torch.cuda.is_available()` can still say true, and the first kernel launch fails.
`test_helper_gpu_rule_predicts_a_real_kernel_launch` compares the rule with a real launch on the visible GPU.
On a V100 node it passed in an interactive run: the rule said false, and the launch failed.
On the GPU node of job 26040905 the rule said true, and the launch worked (key `gpu_rule_launch`).

**Teach back.** A test passes on a GPU node and fails on a CPU node with the same commit. Name two facts of the run record that explain it.

<details>
<summary>Model answer</summary>

The device of the run, and the kernel cache state with its time.
A test with a time limit can fail on a cold cache: the first run compiles every kernel.

</details>

**Gap check.** How many warm runs fit into one cold run? Divide the two wall times of key `newton_check`: about 14.6.
Then reread "Newton Fundamentals" of the Newton course page. It starts `basic_pendulum` with a viewer to check the install.

**Source pitfall.** The Newton course page checks the install with a run of `basic_pendulum` in a viewer, without test mode.
Exit status 0 then says that the example ran, not that its own check holds.
`test_ex2_only_test_mode_runs_the_check` shows the difference. After 60 frames, test mode exits 1: a link of the pendulum is outside the allowed area.
The same run without test mode exits 0.

### Ex 3: which wheels this host accepts

pip installs a wheel only if one tag of its file name is a host tag.
The Python part is the python tag together with the ABI tag. `cp310-none` asks for CPython 3.10 exactly.
The platform tag `manylinux_2_X` asks for glibc 2.X or newer. The nodes of this repository have glibc 2.34.

The rule of pip decides each wheel. A wheel installs when its tags and the host tags share at least one tag.

```math
\textcolor{#3078db}{\mathrm{installs}(w)} \iff \textcolor{#168874}{T(w)} \cap \textcolor{#7d6cc4}{T_{\mathrm{host}}} \neq \varnothing
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\mathrm{installs}(w)} &\quad \textcolor{#3078db}{\textbf{verdict}\text{: pip installs the wheel } w}
\\ \textcolor{#168874}{T(w)} &\quad \textcolor{#168874}{\textbf{wheel tags}\text{: read from the file name}}
\\ \textcolor{#7d6cc4}{T_{\mathrm{host}}} &\quad \textcolor{#7d6cc4}{\textbf{host tags}\text{: Python, ABI and glibc of the host}}
\end{aligned}
```

The platform part has a ceiling. A host with glibc 2.g accepts the platform tags up to 2.g.

```math
\mathrm{manylinux\_2\_}\textcolor{#168874}{X} \in \textcolor{#7d6cc4}{T_{\mathrm{host}}} \iff \textcolor{#168874}{X} \le \textcolor{#7d6cc4}{g}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{X} &\quad \textcolor{#168874}{\textbf{wheel glibc}\text{: the minor version that the wheel needs}}
\\ \textcolor{#7d6cc4}{T_{\mathrm{host}}} &\quad \textcolor{#7d6cc4}{\textbf{host tags}\text{: Python, ABI and glibc of the host}}
\\ \textcolor{#7d6cc4}{g} &\quad \textcolor{#7d6cc4}{\textbf{host glibc}\text{: the minor version of this host}}
\end{aligned}
```

**Analogy.** A game cartridge that needs console firmware 2.35. A console with firmware 2.34 refuses it, and the game itself is fine.

**Do.** Fill in `installable(wheel, supported)` and `blocking_parts(wheel, supported)`.
`helpers.parse_wheel` gives the tags of a file name. `helpers.host_tags` gives the host tags.
Do not use the package `packaging`: the tests use it as the oracle (`[forbid]` in `lesson.toml`).

**Observe.** Key `wheels.host` holds the host: Python 3.11.18, glibc 2.34 and 864 host tags.
The installer pip gives the same set of 864 tags in another order. The highest platform tag is `manylinux_2_34_x86_64`.
Four wheels on this host (key `wheels.verdicts`):

![The verdict of four wheels on this host](figures/lesson00_wheels.png)

| Wheel | Python part | Platform part | Verdict | Blocking part |
|---|---|---|---|---|
| Isaac Sim 5.1 | `cp311-none` | `manylinux_2_35_x86_64` | refused | platform |
| Isaac Sim 4.5 | `cp310-none` | `manylinux_2_34_x86_64` | refused | python |
| Open3D 0.20 | `cp311-cp311` | `manylinux_2_35_x86_64` | refused | platform |
| Open3D 0.19 | `cp311-cp311` | `manylinux_2_31_x86_64` | installs | none |

Of the 414 wheel file names in `pixi.lock`, 305 install on this host (key `wheels.lock_wheels`). The others are for Windows, macOS or other Python versions.
The tests compare both functions with `packaging`: on every wheel of the lock and on 280 made-up wheels.

**Teach back.** Why does Isaac Sim 5.1 need a container on these nodes, while Isaac Lab on Newton runs without one?

<details>
<summary>Model answer</summary>

The Isaac Sim 5.1 wheel asks for glibc 2.35, and the nodes have 2.34. A container brings its own C library.
Isaac Lab on Newton needs wheels such as Warp 1.19.0, whose platform tag is `manylinux_2_28` (see `pixi.lock`). That tag is below the ceiling.

</details>

**Gap check.** Compute the number of host tags by hand, for CPython 3.11 on glibc 2.34.
There are 34 platform tags: `manylinux_2_5` to `manylinux_2_34`, three old aliases and `linux_x86_64`.
There are 25 pairs of python and ABI tags, and 14 tags for the platform `any`. So the count is $`25 \cdot 34 + 14 = 864`$.
`test_helper_tag_count_closed_form` checks the general form for any CPython 3.m on glibc 2.g.
Then reread "Prerequisites" of the Isaac Lab page: it asks for Python 3.12 and a CUDA 13-compatible driver.

### Recall questions

Later lessons ask these questions again.

| Question | Lesson that asks again |
|---|---|
| Which two sources does a drift check compare? | Every lesson: `results.json` stores the versions of its run |
| What does the platform tag `manylinux_2_35` ask of a host? | Lessons that name Isaac Sim steps as "not run here" |
| Why does the first run of a Warp program take longer than the second one? | The Newton lessons and their time budgets |

## Not run here

| NVIDIA page | Step | Why this lesson does not run it |
|---|---|---|
| Newton course, Getting Started | The cloud launchables and the browser viewer | An external service and a display. The lesson runs headless with the viewer `null`. |
| Newton course, Getting Started | Isaac Lab v3.0.0-beta2 and the Franka Cube project | Isaac Sim does not install here (Ex 3). The project download is not part of the private copy. |
| Sim-to-Real SO-101, Get the Code and Models | Docker builds of the course containers and the model downloads | No Docker on the cluster nodes and no SO-101 arm |
| Isaac Lab, Project Generation | The project generator of Isaac Lab | It needs an Isaac Lab checkout. Later lessons use the Isaac Lab code of `integrations/rp1/` as an oracle. |
| Isaac for Healthcare, Setup and Environments | The coding agent, its setup script and the Isaac Sim smoke test | Coding agents drive Isaac Sim, which does not run here |
| Physical AI Agent Bootcamp, Get Started | The sign-in of an AI agent | An external account |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `probe(dists)` | Ex 1 | `{"python", "prefix", "nousersite", "user_site", "packages": {dist: {"version", "file", "inside"}}}` |
| `drift(record, locked)` | Ex 1 | Sorted names of the drifting distributions |
| `check_command(example, device)` | Ex 2 | The arguments after `python` |
| `read_run(log)` | Ex 2 | `{"warp", "devices", "modules", "compiled", "cached", "compile_ms", "load_device"}` |
| `installable(wheel, supported)` | Ex 3 | `bool` |
| `blocking_parts(wheel, supported)` | Ex 3 | A sublist of `["python", "platform"]` |

Public helpers for later lessons. Load them with `course.sibling("00", "helpers")`:

| Name | Signature | Contract |
|---|---|---|
| `lock_versions` | `lock_versions(env, lock=None, platform="linux-64") -> dict[str, str]` | Package name to version of one environment of `pixi.lock` |
| `report` | `report(env, target=None) -> dict` | The record of `probe` in a pixi environment, through a nested `pixi run` |
| `newton_run` | `newton_run(argv, *, cache_dir=None, gpu=True) -> {"exit", "seconds", "log"}` | `python ARGV` in the environment `newton` |
| `parse_wheel` | `parse_wheel(filename) -> (name, version, build, tags)` | PEP 427 file name; tags as `python-abi-platform` strings |
| `host_tags` | `host_tags() -> list[str]` | The host tags of this interpreter, best first |
| `gpu_ok` | `gpu_ok(cc, arch_list) -> bool` | True if a CUDA build with these targets runs on compute capability `cc` |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python physical_ai/check.py run --lesson 00` | Tests `exercise.py` |
| `pixi run --frozen -e pora python physical_ai/check.py show 00 drift` | Prints our solution of one function |
| `pixi run --frozen -e pora python physical_ai/lesson00_setup/run.py` | Writes the figures and `results.json` of our solution |
| `pixi run --frozen -e pora python physical_ai/lesson00_setup/run.py --gpu` | The GPU part: writes `figures/results_gpu.json` |

## Verification

| Check | Command | Result on 2026-11-30 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --lesson 00` | `DONE`: 22 passed in 82.1 s (CPU, job 26040868) |
| Our solution, GPU tests | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --gpu --lesson 00` | `DONE`: 2 passed (job 26040905) |
| The scaffold | `pixi run --frozen -e pora python physical_ai/check.py run --lesson 00` | `OPEN`: 15 open, 7 passed, 0 failed (job 26040868) |
| Figures | `pixi run --frozen -e pora python physical_ai/check.py figures --lesson 00` | 3 PNG files and `results.json`; `run.py` 66.9 s (job 26040868) |
| Citations | `pixi run --frozen -e pora python physical_ai/check.py cite --lesson 00` | 6 references, every fact on its page |
| Copy check | `pixi run --frozen -e pora python physical_ai/check.py copycheck --lesson 00` | 0 findings in 8 files |
| Audit | `pixi run --frozen -e pora python physical_ai/check.py audit --lesson 00` | 0 errors |
| Slurm, CPU | `tools/submit.sh --export=ALL,LESSONS="00" slurms/physical_ai.sh` | Job 26040868: status 0 (all rows above) |
| Slurm, GPU | `tools/submit.sh --export=ALL,LESSONS="00" slurms/physical_ai_gpu.sh` | Job 26040905: status 0 |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py physical_ai/lesson00_setup/README.md` | 0 `long` findings |
| Formula cards | `python3 tools/formula_check.py check physical_ai/lesson00_setup/README.md` | 0 errors |

| Not tested | Reason |
|---|---|
| Hosts with another glibc or Python | The tests build such hosts with `packaging`. No test runs on them. |
| macOS and Windows | The lessons run on Linux. The wheels of the lock for these systems serve as refused examples only. |
| A real V100 in a Slurm job | The GPU class of the Slurm scripts leaves V100 nodes out. The tests check the rule `gpu_ok` against the torch build. |
