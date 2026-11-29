# Lesson: Running RL Experiments the Spinning Up Way (`reinforcement_learning/experiments/`)

Source: OpenAI Spinning Up, page "Running Experiments", <https://spinningup.openai.com/en/latest/user/running.html>.
Local copy: [`third_party/_web/spinningup_running.md`](../../third_party/_web/spinningup_running.md). A fresh `defuddle` fetch on 2026-11-28 was identical, line for line.
"Page §X" in this lesson names a section of that page.
Linked pages explain three words of the page only: `progress.txt`, `config.json` and the plotter.
OpenAI archived Spinning Up, and it needs old Python ([`web_sources.md`](../../third_party/_digests/web_sources.md), section "Spinning Up: Running Experiments").
Thus this directory re-implements the method natively. It installs no `spinup` package.

---

## 1. What this lesson gives you

| Question | Answer |
|---|---|
| What is it? | A launcher that runs one RL algorithm over a grid of hyperparameters and seeds. |
| What do you learn? | How to run, name, store and compare many training runs without confusion. |
| What do you need to know first? | Exercise 2 (DQN) or exercise 3 (PPO) of [`../README.md`](../README.md). |
| How long does it take? | One hour to read and run the local commands. One Slurm grid takes 15 to 50 minutes. |
| How do you know the code is right? | 39 tests. Each test checks one rule of the page. |
| What did it measure? | A PPO `clip_ratio` sweep on the SO-100 arm: 3 values x 3 seeds, on Slurm. A second sweep with a fixed learning rate explains the result. Section 13. |

**The one idea of the page.** An RL result from one run is an anecdote.
Run each setting several times with different seeds. Give each run a predictable folder. Then average.

```mermaid
flowchart LR
    CLI["Command line<br/>--clip_ratio 0.1 0.2 0.3<br/>--seed 0 10 20"] --> P["Parse<br/>eval, shortcuts,<br/>shorthands"]
    S["Script<br/>ExperimentGrid.add()"] --> G
    P --> G["ExperimentGrid<br/>3 x 3 = 9 experiments"]
    G --> M["Manifest<br/>_grids/TIME-NAME.json"]
    M --> L["Local backend<br/>one process after another"]
    M --> A["Slurm backend<br/>one array task each"]
    L --> E["run_entrypoint<br/>call_experiment(thunk)"]
    A --> E
    E --> D["Output directory<br/>config.json, progress.txt,<br/>pyt_save/model.pt"]
    D --> PL["Plot<br/>group by exp_name,<br/>mean ± std over seeds"]
```

The page runs the experiments in series on one machine (page §"Launching Multiple Experiments at Once").
Maxwell runs jobs through Slurm. Thus the Slurm backend is ours: one array task for each experiment.

---

## 2. Quick reference

Run every command from `reinforcement_learning`.
Start each Python command with `pixi run --frozen`. Plain `pixi run` stops on a network fetch on Maxwell.

| Concept | Plain words | Code | Page section |
|---|---|---|---|
| Algorithm as a function | One call trains one run. Each hyperparameter is a keyword argument. | [`algos.py:62`](algos.py) `ppo`, [`algos.py:163`](algos.py) `dqn` | Launching from Scripts |
| Launcher | `python -m experiments.run ALGO --flag VALUES`. | [`run.py:145`](run.py) `main` | Launching from the Command Line |
| Backend name | `ppo` and `ppo_pytorch` run PyTorch. `ppo_tf1` stops with a message. | [`run.py:57`](run.py) `resolve_algo` | Choosing PyTorch or Tensorflow |
| `--help` | Prints the signature and the docstring of the function. | [`run.py:155`](run.py) | Setting Hyperparameters |
| Flag = keyword argument | `--clip_ratio 0.1` becomes `ppo(clip_ratio=0.1)`. | [`run.py:73`](run.py) `parse_args`, [`run.py:121`](run.py) `check_kwargs` | Setting Hyperparameters |
| `eval()` of values | `"[32,32]"` becomes a list. `"torch.nn.Tanh"` becomes the class. | [`run.py:45`](run.py) `parse_value` | You Should Know (eval) |
| Dict values | `--ac_kwargs:hidden_sizes [64]` sets `ac_kwargs=dict(hidden_sizes=[64])`. | [`run_utils.py:86`](run_utils.py) `unflatten` | You Should Know (dict) |
| Several values | One experiment for each combination. | [`run_utils.py:303`](run_utils.py) `flat_variants` | Launching Multiple Experiments |
| Flag without value | `--dt` means `datestamp=True`. | [`run.py:91`](run.py) | Special Flags |
| `--env` | Becomes `env_fn = lambda: gymnasium.make(name)`. | [`run_utils.py:214`](run_utils.py) | Environment Flag |
| `--hid`, `--act` | Short names for `ac_kwargs:hidden_sizes`, `ac_kwargs:activation`. | [`run.py:30`](run.py) `SUBSTITUTIONS` | Shortcut Flags |
| `--cpu`, `--exp_name`, `--data_dir`, `--datestamp` | Config flags. One value each. They do not go to the algorithm. | [`run.py:38`](run.py) `RUN_KEYS`, [`run.py:115`](run.py) | Config Flags |
| Directory scheme | `data_dir/[date_]exp_name[suffix]/[date_time-]exp_name[suffix]_s[seed]`. | [`run_utils.py:70`](run_utils.py) `setup_logger_kwargs` | Where Results are Saved |
| Suffix | Shorthand + value for each parameter with several values. Never the seed. | [`run_utils.py:287`](run_utils.py) `variant_name` | How is Suffix Determined? |
| Shorthand | `--hid[h]` gives `h`. Else the first three letters: `clip_ratio` gives `cli`. | [`run.py:98`](run.py), [`run_utils.py:60`](run_utils.py) | How is Suffix Determined? |
| `ExperimentGrid` | `add(key, vals, shorthand, in_name)`, then `run(thunk, num_cpu, data_dir)`. | [`run_utils.py:231`](run_utils.py) | Using ExperimentGrid |
| `call_experiment` | Runs one thunk with a seed, a CPU budget and an output directory. | [`run_utils.py:191`](run_utils.py) | Using ExperimentGrid |
| Wait before launch | A 5 s countdown after the grid printout. | [`run_utils.py:357`](run_utils.py) | run_utils source |
| User defaults | `DEFAULT_DATA_DIR`, `FORCE_DATESTAMP`, `DEFAULT_SHORTHAND`, `WAIT_BEFORE_LAUNCH`. | [`user_config.py:14`](user_config.py) | Config Flags; run_utils source |
| Seeds | RL has high variance. Run several seeds. | `--seed 0 10 20` | Detailed Quickstart Guide |
| Output files | `config.json` for the record, `progress.txt` for the curves. | [`logx.py:31`](logx.py), [`logx.py:45`](logx.py) | Linked page "Experiment Outputs" |
| Plot over seeds | Same `exp_name` = one curve: the mean and a ±1 std band. | [`plot.py:83`](plot.py) `seed_average` | Linked page "Plotting Results" |
| Slurm array (ours) | One array task per experiment, all at the same time. | [`run_utils.py:398`](run_utils.py), [`../../slurms/rl_experiment_grid.sh`](../../slurms/rl_experiment_grid.sh) | Not on the page |

| Task | Command |
|---|---|
| Run the tests | `pixi run --frozen python -m pytest experiments/tests -q` |
| Read the arguments of PPO | `pixi run --frozen python -m experiments.run ppo --help` |
| Small local grid (4 runs, 2 min) | `pixi run --frozen python -m experiments.bench_dqn_cartpole --num_runs 1 --epochs 2` |
| PPO clip sweep on Slurm | Section 11, step 3. |
| Plot a grid | `pixi run --frozen python -m experiments.plot logs/experiments/2026-11-28_ppo_so100_clip_2m --smooth 10` |

---

## 3. Words

| Word | Meaning in this lesson |
|---|---|
| Thunk | The function that trains one run. Here `algos.ppo` or `algos.dqn`. The page uses this name. |
| Hyperparameter | One keyword argument of the thunk, for example `clip_ratio`. |
| Grid | All values of all hyperparameters. The launcher runs every combination. |
| Variant | One combination without the seed. All its seeds share one name. |
| Experiment | One variant with one seed. One experiment = one run = one output directory. |
| Shorthand | The short name of a hyperparameter in a directory name, for example `cli`. |
| Suffix | The part of a name after `exp_name`, for example `_cli0-1`. |
| Datestamp | The date and time in a directory name. `--dt` or `--datestamp` adds it. |
| Manifest | Our JSON file of all experiments of one grid. Each process reads one entry. |
| Backend | Where the experiments run: `local` (in series) or `slurm` (array, in parallel). |
| Epoch | One row of `progress.txt`. For PPO, one iteration of 2048 environment steps. |
| Seed | The start number of all random number generators of one run. |

---

## 4. Lesson 1: one run is one function call

**Plain words.** An algorithm is a plain Python function. You call it with keyword arguments. It trains, writes files and returns.

**Analogy.** A coffee machine with buttons. Each button is one keyword argument. One press makes one cup.

**Rule.** "Each algorithm is implemented as a python function" (page §"Launching from Scripts").
"If `kwarg` is a valid keyword arg [...] you can set values for it with the flag `--kwarg`" (page §"Setting Hyperparameters").

**Code.** [`algos.py:62`](algos.py) `ppo(...)` takes every key of [`../exercises/ex3_ppo_config.py`](../exercises/ex3_ppo_config.py) as a keyword argument.
It reuses `PPOAgent` of exercise 3 and `evaluate_policy` of [`../scripts/train_ppo.py:23`](../scripts/train_ppo.py).
[`run.py:121`](run.py) `check_kwargs` stops a launch if a flag is no argument of the function.

**Do.**

```bash
cd reinforcement_learning
source /etc/profile.d/modules.sh && module load maxwell pixi
pixi run --frozen python -m experiments.run ppo --help
pixi run --frozen python -m experiments.run ppo --no_such_flag 1
```

**Observe.** The first command prints `ppo(env_fn=None, ac_kwargs=None, seed=0, total_iterations=500, ...)`.
The second command prints `ppo() has no argument no_such_flag` and exits with status 2.

**Launch from a script.** Call the function. You get the same run without the command line:

```python
from experiments.algos import dqn
dqn(seed=0, epochs=2, ac_kwargs=dict(hidden_sizes=[64]), logger_kwargs=dict(output_dir="/tmp/dqn_s0"))
```

The test `test_dqn_thunk_called_directly` runs this call with 400 CartPole steps.

**Teach-back.** Why must a hyperparameter be a keyword argument, and not a constant inside the training loop?

**Gap check.** `scripts/train_ppo.py` reads `ex3_ppo_config.py` and takes no flags. Which file do you edit to change `clip_ratio` there? Which flag here?

---

## 5. Lesson 2: values pass through `eval()`

**Plain words.** The launcher gives each value text to Python's `eval()`. Thus a number becomes a number and a list becomes a list.

**Analogy.** A calculator that reads what you type. `2+2` gives `4`. A word it does not know stays a word.

**Rule.** "Values pass through `eval()` before being used" (page §"Setting Hyperparameters", You Should Know).
`--key:v1 value_1 --key:v2 value_2` equals `--key dict(v1=value_1, v2=value_2)` (same section).

**Code.** [`run.py:45`](run.py) `parse_value`. It imports `torch` only when the text names it.

| Text on the command line | Value in Python | Test |
|---|---|---|
| `0.1` | `0.1` (float) | `test_values_pass_through_eval` |
| `[32,32]` | `[32, 32]` (list) | same |
| `torch.nn.Tanh` | the class `torch.nn.Tanh` | used in section 7 |
| `dict(a=1)` | `{"a": 1}` | same |
| `CartPole-v1` | `"CartPole-v1"` (eval fails, the text stays) | same |
| `--ac_kwargs:hidden_sizes [64]` | `ac_kwargs={"hidden_sizes": [64]}` | `test_colon_keys_become_nested_dicts` |

**Brackets in the shell.** The page warns that zsh treats `[` and `]` as special.
Bash also reads `[32,32]` as a file pattern. Quote each bracket token: `"--hid[h]" "[32,32]"`.

**Safety.** `eval()` runs any Python text. Give the launcher only text that you wrote yourself.

**Teach-back.** You type `--lr 1e-3 0.001`. How many experiments start, and why does the launcher stop with an error?

**Gap check.** One test answers it: `test_two_variants_with_one_directory_are_an_error`. Both values give the same folder name.

---

## 6. Lesson 3: several values start every combination

**Plain words.** Give two values to one flag and three to another. The launcher starts 2 x 3 = 6 experiments.

**Analogy.** A menu with 2 sizes and 3 flavours has 6 different cups.

**Rule.** "An experiment for each possible combination of values will be launched" (page §"Launching Multiple Experiments at Once").
The page runs them "in series", because one run already uses the machine.

```mermaid
flowchart LR
    A["--clip_ratio 0.1 0.2 0.3"] --> X(("x"))
    B["--seed 0 10 20"] --> X
    C["--total_iterations 1000"] --> X
    X --> N["3 x 3 x 1 = 9 experiments<br/>3 variants (names)<br/>3 seeds each"]
```

**Code.** [`run_utils.py:303`](run_utils.py) `flat_variants` is `itertools.product` over the value lists.
The first key changes slowest, as in the original recursion.
[`run_utils.py:275`](run_utils.py) `print` shows "Variants, counting seeds" and "Variants, not counting seeds".

**Observe.** The submit of our grid printed this (job 26009180):

```text
 Variants, counting seeds:                9
 Variants, not counting seeds:            3
```

**A trap.** `ExperimentGrid.add("hid", [64, 64])` gives two values, 64 and 64.
One list value needs its own list: `add("hid", [[64, 64]])`. The test `test_a_single_list_value_needs_its_own_list` shows both.

**Teach-back.** A grid has 4 learning rates, 2 network sizes and 5 seeds. How many runs start? How many curves does the plot show?

**Gap check.** 40 runs and 8 curves. If you said 40 curves, read section 10 again.

---

## 7. Lesson 4: special flags

**Plain words.** A few flags are not hyperparameters. They choose the environment, the CPU budget, the name and the folder.

**Analogy.** On a parcel, the contents are the hyperparameters. The address label is the config flags.

**Rule.** Page §"Special Flags". Our parser follows the passes of `spinup/run.py` in this order:

```mermaid
flowchart TD
    T["Tokens after ALGO"] --> P1["1. --key starts a key.<br/>Each later token is a value, through eval()."]
    P1 --> P2["2. A key without values gets True."]
    P2 --> P3["3. --key[sh]: keep the shorthand sh."]
    P3 --> P4["4. Shortcuts: env, hid, act, cpu, dt<br/>become env_name, ac_kwargs:..., num_cpu, datestamp."]
    P4 --> P5["5. Config flags: num_cpu, data_dir, datestamp, exp_name<br/>(ours: backend, sbatch_args). One value each."]
    P5 --> P6["6. Check: each key is an argument of the thunk.<br/>Each env_name is in the Gymnasium registry."]
    P6 --> G["ExperimentGrid.add(key, values, shorthand)"]
```

| Flag | Becomes | Page | Here |
|---|---|---|---|
| `--env`, `--env_name` | `env_fn = lambda: gym.make(name)` | Environment Flag | [`run_utils.py:214`](run_utils.py). [`algos.py:35`](algos.py) registers `SO100Reach-v0`. |
| `--hid` | `ac_kwargs:hidden_sizes` | Shortcut Flags | [`run.py:30`](run.py) |
| `--act` | `ac_kwargs:activation` | Shortcut Flags | PPO and DQN rebuild their MLPs with it: [`algos.py:103`](algos.py), [`algos.py:194`](algos.py). |
| `--cpu`, `--num_cpu` | MPI processes on the page | Config Flags | Ours: torch threads and `--cpus-per-task`. No MPI. See below. |
| `--exp_name` | The base of all names. Default `cmd_` + algorithm. | Config Flags | [`run.py:115`](run.py) |
| `--data_dir` | The parent folder. Default `DEFAULT_DATA_DIR`. | Config Flags | Default `reinforcement_learning/logs/experiments` ([`user_config.py:14`](user_config.py)). |
| `--datestamp`, `--dt` | Date and time in the folder names. | Config Flags | [`run_utils.py:78`](run_utils.py) |

**`--cpu` here.** The page starts `num_cpu` MPI processes for one experiment.
This repository has no MPI. Here `--cpu N` sets `N` torch threads ([`run_utils.py:203`](run_utils.py)).
On Slurm it also sets `--cpus-per-task=N` ([`run_utils.py:398`](run_utils.py)). `--cpu auto` takes the CPUs that Slurm gives.
Measured on the login node `max-wng018`, one PPO iteration (2048 steps):

| Threads | Collect 2048 steps | Update | Evaluate 5 episodes | Total |
|---|---|---|---|---|
| 1 | 4.7 s | 0.54 s | 0.24 s | 5.4 s |
| 4 | 4.7 s | 0.27 s | 0.24 s | 5.2 s |

The collection loop takes 87 % of the time: MuJoCo steps and one policy call per step, on one core.
Thus 4 threads save only 4 %.
The parallelism comes from the array: 9 experiments run on 9 nodes at the same time.

**Teach-back.** Why does the page refuse two values for `--exp_name`?

**Gap check.** The name groups all runs of one grid. Two names would be two grids. Run two commands instead.

---

## 8. Lesson 5: where results are saved

**Plain words.** The folder name tells you the setting without opening a file. All seeds of one setting share one folder.

**Analogy.** A library shelf. The shelf label is the setting. Each book on the shelf is one seed.

**Rule.** Page §"Where Results are Saved":

```text
data_dir/[outer_prefix]exp_name[suffix]/[inner_prefix]exp_name[suffix]_s[seed]
```

"Suffixes [...] only include references to hyperparameters that differ across experiments, except for random seed" (page §"How is Suffix Determined?").

```mermaid
flowchart LR
    N["exp_name<br/>ppo_so100_clip_2m"] --> V["+ suffix: shorthand + value<br/>for each key with several values<br/>_cli0-1"]
    V --> O["outer folder<br/>[YYYY-MM-DD_]ppo_so100_clip_2m_cli0-1"]
    O --> I["inner folder<br/>[YYYY-MM-DD_HH-MM-SS-]ppo_so100_clip_2m_cli0-1_s10"]
    S["seed 10"] --> I
    I --> F["config.json<br/>progress.txt<br/>pyt_save/model.pt"]
```

**Code.** [`run_utils.py:70`](run_utils.py) `setup_logger_kwargs` builds the path. [`run_utils.py:287`](run_utils.py) `variant_name` builds the suffix.
[`run_utils.py:43`](run_utils.py) `valid_str` makes a value safe for a folder: `0.1` gives `0-1`, `[32,32]` gives `32-32`.
[`run_utils.py:60`](run_utils.py) `default_shorthand` takes 3 letters of each colon part, letters and digits only.

| Rule | Example | Test |
|---|---|---|
| User shorthand | `--hid[h] [300] [128,128]` gives `_h300`, `_h128-128` | `test_suffixes_of_the_page_example` |
| Automatic shorthand | `ac_kwargs:activation` gives `ac-act`, `clip_ratio` gives `cli` | `test_default_shorthand_matches_the_page` |
| A function value | `tf.nn.relu` gives `relu` (its `__name__`) | `test_suffixes_of_the_page_example` |
| One value | Not in the name. `in_name=True` forces it. | `test_in_name_and_empty_shorthand_as_in_the_bench_example` |
| Empty shorthand | `add("ac_kwargs:activation", [Tanh, ReLU], "")` gives `_tanh` | same |
| Boolean values | The shorthand appears only for `True` | `test_boolean_parameter_appears_only_when_true` |
| Seed | Never in the suffix. It ends the inner name: `_s10`. | `test_seed_never_enters_the_variant_name` |
| Datestamp | `2026-11-28_exp/2026-11-28_09-05-07-exp_s3` | `test_directory_without_and_with_datestamp` |

**Observe.** Our Slurm grid wrote these folders:

```text
logs/experiments/2026-11-28_ppo_so100_clip_2m_cli0-1/2026-11-28_15-42-54-ppo_so100_clip_2m_cli0-1_s0/
logs/experiments/2026-11-28_ppo_so100_clip_2m_cli0-1/2026-11-28_15-42-54-ppo_so100_clip_2m_cli0-1_s10/
logs/experiments/2026-11-28_ppo_so100_clip_2m_cli0-1/2026-11-28_15-42-54-ppo_so100_clip_2m_cli0-1_s20/
logs/experiments/2026-11-28_ppo_so100_clip_2m_cli0-2/...   (3 seeds)
logs/experiments/2026-11-28_ppo_so100_clip_2m_cli0-3/...   (3 seeds)
```

**Three small differences inside the page.**

| Place | Text | We follow |
|---|---|---|
| Quickstart | `..._h32-32_seed10` | §"Where Results are Saved": `_s[seed]`. The source code also writes `_s`. |
| Quickstart | `YY-MM-DD` | The source code: `%Y-%m-%d`, a 4-digit year. |
| run_utils docs | `YY-MM-DD_HH-MM-SS_exp_name` | The page and the source: a `-` before `exp_name`. |

**One clock (ours).** Spinning Up stamps each run when it starts. A Slurm task can start hours later, or after midnight.
Then its seeds would land in two folders. Thus one grid takes its time once, at submit ([`run_utils.py:311`](run_utils.py) `experiments`).

**Teach-back.** You run `--clip_ratio 0.1 0.2 --seed 0 1` without `--dt` two times. What happens to the first results?

**Gap check.** The second grid writes into the same 4 folders. The logger writes a new `progress.txt` ([`logx.py:52`](logx.py)). Use `--dt` to keep both.

---

## 9. Lesson 6: `ExperimentGrid` from a script

**Plain words.** A script builds the same grid with `add()` lines. It is easier to keep and to review than a long command.

**Analogy.** A recipe card in place of a spoken order.

**Rule.** `eg.add(param_name, values, shorthand, in_name)` and `eg.run(thunk, **run_kwargs)` (page §"Using ExperimentGrid").
"`spinup.run` uses an `ExperimentGrid` under the hood". Here too: [`run.py:138`](run.py) `build_grid`.

**Code.** [`bench_dqn_cartpole.py:26`](bench_dqn_cartpole.py) copies the page example `bench_ppo_cartpole.py`, line for line, for DQN:

```python
eg = ExperimentGrid(name="dqn-pyt-bench")
eg.add("env_name", "CartPole-v1", "", True)          # in_name=True, empty shorthand
eg.add("seed", [10 * i for i in range(args.num_runs)])
eg.add("epochs", args.epochs)
eg.add("steps_per_epoch", 1000)
eg.add("ac_kwargs:hidden_sizes", [(32,), (64, 64)], "hid")
eg.add("ac_kwargs:activation", [torch.nn.Tanh, torch.nn.ReLU], "")
eg.run(dqn, num_cpu=args.cpu, data_dir=args.data_dir, backend=args.backend)
```

**Do.**

```bash
cd reinforcement_learning
source /etc/profile.d/modules.sh && module load maxwell pixi
pixi run --frozen python -m experiments.bench_dqn_cartpole --num_runs 1 --epochs 1
```

**Observe.** 4 experiments in 33 s on the login node. The names follow the page pattern:

```text
dqn-pyt-bench_cartpole-v1_hid32_relu        dqn-pyt-bench_cartpole-v1_hid32_tanh
dqn-pyt-bench_cartpole-v1_hid64-64_relu     dqn-pyt-bench_cartpole-v1_hid64-64_tanh
```

**`call_experiment`.** [`run_utils.py:191`](run_utils.py) runs one experiment. It sets the seed and the output directory.
It turns `env_name` into `env_fn`. It writes every argument, defaults included, to `config.json`.
At the end it prints the plot command, as Spinning Up does.

**One fresh process per experiment.** Spinning Up starts each experiment in a new process, "to avoid leaking state between successive experiments".
Ours does the same: [`run_entrypoint.py:19`](run_entrypoint.py). A thunk must be a module-level function, because a new process imports it.
A lambda stops with an error ([`run_utils.py:107`](run_utils.py) `callable_ref`).

**Teach-back.** Why does the page say that you cannot use `hid` in `ExperimentGrid`?

**Gap check.** Shortcuts belong to the command-line parser. `add()` takes the true key: `ac_kwargs:hidden_sizes`.

---

## 10. Lesson 7: seeds

**Plain words.** A seed fixes all random numbers of one run. Another seed gives another run of the same setting.
The spread between seeds shows how much of a difference is luck.

**Analogy.** Three dice throws tell you more about a die than one throw.

**Rule.** "RL algorithms have high variance, so try multiple seeds" (page §"Detailed Quickstart Guide").
The seed never enters the suffix. "Results for similar experiments [...] are grouped in the same folder" (page §"How is Suffix Determined?").

**Code.** `call_experiment` passes `seed` to the thunk. The thunk calls `rl.common.set_seed` ([`algos.py:90`](algos.py)).
`progress.txt` of each seed lands in its own `_s[seed]` folder. The plot groups by `exp_name` (section 12).

**Observe: the same seed on another CPU.** Grids 26009134 and 26009180 used the same seeds and code.
The first 400 rows of `AverageEpRet` must then be equal. We compared all 9 pairs:

| Pair | Nodes (grid 26009134 / grid 26009180) | First 400 rows |
|---|---|---|
| 6 pairs | AMD EPYC 9554 or 7402 on both sides | Equal, bit for bit |
| `cli0-1 s20`, `cli0-2 s0`, `cli0-2 s10` | Intel E5-2640 v4 / AMD EPYC 7402 or 9554 | Equal at row 1. Then they drift: up to 3.6 return. |

Float rounding differs between CPU types. RL feeds each small difference back into the data that it collects.
Thus one seed is reproducible on one CPU type only. This is one more reason for several seeds.
`--sbatch_args "--constraint=EPYC"` keeps a grid on one CPU vendor.

**Teach-back.** Clip 0.1 ends at 49.5 and clip 0.2 at 45.2, with 3 seeds each. Is clip 0.1 better? What else do you need?

**Gap check.** You need the spread: ±1.4 and ±0.6 (section 13). The gap of 4.3 is larger than both. With one seed, you could not tell.

---

## 11. Lesson 8: the Slurm backend (ours)

**Plain words.** The launcher writes the grid to a JSON file. Then it submits one Slurm array.
Array task `i` runs experiment `i` of the file.

**Analogy.** A teacher gives a numbered worksheet to each student. All students work at the same time.

```mermaid
sequenceDiagram
    participant U as You (login node)
    participant R as experiments.run
    participant S as Slurm
    participant T as Array task i (compute node)
    U->>R: ppo --clip_ratio 0.1 0.2 0.3 --seed 0 10 20 --backend slurm
    R->>R: grid: 9 experiments, one clock
    R->>R: write _grids/2026-11-28_15-42-54-ppo_so100_clip_2m.json
    R->>S: sbatch --array=0-8 --cpus-per-task=1 --export=ALL,MANIFEST=... rl_experiment_grid.sh
    S-->>U: Submitted batch job 26009180
    S->>T: SLURM_ARRAY_TASK_ID=i
    T->>T: pixi shell-hook --frozen, then python -m experiments.run_entrypoint MANIFEST i
    T->>T: call_experiment(experiment i): config.json, progress.txt, model.pt
```

**Code.** [`run_utils.py:371`](run_utils.py) `write_manifest`, [`run_utils.py:398`](run_utils.py) `sbatch_command`.
The job script [`../../slurms/rl_experiment_grid.sh`](../../slurms/rl_experiment_grid.sh) follows `course_rl.sh`.
It activates pixi without a re-solve and runs [`run_entrypoint.py:19`](run_entrypoint.py). The CPU partition `maxcpu` is the default.
A GPU thunk needs `--sbatch_args "--partition=maxgpu --constraint=A100|L40S|H100|H200"`. Our two thunks run on the CPU.

**Do.**

1. Load the environment.

    ```bash
    cd reinforcement_learning
    source /etc/profile.d/modules.sh && module load maxwell pixi
    ```

2. Run a two-task smoke grid. Each task takes 10 s.

    ```bash
    pixi run --frozen python -m experiments.run ppo --exp_name slurm_smoke --clip_ratio 0.1 0.3 \
        --total_iterations 2 --n_steps 256 --mini_batch_size 128 --backend slurm --sbatch_args "--time=00:15:00"
    ```

3. Run the full sweep of section 13. It submits 9 tasks of about 35 minutes.

    ```bash
    pixi run --frozen python -m experiments.run ppo --exp_name ppo_so100_clip_2m \
        --clip_ratio 0.1 0.2 0.3 --seed 0 10 20 --total_iterations 1000 --cpu 1 --dt \
        --backend slurm --sbatch_args "--time=03:00:00"
    ```

4. Watch the array. Replace the number with the job id that step 3 printed.

    ```bash
    squeue -j 26009180
    tail -f logs/rl_grid_26009180_0.out
    ```

`--sbatch_args` takes the next token as it is, also when it starts with `--` ([`run.py:79`](run.py)).

**Observe.**

| Array job | Grid | Tasks | Result | Time per task |
|---|---|---|---|---|
| 26009123 | `slurm_smoke`, 2 iterations | 2 | COMPLETED, exit 0 | 8 to 10 s |
| 26009134 | `ppo_so100_clip`, 400 iterations, 0.82M steps | 9 | 9 COMPLETED, exit 0 | 12.7 to 29.3 min |
| 26009180 | `ppo_so100_clip_2m`, 1000 iterations, 2.05M steps | 9 | 9 COMPLETED, exit 0 | 31.8 to 48.9 min |
| 26012920 | `ppo_so100_clip_fixedlr`, 489 iterations, 1.0M steps, EPYC only | 9 | 9 COMPLETED, exit 0 | 15.5 to 23.6 min |

The Intel E5-2640 v4 nodes needed 4.4 s per iteration. The AMD EPYC nodes needed 1.9 to 2.9 s.

**Teach-back.** The page runs experiments in series. Why is parallel correct on Slurm, and not on one laptop?

**Gap check.** One run already fills one machine (page). On Slurm each task gets its own node. Nine tasks do not share one CPU.

---

## 12. Lesson 9: plot the mean over seeds

**Plain words.** All runs with the same `exp_name` form one curve. The line is their mean. The band is ±1 standard deviation.

**Analogy.** A weather forecast: one line for the expected value, a band for the spread.

**Rule.** The plotter averages "across all results that share an `exp_name`" (linked page "Plotting Results", `--count`).
`Performance` means `AverageTestEpRet` for off-policy and `AverageEpRet` for on-policy algorithms (same page).
Ours: `AverageTestEpRet` when a run logs it, else `AverageEpRet`. Our PPO logs both. Thus give `--value AverageEpRet` for the page choice.

**Code.** [`plot.py:51`](plot.py) `find_runs` finds each `progress.txt` and reads `exp_name` from `config.json`.
[`plot.py:83`](plot.py) `seed_average` stacks the seeds. It interpolates different x grids onto one grid (ours).
[`plot.py:70`](plot.py) `smooth` is the symmetric moving average of the Spinning Up plotter.
[`plot.py:122`](plot.py) `final_values` takes the mean of the last `--last` raw rows of each seed (ours).
A path prefix finds all matching folders: `logs/experiments/2026-11-28_ppo_so100_clip_2m` finds `_cli0-1`, `_cli0-2`, `_cli0-3`.

**Do.**

```bash
cd reinforcement_learning
source /etc/profile.d/modules.sh && module load maxwell pixi
pixi run --frozen python -m experiments.plot logs/experiments/2026-11-28_ppo_so100_clip_2m \
    --value AverageEpRet TestEETrackingError --smooth 10 --last 10 \
    --legend "clip 0.1" "clip 0.2" "clip 0.3" \
    --out experiments/figures/ppo_so100_clip_2m.png --summary experiments/figures/ppo_so100_clip_2m_summary.csv
```

Add `--count` to see each seed as its own line.

**Teach-back.** Why does the plot read `exp_name` from `config.json`, and not the seed from the folder?

**Gap check.** The seed must not split a curve. `exp_name` holds the variant without the seed, thus it groups the seeds.

---

## 13. Observe: the PPO `clip_ratio` sweep on the SO-100 arm

**Question.** The PPO paper (Schulman et al. 2017, [arXiv 1707.06347](https://arxiv.org/abs/1707.06347), Table 1) compares clip $\epsilon$ = 0.1, 0.2, 0.3.
It reports average normalized scores 0.76, 0.82 and 0.70: 7 MuJoCo tasks, 3 seeds, 1M steps.
What does the same sweep do on our arm task? The digest of the paper is [`third_party/_digests/ppo.md`](../../third_party/_digests/ppo.md).

**Setup.** `algos.ppo`, all defaults of [`ex3_ppo_config.py`](../exercises/ex3_ppo_config.py), except `clip_ratio` and `total_iterations`.
One iteration = 2048 steps = 68 episodes of 30 steps. `AverageEpRet` is the mean training return of these episodes.
`TestEETrackingError` is the end-effector error in metres, after 5 deterministic test episodes.

![PPO clip sweep, 2.05M steps](figures/ppo_so100_clip_2m.png)

Figure: Slurm array 26009180. Mean of 3 seeds (0, 10, 20), band ±1 std, moving average over 10 iterations.

| `clip_ratio` | `AverageEpRet` at 1.0M steps | Test error at 1.0M steps | `AverageEpRet` at 2.05M steps | Test error at 2.05M steps |
|---|---|---|---|---|
| 0.1 | **41.8 ± 0.8** | 11.5 ± 3.1 mm | **49.5 ± 1.4** | 10.8 ± 1.2 mm |
| 0.2 | 33.4 ± 0.8 | **10.9 ± 2.6 mm** | 45.2 ± 0.6 | **8.3 ± 0.8 mm** |
| 0.3 | 8.5 ± 0.4 | 60.5 ± 7.6 mm | 12.8 ± 0.4 | 59.2 ± 14.0 mm |

Each value: mean ± std over 3 seeds. Each seed: the mean of 10 iterations, 480 to 489 (1,001,472 steps) or 991 to 1000.
The 400-iteration grid 26009134 gives the same order at 0.82M steps: 40.2, 29.6, 7.6 ([`figures/ppo_so100_clip_400it.png`](figures/ppo_so100_clip_400it.png)).

**What the numbers say.**

| Finding | Evidence |
|---|---|
| Clip 0.3 is the worst, as in the paper. | 8.5 against 33 to 42 at 1M steps. The test error stays near 6 cm. |
| Clip 0.1 and 0.2 change places for the training return. | The paper ranks 0.2 first. Here 0.1 has the higher training return. |
| For the tracking error, 0.2 and 0.1 are equal within one std at 1M steps. | 10.9 ± 2.6 mm against 11.5 ± 3.1 mm. At 2.05M steps 0.2 leads: 8.3 against 10.8 mm. |
| The seeds agree closely. | All stds of `AverageEpRet` are below 1.4. |

**Why clip 0.3 fails here: the learning rate.** This PPO adapts its learning rate to the KL divergence.
[`ex3_ppo.py:142`](../exercises/ex3_ppo.py) `adjust_learning_rate` divides the rate by 1.5 when KL > 2 x `target_kl` (0.01). The floor is 1e-5.

| `clip_ratio` | Mean learning rate, iterations 1 to 50 | Iterations at the floor 1e-5 | Final action std |
|---|---|---|---|
| 0.1 | 9.9e-4 | 1 % | 0.05 |
| 0.2 | 4.3e-4 | 1 % | 0.07 |
| 0.3 | 5.2e-5 | 67 % | 0.26 |

A wide clip lets one update move the policy far. The KL rule then cuts the learning rate to the floor. The policy stops improving and stays noisy.
The ablation below holds the learning rate fixed. It tests this explanation.

**Ablation: fix the learning rate.** Array 26012920 repeats the sweep with `--learning_rate 1e-3 --target_kl 1e9`.
With this KL target the rule never lowers the rate. Thus it stays at the cap 1e-3. 489 iterations = 1,001,472 steps, the paper budget.
`--sbatch_args "--time=01:30:00 --constraint=EPYC"` kept all 9 tasks on AMD nodes (section 10).

```bash
pixi run --frozen python -m experiments.run ppo --exp_name ppo_so100_clip_fixedlr \
    --clip_ratio 0.1 0.2 0.3 --seed 0 10 20 --total_iterations 489 --learning_rate 1e-3 --target_kl 1e9 \
    --cpu 1 --dt --backend slurm --sbatch_args "--time=01:30:00 --constraint=EPYC"
```

![PPO clip sweep with a fixed learning rate](figures/ppo_so100_clip_fixedlr.png)

| `clip_ratio` | `AverageEpRet` at 1.0M, KL-adaptive rate | `AverageEpRet` at 1.0M, fixed rate 1e-3 | Test error at 1.0M, fixed rate | Mean KL, last 100 iterations, fixed rate |
|---|---|---|---|---|
| 0.1 | 41.8 ± 0.8 | 42.7 ± 1.1 | **15.3 ± 2.1 mm** | 0.10 |
| 0.2 | 33.4 ± 0.8 | **44.8 ± 1.7** | 16.0 ± 5.4 mm | 0.36 |
| 0.3 | 8.5 ± 0.4 | 43.3 ± 4.4 | 20.8 ± 9.3 mm | 14.6 |

| Finding | Evidence |
|---|---|
| The learning-rate rule caused the failure of clip 0.3. | With a fixed rate, clip 0.3 reaches 43.3, not 8.5. |
| With a fixed rate, the order is close to the paper: 0.2 first. | 44.8 against 43.3 and 42.7. The gaps are smaller than 2 std of clip 0.3. |
| A wide clip learns fast and then becomes unstable. | Clip 0.3 leads until 0.7M steps. Near 0.8M its band widens and its test error jumps. |
| The clip does not bound the KL divergence. | The mean KL grows from 0.10 (clip 0.1) to 14.6 (clip 0.3). |
| The adaptive rate gives the best tracking error. | 10.9 to 11.5 mm (adaptive, clip 0.1 and 0.2) against 15.3 to 20.8 mm (fixed). |

**One lesson for the robot learner.** A hyperparameter does not act alone. Here `clip_ratio` acts through the KL rule of the learning rate.
A sweep over one flag can thus measure another part of the algorithm. An ablation over a second flag finds out which part.

**Differences from the paper (do not compare the numbers one to one).**

| Item | Paper (Table 1) | Here |
|---|---|---|
| Tasks | 7 MuJoCo tasks, normalized score | 1 task, SO-100 reach, raw return and error |
| Learning rate | Adam 3e-4 (Table 3) | KL-adaptive, 1e-5 to 1e-3 ([`ex3_ppo.py:142`](../exercises/ex3_ppo.py)) |
| Network | 2 x 64, tanh | [256, 128, 128], ReLU |
| Value loss | Not clipped | Clipped with `clip_ratio` too ([`ex3_ppo.py:192`](../exercises/ex3_ppo.py)) |
| Value-loss weight | Not needed: separate networks (p. 6) | 0.01, applied at [`ex3_ppo.py:198`](../exercises/ex3_ppo.py) |
| Minibatch, epochs | 64, 10 | 1024, 10 |
| Entropy bonus | 0 for MuJoCo (p. 6) | 0.005 |
| Metric | Mean of the last 100 episodes | Mean of the last 10 iterations (680 episodes) |

---

## 14. User defaults and the "Extra" section of the page

| Name | Default here | Effect | Origin |
|---|---|---|---|
| `DEFAULT_DATA_DIR` | `reinforcement_learning/logs/experiments` | Parent folder without `--data_dir`. `logs/` is in `.gitignore`. | Page, Config Flags |
| `FORCE_DATESTAMP` | `False` | `True` acts as `--dt` on every run. | Page, Quickstart |
| `DEFAULT_SHORTHAND` | `True` | `False`: a key without a user shorthand appears with its full name. | run_utils docs, `add()` |
| `WAIT_BEFORE_LAUNCH` | `5` | Seconds of countdown after the grid printout. Ctrl+C stops the launch. | run_utils source, `ExperimentGrid.run` |
| `DEFAULT_BACKEND` | `pytorch` for `dqn` and `ppo` | `ALGO` without a suffix runs this backend. | Page, Choosing PyTorch or Tensorflow |

All five are in [`user_config.py`](user_config.py). The countdown printout looks like this:

```text
Launch delayed to give you a few seconds to review your experiments.
Press Ctrl+C to stop. Set WAIT_BEFORE_LAUNCH in experiments/user_config.py.
Launching in 5 s Launching in 4 s ...
```

**Extra (page).** Each Spinning Up algorithm file has a small command line of its own. The page calls it "vestigial".
Here the same holds for `scripts/train_ppo.py` and `scripts/train_dqn.py`: they take no flags. Use `experiments.run` for grids.

---

## 15. What is from the page and what is ours

| Item | Origin |
|---|---|
| Thunk with keyword arguments, `--help`, flag = keyword argument | Page |
| `eval()` of values, `--key:sub` dict values, flag without value = `True` | Page and `spinup/run.py` |
| Shortcuts `env`, `hid`, `act`, `cpu`, `dt` and the config flags | Page |
| Directory scheme, suffix, shorthand rules, `valid_str`, boolean rule | Page and the linked run_utils source |
| `ExperimentGrid.add/run/variants/variant_name`, `call_experiment` | Page and run_utils docs. Re-written, same behaviour. |
| One process per experiment | run_utils docs (`run_entrypoint.py`) |
| `config.json`, `progress.txt`, `pyt_save/model.pt` | Linked page "Experiment Outputs" |
| Prefix autocomplete, `--count`, `--smooth`, `--select`, `--exclude`, `--legend` | Linked page "Plotting Results" |
| Slurm backend, manifest, `--backend`, `--sbatch_args` | Ours |
| `--cpu` = torch threads and `--cpus-per-task` (no MPI) | Ours |
| One clock per grid | Ours |
| Check of unknown flags before the launch, check of duplicate folders | Ours |
| `--last`, `--summary`, interpolation of unequal x grids | Ours |
| `SO100Reach-v0` registration, the `ppo` and `dqn` thunks | Ours. The learners are exercises 2 and 3. |
| Not here | TensorFlow, MPI, the `test_policy` viewer, a thunk given as a string |

---

## 16. Exercise status of `reinforcement_learning/`

The thunks build on exercises 2 and 3. Their state on 2026-11-28:

| Exercise | State | Effect on this lesson |
|---|---|---|
| 1, `ex1_mdp.py` | 7 open blocks raise `NotImplementedError` (lines 68 to 223). | No thunk. |
| 2, `ex2_dqn.py` | Code under all 4 TODO comments. `ex2_dqn_config.py` keeps its TODO marks on the 4 values to tune. | `algos.dqn` uses it. Test passes. |
| 3, `ex3_ppo.py` | Code under all 6 TODO comments. | `algos.ppo` uses it. 27 Slurm runs trained it. |
| 4, `ex4_sac.py` | Code under all 7 TODO comments. | No thunk yet. A `sac` thunk would follow `algos.ppo`. |

`pixi run --frozen rl-smoke-a` printed `OK ex1/ex2: 48 (4,) float`. `rl-smoke-b` printed `OK ex3/ex4: (19,)` and one reward.

---

## 17. Verification

| Check | Command | Result on 2026-11-28 |
|---|---|---|
| Tests | `pixi run --frozen python -m pytest experiments/tests -q` | 39 passed in 8 to 26 s. |
| Page copy | `defuddle parse URL --md` against `third_party/_web/spinningup_running.md` | Identical. |
| Local grid | `pixi run --frozen python -m experiments.bench_dqn_cartpole --num_runs 1 --epochs 1` | 4 runs, 4 `progress.txt`, 33 s. |
| Slurm smoke | Section 11, step 2 | Array 26009123: 2 of 2 COMPLETED. |
| Slurm sweep | Section 11, step 3 | Arrays 26009134 and 26009180: 18 of 18 COMPLETED. |
| Ablation | Section 13, fixed learning rate | Array 26012920: 9 of 9 COMPLETED. |
| Figures | Section 12 | `figures/ppo_so100_clip_2m.png`, `figures/ppo_so100_clip_400it.png`, `figures/ppo_so100_clip_fixedlr.png` |
| Final numbers | `figures/*_summary.csv` | The tables of section 13. |
| Not tested | MPI, TensorFlow, a GPU thunk on Slurm. | Our thunks run on the CPU. |
