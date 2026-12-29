# Let a language model plan the trainings, and check if it helps

## Overview

A training has settings that nobody can compute in advance. Examples are the learning rate and the size of the network.
A person usually tries some values, reads the results, thinks, and tries again.
Here an agent does this work. A language model reads the results, writes notes, and plans the next trainings.
The rest of the loop is a program. It starts the trainings on all GPUs, lets each policy play, and hands the results back.

![The loop of the training agent](assets/flow_training-agent.png)

*Read from left to right. The dashed arrow is the way back: the results of one round are the input of the next plan.*

The policy that I train steers a simulated robot. The robot pushes a T-shaped block onto a target
([PushT](https://github.com/huggingface/gym-pusht)). The policy learns from
[206 demonstrations of a person](https://huggingface.co/datasets/lerobot/pusht_keypoints) with [flow matching](https://arxiv.org/abs/2210.02747).
One training takes less than a minute on an H200. So I can repeat every experiment often enough to separate skill from luck.

I built this folder as a circle: a question, a guess, an experiment, a result, and the next question.
I wrote the guesses and the script that judges them before I started the runs.

### 1. How much of a result is luck?

Two trainings with the same recipe differ in their random numbers. If luck changes a result by 10 games, a gain of 5 games means nothing.
My guess: the same recipe differs by about 10 won games of 100.
The experiment trains one recipe 16 times. Only the seed changes. Each policy plays 100 games, and later 500 other games.

<!-- table:luck -->
| Games for each training | Trainings | Mean | Worst | Best | Standard deviation |
| --- | --- | --- | --- | --- | --- |
| 100 | 16 | 67.2 % | 57 % | 73 % | 4.0 points |
| 500 | 16 | 69.9 % | 66 % | 73 % | 1.7 points |
<!-- end:luck -->

The best and the worst of 16 equal trainings differ by 16 games of 100. Two typical ones differ by about 4 or 5 games.
Few games cause most of this. A policy that wins 70 % would spread by 4.6 points in 100 games, even without any change in the training.
So a search with 100 games cannot see small gains. For the final judgment I use 500 games and 3 seeds.

### 2. Who plans better trainings?

Three planners search the same 12 settings of [`recipe.py`](recipe.py). Each search has 4 rounds with 6 trainings.

| Planner | How it plans |
| --- | --- |
| Random | It draws every setting by chance. It ignores the results. |
| Optuna (TPE) | [Optuna](https://github.com/optuna/optuna) counts which values the good trainings had, and draws near them. |
| Language model | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) reads the table of all results and its own notes. It gives a reason for each training. |

My guess: the language model wins, because it knows typical values from text that it has read. Optuna starts with no knowledge.
With 24 trainings, Optuna has little time to learn.

The table shows the most games that a training has won so far, after each round. It is the mean of all searches.

<!-- table:rounds -->
| Who plans | Searches | Round 1 | Round 2 | Round 3 | Round 4 |
| --- | --- | --- | --- | --- | --- |
| Random | 8 | 25 | 28 | 43 | 49 |
| Optuna (TPE) | 8 | 28 | 42 | 61 | 78 |
| Language model | 8 | 40 | 62 | 74 | 84 |
| Language model, repaired | 8 | 41 | 60 | 68 | 72 |
<!-- end:rounds -->

The language model leads after every round. It is ahead already in round 1, before it has seen a single result.
Optuna starts near the random planner and catches up: after round 4 it is 6 games behind.
The last row belongs to a second run of the language model. Section 5 explains it.

The notes show how the model decides. In one search, a training won 88 games, the most of that search.
The model did not choose it: "it is a one-seed result and the stated seed-to-seed noise is about 10 wins".
It had trained another recipe three times, with 85, 83 and 83 won games. It chose that one.
With new seeds this recipe won 82 %. All plans and notes are in [`results/searches.json`](results/searches.json).

### 3. Is the best training of a search really that good?

The best of 24 noisy results is partly the luckiest one. So the number from the search promises too much.
Each search names one recipe. I train this recipe again with 3 new seeds, and each policy plays 500 games that no search has seen.
My guess: all planners lose games here, and the order stays the same.

<!-- table:final -->
| Who plans | In the search, 100 games | New seeds, new games | Worst and best search | p against random | p against Optuna |
| --- | --- | --- | --- | --- | --- |
| Random | 49 % | **44.3 %** | 22.1 to 69.9 % |  | 0.032 |
| Optuna (TPE) | 78 % | **67.9 %** | 21.1 to 84.1 % | 0.032 |  |
| Language model | 83 % | **79.6 %** | 71.7 to 83.3 % | < 0.001 | 0.095 |
| Language model, repaired | 69 % | **69.1 %** | 8.0 to 86.7 % | 0.052 | 0.909 |
| Language model, all 16 searches | 76 % | **74.3 %** | 8.0 to 86.7 % | 0.002 | 0.506 |
<!-- end:final -->

![Won games during the search and with new seeds](assets/planners.png)

*Left: the best training so far, mean of 8 searches. Right: each dot is one search, and each line is the mean of its group. The number under each name is this mean.*

`p` comes from an exact permutation test. It exchanges the names of the planners in all possible ways.
`p` is the share of exchanges with a difference at least as large. Below 0.05, chance alone is an unlikely reason.

Look at the first three rows. All three planners lose games with new seeds, and the order stays the same.
The language model beats the random planner. Its lead over Optuna is 12 points, but `p` is 0.095.
Eight searches are too few to rule out chance. So I ran eight more, and the lead is gone: section 5 tells what happened.

Optuna has bad cases. Its worst search wins only 21 %.
The reason is in the training curves. In 3 of the 24 final trainings of Optuna, the loss jumped and did not recover.
In one of them it rose from 0.09 to 3.2 within 1,000 steps. These three policies won no game.
Two final trainings of the random planner failed in the same way, and none of the language model.
Each of these recipes had won games in its search, where it ran with one seed only.

### 4. What does the plan cost?

<!-- table:cost -->
| Who plans | Time to plan, one search | Tokens written | Refused recipes, all searches |
| --- | --- | --- | --- |
| Random | 0 s | 0 | 0 |
| Optuna (TPE) | 0 s | 0 | 0 |
| Language model | 1820 s | 80,210 | 0 |
| Language model, repaired | 1321 s | 69,072 | 0 |
<!-- end:cost -->

The language model may write a recipe that is not allowed. [`recipe.py`](recipe.py) checks each recipe before a training starts.
A refused recipe goes back to the model with the reason. In 16 searches the model wrote no such recipe.

The model thinks for 22 to 30 minutes in one search, while 8 searches share one GPU. The trainings of the same search take 5 minutes.
So the plan takes most of the time here. With trainings of several hours, 30 minutes of planning would hardly count.

### 5. A ninth search fails. Does the repair help?

I tested this page from an empty home folder, with one search of Optuna and one of the language model.
Optuna repeated its numbers exactly, in all 27 trainings. The language model planned other trainings than before, with the same seed.
Its best training won 67 of 100 games. But the recipe that it named at the end won 6, 4 and 1 of 500 games.

The raw answer shows the reason. The model first wrote why it chooses, and then the number of the training.
The text had a limit of 600 characters. It stopped in the middle of a sentence: "Because seed/eval noise is ~".
The model finished this sentence in the next field, and wrote 10. Training 10 had won no game.
The raw data is in [`results/newcomer.json`](results/newcomer.json).

Three of the first eight searches also hit this limit. They named a good training, but by luck.
The repair is small: the model gives all numbers first, and writes its reasons after them. A test now checks this order.

To judge the repair, I ran eight new searches of the language model.
My guess, written before the run: the mean stays near 80 %, and no search ends below 60 %.

Both parts were wrong. No answer was cut any more, so the repair does its work.
But the mean is 69.1 %, and two searches end at 51 % and 8 %. The other six win 76 to 87 %, like the first run.
All 16 searches together win 74.3 %. That is better than the random planner (`p` = 0.002). A lead over Optuna is not proven (`p` = 0.506).
The first eight searches had no bad case. So eight searches were too few to see that such cases exist.

### 6. Why did one search fail?

The worst search tried 24 recipes. In 22 of them, the network was small: 2 layers with 256 numbers each.
My first guess was that this network is the only reason. A test refuted it: with a larger network, the failed recipe won no game at all.

So [`exchange.py`](exchange.py) takes the failed recipe and the best recipe of the eight searches. It exchanges their settings, one part at a time.
Each number is the mean of 3 trainings with 500 games each.

<!-- table:exchange -->
| Exchanged | Value in the failed recipe | Value in the good recipe | Failed recipe with the good value | Good recipe with the failed value |
| --- | --- | --- | --- | --- |
| nothing |  |  | 8.0 % | 86.7 % |
| learning rate | 0.003 | 0.001 | 4.7 % | 88.6 % |
| batch | 1024 | 2048 | 11.5 % | 79.3 % |
| network | 256 x 2 | 512 x 4 | 0.0 % | 29.9 % |
| dropout | 0.2 | 0.1 | 13.3 % | 82.7 % |
| noise | 0.05 | 0.02 | 7.8 % | 84.2 % |
| horizon | 16 | 8 | 16.2 % | 81.6 % |
| execute | 8 | 2 | 7.3 % | 76.4 % |
| network and learning rate | 256 x 2, 0.003 | 512 x 4, 0.001 | 48.9 % | 42.7 % |
<!-- end:exchange -->

Read the last column first. The good recipe forgives most changes. Only the small network costs much: 86.7 % becomes 29.9 %.

Now read the column before it. No single good setting saves the failed recipe, and the best of them reaches 16.2 %.
The larger network alone makes it worse. With the learning rate of 0.003 its loss ends between 0.4 and 2.2. The good recipe ends at 0.04.
The larger network and the lower learning rate together win 48.9 %.

This is a trap for a planner that changes one thing at a time. The search tried a larger network twice, both times with weak other settings.
It won 3 and 6 of 100 games, so the model wrote: "small 256/depth-2 still suffices". From there, no single step led out.

### 7. The next question

A planner should also try recipes that are far from its best one, and change several settings together.
It should test its best recipes with several seeds before it chooses. A recipe can work with one seed and fail with the next.
A limit on the size of the gradient could stop the jump of the loss. [`train.py`](train.py) has no such limit yet.
The next experiment gives all three planners these changes. My guess: Optuna gains the most, because it lost the most to failed trainings.

## Core Architecture

| File | Task |
| --- | --- |
| [`recipe.py`](recipe.py) | the 12 settings, their allowed values, and the check |
| [`policy.py`](policy.py) | the network, the loss of flow matching, and the way from noise to actions |
| [`games.py`](games.py) | the simulated games, many at the same time |
| [`train.py`](train.py) | one training and its games, one `result.json` |
| [`searchers.py`](searchers.py) | the three planners |
| [`search.py`](search.py) | the loop: plan, train on free GPUs, read the results |
| [`luck.py`](luck.py) | the experiment of section 1 |
| [`exchange.py`](exchange.py) | the experiment of section 6 |
| [`report.py`](report.py) | the tables of this page from `results/` |

The agent has no access to a shell. It can only fill in the settings of a recipe.
It may think for 16,000 tokens before each plan.
The server [vLLM](https://github.com/vllm-project/vllm) runs the model on the same machine. No data leaves it.

## Prerequisites

- Linux, [pixi](https://pixi.sh) 0.68 or newer, and 75 GB of free disk space
- an NVIDIA GPU of the Turing generation or newer; the language model needs a GPU with 80 GB or more
- without such a GPU, use the planners `random` and `tpe`: they need no language model

## Quickstart

Run everything from the root of the repository. `IMV_DATA` is the folder for all downloads and runs.

```bash
export IMV_DATA="${IMV_DATA:-$HOME/imv_data}"
mkdir -p logs                                                     # the cluster writes the output of a job into this folder
bash agents/training_agent/install.sh                             # packages, demonstrations, language model
sbatch slurms/training_agent.sh agent --repeats 1        # one search of the agent on a Slurm cluster
```

Without Slurm, start the same script directly. This search needs no language model:

```bash
bash slurms/training_agent.sh tpe --repeats 1
```

The program prints the won games of every training, round by round:

```text
tpe-0 round 0: won [4, 32, 8, 18, 21, 9]
tpe-0 round 1: won [0, 0, 0, 0, 25, 1]
tpe-0 round 2: won [11, 63, 13, 0, 1, 17]
tpe-0 round 3: won [82, 20, 76, 12, 72, 61]
tpe-0 final: [386, 382, 384] of 500
```

The last line is the judgment: the chosen recipe with 3 new seeds, 500 new games each.

Repeat all experiments of this page, and write the tables. The three runs took 59, 34 and 2 minutes on 4 H200 GPUs:

```bash
export IMV_DATA="${IMV_DATA:-$HOME/imv_data}"
RUN=all sbatch slurms/training_agent.sh                          # sections 1 to 4
RUN=repaired sbatch slurms/training_agent.sh agent --repeats 8   # section 5
RUN=exchange sbatch slurms/training_agent.sh exchange.py         # section 6
```

When the three jobs are done, copy their numbers into `results/`, write the tables and draw the picture:

```bash
export IMV_DATA="${IMV_DATA:-$HOME/imv_data}"
runs="$IMV_DATA/training_agent/runs"
python3 agents/training_agent/report.py collect "$runs/all"
python3 agents/training_agent/report.py collect "$runs/repaired" repaired
python3 agents/training_agent/report.py collect "$runs/exchange"
python3 agents/training_agent/report.py
pixi run python agents/training_agent/report.py chart
```

A run that stopped goes on when you start it again with the same `RUN`.

## API/Interface

`train.py` takes one recipe as JSON and writes `result.json`:

```bash
export IMV_DATA="${IMV_DATA:-$HOME/imv_data}"
export TRAINING_AGENT_HOME="$IMV_DATA/training_agent"
"$TRAINING_AGENT_HOME/venv/bin/python" agents/training_agent/train.py '{"lr": 0.001, "batch": 1024, "width": 1024, "depth": 4, "dropout": 0.1, "noise": 0.02,
  "weight_decay": 1e-6, "ema": 0.999, "frames": 2, "horizon": 16, "execute": 8, "denoise": 10}' --out one_training --seed 0
```

| Name | Meaning | Default |
| --- | --- | --- |
| `TRAINING_AGENT_HOME` | folder for the packages, the model and the runs | `$IMV_DATA/training_agent` |
| `LLM_URL` | any server with the OpenAI chat interface | `http://127.0.0.1:8000/v1` |
| `ON_EACH` | trainings at the same time on one GPU | 6 |
| `TENSORBOARD_ROOT` | folder for the training curves | `$IMV_DATA/tensorboard` |

## Verification

```bash
export IMV_DATA="${IMV_DATA:-$HOME/imv_data}"
"$IMV_DATA/training_agent/venv/bin/python" -m pytest -q agents/training_agent/tests   # the loop, without a GPU and without a model
python3 agents/training_agent/report.py --check                                      # the tables match the results
```
