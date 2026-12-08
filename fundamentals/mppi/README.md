# Lesson: MPPI, Control With 1000 Random Tries (`fundamentals/mppi/`)

Paper: Williams et al., "Information Theoretic MPC for Model-Based Reinforcement Learning", arXiv 1707.02342 v1.
Teaching form: `MizuhoAOKI/python_simple_mppi` (MIT), commit `ee3e3bf`, in [`third_party/python_simple_mppi`](https://github.com/MizuhoAOKI/python_simple_mppi/tree/ee3e3bf97f6098ddb3fe00cbe0eb3698bc2c1326).
Digest of the paper and of the repository: `third_party/_digests/python_simple_mppi.md`.
Lesson before this one: [`fundamentals/iterative_mpc/`](../iterative_mpc/README.md). It gives the car, the track and the baseline.

## 1. Overview

### 1.1 One-page summary

A model predictive controller (MPC) with a solver asks one hard question: which input sequence is the best?
Model predictive path integral control (MPPI) asks 1000 easy questions: how good is this random input sequence?
A model drives each random sequence, and a cost function gives each drive one number.
The new plan is the mean of the random sequences. A sequence with a low cost counts more.

**Analogy.** A darts player aims at one point and throws 1000 darts with a shaky hand.
A judge gives each dart a score. Then the player moves the aim to the mean position of the darts.
A dart with a good score pulls the aim more. The next round starts at the new aim.
The aim is the plan, the shaky hand is the noise, and the judge is the cost function.

![One MPPI cycle in five moments](figures/00_one_cycle.png)

The image shows one cycle of our controller on the car.
From left to right: the old plan, 100 of the 1000 rollouts, their weights, the new plan, one step.
The animation of the same cycle is [`figures/08_one_cycle.gif`](figures/08_one_cycle.gif).

This lesson builds MPPI from the equations of the paper, in NumPy and in JAX.
It tests the code against exact answers. Then it races MPPI against the iterative MPC of the lesson before.
Both controllers drive the same car on the same track, with the same horizon and the same cost weights.

| Question | Measured answer | Experiment |
|---|---|---|
| Is the code right? | The input error against the LQR falls from 0.198 to 0.0049 for 100 to 100 000 samples. | E2, section 8 |
| How well does MPPI follow the track? | Cross-track error RMS 0.107 m with 1000 samples. The iterative MPC has 0.080 m. | E4, section 10 |
| How smooth is the steering? | Steering change RMS 2.83 degrees for each cycle. The MPC has 1.58 degrees. | E4, section 10 |
| Do more samples help? | From 0.206 m with 30 samples to 0.107 m with 1000. Then the error stays: 0.105 m with 10 000. | E3, section 9 |
| Does MPPI keep away from obstacles? | 0 of 30 runs touch an obstacle. 18 runs go into the safety margin of 0.15 m. 29 runs reach the goal. | E5, section 11 |
| What if the car starts with the wrong heading? | MPPI has the smaller largest error at each of the three angles. 14 of 15 MPPI runs reach the goal. | E7, section 12 |
| How long is one cycle with 1000 samples? | NumPy 9.4 ms, JAX on the CPU 4.1 ms, JAX on a GPU 1.2 ms. One MPC cycle needs 9.9 ms. | E6, section 13 |
| Does the notebook run without this repository? | Yes: 162 s on a CPU node, with the same numbers as the results file. On a GPU node: 48 s. | Section 15 |

### 1.2 Quick reference

All paths are in `fundamentals/mppi/`.

| Component | What it does | Code |
|---|---|---|
| Sample | Draws `K x T` noise vectors | `core.py:59` |
| Tries | Adds the noise to the plan; a share of the tries can start from zero | `core.py:65` |
| Weights | Turns `K` costs into `K` weights that sum to 1 | `core.py:81` |
| Rollouts that count | `1 / sum(w^2)`: how many tries carry the update | `core.py:92` |
| Input price | The term `gamma u' Sigma^-1 v` of the paper | `core.py:97` |
| Smoothing | Moving average along the time axis, as in the repository | `core.py:112` |
| Update | Plan plus the smoothed weighted mean of the noise | `core.py:129` |
| Shift | Drops the first input and repeats the last | `core.py:135` |
| One cycle | Calls the stages in order and keeps the plan | `core.py:165` |
| Input limits | Size limit, then rate limit against the step before | `car.py:86` |
| Car model | One Euler step of the kinematic bicycle, for NumPy and JAX | `car.py:97` |
| Rollout | Drives `K` tries at once, one array operation for each time step | `car.py:105` |
| Cost | The MPC objective plus penalties for lane, speed and obstacles | `car.py:127`, `car.py:174` |
| JAX rollout | One rollout with `lax.scan`; `vmap` runs all samples | `core_jax.py:23` |
| JAX cycle | The full cycle as one compiled function | `core_jax.py:36` |
| Car controller | One interface for the NumPy engine and the JAX engine | `controller.py:18` |
| Numbers of the controller | 1000 samples, 25 steps, temperature 10, noise 0.3 m/s^2 and 0.1 rad, window 3 | `controller.py:14` |
| Closed loop | Drives the car and returns the `Run` record of the MPC lesson | `simulate.py:33` |
| Fan drawing | Rollouts in the shade of their weight | `viz.py:61` |
| Animation frame | Fan, plan, driven path, small map, two gauges | `viz.py:117` |
| Experiments | E1 to E7, the figures, the results file | [`experiments.py`](experiments.py) |
| Notebook builder | Puts the lesson code into one notebook | [`build_notebook.py`](build_notebook.py) |

### 1.3 Source rule

| Kind of fact | Source |
|---|---|
| A measured number | [`figures/mppi_results.json`](figures/mppi_results.json), written by Slurm job 26171607 on host `node-48fa` (Intel(R) Xeon(R) CPU E5-2640 v4 @ 2.40GHz) |
| A GPU number | Entry `E6_timing_gpu` of the same file, written by Slurm job 26171642 on host `node-cf82` (NVIDIA H200 NVL) |
| A property of the code | A test in [`tests/test_mppi.py`](tests/test_mppi.py), named in the text |
| A fact of the paper | The page of arXiv 1707.02342 v1 |
| A fact of the repository | File and line in `third_party/python_simple_mppi/` |

The same seed gives the same numbers on the same machine. On a second machine with another CPU and newer packages, 403 of 1023 compared numbers differ. All of them are in closed-loop runs. Section 17 has the details.

## 2. Terms

### 2.1 Words

| Word | Meaning |
|---|---|
| Plan | The input sequence that the controller keeps: one input for each of the next 25 steps |
| Try | One sampled input sequence: the plan plus noise |
| Rollout | The states that the model predicts for one try |
| Fan | All rollouts of one cycle in one drawing |
| Cycle | One call of the controller: sample, roll out, cost, weights, update, shift |
| Temperature | The number that sets how much the best tries dominate the weights |
| Rollouts that count | `1 / sum(w^2)`. It is 1 when one try has all the weight, and `K` for equal weights. |
| Cross-track error | The side distance from the car to the path |
| Free distance | The distance from the car body to the edge of the nearest obstacle |
| Safety margin | 0.15 m of free distance that each controller must keep |
| Iterative MPC | The baseline: a linear model around the last plan and one quadratic program (QP) for each cycle |

### 2.2 Symbols

| Symbol | Meaning | Value for the car | Name in the code |
|---|---|---|---|
| `K` | Number of samples | 1000 | `MppiConfig.samples` |
| `T` | Steps of the plan | 25 steps of 0.2 s | `MppiConfig.horizon` |
| `u_t` | Plan input at step `t`: acceleration and steering angle | - | `Mppi.nominal` |
| `epsilon_t^k` | Noise of sample `k` at step `t` | - | `noise` |
| `v_t^k` | Try: `u_t + epsilon_t^k` | - | `tries` |
| `Sigma` | Noise covariance, a diagonal matrix | standard deviations 0.3 m/s^2 and 0.1 rad | `MppiConfig.sigma` |
| `S_k` | Cost of sample `k` | - | `costs` |
| `lambda` | Temperature | 10 | `MppiConfig.temperature` |
| `alpha` | Share of the plan in the base distribution | 1 | `MppiConfig.alpha` |
| `gamma` | Input price: `lambda (1 - alpha)` | 0 | `MppiConfig.gamma` |
| `rho` | Lowest cost of the cycle | - | `costs.min()` |
| `w_k` | Weight of sample `k` | - | `weights` |

## 3. Core Architecture

One cycle, as [`core.py`](core.py) runs it:

```mermaid
flowchart TD
  X["Measured state"] --> S1
  P["Plan: 25 inputs<br/>from the last cycle"] --> S1["1. Sample<br/>try = plan + noise, 1000 times<br/>sample_noise, perturb"]
  S1 --> S2["2. Roll out<br/>the model drives each try<br/>inside the input limits<br/>car.rollout"]
  S2 --> S3["3. Cost<br/>one number for each rollout<br/>car.total_cost"]
  S3 --> S4["4. Weights<br/>low cost, large weight<br/>information_weights"]
  S4 --> S5["5. Update<br/>plan + smoothed weighted mean of the noise<br/>weighted_update"]
  S5 --> A["The car gets the first input"]
  S5 --> SH["Shift: drop the first input,<br/>repeat the last input"]
  SH --> P
```

| File | Role | Uses |
|---|---|---|
| [`core.py`](core.py) | The five stages and the cycle, for any model and any cost | NumPy |
| [`car.py`](car.py) | Model, limits and cost of the car, written with an array module argument | NumPy or JAX |
| [`core_jax.py`](core_jax.py) | The same cycle with `vmap` over the samples and `jit` | JAX, `car.py` |
| [`controller.py`](controller.py) | The car controller with the two engines | `core.py`, `core_jax.py`, `car.py` |
| [`simulate.py`](simulate.py) | The closed loop | `fundamentals/iterative_mpc` (track, obstacles, `Run`) |
| [`viz.py`](viz.py) | Fan, plan, small map, gauges, animations | Matplotlib, Pillow |
| [`experiments.py`](experiments.py) | E1 to E7 and the results file | All files above, `fundamentals/closed_loop/lqr.py` |
| [`build_notebook.py`](build_notebook.py) | Builds [`mppi_path_tracking.ipynb`](mppi_path_tracking.ipynb) | The files above |

The car is the kinematic bicycle of the MPC lesson, with the same limits and the same cost weights.
The test `test_car_defaults_are_the_numbers_of_the_mpc_lesson` checks each number.
The test `test_cost_equals_the_objective_of_the_mpc_lesson` checks that both controllers count the same cost.

## 4. Prerequisites

| Need | Value |
|---|---|
| Environment for all parts | pixi environment `pora` of the repository: NumPy, SciPy, Matplotlib, CVXPY, OSQP, JAX (CPU), nbconvert |
| Environment for the GPU job | uv environment `$IMV_DATA/mppi/venv` with a CUDA build of JAX. The header of [`slurms/mppi_accelerator.sh`](../../slurms/mppi_accelerator.sh) has the install commands. |
| Notebook in the cloud | A Python 3 kernel. The notebook installs CVXPY, OSQP or JAX only when they are missing. |
| Submodule | `third_party/python_simple_mppi`, only for the two tests that compare with its controllers |
| Lesson before this one | [`fundamentals/iterative_mpc/`](../iterative_mpc/README.md) |

## 5. Quickstart

Run each command from the repository root.

1. Run the tests (47 passed).

   ```bash
   pixi run --frozen -e pora python -m pytest -q fundamentals/mppi
   ```

2. Run the experiments in the reduced mode. The command writes its files to the folder `/tmp/mppi_quick`.

   ```bash
   pixi run --frozen -e pora python -m fundamentals.mppi.experiments --quick --out /tmp/mppi_quick
   ```

3. Run the full job on a compute node. It writes the record of this lesson to `fundamentals/mppi/figures/`.

   ```bash
   tools/submit.sh slurms/mppi_lesson.sh
   ```

4. Build the notebook again after a change of the lesson code.

   ```bash
   pixi run --frozen -e pora python -m fundamentals.mppi.build_notebook
   ```

5. Run the notebook in the reduced mode, in an empty folder.

   ```bash
   REPO=$PWD
   mkdir -p /tmp/mppi_notebook_run
   cp fundamentals/mppi/mppi_path_tracking.ipynb /tmp/mppi_notebook_run/
   cd /tmp/mppi_notebook_run
   MPPI_QUICK=1 pixi run --manifest-path "$REPO/pixi.toml" --frozen -e pora jupyter nbconvert --to notebook --execute mppi_path_tracking.ipynb --output run.ipynb
   ```

6. Measure the JAX engine on a GPU node.

   ```bash
   tools/submit.sh slurms/mppi_accelerator.sh
   ```

## 6. Stage 1: one cycle

MPPI keeps one plan: one input for each of the next $`T`$ steps.
One cycle makes the plan better and gives its first input to the car.
The repository `python_simple_mppi` teaches the cycle in four steps: sample, predict and cost, weights, update.
This lesson keeps that order and makes the rollout its own stage.

**Analogy.** One cycle is one round of darts: throw, score, move the aim.
The player does not look for the perfect throw. The player lets the good throws vote.

### 6.1 Sample

The controller makes $`K`$ copies of the plan and adds random numbers to each copy.
A larger noise searches a wider area around the plan.

```math
\textcolor{#168874}{v_t^k} = \textcolor{#3078db}{u_t} + \textcolor{#bd601c}{\epsilon_t^k}, \qquad \epsilon_t^k \sim \mathcal{N}(0, \textcolor{#bd601c}{\Sigma})
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{v_t^k} &\quad \textcolor{#168874}{\textbf{try}\text{: input of sample k at step t}}
\\ \textcolor{#3078db}{u_t} &\quad \textcolor{#3078db}{\textbf{plan}\text{: the input sequence of the last cycle}}
\\ \textcolor{#bd601c}{\epsilon_t^k} &\quad \textcolor{#bd601c}{\textbf{noise}\text{: the random change of one input}}
\\ \textcolor{#bd601c}{\Sigma} &\quad \textcolor{#bd601c}{\textbf{noise covariance}\text{: how wide the search is}}
\end{aligned}
```

Code: `core.py:59` and `core.py:65`. Source: Algorithm 1 of the paper, page 8.

### 6.2 Roll out and cost

The model drives each try for $`T`$ steps. The cost function gives each drive one number.
A low number is good: the car stays near the path and uses small inputs.

```math
x_{t+1}^k = \textcolor{#7d6cc4}{F}\big(x_t^k,\ \textcolor{#7d6cc4}{g}(\textcolor{#168874}{v_t^k})\big), \qquad \textcolor{#168874}{S_k} = \phi(x_T^k) + \sum_{t=0}^{T-1} \Big( c(x_t^k) + \textcolor{#c05192}{\gamma}\, u_t^{\top} \Sigma^{-1} v_t^k \Big)
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{F} &\quad \textcolor{#7d6cc4}{\textbf{model}\text{: one time step of the car}}
\\ \textcolor{#7d6cc4}{g} &\quad \textcolor{#7d6cc4}{\textbf{limits}\text{: clips the input to the car limits}}
\\ \textcolor{#168874}{v_t^k} &\quad \textcolor{#168874}{\textbf{try}\text{: input of sample k at step t}}
\\ \textcolor{#168874}{S_k} &\quad \textcolor{#168874}{\textbf{cost}\text{: one number for each rollout}}
\\ \textcolor{#c05192}{\gamma} &\quad \textcolor{#c05192}{\textbf{input price}\text{: 0 for the car of this lesson}}
\end{aligned}
```

The paper puts the limits into the model (page 7). So each rollout is a drive that the car can do.
Our limits are the size and the rate of each input: `car.py:86`.
The cost of the car is the objective of the MPC lesson plus three penalties: `car.py:127`.
A penalty costs 10 000 for each meter outside the lane, above the speed limit or inside the safety distance.

### 6.3 Weights

The controller turns the $`K`$ costs into $`K`$ weights that sum to 1.
The temperature $`\lambda`$ sets how much the best tries dominate.

```math
\textcolor{#c05192}{w_k} = \frac{\exp\!\big(-\frac{1}{\textcolor{#c05192}{\lambda}}\,(\textcolor{#168874}{S_k} - \textcolor{#7d6cc4}{\rho})\big)}{\sum_{j=1}^{K} \exp\!\big(-\frac{1}{\lambda}\,(S_j - \rho)\big)}, \qquad \rho = \min_j S_j
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{w_k} &\quad \textcolor{#c05192}{\textbf{weight}\text{: the share of try k in the update}}
\\ \textcolor{#c05192}{\lambda} &\quad \textcolor{#c05192}{\textbf{temperature}\text{: small trusts only the best tries}}
\\ \textcolor{#168874}{S_k} &\quad \textcolor{#168874}{\textbf{cost}\text{: one number for each rollout}}
\\ \textcolor{#7d6cc4}{\rho} &\quad \textcolor{#7d6cc4}{\textbf{lowest cost}\text{: keeps the largest exponential at 1}}
\end{aligned}
```

Code: `core.py:81`. Source: Algorithm 2 of the paper, page 8.

### 6.4 Update and shift

The new plan is the old plan plus the weighted mean of the noise.
A moving average along the time axis makes this step smooth.

```math
\textcolor{#3078db}{u_t} \leftarrow u_t + \textcolor{#7d6cc4}{\mathrm{smooth}}\Big(\sum_{k=1}^{K} \textcolor{#c05192}{w_k}\, \textcolor{#bd601c}{\epsilon_t^k}\Big)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{u_t} &\quad \textcolor{#3078db}{\textbf{plan}\text{: the input sequence that the controller keeps}}
\\ \textcolor{#7d6cc4}{\mathrm{smooth}} &\quad \textcolor{#7d6cc4}{\textbf{moving average}\text{: mean over some neighbor steps}}
\\ \textcolor{#c05192}{w_k} &\quad \textcolor{#c05192}{\textbf{weight}\text{: the share of try k in the update}}
\\ \textcolor{#bd601c}{\epsilon_t^k} &\quad \textcolor{#bd601c}{\textbf{noise}\text{: the random change of one input}}
\end{aligned}
```

The car gets the first input $`u_0`$. Then the controller drops $`u_0`$ and repeats the last input.
Code: `core.py:129`, `core.py:135` and the cycle in `core.py:165`.
The paper smooths with a Savitzky-Golay filter (page 8). The repository and this lesson use a moving average.

**Do.**

```bash
# Run from the repository root. The command prints five weights for three temperatures.
pixi run --frozen -e pora python -c "
import numpy as np
from fundamentals.mppi import core
costs = np.array([3.0, 4.0, 5.0, 9.0, 30.0])
for temperature in (0.1, 2.0, 1000.0):
    weights = core.information_weights(costs, temperature)
    print(temperature, np.round(weights, 3), round(core.effective_samples(weights), 2))
"
```

**Observe.** The temperature 0.1 gives the weights 1, 0, 0, 0, 0: the best try alone.
The temperature 1000 gives five weights near 0.2: the plain mean.
The tests `test_low_temperature_picks_the_best_sample` and `test_high_temperature_gives_the_plain_mean` check both ends.
On the same noise, our cycle gives the same plan as two controllers of the repository.
The tests `test_cycle_equals_the_upstream_pendulum_controller` and `test_cycle_equals_the_upstream_path_tracking_controller` check this.

**Teach back.**

| Question | Answer |
|---|---|
| Why does stage 4 subtract the lowest cost before the exponential? | The best try then has the exponent 0. So the sum is never 0, for costs of each size (paper, page 6). Test `test_weights_survive_huge_costs`. |
| Why are the limits in the model and not in the cost? | Then each rollout is a drive that the car can do. The cost needs no term for the limits (paper, page 7). Test `test_each_rollout_keeps_the_limits_of_the_car`. |
| What does the controller keep between two cycles? | Only the plan. The shift moves it one step ahead. Test `test_shift_drops_the_first_input_and_repeats_the_last`. |

**Gap check.**

| Gap | Fact |
|---|---|
| "The plan is the best try" | No. It is the weighted mean of all tries. It is the best try only at a temperature near 0. |
| "The plan keeps the input limits" | The raw plan can be outside of the limits. Our controller stores the plan after the limits (`feasible_plan`). |
| "The repository sends the first input of the new plan" | Its code shifts the plan in place first. So it sends the second input. Our two tests against it show this. |

## 7. Stage 2: the temperature

The temperature is the one number that MPPI adds to the cost.
A low temperature follows the best try. A high temperature takes the mean of all tries.

**Analogy.** The judge of the darts round can be strict or mild.
A strict judge counts only the best dart, so one lucky throw moves the aim.
A mild judge counts each dart the same, so the aim does not move.

**Do.**

```bash
# Run from the repository root. The command writes its files to the folder /tmp/mppi_quick.
pixi run --frozen -e pora python -m fundamentals.mppi.experiments --quick --only E1 --out /tmp/mppi_quick
```

**Observe.** Experiment E1 takes the 1000 costs of one real cycle and weighs them with five temperatures.
The costs go from 36.4 to 286877. The median is 3100.

| Temperature | Rollouts that count | Largest weight | Rollouts for half of the weight |
|---:|---:|---:|---:|
| 0.1 | 1.0 | 1.0000 | 1 |
| 1 | 1.7 | 0.7463 | 1 |
| 10 | 20.4 | 0.1146 | 7 |
| 100 | 277.1 | 0.0068 | 106 |
| 1000 | 457.5 | 0.0026 | 206 |

![The weights of one cycle for three temperatures](figures/01_weights.png)

The lesson uses the temperature 10: about 20 of 1000 rollouts carry the update.

**Teach back.**

| Question | Answer |
|---|---|
| The temperature goes to 0. What is the new plan? | The best try alone. The plan then jumps with the noise of one sample. |
| The temperature goes to infinity. What is the new plan? | The plain mean of all tries. This is almost the old plan, so the car reacts too little. |
| You multiply each cost by 10. What must you do to get the same weights? | Multiply the temperature by 10. Only the ratio of cost and temperature is in the formula. Test `test_weight_ratio_follows_the_cost_difference`. |

**Gap check.**

| Gap | Fact |
|---|---|
| The temperature has the unit of the cost | A new cost weight or a new penalty changes the right temperature. |
| Large penalties | A penalty of 10 000 for each meter makes all costs large. Then one try gets all the weight. Section 12 shows a run that fails this way. |

Drag the numbers in [`interactive_math/robotics/19_mppi.py`](../../interactive_math/robotics/19_mppi.py): the temperature, the number of tries and the noise, with the LQR answer of Stage 3 and the obstacle of Stage 6.

## 8. Stage 3: a test with an exact answer

How do you know that the code is right? Use a problem that has an exact answer.
For a linear model, a quadratic cost and no limits, the Riccati recursion gives the best inputs.

With many samples, MPPI goes to the plan that minimizes the cost plus a price on the inputs.
The temperature and the noise set this price. So the exact answer is an LQR with the input price $`R`$.

```math
\textcolor{#3078db}{U^{*}} = \arg\min_{V} \Big( \textcolor{#168874}{S(V)} + \frac{\textcolor{#c05192}{\lambda}}{2} \sum_{t=0}^{T-1} v_t^{\top} \textcolor{#bd601c}{\Sigma}^{-1} v_t \Big) \quad\Rightarrow\quad \textcolor{#c05192}{R} = \frac{\lambda}{2\,\sigma^{2}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{U^{*}} &\quad \textcolor{#3078db}{\textbf{target plan}\text{: where MPPI goes with many samples}}
\\ \textcolor{#168874}{S(V)} &\quad \textcolor{#168874}{\textbf{cost}\text{: the number of one input sequence}}
\\ \textcolor{#c05192}{\lambda} &\quad \textcolor{#c05192}{\textbf{temperature}\text{: a larger value makes inputs expensive}}
\\ \textcolor{#bd601c}{\Sigma} &\quad \textcolor{#bd601c}{\textbf{noise covariance}\text{: a wide search makes inputs cheap}}
\\ \textcolor{#c05192}{R} &\quad \textcolor{#c05192}{\textbf{input price}\text{: the weight in the LQR cost}}
\end{aligned}
```

The formula follows from the best distribution of the paper (section III, pages 3 to 5).
That distribution is the base distribution times $`\exp(-S / \lambda)`$.
The step to the LQR price is ours. It needs `alpha = 0`, which gives $`\gamma = \lambda`$.

**Analogy.** A new scale gets a test with a known weight before it weighs anything else.
The LQR is the known weight of this lesson.

**Do.**

```bash
# Run from the repository root. The command writes its files to the folder /tmp/mppi_quick.
pixi run --frozen -e pora python -m fundamentals.mppi.experiments --quick --only E2 --out /tmp/mppi_quick
```

**Observe.** Experiment E2 uses this system: double integrator, dt 0.1 s, horizon 10 steps, start [1, 0].
The temperature is 1 and the noise is 1, so the input price is 0.5.
MPPI repeats its cycle 4 times at the start state. The table gives the largest input error over the plan, for 5 seeds.

| Samples | Median of the largest input error | Largest over the seeds |
|---:|---:|---:|
| 100 | 0.1980 | 0.2871 |
| 1000 | 0.0663 | 0.0950 |
| 10000 | 0.0174 | 0.0253 |
| 100000 | 0.0049 | 0.0085 |

![Input error against the number of samples](figures/02_lqr.png)

The slope in the log-log plot is -0.54. A mean of independent samples has the slope -0.5.
The first LQR input is -1.107, so the error with 100 000 samples is below 1 % of it.
The test `test_linear_system_mppi_approaches_the_lqr_optimum` checks the fall of the error.
The test `test_linear_system_lqr_reference_equals_the_qp` checks the LQR itself against a QP of `fundamentals/closed_loop`.

**Teach back.**

| Question | Answer |
|---|---|
| Why does the error fall with the square root of the sample number? | The update is a mean of random samples. The error of such a mean has this rate. |
| The cost has no input term. Why does MPPI still use small inputs? | The noise has a mean of 0. A try far from 0 is rare, and the temperature sets the price of this. Test `test_temperature_and_noise_set_the_input_price`. |
| You want 10 times less error. How many more samples do you need? | 100 times more. |

**Gap check.**

| Gap | Fact |
|---|---|
| The test holds for a linear model | The car is not linear and has limits. No exact answer exists there. Section 10 uses the converged MPC plan. |
| The target is not the minimum of the cost | MPPI goes to the minimum of the cost plus the input price of the formula. |

## 9. Stage 4: the car, the samples and the three other numbers

Now the car drives one lap of the track without obstacles.
The experiment changes one number at a time: the samples, the temperature, the noise and the smoothing window.

**Analogy.** More darts make the mean of a round more exact. They do not make the hand steady.

**Do.**

```bash
# Run from the repository root. The command writes its files to the folder /tmp/mppi_quick.
pixi run --frozen -e pora python -m fundamentals.mppi.experiments --quick --only E3 --out /tmp/mppi_quick
```

**Observe.** Experiment E3, 5 seeds for each number of samples. The iterative MPC has 0.080 m.

| Samples | Cross-track error RMS (m) | Spread over the seeds (m) | Steering change RMS (deg) | Rollouts that count | Runs at the goal |
|---:|---:|---:|---:|---:|---:|
| 30 | 0.206 | 0.019 | 4.18 | 1.5 | 5 of 5 |
| 100 | 0.145 | 0.010 | 4.04 | 3.2 | 5 of 5 |
| 300 | 0.117 | 0.005 | 3.68 | 8.9 | 5 of 5 |
| 1000 | 0.107 | 0.008 | 2.83 | 29.3 | 5 of 5 |
| 3000 | 0.105 | 0.006 | 2.15 | 89.4 | 5 of 5 |
| 10000 | 0.105 | 0.004 | 1.76 | 298.6 | 5 of 5 |

![Tracking error against the samples and against the three other numbers](figures/03_samples_and_knobs.png)

The error falls until about 1000 samples and then stays near 0.105 m. The steering gets smoother with each step.
The next three tables use 1000 samples and 3 seeds.

| Temperature | Cross-track error RMS (m) | Steering change RMS (deg) | Rollouts that count | Runs at the goal |
|---:|---:|---:|---:|---:|
| 0.1 | 0.125 | 4.28 | 1.0 | 3 of 3 |
| 1 | 0.122 | 4.14 | 1.4 | 3 of 3 |
| 10 | 0.111 | 2.89 | 28.7 | 3 of 3 |
| 100 | 0.147 | 1.73 | 314.1 | 3 of 3 |
| 1000 | 0.173 | 1.40 | 341.1 | 0 of 3 |

| Noise, times the lesson value | Cross-track error RMS (m) | Steering change RMS (deg) | Rollouts that count | Runs at the goal |
|---:|---:|---:|---:|---:|
| 0.25 | 0.255 | 1.65 | 248.1 | 3 of 3 |
| 0.5 | 0.134 | 1.47 | 152.3 | 3 of 3 |
| 1 | 0.111 | 2.89 | 28.7 | 3 of 3 |
| 2 | 0.120 | 4.42 | 4.7 | 3 of 3 |
| 4 | 0.218 | 5.27 | 1.9 | 3 of 3 |

| Smoothing window (steps) | Cross-track error RMS (m) | Steering change RMS (deg) | Rollouts that count | Runs at the goal |
|---:|---:|---:|---:|---:|
| 1 | 0.113 | 4.08 | 27.7 | 3 of 3 |
| 3 | 0.111 | 2.89 | 28.7 | 3 of 3 |
| 5 | 0.123 | 2.18 | 30.2 | 3 of 3 |
| 10 | 0.127 | 1.50 | 30.3 | 3 of 3 |

The temperature and the noise each have a middle value that is best.
A longer smoothing window gives a smoother steering input. From a window of 3 steps on, the error grows.
At the temperature 1000 the car reaches the goal in 0 of 3 runs. The time limit is 80 s.

**Teach back.**

| Question | Answer |
|---|---|
| Why does the error stay at about 0.1 m with 10 000 samples? | More samples make the weighted mean exact. The mean itself is not the best plan: section 10 measures the gap. |
| Why does a small noise give a large error? | The tries stay near the old plan. The controller cannot find the turn in time. |
| Why does a large noise give a large error? | Most tries are bad. Few rollouts count, so the plan follows single noisy tries. |

**Gap check.**

| Gap | Fact |
|---|---|
| The numbers fit this car and this cost | We set them with this experiment. Another model needs its own search. |
| One seed is not a result | The spread over the seeds is in the table. Compare two settings only with several seeds. |

## 10. Stage 5: MPPI against the iterative MPC

The baseline is the iterative MPC of the lesson before. It makes the car model linear around its last plan.
Then it solves one quadratic program (QP) with the solver OSQP in each cycle.
Both controllers use the same model, 25 steps of 0.2 s and the same cost weights.

**Analogy.** The MPC is a surveyor: one exact measurement, then one computed answer.
MPPI is a crowd: 1000 rough guesses, then a vote.

**Do.**

```bash
# Run from the repository root. The command writes its files to the folder /tmp/mppi_quick.
pixi run --frozen -e pora python -m fundamentals.mppi.experiments --quick --only E4 --out /tmp/mppi_quick
```

**Observe.** Experiment E4, one lap. MPPI has 1000 samples.

| Number | Iterative MPC | MPPI, mean of 5 seeds |
|---|---:|---:|
| Cross-track error RMS (m) | 0.080 | 0.107 |
| Largest cross-track error (m) | 0.379 | 0.455 |
| Heading error RMS (deg) | 4.85 | 5.77 |
| Lap time (s) | 35.6 | 36.0 |
| Steering change RMS for each cycle (deg) | 1.58 | 2.83 |
| Acceleration change RMS for each cycle (m/s^2) | 0.050 | 0.117 |
| Mean driven cost for each cycle | 1.51 | 2.27 |

![One lap of both controllers, their inputs, and the cost of the plan](figures/04_comparison.png)

The "mean driven cost" counts the cross-track, heading and speed errors and the inputs.
It uses the weights of the plan cost.
The spread of the MPPI error over the seeds is 0.008 m.

How far is one plan from the best plan? The experiment stops the car at three states of the lap.
The MPC iterates until its plan does not change. MPPI repeats its cycle 30 times.
The table gives the cost of each plan when the true model drives it.

| State | MPC, one QP | MPC, converged (iterations) | MPPI, 100 samples | MPPI, 1000 samples | MPPI, 10000 samples |
|---|---:|---:|---:|---:|---:|
| 1: x 0, y 0.3, speed 0 | 208849 | 473 (15) | 1054 | 567 | 552 |
| 2: x 2.721, y -0.287, speed 0.994 | 2.22 | 2.21 (4) | 104 | 24.20 | 7.70 |
| 3: x 8.293, y 3.464, speed 0.991 | 5.73 | 5.56 (4) | 72.65 | 23.73 | 21.20 |

At the states 2 and 3 the car drives on the path. One QP is then almost the converged plan.
The MPPI plan stays above it, also with 10 000 samples: each plan is a noisy weighted mean.
State 1 is the standing start. There one QP gives a bad plan, because the linear model is far from the true car.
MPPI is far below one QP there, and it stays above the converged plan.

**Teach back.**

| Question | Answer |
|---|---|
| Why is the MPC steering smoother? | The QP has one exact answer for each state. MPPI gets new noise in each cycle. |
| Why is one QP bad at the standing start and good on the path? | The QP uses a linear copy of the car around the last plan. At the start that plan is far from the best plan. |
| Both controllers have the same cost. Why do they not drive the same path? | The MPC minimizes the cost. MPPI takes a weighted mean around the minimum, with the temperature as its width. |

**Gap check.**

| Gap | Fact |
|---|---|
| The plant is the model | Both controllers drive the same kinematic model that they plan with. A model error can change the order. |
| The time of one cycle is in section 13 | The lap numbers here come from runs in parallel processes. |

## 11. Stage 6: obstacles

The MPC needs a convex problem. So a rule selects the side of the obstacle before the solver starts.
The rule is `corridor_bounds` in `fundamentals/iterative_mpc/scene.py`. It takes one obstacle.
MPPI needs no such rule. Its cost uses the true distance to the obstacle circle.
It can also take all obstacles at once, because one more obstacle is one more term in the cost.

**Analogy.** The MPC asks for a signed detour before it drives. MPPI looks at where the good throws landed.

![The car passes the moving obstacles, with the fan of rollouts](figures/09_drive.gif)

The animation follows the form of the repository.
It shows the car in the middle, the fan, the plan, a small map and two gauges.
A dark pink rollout has a large weight. The green line is the plan, and the blue line is the driven path.

**Do.**

```bash
# Run from the repository root. The command writes its files to the folder /tmp/mppi_quick.
pixi run --frozen -e pora python -m fundamentals.mppi.experiments --quick --only E5 GIF --out /tmp/mppi_quick
```

**Observe.** Experiment E5 has three scenes. "moving" is the scene of the MPC lesson with three obstacles.
"standing" stops the same obstacles. "two at once" puts two obstacles 1.6 m apart, one on each side of the path.
The MPC gets the nearest obstacle. MPPI runs with the nearest obstacle and with all obstacles, 5 seeds each.

| Scene | Controller | Runs at the goal | Cross-track error RMS (m) | Smallest free distance (m) | Runs inside the margin | Runs that touch |
|---|---|---:|---:|---:|---:|---:|
| moving | Iterative MPC, nearest obstacle | 1 of 1 | 0.154 | 0.150 | 0 of 1 | 0 |
| moving | MPPI, nearest obstacle | 5 of 5 | 0.161 | 0.137 to 0.164 | 2 of 5 | 0 |
| moving | MPPI, all obstacles | 5 of 5 | 0.162 | 0.144 to 0.175 | 3 of 5 | 0 |
| standing | Iterative MPC, nearest obstacle | 1 of 1 | 0.157 | 0.153 | 0 of 1 | 0 |
| standing | MPPI, nearest obstacle | 5 of 5 | 0.151 | 0.145 to 0.156 | 3 of 5 | 0 |
| standing | MPPI, all obstacles | 4 of 5 | 0.223 | 0.138 to 0.161 | 2 of 5 | 0 |
| two at once | Iterative MPC, nearest obstacle | 1 of 1 | 0.138 | 0.185 | 0 of 1 | 0 |
| two at once | MPPI, nearest obstacle | 5 of 5 | 0.139 | 0.128 to 0.149 | 5 of 5 | 0 |
| two at once | MPPI, all obstacles | 5 of 5 | 0.139 | 0.119 to 0.160 | 3 of 5 | 0 |

![Paths and free distance in the three scenes](figures/05_obstacles.png)

No run touches an obstacle. The MPC keeps the margin of 0.15 m in each scene: its smallest free distance is 0.150 m.
MPPI goes into the margin in 18 of 30 runs. Its smallest free distance is 0.119 m.
Both controllers pay the same price for the margin: 10 000 for each meter inside.
The MPC has this price on the slack of a corridor bound. MPPI has it on the distance to the circle.
The QP gives the exact minimum of its problem. An MPPI plan is a weighted mean of tries (section 10).
We did not isolate why the mean goes into the margin.
29 of 30 MPPI runs reach the goal. Section 12 lists each run that does not.

**Teach back.**

| Question | Answer |
|---|---|
| Why can MPPI use the true circle? | It only computes the cost of a rollout. It needs no convex problem and no derivative. Code: `car.py:127`. |
| Why does MPPI go into the margin and the MPC does not? | Both pay the same price for each meter inside. The QP finds the exact minimum. An MPPI plan is a noisy weighted mean. |
| What does a second obstacle cost in each controller? | One more term in the MPPI cost. The corridor rule of the MPC takes one obstacle, so it needs a new rule. |

**Gap check.**

| Gap | Fact |
|---|---|
| The plan assumes a constant obstacle velocity | Both controllers predict each obstacle with its present velocity. |
| No collision is not a proof | The experiment has 30 MPPI runs. A sampled plan gives no guarantee for the next run. |
| Two good sides | A weighted mean of a left pass and a right pass can go through the middle. We did not measure this case. |

## 12. Stage 7: a start with the wrong heading

The car starts on the path, but it looks 90, 135 or 180 degrees away from the path direction.
The MPC model is a linear copy of the car near the last plan. A large turn is far from that copy.
MPPI drives the true model. So it can find a plan that no small change of the last plan gives.

**Analogy.** The surveyor corrects the last map. The crowd can vote for a move that is not on the map.

**Do.**

```bash
# Run from the repository root. The command writes its files to the folder /tmp/mppi_quick.
pixi run --frozen -e pora python -m fundamentals.mppi.experiments --quick --only E7 --out /tmp/mppi_quick
```

**Observe.** Experiment E7, 5 seeds for MPPI, a time limit of 60 s.

| Start heading (deg) | Controller | Runs at the goal | Largest cross-track error (m) | Time until the error stays below 0.1 m (s) | Lowest speed (m/s) |
|---:|---|---:|---:|---:|---:|
| 90 | Iterative MPC | 1 of 1 | 1.48 | 10.0 | 0.00 |
| 90 | MPPI | 4 of 5 | 0.96 (0.74 to 1.21) | 9.8 | -0.88 |
| 135 | Iterative MPC | 1 of 1 | 1.82 | 8.6 | 0.00 |
| 135 | MPPI | 5 of 5 | 1.05 (0.92 to 1.22) | 8.1 | -0.95 |
| 180 | Iterative MPC | 1 of 1 | 1.25 | 8.2 | -0.06 |
| 180 | MPPI | 5 of 5 | 0.68 (0.62 to 0.80) | 5.7 | -1.12 |

![The first seconds after a start with the wrong heading](figures/07_wrong_heading.png)

MPPI drives backward first: its lowest speed is negative. The cost has no term against backward driving.
The MPC makes a forward loop, and its largest error is larger at each angle.

The MPPI runs of E5 and E7 that do not reach the goal:

| Experiment | Seed | Driven path (m) | Cycles without motion | Rollouts that count, mean |
|---|---:|---:|---:|---:|
| E5, scene standing, all obstacles | 0 | 12.3 | 46 % | 1.4 |
| E7, start heading 90 degrees | 2 | 7.0 | 31 % | 1.2 |

In such a run the car stands still in many cycles, and about one rollout counts.
So one try gets all the weight, and each cycle can start a new maneuver.
A diagnostic run of the stuck seed of E7 showed the cause there.
The car stood beside the path, and each try paid the lane penalty.
We did not diagnose the stuck run of E5. The numbers of the diagnostic run are not in the results file.
The MPC reaches the goal in each run of E5 and E7.

**Teach back.**

| Question | Answer |
|---|---|
| Why does MPPI drive backward? | A backward arc brings the car to the path with a small error. No cost term forbids it. |
| Why does a run get stuck? | The penalty makes all costs large against the temperature. One try gets all the weight, and the plan changes in each cycle. |
| How do you see this in the results? | The number of rollouts that count is far below the lap value of about 29. |

**Gap check.**

| Gap | Fact |
|---|---|
| A fix for the stuck runs | Not tested here. Candidates: a temperature that follows the spread of the costs, or a softer penalty. |
| Backward driving | It is a property of this cost. A cost term on negative speed is a candidate against it. Not tested here. |

## 13. Stage 8: the time of one cycle, and what a GPU or a TPU changes

The rollouts of one cycle do not depend on each other. So one array operation can run all of them.
The paper runs them on a GPU (page 7).
Its 1200 samples of 2.5 s at 40 Hz are about 4.8 million model calls each second.

The JAX engine writes the rollout for one sample. `jax.vmap` runs it for all samples, and `jax.jit` compiles the cycle.
The model and the cost are the same functions as in the NumPy engine.
[`car.py`](car.py) takes the array module as an argument.
The test `test_jax_cycle_equals_the_numpy_cycle` checks that both engines give the same plan with 64-bit numbers.

**Analogy.** One judge who scores 1000 darts needs 1000 looks. A photo of the board gives all scores at once.

**Do.**

```bash
# Run from the repository root. The command measures in one process.
pixi run --frozen -e pora python -m fundamentals.mppi.experiments --quick --only E6 --out /tmp/mppi_quick
```

**Observe.** Experiment E6, median of 30 cycles in one process.
CPU: host `node-48fa`, Intel(R) Xeon(R) CPU E5-2640 v4 @ 2.40GHz. GPU: host `node-cf82`, NVIDIA H200 NVL, JAX 0.12.1.

| Samples | NumPy engine (ms) | JAX engine, CPU (ms) | JAX engine, GPU (ms) |
|---:|---:|---:|---:|
| 100 | 3.00 | 1.45 | 1.16 |
| 300 | 4.54 | 1.95 | 1.15 |
| 1000 | 9.38 | 4.08 | 1.16 |
| 3000 | 22.37 | 7.10 | 1.16 |
| 10000 | 85.70 | 17.42 | 1.18 |
| 30000 | 291.65 | 42.38 | 1.23 |
| 100000 | - | 134.41 | 1.45 |

![The time of one cycle against the number of samples](figures/06_timing.png)

One cycle of the iterative MPC needs 9.9 ms on the CPU host.
It needs 3.1 ms on the CPU of the GPU host. So the two hosts differ on the CPU.
The NumPy engine on the GPU host needs 3.2 ms for 1000 samples and 31.9 ms for 10 000.
These two numbers are from the notebook run of job 26171642. Compare the GPU column with them.
The control cycle of the car is 200 ms. Each engine is below it up to 10 000 samples.
The GPU time does not grow from 100 to 10 000 samples. The fixed cost of one device call is most of it.
The first call compiles the cycle. It needs 0.8 to 1.1 s on the CPU and 0.4 to 0.7 s on the GPU.

One full lap with the JAX engine:

| Device | Samples | Cross-track error RMS (m) | Steering change RMS (deg) | Median time of one cycle (ms) |
|---|---:|---:|---:|---:|
| CPU | 1000 | 0.104 | 2.64 | 3.70 |
| CPU | 10000 | 0.100 | 1.82 | 20.53 |
| CPU | 100000 | 0.102 | 1.54 | 133.69 |
| GPU | 1000 | 0.104 | 2.63 | 0.98 |
| GPU | 10000 | 0.100 | 1.81 | 1.00 |
| GPU | 100000 | 0.107 | 1.72 | 1.28 |

More samples do not make the lap better: the error stays near 0.10 m from 1000 to 100 000 samples.
So an accelerator buys time for each cycle. It does not buy tracking quality for this car.
JAX computes with 32-bit numbers by default. So its first plan differs from the NumPy plan on the same noise.
The largest input difference is 3.3e-08 on the CPU and 2.2e-04 on the GPU.

What an accelerator can and cannot speed up in the notebook:

| Part | Where it runs | Does a GPU or a TPU help? |
|---|---|---|
| JAX engine: the rollouts and the cost of one cycle | The device that JAX selects | Yes. On the GPU, 100 000 samples need 1.5 ms against 134.4 ms on the CPU. |
| NumPy engine: experiments E1 to E5 and E7 | CPU | No |
| Iterative MPC: CVXPY and OSQP | CPU | No |
| The closed loop: one cycle after the other | CPU | No. Each cycle needs the state from the cycle before. |
| Figures and animations | CPU | No |

The state of the Kaggle TPU run:

| Item | State |
|---|---|
| Run on a Kaggle TPU | Not done from here. This lesson stages the kernel and pushes nothing. |
| What the notebook does there | It prints the device that JAX selects. JAX uses a TPU only when the image has a TPU build of `jaxlib`. |
| What to expect | The same shape as on the GPU: a fixed cost for each device call, then a slow growth. We did not measure it. |
| What does not change | The lap numbers. They come from the NumPy engine on the CPU. |

**Teach back.**

| Question | Answer |
|---|---|
| Which part of the lesson does an accelerator speed up? | The rollouts and the cost of the JAX engine. The loop, the solver and the figures stay on the CPU. |
| Why is the GPU time the same for 100 and for 10 000 samples? | The work is small against the fixed cost of one device call. |
| When is the NumPy engine the right engine? | For a few thousand samples in a Python loop: it needs no compile time and no second package. |

**Gap check.**

| Gap | Fact |
|---|---|
| The times are for this car model | A model with a neural network needs much more work for each step. The paper has such a model. |
| A fast cycle is not a real-time proof | The times are medians on a shared node. A real controller needs a bound for the slowest cycle. |

## 14. Where each method wins

Each row names its experiment. The numbers are in the sections above.

| Topic | Iterative MPC | MPPI | Source |
|---|---|---|---|
| Tracking error on the lap | Wins: 0.080 m | 0.107 m | E4 |
| Smooth inputs | Wins: 1.58 degrees steering change | 2.83 degrees | E4 |
| Quality of one plan | Wins on the path: one QP is near the converged plan | Stays above the converged plan, also with 10 000 samples | E4 |
| Safety margin | Wins: holds 0.15 m in each scene | 18 of 30 runs go into the margin; no run touches | E5 |
| Reaches the goal | Wins: each run of E5 and E7 | 43 of 45 runs of E5 and E7 | E5, E7 |
| Same result in each run | Wins: no random numbers | Only with the same seed on the same machine | Test `test_same_seed_gives_the_same_run`, section 17 |
| Start far from the last plan | Forward loop, largest error 1.25 to 1.82 m | Wins when it arrives: 0.68 to 1.05 m | E7 |
| Form of the cost | Quadratic cost, linear limits, a convex corridor | Wins: any function of the rollout, such as the true circle | [`car.py`](car.py) |
| Several obstacles | One corridor from one obstacle | Wins: one more term for each obstacle | E5 |
| What the method needs from the model | Derivatives for the linear model | Wins: only a function that makes one step | [`car.py`](car.py) |
| Time of one cycle | One QP: 9.9 ms on the CPU host, 3.1 ms on the GPU host | Wins with JAX, for 1000 samples: 4.1 ms on the CPU host, 1.2 ms on the GPU | E6 |
| More compute | More QP iterations make the plan better at a hard state | More samples make the steering smoother, not the tracking better | E3, E4 |

Use the iterative MPC when the problem has a good convex form and you need smooth, repeatable inputs.
Use MPPI when the cost or the model has no such form. Use it also when the plan must change by a large step.

## 15. The notebook: cloud and cluster

[`mppi_path_tracking.ipynb`](mppi_path_tracking.ipynb) teaches this lesson from top to bottom.
It carries the lesson code in `%%writefile` cells, so it needs no clone of this repository.

```mermaid
flowchart LR
  A["Lesson code<br/>mppi, iterative_mpc, closed_loop/lqr.py"] --> B["build_notebook.py"]
  B --> C["mppi_path_tracking.ipynb"]
  C --> D["Kaggle or Colab<br/>CPU, GPU or TPU"]
  C --> E["Cluster node<br/>slurms/mppi_lesson.sh<br/>slurms/mppi_accelerator.sh"]
  D --> F["mppi_out/mppi_results.json<br/>figures, two animations"]
  E --> F
```

| Property | How the notebook does it |
|---|---|
| No clone | 13 code files and 4 package files are in the notebook. It writes them to the folder `lesson_src`. |
| Up to date | The test `test_notebook_carries_the_current_code` fails when a carried file differs from the repository. |
| Packages | The second code cell runs `pip install` only for a package that is missing. |
| Device | JAX selects a TPU, a GPU or the CPU. The third code cell prints the result. `MPPI_DEVICE=cpu` keeps JAX on the CPU. |
| Reduced mode | `QUICK = True` in the first code cell, or `MPPI_QUICK=1`: fewer samples, seeds and scenes |
| Figures | The notebook saves each figure and both animations to `mppi_out/` and shows them. |
| Numbers | The last code cell prints the headline numbers and writes `mppi_out/mppi_results.json`. |

Runs of the notebook, each in an empty folder outside of the repository:

| Run | Environment | Mode | Result |
|---|---|---|---|
| Slurm job 26171607, CPU node `node-48fa` | pixi `pora`, `jupyter nbconvert --execute` | full | 29 of 29 code cells, 162 s, no error; same numbers as the results file |
| Slurm job 26171642, GPU node `node-cf82` | uv environment with JAX 0.12.1 for CUDA, `jupyter-execute` | full | 48 s, no error; the notebook selects the GPU by itself |
| Slurm job 26171683, CPU node | pixi `pora`, `jupyter nbconvert --execute` | reduced | 29 of 29 code cells, 50 s, no error; same numbers as the reduced experiments of the job |
| Login node | pixi `pora`, the command of step 5 in section 5 | reduced | 57 s, no error |

After the two full runs, we changed the text of three markdown cells. The code cells did not change.
Job 26171683 and the login node run used the final file.

Step 4 of job 26171607 compares each number of the notebook with the results file of the same job.
The command is `python -m fundamentals.mppi.experiments --compare A.json B.json`. It does not compare the timing.

Run it on Kaggle:

1. Make a folder with the notebook and a file `kernel-metadata.json`.
2. Put your Kaggle user name in place of `KAGGLE_USER`.
3. Push the folder with `kaggle kernels push -p FOLDER`.

```json
{
  "id": "KAGGLE_USER/mppi-path-tracking",
  "title": "MPPI Path Tracking",
  "code_file": "mppi_path_tracking.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": "true",
  "enable_gpu": "false",
  "enable_tpu": "true",
  "enable_internet": "true",
  "machine_shape": "TpuV5E8",
  "dataset_sources": [],
  "competition_sources": [],
  "kernel_sources": [],
  "model_sources": []
}
```

For a GPU, set `"enable_gpu": "true"`, `"enable_tpu": "false"` and `"machine_shape": "NvidiaTeslaT4"`.

## 16. API/Interface

```python
from fundamentals.iterative_mpc import scene
from fundamentals.iterative_mpc.path import spline_path
from fundamentals.mppi.controller import CarMppi
from fundamentals.mppi.simulate import run_mppi

track = spline_path(scene.WAYPOINTS_X, scene.WAYPOINTS_Y, scene.PATH_STEP)
mppi = CarMppi(samples=1000, seed=0)             # backend="jax" selects the JAX engine
run = run_mppi(mppi, track, obstacles=scene.OBSTACLES)
print(run.summary())                              # the same record as the MPC lesson
```

| Call | Purpose |
|---|---|
| `core.MppiConfig(horizon, samples, temperature, sigma, alpha, exploration, smooth_window, feasible_plan)` | The numbers of the algorithm |
| `core.Mppi(config, rollout, cost, seed).plan(x0, **context)` | One cycle for your own model and cost; returns an `MppiPlan` |
| `rollout(x0, tries, **context) -> (states, applied)` | Your model: drives `K` tries, returns the states and the inputs after the limits |
| `cost(states, applied, **context) -> (K,)` | Your cost: one number for each rollout |
| `controller.CarMppi(backend="numpy" or "jax", seed, slots, **changes)` | The car controller. `slots` is the largest number of obstacles in the cost. |
| `CarMppi.plan(state, ref, obstacles, keep_samples, commit)` | One cycle for the car; `keep_samples` keeps the rollouts for a drawing |
| `simulate.run_mppi(mppi, track, obstacles, sensor="nearest" or "all", ...)` | The closed loop |
| `viz.run_gif(track, car, run, obstacles, path)` | The animation of a run that kept its plans and samples |
| `python -m fundamentals.mppi.experiments --help` | `--quick`, `--only`, `--host`, `--workers`, `--out`, `--timing-key`, `--compare`, `--tolerance` |
| `python -m fundamentals.mppi.build_notebook --help` | `--check`, `--markdown`, `--out` |

## 17. Verification

| Check | Command | Result on 2026-12-08 |
|---|---|---|
| Tests | `pixi run --frozen -e pora python -m pytest -q fundamentals/mppi` | 47 passed |
| Full job | `tools/submit.sh slurms/mppi_lesson.sh` | Job 26171607: COMPLETED in 5 min 35 s |
| Experiments | Step 1 of the full job | 154 s with 32 processes |
| Notebook, CPU node | Step 3 of the full job | 29 of 29 code cells in 162 s, no error |
| Notebook against the results file | Step 4 of the full job | The same numbers; timing not compared |
| GPU job | `tools/submit.sh slurms/mppi_accelerator.sh` | Job 26171642: COMPLETED in 1 min 6 s on NVIDIA H200 NVL |
| Notebook, GPU node | Step 2 of the GPU job | 48 s, no error, device `gpu` |
| Notebook, reduced mode, CPU node | `tools/submit.sh --export=ALL,QUICK=1 slurms/mppi_lesson.sh` | Job 26171683: COMPLETED in 1 min 52 s; notebook 50 s, no error |
| Notebook, reduced mode | Step 5 of section 5, on a login node | 57 s, no error |
| Notebook is up to date | `pixi run --frozen -e pora python -m fundamentals.mppi.build_notebook --check` | Exit status 0 |
| Repository examples | The four scripts of `third_party/python_simple_mppi/scripts`, without a change | 3 of 4 ran to the end. `mppi_pathtracking.py` ended its 1000 steps; its video save did not end in our time window. |

What the tests compare with:

| Our code | Independent reference | Test |
|---|---|---|
| Weights | `scipy.special.softmax` | `test_weights_sum_to_one_and_equal_the_softmax` |
| Moving average | A plain loop, and the filter of the repository | `test_moving_average_equals_a_plain_loop`, `test_moving_average_equals_upstream` |
| One cycle | The pendulum and the path tracking controller of the repository, on the same noise | `test_cycle_equals_the_upstream_pendulum_controller`, `test_cycle_equals_the_upstream_path_tracking_controller` |
| MPPI on a linear system | The LQR of `fundamentals/closed_loop`, and a QP | `test_linear_system_mppi_approaches_the_lqr_optimum`, `test_linear_system_lqr_reference_equals_the_qp` |
| Car model and rollout | The model of `fundamentals/iterative_mpc` | `test_bicycle_step_equals_the_model_of_the_mpc_lesson`, `test_rollout_inside_the_limits_equals_the_model_rollout` |
| Cost | The objective of the MPC lesson | `test_cost_equals_the_objective_of_the_mpc_lesson` |
| JAX engine | The NumPy engine, with 64-bit numbers | `test_jax_rollout_equals_the_numpy_rollout`, `test_jax_cycle_equals_the_numpy_cycle` |
| Results file | The keys that this lesson cites | `test_results_file_holds_the_numbers_of_the_lesson` |

The same code on a second machine:

| Item | Value |
|---|---|
| Command | `python -m fundamentals.mppi.experiments --compare` of the results file with the notebook results of job 26171642 |
| Second machine | Host `node-cf82`, AMD EPYC 9555 64-Core Processor, Python 3.12.16, NumPy 2.5.5 |
| Numbers that differ | 403 of 1023, all in the closed-loop experiments E3, E4, E5 and E7 |
| Numbers that are equal | Each number of E1 and E2 |
| MPPI lap error of E4 | 0.107 m on each machine |
| MPPI runs of E5 at the goal | 29 of 30 in the results file, 30 of 30 on the second machine |
| MPPI runs of E5 inside the margin | 18 of 30 in the results file, 16 of 30 on the second machine |
| Cause | Not isolated. The CPU type and the package versions differ. A closed loop makes a small rounding difference larger. |

### What did not run, and what the tests do not cover

| Item | State |
|---|---|
| Kaggle | No push and no run from here. The kernel folder with the notebook and its metadata file is ready. |
| TPU | No run. The cluster has no TPU. The notebook selects a TPU through JAX, and we did not test this path. |
| Colab | No run. |
| `pip install` cell of the notebook | It ran, and each package was present. The install path itself did not run. |
| Savitzky-Golay filter of the paper | Not implemented. The lesson has the moving average of the repository. |
| Pendulum and cart-pole | Not lessons here. The pendulum controller of the repository is a test oracle. |
| A fix for the stuck runs of section 12 | Not tested. |
| A plant that differs from the model | Not done. No physics simulator and no real car. |
| Compute times | Medians on shared nodes. Read them as orders of magnitude. |
| Stability or safety proof | None. A sampled plan gives no guarantee. |

## 18. What is from the paper, from the repository, and ours

| Part | Origin |
|---|---|
| The algorithm, the weights, the limits in the model, the input price `gamma` | Paper, Algorithms 1 and 2 and section III-D |
| Four steps as the teaching order | Repository `python_simple_mppi` |
| The fan with the plan, the car in the middle, the small map, the gauges | Repository. We copied no code and no image. |
| The moving average with the correction at both ends | Repository; our function gives the same numbers (test) |
| All Python code in this folder | Ours, written from the equations |
| The car, the track, the obstacles, the cost weights, the baseline | Our lesson `fundamentals/iterative_mpc` |
| The rate limits in the model and the stored plan after the limits | Ours |
| The penalties for the lane, the speed and the obstacle circles | Ours |
| The LQR test with the input price `lambda / (2 sigma^2)` | Ours; the theory is in section III of the paper |
| The JAX engine | Ours |
| The color scale for the weight, the driven path, the image with five moments | Ours |
| Experiments E1 to E7, the notebook and its builder | Ours |
| The analogies | Ours |
