# Reward and KL: Why a Reward Alone Breaks a Generator

A generator makes 3D shapes, and a camera scores them. The camera sees the front of a shape, not its back.
If only the camera teaches the generator, the pictures get better and the backs fall apart.
A second term, the Kullback-Leibler divergence (KL), keeps the generator close to a teacher that knows whole shapes.
This lesson shows the effect with two numbers per shape, on a CPU. A formula gives the exact answer.
The same objective trains the image-to-3D model FLiTo and fine-tunes language models with rewards.

## 1. Overview

<p align="center">
  <img src="assets/flow_rl-reward-kl.png" alt="Noise goes into a one-step generator that makes shapes. The reward sees only the visible coordinate a. A helper network learns the score of the shapes, and the KL term compares it with the teacher. Reward and KL give one move for each shape, and the generator follows it." width="860">
</p>

*Read from left to right. The dashed arrow closes the loop: the generator follows the move.*

| Item | Value |
|---|---|
| Question | What does a reward do to the part of a shape that it cannot see? |
| Shape | A point `(a, b)`. The camera sees `a`. The back of the object is `b`. |
| Teacher | Eight good shapes: Gaussian clusters on a ring, with standard deviation 0.10 |
| Reward | High when `a` is near 2.2, the value in the photo. It never looks at `b`. |
| Code | [`toy.py`](toy.py), [`generator.py`](generator.py), [`discrete.py`](discrete.py), [`experiments.py`](experiments.py) |
| Tests | 6 tests in [`tests/test_reward_kl.py`](tests/test_reward_kl.py) |
| Numbers | [`figures/reward_kl_results.json`](figures/reward_kl_results.json): mean of three seeds, 20,000 shapes for each seed |

## 2. The objective

$$\max_q \; \mathbb{E}_{x \sim q}\,[\,r(x)\,] \;-\; \beta \, \mathrm{KL}(q \,\|\, p)$$

| Symbol | Meaning |
|---|---|
| `q` | The distribution of the shapes that the generator makes |
| `p` | The distribution of the teacher |
| `r(x)` | The reward of the shape `x` |
| `beta` | The price for leaving the teacher |

The best answer has a closed form: $`q^*(x) \propto p(x)\, e^{r(x)/\beta}`$.
It keeps every shape that the teacher knows and prefers those with a high reward.
A shape with `p(x) = 0` stays impossible, no matter how much the camera likes it.
Here `p` is a sum of Gaussians and the reward is a parabola.
Therefore $`q^*`$ is a sum of Gaussians too ([`toy.py`](toy.py), `best`).

## 3. How the generator learns

The generator makes a shape from noise in one network call. Each training step has three parts.

1. The generator makes 512 shapes.
2. A helper network learns the score of these shapes. The score is the slope of the log density.
3. Each shape gets a move: up the slope of the reward, and down the slope of the KL.

The KL slope needs two scores. The teacher gives the score of good shapes. The helper gives the score of the current shapes.
The code adds noise to a shape before it compares the two scores, because clean clusters do not overlap.
This method is distribution matching distillation (Yin et al., [arXiv 2311.18828](https://arxiv.org/abs/2311.18828)).
The flow matching lesson explains velocity, noise level and score: [`../../fundamentals/flow_matching/`](../../fundamentals/flow_matching/README.md).

## 4. What happens

![Four panels with shapes as points and the photo as a vertical line. With the reward alone, the points lie on the line and outside the gray circles.](figures/01_reward_and_kl.png)

*Each dot is one shape. The yellow line is the photo. Gray circles are the shapes that the teacher knows. A red dot is a broken shape: more than three standard deviations from each of them.*

| Training | Picture error | Broken shapes | Mean `log p` of the teacher |
|---|---|---|---|
| Start: rough copy of the teacher | 2.29 | 12 % | -2.5 |
| Reward only | 0.04 | 98 % | -13.7 |
| KL only | 2.26 | 9 % | -1.7 |
| Reward and KL, `beta = 1` | 0.15 | 15 % | -3.7 |
| Reward and KL, `beta = 3` | 0.25 | 10 % | -2.1 |

The reward alone gives the smallest picture error and the worst shapes. A score that uses only the picture ranks it first.
With the KL term, the shapes move to the three clusters near the photo, and 85 % of them stay whole.

FLiTo reports the same pattern on real objects (Chan et al., [arXiv 2612.29504](https://arxiv.org/abs/2612.29504), ablation tables).
Without the KL term, its pictures from new views get better: FID 14.6 against 16.4, where lower is better.
Its shape error grows from 0.006 to 0.206. A robot touches the shape, not the picture.

## 5. The price `beta`

![Picture error against the mean log density of the teacher. The learned points follow the curve of exact answers from below.](figures/02_weight_of_kl.png)

*Up and to the left is better. The gray curve shows the exact best answer for each price.*

| `beta` | Picture error, learned | Picture error, exact | Broken, learned | Broken, exact |
|---|---|---|---|---|
| 0.1 | 0.04 | 0.18 | 87 % | 12 % |
| 0.3 | 0.07 | 0.27 | 71 % | 3 % |
| 1 | 0.15 | 0.34 | 15 % | 1 % |
| 3 | 0.25 | 0.36 | 10 % | 1 % |
| 10 | 0.41 | 0.46 | 10 % | 1 % |

The learned generator does not reach the exact answer. Two facts explain the gap.

- The KL term compares noisy shapes. Noise hides a part of the difference, so the same `beta` holds the generator less.
- One network call is a smooth map. It cannot tear the noise apart, so some points always lie on the bridges between clusters. KL only leaves 9 % broken shapes for this reason.

In this toy, one helper update for each generator update works as well as five.
At `beta = 1` they give 12 % and 15 % broken shapes, and the ranges of the three seeds overlap.
FLiTo uses ten updates and much larger networks.

## 6. The link to language models

A shape is a pair of numbers, so the reward has a slope that the generator can follow.
An answer in words has no slope. Post-training of language models then uses the policy gradient: sample answers, score them, make good ones more likely.
The objective is the same, and the exact answer is the same. [`discrete.py`](discrete.py) shows it with eight answers and one probability each.

| Training | Result |
|---|---|
| Reward only | One answer gets 99.9 %, although a second one has the same reward |
| Reward and KL, `beta = 1` | 29.8 %, 35.1 % and 35.1 % for three answers. The largest difference to the exact answer is 0.0001. |

| Here | In RL post-training |
|---|---|
| Teacher `p` | Reference model |
| Generator `q` | Policy |
| Camera that sees only `a` | Reward model with blind spots |
| Broken shapes with a good picture | Reward hacking |
| `beta` | Weight of the KL penalty |

## 7. Run it

Run all commands from the repository root. The tests take 5 to 7 seconds on a CPU node:

```bash
pixi run --frozen python -m pytest -q reinforcement_learning/reward_kl/tests
```

The 24 training runs take about one minute with one core for each run:

```bash
pixi run --frozen python -m reinforcement_learning.reward_kl.experiments
```

On a Slurm cluster:

```bash
sbatch slurms/reward_kl.sh
```

Question: set `WIDTH = 0.1` in [`toy.py`](toy.py), and the reward gets stricter. What happens to the broken shapes at `beta = 1`?
The reward is then nine times as large. The objective is the same as with `beta = 1/9`, so look at the first row of section 5.

## 8. What the tests check

| Test | Independent check |
|---|---|
| Slopes of the reward and of the teacher | Finite differences |
| Exact answer | Numerical sum on a grid of 641,601 points |
| No better answer exists | 400 random other distributions, none has a higher objective |
| Slope of the generator weights | Finite differences |
| Policy gradient | The closed form, and the collapse without KL |
| Reward only | Picture error falls below a tenth, and more than 90 % of the shapes break |
