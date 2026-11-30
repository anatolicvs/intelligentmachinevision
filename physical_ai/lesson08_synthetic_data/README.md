# Lesson 08: every number of a synthetic data set comes from code you can check

## Overview

Synthetic data is a program. Distributions make the scenes, the renderer makes an ID image, and a formula makes the score.
Each of the three can be wrong without an error message.
The Isaac Sim course names two gaps between synthetic and real images: the appearance gap and the content gap.
Randomization narrows both, but only with the right distributions.
This lesson checks a randomizer before any render and derives labels from ID images.
Then it scores detections with the average precision (AP).

| Item | Value |
|---|---|
| Sources | Isaac Sim, [Generating a Synthetic Dataset Using a Replicator](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/synthetic-data-generation-for-perception-model-training-in-isaac-sim/04-generating-a-synthetic-dataset-using-a-replicator.html): four sections. "Applying Domain Randomization (DR)" and "Additional Features"; "Annotations With KITTI Writer" and "Assign Semantic Labels". |
| | Isaac Sim, [Domain Randomization With Replicator](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/synthetic-data-generation-for-perception-model-training-in-isaac-sim/03-domain-randomization-with-replicator.html): section "The Simulation to Real Challenge" |
| | Isaac Sim, [Fine-Tuning and Validating an AI Perception Model](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/synthetic-data-generation-for-perception-model-training-in-isaac-sim/05-fine-tuning-and-validating-an-ai-perception-model.html): section "Validate the Model on the Validation Set" |
| | Sim-to-Real SO-101, [Strategy 1: Domain Randomization](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/09-strategy1-dr-teleop.html): section "Code Tour: Domain Randomization Implementation" |
| | Isaac Lab, [Distill a Student Policy](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/train-a-robot-arm/06-distilled-policy.html): section "From Camera Pixels to Policy Input" |
| | Physical AI Agent Bootcamp, [Add Machine Perception](https://docs.nvidia.com/learning/physical-ai/physical-ai-agent-bootcamp/latest/lab-1-rtx-viewport/give-r17-machine-perception.html): section "Machine Perception: Semantics + Lidar" |
| Your file | [`exercise.py`](exercise.py): 15 functions in 3 tasks and 1 extension |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): the randomizer values of the pages, a scene sampler, renders through lesson 07, a detector model, plots |
| Deeper lessons in this repository | [Lesson 07](../lesson07_sensors/README.md) renders the ID images. [`pora_solutions/ch10/exercises/object_detection.ipynb`](../../pora_solutions/ch10/exercises/object_detection.ipynb) trains a real detector. |
| Time | About 2.5 hours, 1 more hour for the extension |
| After this lesson | You can find a randomizer that draws impossible values. You can turn an ID image into boxes, occlusion, truncation and KITTI lines. You can say why "78 % mAP" is not "78 % correct". |

The NVIDIA pages have no open license. This lesson states their ideas in its own words and cites each page by its URL and section.

```mermaid
flowchart LR
    C[randomizer: distributions] -->|Ex 1: check before you render| S[scenes]
    S --> R[lesson 07 render: ID image]
    R -->|Ex 2: labels from IDs| L[boxes, occlusion, truncation, KITTI]
    L --> D[detector]
    D -->|Ex 3: match, PR curve| AP[AP: an area]
    AP -->|Ex 4: other forms, IoU sweep| MAP[mAP]
```

| Term | Meaning in this lesson |
|---|---|
| randomizer | The distributions that set the scene at each reset: positions, lights, colors |
| reset | The start of a new episode or frame; the randomizer draws new values |
| ID image | The shape index of the first surface at each pixel (lesson 07) |
| occlusion | The share of an object's pixels that other objects hide |
| truncation | The share of an object's pixels that lie outside the image |
| IoU | Intersection over union of two boxes |
| true positive | A detection whose box matches a free ground-truth box with IoU at or above the threshold |
| precision, recall | Correct detections over all detections; found objects over all objects |
| AP | The area under the precision-recall curve, as a step sum over the score thresholds |

## Prerequisites

| Item | Value |
|---|---|
| Environment | `pora`. It renders with the NumPy API of the lesson 07 solution and needs no Newton and no pxr. SciPy, scikit-learn and Ultralytics serve as oracles in the same interpreter. |
| Working directory | The repository root |
| Private copy of the NVIDIA pages | Not needed. Only `check.py cite` and `check.py copycheck` read it. |
| Background | [Lesson 07](../lesson07_sensors/README.md) (ID images). Probability: the normal and the uniform distribution. |

## Quickstart

```bash
pixi run --frozen -e pora python physical_ai/check.py run --lesson 08
pixi run --frozen -e pora python physical_ai/lesson08_synthetic_data/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 18 open tests.
The second command writes your figures and results to `figures/quick/exercise/`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
All numbers come from [`figures/results.json`](figures/results.json) (Slurm job 26042418, 2026-11-30) or from the test that the text names.

### Ex 1: check the randomizer before you render

A randomizer is a set of probability distributions. You can audit each one in closed form before you render a single frame.
Three questions find most faults. Can a draw take an impossible value? Does the draw vary at all? Who shares a draw?

The share of a normal distribution below zero follows from its two parameters.

```math
\textcolor{#c05192}{P}(\textcolor{#168874}{I} \lt 0) = \Phi\!\left(-\frac{\textcolor{#3078db}{\mu}}{\textcolor{#bd601c}{\sigma}}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{P} &\quad \textcolor{#c05192}{\textbf{probability}\text{: of a negative draw}}
\\ \textcolor{#168874}{I} &\quad \textcolor{#168874}{\textbf{draw}\text{: one light intensity}}
\\ \textcolor{#3078db}{\mu} &\quad \textcolor{#3078db}{\textbf{mean}\text{: of the normal distribution}}
\\ \textcolor{#bd601c}{\sigma} &\quad \textcolor{#bd601c}{\textbf{standard deviation}\text{: its spread}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/05_gaussians.py`](../../interactive_math/foundations/05_gaussians.py).

**Analogy.** Shuffle a deck and look at it before the game. A missing ace spoils every hand that follows.

**Do.** Fill in `audit`, `exposure_factor` and `reset_draws`. Use `math.erfc` for $`\Phi`$: the tests use SciPy as the oracle (`[forbid]`).

**Observe.** The randomizer values of the pages, audited (key `randomizer.audit`):

| Value | Distribution on the page | Audit |
|---|---|---|
| light intensity | normal, mean 100000, standard deviation 600000 | 43.38 % of the draws are negative |
| light on or off | a choice of one True and three False | the light is on in 25 % of the frames |
| object scale | uniform from 0.01 to 0.01 | standard deviation 0: a constant |
| dome exposure | uniform from -4 to 3 stops | 57.14 % of the resets are darker than the base |

200000 draws confirm the first and the last line: 43.28 % and 57.12 % (key `randomizer.monte_carlo`).
A stop doubles the light, so a uniform draw in stops is not uniform in brightness. The factor runs from 1/16 to 8, with the median 0.71 and the mean 1.64.

![The audited distributions and the two ways to share a draw](figures/lesson08_randomizer.png)

The code tour of the SO-101 course draws its samples with the shape (1,): one value for each call.
The Isaac Lab tutorial draws in `reset(env_ids)`, one value for each environment, and keeps it for the episode.
Two environments over 4000 resets show the difference (key `randomizer.resets`). Each column passes the Kolmogorov-Smirnov test against the uniform distribution in both cases.
With one draw per environment the two environments correlate with r = 0.023. With one draw per call they correlate with r = 1.0: every environment sees the same scene change.

**Teach back.** A randomizer passes a histogram check of each parameter. Why can the data set still lack variety?

<details>
<summary>Model answer</summary>

A histogram checks each parameter alone. It does not show that parallel environments share one draw, or that two parameters move together.
Check the joint draws too, for example the correlation between environments.

</details>

**Gap check.** Compute $`\Phi(-1/6)`$ from a normal table: about 0.434. Compute the darker share of the exposure: 4 of the 7 stops lie below 0.
Then reread "Additional Features" of the Replicator page and "Code Tour: Domain Randomization Implementation" of the SO-101 course.

**Source pitfall.** The Replicator page draws the light intensity from a normal distribution with mean 100000 and standard deviation 600000.
43.38 % of these draws are negative, and the page does not say what the renderer does with a negative light.
`test_ex1_a_normal_light_is_negative_43_percent_of_the_time` checks the share against SciPy and 200000 draws.

### Ex 2: labels come from the ID image

The ID image tells for each pixel which object it shows. A table turns the object into a class, as the bootcamp maps the semantic ID 17 to its class.
Everything else follows from pixel counts. The box spans the object's pixels. Occlusion compares the pixels in the scene with the pixels of the object alone.
Truncation compares the object alone in the image with the object alone on a wider canvas.

```math
\textcolor{#3078db}{o} = 1 - \frac{\textcolor{#168874}{n_{\mathrm{scene}}}}{\textcolor{#168874}{n_{\mathrm{alone}}}},
\qquad
\textcolor{#3078db}{t} = 1 - \frac{\textcolor{#168874}{n_{\mathrm{alone}}}}{\textcolor{#168874}{n_{\mathrm{wide}}}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{o} &\quad \textcolor{#3078db}{\textbf{occlusion}\text{: hidden share}}
\\ \textcolor{#168874}{n_{\mathrm{scene}}} &\quad \textcolor{#168874}{\textbf{pixels}\text{: of the object in the scene}}
\\ \textcolor{#168874}{n_{\mathrm{alone}}} &\quad \textcolor{#168874}{\textbf{pixels}\text{: of the object alone, same image}}
\\ \textcolor{#3078db}{t} &\quad \textcolor{#3078db}{\textbf{truncation}\text{: share outside the image}}
\\ \textcolor{#168874}{n_{\mathrm{wide}}} &\quad \textcolor{#168874}{\textbf{pixels}\text{: of the object alone, wider canvas}}
\end{aligned}
```

**Analogy.** A class photo with a name list. The list tells who stands where, and a hand in front of a face does not change the name.

**Do.** Fill in `label_image`, `boxes_from_ids`, `visibility`, `occlusion_level`, `to_kitti` and `from_kitti`.
Two traps. The right and bottom edges of a box are the last pixel plus one. Our KITTI lines store truncation as a number, but occlusion as a level 0, 1 or 2.

**Observe.** 50 random scenes of 320 x 240 pixels, rendered by lesson 07 (key `labels`).
They hold 245 objects in view; the image border cuts 35 of them. The occlusion levels are 228 fully visible, 13 partly and 4 largely hidden.

![Classes, boxes, occlusion and truncation of one scene](figures/lesson08_labels.png)

The crate at the bottom left has the truncation 0.55, and the ball at the right edge 0.09. A ball behind another ball has the occlusion level 2: largely hidden.
The KITTI lines of this scene are in key `labels.example_kitti`.
Three tests build scenes with known answers. A box alone covers exactly the pixel centers inside the hull of its projected corners.
A wall half behind a board has the occlusion 0.5. A board centered on the image border has the truncation 0.5.

**Teach back.** The Replicator page can derive labels from prim names. Why do labels from the ID image stay correct when you rename a prim?

<details>
<summary>Model answer</summary>

The ID image comes from the geometry that the renderer hits, and a table maps each ID to its class.
A name is a convention. The page strips prefixes such as SM, and a renamed prim falls into another class.

</details>

**Gap check.** The wall of the occlusion test stands 5 m in front of the camera, centered, 4 m wide. A board 3 m away covers x from -2 m to 0 m.
The edge x = 0 projects onto the image center at any depth. So the board hides every wall pixel left of the center: half of them by symmetry.
Then reread "Annotations With KITTI Writer" of the Replicator page.

### Ex 3: AP is an area, not an accuracy

A detector gives boxes with scores. Matching in order of falling score makes each detection a true or a false positive.
Each score threshold gives one point of a precision-recall curve. AP is the area under that curve, as a step sum.
Recall divides by all objects, also the ones that no detection found.

```math
\textcolor{#3078db}{\mathrm{AP}} = \sum_{k} \big(\textcolor{#168874}{R_k} - \textcolor{#168874}{R_{k-1}}\big)\,\textcolor{#c05192}{P_k}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\mathrm{AP}} &\quad \textcolor{#3078db}{\textbf{average precision}\text{: an area}}
\\ \textcolor{#168874}{R_k} &\quad \textcolor{#168874}{\textbf{recall}\text{: at threshold } k \text{; } R_0 = 0}
\\ \textcolor{#c05192}{P_k} &\quad \textcolor{#c05192}{\textbf{precision}\text{: at threshold } k}
\end{aligned}
```

**Analogy.** A fishing net judged over all mesh sizes. A fine mesh catches every fish and much weed; a coarse one catches few fish and no weed. AP rates the whole range.

**Do.** Fill in `iou`, `match`, `pr_curve` and `average_precision`.
Two traps. Equal scores pass a threshold together. Recall divides by the number of objects, not by the number of true positives.

**Observe.** A detector model runs on the labels of the 50 scenes (key `ap`). It is a model, not a network: it finds an object with a probability that falls with the occlusion.
It adds a few false boxes with low scores. 243 objects count as ground truth.

| Detector | Detections | Correct | AP | Precision at score 0.5 | Recall at score 0.5 |
|---|---|---|---|---|---|
| model detector | 253 | 216 | 0.862 | 0.930 | 0.819 |
| cautious detector: only its sure hits | 76 | 76 | 0.313 | 1.0 | 0.313 |

![Precision-recall curves of the two detectors](figures/lesson08_pr.png)

Every detection of the cautious detector is correct, and its AP is 0.313. Its area ends where its recall ends.
scikit-learn sees only the detections. On the list of the model detector it reports 0.970, because it counts only the objects that the list holds.

**Teach back.** A report says "78 % mAP". What fraction of the detections are correct?

<details>
<summary>Model answer</summary>

The number does not say. AP is an area over all thresholds, not a share of correct detections at one threshold.
The cautious detector has 100 % correct detections and an AP of 0.313. Ask for precision and recall at the threshold of use.

</details>

**Gap check.** Five detections, all correct, for ten objects. Each step adds a recall of 0.1 at precision 1, so the AP is 0.5.
Then reread "Validate the Model on the Validation Set" of the fine-tuning page.

**Source pitfall.** The fine-tuning page reads an mAP of 78 % as "78 % accuracy" across all classes.
AP is not an accuracy. `test_ex3_every_detection_right_is_not_ap_one` builds a detector whose detections are all right, with an AP of 0.5.

### Ex 4 (extension): other forms of AP, and AP over IoU thresholds

The step sum is one form of AP. Other tools first replace each precision by the best precision at a higher recall, the envelope.
Then they integrate the envelope at all points or average it at 101 recalls. A third form integrates a line through it at 101 recalls.
A stricter IoU threshold turns more detections into false positives, so AP falls.

**Analogy.** Three ways to measure the area under a staircase. Count the steps, sample the height at 101 places, or lay a ramp over it.

**Do.** Fill in `ap_forms` and `map_over_iou`.

**Observe.** One curve, four forms (key `ap.forms`): step sum 0.8620, envelope 0.8675, mean of 101 samples 0.8604, trapezoid 0.8640.
Ultralytics' `compute_ap` gives 0.8640, the same as our trapezoid form. The test allows 1e-6.
AP falls from 0.862 at IoU 0.50 to 0.535 at IoU 0.75 and 0.0 at IoU 0.95. The mean over the ten thresholds is 0.493 (key `ap.map`).

**Teach back.** Two papers report AP for the same detector: 0.86 and 0.49. Can both be right?

<details>
<summary>Model answer</summary>

Yes. The first is AP at IoU 0.5; the second is the mean over IoU 0.50 to 0.95. The form of the envelope adds a smaller difference.

</details>

**Gap check.** Precision 1 up to recall 0.5 and nothing after it. The mean of 101 samples counts the 51 recalls from 0.00 to 0.50, so it is $`51/101 = 0.505`$.
The step sum gives 0.5.

### Recall questions

Later lessons ask these questions again.

| Question | Lesson that asks again |
|---|---|
| What does a randomizer that draws once per call do to parallel environments? | Lessons 10 and 11: events at reset |
| Which two pixel counts give the occlusion of an object? | Lesson 13: labels of a data set |
| Why does recall divide by all objects, not by the detections? | Lesson 11: success rates and their error bars |

## Not run here

| NVIDIA page | Step | Why this lesson does not run it |
|---|---|---|
| Isaac Sim, Generating a Synthetic Dataset Using a Replicator | Replicator in Isaac Sim: the warehouse, the pallet jacks, the RGB images | Isaac Sim does not install here (lesson 00). The SimReady assets have NVIDIA terms. Our scenes use boxes and spheres. |
| Isaac Sim, Fine-Tuning and Validating an AI Perception Model | DetectNet_v2 training with TAO in Docker, the LOCO test images | Docker and an NGC key. The detector here is a model with known behavior. |
| Sim-to-Real SO-101, Strategy 1 | Teleoperation in Isaac Lab with domain randomization | Isaac Sim and a real leader arm |
| Bootcamp, Add Machine Perception | The semantic image of `ovrtx` and its colors in the browser | `ovrtx` needs glibc 2.35. Lesson 07 renders the ID image instead. |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `audit(dist)` | Ex 1 | `{"mean", "std", "negative_share", "constant"}` |
| `exposure_factor(low_stops, high_stops)` | Ex 1 | `{"darker_share", "median", "mean", "min", "max"}` |
| `reset_draws(rng, n_resets, n_envs, low, high, per_env=True)` | Ex 1 | Draws (n_resets, n_envs) |
| `label_image(ids, table)` | Ex 2 | Class id per pixel |
| `boxes_from_ids(ids)` | Ex 2 | `{index: (left, top, right, bottom)}` |
| `visibility(ids, solo, wide)` | Ex 2 | `{index: {"occlusion", "truncation"}}` |
| `occlusion_level(occlusion)` | Ex 2 | 0, 1 or 2 |
| `to_kitti(rows)`, `from_kitti(text)` | Ex 2 | KITTI label lines, and back |
| `iou(a, b)` | Ex 3 | (N, M) |
| `match(boxes, scores, gt, threshold=0.5)` | Ex 3 | True positives (bool per detection) |
| `pr_curve(scores, is_tp, n_gt)` | Ex 3 | `(recall, precision)` at each distinct score |
| `average_precision(scores, is_tp, n_gt)` | Ex 3 | AP as a step sum |
| `ap_forms(recall, precision, method)` | Ex 4 | AP by `"envelope"`, `"coco"` or `"trapezoid"` |
| `map_over_iou(images, thresholds=None)` | Ex 4 | `{"ap": {threshold: AP}, "mean"}` |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python physical_ai/check.py run --lesson 08` | Tests `exercise.py` |
| `pixi run --frozen -e pora python physical_ai/check.py show 08 average_precision` | Prints our solution of one function |
| `pixi run --frozen -e pora python physical_ai/lesson08_synthetic_data/run.py` | Writes the figures and `results.json` of our solution |

## Verification

| Check | Command | Result on 2026-11-30 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --lesson 08` | `DONE`: 18 passed in 3.9 s (CPU, job 26042418) |
| The scaffold | `pixi run --frozen -e pora python physical_ai/check.py run --lesson 08` | `OPEN`: 18 open, 0 passed, 0 failed (job 26042418) |
| Figures | `pixi run --frozen -e pora python physical_ai/check.py figures --lesson 08` | 3 PNG files and `results.json`; `run.py` 11.9 s (job 26042418) |
| Citations | `pixi run --frozen -e pora python physical_ai/check.py cite --lesson 08` | 9 references, every fact on its page |
| Copy check | `pixi run --frozen -e pora python physical_ai/check.py copycheck --lesson 08` | 0 findings in 8 files |
| Audit | `pixi run --frozen -e pora python physical_ai/check.py audit --lesson 08` | 0 errors |
| Slurm, CPU | `tools/submit.sh --export=ALL,LESSONS="07 08 15" slurms/physical_ai.sh` | Job 26042418: status 0 (all rows above) |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py physical_ai/lesson08_synthetic_data/README.md` | 0 `long` findings |
| Formula cards | `python3 tools/formula_check.py check physical_ai/lesson08_synthetic_data/README.md` | 0 errors |

| Not tested | Reason |
|---|---|
| A trained detector | The detector is a model with known miss and false-positive rates. The point of the lesson is the score, not the network. |
| RGB images, textures and lights | The labels come from ID images; colors do not change them |
| What a renderer does with a negative light | No renderer of this repository has lights with signed intensity |
