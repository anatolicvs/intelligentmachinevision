# SketchVLM for VLA: a Sketch between Language and Action (`vla/sketchvlm.md`)

Paper: Collins, Bolton, H. H. Nguyen, Taesiri, Bui, A. T. Nguyen.
"SketchVLM: Vision language models can annotate images to explain thoughts and guide users". EMNLP 2026.
Address: [arXiv 2604.22875](https://arxiv.org/abs/2604.22875), version 3 of 2026-08-31. Project page: <https://sketchvlm.github.io/>.
Code: <https://github.com/Brandon-Collins7/sketchvlm>, commit `b82f1ae` of 2026-11-30, submodule `third_party/sketchvlm`.
The code has no license file. This repository copies no file of it.
We read the paper and the code on 2026-12-08.

## 1. Overview

A vision-language-action model (VLA) gets an image and a sentence. It must give motor commands.
SketchVLM does the first half of this work, and it shows the result.
A vision-language model (VLM) writes a few strokes as text. A small program draws them on the image.
A person sees where the model wants to go, before a motor moves.

**Analogy.** A driver asks for the way. A friend can say "go left at the church, then right".
A better friend takes a pen and draws the route on the map.
The map has squares with names such as C4. The friend can also say "from C4 to F2".
SketchVLM gives the VLM this pen and these squares.

SketchVLM is not a VLA. It trains no model, it has no weights, and it has no robot interface.
The paper does not name robots. The link to VLA in this document is our reading.

| Item | Value | Source |
|---|---|---|
| Kind of system | A harness around a hosted VLM: a grid, one system prompt, a converter from strokes to SVG | Paper, section 3 |
| Training | None. The abstract says "training-free, model-agnostic". | Paper, abstract |
| Output | Strokes as XML text with grid cells such as `x12y20`, one `t` value for each point, and a final answer | Paper, section 3; [`prompts.py:4`][u-prompt] |
| Curve | 2 points give a line. More points give a cubic Bezier curve by least squares. | Paper, section 3; [`utils.py:175`][u-fit] |
| Tasks | 7 image tasks: paths of a ball, mazes, counting, part labels, shapes, dots | Paper, section 4.1 |
| Release | Code, prompts, evaluation scripts, 7 data sets. No license on the code. | Section 6 |

<p align="center">
  <img src="assets/flow_vla-sketchvlm-flow.png" alt="SketchVLM puts a grid on the image of the task, asks a VLM (no training) for stroke text with grid cells and t values, fits Bezier curves and draws an SVG overlay that a person checks. Our example turns the Bezier curves into waypoints, then into action chunks for the robot." width="920">
</p>

*Read the top row from left to right, then the lower row from right to left.*

The solid arrows are SketchVLM. The dashed arrows are our example in [`sketch_lab/`](sketch_lab/sketch.py).

## 2. What a sketch adds between language and action

A sentence is short, but it does not say where. An action chunk says where, but only a robot can read it.
A sketch is between the two. Our example gives the sizes for one path of 0.62 m.

| Layer | Example | Size | Who can check it |
|---|---|---|---|
| Language | "Move the ball along the S curve to the lower right." | 1 sentence | A person, but the path is open |
| Sketch | 3 strokes of 4 grid cells | 36 numbers, 381 characters | A person, on the image |
| Action | 8 chunks of 16 steps at 20 Hz | 248 numbers | A simulator or the robot |

Source of the sizes: experiment E3 in [`sketch_lab/results.json`](sketch_lab/results.json).

| A sketch adds | Evidence |
|---|---|
| A check before motion | A judge model reads the answer from the drawing alone. It agrees with the text answer in 94.2 % (Gemini-3-Pro) and 95.5 % (GPT-5) of the cases. Paper, section 5.8, alignment table. |
| A compact plan | In E3, the sketch needs 7 times fewer numbers than the actions that follow it. |
| No robot data | The VLM gets no training. A new task needs only a new prompt. Paper, abstract. |
| An editable plan | The overlay is a list of strokes. A person can delete or move one stroke. Paper, abstract ("non-destructive, editable"). |

| A sketch does not give | Evidence |
|---|---|
| Depth, gripper state, force | The strokes are in the image plane. Paper, section 3. |
| Timing | A `t` value is a position on the curve from 0 to 1. It is not a time in seconds. Paper, section 3. |
| Speed for a control loop | One call with sketch and grid takes 14 s (Gemini-3.1-Pro) or 31 s (GPT-5). Paper, appendix "Latency and Cost". |
| Better answers | Against the same model without a sketch, the mean gain is 0.7 points (Gemini) and 3.2 points (GPT-5). Section 6. |
| Fine positions on a coarse grid | A grid cell of side c gives an error of c / √6 for each point. Section 5. |

Thus a sketch can only be the slow, high layer of a robot system.
A learned policy or a controller must turn it into actions and must close the loop.

## 3. Where it sits against the VLA designs of this repository

Each cell ends with a source tag. The list below the table gives the file and the line for each tag.
"Ours" marks a statement that we make and that no source gives.

| Design | What the model writes | Size | Robot data for training | A person can check it before motion |
|---|---|---|---|---|
| RT-1 and RT-2 action tokens | Integers. Each one is a bin of one action dimension. [R] | RT-2: 8 integers for each control step, 256 bins. RT-1: 11 tokens. [R] | Yes. RT-2 fine-tunes a VLM on robot actions. [R2] | No. The integers are in the action space. Ours. |
| ACT action chunk | The next actions as one array, by regression in one pass. [A] | 16 steps in our `ActionChunkingVLA`. [A] | Yes, demonstrations. [A] | No. Ours. |
| pi0 flow matching | An action chunk that starts as noise. A network moves it in steps. [P] | 50 actions, 10 Euler steps. [P] | Yes. Flow matching trains the network on action chunks. [P] | No. Ours. |
| GR00T | N1.7: a flow-matching action expert. GR00T 2 adds steering marks on the image. [G] | Marks: 2 pixels for each step, grasp and release. [G] | Yes. The marks come from demonstrations without manual labels. [G] | The marks: yes, on the camera image. [G] |
| `FlowMatchingVLA` of `vla_lab/` | An action chunk by 8 Euler steps of a velocity network. [F] | 16 steps. [F] | Yes, demonstrations. [F] | No. Ours. |
| B-spline tokens (BEAST) | Control points of a curve through the action chunk. [B] | 5 control points for each dimension, 256 bins. [B] | Yes. The bounds of the bins come from action data. [B] | No. The curve is in the action space. Ours. |
| SketchVLM | Strokes on the image: grid cells and `t` values. [S] | In E3: 36 numbers for 0.62 m of path. [E] | No. [S] | Yes. The overlay is on the image. [S] |

| Tag | Source |
|---|---|
| R | [`vla_lab/rt_action_tokens.py:3-5`](vla_lab/rt_action_tokens.py) and line 36 (`VOCAB = 256`) |
| R2 | RT-2 paper, [arXiv 2307.15818](https://arxiv.org/abs/2307.15818), section 3.2 |
| A | [`vla_lab/models.py:250`](vla_lab/models.py) (`ActionChunkingVLA`, L1 regression), line 261 (`chunk_size = 16`) |
| P | [`fundamentals/flow_matching/README.md`](../fundamentals/flow_matching/README.md), section 1.1 and the word list ("Action chunk", "Flow sampler") |
| G | [`vla_lab/models.py:342`](vla_lab/models.py) (action expert); [`vla_lab/gr00t2_methods.py:137`](vla_lab/gr00t2_methods.py) (`steering_marks`), line 162 (`draw_marks`) |
| F | [`vla_lab/models.py:342`](vla_lab/models.py) (`FlowMatchingVLA`), line 359 (`chunk_size = 16`), line 366 (`denoise_steps = 8`) |
| B | [`vla_lab/action_chunk_tokenizers.py:289`](vla_lab/action_chunk_tokenizers.py) (`BSplineTokenizer`) |
| S | SketchVLM paper, abstract and section 3 |
| E | [`sketch_lab/results.json`](sketch_lab/results.json), experiment E3 |

Three points follow from the table.

1. The other designs write in the action space of one robot. SketchVLM writes in the image. Its output fits each robot, and no robot can execute it directly.
2. The steering marks of GR00T 2 are the nearest relative in this repository. A mark is 2 pixels. A sketch is a full path.
3. The B-spline tokens use the same mathematics as the strokes: a few control points for one smooth curve.

Robot papers use the same idea with training. The table quotes their abstracts.

| Paper | What its abstract says | Difference to SketchVLM |
|---|---|---|
| RT-Trajectory, [arXiv 2311.01977](https://arxiv.org/abs/2311.01977) | A policy gets a rough trajectory sketch as its task. | The policy trains on sketches. SketchVLM has no policy. |
| RT-Sketch, [arXiv 2403.02709](https://arxiv.org/abs/2403.02709) | A policy gets a hand-drawn sketch of the goal scene. | A person draws the goal. In SketchVLM the model draws. |
| PIVOT, [arXiv 2402.07872](https://arxiv.org/abs/2402.07872) | A VLM selects from marks on the image, in iterations, without fine-tuning. | PIVOT selects proposals. SketchVLM writes coordinates. |
| RoboPoint, [arXiv 2406.10721](https://arxiv.org/abs/2406.10721) | A tuned VLM gives keypoints on the image for an instruction. | Points, not paths. It needs tuning. |
| TraceVLA, [arXiv 2412.10345](https://arxiv.org/abs/2412.10345) | The method draws past motion on the image as a trace for a VLA. | The trace is an input, not a plan. |
| HAMSTER, [arXiv 2502.05485](https://arxiv.org/abs/2502.05485) | A tuned VLM gives a coarse 2D path. A low-level policy follows it. | The same two layers. SketchVLM is only the high layer, without tuning. |

## 4. Parts that we can use

The code has no license. Thus we can read it and call it from the submodule, but we cannot copy it.
The stroke format and the method come from the paper. Our code in `sketch_lab/` is our own.

| Part | Upstream | What it gives | Use for our VLA work |
|---|---|---|---|
| Prompt format | [`prompts.py:4`][u-prompt], [`prompts.py:141`][u-build] | The system prompt: 6,421 characters, 10 example point lists. `build_system_prompt(res_x, res_y)` sets the grid size. | Ask a VLM for the path of the gripper in the camera image. |
| Stroke format | [`utils.py:582`][u-iter], [`utils.py:595`][u-parse] | `<s1><points>'x12y20',...</points><t_values>...</t_values><id>...</id></s1>` | One text format for a plan. `sketch.parse_strokes` reads it. |
| Grid | [`grid_manager.py:12`][u-grid], [`grid_manager.py:130`][u-recompute] | Labels on the left side and below the image. The cell size adapts to the image. | Set the cell size from the accuracy that the task needs (section 5). |
| Curve fit | [`utils.py:175`][u-fit], [`utils.py:226`][u-split] | Least squares for one cubic curve. A long stroke with a bad fit becomes two curves. | `sketch.bezier_fit_split` gives the same control points (test). |
| Data conversion | [`collab_sketch_with_label.py:1816`][u-eval] | The input is a folder: each image has a text file of the same name with the prompt. | One camera frame and the task sentence of an episode make one sample. |
| Path metric | [`compare_lines.py:300`][u-metric] | For each point of the sketch: the distance to the nearest true point. Mean and mean square. | Score a sketch against the gripper path of a demonstration. `project_points` gives that path in pixels. |
| Alignment check | [`generate_questions.py:10`][u-judge] | A judge model reads the answer from the drawing alone. | Reject a plan if the drawing and the text answer differ. |
| Judge agreement | [`kappa_score_vlm_judge.py:348`][u-kappa] | Cohen kappa with quadratic weights. | Compare a VLM judge with human grades. |

`project_points` is in [`vla_lab/gr00t2_methods.py:127`](vla_lab/gr00t2_methods.py).
The upstream scripts need an API key of a hosted model.

## 5. The example: from a sketch to action chunks

[`sketch_lab/sketch.py`](sketch_lab/sketch.py) holds 205 lines of NumPy code. It calls no model.
A function with perfect sight writes the stroke text. Thus each error comes from the format, not from a model.

**Do.** Run the tests and the three experiments from the root of the repository.

```bash
pixi run --frozen -e pora python -m pytest -q vla/sketch_lab
pixi run --frozen -e pora python -m vla.sketch_lab.demo
```

The first command prints `21 passed, 1 skipped`. The skipped test needs the package `svgpathtools`.
With that package and the submodule, the result is `22 passed`. Four tests use the upstream code as the oracle.
The second command writes [`sketch_lab/results.json`](sketch_lab/results.json) and the figure.

![Left: the true path, the sketch of 3 strokes on a 50 x 50 grid and the steps of the robot. Middle: the error against the cell size. Right: the fit error against the number of points.](sketch_lab/figures/01_sketch_to_action.png)

A stroke gives m points and m values of t. The fit finds the 4 control points of one cubic curve.
The robot later follows this curve.

```math
\textcolor{#3078db}{P^{*}} = \arg\min_{P_0,\dots,P_3} \sum_{j=1}^{m} \left\| \sum_{k=0}^{3} \textcolor{#7d6cc4}{b_k(t_j)}\,\textcolor{#3078db}{P_k} - \textcolor{#168874}{p_j} \right\|^2, \qquad \textcolor{#7d6cc4}{b_k(t)} = \binom{3}{k}(1-t)^{3-k}\,t^{k}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{b_k(t_j)} &\quad \textcolor{#7d6cc4}{\textbf{Bernstein weight}\text{: share of control point } k \text{ at } t_j}
\\ \textcolor{#3078db}{P_k} &\quad \textcolor{#3078db}{\textbf{control point}\text{: one of 4 points of the curve}}
\\ \textcolor{#168874}{p_j} &\quad \textcolor{#168874}{\textbf{stroke point}\text{: center of the named cell}}
\end{aligned}
```

A grid token names a cell, not a point. The center of the cell replaces the true point.
This sets a lowest error for each point that the model names.

```math
\textcolor{#bd601c}{e_{\mathrm{rms}}} = \sqrt{\frac{\textcolor{#7d6cc4}{c}^{2}}{12} + \frac{\textcolor{#7d6cc4}{c}^{2}}{12}} = \frac{\textcolor{#7d6cc4}{c}}{\sqrt{6}}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{e_{\mathrm{rms}}} &\quad \textcolor{#bd601c}{\textbf{grid floor}\text{: RMS distance from point to cell center}}
\\ \textcolor{#7d6cc4}{c} &\quad \textcolor{#7d6cc4}{\textbf{cell size}\text{: side of one square cell in pixels}}
\end{aligned}
```

**Observe.** E1: the error of the sketch against the cell size. The image has 512 x 512 pixels.
Each row is the mean of 200 random positions of the path against the grid.

| Columns | Cell (px) | Grid floor c / √6 (px) | Named points, RMS (px) | Sketch path, mean distance (px) |
|---|---|---|---|---|
| 10 | 51.2 | 20.90 | 21.00 | 12.05 |
| 26 | 19.7 | 8.04 | 7.97 | 4.71 |
| 50 | 10.2 | 4.18 | 4.25 | 2.31 |
| 100 | 5.1 | 2.09 | 2.14 | 1.21 |
| 1000 | 0.5 | 0.21 | 0.21 | 0.28 |

The named points sit on the grid floor. The path error is about 0.57 of the floor.
With 1000 columns, the grid is not the limit. The curve fit is the limit (E2).
1000 is the coordinate range that the paper uses without a grid (section 4.2).

E2: the fit error without a grid. The points are exact and lie on the S curve.

| Points | One cubic curve (px) | Split rule of upstream (px) | Strokes of 4 points (px) |
|---|---|---|---|
| 4 | 19.85 | 19.85 | 19.85 |
| 7 | 13.22 | 1.95 | 1.95 |
| 10 | 12.32 | 2.26 | 0.24 |
| 13 | 11.97 | 1.41 | 0.82 |

One cubic curve cannot draw an S curve, and more points do not help.
Short strokes of 4 points give the lowest error. The prompt must ask for them.

E3: one sketch on a 50 x 50 grid becomes actions. 1 pixel is 1 mm. The speed is 0.10 m/s at 20 Hz.

| Quantity | Value |
|---|---|
| Sketch | 3 strokes, 36 numbers, 381 characters |
| Actions | 124 steps in 8 chunks of 16, 248 numbers, 6.2 s of motion |
| Distance of the robot to the true path | Mean 1.9 mm, largest 5.0 mm |
| Distance at the end point | 7.0 mm |
| Grid floor for this grid | 4.2 mm |

The point robot executes each action without error. Thus the 7 mm at the end come only from the grid.
A real robot adds its own tracking error.

## 6. Checks of the paper against the release

We measured each row on 2026-12-08 with the public data sets and the code at commit `b82f1ae`.

| Claim or fact | Result of the check |
|---|---|
| "+28.5 percentage points" (abstract) | The numbers of the main table give 84.4 against 55.9. The 55.9 is the mean of three other sketching systems. |
| The gain of a sketch for the same model | From the main table: +0.7 points for Gemini-3-Pro and +3.2 points for GPT-5, as the mean of 4 tasks. |
| Data sets: 200 mazes, 100 dot images, 198 ball scenes | The files hold these counts. The dot images have 4 to 35 points. |
| Chance on Ball Drop is 25 % (4 buckets) | The buckets do not have equal counts: 23, 70, 74, 31. A constant answer gives 37.4 %. |
| The README command `--target-cols 50 --min-cell-px 20` | A 512-pixel image gets 26 columns. The ball scenes have 2048 pixels and get 50 columns of 41 pixels. |
| Grid floor on the 198 true ball paths | Cells of 10, 20, 40 pixels give 4.05, 8.29, 16.12 pixels. The formula gives 4.08, 8.16, 16.33. |
| Dots: Gemini-3-Pro has 4.6 px without a grid and 33.2 px with a grid (paper, grid ablation table) | The grid floor of these images is 9.8 px (median cell 24 px). The grid explains a part of the 33.2 px, not all of it. |
| Agreement function `kappa_score` | Equal to scikit-learn to 6 decimals. |
| The option `--only "0,1,5-10"` | The code keeps only 0 and 1. The README promises ranges. |

The paper states the grid result itself: a grid helps GPT-5 and hurts Gemini-3-Pro (section 5.1).
The release holds no result file of the paper runs. Its result files are early runs of September 2025.

## 7. Limits

| Limit | Source |
|---|---|
| No robot, no action, no depth in the paper or in the code | Paper; code at `b82f1ae` |
| Small VLMs such as Qwen2.5-VL-7B do not follow the format well | Paper, limitations |
| The model cannot remove or change a stroke | Paper, limitations |
| A person can trust a wrong drawing too much | Paper, limitations |
| Our example has a model with perfect sight and a point robot in 2D | [`sketch_lab/demo.py`](sketch_lab/demo.py) |
| The checks of the paper numbers use arithmetic on the released data and code, without VLM calls | Section 6 |

**Teach back.** Explain to a friend why a 50 x 50 grid on a 512-pixel image cannot give 1 mm accuracy.
Then explain why one stroke of 13 points is worse than four strokes of 4 points.

**Gap check.** Can you say which layer of HAMSTER the SketchVLM harness can replace, and which layer it cannot?
If not, read section 3 again.

[u-prompt]: https://github.com/Brandon-Collins7/sketchvlm/blob/b82f1ae64972bd0b8db402450284b33acbd5c910/prompts.py#L4

[u-build]: https://github.com/Brandon-Collins7/sketchvlm/blob/b82f1ae64972bd0b8db402450284b33acbd5c910/prompts.py#L141

[u-iter]: https://github.com/Brandon-Collins7/sketchvlm/blob/b82f1ae64972bd0b8db402450284b33acbd5c910/utils.py#L582

[u-parse]: https://github.com/Brandon-Collins7/sketchvlm/blob/b82f1ae64972bd0b8db402450284b33acbd5c910/utils.py#L595

[u-fit]: https://github.com/Brandon-Collins7/sketchvlm/blob/b82f1ae64972bd0b8db402450284b33acbd5c910/utils.py#L175

[u-split]: https://github.com/Brandon-Collins7/sketchvlm/blob/b82f1ae64972bd0b8db402450284b33acbd5c910/utils.py#L226

[u-grid]: https://github.com/Brandon-Collins7/sketchvlm/blob/b82f1ae64972bd0b8db402450284b33acbd5c910/grid_manager.py#L12

[u-recompute]: https://github.com/Brandon-Collins7/sketchvlm/blob/b82f1ae64972bd0b8db402450284b33acbd5c910/grid_manager.py#L130

[u-eval]: https://github.com/Brandon-Collins7/sketchvlm/blob/b82f1ae64972bd0b8db402450284b33acbd5c910/collab_sketch_with_label.py#L1816

[u-metric]: https://github.com/Brandon-Collins7/sketchvlm/blob/b82f1ae64972bd0b8db402450284b33acbd5c910/analysis/line_visualizations/compare_lines.py#L300

[u-judge]: https://github.com/Brandon-Collins7/sketchvlm/blob/b82f1ae64972bd0b8db402450284b33acbd5c910/consistency/generate_questions.py#L10

[u-kappa]: https://github.com/Brandon-Collins7/sketchvlm/blob/b82f1ae64972bd0b8db402450284b33acbd5c910/kappa_score_vlm_judge.py#L348
