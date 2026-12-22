# Authoring guide for interactive_math notebooks

## Overview

Each notebook teaches one piece of mathematics with the Feynman technique: explain, compare, do, observe, teach back, find the gap.
The learning design adds two principles of the `teach` skill ([amosblomqvist/learn](https://github.com/amosblomqvist/learn/blob/7cfd8942f82ab9476e63572387e1fe9bcea5082c/skills/teach/SKILL.md)).
First, the notebook names the few facts that hold without exceptions, and it builds every idea on them.
Second, each step answers the question "how could I have discovered this?".
A footing quiz opens the notebook. A quiz after each idea checks it before the next idea builds on it.
The formula itself is the control. The reader drags the numbers inside the formula. A plot and the numbers in the text answer at once.
The reference notebook is [`robotics/06_kalman_1d.py`](robotics/06_kalman_1d.py). Copy its structure.

| Item | Value |
|---|---|
| Notebook engine | marimo 0.26.0 |
| Formula widget | `wigglystuff.TangleLatex` 0.6.2: `\tangle{name}` makes a draggable number, `\note{id}{...}` adds a label |
| Plot widget | `wigglystuff.ObservablePlot`: Observable Plot code with Python data |
| Notebook list | [`curriculum.json`](curriculum.json): stable paths, formulas, repository links, role palette |
| Checks | [`check.py`](check.py) |
| Environment | [`install_env.sh`](install_env.sh) builds `$IMV_DATA/interactive_math/venv`. The default of `IMV_DATA` is `~/imv_data`. |

## Core Architecture

```mermaid
flowchart TD
    S[setup cell: numpy, math] --> F["@app.function: math helpers, recall_cards(), learning design data, test_* functions"]
    F --> Q[Before you start: footing quiz]
    Q --> G[What this notebook takes as given: truths and map]
    G --> W[TangleLatex widget: draggable numbers in the formula]
    W --> O[output cell: plot and live numbers from the helpers]
    O --> T[Analogy, Do, Observe]
    T --> C[quiz of the section]
    C --> D[accordion: derivation]
    D --> B[Teach back with hidden answer, Gap check]
    B --> R[Recall: the questions of recall_cards]
```

| Part of the file | Rule |
|---|---|
| Header | PEP 723 block: `marimo>=0.23.3`, `wigglystuff==0.6.2`, `numpy`, and `scipy` only if needed. Then `app = marimo.App(width="medium")`. |
| `with app.setup:` | Only `import math` and `import numpy as np` (and `scipy` modules if needed). |
| `@app.function` helpers | All mathematics of the notebook, with a docstring. The UI cells call them. They use only setup names. |
| `recall_cards()` | An `@app.function` that returns 4 to 10 `(question, answer)` pairs of strings: about one for each idea of the notebook. |
| Learning design data | `@app.function` functions `given_truths()`, `idea_map()` and `quiz_cards()`, and the helpers `quiz_options()`, `quiz_group()`, `quiz_feedback()` and `map_mermaid()`. Copy the helpers from the reference notebook without changes. Section "Learning design" gives the rules. |
| Tests | `test_quiz_answers` checks each number of `quiz_cards()` with the helpers of the notebook. `test_learning_design` checks the map and the options. Besides these, at least 4 `@app.function` functions named `test_...`. Each test checks a closed form against an independent computation. Examples: a grid integral, a finite difference, a Monte Carlo run, a textbook value. State the false-failure probability of a random test in a comment. |
| UI cells | `@app.cell(hide_code=True)`. One cell imports `marimo as mo`, `TangleLatex`, `ObservablePlot` and defines the role colors. |

## Prerequisites

| Item | Value |
|---|---|
| Interpreter | `$IMV_DATA/interactive_math/venv/bin/python` |
| Working directory | The repository root |
| Browser for the checks | `~/.local/share/iris/chrome` (headless Chrome 155) |
| Packages in the browser export | Only packages that Pyodide has: numpy, scipy. No file input or output, no subprocess, no network, no threads in a notebook. |

## Quickstart

```bash
IM=${IMV_DATA:-$HOME/imv_data}/interactive_math
$IM/venv/bin/python interactive_math/check.py --drag interactive_math/robotics/06_kalman_1d.py
$IM/venv/bin/marimo edit interactive_math/robotics/06_kalman_1d.py --headless --port 2718
```

## API/Interface

### Sections of a notebook, in this order

1. Title, then two or three sentences on the robot problem behind the mathematics.
2. A table "Where this idea lives in the repository": only files that exist, with paths relative to the notebook.
3. "Before you start": the footing quiz, then its answers in `mo.accordion`.
4. "What this notebook takes as given": the table of `given_truths()` and the map of `map_mermaid()` in `mo.mermaid`. One sentence says how to read the map.
5. Two or three numbered idea sections. Each section has:
   - the idea: one short paragraph with NO label, formulas in LaTeX after the words. Its first sentences state the problem that forces this step. It names the truths and sections that it rests on, for example "(T2)";
   - one `TangleLatex` widget;
   - one output cell: a plot and the live numbers;
   - **Analogy.** one or two sentences;
   - **Do.** two or three tasks of the form "Predict first, then drag to check";
   - **Observe.** live numbers in an f-string, and what they show;
   - the quiz of the section: one or two `mo.ui.radio` questions from `quiz_group(N)`, then their answers in `mo.accordion`.
6. Derivations in `mo.accordion`, step by step, with the test that checks each one. Each step starts with the reason for the move, for example "Why multiply? Bayes rule (T2) ...".
7. "Teach back": **Teach back.** one question; the answer in `mo.accordion`; **Gap check.** what to reread.
8. "Recall": the questions of `recall_cards()` in `mo.accordion`.

### Learning design

The rules come from the `teach` skill (link in the overview). [`robotics/06_kalman_1d.py`](robotics/06_kalman_1d.py) shows each one. `check.py` checks the items that a program can check (check `learning`).

| Item | Rule |
|---|---|
| Given truths | `given_truths()` returns 2 to 5 `(id, map label, statement)` tuples, ids `T1`, `T2`, ... Each statement holds as it stands: no "usually", "often", "may". Prefer a real definition or a statement of the form "every X is Y". A fact that needs a condition is not a truth yet: go one level deeper. |
| Map | `idea_map()` returns `(id, label, parents)` tuples. A parent comes before its child. Each truth is a parent of at least one node. Exactly one node has no child: the goal of the notebook. At most 10 boxes, labels of at most 6 words, plain text without LaTeX. |
| Motivation | Each idea section and each derivation step starts with its reason. The reason is the problem that forces the step, or the question that leads to it. Nothing appears without a reason. |
| Connection | The text names the truths (`T1`) and the earlier sections that a step rests on. |
| Footing quiz | `quiz_cards()` has 2 or 3 questions with `where = "footing"`. They check what the notebook builds on. The explanation of each one links the notebook to read first. |
| Section quiz | 1 or 2 questions for each idea section, `where` = the number of the section. Ask for a prediction or a consequence, not for a word of the text. |
| Options | 3 or 4 options. Write the right claim first. Then turn it into each wrong option: state what one specific misconception claims, in the same form and length. An option gives no reason ("because", "since") and no bold. The right option is not much longer than the others. |
| Explanation | The fifth element of a card. It says why the right answer holds, and it names the misconception behind the most tempting wrong option. |
| Numbers | `test_quiz_answers` computes each number of a question or an answer with the helpers of the notebook. |

### Formula widgets

| Rule | Reason |
|---|---|
| Each draggable number gets a `\note` of 8 words or fewer: its role in the formula. | The label teaches the meaning at the place of use. |
| Each draggable number changes a Python output outside its formula: a plot or a live number. | `check.py --drag` fails otherwise. |
| At most about 45 characters of math in one line. Use `\begin{aligned} ... \\ ... \end{aligned}` for more. | `check.py --drag` fails if a formula gets a horizontal scrollbar or a number lies outside the formula box. |
| Write `\cdot` between two draggable numbers that multiply. | Without it, `4 0.50 2.00` reads as one number. |
| Set `"color"` of each draggable number by its role (table below). | The same color means the same role in every notebook. |
| Choose `min_value`, `max_value`, `step` and `digits` so that no value gives a division by zero or a NaN. | Each drag must give a valid plot. |
| Use `theme="light"`. | The checks and the screenshots use the light theme. |

| Role | Light | Dark | Meaning |
|---|---|---|---|
| state | `#246bce` | `#75a7ff` | the estimated or controlled quantity: mean, position, angle, value, policy parameter |
| uncertainty | `#b45b1b` | `#ffad66` | variance, covariance, noise, error |
| data | `#147a68` | `#5ed5bd` | measurement, observation, reward, sample, target |
| weight | `#a23b78` | `#f08bc2` | gain, learning rate, step size, probability, temperature |
| model | `#6f5cbd` | `#b9a8ff` | discount, horizon, matrix entry, length, threshold, clip range |

Plots use the same colors for the same roles. Truth and neutral results are dark gray (`#222222` or `#444444`).
A dashed gray line shows the state before the last drag (`committed_values`).

### Writing

| Rule | Detail |
|---|---|
| Sentences | 20 words or fewer, active voice. `check.py` lints all `mo.md` text with the writing-ste100 linter. |
| Labels | Allowed: **Analogy.**, **Do.**, **Observe.**, **Teach back.**, **Gap check.** The `labels` check of `check.py` lists the forbidden meta labels. Do not use any label or heading of that kind. |
| Numbers in text | Every number comes from a helper function in an f-string, or from a test. No number by hand. |
| Sources | Name the source of each formula: a textbook section, a paper, or a repository file. For course material, cite the deck and the page, and copy nothing. |
| Speed | One recompute after a drag takes less than 0.3 s. Seed each simulation. Keep simulations in the UI below about 20,000 steps. |

## Verification

| Check | Command | Pass rule |
|---|---|---|
| All checks of one notebook | `$IM/venv/bin/python interactive_math/check.py --drag NOTEBOOK.py` | 9 times PASS |
| Browser export | `$IM/venv/bin/python interactive_math/check.py --drag --wasm NOTEBOOK.py` | 10 times PASS; writes `interactive_math/pages/<area>/<name>.html` |
| Look at the result | Read `$IM/screens/<area>__<name>.png` | Formulas, notes and plots are complete and readable. |

### What the drag probes check

marimo puts each widget in an open shadow root.
The two page probes of `check.py --drag` look into every open shadow root and every same-origin iframe.
The stage is the frame around a formula and its notes.
A third probe reads the log of the marimo server.

| Probe | When | The check fails if |
|---|---|---|
| Clipping (`OVERFLOW_JS`) | Once, before the drags, with the start values | A formula gets a horizontal scrollbar. Or a draggable number or a note lies outside its formula box, its stage or its widget. |
| Change (`OUTSIDE_JS`) | Before and after each drag | No text, SVG or image outside the dragged widget changes. The SVG hash ignores `id` values: Observable Plot makes new clip-path ids at each redraw. |
| Server log | After the drags | A line of the log has `Traceback` or `RuntimeWarning`. In `marimo run`, a cell that raises shows an empty output, so only the log shows the error. |

The screenshot shows the whole notebook: for the screenshot, the window grows to the height of the content.
The probes do not see overlaps or small plot text. Look at the screenshot.
