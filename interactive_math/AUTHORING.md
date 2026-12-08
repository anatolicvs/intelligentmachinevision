# Authoring guide for interactive_math notebooks

## Overview

Each notebook teaches one piece of mathematics with the Feynman technique: explain, compare, do, observe, teach back, find the gap.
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
    S[setup cell: numpy, math] --> F["@app.function: math helpers, recall_cards(), test_* functions"]
    F --> W[TangleLatex widget: draggable numbers in the formula]
    W --> O[output cell: plot and live numbers from the helpers]
    O --> T[Analogy, Do, Observe]
    T --> D[accordion: derivation]
    D --> B[Teach back with hidden answer, Gap check]
    B --> R[Recall: the questions of recall_cards]
```

| Part of the file | Rule |
|---|---|
| Header | PEP 723 block: `marimo>=0.23.3`, `wigglystuff==0.6.2`, `numpy`, and `scipy` only if needed. Then `app = marimo.App(width="medium")`. |
| `with app.setup:` | Only `import math` and `import numpy as np` (and `scipy` modules if needed). |
| `@app.function` helpers | All mathematics of the notebook, with a docstring. The UI cells call them. They use only setup names. |
| `recall_cards()` | An `@app.function` that returns 4 to 10 `(question, answer)` pairs of strings: about one for each idea of the notebook. |
| Tests | At least 4 `@app.function` functions named `test_...`. Each test checks a closed form against an independent computation. Examples: a grid integral, a finite difference, a Monte Carlo run, a textbook value. State the false-failure probability of a random test in a comment. |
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
3. Two or three numbered idea sections. Each section has:
   - the idea: one short paragraph with NO label, formulas in LaTeX after the words;
   - one `TangleLatex` widget;
   - one output cell: a plot and the live numbers;
   - **Analogy.** one or two sentences;
   - **Do.** two or three tasks of the form "Predict first, then drag to check";
   - **Observe.** live numbers in an f-string, and what they show.
4. Derivations in `mo.accordion`, step by step, with the test that checks each one.
5. "Teach back": **Teach back.** one question; the answer in `mo.accordion`; **Gap check.** what to reread.
6. "Recall": the questions of `recall_cards()` in `mo.accordion`.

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
| Sources | Name the source of each formula: a textbook section, a paper, or a repository file. The Freiburg course material is private: cite deck and page, copy nothing. |
| Speed | One recompute after a drag takes less than 0.3 s. Seed each simulation. Keep simulations in the UI below about 20,000 steps. |

## Verification

| Check | Command | Pass rule |
|---|---|---|
| All checks of one notebook | `$IM/venv/bin/python interactive_math/check.py --drag NOTEBOOK.py` | 7 times PASS |
| Browser export | `$IM/venv/bin/python interactive_math/check.py --drag --wasm NOTEBOOK.py` | 8 times PASS; writes `interactive_math/_site/<area>/<name>.html` |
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
