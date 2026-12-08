# Formula Cards: How Formulas Are Written in This Repository

## Overview

Each theory formula in a document is a formula card.
The card names each key part of the formula. It says what each part does, in the color of the role of the part.
It is the static form of the TangleLatex labels in [`interactive_math/`](../interactive_math/AUTHORING.md).
The same role has the same color in both places.

A formula card has four parts:

| Part | Content |
|---|---|
| 1. Lead | One to three short sentences before the formula. They say what the formula computes and why a robot needs it. No label. |
| 2. Formula | A ```` ```math ```` block. Each key part is in `\textcolor{ROLE COLOR}{...}`. The formula itself does not change. |
| 3. Legend | A second ```` ```math ```` block directly after the formula. Its first line is `% legend`. Each entry: the part, then its name and its job, in the color of the part. |
| 4. Link | Optional. One sentence with a link to the notebook in `interactive_math/` that lets you drag the numbers. |

## Core Architecture

Example: the normal distribution, as in the TangleLatex demo of wigglystuff.

The bell curve gives the probability density of a value near a mean. Filters use it for each belief and each sensor.

```math
p(x) = \textcolor{#7d6cc4}{\frac{1}{\sigma\sqrt{2\pi}}}\,\exp\!\left(-\frac{(x-\textcolor{#3078db}{\mu})^2}{2\,\textcolor{#bd601c}{\sigma}^2}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\frac{1}{\sigma\sqrt{2\pi}}} &\quad \textcolor{#7d6cc4}{\text{keeps the area under the curve at 1}}
\\ \textcolor{#3078db}{\mu} &\quad \textcolor{#3078db}{\textbf{mean}\text{: where the bell is centered}}
\\ \textcolor{#bd601c}{\sigma} &\quad \textcolor{#bd601c}{\textbf{standard deviation}\text{: how wide the bell is}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/05_gaussians.py`](../interactive_math/foundations/05_gaussians.py).

The source of the card:

````text
The bell curve gives the probability density of a value near a mean. Filters use it for each belief and each sensor.

```math
p(x) = \textcolor{#7d6cc4}{\frac{1}{\sigma\sqrt{2\pi}}}\,\exp\!\left(-\frac{(x-\textcolor{#3078db}{\mu})^2}{2\,\textcolor{#bd601c}{\sigma}^2}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\frac{1}{\sigma\sqrt{2\pi}}} &\quad \textcolor{#7d6cc4}{\text{keeps the area under the curve at 1}}
\\ \textcolor{#3078db}{\mu} &\quad \textcolor{#3078db}{\textbf{mean}\text{: where the bell is centered}}
\\ \textcolor{#bd601c}{\sigma} &\quad \textcolor{#bd601c}{\textbf{standard deviation}\text{: how wide the bell is}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/05_gaussians.py`](../interactive_math/foundations/05_gaussians.py).
````

### Role colors

One color must read on the light and on the dark theme of GitHub. These values keep the hues of the notebook palette and have a contrast of about 4.3 on both backgrounds.

| Role | Color in documents | Notebook light / dark | Parts with this role |
|---|---|---|---|
| state | `#3078db` | `#246bce` / `#75a7ff` | estimated or controlled quantity: mean, position, angle, value, policy parameter, control input |
| uncertainty | `#bd601c` | `#b45b1b` / `#ffad66` | variance, covariance, noise, error |
| data | `#168874` | `#147a68` / `#5ed5bd` | measurement, observation, reward, sample, target |
| weight | `#c05192` | `#a23b78` / `#f08bc2` | gain, learning rate, step size, probability, weight, temperature |
| model | `#7d6cc4` | `#6f5cbd` / `#b9a8ff` | structural constant: discount, horizon, matrix entry, length, threshold, clip range, normalizer |

### Common parts

Use this table when a part could take two roles. The same part takes the same role in every card of a document.

| Part | Role |
|---|---|
| State, mean, estimate, belief, predicted belief, posterior over the state | state |
| Value function, Q-function, policy, policy parameter, control input, action | state |
| Variance, covariance, noise, noise covariance of a filter (Q, R), error, residual, innovation, TD error | uncertainty |
| Measurement, observation, reward, return target, sample, data set | data |
| Likelihood or sensor model: the probability of the measurement for a given state | data |
| Probability used as a weight: prior probability, mixture weight, particle weight | weight |
| Kalman gain, learning rate, step size, temperature, cost weights of LQR or MPC (Q, R) | weight |
| Normalizer, evidence (the denominator of Bayes' rule) | model |
| Transition or motion model, system matrices (A, B, H, F), dynamics function | model |
| Discount, horizon, length, threshold, clip range, number of samples | model |

## Prerequisites

| Item | Value |
|---|---|
| Python | 3.9 or newer, standard library only, for the checks without the parsers |
| Parsers | `node` with KaTeX and `mathjax-full` (the VS Code server has both); `tools/notes_check.py` finds them |
| Linter | `~/.agents/skills/writing-ste100/scripts/ste_lint.py` |

## Quickstart

Check one document. Run the command in the root folder of the repository:

```bash
python3 tools/formula_check.py check third_party/_digests/pora/localization-filtering.md
```

Count the cards of many documents. Run the command in the root folder of the repository:

```bash
python3 tools/formula_check.py stats fundamentals/*/README.md third_party/_digests/pora/*.md
```

## API/Interface

### Rules for a card

| Rule | Detail |
|---|---|
| Parts | Color 2 to 6 parts: the ones that the reader must understand. Do not color each symbol. |
| Legend entry | `\textcolor{C}{part} &\quad \textcolor{C}{\textbf{name}\text{: job}}`. The job has 8 words or fewer. The entries follow the order of the parts in the formula. |
| Line breaks | No math line ends with `\`. Start the next line with `\\`. |
| Commands | Only `\textcolor{#hex}{...}` with a role color. GitHub does not render `\colorbox`, `\fcolorbox`, `\bbox` or `\definecolor`. Do not use the `\color` switch. |
| Formula | Same symbols, same equation numbers, same block. A block with several equations gets one legend. |
| Lead | Says what the formula computes and why. At most 20 words for each sentence. No meta label such as "Plain words". |
| Not a theory formula | A line of measured numbers or a unit conversion stays plain, without a legend. |
| Inline formulas | Keep them as they are. An inline formula can be the main statement of a paragraph without a display formula. Then make it a card. |

### Math syntax (GitHub and the VS Code preview)

| Form | Syntax |
|---|---|
| Inline math | `` $`x_t`$ ``: a dollar, a code span, a dollar. A space or `(` before it; a space or punctuation after it. |
| Display math | A ```` ```math ```` block in column 0, with an empty line before and after it. |
| Inside math | ASCII only: write `\sigma`, not the Greek letter. In inline math, write `\lt`, `\gt`, `\vert` and `\sim` for less, greater, a bar and a tilde. |

### Commands of `tools/formula_check.py`

| Command | Purpose |
|---|---|
| `check FILE.md` | The card rules (codes F01 to F14) and the math rules of `tools/notes_check.py` (M, P, L, T and X codes) |
| `check --before DIR FILE.md` | Also compares with an old copy under `DIR`: no formula, link or sentence may get lost |
| `stats FILE.md ...` | Display formulas, cards, legends, inline formulas and math errors of each file |
| `convert FILE.md ...` | Rewrites `$...$` as `` $`...`$ `` and `$$...$$` as a ```` ```math ```` block. It refuses a file if the math would change. |

## Verification

| Check | Command | Result |
|---|---|---|
| Unit tests | `pixi run --frozen -e pora python -m pytest -q tools/tests/test_formula_check.py` | 10 passed |
| The example above | `python3 tools/formula_check.py check tools/formula_style.md` | 0 errors |
