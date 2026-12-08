# Kaggle notebooks of `interactive_math/`

## Overview

Each of the 46 marimo notebooks of `interactive_math/` has a Kaggle copy. The copy runs on a Kaggle CPU machine without marimo and without internet.
A learner changes the numbers of a formula in code and runs the cells again. A slider shows each number of the formula on a grid of values.
The slider works on the static Kaggle page too, so a reader can explore without a session.

The method is the Feynman technique:

| Step | In the notebook |
|---|---|
| Predict | A **Do.** item asks a question before you change a number. |
| Change | You set a `"value"` of a formula cell and run the cells below it. |
| Observe | The plots and the live numbers answer. `play(WIDGET)` shows a slider over precomputed results. |
| Teach back | A **Teach back.** item asks you to explain the result in two sentences. |
| Gap check | The tests of the formulas and the recall questions show what you still miss. |

The copies hold the same mathematics, tests and text as the marimo notebooks. A proof cell compares the values of the run with the values of the marimo notebook.

## Core Architecture

```mermaid
flowchart LR
    M[marimo notebook AREA/NAME.py] --> B[build_kaggle.py]
    L[site_links.py] --> B
    B --> N[notebooks/AREA__NAME.ipynb]
    N --> K[Kaggle run: imshim.py, lesson module, tests, UI cells]
    K --> P[proof.json: tests and values]
    P --> C[collect_runs.py]
    C --> J[kaggle_runs.json]
```

`build_kaggle.py` reads a marimo notebook with `ast`. It does not import marimo for the layout. It writes these cells:

| Order | Cell | Source |
|---|---|---|
| 1 | Title and introduction (Markdown) | The first text cell of the notebook |
| 2 | How to learn with this notebook (Markdown) | `GUIDE` in `build_kaggle.py` |
| 3 | `%%writefile imshim.py` (input hidden on Kaggle) | [`imshim.py`](imshim.py) |
| 4 | `%%writefile AREA_NAME.py`, then `from AREA_NAME import *` | The `with app.setup:` block and the `@app.function` helpers, unchanged |
| 5 | `%%writefile test_AREA_NAME.py`, then `run_tests(...)` | The `test_...` functions, unchanged |
| 6 | The UI cells in their order | Fixed text becomes Markdown. A cell that reads a formula widget starts with `%%experiment WIDGET`. |
| 7 | `play(WIDGET)` after the last cell that reads `WIDGET` | Generated |
| 8 | Proof of this run | Values of `marimo App.run()` at build time, then `check_values` and `write_proof` |

### The shim

[`imshim.py`](imshim.py) gives the names of marimo and wigglystuff that the notebooks use. Standard library and IPython only.

| Name in the notebook | In the shim |
|---|---|
| `mo.md`, `mo.vstack`, `mo.hstack`, `mo.accordion` | A small output tree. Python shows text and formulas as Markdown outputs; they need no JavaScript. |
| `TangleLatex` | Holds the parameters. `.values` are the start values or the values of `.set(...)`. The formula shows with the values in bold; a table gives the meaning of each number. |
| `ObservablePlot` | The same Observable Plot code as on the web page. The browser draws it with Observable Plot 0.6.19 and d3 7.9.2 from cdn.jsdelivr.net. |
| `mo.state`, `mo.ui.checkbox` | A getter and setter; a checkbox with a `.value` that you set in code. They do not run other cells. |
| `%%experiment WIDGET --cell N` | Runs the cell like marimo: the last expression is the output. It keeps the code for `play`. |
| `play(WIDGET)` | Runs the kept cells again for 7 values of each number, the other numbers at their start values. The page draws the results with KaTeX 0.19.1 and marked 18.4.1. |

### Links

`site_links.py` makes the copy of the source, as for the web site. A link to another notebook points to its page on https://intelligentmachinevision.xyz. A link to a repository file becomes its label. The notebooks hold no address of a code repository.

## Prerequisites

| Item | Value |
|---|---|
| Build | The `interactive_math` environment (marimo 0.26.0, wigglystuff 0.6.2): `$IM/venv/bin/python` |
| Local run | A Python with numpy, scipy, ipykernel, nbclient and nbformat |
| Push | The Kaggle CLI of the pixi environment `publish`; the token comes from the environment of the CLI |
| Kaggle settings | CPU, no GPU, no internet. The page needs cdn.jsdelivr.net in the browser of the reader. |

## Quickstart

1. Build all notebooks:

   ```bash
   $IM/venv/bin/python interactive_math/kaggle/build_kaggle.py --all
   ```

2. Run the tests of the converter. With `IM_KAGGLE_PYTHON`, four notebooks also run in a Jupyter kernel:

   ```bash
   IM_KAGGLE_PYTHON=PYTHON_WITH_NBCLIENT $IM/venv/bin/python -m pytest -q -p no:cacheprovider interactive_math/kaggle/tests
   ```

3. Write the staging folders with `kernel-metadata.json`:

   ```bash
   $IM/venv/bin/python interactive_math/kaggle/build_kaggle.py --all --public --stage STAGING_DIR
   ```

4. Push one folder: `kaggle kernels push -p STAGING_DIR/SLUG`.
5. Download the outputs with `kaggle kernels output OWNER/SLUG -p OUTPUTS_DIR/SLUG`. Then collect the proofs:

   ```bash
   python interactive_math/kaggle/collect_runs.py OUTPUTS_DIR
   ```

## API/Interface

| Path | Content |
|---|---|
| [`build_kaggle.py`](build_kaggle.py) | The converter. `build(rel)` returns the notebook and its facts. |
| [`imshim.py`](imshim.py) | The shim that each notebook writes and imports |
| [`collect_runs.py`](collect_runs.py) | Writes `kaggle_runs.json` from the downloaded `proof.json` files |
| [`notebooks/`](notebooks/index.json) | The 46 notebooks without outputs, and `index.json` with title, slug and counts |
| [`tests/test_build_kaggle.py`](tests/test_build_kaggle.py) | Tests of the parser, the links, the layout, the shim and four notebook runs |

## Verification

<!-- verification: start -->
On 2026-12-08, we checked the converter, the local runs and the Kaggle runs:

| Check | Command or place | Result |
|---|---|---|
| Converter | `pytest interactive_math/kaggle/tests` with `IM_KAGGLE_PYTHON` | 18 of 18 tests pass. |
| Local runs | nbclient, Python 3.12, numpy 2.5.5, scipy 1.18.1, 8 notebooks at a time | 41 of 41 notebooks run without an error. 612 of 612 tests pass. 537 of 537 values agree with the marimo notebooks. A run takes 2.1 to 11.0 s. A notebook with outputs has 0.61 to 8.68 MB. |
| Pilot on Kaggle | 4 notebooks, one of each area | 4 of 4 runs COMPLETE, Python 3.13.18, numpy 2.1.3, scipy 1.16.3. Tests 6/6, 11/11, 25/25 and 15/15. Values 9/9, 10/10, 13/13 and 8/8. |
| Static Kaggle page | Headless Chrome on the public page of `kalman-filter-in-one-dimension` | 5 of 5 JavaScript outputs draw: 13 SVG plots, 2 sliders, 30 KaTeX formulas, 0 failures. |
| Build, 45 notebooks | `build_kaggle.py --all`, after 4 new notebooks | 45 notebooks in 39 s. `index.json` has 45 entries with 658 tests and 592 values. |
| Converter, 45 notebooks | `pytest interactive_math/kaggle/tests` with `IM_KAGGLE_PYTHON` | 19 of 19 tests pass. The new test covers a cell with an f-string line at column 0, as in `rl/11`. |
| Local runs, 45 notebooks | nbclient, Python 3.12.16, numpy 2.5.5, scipy 1.18.1, 8 notebooks at a time | 45 of 45 notebooks run without an error. 658 of 658 tests pass. 592 of 592 values agree with the marimo notebooks. The wall time of a run is 2.7 to 12.9 s. A notebook with outputs has 0.61 to 8.68 MB. |
| Local runs as a machine account | The same, with `USER=root LOGNAME=root` | 45 of 45 notebooks run without an error. 658 of 658 tests pass. 592 of 592 values agree. |
| Notebook 46, `robotics/22_focal_from_motion` | `build_kaggle.py --all`, the converter tests, then one nbclient run (kaggle venv) | `index.json` has 46 entries. 19 of 19 converter tests pass. The notebook runs 32 cells with 0 errors. |

We did not run the 4 new notebooks on Kaggle.
<!-- verification: end -->

## Limits

- The slider moves one number at a time. The other numbers keep their start values. In code, you can set any combination.
- A cell does not run again when you change a number in another cell. Run the cells below a change, or use **Run All**.
- The proof counts the plots of one **Run All**. After you change numbers, the values differ from the marimo values. That is the expected result of an experiment.
- `mo.md(...).style(...)` keeps the text and ignores the CSS.
- A reader without access to cdn.jsdelivr.net sees the text and the formulas, but no plot and no slider.

## License

The code and the text are ours, under the Apache License 2.0. The browser libraries load from cdn.jsdelivr.net at view time: Observable Plot (ISC), d3 (ISC), KaTeX (MIT) and marked (MIT). No notebook carries a file of them.
