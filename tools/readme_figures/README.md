# Flow charts of the documents

The Markdown documents of this repository show each flow chart as a tile figure. Colored square tiles carry white icons. A name and one muted line stand under each tile. Black arrows join the tiles, and dashed frames mark groups. [`tools/flow_figure.py`](../flow_figure.py) draws the tiles; this package keeps one spec for each chart and checks the result. The model is the practice loop of the root README:

<p align="center">
  <img src="../../assets/readme/practice_loop.png" alt="The practice loop: read, exercise, then train on a GPU, inspect and cross-check the policy in CPU MuJoCo inside the simulation box, then the real SO-101 arm as the next step. Failures go back into training as data and randomization." width="700">
</p>

*Read from left to right; the dashed arrow under the row is a return path.*

## Quickstart

Run each command from the repository root.

```bash
python -m tools.readme_figures all            # write every SVG and PNG (PNG needs rsvg-convert)
python -m tools.readme_figures --check        # SVG files current, PNG present, linked, clean layout
python -m unittest tools.tests.test_readme_figures -v
```

## Core Architecture

| File | Role |
|---|---|
| [`core.py`](core.py) | `Entry` joins a figure to its document. `S`, `E`, `G`, `row` and `grid` build the specs. |
| [`render.py`](render.py) | Puts the loops of an Entry into its figure and calls `flow_figure.render`. `Loop` (in `flow_figure.py`) runs along a lane under or above a row. It draws return paths, jumps and extra branches. |
| [`icons.py`](icons.py) | The icon "eye", added to `flow_figure.ICONS` on import. The other icons are in `flow_figure.py`. |
| [`lint.py`](lint.py) | Reads the SVG and finds overlapping text, clipped text, arrows through tiles or text, and wrong group frames. |
| [`mermaid.py`](mermaid.py) | Reads the Mermaid blocks of a Markdown file and drafts a spec for each. |
| [`registry.py`](registry.py) | Collects the `ENTRIES` lists of `areas/*.py` and of each `flow_figures.py` in the working tree. |
| [`areas/`](areas/) | One module for each area of the repository. |

A folder that the public copy leaves out keeps its specs in its own `flow_figures.py`. Each figure goes next to its document: `<folder>/assets/flow_<slug>.svg` and `.png`. The guides in `third_party/` use `assets/guides/`.

## How to add a figure

1. Draft the spec from the chart: `python -m tools.readme_figures draft FILE.md --block N`.
2. Copy the draft into the module of the area. Shorten each name to 1 to 3 words. Move the details to the muted line `sub` (at most about 26 characters).
3. Choose the kind of each tile. The color keeps its meaning in every figure.

   | Kind | Color | Use it for |
   |---|---|---|
   | `input` | orange | The place where the work starts. |
   | `step` | yellow | A stage that runs today. |
   | `data` | green, smaller tile | A data set, a file or a stored result. |
   | `target` | green robot line art (row mode) | The robot at the end. |
   | `guard` | dark gray | A check that every run passes, or a decision. |

4. Set `gpu=True` on a tile only when that stage runs on a GPU.
5. Write `fig.desc` as full sentences: it becomes the alt text. Write `caption` as one line that tells how to read the picture.
6. Run `python -m tools.readme_figures lint --slug SLUG` until it reports no problem. Then run `all --slug SLUG` and look at the PNG.
7. Put the picture in place of the Mermaid block: `python -m tools.readme_figures embed SLUG --block N`. N counts the Mermaid blocks that are still in the file, from 0. Embed from the last block to the first, so that the numbers stay correct.

## Layout rules

| Rule | Why |
|---|---|
| Use row mode (`row`) for a line of stages with at most one group and one return arrow. | It draws the robot line art and the GPU legend in the group. |
| Use grid mode (`grid`) for branches. Each tile has a column and a row. | Edges run between the left and right sides of tiles. |
| Give each side of a tile one direction. Arrows may share a side only when they share their start (fan-out) or their end (fan-in). | A reader cannot tell apart two arrows in opposite directions on one line. |
| Join two tiles of one column with a `Loop` (a straight vertical arrow), not with a side bracket. | The bracket takes both sides of each tile. |
| Draw a return path or a jump over tiles of one row with a `Loop` under the row. | A straight edge through other tiles hides them. |
| Put edge labels on straight edges and loops only. Put the label of an elbow into the `sub` line of a tile. | An elbow label lands on the names of the tiles nearby. |
| Make each group a full rectangle of its members. | A frame round a block with a stranger in it tells a false story. |
| Use no em dash in names, alt text or captions. | Owner rule for all documents. |

## Limits

- Sequence and state diagrams become grid figures with labelled arrows. A sequence with a loop over messages becomes a row of steps with one return arrow.
- The layout check measures text with Pillow and the font DejaVu Sans. Without them, it estimates 0.62 em for each character.
