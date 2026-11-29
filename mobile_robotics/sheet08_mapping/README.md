# Sheet 08: Occupancy grid mapping with known poses

## Overview

An occupancy grid cuts the world into cells. Each cell holds one number: the probability that something occupies it.
The robot knows its pose. Each reading tells it which cells the beam passed through and where the beam stopped.
A binary Bayes filter per cell turns these readings into a map. In log odds the filter is one addition per reading.
You build the filter in 1D for the sheet. You prove that the order of the readings does not matter. Then you extend the filter to a 2D laser map.

| Item | Value |
|---|---|
| Sheet | `sheet08.pdf`, pages 1 and 2, in the private copy `third_party/_web/freiburg_ss23/files/exercises/` |
| Lecture deck | `12-occupancy-mapping`: p10-15 cells and independence; p18-26 binary Bayes filter; p27-28 odds. Also p29-30 log odds; p31 algorithm; p33-37, p44 inverse sensor models. |
| Counting model | Not in the SS23 deck. SS16 deck `freiburg_ss16/pdf/slides/12-occupancy-mapping.pdf` p47 and p57 (private) |
| Official solution | `files/exercises/solutions/08/sheet08sol.pdf`, 5 pages (private) |
| Your file | [`exercise.py`](exercise.py): 10 functions to fill in (7 for the sheet, 3 for the 2D extension) |
| Our solution | [`solution.py`](solution.py). Its 2D part is a small library for the grid-based SLAM lesson (lecture 15). |
| Helpers (no task) | [`helpers.py`](helpers.py): constants, `GridGeometry`, a 2D room with a laser simulator, map scores, plots |
| Related code in this repository | `OccupancyGrid2D` in [`isaac-sim/lime_lab/mapping.py`](../../isaac-sim/lime_lab/mapping.py) line 30: log odds with clamping, one update per beam. Ex 4 compares it with ours. |
| Time | About 2 hours |
| After this sheet | You can update a map in log odds. You can prove why the order of readings does not matter. You can ray-cast a laser scan into a 2D grid. |

```mermaid
flowchart LR
    Z["reading z_t at known pose x_t"] --> F["perceptual field:<br/>which cells does the beam touch?"]
    F --> I["inverse sensor model<br/>p(m_i | z_t, x_t) per cell"]
    I --> L["log odds update per cell<br/>l_t = l_t-1 + l(p) - l_0"]
    L --> M["map: p = 1 - 1 / (1 + e^l)"]
    L -->|"next reading"| F
```

| Term | Meaning in this lesson |
|---|---|
| cell | One square (2D) or one interval (1D) of the grid. Its coordinate is its left or lower corner. |
| reading | One range: the distance at which the beam stopped. |
| perceptual field | The cells that a reading updates (deck 12 p31, line 2). |
| inverse sensor model | $p(m_i \mid z_t, x_t)$: the occupancy of one cell, given one reading. |
| log odds | $l = \log\frac{p}{1-p}$ (deck 12 p29). |
| prior | $p(m_i)$ before any reading; $l_0 = l(m_i)$. |

## Prerequisites

| Item | Value |
|---|---|
| Environment | pixi environment `pora` (NumPy, Matplotlib, pytest). Install pixi (https://pixi.sh). |
| Working directory | The repository root |
| Private course copy | Not needed. All tests use the numbers of the sheet or simulated scans. |
| Background | Bayes rule (sheet 03) and the binary Bayes filter of deck 12 p18-26. |

## Quickstart

```bash
pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 08
pixi run --frozen -e pora python mobile_robotics/sheet08_mapping/run.py --target exercise
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 18 open tests.
The second command writes your figures with the suffix `_exercise` into `figures/`. It takes about 7 s.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.

### Ex 1: the counting model

The counting model does not ask whether something fills a cell. It asks how often a cell stops a beam (SS16 deck 12 p47).
Each cell counts hits (a beam ended in it) and misses (a beam passed through it):

$$
b_i = \frac{\mathrm{hits}_i}{\mathrm{hits}_i + \mathrm{misses}_i}
$$

This ratio is also the maximum-likelihood value of the reflection probability (SS16 deck 12 p57).
On the sheet, a robot in cell $c_0$ looks along $c_0 \dots c_3$. Three readings end in $c_1$, $c_2$ and $c_3$ (sheet08.pdf p1).
Which fourth reading gives $b = (0, \tfrac14, \tfrac23, 1)$?

| After $z = 1, 2, 3$ | $c_0$ | $c_1$ | $c_2$ | $c_3$ |
|---|---:|---:|---:|---:|
| hits / misses | 0 / 3 | 1 / 2 | 1 / 1 | 1 / 0 |
| belief | 0 | 1/3 | 1/2 | 1 |

$b_1 = \tfrac14$ needs one more miss in $c_1$, so $z_{t3} > 1$. $b_2 = \tfrac23$ needs one more hit in $c_2$, so $z_{t3} = 2$.
Then $c_3$ gets no count and keeps $b_3 = 1$. So $z_{t3} = 2$.

**Analogy.** A goalkeeper's record. Saves divided by shots on goal. A shot that went wide of the goal does not count for this keeper.

**Do.** Fill in `counting_beliefs(readings, n_cells)` and `find_last_reading(beliefs, first_readings, n_cells)`.
The trap: the robot's own cell $c_0$ also counts a miss. The solution table has 3 misses in $c_0$ (solution 08 p1).

**Observe.** `run.py` tries every fourth reading (source: [`figures/results.json`](figures/results.json), key `counting`):

| $z_{t3}$ | $b_0$ | $b_1$ | $b_2$ | $b_3$ | Matches? |
|---:|---:|---:|---:|---:|---|
| 0 | 0.25 | 0.333 | 0.5 | 1 | no |
| 1 | 0 | 0.5 | 0.5 | 1 | no |
| 2 | 0 | 0.25 | 0.667 | 1 | yes |
| 3 | 0 | 0.25 | 0.333 | 1 | no |
| 4 (beam leaves the grid) | 0 | 0.25 | 0.333 | 0.5 | no |

**Teach back.** A glass door lets 60 % of the beams pass. What is its counting belief after many beams? Would an occupancy grid call it occupied?

**Gap check.** Reread SS16 deck 12 p58-61: they compare the counting model with the occupancy model.

**Course pitfall.** Sheet08.pdf p1 asks for the counting model. The SS23 deck `12-occupancy-mapping` does not contain it; only the SS16 deck does (p47, p57).

### Ex 2: a 1D occupancy grid in log odds

The binary Bayes filter of one cell multiplies odds (deck 12 p27). Log odds turn the product into a sum (deck 12 p30):

$$
l(x) = \log\frac{p(x)}{1 - p(x)}, \qquad p(x) = 1 - \frac{1}{1 + e^{l(x)}}, \qquad
l_{t,i} = l_{t-1,i} + l\big(p(m_i \mid z_t, x_t)\big) - l_0
$$

A cell outside the perceptual field of $z_t$ keeps $l_{t-1,i}$ (deck 12 p31).
The sheet uses cells at 0 to 200 cm in steps of 10 cm (sheet08.pdf p1). Its prior is 0.5, so $l_0 = 0$.
Its inverse sensor model has three regions for a reading $z$. Before $z$ a cell is free (0.3).
Up to 20 cm behind $z$ a cell gets the occupied value (0.6). Further behind, the reading gives no update.
The ten readings are 101, 82, 91, 112, 99, 151, 96, 85, 99 and 105 cm.

**Analogy.** A court case with many witnesses. Each witness adds or subtracts points. A witness who saw nothing adds no points, and the score does not move.

**Do.** Fill in `prob_to_logodds`, `logodds_to_prob`, `inverse_sensor_model_1d` and `occupancy_grid_mapping_1d`.
The trap: NaN in the model means "leave this cell alone". Do not add a NaN to the map.

**Observe.** The probability of each cell after the ten readings (source: `results.json`, key `map_1d`):

![The 1D map with the two cell conventions](figures/sheet08_map_1d.png)

| Cell [cm] | 0-70 | 80 | 90 | 100 | 110 | 120 | 130 | 140 | 150 | 160-170 | 180-200 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Sheet text (`cell_size=0`) | 0.000 | 0.000 | 0.003 | 0.278 | 0.677 | 0.591 | 0.391 | 0.300 | 0.300 | 0.600 | 0.500 |
| Official code (`cell_size=10`) | 0.000 | 0.003 | 0.278 | 0.825 | 0.880 | 0.591 | 0.391 | 0.300 | 0.600 | 0.600 | 0.500 |

The wall is near 100 cm. Cells before it become free after ten free updates: $l = 10\log(3/7) = -8.47$.
The cells 180-200 cm stay at 0.5: no reading reaches them. The single reading of 151 cm leaves a small occupied bump (0.6) directly behind it.
The result is not a distribution. Each cell has its own Bernoulli probability, and the values do not sum to 1.

**Teach back.** Why does cell 150 end at 0.3 with the sheet text, but at 0.6 with the official code?

**Gap check.** Reread deck 12 p29-31. Then compare the sonar model of p34-37 with the laser model of p44.

**Course pitfall.** The sheet text (sheet08.pdf p1) treats a cell as the point $c$: it is free if $c \le z$. The formula of solution 08 p3 agrees.
The code on the same page marks a cell occupied if $c > z - 10$. So the code marks the cell $[c, c+10)$ that holds the reading.
The two maps differ at the cells 80, 90, 100, 110 and 150 cm. The figure of solution 08 p4 shows the code version.
`inverse_sensor_model_1d` gives both: `cell_size=0` for the sheet text, `cell_size=10` for the code.

**Course pitfall.** Slide numbers. Sheet08.pdf p1 points to "slide 32" for the inverse sensor model; in SS23, p32 is a history slide.
The inverse models are on p33-37 (sonar) and p44 (laser). Solution 08 p3 cites slides 28 and 29.
In SS23 the log-odds definition is on p29 and the log-odds update on p30.

### Ex 3: the order of the readings does not change the map

Unroll the recursion of deck 12 p30. The cell starts at $l_0$, and each reading $k$ in its perceptual field adds one term:

$$
l_t = l_0 + \sum_{k=1}^{t}\big(l(m \mid z_k, x_k) - l_0\big) = \sum_{k=1}^{t} l(m \mid z_k, x_k) - (t - 1)\,l_0
$$

A reading outside the perceptual field adds 0. Now swap two readings $i$ and $j$. Only the order of two terms in the sum changes.
Addition is commutative and associative, so the sum stays the same. Any order is a chain of such swaps.
So every order gives the same $l_t$. The map $l \mapsto p = 1 - 1/(1 + e^{l})$ is one-to-one, so $p(m \mid x_{1:t}, z_{1:t})$ is the same too.
The proof needs two conditions. The term of reading $k$ depends only on $(z_k, x_k)$, not on the map so far. Nothing changes $l$ between the updates.

**Analogy.** A jar of coins. You add 2, take out 1, add 3. The order changes nothing in the end. A jar that holds at most 4 coins breaks this: an early overflow loses coins.

**Do.** Fill in `logodds_closed_form(inverse_probs, prior)`: the closed form above, for each cell.

**Observe.** 1000 random orders of the ten readings (source: `results.json`, key `order`):

| Map | Largest change of $l$ over 1000 orders |
|---|---:|
| Plain log odds (ours) | $8.9 \times 10^{-16}$ (round-off only) |
| Closed form against recursion | 0 |
| Log odds clamped to $[-3, 4]$ after each update (the clamp of `isaac-sim/lime_lab/mapping.py` lines 50-51) | 0.811 |

In 1D the clamp changes no cell from free to occupied (0 of 1000 orders). In 2D it does: see Ex 4.

**Teach back.** Many map libraries clamp the log odds, so that a map can adapt when a door opens. Which step of the proof fails then?

**Gap check.** Reread deck 12 p27 and p30. The proof is the step from a product of odds to a sum of log odds.

**Course pitfall.** Solution 08 p5 unrolls the recursion to $\sum_{k=1}^{t} l(m \mid z_k, x_k) - t\,l(m)$. One prior term too many: the start value $l_0$ adds one $l(m)$ back.
The correct sum is $\sum_k l(m \mid z_k, x_k) - (t-1)\,l(m)$. With the prior 0.5 of the sheet, $l(m) = 0$ and both give the same number.
`test_ex3_closed_form_equals_the_recursive_update` uses the prior 0.3, where the two differ.

### Ex 4 (ours, not on the sheet): the same filter on a 2D laser grid

A laser beam in 2D crosses a line of cells. The cells before the end point are free. The cell that holds the end point gets the occupied value (deck 12 p44).
A beam that reaches the maximum range found nothing: its cells are free, and its last cell gets no update.
A Bresenham line gives the cells of one beam. It moves one cell along the longer axis per step. The shorter axis rounds to the nearest cell.
Deck 12 p31 loops over cells, not over beams. So each cell changes at most once per scan, and an occupied end wins over a free pass.

**Analogy.** A torch in a dark, dusty room. The light shows empty air until it hits a wall. Behind the wall you learn nothing.

**Do.** Fill in `ray_cells(start, end)`, `scan_cells(geometry, pose, ranges, angles, max_range)` and `integrate_scan(...)`.
Three traps. Python's `int()` rounds toward zero, so use floor for negative cells. List each cell once per scan. Return a new array.

**Observe.** The test world is a 6 m x 5 m room with two boxes. The robot takes scans at 80 known poses on a loop.
Each scan has 360 beams, a maximum range of 3.5 m and range noise of 0.01 m. The cells are 5 cm wide.
The same 80 scans also go into `OccupancyGrid2D` of `isaac-sim/lime_lab/mapping.py` (source: `results.json`, key `map_2d`):

| Map | Occupied precision | Wall recall | Free cells that are walls | Time per scan | Reversed scan order: largest change of $l$ | Cells that change sign |
|---|---:|---:|---:|---:|---:|---:|
| Ours, `integrate_scan` | 1.000 | 1.000 | 0.04 % (4 of 11000) | 3.0 ms | $1.4 \times 10^{-14}$ | 0 |
| `lime_lab` `OccupancyGrid2D` | 1.000 | 1.000 | 0.63 % (70 of 11103) | 21.0 ms | 7.0 | 97 |

Precision and recall allow one cell of tolerance. The times come from Slurm job 26025295 on a CPU node, one process.

![Truth, our map and the lime_lab map of the same scans](figures/sheet08_map_2d.png)

Both maps find the walls and the boxes. The inside of the boxes stays unknown (grey): no beam enters it.
The `lime_lab` grid clamps $l$ to $[-3, 4]$. Its free space therefore reaches only $p = 0.047$ (light grey).
It updates a cell once per beam, so grazing beams can push a wall cell to free. That gives 0.63 % free cells that are walls, against 0.04 % for ours.
Reversed order changes 488 cells of the `lime_lab` map, and 97 of them change sign.

**Teach back.** Why does our map give the same result for any order of the scans, but the `lime_lab` map does not? Which of the two would you rather use for a door that opens?

**Gap check.** Reread deck 12 p31 (perceptual field) and p44 (laser model). The proof of Ex 3 is the reason for the "Reversed scan order" column.

## Our numbers against the official solution

| Item | Official solution | Ours | Agreement |
|---|---|---|---|
| Ex 1: hits and misses after 3 readings | $c_0$ 0/3, $c_1$ 1/2, $c_2$ 1/1, $c_3$ 1/0 (solution 08 p1) | Same (test `test_ex1_beliefs_after_the_first_three_readings`) | Same |
| Ex 1: last reading | $z_{t3} = 2$ (solution 08 p2) | `find_last_reading` gives `[2]`, the only candidate | Same |
| Ex 2: map, figure of solution 08 p4 (read by eye) | 0 up to 70 cm. About 0.27, 0.82, 0.87, 0.6, 0.39 and 0.30 at 90 to 140 cm. 0.6 at 150-170 cm, 0.5 at 180-200 cm. | `cell_size=10`: 0.278, 0.825, 0.880, 0.591, 0.391, 0.300 at 90 to 140 cm. 0.600 and 0.500 behind. | Same at all 21 cells |
| Ex 2: map with the sheet text | No figure | `cell_size=0`: shifted by one cell at 80-110 cm, 0.300 at 150 cm | Course pitfall (Ex 2) |
| Ex 3: proof | Sum of log odds, commutative (solution 08 p5) | Same argument; closed form with $-(t-1)\,l_0$ | Course pitfall (Ex 3) |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `counting_beliefs(readings, n_cells)` | Ex 1 | Beliefs (n_cells,), NaN where no beam reached |
| `find_last_reading(beliefs, first_readings, n_cells)` | Ex 1 | List of the readings 0..n_cells that fit |
| `prob_to_logodds(p)`, `logodds_to_prob(log_odds)` | Ex 2 | Same shape as the input |
| `inverse_sensor_model_1d(cells, z, p_free=0.3, p_occ=0.6, behind=20.0, cell_size=0.0)` | Ex 2 | $p(m_i \mid z)$ per cell, NaN = no update |
| `occupancy_grid_mapping_1d(cells, readings, prior=0.5, p_free=0.3, p_occ=0.6, behind=20.0, cell_size=0.0)` | Ex 2 | Log odds per cell |
| `logodds_closed_form(inverse_probs, prior=0.5)` | Ex 3 | Log odds per cell |
| `ray_cells(start, end)` | Ex 4 | Cells (n + 1, 2) of one beam |
| `scan_cells(geometry, pose, ranges, angles, max_range)` | Ex 4 | `(free (F, 2), occupied (O, 2))` |
| `integrate_scan(logodds, geometry, pose, ranges, angles, max_range, p_free=0.4, p_occ=0.7, prior=0.5)` | Ex 4 | New log-odds array |

Public 2D API for later lessons. Load it with `course.load(course.ROOT / "sheet08_mapping", "solution")`:

| Name | Signature | Contract |
|---|---|---|
| `GridGeometry` | `GridGeometry(origin: tuple[float, float], resolution: float, shape: tuple[int, int])` | Frozen dataclass. Cell `(row, col)` covers $x \in [x_0 + col \cdot res, x_0 + (col+1) \cdot res)$, the same for $y$ with `row`. |
| `GridGeometry.from_bounds` | `from_bounds(x_min, x_max, y_min, y_max, resolution) -> GridGeometry` | Shape from the bounds. |
| `GridGeometry.world_to_cell` | `world_to_cell(xy: (..., 2)) -> (..., 2) int` | `(row, col)` by floor; may lie outside the grid. |
| `GridGeometry.cell_centers` | `cell_centers(cells: (..., 2)) -> (..., 2)` | World `(x, y)` of the cell centers. |
| `GridGeometry.inside` | `inside(cells: (..., 2)) -> bool (...)` | True for cells in the grid. |
| `GridGeometry.extent` | `extent() -> (x_min, x_max, y_min, y_max)` | For `imshow(..., origin="lower")`. |
| `prob_to_logodds`, `logodds_to_prob` | `prob_to_logodds(p) -> log_odds`, `logodds_to_prob(log_odds) -> p` | Element-wise, number or array. |
| `ray_cells` | `ray_cells(start: (2,), end: (2,)) -> (n + 1, 2) int` | Bresenham, both ends included. |
| `scan_cells` | `scan_cells(geometry, pose: (3,), ranges: (K,), angles: (K,), max_range: float) -> (free (F, 2), occupied (O, 2))` | Unique cells inside the grid; occupied wins. A range $\ge$ `max_range` gives no occupied cell. The function skips ranges that are not finite or $\le 0$. |
| `integrate_scan` | `integrate_scan(logodds: (rows, cols), geometry, pose, ranges, angles, max_range, p_free=0.4, p_occ=0.7, prior=0.5) -> (rows, cols)` | One step of deck 12 p31. Returns a new array, no clamping. |
| `helpers.empty_logodds` | `empty_logodds(geometry, prior=0.5) -> (rows, cols)` | A new map at $l_0$. |
| `helpers.simulate_scan` | `simulate_scan(pose, segments, angles, max_range=3.5, noise_std=0.01, rng=None) -> (K,)` | Laser ranges against wall segments; no hit gives `max_range`. |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 08` | Tests `exercise.py`. |
| `pixi run --frozen -e pora python mobile_robotics/check.py show 08 inverse_sensor_model_1d` | Prints our solution of one function. |
| `pixi run --frozen -e pora python mobile_robotics/sheet08_mapping/run.py` | Writes the figures and `results.json` of our solution (about 7 s). |

## Verification

| Check | Command | Result on 2026-11-29 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python mobile_robotics/check.py run --solution --sheet 08` | `DONE`: 18 passed |
| The scaffold | `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 08` | `OPEN`: 18 open, 0 failed |
| Figures | `pixi run --frozen -e pora python mobile_robotics/sheet08_mapping/run.py` | 2 PNG files and `results.json`, 7 s on an interactive node |
| Slurm | `tools/submit.sh --export=ALL,SHEETS="07 08 09" slurms/mobile_robotics.sh` | Job 26025295 on a CPU node: `DONE` 18 passed, `run.py` status 0, the same values as the interactive run |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py mobile_robotics/sheet08_mapping/README.md` | 0 `long` findings |

Plain `sbatch` works too with your own options, for example `sbatch -p cpu slurms/mobile_robotics.sh`.

| Not tested | Reason |
|---|---|
| Real laser data | The 2D part uses simulated scans with known poses. Grid-based SLAM (lecture 15) adds unknown poses. |
| The sonar inverse model of deck 12 p33-40 | Not part of the sheet. The 2D part uses the laser model of p44. |
