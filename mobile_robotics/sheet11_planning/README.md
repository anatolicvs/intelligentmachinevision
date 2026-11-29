# Sheet 11: Path planning

## Overview

A robot plans its path on an occupancy grid map. Each free cell is a node of a graph, and each step to a neighbour is an edge.
Dijkstra's algorithm finds the cheapest path. A* finds the same path faster with a heuristic, an estimate of the cost to the goal.
The lecture adds two tools. A blurred or inflated map keeps the path away from walls. The dynamic window approach (DWA) picks safe velocities.

The sheet PDF is missing upstream: `exercises/sheet11.pdf` returns HTTP 404 (`FACT_SHEET.md` section 2).
We rebuilt the tasks from the official solution, which repeats each task text, and from the framework.

| Item | Value |
|---|---|
| Sheet | None (HTTP 404). Tasks rebuilt from `solutions/11/sheet11sol.pdf` p1-4 and `planning_framework.py` (both private) |
| Lecture | `19-pathplanning` (hidden on the course page): DWA p6-26, C-space p27-31, A* p37-38, value iteration p40, map convolution p42-46 |
| Official solution | `files/exercises/solutions/11/sheet11sol.pdf` p1-4, dated 2021-09-09 (private) |
| Framework | `extracted/planning_framework/` (private): `planning_framework.py` (Python 2) and `map.txt` (53 x 49 occupancy probabilities) |
| Your file | [`exercise.py`](exercise.py): 8 functions to fill in |
| Our solution | [`solution.py`](solution.py); search loop, maps and DWA simulation in [`helpers.py`](helpers.py) |
| Deeper lessons | A* with unit cost: [`pora_solutions/ch04/exercises/a_star.py`](../../pora_solutions/ch04/exercises/a_star.py). Dijkstra on a roadmap: [`pora_solutions/ch04/prm_star.ipynb`](../../pora_solutions/ch04/prm_star.ipynb). This lesson does not repeat them. |
| Reused code | `cost_map` of [`fundamentals/tsdf_mapping/esdf.py`](../../fundamentals/tsdf_mapping/esdf.py) for the C-space map |
| Time | About 3 hours. Ex 1 and Ex 2: 90 minutes. Convolution and C-space: 30 minutes. DWA: 1 hour. |
| After this sheet | You can plan with Dijkstra and A* and judge a heuristic. You can trade path cost for speed and explain a DWA failure. |

```mermaid
flowchart LR
    O[Open cells] --> S["Pick the cell with the smallest f = g + factor * h"]
    S --> C[Close it]
    C --> G{Goal?}
    G -->|yes| P[Follow the predecessors back: path]
    G -->|no| N["Ex 1a: its 8 neighbours"]
    N --> E["Ex 1b: edge cost of each step"]
    E --> U["Ex 1c: update g and the predecessor if cheaper"]
    U --> O
```

The heuristic $h$ is Ex 2b. The factor is 0 for Dijkstra, 1 for A* and larger for Ex 2c.

## Prerequisites

| Item | Value |
|---|---|
| Environment | pixi environment `pora` (NumPy, SciPy, Matplotlib, pytest). Install pixi (https://pixi.sh). |
| Working directory | The repository root |
| Earlier sheets | Sheet 08 (occupancy grid maps): the planner reads occupancy probabilities |
| Private course copy | Optional. Two tests and the `course_map` numbers read `map.txt`. Without the copy they skip. |

## Quickstart

```bash
pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 11
pixi run --frozen -e pora python mobile_robotics/sheet11_planning/run.py --quick --target exercise
```

The first command tests your `exercise.py`. At the start it reports `OPEN`: 2 tests pass (helpers), 25 tests are open.
The second command writes your figures with the suffix `_exercise` into `figures/`. It stops at the first task that you did not fill in.
Our full study runs on a CPU node: `tools/submit.sh --export=ALL,SHEETS="11" slurms/mobile_robotics.sh`.
The figures show synthetic maps only. `map.txt` is course data without a license, so its results appear as numbers.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.

### Ex 1 (a): the 8-neighbourhood

The graph connects each cell with the up to 8 cells around it (solution 11 p1). They lie to the left and right, above and below, and on the four diagonals.
A cell on the border has 5 neighbours, a corner cell 3. The deck shows the same 8 moves (deck p39).

**Analogy.** A king on a chess board. He moves one square in any direction, but not off the board.

**Do.** Fill in `get_neighborhood(cell, occ_map_shape)`. Return a list of `(x, y)` tuples. Trap: do not return the cell itself.

**Observe.** The tests check an inner cell (8 neighbours), corner cells (3) and side cells (5).

**Teach back.** How many edges does a 53 x 49 grid with all cells free have in the 8-neighbourhood?

**Gap check.** Reread deck `19-pathplanning` p39 and solution 11 p1-2.

### Ex 1 (b): an edge cost with occupancy

The step cost must prefer cells that are surely free and forbid obstacles. The official solution takes the step length plus a weighted occupancy (solution 11 p2):

$$c(p, q) = \begin{cases} \lVert q - p \rVert + w\,\mathrm{occ}(q) & \mathrm{occ}(q) < \tau \\ \infty & \mathrm{occ}(q) \ge \tau \end{cases} \qquad w = 10,\ \tau = 0.5$$

The threshold $\tau = 0.5$ is the prior of an unseen cell (solution 11 p2). So unknown cells count as obstacles.
In `map.txt`, 64.5 % of the cells hold exactly 0.5, and 74.4 % reach the threshold (key `course_map`).

**Analogy.** A hiker's map. Each step costs its length, plus a fee for a muddy patch. Nobody can cross a cliff.

**Do.** Fill in `get_edge_cost(parent, child, occ_map, threshold=0.5, weight=10.0)`. Trap: use the occupancy of the child, the cell that you step into.

**Observe.** The tests check a straight step (1) and a diagonal step ($\sqrt 2$). They also check steps into occupancy 0.2 ($1 + 2$) and 0.5 (infinite).

**Teach back.** What happens to the path if you set the threshold to 0.3? What happens if you set the weight to 0?

**Gap check.** Reread solution 11 p2 and deck `19-pathplanning` p43 and p46.

**Course pitfall.** Deck p46 says that the costs are "a product of path length and occupancy probability".
Solution 11 p2 adds them: length plus 10 times the occupancy. A pure product makes each step in a free cell cost 0.

### Ex 1 (c): the Dijkstra update

Dijkstra closes the open cell with the smallest cost $g$ from the start. Then it updates each neighbour $q$ of that cell $p$:

$$\text{if } g(p) + c(p, q) < g(q): \quad g(q) \leftarrow g(p) + c(p, q), \quad \text{pred}(q) \leftarrow p$$

The update runs only if the new cost is lower (solution 11 p3). The path follows the predecessors back from the goal.

**Analogy.** Water that floods a valley from the start. It reaches each place first along the cheapest way.

**Do.** Fill in `update_step(parent, costs, predecessors, occ_map)`. Change the arrays in place and return the cells that changed.
Trap: the update runs also for closed cells, as in the framework. Our search never expands a closed cell again.

**Observe.** On `map.txt` from start (22, 33) to goal (40, 15), Dijkstra closes 605 cells. The cheapest path costs 36.949 and is 36.38 cells long.
A test compares the costs with SciPy's Dijkstra on 6 synthetic maps: equal to $10^{-12}$.

**Teach back.** Why is the cost of a closed cell final in Dijkstra's algorithm?

**Gap check.** Reread deck `19-pathplanning` p36 and p40, and solution 11 p2-3.

**Course pitfall.** The framework does not run in `pora`. It uses Python 2 `print` statements (`planning_framework.py` lines 155-160).
It also uses the alias `np.int` (line 107), which NumPy 1.24 removed. Our search in `helpers.py` replaces its loop.
A heap picks the cells in the same order as the framework's search of the whole map. Tests show equal counts on `map.txt` and on 3 synthetic maps.

### Ex 2 (a): the properties of the heuristic

A* orders the open cells by $f = g + h$. The heuristic $h(n)$ estimates the cost from $n$ to the goal. Two properties keep A* optimal:

| Property | Condition | Effect |
|---|---|---|
| Admissible (deck p38) | $h(n) \le h^\ast(n)$, the true cost to the goal | A* never skips the cheapest path for a cheaper-looking one |
| Consistent (solution 11 p3) | $h(n) \le c(n, n') + h(n')$ for each edge, and $h(\text{goal}) = 0$ | $f$ never falls along a path. A closed cell has its final cost. |

A consistent heuristic is also admissible. Admissibility alone is enough if A* may open a closed cell again.
The framework never does that, so it needs consistency. Deck p40 adds that the exact cost to the goal is the best heuristic.

**Analogy.** A taxi meter that shows the distance as the crow flies. It never shows more than the real fare.

**Do.** No code. Write both properties in your own words and say which one the framework needs.

**Observe.** See Ex 2 (b): the tests check both properties in each cell of 6 maps.

**Teach back.** Give a heuristic that is admissible but not consistent on a grid. What can go wrong in the framework's loop?

**Gap check.** Reread deck `19-pathplanning` p37-38 and p40, and solution 11 p3.

**Course pitfall.** Deck p38 requires only admissibility. Solution 11 p3 requires admissibility and consistency.
Both are right for different loops: the framework closes each cell for good, so it needs consistency.

### Ex 2 (b): the heuristic

The straight-line distance is a good heuristic (solution 11 p3): $h(n) = \lVert n - \text{goal} \rVert$.
Each step costs at least its length, because the occupancy term is never negative. So $h \le h^\ast$.
The triangle inequality gives $h(n) \le \lVert n - n' \rVert + h(n') \le c(n, n') + h(n')$. So $h$ is also consistent.

**Analogy.** A ruler on the map. No road is shorter than the ruler line.

**Do.** Fill in `get_heuristic(cell, goal)`. Trap: do not add the occupancy. Then $h$ can exceed the true cost.

**Observe.** The tests compute the true cost to the goal in each cell of 6 maps. $h \le h^\ast$ and the consistency hold in each cell.
On `map.txt`, A* closes 391 cells against 605 for Dijkstra, with the same cost 36.949.
On 200 synthetic maps (60 x 60), A* closes a median of 0.35 of Dijkstra's cells, with the same costs. The 25 % and 75 % quantiles are 0.27 and 0.44.
The octile distance is the exact length of the shortest 8-neighbour path in a free map.
On the synthetic maps, it closes a median of 0.894 of the cells of the Euclidean A*. On `map.txt` it closes 364 cells.
Source: [`figures/results.json`](figures/results.json), keys `course_map`, `synthetic`.

**Teach back.** Why is the octile distance a better heuristic on this grid, and why is it still admissible?

**Gap check.** Reread deck `19-pathplanning` p38 and solution 11 p3.

### Ex 2 (c): inflate the heuristic

Weighted A* orders the cells by $f = g + \varepsilon h$ with $\varepsilon \ge 1$. A larger $\varepsilon$ pulls the search to the goal and closes fewer cells.
The path can then cost more, but at most $\varepsilon$ times the optimum $C^\ast$.

**Bound (sketch).** Take an optimal path $\pi^\ast$. Before the goal closes, some cell $n$ of $\pi^\ast$ is open with $g(n) = g^\ast(n)$.
Admissibility and $\varepsilon \ge 1$ give

$$f(n) = g^\ast(n) + \varepsilon\,h(n) \le g^\ast(n) + \varepsilon\,h^\ast(n) \le \varepsilon\,\big(g^\ast(n) + h^\ast(n)\big) = \varepsilon\,C^\ast .$$

A* picks the goal first, so $g(\text{goal}) = f(\text{goal}) \le f(n) \le \varepsilon C^\ast$.
This sketch lets A* open a closed cell again. For a loop that never does that, a consistent $h$ keeps the bound.
Likhachev, Gordon and Thrun prove it (ARA*, NIPS 2003).

**Analogy.** A driver in a hurry who follows the signs to the city centre. The driver arrives sooner, but not on the shortest road.

**Do.** Call `plan_path(occ_map, start, goal, heuristic_factor)` with factors 1, 2, 5 and 10. Compare the closed cells and the path cost.

**Observe.** `map.txt`, from (22, 33) to (40, 15):

| Factor | Closed cells | Path cost | Cost / optimum | Path length (cells) |
|---|---|---|---|---|
| 0 (Dijkstra) | 605 | 36.949 | 1.000 | 36.38 |
| 1 | 391 | 36.949 | 1.000 | 36.38 |
| 2 | 91 | 37.663 | 1.019 | 35.80 |
| 5 | 55 | 51.195 | 1.386 | 32.38 |
| 10 | 39 | 57.332 | 1.552 | 42.28 |

200 synthetic maps (60 x 60), medians over the maps:

| Factor | Closed cells / Dijkstra's | Cost / optimum (median) | Cost / optimum (worst map) | Maps with the optimal cost |
|---|---|---|---|---|
| 1 | 0.35 | 1.000 | 1.000 | 100 % |
| 1.5 | 0.046 | 1.014 | 1.092 | 8 % |
| 2 | 0.031 | 1.057 | 1.170 | 0.5 % |
| 5 | 0.026 | 1.183 | 1.696 | 0 % |
| 10 | 0.025 | 1.287 | 2.189 | 0 % |

No path broke the bound, on any map and for any factor. Beyond factor 2, the search saves little more, but the cost keeps growing.

![Closed cells and paths for five factors on one synthetic map](figures/sheet11_inflation.png)

![Search effort and path cost against the factor, 200 maps](figures/sheet11_inflation_stats.png)

**Teach back.** Why does a larger factor close fewer cells, and why can the cost never exceed the factor times the optimum?

**Gap check.** Reread deck `19-pathplanning` p37-38 and solution 11 p4.

**Course pitfall.** Solution 11 p4 says that the inflated heuristic loses the optimal path "with a multiple of 5 or 10".
On `map.txt` our search already loses it with factor 2: the cost rises from 36.949 to 37.663.
Our search closes the cells in the framework's order (tests), so this is no difference of tie rules.
Factors 2 and 5 even give shorter paths (35.80 and 32.38 cells) that cost more. The cost counts the occupancy; the length does not.

### Lecture: map convolution and the C-space

The cheapest path often runs close to obstacles (deck p42). A small error in the pose then means a collision.
Deck p43-46 blurs the map. Each pass replaces each cell by a weighted mean of itself and its two neighbours.
It runs along each row and each column (deck p45):

$$P'_i = \tfrac14 P_{i-1} + \tfrac12 P_i + \tfrac14 P_{i+1}, \qquad P'_0 = \tfrac23 P_0 + \tfrac13 P_1, \qquad P'_{n-1} = \tfrac13 P_{n-2} + \tfrac23 P_{n-1}$$

The C-space treats the robot as a point and makes each obstacle larger by the robot radius (deck p28-30).
We reuse `cost_map` of `fundamentals/tsdf_mapping/esdf.py` for this. Cells within 1 cell of an obstacle become obstacles.
Beyond 4 cells the extra cost is 0.

**Analogy.** Blurring is a wet paint brush along the walls. The C-space is a thick pen: you draw each wall as wide as the robot.

**Do.** Fill in `convolve_map(occ_map, runs=1)`. Trap: compute each pass from the old values, not from the values that the same pass already changed.

**Observe.** Take the 1D example of deck p44: cells c0 to c5, two runs.
The p45 rule gives 11/12 = 0.917, 0.6875, 0.3125, 0.0625, 0 and 0 (key `convolution_deck_example`).

Blurring has a danger: it also lowers the obstacle cells. A wall of one cell between free cells falls to 0.375 after two runs (test).
On `map.txt`, two runs lower 214 of the 1931 obstacle cells below the threshold 0.5. These cells become free for the planner.
A* on the plain blurred map then crosses one obstacle cell of the original map. We plan on the larger of the two values instead:

| Map for A* (`map.txt`) | Path found | Obstacle cells of the original map on the path | Cost on the original map | Smallest clearance |
|---|---|---|---|---|
| Original | yes | 0 | 36.949 | 1 cell |
| Blurred, 2 runs | yes | 1 | infinite | 0 cells |
| Larger of original and blurred | yes | 0 | 37.535 | 1 cell |
| C-space, robot radius 1 cell | no | - | - | - |

The C-space map has no path on `map.txt`. 3 cells of the cheapest path have a clearance of only 1 cell.
On 200 synthetic maps (start and goal at least 2 cells from obstacles), all three maps give a path:

| Map for A* (synthetic) | Median smallest clearance | Maps with a clearance of 1 cell or less | Median length | Median cost on the original map |
|---|---|---|---|---|
| Original | 2.00 cells | 9 | 39.0 | 49.6 |
| Larger of original and blurred | 2.24 cells | 6 | 40.1 | 51.3 |
| C-space with `cost_map` | 2.83 cells | 0 | 41.5 | 52.3 |

![Deck example with the p45 rule, and three A* paths on one synthetic map](figures/sheet11_convolution.png)

**Teach back.** Why can blurring open a thin wall, and why does the C-space map never do that?

**Gap check.** Reread deck `19-pathplanning` p28-30 and p42-46.

**Course pitfall.** The bars of deck p44 do not follow the rule of p45. We measured them in the rendered page: 0.845, 0.676, 0.309, 0.080.
The p45 rule gives 0.917, 0.6875, 0.3125, 0.0625. The cells c0 and c3 differ. One pixel of the plot is 0.003.

### Lecture: the dynamic window approach

A* plans on the map, but the robot must also react to its speed and to new obstacles. The DWA picks a velocity pair $(v, \omega)$ for each control period (deck p6).
Each pair drives the robot on a circular arc. The DWA keeps only safe and reachable pairs (deck p7-9):

$$V_a = \{(v, \omega) : v \le \sqrt{2\,\mathrm{dist}(v, \omega)\,a_v}\}, \qquad V_d = [v_0 \pm a_v\,\Delta t] \times [\omega_0 \pm a_\omega\,\Delta t], \qquad V_r = V_s \cap V_a \cap V_d$$

$\mathrm{dist}(v, \omega)$ is the arc length to the first obstacle on the arc. Among the pairs of $V_r$, the DWA takes the best value of (deck p11):

$$NF = \alpha \cdot \text{vel} + \beta \cdot \text{nf} + \gamma \cdot \Delta\text{nf} + \delta \cdot \text{goal}$$

The deck only labels the terms (p12-15). We follow Brock and Khatib (1999) as Ögren and Leonard describe them (IEEE T-RO 2005, section II):

| Term | Deck label | Our definition |
|---|---|---|
| vel | maximizes velocity (p12) | $v / v_{\max}$ |
| nf | considers the cost to reach the goal (p13) | Cosine between the heading at the arc end and the descent direction of the navigation function |
| $\Delta$nf | follows the grid path of A* (p14) | Fall of the navigation function along the arc, divided by $v_{\max} \cdot T$ |
| goal | goal nearness (p15) | 1 if the arc ends within 0.3 m of the goal |

The navigation function is the length of the shortest collision-free path to the goal. A Dijkstra run on a 5 cm grid computes it.
Our robot is a disc of radius 0.2 m. Its limits: $v_{\max}$ = 1 m/s, $a_v$ = 0.5 m/s², $\omega_{\max}$ = 1.5 rad/s, $a_\omega$ = 2 rad/s².
The control period is $\Delta t$ = 0.1 s, and the arc horizon is $T$ = 1 s.
The arc check adds a safety margin of 0.05 m. The robot holds a pair for one period before it can brake, so the check uses $\mathrm{dist} - v\,\Delta t$.

**Analogy.** A cyclist who looks one second ahead. She rides fast on a straight road, but she misses a narrow side street if she does not brake early.

**Do.** Fill in `dynamic_window`, `admissible` and `nf_terms`. `helpers.simulate_dwa` runs the loop with your three functions.
Trap: `admissible` must allow every pair if no obstacle lies on the arc (`dist` is infinite).

**Observe.** Two weight sets, $(\alpha, \beta, \gamma, \delta)$: W_fast = (1.5, 0.5, 1.0, 1.0) and W_careful = (0.6, 0.5, 1.0, 1.0). Key `dwa`:

| World | Weights | Outcome | Time | Distance driven |
|---|---|---|---|---|
| Room, 6 m x 4 m, three boxes (success case, deck p16) | W_fast | goal | 14.7 s | 10.6 m |
| T-junction of deck p17-25, start at 1 m/s | W_fast | no goal within 40 s | 40 s | 31.7 m |
| The same T-junction | W_careful | goal | 7.1 s | 6.6 m |

With W_fast the robot passes the side corridor too fast, turns at the far end and passes it again. That is the loop of deck p17-25.
We varied $\alpha$ with 8 slightly moved start poses each ($\beta$ = 0.5, $\gamma$ = 1, $\delta$ = 1):

| $\alpha$ | 0.3 | 0.6 | 0.9 | 1.2 | 1.5 | 1.8 |
|---|---|---|---|---|---|---|
| Room: goal reached | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 |
| T-junction: goal reached | 8 of 8 | 8 of 8 | 8 of 8 | 2 of 8 | 0 of 8 | 1 of 8 |

With 8 runs the 95 % intervals are wide. 8 of 8 means 68 to 100 %, and 0 of 8 means 0 to 32 %.
No run collided. The smallest clearance in the three runs above is 0.25 m: the radius plus the margin.

![Three DWA runs: the room, and the T-junction with two weight sets](figures/sheet11_dwa.png)

![Goal rate against the velocity weight](figures/sheet11_dwa_alpha.png)

**Teach back.** Why does a large velocity weight make the robot miss the side corridor, although the navigation function points into it?

**Gap check.** Reread deck `19-pathplanning` p6-26. Deck p47 shows 5D planning, which plans in the velocity space as well.

**Course pitfall.** Deck p7 compares $\omega$ with $\sqrt{2\,\mathrm{dist}(v,\omega)\,a_{rot}}$, where dist is a length. The units do not match.
We use the turn angle that remains on the arc, $\mathrm{dist}\,\lvert\omega\rvert / v$, in place of dist.

## Our numbers against the official solution

| Item | Official solution | Ours |
|---|---|---|
| Neighbourhood | 8 cells inside the map (p1-2) | Same; tests on inner, side and corner cells |
| Edge cost | Length + 10 occupancy, infinite from 0.5 (p2) | Same defaults: `OCCUPANCY_WEIGHT` 10, `OBSTACLE_THRESHOLD` 0.5 |
| Update condition | Update if the new cost is lower (p3) | Same |
| Heuristic | Straight-line distance; admissible and consistent (p3) | Same; both properties tested in each cell of 6 maps |
| Inflated heuristic | Faster; not optimal "with a multiple of 5 or 10" (p4) | `map.txt`: 391, 91, 55, 39 closed cells for factors 1, 2, 5, 10. Not optimal from factor 2 on: cost 1.019, 1.386, 1.552 times the optimum |
| Numbers on `map.txt` | None | Dijkstra: 605 closed cells, cost 36.949 |

## API/Interface

| Function | Task | Returns |
|---|---|---|
| `get_neighborhood(cell, occ_map_shape)` | Ex 1a | List of up to 8 `(x, y)` tuples |
| `get_edge_cost(parent, child, occ_map, threshold=0.5, weight=10.0)` | Ex 1b | Step cost, `math.inf` for an obstacle |
| `update_step(parent, costs, predecessors, occ_map)` | Ex 1c | List of the cells whose cost fell; arrays changed in place |
| `get_heuristic(cell, goal)` | Ex 2b | Estimated cost to the goal |
| `plan_path(occ_map, start, goal, heuristic_factor=1.0)` | given | `helpers.PlanResult`: `found`, `path`, `g_goal`, `expanded`, `costs`, `closed` |
| `convolve_map(occ_map, runs=1)` | lecture | Blurred copy of the map (deck p45 rule) |
| `dynamic_window(v, omega, params)` | lecture | `(v_low, v_high, omega_low, omega_high)` |
| `admissible(v, omega, dist, params)` | lecture | `True` if the robot can stop before the obstacle on the arc |
| `nf_terms(v, end_pose, start_xy, field, goal_xy, params)` | lecture | `[vel, nf, dnf, goal]` |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 11` | Tests `exercise.py` |
| `pixi run --frozen -e pora python mobile_robotics/check.py show 11 update_step` | Prints our `update_step` |
| `pixi run --frozen -e pora python mobile_robotics/sheet11_planning/run.py --quick` | Few maps and no DWA sweep, outputs with the suffix `_quick` |
| `tools/submit.sh --export=ALL,SHEETS="11" slurms/mobile_robotics.sh` | Tests and the full study on a CPU node |

Plain `sbatch` works too with your own options, for example `sbatch -p cpu slurms/mobile_robotics.sh`.

## Verification

| Check | Command | Result on 2026-11-29 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python mobile_robotics/check.py run --solution --sheet 11` | `DONE`: 27 passed |
| The scaffold | `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 11` | `OPEN`: 2 passed, 25 open, 0 failed |
| Full study | `tools/submit.sh --export=ALL,SHEETS="10 11" slurms/mobile_robotics.sh` | Job 26025317 on a CPU node: `DONE`, 27 passed; `run.py --workers 32` in 46 s |
| README style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py mobile_robotics/sheet11_planning/README.md` | Exit status 0: 0 long, 0 passive |
| Figures | `figures/` | 5 PNG files and `results.json` |
