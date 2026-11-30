# ch04-rrt

Solved notebook: `pora_solutions/ch04/exercises/rrt.ipynb` (Problem 2 of chapter 4).
The four blocks are in the helper file `pora_solutions/ch04/exercises/rrt.py`. The notebook has no block.
Sources: the notebook text, the raw chapter `third_party/_web/pora/motion-planning.md`, the digest `third_party/_digests/pora/motion-planning.md`.

## The idea

A robot must go from a start point to a goal point, and boxes block the way.
RRT does not compute the shape of the free space. It grows a tree of short, safe branches from the start.
In each iteration it picks a random point and finds the nearest tree node.
Then it adds one step of length `eps` at most from that node toward the random point.
The planner discards a step that touches a box. Sometimes the random point is the goal itself, and that pulls the tree to the goal.
When a branch reaches the goal, the parent links give the path back to the start.

The path of RRT zigzags, because random points made it. Shortcutting removes each node that the path does not need.

## Blocks

```mermaid
flowchart TD
    S["Tree V = [x_init]"] --> B{"rand() < goal_bias ?"}
    B -- yes --> G["x_rand = x_goal"]
    B -- no --> R["x_rand = uniform sample"]
    G --> N["Block 2: nearest_neighbor<br/>index of the nearest tree node, x_near"]
    R --> N
    N --> T["Block 3: steer_towards<br/>x_new = one step of eps at most from x_near toward x_rand"]
    T --> F{"is_free_motion(x_near, x_new) ?"}
    F -- no --> B
    F -- yes --> A["Block 0: add Node(x_new, parent = index of x_near)"]
    A --> Q{"x_new == x_goal ?"}
    Q -- no --> B
    Q -- yes --> P["Block 0: follow the parents back, reverse the list"]
    P --> C["Block 1: shortcut_path<br/>remove each node that is not needed"]
```

The block numbers follow the order in `rrt.py`, as `tools/pora_check.py` counts them.

| Symbol in the chapter | Name in the code | Meaning |
|---|---|---|
| $`q_S`$, $`q_G`$ | `self.x_init`, `self.x_goal` | Start and goal. |
| $`q_{rand}`$ | `x_rand` | The target of one iteration: a uniform sample or the goal. |
| $`q_{near}`$ | `x_near`, index `nn_idx` | The tree node nearest to the target. |
| $`q_{new}`$ | `x_new` | The new node, one bounded step from $`q_{near}`$. |
| $`\alpha`$ | `goal_bias` (0.05) | Probability that the target is the goal. |
| $`N_{max}`$ | `max_iters` (500) | Iteration budget. |
| $`\epsilon`$ | `eps` (1.0) | Maximum length of one tree edge. |

### Block 0: RRT.solve

| Item | Content |
|---|---|
| Function | `RRT.solve` |
| What the exercise asks | Run RRT. Fill `self.V` (the tree), `success`, and `self.path` (a list of `Node` from `x_init` to `x_goal`). |
| Approach | One loop of `max_iters` iterations: sample, nearest neighbor, steer, collision check, add, goal test. On success, follow the parent indices. |
| Key formula | Algorithm 3 in Problem 2 (Section 4.7). It is the loop of Section 4.4.2, steps 1 to 4, plus the goal sampling bias $`\alpha`$. |
| Stop rule | Algorithm 3 tests $`q' = q_G`$ exactly. Block 3 returns the goal object itself when it is nearer than `eps`, so the test is safe. |
| Common mistake 1 | You check the long segment from `x_near` to `x_rand`. The tree edge is the short segment from `x_near` to `x_new`. |
| Common mistake 2 | You swap the arguments of `steer_towards`. The step starts at the tree node and goes toward the sample. |
| Common mistake 3 | You store the parent as a point. `plot_tree` reads `self.V[node.parent]`, so the parent is an index into `self.V`. |
| Common mistake 4 | You do not reverse the list. The walk along the parents runs from the goal to the start. |
| Common mistake 5 | You set `goal_bias = 0`. A uniform sample is never exactly the goal, so the planner cannot finish. |

Three facts about the solution that are not in the exercise text:

- The solution sets `self.path = None` at the start. A failed call then leaves no path of an earlier call.
- Algorithm 3 has no state-space test. The workspace is a convex box, so a step between two inside points stays inside.
- Section 4.4.2 says "sufficiently close to the goal". Algorithm 3 is stricter: the goal itself must be a tree node.

### Block 1: RRT shortcut path

| Item | Content |
|---|---|
| Function | `RRT.shortcut_path` |
| What the exercise asks | Remove nodes from `self.path` that are not strictly needed. The path must stay collision-free. |
| Approach | Take three consecutive nodes A, B, C. If `is_free_motion(A, C)` is true, remove B. Repeat the passes until one pass removes nothing. |
| Key formula | Triangle inequality: $`\lVert C - A \rVert \leq \lVert B - A \rVert + \lVert C - B \rVert`$. Each removal keeps or reduces the length. Source: notebook cell 6 and Problem 2, part 2. |
| Common mistake 1 | You delete inside `for i in range(len(self.path))`. The list gets shorter, and the loop skips nodes or fails with an index error. |
| Common mistake 2 | You pass `Node` objects to `is_free_motion`. The function needs the points: `self.path[i - 1].point`. |
| Common mistake 3 | You make only one pass. A removal can open a new shortcut for a node earlier in the list. |
| Common mistake 4 | You let the index reach 0 or the last index. The start and the goal must stay. |

Limit of the method: shortcutting only removes nodes. It cannot move a node, so the result is not the shortest path.

Block 1 removes node B only when the direct segment from A to C is free. That segment is never longer than the detour through B.

```math
\textcolor{#7d6cc4}{\lVert C - A \rVert} \leq \lVert \textcolor{#3078db}{B} - A \rVert + \lVert C - \textcolor{#3078db}{B} \rVert
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\lVert C - A \rVert} &\quad \textcolor{#7d6cc4}{\textbf{shortcut length}\text{: the direct segment from A to C}}
\\ \textcolor{#3078db}{B} &\quad \textcolor{#3078db}{\textbf{middle node}\text{: the node that the shortcut removes}}
\end{aligned}
```

### Block 2: GeometricRRT nearest neighbor

| Item | Content |
|---|---|
| Function | `GeometricRRT.nearest_neighbor` |
| What the exercise asks | Return the index of the node in `self.V` with the smallest steering distance to `x`. |
| Approach | Stack the node points in one array. Subtract `x`. Take `np.argmin` of the row norms. |
| Key formula | $`i^{*} = \arg\min_i \lVert v_i - x \rVert_2`$. It is step 2 of Section 4.4.2 with the Euclidean metric $`d`$. |
| Common mistake 1 | You return the point or the `Node`. `solve` and `solve_optimal` use the result as an index: `self.V[nn_idx]`. |
| Common mistake 2 | You use `axis=0` in `np.linalg.norm`. That gives one norm per coordinate, not one norm per node. |

Block 2 finds the tree node nearest to the target point. The tree then grows from this node.

```math
\textcolor{#3078db}{i^{*}} = \arg\min_i \lVert \textcolor{#3078db}{v_i} - \textcolor{#168874}{x} \rVert_2
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{i^{*}} &\quad \textcolor{#3078db}{\textbf{nearest index}\text{: index of the tree node to extend}}
\\ \textcolor{#3078db}{v_i} &\quad \textcolor{#3078db}{\textbf{tree node}\text{: point of node } i \text{ in the tree}}
\\ \textcolor{#168874}{x} &\quad \textcolor{#168874}{\textbf{target}\text{: the random sample or the goal}}
\end{aligned}
```

The linear scan costs $`O(n)`$ for each query. Section 4.4.1 names nearest-neighbor queries as one of the two main costs.

### Block 3: GeometricRRT steer towards

| Item | Content |
|---|---|
| Function | `GeometricRRT.steer_towards` |
| What the exercise asks | Return `x2` if it is nearer than `eps`. If not, return the point at distance `eps` from `x1` on the straight line to `x2`. |
| Approach | Compute `dist = np.linalg.norm(x2 - x1)`. Return `x2`, or `x1 + eps * (x2 - x1) / dist`. |
| Key formula | $`q_{new} = q_{near} + \epsilon \, \dfrac{q_{rand} - q_{near}}{\lVert q_{rand} - q_{near} \rVert}`$ if the distance is $`\geq \epsilon`$, else $`q_{new} = q_{rand}`$. It is step 3 of Section 4.4.2. |
| Common mistake 1 | You do not divide by the distance. The step then has the length $`\epsilon \cdot`$ distance, not $`\epsilon`$. |
| Common mistake 2 | You always step `eps`. The step then jumps over a near goal, and the test `x_new == x_goal` never succeeds. |
| Common mistake 3 | You return `x1 + (x2 - x1)` for a near target. Rounding can then make the result differ from `x2` in the last bit. |

Block 3 makes one bounded step from the nearest node toward the target. The bound keeps each tree edge short.

```math
\textcolor{#3078db}{q_{new}} = \begin{cases} \textcolor{#3078db}{q_{near}} + \textcolor{#7d6cc4}{\epsilon} \, \dfrac{\textcolor{#168874}{q_{rand}} - \textcolor{#3078db}{q_{near}}}{\lVert q_{rand} - q_{near} \rVert} & \text{if } \lVert q_{rand} - q_{near} \rVert \geq \textcolor{#7d6cc4}{\epsilon}
\\ \textcolor{#168874}{q_{rand}} & \text{else} \end{cases}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{q_{new}} &\quad \textcolor{#3078db}{\textbf{new node}\text{: joins the tree if the motion is free}}
\\ \textcolor{#3078db}{q_{near}} &\quad \textcolor{#3078db}{\textbf{nearest node}\text{: where the step starts}}
\\ \textcolor{#7d6cc4}{\epsilon} &\quad \textcolor{#7d6cc4}{\textbf{maximum edge length}\text{: the longest allowed step}}
\\ \textcolor{#168874}{q_{rand}} &\quad \textcolor{#168874}{\textbf{target}\text{: the random sample or the goal}}
\end{aligned}
```

## Verification

TEACHING.md, section 6, lists `rrt.ipynb` in Block G. The table of Block G has no "Done when" column.
The criterion of section 2 applies: each block has code, and the run has no error.
The run record shows `"ok": true` and 4 of 4 blocks.
The table below adds independent checks. The script is `pora_solutions/_notes/_review/ch04-rrt/check_rrt.py`.

Independent references in the script:

- Nearest neighbor: `scipy.spatial.cKDTree`.
- Collision test: dense point samples on each segment against the box bounds, in plain numpy.
- Shortest possible path: a visibility graph over the obstacle corners, solved with `scipy.sparse.csgraph.dijkstra`.

The shortest possible path is $`(1,9) \rightarrow (4,7) \rightarrow (6,3) \rightarrow (9,1)`$, with length $`C^{*} = 2\sqrt{13} + 2\sqrt{5} = 11.6832`$.
No planner in this workspace can return a shorter path.

| Check | Expected | Got | Pass |
|---|---|---|---|
| Notebook run with `run-one` | `"ok": true`, 4 of 4 blocks filled | `"ok": true`, 4 of 4 | yes |
| Text outside the blocks of `rrt.py`, compared with upstream | identical | identical | yes |
| `nearest_neighbor` against `cKDTree`, 4000 queries | 0 mismatches | 0 mismatches | yes |
| `steer_towards`, 3-4-5 triangle, `eps = 1` | `[1.6, 2.8]` | `[1.6, 2.8]` | yes |
| `steer_towards`, near target | the object `x2` itself | the object `x2` itself | yes |
| `steer_towards`, 4596 random far targets: step length and position on the line | error below 1e-12 | 1.1e-15 and 1.2e-15 | yes |
| `steer_towards` with `x1 == x2` | no division by zero | returns `x2` | yes |
| Visibility-graph optimum against the hand value | 11.683239 | 11.683239 | yes |
| `solve` success rate, `eps` 1.0, `max_iters` 500, 1000 seeds | 0.95 or more | 1.000 | yes |
| Tree structure in 1000 runs: root, one earlier parent per node, path follows tree edges | 0 violations | 0 violations | yes |
| Each tree edge has a length of `eps` at most | 0 violations | 0 violations | yes |
| Each tree edge is collision-free, independent numpy test | 0 violations | 0 violations | yes |
| Path starts at `x_init` and ends at `x_goal` | 0 violations | 0 violations | yes |
| RRT path length against the optimum 11.6832 | never shorter | minimum 12.1316 | yes |
| Shortcut path: subsequence, same ends, collision-free, not longer, no more shortcut possible | 0 violations in 1000 runs | 0 violations | yes |
| Mean length, RRT against shortcut | shortcut is shorter | 15.089 to 12.724 | yes |
| `goal_bias = 0` | no success, `self.path` is `None` | no success, `None`, 431 nodes | yes |
| `goal_bias = 1` with the boxes (the straight line is blocked) | no success | no success | yes |
| Empty workspace, `goal_bias = 1` | length $`8\sqrt{2} = 11.313708`$, 13 nodes | 11.313708, 13 nodes | yes |
| Empty workspace, shortcut | 2 nodes | 2 nodes | yes |
| Shortcut on a hand-made path over a wall | `(1,1)`, `(5,7)`, `(9,1)` | `(1,1)`, `(5,7)`, `(9,1)` | yes |
| RRT* (book code) with these helper blocks, 100 seeds | cost not below 11.6832, mean below RRT | minimum 11.9103, mean 12.680 | yes |

Run the checks again with this command:

```bash
# Run from the repository root.
.pixi/envs/pora/bin/python pora_solutions/_notes/_review/ch04-rrt/check_rrt.py
```

## What to look at in the output

The notebook sets no random seed. Each run gives a different tree and a different path cost.
The numbers below are from the last run and from the 1000-seed check.

| Cell | What you see | What shows success |
|---|---|---|
| 3 | The 10 by 10 workspace with four blue boxes. | The plot shows four boxes. |
| 5 | The tree in light blue and the green solution path. | The green path joins $`x_{init}`$ and $`x_{goal}`$. No edge crosses a box. No edge is longer than 1. |
| 7 | The original path in purple and the shortcut path in green. | The green path uses a few nodes of the purple path. Its segments are long and straight. They pass near box corners. |
| 9 | The RRT* tree with all 500 iterations and the line `Path cost`. | The tree fills the free space. The cost was 12.720 in the last run. |

Numbers to compare with your run:

| Quantity | Value |
|---|---|
| Straight-line distance from start to goal (blocked) | 11.314 |
| Shortest possible path $`C^{*}`$ | 11.683 |
| Mean RRT path length, 1000 seeds | 15.089 |
| Mean shortcut path length, 1000 seeds | 12.724 |
| Mean RRT* cost at 500 iterations, 100 seeds | 12.680 |
| Mean path nodes, before and after the shortcut | 17.0 and 3.8 |
| Mean tree size when RRT stops | 71 nodes (maximum 220) |

These numbers agree with the chapter. Section 4.4.2 states that RRT finds a feasible path fast, but the path is often suboptimal.
Section 4.4.3 states that RRT* adds a rewiring step to improve the path.
RRT stops at about 71 nodes. RRT* uses all 500 iterations and gets nearer to $`C^{*}`$.

The plots of one run are in `pora_solutions/_notes/_review/ch04-rrt/` (`executed_cell5_1.png`, `executed_cell7_2.png`, `executed_cell9_3.png`).

Three observations about the book code. The solution does not change this code.

- `run-one` sets the `Agg` plot backend. The executed copy then has no pictures.
- Set `MPLBACKEND=module://matplotlib_inline.backend_inline` before the command to get the pictures.
- `solve_optimal` appends the start node two times to `self.path`. The extra segment has length zero and does not change the cost.

## Run time

| Run | Time |
|---|---|
| Notebook with `run-one` | 5 to 8 seconds |
| `check_rrt.py` (1000 RRT runs and 100 RRT* runs) | 86 seconds |

## Link to the SO-101 pipeline

The SO-101 pipeline does not use RRT. TEACHING.md puts this notebook in Block G: a fixed-base arm with a learned policy does not use it directly.
Judgment from the chapter digest: MoveIt 2 in `third_party/ros2srrc` plans with sampling-based planners.
It runs this type of loop in the joint space of an arm.
