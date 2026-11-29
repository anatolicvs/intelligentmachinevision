# Motion Planning

Source: <https://porabook.com/book/motion-planning/>. Part I, Robot Motion Planning and Control, Chapter 4. Notebook folder: `third_party/pora-exercises/ch04/`.

## Core Idea

Trajectory optimization is local, and it handles state-dependent constraints such as collision avoidance poorly.
Motion planning takes a global view: it finds a collision-free path from a start configuration to a goal configuration.
The mental model: move the problem into the configuration space $`\mathcal{C}`$, where the robot is one point.
A planner then searches a graph that represents the free space $`\mathcal{C}_{free}`$.
The four planner families differ in how they build this graph, or how they avoid it.
A geometric path is not the end: trajectory optimization refines it, and a tracking controller of Chapter 3 executes it.

## Chapter Map

```mermaid
flowchart TD
    A[4.1 Configuration space, C_free, C_obs, path tau] --> B[4.2 Grid-based planning]
    A --> C[4.3 Combinatorial planning]
    A --> D[4.4 Sampling-based planning]
    A --> E[4.5 Potential field methods]
    B --> F[Graph search: label correcting, DFS, BFS, Dijkstra, A*, D*]
    C --> G[Roadmap: cell decomposition, Voronoi, shortest path]
    G --> F
    D --> H[PRM: multi-query roadmap]
    D --> I[RRT: single-query tree]
    H --> F
    H --> J[4.4.3 Guarantees: PRM*, RRT*]
    I --> J
    J --> K[4.4.4 FMT*: lazy collision checks]
    I --> L[4.4.5 Kinodynamic planning: forward propagation]
    J --> M[4.4.6 Deterministic low-dispersion sampling]
    E --> N[Gradient descent on U = U_att + U_rep, local minima]
    F --> O[Path to trajectory optimization, then tracking control]
    K --> O
    L --> O
```

| Section | What it establishes |
|---|---|
| 4.1 Problem Formulation | Workspace, configuration space, $`\mathcal{C}_{free}`$, $`\mathcal{C}_{obs}`$, and the path $`\tau`$. Obstacle inflation makes the robot a point. |
| 4.2 Grid-based Motion Planning | A grid of free cells is a graph. Planning becomes a shortest-path search. |
| 4.2.1 Label Correcting Algorithms | One algorithm structure. The selection rule gives DFS, BFS, Dijkstra, A\*. D\* repairs a plan. |
| 4.3 Combinatorial Motion Planning | An exact roadmap of $`\mathcal{C}_{free}`$ gives a complete planner for low dimensions. |
| 4.3.1 Cell Decomposition | Vertical decomposition of a 2D polygonal space into trapezoids and a roadmap. |
| 4.3.2 Other Roadmaps | Maximum clearance (generalized Voronoi diagram) and shortest path roadmaps. |
| 4.4 Sampling-based Motion Planning | Random samples plus a black-box collision check replace the explicit $`\mathcal{C}_{free}`$. |
| 4.4.1 PRM | Multi-query planner: build a roadmap one time, then answer many queries. |
| 4.4.2 RRT | Single-query planner: grow a tree from the start. The Voronoi bias drives exploration. |
| 4.4.3 Theoretical Guarantees | Probabilistic completeness and asymptotic optimality. The PRM\* radius rule. |
| 4.4.4 FMT\* | Asymptotic optimality with one collision check for each candidate node. |
| 4.4.5 Kinodynamic Planning | Planning in state space with the dynamics as a constraint. |
| 4.4.6 De-randomization | Deterministic low-dispersion samples keep the guarantees. |
| 4.5 Potential Field Methods | A reactive local planner: follow the negative gradient of an artificial potential. |

## Key Results

### Free space and the planning problem

These two sets split the configuration space $`\mathcal{C}`$ into free and colliding configurations.
A configuration $`q`$ is free when the robot body $`R(q)`$ overlaps no obstacle.

```math
\mathcal{C}_{free} = \{ \textcolor{#3078db}{q} \in \mathcal{C} \mid \textcolor{#7d6cc4}{R(q)} \cap \textcolor{#7d6cc4}{\mathcal{O}} = \emptyset \}, \qquad \mathcal{C}_{obs} = \{ q \in \mathcal{C} \mid R(q) \cap \mathcal{O} \neq \emptyset \}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{q} &\quad \textcolor{#3078db}{\textbf{configuration}\text{: the robot as one point of }\mathcal{C}}
\\ \textcolor{#7d6cc4}{R(q)} &\quad \textcolor{#7d6cc4}{\textbf{robot body}\text{: workspace points that the robot occupies}}
\\ \textcolor{#7d6cc4}{\mathcal{O}} &\quad \textcolor{#7d6cc4}{\textbf{obstacle region}\text{: the obstacles in the workspace}}
\end{aligned}
```

The planning problem asks for a continuous path that stays in the free space.
Each planner of this chapter solves this problem or a discrete version of it.

```math
\textcolor{#3078db}{\tau} : [0, 1] \rightarrow \textcolor{#7d6cc4}{\mathcal{C}_{free}}, \qquad \tau(0) = \textcolor{#168874}{q_{S}}, \qquad \tau(1) = \textcolor{#168874}{q_{G}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\tau} &\quad \textcolor{#3078db}{\textbf{path}\text{: a continuous curve of configurations}}
\\ \textcolor{#7d6cc4}{\mathcal{C}_{free}} &\quad \textcolor{#7d6cc4}{\textbf{free space}\text{: the path must stay inside this set}}
\\ \textcolor{#168874}{q_{S}} &\quad \textcolor{#168874}{\textbf{start configuration}\text{: where the path begins}}
\\ \textcolor{#168874}{q_{G}} &\quad \textcolor{#168874}{\textbf{goal configuration}\text{: where the path ends}}
\end{aligned}
```

Symbols: $`\mathcal{W}`$ workspace, $`\mathcal{O} \subset \mathcal{W}`$ obstacle region, $`R(q)`$ workspace points that the robot occupies at configuration $`q`$.
$`q_S`$ and $`q_G`$ are the start and goal configurations.
Use: state each planning problem in this form first. For a circular robot, inflate the obstacles by the robot radius.
Topology matters. The L-shaped robot has $`\mathcal{C} = \mathbb{R}^{2} \times \mathcal{S}^{1}`$. Periodic $`\theta`$ opens a second rotation direction.

### Grid-based planning as graph search

Graph $`\mathcal{G} = (\mathcal{V}, \mathcal{E})`$: each free cell is a vertex. An edge joins two adjacent free cells.
Connectivity options: 4-connected, 8-connected, $`k`$-connected or hexagonal. A richer neighborhood raises the branching factor.

Label-correcting algorithm, with $`C(q)`$ the cost of arrival and $`c(q, q')`$ the edge cost:

1. Set $`C(q_S) = 0`$ and $`C(q) = \infty`$ for all other vertices.
2. Set the frontier $`Q = \{q_S\}`$.
3. Extract a vertex $`q`$ from $`Q`$ with the selection rule.
4. For each neighbor $`q'`$ of $`q`$, test the relaxation condition below.
5. If the condition holds, set $`C(q') \leftarrow C(q) + c(q, q')`$ and $`\mathrm{parent}(q') \leftarrow q`$.
6. Add $`q'`$ to $`Q`$ if it is not the goal and not in $`Q`$.
7. Repeat steps 3 to 6 until $`Q`$ is empty.
8. Follow the parents back from $`q_G`$ to get the path. $`C(q_G) = \infty`$ means no path.

The relaxation condition holds when the route through $`q`$ costs less than the current label of $`q'`$.
A label changes only when this condition holds, so each label can only decrease.

```math
\textcolor{#3078db}{C(q)} + \textcolor{#168874}{c(q, q')} < \textcolor{#3078db}{C(q')}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{C(q)} &\quad \textcolor{#3078db}{\textbf{cost of arrival}\text{: best known cost from }q_S\text{ to }q}
\\ \textcolor{#168874}{c(q, q')} &\quad \textcolor{#168874}{\textbf{edge cost}\text{: cost of the step from }q\text{ to }q'}
\\ \textcolor{#3078db}{C(q')} &\quad \textcolor{#3078db}{\textbf{current label}\text{: best known cost from }q_S\text{ to }q'}
\end{aligned}
```

| Selection rule | Frontier | Property stated in the chapter |
|---|---|---|
| DFS | Stack (last-in, first-out) | Low memory. It can stay in deep, unproductive branches. |
| BFS | Queue (first-in, first-out) | It expands layer by layer. It needs more memory than DFS. |
| Dijkstra | Priority queue on $`C(q)`$ | An extracted vertex has its final, optimal label. Each vertex expands at most one time. |
| A\* | Priority queue on $`f(q)`$ | Optimal if $`h`$ is admissible. It expands fewer vertices than Dijkstra. |

Dijkstra's rule selects the frontier vertex with the lowest cost of arrival.

```math
\textcolor{#7d6cc4}{\mathsf{Select}(Q)} = \arg\min_{q \in Q} \textcolor{#3078db}{C(q)} \quad \text{(Dijkstra)}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\mathsf{Select}(Q)} &\quad \textcolor{#7d6cc4}{\textbf{selection rule}\text{: picks the frontier vertex to expand next}}
\\ \textcolor{#3078db}{C(q)} &\quad \textcolor{#3078db}{\textbf{cost of arrival}\text{: best known cost from }q_S\text{ to }q}
\end{aligned}
```

The A\* key $`f(q)`$ adds a heuristic estimate of the cost-to-go to the cost of arrival.
This bias toward the goal often reduces the number of expanded vertices.
The second formula updates the key of each neighbor $`q'`$ in the relaxation step.

```math
f(q) = \textcolor{#3078db}{C(q)} + \textcolor{#7d6cc4}{h(q)}, \qquad f(q') \leftarrow \min\left( f(q'),\; C(q) + \textcolor{#168874}{c(q, q')} + h(q') \right) \quad \text{(A*)}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{C(q)} &\quad \textcolor{#3078db}{\textbf{cost of arrival}\text{: best known cost from }q_S\text{ to }q}
\\ \textcolor{#7d6cc4}{h(q)} &\quad \textcolor{#7d6cc4}{\textbf{heuristic}\text{: estimated cost from }q\text{ to the goal}}
\\ \textcolor{#168874}{c(q, q')} &\quad \textcolor{#168874}{\textbf{edge cost}\text{: cost of the step from }q\text{ to }q'}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/13_path_planning.py`](../../../interactive_math/robotics/13_path_planning.py).

Symbols: $`h(q)`$ heuristic estimate of the cost-to-go from $`q`$ to the goal. Admissible means $`h`$ never overestimates.
Examples of $`h`$: Euclidean or Manhattan distance to the goal.
Correctness theorem (Bertsekas): if a feasible path exists, the algorithm terminates in finite time with $`C(q_G) = C^{*}(q_G)`$.
Use: Dijkstra for a correct baseline. A\* when a goal heuristic exists. D\* when the map changes during execution.
D\* repairs cost labels and frontier priorities. It does not search again from zero.

### Combinatorial planning

A roadmap is a graph in $`\mathcal{C}_{free}`$. Each edge is a continuous collision-free path. It must satisfy two conditions:

| Condition | Meaning |
|---|---|
| Accessibility | From each $`q \in \mathcal{C}_{free}`$, a collision-free path to a roadmap vertex is simple to compute. |
| Connectivity-preserving | If a path from $`q_S`$ to $`q_G`$ exists in $`\mathcal{C}_{free}`$, a path exists in the roadmap also. |

A cell decomposition needs three properties: trivial connectivity in a cell, adjacency extraction, efficient query location.

Vertical cell decomposition (2D, polygonal obstacles):

1. Take each vertex $`p`$ of $`\mathcal{C}_{obs}`$.
2. Extend a ray up and a ray down from $`p`$ through $`\mathcal{C}_{free}`$ until an obstacle or the boundary stops it.
3. Collect the 2-cells (trapezoids, triangles) and the 1-cells (vertical segments).
4. Put one sample point in each cell, for example the centroid.
5. Connect the sample point of each 2-cell to the sample points of its boundary 1-cells.
6. Connect $`q_S`$ and $`q_G`$ to their cells.
7. Run a graph search.

Use: exact and complete planning for few degrees of freedom. A grid is only resolution complete.

### Probabilistic roadmap (PRM)

1. Construction: sample $`n`$ configurations from $`\mathcal{C}`$.
2. Discard each sample that fails $`\mathrm{CollisionFree}(q)`$.
3. For each pair with $`\lVert q_i - q_j \rVert \leq r`$, run $`\mathrm{LocalPlanner}(q_i, q_j)`$.
4. Add an edge if the local path is collision-free.
5. Query: connect $`q_S`$ and $`q_G`$ to the nearest roadmap nodes with the local planner.
6. Run Dijkstra or A\* on the roadmap.

Connection rules: fixed radius $`r`$, or $`k`$ nearest neighbors. Sampling: uniform, or biased toward narrow passages.
Use: many queries in one static, high-dimensional environment. Nearest-neighbor queries and collision checks dominate the cost.

### Rapidly-exploring random tree (RRT)

1. Sample a random configuration $`q_{rand}`$ from $`\mathcal{C}`$.
2. Find the nearest tree vertex $`q_{near}`$ under a distance metric $`d(\cdot, \cdot)`$.
3. Move from $`q_{near}`$ toward $`q_{rand}`$ to get $`q_{new}`$. The motion must be collision-free.
4. Add $`q_{new}`$ and the edge $`(q_{near}, q_{new})`$ to the tree.
5. Stop when a vertex is sufficiently close to $`q_G`$. Then follow the tree back to $`q_S`$.
6. Report failure after $`N`$ iterations without a connection.

Voronoi bias: the chance to expand a vertex is proportional to the volume of its Voronoi cell. Frontier vertices have large cells.
Use: one query, also in a changing environment. RRT finds feasible paths fast. The paths are often suboptimal.
The exercise version adds a goal sampling bias $`\alpha`$: with probability $`\alpha`$ the sample is $`q_G`$.

### Theoretical guarantees

| Property | Definition | Planners |
|---|---|---|
| Probabilistic completeness | If a feasible path exists, the failure probability goes to zero as $`n \rightarrow \infty`$. | PRM, RRT |
| Asymptotic optimality | The best path cost $`C_n`$ converges to $`C^{\star}`$ with probability one as $`n \rightarrow \infty`$. | PRM\*, RRT\*, FMT\* |

The connection radius sets how dense the roadmap is. A sparse roadmap can miss near-optimal paths. A dense roadmap costs too much compute.
PRM\* theorem (Karaman and Frazzoli, 2011). Asymptotic optimality holds if the connection radius satisfies:

```math
\textcolor{#7d6cc4}{r(n)} \geq \gamma \textcolor{#7d6cc4}{\left( \frac{\log n}{n} \right)^{1/d}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{r(n)} &\quad \textcolor{#7d6cc4}{\textbf{connection radius}\text{: the local planner tries each sample within it}}
\\ \textcolor{#7d6cc4}{\left( \tfrac{\log n}{n} \right)^{1/d}} &\quad \textcolor{#7d6cc4}{\textbf{shrink factor}\text{: falls toward zero as }n\text{ grows}}
\end{aligned}
```

Symbols: $`n`$ number of samples, $`d`$ dimension of $`\mathcal{C}`$, $`\gamma`$ a constant that depends only on $`d`$ and $`\mathcal{C}_{free}`$.
Use: set the radius of a roadmap as a function of $`n`$. RRT\* reaches the same property with a rewiring step.
Both properties are asymptotic. They give no finite-sample guarantee.

### Fast Marching Tree (FMT\*)

Sets: $`V_{open}`$ (tree nodes that can expand), $`V_{unvisited}`$, $`V_{closed}`$. Start: $`V_{open} = \{q_S\}`$.

1. Take the lowest-cost node $`q'`$ from $`V_{open}`$.
2. For each unvisited sample $`q`$ within radius $`r_n`$ of $`q'`$, find the best parent with the formula below.
3. Collision-check only the edge $`(q_p^{*}, q)`$.
4. If the edge is free, add $`q`$ to the tree and move it to $`V_{open}`$.
5. Move $`q'`$ to $`V_{closed}`$.
6. Repeat until a goal node enters the tree or $`V_{open}`$ is empty.

```math
\textcolor{#3078db}{q_{p}^{*}} = \arg\min_{q_{p} \in \mathcal{N}_{V_{open}}(q)} \left[ \textcolor{#3078db}{C(q_{p})} + \textcolor{#168874}{c(q_{p}, q)} \right]
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{q_{p}^{*}} &\quad \textcolor{#3078db}{\textbf{best parent}\text{: open neighbor with the cheapest route to }q}
\\ \textcolor{#3078db}{C(q_{p})} &\quad \textcolor{#3078db}{\textbf{cost of arrival}\text{: tree path cost from }q_S\text{ to }q_p}
\\ \textcolor{#168874}{c(q_{p}, q)} &\quad \textcolor{#168874}{\textbf{edge cost}\text{: local path cost from }q_p\text{ to }q}
\end{aligned}
```

Symbols: $`C(q_p)`$ cost-to-arrive, $`c(q_p, q)`$ local path cost, $`\mathcal{N}_{V_{open}}(q)`$ neighbors of $`q`$ in $`V_{open}`$.
Use: high dimensions where collision checks dominate. The ratio of FMT\* checks to PRM\* checks converges to zero.

### Kinodynamic planning

A kinodynamic planner searches in the state space, with the dynamics as a constraint.
Each planned motion must obey the equations of motion below.

```math
\dot{\boldsymbol{x}}(t) = \textcolor{#7d6cc4}{f}(\textcolor{#3078db}{\boldsymbol{x}(t)}, \textcolor{#3078db}{\boldsymbol{u}(t)}), \qquad \boldsymbol{x}(t) \in \textcolor{#7d6cc4}{\mathcal{X}}, \qquad \boldsymbol{u}(t) \in \textcolor{#7d6cc4}{\mathcal{U}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{f} &\quad \textcolor{#7d6cc4}{\textbf{dynamics}\text{: gives the rate of change of the state}}
\\ \textcolor{#3078db}{\boldsymbol{x}(t)} &\quad \textcolor{#3078db}{\textbf{full state}\text{: the configuration }q\text{ follows from it}}
\\ \textcolor{#3078db}{\boldsymbol{u}(t)} &\quad \textcolor{#3078db}{\textbf{control input}\text{: the command that steers the robot}}
\\ \textcolor{#7d6cc4}{\mathcal{X}} &\quad \textcolor{#7d6cc4}{\textbf{state space}\text{: all states of the robot}}
\\ \textcolor{#7d6cc4}{\mathcal{U}} &\quad \textcolor{#7d6cc4}{\textbf{control space}\text{: all allowed control inputs}}
\end{aligned}
```

Goal: drive the robot from $`\boldsymbol{x}_{init}`$ to a goal region $`\mathcal{X}_{goal}`$ with no collision and with these dynamics.
Kinodynamic RRT with forward propagation:

1. Sample a random state.
2. Find its nearest neighbor $`q_{near}`$ in the tree.
3. Sample a random control $`\boldsymbol{u} \in \mathcal{U}`$ and a propagation time $`t`$.
4. Simulate the system forward from $`q_{near}`$.
5. Add the trajectory segment to the tree if it is collision-free. Discard it if not.

Use: systems where dynamics restrict the paths, for example cars, quadrotors, systems with large momentum.
The plan is dynamically feasible by construction. The tracking controller then has less work.

### Deterministic sampling

Low-dispersion deterministic sequences keep asymptotic optimality and completeness for planners such as PRM\* and FMT\*.
Use: certification of safety-critical systems, offline computation, simpler nearest-neighbor search.

### Potential field method

The robot moves like a particle in an artificial potential field.
The goal attracts the robot, and the obstacles repel it.

```math
U(q) = \textcolor{#168874}{U_{att}(q)} + \textcolor{#7d6cc4}{U_{rep}(q)}, \qquad \textcolor{#3078db}{F(q)} = -\nabla U(q) = -\nabla U_{att}(q) - \nabla U_{rep}(q)
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{U_{att}(q)} &\quad \textcolor{#168874}{\textbf{attractive potential}\text{: pulls the robot toward the goal}}
\\ \textcolor{#7d6cc4}{U_{rep}(q)} &\quad \textcolor{#7d6cc4}{\textbf{repulsive potential}\text{: pushes the robot away from obstacles}}
\\ \textcolor{#3078db}{F(q)} &\quad \textcolor{#3078db}{\textbf{artificial force}\text{: points downhill on the total potential}}
\end{aligned}
```

The attractive potential is a bowl with its lowest point at the goal.
Its force acts like a spring that pulls the robot toward the goal.

```math
U_{att}(q) = \tfrac{1}{2} \textcolor{#c05192}{k_{att}}\, \rho^{2}(q, \textcolor{#168874}{q_{G}}), \qquad F_{att}(q) := -\nabla U_{att}(q) = -k_{att}\, \textcolor{#bd601c}{(q - q_{G})}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{k_{att}} &\quad \textcolor{#c05192}{\textbf{attraction gain}\text{: positive scaling factor of the pull}}
\\ \textcolor{#168874}{q_{G}} &\quad \textcolor{#168874}{\textbf{goal configuration}\text{: the lowest point of the bowl}}
\\ \textcolor{#bd601c}{(q - q_{G})} &\quad \textcolor{#bd601c}{\textbf{goal error}\text{: the pull grows linearly with it}}
\end{aligned}
```

The repulsive potential acts only within the distance of influence $`\rho_0`$.
It grows without bound as the robot nears an obstacle.

```math
U_{rep}(q) = \begin{cases} \tfrac{1}{2} \textcolor{#c05192}{k_{rep}} \left( \dfrac{1}{\textcolor{#7d6cc4}{\rho(q, \mathcal{C}_{obs})}} - \dfrac{1}{\textcolor{#7d6cc4}{\rho_{0}}} \right)^{2} & \text{if } \rho(q, \mathcal{C}_{obs}) \leq \rho_{0}, \\ 0 & \text{if } \rho(q, \mathcal{C}_{obs}) > \rho_{0}, \end{cases} \qquad \rho(q, \mathcal{C}_{obs}) = \min_{q' \in \mathcal{C}_{obs}} \rho(q, q')
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{k_{rep}} &\quad \textcolor{#c05192}{\textbf{repulsion gain}\text{: positive scaling factor of the push}}
\\ \textcolor{#7d6cc4}{\rho(q, \mathcal{C}_{obs})} &\quad \textcolor{#7d6cc4}{\textbf{obstacle distance}\text{: from }q\text{ to the nearest point of }\mathcal{C}_{obs}}
\\ \textcolor{#7d6cc4}{\rho_{0}} &\quad \textcolor{#7d6cc4}{\textbf{distance of influence}\text{: no push beyond this distance}}
\end{aligned}
```

For a convex $`\mathcal{C}_{obs}`$, the obstacle distance is differentiable in $`\mathcal{C}_{free}`$.
The repulsive force is then the negative gradient of the repulsive potential.

```math
F_{rep}(q) := -\nabla U_{rep}(q) = \begin{cases} \textcolor{#c05192}{k_{rep}} \left( \dfrac{1}{\rho(q, \mathcal{C}_{obs})} - \dfrac{1}{\rho_{0}} \right) \dfrac{1}{\rho^{2}(q, \mathcal{C}_{obs})} \textcolor{#7d6cc4}{\nabla \rho(q, \mathcal{C}_{obs})} & \text{if } \rho(q, \mathcal{C}_{obs}) \leq \rho_{0}, \\ 0 & \text{if } \rho(q, \mathcal{C}_{obs}) > \rho_{0}. \end{cases}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{k_{rep}} &\quad \textcolor{#c05192}{\textbf{repulsion gain}\text{: positive scaling factor of the push}}
\\ \textcolor{#7d6cc4}{\nabla \rho(q, \mathcal{C}_{obs})} &\quad \textcolor{#7d6cc4}{\textbf{push direction}\text{: unit vector away from the nearest obstacle}}
\end{aligned}
```

Symbols: $`k_{att}, k_{rep} \gt0`$ scaling factors, $`\rho`$ distance metric, $`\rho_0`$ distance of influence.
$`\nabla\rho(q, \mathcal{C}_{obs})`$ is a unit vector that points away from the nearest obstacle point.

1. Start at $`q_S`$.
2. Compute $`F(q)`$ at the current configuration.
3. Take a small step in the direction of $`F(q)`$.
4. Repeat steps 2 and 3 until the configuration reaches $`q_G`$.

Use: fast, reactive local obstacle avoidance, also with obstacles that the robot does not know in advance.
Fixes for local minima: a random perturbation, a navigation function, or the wavefront (brushfire) planner on a grid.

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| Basic formulation | Known, static, polygonal obstacles. Rigid robot. No dynamics. | The path ignores velocity limits and inertia. A later stage must repair it. |
| Grid-based planning | An explicit $`\mathcal{C}_{free}`$ and a suitable resolution. | A coarse grid misses narrow passages. The cell count grows exponentially with the degrees of freedom. |
| DFS | A short path is not necessary. | It stays in deep branches and returns a suboptimal path. |
| Dijkstra | Edge costs and a finite graph. | It expands cost contours in all directions. Many expanded vertices do not help. |
| A\* | The heuristic is admissible. | A heuristic that overestimates discards good nodes. The path is then suboptimal. |
| D\* | Map changes are local. | Not stated in the chapter. See Stentz (1995). |
| Combinatorial planning | Exact geometry of $`\mathcal{C}_{free}`$, low dimension. | The decomposition is too expensive in high-dimensional spaces. |
| PRM | Static environment, many queries. | Uniform samples rarely fall in narrow passages. Collision checks make construction slow. |
| RRT | One query. A metric $`d`$ fits the space. | The path is often suboptimal. No bound on the number of samples exists. |
| PRM\*, RRT\*, FMT\* | $`n \rightarrow \infty`$ and a correct radius rule. | A sparse graph misses near-optimal paths. A dense graph costs too much compute. |
| FMT\* | Lazy collision checks rarely lose a better edge. | For small $`n`$ it can discard a better edge. |
| Geometric planning for a dynamic robot | Smoothing makes the path feasible. | The optimizer or the controller must correct aggressively. |
| Kinodynamic RRT | Mild regularity of $`f`$. | Differential constraints shrink the feasible set. The problem is much harder. |
| Potential field | The potential has one minimum, at the goal. | Local minima in U-shaped obstacles and narrow corridors. The planner is not complete. |
| Navigation function | A simple environment. | The construction is expensive in general. |
| State-only collision check (Problem 1) | Obstacles align with the grid. | An edge can cross an obstacle. Check edges or inflate obstacles. |

## Use in Our Project

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Configuration space | The SO-101 has 5 arm joints and a gripper. `so101.xml` gives the joint ranges (`ctrlrange`). | Treat the joint-position observation as a point in $`\mathcal{C}`$. Policy actions move this point. |
| $`\mathrm{CollisionFree}(q)`$ | Not a named function in our code. MuJoCo detects contacts after `mj_forward`. | Judgment: write a 10-line collision check with `data.ncon` if you add a planner. |
| Grid-based planning, A\*, D\* | Not used directly. A 6-DoF grid is too large, as the chapter states. | Do `a_star.ipynb` for the graph-search basics. They return in value iteration (PoRA chapter 17). |
| Combinatorial planning | Not used directly. It fits 2D mobile robots. | Read only. |
| PRM, RRT, RRT\*, FMT\* | Not used in the RL pipeline. PPO in `SO101PickCube` learns the reach and pick motion without a planner. | Know them as the classical baseline for "move the arm around an obstacle". |
| Sampling-based planning for arms | `third_party/ros2srrc` (ROS 2, MoveIt 2). It does not run on the cluster. | Judgment: MoveIt 2 plans with sampling-based planners. This chapter explains what it does. |
| Obstacle avoidance by imitation | `imitation_learning`: the `ObstaclePolicy` in `hw3/model.py` and `so100_transfer_cube_obstacle_ee.xml`. The teleoperator plans the path. | Judgment: a joint-space RRT with IK goals could generate scripted demonstrations as a second data source. |
| Path, then trajectory, then tracking | `robot_control_mdps`: keypoints (Exercise 1), quintic splines and PID (Exercise 2). No obstacles. | Map it to the chapter: keypoints are the path, the spline is the smoothing step. |
| Path smoothing | Problem 1 fits a cubic spline to the A\* path. | Compare with `generate_quintic_spline_waypoints` in `robot_control_mdps/exercises/ex2.py`. |
| Potential field | `pick_cube/mdp.py`: `reward_reaching` and `reward_cube_to_target` pull. `reward_floor_contact` pushes. | Judgment: read a shaped reward as a potential. Expect local minima, as with potential fields. |
| Local minimum, U-shaped trap | `TinySDP` `ushape_demo` starts inside a U-shaped obstacle. | Run the demo after Section 4.5. It shows an optimizer that leaves the trap. |
| Kinodynamic planning | Not used directly. The SO-101 tasks are slow and position-controlled. | Read for mobile robots and drones. |
| Global plan as initialization | Trajectory optimizers such as `MPCGPU` need a reference. Its examples read reference trajectory files. | Judgment: a sampling-based planner is one way to produce such a reference. |

## Exercises

| Notebook or script | What it trains | Suggested order |
|---|---|---|
| `ch04/prm_star.ipynb` (example) | PRM\* in a 2D workspace with Dijkstra search. Vary the node count: path cost against run time. | 1 |
| `ch04/exercises/a_star.ipynb`, `a_star.py`, `utils.py` | Problem 1: `is_free`, `distance`, `get_neighbors`, `solve`. Then smooth the path with a cubic spline. | 2 |
| `ch04/exercises/rrt.ipynb`, `rrt.py`, `utils.py` | Problem 2: `RRT.solve`, `nearest_neighbor`, `steer_towards`, `shortcut_path`. Then compare with RRT\*. | 3 |

The `YOUR CODE` blocks of both exercises are in the `.py` files. The repository has no potential-field notebook.

Self-check questions:

1. When does A\* return an optimal path? Answer: when the heuristic $`h`$ is admissible, that is, it never overestimates the cost-to-go.
2. Why do RRT and PRM scale to high dimensions? Answer: they use samples and a collision check. They do not build $`\mathcal{C}_{free}`$ explicitly.
3. What is the difference between PRM and RRT? Answer: PRM is multi-query with a reusable roadmap. RRT is single-query with a tree from the start.
4. Why is a potential field planner not complete? Answer: gradient descent can stop in a local minimum where the forces cancel.
5. How does FMT\* save compute? Answer: it collision-checks only the best candidate edge for each node.

## Further Reading

- LaValle (2006), "Planning Algorithms": configuration spaces, combinatorial and sampling-based planning.
- Bertsekas (2000), "Dynamic Programming and Optimal Control": grid-based planning and shortest-path algorithms.
- Stentz (1995): the D\* algorithm.
- Karaman and Frazzoli (2011): asymptotic optimality, PRM\* and RRT\*.
- Janson et al. (2015): FMT\*. Janson et al. (2018): deterministic sampling.
- Schmerling and Pavone (2019), "Kinodynamic Planning", Encyclopedia of Robotics.
- Khatib (1986) and Latombe (1991): potential field methods.
- Hauser (2020): a modern survey of motion planning.
