# Sequential Decision Making and Dynamic Programming

Source: <https://porabook.com/book/decision-making/>. Part IV, Robot Decision Making, Chapter 17.
Notebook folder: `third_party/pora-exercises/ch17`.

## Core Idea

A finite state machine needs a hand-written rule for each situation.
This chapter states the decision problem as an optimization: minimize an additive cost over a horizon.
Dynamic programming (DP) solves it exactly. It splits the horizon into tail subproblems and solves them backward in time.
Keep one mental model: the cost-to-go $`J_t^*(\mathbf{x})`$. It is the best cost from state $`\mathbf{x}`$ at time $`t`$ to the end.
A local minimization over one control, plus the cost-to-go of the next state, gives the global optimum.
DP needs a perfect model and a small state space. RL and imitation learning remove these two needs.

## Chapter Map

```mermaid
flowchart TD
    A[17.1 Deterministic problem: dynamics, admissible controls, additive cost] --> B[17.1.1 Principle of optimality]
    B --> C[17.1.2 Cost-to-go and Bellman equation]
    C --> D[Algorithm 1: backward recursion, then forward pass]
    A --> E[17.2.1 Stochastic problem: disturbance, Markov property, expected cost]
    E --> F[Finite-horizon Markov decision process]
    B --> G[17.2.2 Principle of optimality in expectation]
    F --> G
    G --> H[Algorithm 2: stochastic Bellman recursion]
    D --> I[17.3 Limits: perfect model, full state, curse of dimensionality]
    H --> I
    I --> J[Chapter 18: reinforcement learning]
    I --> K[Chapter 19: imitation learning]
```

| Section | What it establishes |
|---|---|
| 17.1 Deterministic sequential decision making | Discrete-time dynamics, control constraints, additive cost, the closed-loop policy as the solution. |
| 17.1.1 Principle of optimality | Each tail of an optimal policy is optimal for its tail subproblem. |
| 17.1.2 DP algorithm | The cost-to-go, the Bellman equation, Algorithm 1, the grid navigation example. |
| 17.2.1 Stochastic problem formulation | Disturbance $`\mathbf{w}_t`$, Markov property, expected cost, the finite-horizon MDP. |
| 17.2.2 Stochastic DP | The principle of optimality in expectation, Algorithm 2, the inventory example. |
| 17.3 Limitations | Perfect model, observable state, exponential growth with state dimension. |
| 17.5 Exercises | Shortest path by hand, machine maintenance by hand, the Markovian drone notebook. |

## Key Results

Notation: $`\mathbf{x}_t \in \mathbb{R}^n`$ is the state, $`\mathbf{u}_t \in \mathbb{R}^m`$ the control, $`T`$ the horizon, $`g_t`$ the stage cost, $`g_T`$ the terminal cost.
This chapter minimizes a cost. Chapter 18 maximizes a reward. The control $`\mathbf{u}`$ is the action of Chapter 18.

### Deterministic case

1. **Dynamics and constraints.** The dynamics give the next state from the current state and control.
   DP uses them to predict where each control leads.

```math
\textcolor{#3078db}{\mathbf{x}_{t+1}} = \textcolor{#7d6cc4}{f_t}(\mathbf{x}_t, \mathbf{u}_t), \qquad \textcolor{#3078db}{\mathbf{u}_t} \in \textcolor{#7d6cc4}{\mathcal{U}(\mathbf{x}_t)}, \qquad t = 0, \dots, \textcolor{#7d6cc4}{T}-1
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\mathbf{x}_{t+1}} &\quad \textcolor{#3078db}{\textbf{next state}\text{: the state one step later}}
\\ \textcolor{#7d6cc4}{f_t} &\quad \textcolor{#7d6cc4}{\textbf{dynamics}\text{: maps state and control to the next state}}
\\ \textcolor{#3078db}{\mathbf{u}_t} &\quad \textcolor{#3078db}{\textbf{control}\text{: the decision at step }t}
\\ \textcolor{#7d6cc4}{\mathcal{U}(\mathbf{x}_t)} &\quad \textcolor{#7d6cc4}{\textbf{admissible controls}\text{: the choices allowed in state }\mathbf{x}_t}
\\ \textcolor{#7d6cc4}{T} &\quad \textcolor{#7d6cc4}{\textbf{horizon}\text{: the number of decision steps}}
\end{aligned}
```

   $`\mathcal{U}(\mathbf{x}_t)`$ is the set of admissible controls. It can be discrete, continuous or state-dependent.

2. **Additive cost.** The cost gives one number for a whole control sequence.
   A lower cost means a better sequence.

```math
J(\mathbf{x}_0, \mathbf{u}_0, \dots, \mathbf{u}_{T-1}) = \textcolor{#168874}{g_T(\mathbf{x}_T)} + \textcolor{#7d6cc4}{\sum_{t=0}^{T-1}} \textcolor{#168874}{g_t(\mathbf{x}_t, \mathbf{u}_t)}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{g_T(\mathbf{x}_T)} &\quad \textcolor{#168874}{\textbf{terminal cost}\text{: penalty on the final state}}
\\ \textcolor{#7d6cc4}{\sum_{t=0}^{T-1}} &\quad \textcolor{#7d6cc4}{\textbf{sum over the horizon}\text{: one term for each step}}
\\ \textcolor{#168874}{g_t(\mathbf{x}_t, \mathbf{u}_t)} &\quad \textcolor{#168874}{\textbf{stage cost}\text{: penalty on state and control at step }t}
\end{aligned}
```

   Additivity over time is the one structural assumption. The chapter assumes no smoothness, convexity or time invariance.

3. **Deterministic problem.** The problem asks for the control sequence with the lowest cost.
   Each step must follow the dynamics and the admissible controls.

```math
\textcolor{#3078db}{J^*(\mathbf{x}_0)} = \textcolor{#3078db}{\min_{\mathbf{u}_t,\, t=0,\dots,T-1}}\; g_T(\mathbf{x}_T) + \sum_{t=0}^{T-1} g_t(\mathbf{x}_t,\mathbf{u}_t) \quad \text{subject to} \quad \mathbf{x}_{t+1} = \textcolor{#7d6cc4}{f_t}(\mathbf{x}_t,\mathbf{u}_t),\; \mathbf{u}_t \in \textcolor{#7d6cc4}{\mathcal{U}(\mathbf{x}_t)}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{J^*(\mathbf{x}_0)} &\quad \textcolor{#3078db}{\textbf{optimal cost}\text{: the lowest total cost from }\mathbf{x}_0}
\\ \textcolor{#3078db}{\min_{\mathbf{u}_t,\, t=0,\dots,T-1}} &\quad \textcolor{#3078db}{\textbf{global minimization}\text{: over all }T\text{ controls at once}}
\\ \textcolor{#7d6cc4}{f_t} &\quad \textcolor{#7d6cc4}{\textbf{dynamics}\text{: each step must follow the model}}
\\ \textcolor{#7d6cc4}{\mathcal{U}(\mathbf{x}_t)} &\quad \textcolor{#7d6cc4}{\textbf{admissible controls}\text{: the choices allowed in state }\mathbf{x}_t}
\end{aligned}
```

   The solution is a closed-loop policy $`\pi = \{\pi_0, \dots, \pi_{T-1}\}`$ with $`\mathbf{u}_t^* = \pi_t^*(\mathbf{x}_t)`$.
   A closed-loop policy reacts to each state that the robot reaches.

```math
\textcolor{#3078db}{\pi} = \{\pi_0, \dots, \pi_{T-1}\}, \qquad \textcolor{#3078db}{\mathbf{u}_t^*} = \textcolor{#3078db}{\pi_t^*(\mathbf{x}_t)}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\pi} &\quad \textcolor{#3078db}{\textbf{policy}\text{: one rule for each step}}
\\ \textcolor{#3078db}{\mathbf{u}_t^*} &\quad \textcolor{#3078db}{\textbf{optimal control}\text{: the action at step }t}
\\ \textcolor{#3078db}{\pi_t^*(\mathbf{x}_t)} &\quad \textcolor{#3078db}{\textbf{closed-loop rule}\text{: computes the control from the current state}}
\end{aligned}
```

4. **Principle of optimality (deterministic).** Let $`\{\mathbf{u}_0^*, \dots, \mathbf{u}_{T-1}^*\}`$ be optimal with state trajectory $`\{\mathbf{x}_0^*, \dots, \mathbf{x}_T^*\}`$.
   Then for each $`t`$, the sequence $`\{\mathbf{u}_t^*, \dots, \mathbf{u}_{T-1}^*\}`$ is optimal for the subproblem that starts at $`\mathbf{x}_t^*`$. The subproblem minimizes the tail cost

```math
J_{\text{tail}}(\textcolor{#3078db}{\mathbf{x}_t}, \textcolor{#3078db}{\mathbf{u}_t, \dots, \mathbf{u}_{T-1}}) = g_T(\mathbf{x}_T) + \textcolor{#7d6cc4}{\sum_{i=t}^{T-1}} g_i(\mathbf{x}_i, \mathbf{u}_i).
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\mathbf{x}_t} &\quad \textcolor{#3078db}{\textbf{start state}\text{: the state reached at step }t}
\\ \textcolor{#3078db}{\mathbf{u}_t, \dots, \mathbf{u}_{T-1}} &\quad \textcolor{#3078db}{\textbf{tail controls}\text{: only the decisions from step }t\text{ on}}
\\ \textcolor{#7d6cc4}{\sum_{i=t}^{T-1}} &\quad \textcolor{#7d6cc4}{\textbf{tail sum}\text{: only the remaining steps count}}
\end{aligned}
```

   Proof idea: a better tail would give a better full solution. That contradicts optimality.

5. **Bellman equation (deterministic).** The cost-to-go is the lowest sum of stage cost and next cost-to-go over the admissible controls.
   With $`J_T^*(\mathbf{x}_T) = g_T(\mathbf{x}_T)`$:

```math
\textcolor{#3078db}{J_t^*(\mathbf{x}_t)} = \textcolor{#3078db}{\min_{\mathbf{u}_t \in \mathcal{U}(\mathbf{x}_t)}} \big[\textcolor{#168874}{g_t(\mathbf{x}_t,\mathbf{u}_t)} + \textcolor{#3078db}{J_{t+1}^*}(\textcolor{#7d6cc4}{f_t}(\mathbf{x}_t,\mathbf{u}_t))\big], \qquad t = 0, \dots, T-1
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{J_t^*(\mathbf{x}_t)} &\quad \textcolor{#3078db}{\textbf{cost-to-go}\text{: best cost from }\mathbf{x}_t\text{ to the end}}
\\ \textcolor{#3078db}{\min_{\mathbf{u}_t \in \mathcal{U}(\mathbf{x}_t)}} &\quad \textcolor{#3078db}{\textbf{local minimization}\text{: over the control at step }t\text{ only}}
\\ \textcolor{#168874}{g_t(\mathbf{x}_t,\mathbf{u}_t)} &\quad \textcolor{#168874}{\textbf{stage cost}\text{: penalty on state and control at step }t}
\\ \textcolor{#3078db}{J_{t+1}^*} &\quad \textcolor{#3078db}{\textbf{next cost-to-go}\text{: already known from the backward pass}}
\\ \textcolor{#7d6cc4}{f_t} &\quad \textcolor{#7d6cc4}{\textbf{dynamics}\text{: gives the state that the control reaches}}
\end{aligned}
```

   It replaces one global optimization with a local minimization and a shorter problem.

6. **Dynamic programming (Algorithm 1).**
   1. Set $`J_T^*(\mathbf{x}_T) = g_T(\mathbf{x}_T)`$ for all $`\mathbf{x}_T \in \mathcal{X}`$.
   2. For $`t = T-1`$ down to $`0`$, compute $`J_t^*(\mathbf{x}_t)`$ with the Bellman equation for all $`\mathbf{x}_t \in \mathcal{X}`$.
   3. Return $`J_0^*(\cdot), \dots, J_T^*(\cdot)`$.

   Forward pass, for $`t = 0, \dots, T-1`$:
   1. Compute $`\mathbf{u}_t^* = \arg\min_{\mathbf{u}_t \in \mathcal{U}(\mathbf{x}_t^*)} \big[g_t(\mathbf{x}_t^*,\mathbf{u}_t) + J_{t+1}^*(f_t(\mathbf{x}_t^*,\mathbf{u}_t))\big]`$.
   2. Propagate $`\mathbf{x}_{t+1}^* = f_t(\mathbf{x}_t^*, \mathbf{u}_t^*)`$.

   The backward pass gives the optimal cost for all states, not only for the start state.
   Use it for finite-horizon problems with a small discrete state space.

7. **Grid navigation example.** DP finds the path $`a \to d \to e \to f \to g \to h`$ with cost 18.
   A 3-step horizon gives only $`a \to d \to e \to h`$ with cost 19. A longer horizon finds the cheaper path.

### Stochastic case

8. **Stochastic dynamics.** A random disturbance now enters the model.
   The same control can lead to different next states.

```math
\textcolor{#3078db}{\mathbf{x}_{t+1}} = \textcolor{#7d6cc4}{f_t}(\mathbf{x}_t, \mathbf{u}_t, \textcolor{#bd601c}{\mathbf{w}_t}), \qquad \mathbf{w}_t \sim \textcolor{#bd601c}{p_t(\mathbf{w}_t \mid \mathbf{x}_t, \mathbf{u}_t)}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\mathbf{x}_{t+1}} &\quad \textcolor{#3078db}{\textbf{next state}\text{: random, because }\mathbf{w}_t\text{ is random}}
\\ \textcolor{#7d6cc4}{f_t} &\quad \textcolor{#7d6cc4}{\textbf{dynamics}\text{: now with the disturbance as an input}}
\\ \textcolor{#bd601c}{\mathbf{w}_t} &\quad \textcolor{#bd601c}{\textbf{disturbance}\text{: a random effect, such as slip or demand}}
\\ \textcolor{#bd601c}{p_t(\mathbf{w}_t \mid \mathbf{x}_t, \mathbf{u}_t)} &\quad \textcolor{#bd601c}{\textbf{disturbance distribution}\text{: known; depends only on }\mathbf{x}_t\text{ and }\mathbf{u}_t}
\end{aligned}
```

   $`\mathbf{w}_t`$ is a disturbance with a known distribution. The stage cost can depend on it: $`g_t : \mathcal{X} \times \mathcal{U} \times \mathcal{W} \to \mathbb{R}`$.

9. **Markov property.** The next state depends only on the current state and control, not on the history.
   The state $`\mathbf{x}_t`$ is a sufficient summary of the past for future decisions.

10. **Expected cost of a policy.** One run of a policy gives a random total cost.
    The expected cost averages it over the disturbances.

```math
\textcolor{#3078db}{J_\pi(\mathbf{x}_0)} = \textcolor{#bd601c}{\mathbb{E}_{\mathbf{w}}}\Big[g_T(\mathbf{x}_T) + \sum_{t=0}^{T-1} g_t(\mathbf{x}_t, \textcolor{#3078db}{\pi_t(\mathbf{x}_t)}, \textcolor{#bd601c}{\mathbf{w}_t})\Big]
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{J_\pi(\mathbf{x}_0)} &\quad \textcolor{#3078db}{\textbf{expected cost}\text{: average total cost of policy }\pi\text{ from }\mathbf{x}_0}
\\ \textcolor{#bd601c}{\mathbb{E}_{\mathbf{w}}} &\quad \textcolor{#bd601c}{\textbf{expectation}\text{: average over all disturbance sequences}}
\\ \textcolor{#3078db}{\pi_t(\mathbf{x}_t)} &\quad \textcolor{#3078db}{\textbf{policy}\text{: the control comes from the current state}}
\\ \textcolor{#bd601c}{\mathbf{w}_t} &\quad \textcolor{#bd601c}{\textbf{disturbance}\text{: the random effect at step }t}
\end{aligned}
```

   This is a risk-neutral objective. It compares policies on average performance.

11. **Finite-horizon Markov decision process.** Find $`\pi^* = \{\pi_0^*, \dots, \pi_{T-1}^*\}`$ that solves

```math
\textcolor{#3078db}{J^*(\mathbf{x}_0)} = \textcolor{#3078db}{\min_\pi}\; \textcolor{#bd601c}{\mathbb{E}_{\mathbf{w}}}\Big[g_T(\mathbf{x}_T) + \sum_{t=0}^{T-1} g_t(\mathbf{x}_t, \pi_t(\mathbf{x}_t), \mathbf{w}_t)\Big]
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{J^*(\mathbf{x}_0)} &\quad \textcolor{#3078db}{\textbf{optimal expected cost}\text{: the lowest average cost from }\mathbf{x}_0}
\\ \textcolor{#3078db}{\min_\pi} &\quad \textcolor{#3078db}{\textbf{min over policies}\text{: the unknown is one feedback rule per step}}
\\ \textcolor{#bd601c}{\mathbb{E}_{\mathbf{w}}} &\quad \textcolor{#bd601c}{\textbf{expectation}\text{: average over all disturbance sequences}}
\end{aligned}
```

   The constraints are the stochastic dynamics and $`\mathbf{u}_t = \pi_t(\mathbf{x}_t) \in \mathcal{U}(\mathbf{x}_t)`$.
   The optimization variable is a policy. An open-loop control sequence cannot react to the disturbance.

12. **Principle of optimality (stochastic).** Let $`\pi^*`$ be optimal. For each $`t`$ and each reachable $`\mathbf{x}_t`$, the tail policy $`\{\pi_t^*, \dots, \pi_{T-1}^*\}`$ is optimal for the tail subproblem.
    The tail subproblem minimizes the expected cost from $`\mathbf{x}_t`$. The Markov property makes this decomposition valid.

13. **Stochastic Bellman equation.** It adds an average over the disturbance to the deterministic Bellman equation.
    DP evaluates it backward in time, for each state.

```math
\textcolor{#3078db}{J_t^*(\mathbf{x}_t)} = \min_{\mathbf{u}_t \in \mathcal{U}(\mathbf{x}_t)} \textcolor{#bd601c}{\mathbb{E}_{\mathbf{w}}}\big[\textcolor{#168874}{g_t(\mathbf{x}_t,\mathbf{u}_t,\mathbf{w}_t)} + \textcolor{#3078db}{J_{t+1}^*}(\textcolor{#7d6cc4}{f_t}(\mathbf{x}_t,\mathbf{u}_t,\mathbf{w}_t))\big], \qquad t = 0, \dots, T-1
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{J_t^*(\mathbf{x}_t)} &\quad \textcolor{#3078db}{\textbf{cost-to-go}\text{: best expected cost from }\mathbf{x}_t\text{ to the end}}
\\ \textcolor{#bd601c}{\mathbb{E}_{\mathbf{w}}} &\quad \textcolor{#bd601c}{\textbf{expectation}\text{: average over the disturbance }\mathbf{w}_t}
\\ \textcolor{#168874}{g_t(\mathbf{x}_t,\mathbf{u}_t,\mathbf{w}_t)} &\quad \textcolor{#168874}{\textbf{stage cost}\text{: can depend on the disturbance}}
\\ \textcolor{#3078db}{J_{t+1}^*} &\quad \textcolor{#3078db}{\textbf{next cost-to-go}\text{: already known from the backward pass}}
\\ \textcolor{#7d6cc4}{f_t} &\quad \textcolor{#7d6cc4}{\textbf{dynamics}\text{: the next state depends on }\mathbf{w}_t}
\end{aligned}
```

   Drag the numbers in [`interactive_math/rl/01_mdp_bellman.py`](../../../interactive_math/rl/01_mdp_bellman.py).

14. **Dynamic programming, stochastic case (Algorithm 2).**
    1. Set $`J_T^*(\mathbf{x}) = g_T(\mathbf{x})`$ for all $`\mathbf{x} \in \mathcal{X}`$.
    2. For $`t = T-1`$ down to $`0`$, compute $`J_t^*(\mathbf{x})`$ with the stochastic Bellman equation for all $`\mathbf{x} \in \mathcal{X}`$.
    3. Return $`J_0^*(\cdot), \dots, J_T^*(\cdot)`$.

15. **Optimal policy.** It turns the cost-to-go functions into a feedback controller for the robot.
    It picks the control with the lowest expected sum of stage cost and next cost-to-go.

```math
\textcolor{#3078db}{\pi_t^*(\mathbf{x}_t)} = \textcolor{#3078db}{\arg\min_{\mathbf{u}_t \in \mathcal{U}(\mathbf{x}_t)}} \textcolor{#bd601c}{\mathbb{E}_{\mathbf{w}}}\big[g_t(\mathbf{x}_t,\mathbf{u}_t,\mathbf{w}_t) + \textcolor{#3078db}{J_{t+1}^*}(f_t(\mathbf{x}_t,\mathbf{u}_t,\mathbf{w}_t))\big]
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\pi_t^*(\mathbf{x}_t)} &\quad \textcolor{#3078db}{\textbf{optimal policy}\text{: the best control in state }\mathbf{x}_t}
\\ \textcolor{#3078db}{\arg\min_{\mathbf{u}_t \in \mathcal{U}(\mathbf{x}_t)}} &\quad \textcolor{#3078db}{\textbf{arg min}\text{: returns the best control, not its cost}}
\\ \textcolor{#bd601c}{\mathbb{E}_{\mathbf{w}}} &\quad \textcolor{#bd601c}{\textbf{expectation}\text{: average over the disturbance }\mathbf{w}_t}
\\ \textcolor{#3078db}{J_{t+1}^*} &\quad \textcolor{#3078db}{\textbf{next cost-to-go}\text{: already known from the backward pass}}
\end{aligned}
```

   Drag the numbers in [`interactive_math/rl/02_value_iteration.py`](../../../interactive_math/rl/02_value_iteration.py).

16. **Inventory control example.** Stock $`x_{t+1} = \max\{0, x_t + u_t - w_t\}`$, capacity $`x_t + u_t \leq 2`$, horizon $`T = 3`$.
    Demand: $`p(w_t = 0) = 0.1`$, $`p(w_t = 1) = 0.7`$, $`p(w_t = 2) = 0.2`$. Stage cost: $`u_t + (x_t + u_t - w_t)^2`$.
    Result: $`J_0^*(0) = 3.7`$, $`J_0^*(1) = 2.7`$, $`J_0^*(2) = 2.818`$.
    The optimal policy is time-invariant: order one unit when the stock is empty, order nothing in other states.

17. **Curse of dimensionality.** With $`n`$ state variables and $`M`$ values each, each stage needs $`M^n`$ Bellman evaluations.

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| Both DP algorithms | The cost is additive over time. | A task that scores the full trajectory at once has no stage cost. |
| Both DP algorithms | Perfect knowledge of dynamics and cost. | Friction, contact and nonlinear effects are hard to model accurately. |
| Both DP algorithms | The full state is known and directly observable. | Real sensors give partial, noisy observations. |
| Both DP algorithms | The state space is small enough to enumerate. | $`M^n`$ evaluations for each stage. Infeasible for many degrees of freedom. |
| Deterministic DP | Each control has one certain outcome. | Sensor noise and imperfect actuation make the real outcome uncertain. |
| Stochastic DP | The disturbance distribution $`p_t(\mathbf{w}_t \mid \mathbf{x}_t,\mathbf{u}_t)`$ is known. | An unknown distribution needs learning from interaction (Chapter 18). |
| Stochastic DP | Markov property. | If the state omits history that matters, the tail decomposition is not valid. |
| Stochastic DP | Risk-neutral objective. | The policy is optimal on average. It gives no worst-case guarantee. |
| Discretized DP | A grid over a continuous state space. | The cost grows rapidly with the state dimension. |

## Use in Our Project

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Cost-to-go $`J_t^*`$ | The value function. The critic of PPO in `reinforcement_learning/exercises/ex3_ppo.py` and in `rsl_rl` estimates its negative. | Translate one equation by hand: set $`R = -g`$ and add $`\gamma`$. Compare with Chapter 18. |
| Bellman equation | The TD error `delta = r + gamma * V(s') - V(s)` in `reinforcement_learning/rl/buffers.py` and `rsl_rl/algorithms/ppo.py`. | Find the line in both files. It is a sampled Bellman residual. |
| Backward recursion | `PolicyIteration` and `ValueIteration` in `reinforcement_learning/exercises/ex1_mdp.py` (Cliff Walking). | Do `ch17/exercises/markovian_drone.ipynb` first. Then fill the TODO blocks in `ex1_mdp.py`. |
| Disturbance $`\mathbf{w}_t`$ | `slip_chance` in `reinforcement_learning/envs/grid_world.py`. Domain randomization in `SO101PickCubeVision`. | Run `scripts/run_value_iteration.py --slip_chance` with 0.0, 0.01 and 0.2. Compare the policies. |
| Risk-neutral expected cost | PPO maximizes the mean return over 8192 randomized worlds. | Judgment: the policy is good on average. Check the worst seeds and worst episodes separately. |
| Markov property | The `policy` observation group of `SO101PickCube`. Control delay and sensor bias in `SO101PickCubeVision`. | Judgment: delay makes one observation non-Markov. List what the actor cannot see. |
| Full state is observable | The `critic` observation group has no noise. In the vision task the actor gets no cube state, only the camera. | Compare the `policy` group and the `critic` group in `tasks/manipulation/pick_cube/task.py`. |
| Admissible controls $`\mathcal{U}(\mathbf{x}_t)`$ | Joint ranges of the arm. `clip_actions` in `RslRlBaseRunnerCfg`. `reward_joint_pos_limits` in `pick_cube/mdp.py`. | Check how the action maps to joint targets before you deploy. |
| Finite horizon $`T`$, terminal cost $`g_T`$ | The episode time-out. `RslRlVecEnvWrappercfg.is_finite_horizon = False`. | Keep the default. Then `rsl_rl` bootstraps at a time-out and treats the task as infinite-horizon. |
| Closed-loop policy | Each trained policy is a feedback map from observation to action. | Judgment: an ACT action chunk is a short open-loop segment. Keep the chunk short on the real arm. |
| Curse of dimensionality | 6 joint positions and 6 velocities give $`n = 12`$. With $`M = 10`$ this is $`10^{12}`$ states, without the cube. | Use this number to explain why we use function approximation. |
| Exact DP on the SO-101 task | Not used directly. | Useful for small discrete planning problems and as the theory behind each critic. |

## Exercises

| Notebook or script in `third_party/pora-exercises` | What it trains | Suggested order |
|---|---|---|
| Problem 1 (by hand, no file) | Shortest path on a grid with DP. Count DP evaluations against exhaustive search. | 1 |
| Problem 2 (by hand, no file) | Machine maintenance: a 4-week stochastic DP with repair and replace decisions. | 2 |
| `ch17/exercises/markovian_drone.ipynb` | Stochastic DP on a 20 by 20 grid with a storm. Functions `compute_candidate_cost_to_go`, `dynamic_programming`, `optimal_policy_sequence`. | 3 |

After step 3, do `ch18/policy_iteration.ipynb`, then `reinforcement_learning/exercises/ex1_mdp.py`.

Self-check questions:

1. What does the principle of optimality state?
   Each tail segment of an optimal policy is optimal for its tail subproblem.
2. Which structural property of the cost makes DP possible?
   The cost is additive over time.
3. Why is the stochastic solution a policy and not a control sequence?
   State transitions are random. A single optimal trajectory does not exist.
4. Why does the 3-step horizon give cost 19 and the full horizon cost 18 in the grid example?
   The cheaper path through $`f`$ and $`g`$ needs five steps.
5. Which two limits of DP motivate Chapter 18?
   The need for a perfect model, and the curse of dimensionality.

## Further Reading

1. Bertsekas (2000), "Dynamic Programming and Optimal Control". Rigorous derivations for both cases.
2. Sutton and Barto (2018), "Reinforcement Learning: An Introduction". MDPs for AI and robotics.
3. Puterman (2014), "Markov Decision Processes: Discrete Stochastic Dynamic Programming". The in-depth mathematical treatment.
4. Kirk (2004), "Optimal Control Theory: An Introduction". Source of the shortest-path figures.
