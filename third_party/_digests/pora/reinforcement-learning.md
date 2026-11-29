# Reinforcement Learning

Source: <https://porabook.com/book/reinforcement-learning/>. Part IV, Robot Decision Making, Chapter 18.
Notebook folder: `third_party/pora-exercises/ch18`.

## Core Idea

Dynamic programming needs the transition model and a small state space.
Reinforcement learning (RL) removes both limits: the agent learns a policy from sampled transitions.
The chapter builds each algorithm from two operations: sampling and bootstrapping.
Sampling replaces the model with experience. Bootstrapping replaces the full return with a learned value estimate.
Keep one mental model: generalized policy iteration. Evaluate the policy, improve the policy, repeat.
The chapter stops at Q-learning, REINFORCE, A2C and Dyna-Q. It does not derive PPO, SAC, GAE or target networks.

## Chapter Map

```mermaid
flowchart TD
    A[18.1 MDP, objective, value functions, Bellman equations] --> B[18.2 Dynamic programming: policy evaluation, policy iteration, value iteration]
    B -->|needs model, small state space| C[18.3 Model-free paradigms]
    C --> C1[Monte Carlo: sampling, full return]
    C --> C2[TD learning: sampling and bootstrapping]
    C1 --> D[18.3.3 Monte Carlo control: generalized policy iteration]
    C2 --> D
    D --> E[18.4 Taxonomy: model-free or model-based, on-policy or off-policy]
    E --> F[18.5.1 Value-based: Q-learning, function approximation, fitted Q-learning]
    E --> G[18.5.2 Policy optimization: policy gradient, REINFORCE]
    F --> H[Actor-critic: A2C]
    G --> H
    E --> I[18.6 Model-based: planning with a learned model, Dyna-Q]
    F --> I
    H -.->|not in the chapter| J[PPO, SAC, GAE: papers and course code]
```

| Section | What it establishes |
|---|---|
| 18.1 The RL problem | Four differences to supervised learning. The MDP tuple, the objective, $`V^\pi`$, $`Q^\pi`$, the Bellman equations. |
| 18.2 Dynamic programming | Prediction and control. Policy evaluation, policy improvement theorem, policy iteration, value iteration. |
| 18.3 Model-free paradigms | Monte Carlo prediction, TD(0), the TD error, Monte Carlo control, the sampling and bootstrapping view. |
| 18.4 Taxonomy | Model-free against model-based. Value-based against policy optimization. On-policy against off-policy. |
| 18.5.1 Value-based methods | Q-learning, $`\epsilon`$-greedy exploration, value function approximation, fitted Q-learning. |
| 18.5.2 Policy optimization | The policy gradient, REINFORCE, reward-to-go, the critic, the advantage, A2C. |
| 18.5.3 Limits of model-free RL | Sample efficiency, single-task learning, sparse or delayed rewards. |
| 18.6 Model-based RL | Fit a dynamics model, plan with it, use model uncertainty, Dyna-Q. |
| 18.8 Exercises | Tabular Q-learning, deep Q-learning with experience replay, three REINFORCE variants, A2C. |

## Key Results

Notation: $`\mathbf{x}`$ is the state, $`\mathbf{u}`$ the action, $`r`$ the reward, $`\gamma`$ the discount factor, $`\alpha`$ a learning rate.

### Problem and value functions
1. **MDP.** $`\mathcal{M} = (\mathcal{X}, \mathcal{U}, p, R, \gamma)`$ with transition model $`p(\mathbf{x}_{t+1} \mid \mathbf{x}_t, \mathbf{u}_t)`$, reward $`R(\mathbf{x},\mathbf{u})`$ and $`\gamma \in (0,1]`$.
   Use it to state each task before you select an algorithm.

```math
\mathcal{M} = (\textcolor{#7d6cc4}{\mathcal{X}}, \textcolor{#7d6cc4}{\mathcal{U}}, \textcolor{#7d6cc4}{p}, \textcolor{#168874}{R}, \textcolor{#7d6cc4}{\gamma})
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\mathcal{X}} &\quad \textcolor{#7d6cc4}{\textbf{state space}\text{: all states }\mathbf{x}\text{ of the task}}
\\ \textcolor{#7d6cc4}{\mathcal{U}} &\quad \textcolor{#7d6cc4}{\textbf{action space}\text{: all actions }\mathbf{u}\text{ that the robot can apply}}
\\ \textcolor{#7d6cc4}{p} &\quad \textcolor{#7d6cc4}{\textbf{transition model}\text{: probability of the next state}}
\\ \textcolor{#168874}{R} &\quad \textcolor{#168874}{\textbf{reward function}\text{: what action }\mathbf{u}\text{ earns in state }\mathbf{x}}
\\ \textcolor{#7d6cc4}{\gamma} &\quad \textcolor{#7d6cc4}{\textbf{discount factor}\text{: sets how much later rewards count}}
\end{aligned}
```

2. **Trajectory distribution and objective.** The trajectory distribution gives the probability of one episode.
   The objective averages the discounted sum of rewards over these episodes.
   A policy $`\pi(\mathbf{u} \mid \mathbf{x})`$ induces

```math
p_\pi(\tau) = \textcolor{#7d6cc4}{p_0(\mathbf{x}_0)} \prod_{t=0}^{T-1} \textcolor{#3078db}{\pi(\mathbf{u}_t \mid \mathbf{x}_t)}\, \textcolor{#7d6cc4}{p(\mathbf{x}_{t+1} \mid \mathbf{x}_t, \mathbf{u}_t)}, \qquad V_T^\pi := \mathbb{E}_{\tau \sim p_\pi(\tau)}\Big[\sum_{t=0}^{T-1} \textcolor{#7d6cc4}{\gamma^t} \textcolor{#168874}{r_t}\Big].
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{p_0(\mathbf{x}_0)} &\quad \textcolor{#7d6cc4}{\textbf{initial-state distribution}\text{: probability of each start state}}
\\ \textcolor{#3078db}{\pi(\mathbf{u}_t \mid \mathbf{x}_t)} &\quad \textcolor{#3078db}{\textbf{policy}\text{: probability of action }\mathbf{u}_t\text{ in state }\mathbf{x}_t}
\\ \textcolor{#7d6cc4}{p(\mathbf{x}_{t+1} \mid \mathbf{x}_t, \mathbf{u}_t)} &\quad \textcolor{#7d6cc4}{\textbf{transition model}\text{: probability of the next state}}
\\ \textcolor{#7d6cc4}{\gamma^t} &\quad \textcolor{#7d6cc4}{\textbf{discount}\text{: later rewards count less if }\gamma < 1}
\\ \textcolor{#168874}{r_t} &\quad \textcolor{#168874}{\textbf{reward}\text{: what the robot earns at step }t}
\end{aligned}
```

   $`p_0`$ is the initial-state distribution. Each RL algorithm maximizes $`V_T^\pi`$.

3. **Value functions.** $`V^\pi(\mathbf{x})`$ is the expected discounted reward when the robot starts in $`\mathbf{x}`$ and follows $`\pi`$.

```math
V^\pi(\mathbf{x}) := \mathbb{E}_{\tau \sim p_\pi(\tau)}\Big[\sum_{k=0}^{\textcolor{#7d6cc4}{\infty}} \textcolor{#7d6cc4}{\gamma^k} \textcolor{#168874}{R(\mathbf{x}_{t+k}, \pi(\mathbf{x}_{t+k}))} \mid \textcolor{#3078db}{\mathbf{x}_t = \mathbf{x}}\Big]
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\infty} &\quad \textcolor{#7d6cc4}{\textbf{horizon}\text{: the sum has no last step}}
\\ \textcolor{#7d6cc4}{\gamma^k} &\quad \textcolor{#7d6cc4}{\textbf{discount}\text{: later rewards count less if }\gamma < 1}
\\ \textcolor{#168874}{R(\mathbf{x}_{t+k}, \pi(\mathbf{x}_{t+k}))} &\quad \textcolor{#168874}{\textbf{reward}\text{: what the robot earns at step }t+k}
\\ \textcolor{#3078db}{\mathbf{x}_t = \mathbf{x}} &\quad \textcolor{#3078db}{\textbf{start state}\text{: the sum starts in state }\mathbf{x}}
\end{aligned}
```

   $`Q^\pi(\mathbf{x},\mathbf{u})`$ has the same form with the added condition $`\pi(\mathbf{x}_t) = \mathbf{u}`$.
   $`V^\pi`$ scores a state. $`Q^\pi`$ scores a state-action pair and gives a policy without a model.

4. **Bellman equations.** A value splits into the reward of one step and the discounted value of the next state.

```math
V^\pi(\mathbf{x}) = \mathbb{E}_{\mathbf{u} \sim \textcolor{#3078db}{\pi(\cdot \mid \mathbf{x})}}\big[\textcolor{#168874}{R(\mathbf{x},\mathbf{u})} + \textcolor{#7d6cc4}{\gamma}\, \mathbb{E}_{\mathbf{x}' \sim \textcolor{#7d6cc4}{p(\cdot \mid \mathbf{x},\mathbf{u})}}[\textcolor{#3078db}{V^\pi(\mathbf{x}')}]\big]
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\pi(\cdot \mid \mathbf{x})} &\quad \textcolor{#3078db}{\textbf{policy}\text{: draws the action }\mathbf{u}\text{ in state }\mathbf{x}}
\\ \textcolor{#168874}{R(\mathbf{x},\mathbf{u})} &\quad \textcolor{#168874}{\textbf{reward}\text{: what action }\mathbf{u}\text{ earns now}}
\\ \textcolor{#7d6cc4}{\gamma} &\quad \textcolor{#7d6cc4}{\textbf{discount factor}\text{: weight of the next-state value}}
\\ \textcolor{#7d6cc4}{p(\cdot \mid \mathbf{x},\mathbf{u})} &\quad \textcolor{#7d6cc4}{\textbf{transition model}\text{: draws the next state }\mathbf{x}'}
\\ \textcolor{#3078db}{V^\pi(\mathbf{x}')} &\quad \textcolor{#3078db}{\textbf{next-state value}\text{: value of }\mathbf{x}'\text{ under }\pi}
\end{aligned}
```

   The Q-function obeys the same recursion. The policy picks the next action $`\mathbf{u}'`$.

```math
Q^\pi(\mathbf{x},\mathbf{u}) = \textcolor{#168874}{R(\mathbf{x},\mathbf{u})} + \textcolor{#7d6cc4}{\gamma}\, \mathbb{E}_{\mathbf{x}' \sim \textcolor{#7d6cc4}{p(\cdot \mid \mathbf{x},\mathbf{u})},\, \mathbf{u}' \sim \textcolor{#3078db}{\pi(\cdot \mid \mathbf{x}')}}[\textcolor{#3078db}{Q^\pi(\mathbf{x}',\mathbf{u}')}]
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{R(\mathbf{x},\mathbf{u})} &\quad \textcolor{#168874}{\textbf{reward}\text{: what action }\mathbf{u}\text{ earns now}}
\\ \textcolor{#7d6cc4}{\gamma} &\quad \textcolor{#7d6cc4}{\textbf{discount factor}\text{: weight of the next value}}
\\ \textcolor{#7d6cc4}{p(\cdot \mid \mathbf{x},\mathbf{u})} &\quad \textcolor{#7d6cc4}{\textbf{transition model}\text{: draws the next state }\mathbf{x}'}
\\ \textcolor{#3078db}{\pi(\cdot \mid \mathbf{x}')} &\quad \textcolor{#3078db}{\textbf{policy}\text{: draws the next action }\mathbf{u}'}
\\ \textcolor{#3078db}{Q^\pi(\mathbf{x}',\mathbf{u}')} &\quad \textcolor{#3078db}{\textbf{next Q-value}\text{: value of the next state-action pair}}
\end{aligned}
```

   $`V^\pi`$ and $`Q^\pi`$ are the unique solutions. Each critic loss in this chapter enforces one of these equations.

5. **Bellman optimality equations and greedy policy.** The optimal values use the best action in every state.

```math
V^*(\mathbf{x}) = \textcolor{#3078db}{\max_{\mathbf{u}}}\big[\textcolor{#168874}{R(\mathbf{x},\mathbf{u})} + \textcolor{#7d6cc4}{\gamma}\, \mathbb{E}_{\mathbf{x}'}[\textcolor{#3078db}{V^*(\mathbf{x}')}]\big], \qquad Q^*(\mathbf{x},\mathbf{u}) = R(\mathbf{x},\mathbf{u}) + \gamma\, \mathbb{E}_{\mathbf{x}'}\big[\textcolor{#3078db}{\max_{\mathbf{u}'} Q^*(\mathbf{x}',\mathbf{u}')}\big]
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\max_{\mathbf{u}}} &\quad \textcolor{#3078db}{\textbf{max over actions}\text{: keeps the value of the best action}}
\\ \textcolor{#168874}{R(\mathbf{x},\mathbf{u})} &\quad \textcolor{#168874}{\textbf{reward}\text{: what action }\mathbf{u}\text{ earns now}}
\\ \textcolor{#7d6cc4}{\gamma} &\quad \textcolor{#7d6cc4}{\textbf{discount factor}\text{: weight of the next-state value}}
\\ \textcolor{#3078db}{V^*(\mathbf{x}')} &\quad \textcolor{#3078db}{\textbf{optimal next-state value}\text{: value of }\mathbf{x}'\text{ under the best policy}}
\\ \textcolor{#3078db}{\max_{\mathbf{u}'} Q^*(\mathbf{x}',\mathbf{u}')} &\quad \textcolor{#3078db}{\textbf{best next Q-value}\text{: value of the best action in }\mathbf{x}'}
\end{aligned}
```

   Drag the numbers in [`interactive_math/rl/01_mdp_bellman.py`](../../../interactive_math/rl/01_mdp_bellman.py).

   The optimal policy picks the action with the highest optimal Q-value.

```math
\textcolor{#3078db}{\pi^*(\mathbf{x})} = \arg\max_{\mathbf{u}} \textcolor{#3078db}{Q^*(\mathbf{x},\mathbf{u})}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\pi^*(\mathbf{x})} &\quad \textcolor{#3078db}{\textbf{optimal policy}\text{: the action that it takes in }\mathbf{x}}
\\ \textcolor{#3078db}{Q^*(\mathbf{x},\mathbf{u})} &\quad \textcolor{#3078db}{\textbf{optimal Q-function}\text{: best expected return after action }\mathbf{u}\text{ in }\mathbf{x}}
\end{aligned}
```

   With $`V^*`$ the greedy policy needs a one-step lookahead through the model. With $`Q^*`$ it needs no model.

### Dynamic programming (model known)
6. **Policy evaluation.** It computes $`V^\pi`$ of a fixed policy with a known model.
   Use the Bellman equation as an update for all $`\mathbf{x} \in \mathcal{X}`$:

```math
V_{k+1}(\mathbf{x}) = \sum_{\mathbf{u} \in \mathcal{U}} \textcolor{#3078db}{\pi(\mathbf{u} \mid \mathbf{x})} \Big[\textcolor{#168874}{R(\mathbf{x},\mathbf{u})} + \textcolor{#7d6cc4}{\gamma} \sum_{\mathbf{x}' \in \mathcal{X}} \textcolor{#7d6cc4}{p(\mathbf{x}' \mid \mathbf{x},\mathbf{u})}\, \textcolor{#3078db}{V_k(\mathbf{x}')}\Big]
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\pi(\mathbf{u} \mid \mathbf{x})} &\quad \textcolor{#3078db}{\textbf{policy}\text{: probability of action }\mathbf{u}\text{ in state }\mathbf{x}}
\\ \textcolor{#168874}{R(\mathbf{x},\mathbf{u})} &\quad \textcolor{#168874}{\textbf{reward}\text{: what action }\mathbf{u}\text{ earns now}}
\\ \textcolor{#7d6cc4}{\gamma} &\quad \textcolor{#7d6cc4}{\textbf{discount factor}\text{: weight of the next-state value}}
\\ \textcolor{#7d6cc4}{p(\mathbf{x}' \mid \mathbf{x},\mathbf{u})} &\quad \textcolor{#7d6cc4}{\textbf{transition model}\text{: probability of the next state }\mathbf{x}'}
\\ \textcolor{#3078db}{V_k(\mathbf{x}')} &\quad \textcolor{#3078db}{\textbf{old estimate}\text{: value after iteration }k}
\end{aligned}
```

   $`V^\pi`$ is the fixed point. The sequence converges to $`V^\pi`$ under mild conditions.

7. **Policy improvement theorem.** If $`Q^\pi(\mathbf{x}, \pi'(\mathbf{x})) \geq V^\pi(\mathbf{x})`$ for all $`\mathbf{x}`$, then $`V^{\pi'}(\mathbf{x}) \geq V^\pi(\mathbf{x})`$.
   The greedy policy $`\pi'(\mathbf{x}) := \arg\max_{\mathbf{u}} Q^\pi(\mathbf{x},\mathbf{u})`$ satisfies the condition.
   Greedy improvement never makes a policy worse.
   If $`V^{\pi'} = V^\pi`$, the policy is optimal.

```math
\textcolor{#3078db}{Q^\pi(\mathbf{x}, \pi'(\mathbf{x}))} \geq \textcolor{#3078db}{V^\pi(\mathbf{x})} \;\; \forall \mathbf{x} \in \mathcal{X} \quad \Longrightarrow \quad \textcolor{#3078db}{V^{\pi'}(\mathbf{x})} \geq V^\pi(\mathbf{x}) \;\; \forall \mathbf{x} \in \mathcal{X}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{Q^\pi(\mathbf{x}, \pi'(\mathbf{x}))} &\quad \textcolor{#3078db}{\textbf{one-step switch}\text{: take }\pi'(\mathbf{x})\text{ once, then follow }\pi}
\\ \textcolor{#3078db}{V^\pi(\mathbf{x})} &\quad \textcolor{#3078db}{\textbf{old value}\text{: follow }\pi\text{ from }\mathbf{x}}
\\ \textcolor{#3078db}{V^{\pi'}(\mathbf{x})} &\quad \textcolor{#3078db}{\textbf{new value}\text{: follow }\pi'\text{ from }\mathbf{x}}
\end{aligned}
```

8. **Policy iteration (Algorithm 1).**
   1. Initialize $`\pi`$ and $`V_0`$.
   2. Run policy evaluation until $`\lVert V_{k+1} - V_k \rVert \lt\epsilon`$.
   3. Set $`\pi'(\mathbf{x})`$ to the greedy action for $`V^\pi`$ in each state.
   4. Stop if the policy did not change. If it changed, set $`\pi = \pi'`$ and go to step 2.

   Start each evaluation from the last value function. This makes convergence faster.

9. **Value iteration (Algorithm 2).** Each iteration applies the Bellman optimality equation as an update.

```math
V_{k+1}(\mathbf{x}) = \textcolor{#3078db}{\max_{\mathbf{u}}} \Big[\textcolor{#168874}{R(\mathbf{x},\mathbf{u})} + \textcolor{#7d6cc4}{\gamma} \sum_{\mathbf{x}' \in \mathcal{X}} \textcolor{#7d6cc4}{p(\mathbf{x}' \mid \mathbf{x},\mathbf{u})}\, \textcolor{#3078db}{V_k(\mathbf{x}')}\Big]
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\max_{\mathbf{u}}} &\quad \textcolor{#3078db}{\textbf{max over actions}\text{: keeps the value of the best action}}
\\ \textcolor{#168874}{R(\mathbf{x},\mathbf{u})} &\quad \textcolor{#168874}{\textbf{reward}\text{: what action }\mathbf{u}\text{ earns now}}
\\ \textcolor{#7d6cc4}{\gamma} &\quad \textcolor{#7d6cc4}{\textbf{discount factor}\text{: weight of the next-state value}}
\\ \textcolor{#7d6cc4}{p(\mathbf{x}' \mid \mathbf{x},\mathbf{u})} &\quad \textcolor{#7d6cc4}{\textbf{transition model}\text{: probability of the next state }\mathbf{x}'}
\\ \textcolor{#3078db}{V_k(\mathbf{x}')} &\quad \textcolor{#3078db}{\textbf{old estimate}\text{: value after iteration }k}
\end{aligned}
```

   Drag the numbers in [`interactive_math/rl/02_value_iteration.py`](../../../interactive_math/rl/02_value_iteration.py).

   Value iteration merges evaluation and improvement into one step. It converges to $`V^*`$ from any $`V_0`$.
   Use it when a full policy evaluation in each iteration costs too much.

### Model-free prediction and control
10. **Monte Carlo prediction (Algorithm 3).** For each step of each episode, from $`t = T-1`$ to $`0`$:
    1. Compute the return $`G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_k`$.
    2. Increment the visit count $`N(\mathbf{x}_t)`$.
    3. Update $`V(\mathbf{x}_t) \leftarrow V(\mathbf{x}_t) + \frac{1}{N(\mathbf{x}_t)}\big(G_t - V(\mathbf{x}_t)\big)`$.

    Step 3 keeps the running mean of all returns that follow a visit to $`\mathbf{x}_t`$.

```math
V(\mathbf{x}_t) \leftarrow V(\mathbf{x}_t) + \textcolor{#c05192}{\frac{1}{N(\mathbf{x}_t)}}\big(\textcolor{#168874}{G_t} - \textcolor{#3078db}{V(\mathbf{x}_t)}\big)
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\tfrac{1}{N(\mathbf{x}_t)}} &\quad \textcolor{#c05192}{\textbf{step size}\text{: shrinks as visits to }\mathbf{x}_t\text{ add up}}
\\ \textcolor{#168874}{G_t} &\quad \textcolor{#168874}{\textbf{return}\text{: discounted reward sum from step }t\text{ on}}
\\ \textcolor{#3078db}{V(\mathbf{x}_t)} &\quad \textcolor{#3078db}{\textbf{current estimate}\text{: the value that the update corrects}}
\end{aligned}
```

   The estimate is unbiased. It needs complete episodes.

11. **TD(0) (Algorithm 4).** It moves $`V(\mathbf{x}_t)`$ toward a target built from one reward and the next value estimate.

```math
V(\mathbf{x}_t) \leftarrow V(\mathbf{x}_t) + \textcolor{#c05192}{\alpha}\big(\textcolor{#168874}{r_t + \gamma V(\mathbf{x}_{t+1})} - \textcolor{#3078db}{V(\mathbf{x}_t)}\big)
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\alpha} &\quad \textcolor{#c05192}{\textbf{learning rate}\text{: how far the estimate moves toward the target}}
\\ \textcolor{#168874}{r_t + \gamma V(\mathbf{x}_{t+1})} &\quad \textcolor{#168874}{\textbf{TD target}\text{: reward plus the discounted next value}}
\\ \textcolor{#3078db}{V(\mathbf{x}_t)} &\quad \textcolor{#3078db}{\textbf{current estimate}\text{: the value that the update corrects}}
\end{aligned}
```

   Drag the numbers in [`interactive_math/rl/04_td_learning.py`](../../../interactive_math/rl/04_td_learning.py).

   The term in the parentheses is the TD error. The update runs at each time step.
   TD trades some bias for lower variance.

12. **Monte Carlo control and generalized policy iteration (GPI).**
    $`\pi_0 \to Q^{\pi_0} \to \pi_1 \to Q^{\pi_1} \to \dots \to \pi^*`$, with Monte Carlo evaluation and greedy improvement.
    It is valid only under the exploring-starts assumption.
13. **Unifying view (Figure 18.2).**

    | | Full backup (model) | Sample backup |
    |---|---|---|
    | No bootstrapping (deep backup) | Exhaustive search | Monte Carlo |
    | Bootstrapping (one-step backup) | Dynamic programming | Temporal-difference learning |

14. **On-policy and off-policy.** An on-policy method improves the policy that collects the data.
    An off-policy method improves a target policy with data from a different behavior policy.
    The chapter states: on-policy is simpler and more reliable. Off-policy can learn from any data source.

### Value-based methods
15. **Q-learning (Algorithm 5).** Off-policy TD control. It updates one entry of the Q-table after each step, without a model.
    For a transition $`(\mathbf{x}, \mathbf{u}, r, \mathbf{x}')`$:

```math
Q(\mathbf{x},\mathbf{u}) \leftarrow Q(\mathbf{x},\mathbf{u}) + \textcolor{#c05192}{\alpha}\big(\textcolor{#168874}{r + \gamma \max_{\mathbf{u}'} Q(\mathbf{x}',\mathbf{u}')} - \textcolor{#3078db}{Q(\mathbf{x},\mathbf{u})}\big)
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\alpha} &\quad \textcolor{#c05192}{\textbf{learning rate}\text{: how far }Q\text{ moves toward the target}}
\\ \textcolor{#168874}{r + \gamma \max_{\mathbf{u}'} Q(\mathbf{x}',\mathbf{u}')} &\quad \textcolor{#168874}{\textbf{TD target}\text{: reward plus the discounted best next value}}
\\ \textcolor{#3078db}{Q(\mathbf{x},\mathbf{u})} &\quad \textcolor{#3078db}{\textbf{current estimate}\text{: the table entry that the update corrects}}
\end{aligned}
```

   Drag the numbers in [`interactive_math/rl/05_q_learning_double_q.py`](../../../interactive_math/rl/05_q_learning_double_q.py).

   1. Select $`\mathbf{u}_t`$ with an $`\epsilon`$-greedy policy on $`Q(\mathbf{x}_t, \cdot)`$.
   2. Execute $`\mathbf{u}_t`$.
   3. Observe $`r_t`$ and $`\mathbf{x}_{t+1}`$.
   4. Apply the update.

   It converges to $`Q^*`$ if the behavior policy explores sufficiently. It is a sample-based Q-value iteration.
   The $`\epsilon`$-greedy policy takes a uniformly random action with probability $`\epsilon`$.

16. **Value function approximation.** A look-up table cannot hold the values of a continuous state space.
    Represent the value as $`Q_{\boldsymbol\theta}(\mathbf{x},\mathbf{u})`$. The chapter prints the loss as

```math
J(\boldsymbol\theta) = \mathbb{E}_{(\mathbf{x},\mathbf{u},r,\mathbf{x}') \sim \textcolor{#168874}{\mathcal{D}}}\big[\textcolor{#3078db}{Q^\pi(\mathbf{x},\mathbf{u})} - \textcolor{#3078db}{Q_{\boldsymbol\theta}(\mathbf{x},\mathbf{u})}\big]
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\mathcal{D}} &\quad \textcolor{#168874}{\textbf{dataset}\text{: transitions that policy }\pi\text{ generated}}
\\ \textcolor{#3078db}{Q^\pi(\mathbf{x},\mathbf{u})} &\quad \textcolor{#3078db}{\textbf{true Q-function}\text{: unknown target of the fit}}
\\ \textcolor{#3078db}{Q_{\boldsymbol\theta}(\mathbf{x},\mathbf{u})} &\quad \textcolor{#3078db}{\textbf{approximation}\text{: parametric function with parameters }\boldsymbol\theta}
\end{aligned}
```

   The chapter prints the stochastic gradient step as $`\boldsymbol\theta \leftarrow \boldsymbol\theta + \Delta_{\boldsymbol\theta}`$ with

```math
\Delta_{\boldsymbol\theta} = \textcolor{#c05192}{\alpha}\big(\textcolor{#bd601c}{Q^\pi(\mathbf{x},\mathbf{u}) - Q_{\boldsymbol\theta}(\mathbf{x},\mathbf{u})}\big) \textcolor{#3078db}{\nabla_{\boldsymbol\theta} Q_{\boldsymbol\theta}(\mathbf{x},\mathbf{u})}.
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\alpha} &\quad \textcolor{#c05192}{\textbf{learning rate}\text{: size of the gradient step}}
\\ \textcolor{#bd601c}{Q^\pi(\mathbf{x},\mathbf{u}) - Q_{\boldsymbol\theta}(\mathbf{x},\mathbf{u})} &\quad \textcolor{#bd601c}{\textbf{fit error}\text{: true value minus the approximation}}
\\ \textcolor{#3078db}{\nabla_{\boldsymbol\theta} Q_{\boldsymbol\theta}(\mathbf{x},\mathbf{u})} &\quad \textcolor{#3078db}{\textbf{gradient}\text{: how }Q_{\boldsymbol\theta}\text{ changes with each parameter}}
\end{aligned}
```

   The true target $`Q^\pi`$ is unknown. Replace it with the Monte Carlo return $`G_t`$ or with the TD target $`r_t + \gamma Q_{\boldsymbol\theta}(\mathbf{x}_{t+1},\mathbf{u}_{t+1})`$.
   Judgment: the local copy shows no square in $`J`$. The update matches a squared error.

17. **Fitted Q-learning.** It moves the parameters of $`Q_{\boldsymbol\theta}`$ toward the Q-learning target.

```math
\Delta_{\boldsymbol\theta} = \textcolor{#c05192}{\alpha}\big(\textcolor{#168874}{r_t + \gamma \max_{\mathbf{u}'} Q_{\boldsymbol\theta}(\mathbf{x}_{t+1},\mathbf{u}')} - \textcolor{#3078db}{Q_{\boldsymbol\theta}(\mathbf{x}_t,\mathbf{u}_t)}\big) \textcolor{#3078db}{\nabla_{\boldsymbol\theta} Q_{\boldsymbol\theta}(\mathbf{x}_t,\mathbf{u}_t)}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\alpha} &\quad \textcolor{#c05192}{\textbf{learning rate}\text{: size of the gradient step}}
\\ \textcolor{#168874}{r_t + \gamma \max_{\mathbf{u}'} Q_{\boldsymbol\theta}(\mathbf{x}_{t+1},\mathbf{u}')} &\quad \textcolor{#168874}{\textbf{TD target}\text{: reward plus the discounted best next value}}
\\ \textcolor{#3078db}{Q_{\boldsymbol\theta}(\mathbf{x}_t,\mathbf{u}_t)} &\quad \textcolor{#3078db}{\textbf{current estimate}\text{: the value that the step corrects}}
\\ \textcolor{#3078db}{\nabla_{\boldsymbol\theta} Q_{\boldsymbol\theta}(\mathbf{x}_t,\mathbf{u}_t)} &\quad \textcolor{#3078db}{\textbf{gradient}\text{: how }Q_{\boldsymbol\theta}\text{ changes with each parameter}}
\end{aligned}
```

   Use it for a continuous state space with discrete actions.

18. **Deep Q-learning with experience replay (Algorithm 9, exercise text only).**
    1. Select $`\mathbf{u}_t`$ with the $`\epsilon`$-greedy rule on $`Q_\phi`$.
    2. Execute $`\mathbf{u}_t`$.
    3. Add $`(\mathbf{x}_t, \mathbf{u}_t, r_t, \mathbf{x}_{t+1})`$ to the replay buffer $`\mathcal{D}`$.
    4. Sample a random minibatch from $`\mathcal{D}`$.
    5. Set $`y = r`$ for a terminal sample. For other samples set $`y = r + \gamma \max_{\mathbf{u}'} Q_\phi(\mathbf{x}',\mathbf{u}')`$.
    6. Run gradient descent on $`L = \sum (y - Q_\phi(\mathbf{x},\mathbf{u}))^2`$.

    The chapter's version has no target network.

### Policy optimization
19. **Policy gradient.** It tells how to change $`\boldsymbol\theta`$ to raise the objective.
    With $`R(\tau) = \sum_{t=0}^{T-1} \gamma^t r_t`$ and the identity $`p_{\boldsymbol\theta}(\tau) \nabla_{\boldsymbol\theta} \log p_{\boldsymbol\theta}(\tau) = \nabla_{\boldsymbol\theta} p_{\boldsymbol\theta}(\tau)`$:

```math
\nabla_{\boldsymbol\theta} V(\boldsymbol\theta) = \mathbb{E}_{\textcolor{#168874}{\tau \sim p_{\boldsymbol\theta}(\tau)}}\Big[\sum_{t=0}^{T-1} \textcolor{#3078db}{\nabla_{\boldsymbol\theta} \log \pi_{\boldsymbol\theta}(\mathbf{u}_t \mid \mathbf{x}_t)}\, \textcolor{#168874}{R(\tau)}\Big]
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\tau \sim p_{\boldsymbol\theta}(\tau)} &\quad \textcolor{#168874}{\textbf{on-policy episodes}\text{: trajectories of the current policy}}
\\ \textcolor{#3078db}{\nabla_{\boldsymbol\theta} \log \pi_{\boldsymbol\theta}(\mathbf{u}_t \mid \mathbf{x}_t)} &\quad \textcolor{#3078db}{\textbf{log-probability gradient}\text{: direction that makes }\mathbf{u}_t\text{ more likely}}
\\ \textcolor{#168874}{R(\tau)} &\quad \textcolor{#168874}{\textbf{return}\text{: discounted reward sum of the episode}}
\end{aligned}
```

   Drag the numbers in [`interactive_math/rl/06_policy_gradient.py`](../../../interactive_math/rl/06_policy_gradient.py).

   With $`N`$ sampled episodes, the expectation becomes an average. The robot collects these episodes with its current policy.

```math
\nabla_{\boldsymbol\theta} V(\boldsymbol\theta) \approx \textcolor{#7d6cc4}{\frac{1}{N} \sum_{i=1}^{N}} \sum_{t=0}^{T-1} \textcolor{#3078db}{\nabla_{\boldsymbol\theta} \log \pi_{\boldsymbol\theta}(\mathbf{u}_t^i \mid \mathbf{x}_t^i)}\, \textcolor{#168874}{R(\tau^i)}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\tfrac{1}{N} \sum_{i=1}^{N}} &\quad \textcolor{#7d6cc4}{\textbf{sample mean}\text{: average over }N\text{ episodes}}
\\ \textcolor{#3078db}{\nabla_{\boldsymbol\theta} \log \pi_{\boldsymbol\theta}(\mathbf{u}_t^i \mid \mathbf{x}_t^i)} &\quad \textcolor{#3078db}{\textbf{log-probability gradient}\text{: direction that makes }\mathbf{u}_t^i\text{ more likely}}
\\ \textcolor{#168874}{R(\tau^i)} &\quad \textcolor{#168874}{\textbf{return}\text{: discounted reward sum of episode }i}
\end{aligned}
```

   The dynamics terms drop out because they do not depend on $`\boldsymbol\theta`$. The update is $`\boldsymbol\theta \leftarrow \boldsymbol\theta + \alpha \nabla_{\boldsymbol\theta} V(\boldsymbol\theta)`$.
   It works for discrete and continuous actions, for example with a Gaussian policy.

20. **REINFORCE (Algorithm 6).**
    1. Generate a trajectory with $`\pi_{\boldsymbol\theta}`$.
    2. Compute the return $`R(\tau)`$.
    3. Update $`\boldsymbol\theta`$ with the sampled gradient.

    It is on-policy and has high variance.
21. **Variance reduction (Problem 2 and the actor-critic text).**
    Reward-to-go: replace $`R(\tau)`$ with $`R_t(\tau) = \sum_{t'=t}^{T-1} \gamma^{t'-t} r_{t'}`$.
    Baseline: replace $`R_t(\tau)`$ with $`R_t(\tau) - b(\tau)`$, where $`b(\tau)`$ is the mean reward-to-go of the episode.

22. **Actor-critic.** It lowers the variance of the policy gradient. A critic $`Q_\phi`$ replaces the sampled reward-to-go:

```math
\nabla_{\boldsymbol\theta} V(\boldsymbol\theta) \approx \textcolor{#7d6cc4}{\frac{1}{N} \sum_{i=1}^{N}} \sum_{t=0}^{T-1} \nabla_{\boldsymbol\theta} \log \pi_{\boldsymbol\theta}(\mathbf{u}_t^i \mid \mathbf{x}_t^i)\, \textcolor{#3078db}{Q_\phi(\mathbf{x}_t^i, \mathbf{u}_t^i)}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\tfrac{1}{N} \sum_{i=1}^{N}} &\quad \textcolor{#7d6cc4}{\textbf{sample mean}\text{: average over }N\text{ episodes}}
\\ \textcolor{#3078db}{Q_\phi(\mathbf{x}_t^i, \mathbf{u}_t^i)} &\quad \textcolor{#3078db}{\textbf{critic}\text{: learned estimate of the expected reward-to-go}}
\end{aligned}
```

23. **Advantage.** It measures how much better action $`\mathbf{u}_t`$ is than the average of $`\pi`$ in $`\mathbf{x}_t`$.

```math
A^\pi(\mathbf{x}_t,\mathbf{u}_t) = \textcolor{#3078db}{Q^\pi(\mathbf{x}_t,\mathbf{u}_t)} - \textcolor{#3078db}{V^\pi(\mathbf{x}_t)} \approx \textcolor{#168874}{r_t + \gamma V^\pi(\mathbf{x}_{t+1})} - V^\pi(\mathbf{x}_t)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{Q^\pi(\mathbf{x}_t,\mathbf{u}_t)} &\quad \textcolor{#3078db}{\textbf{action value}\text{: expected return after action }\mathbf{u}_t\text{, then }\pi}
\\ \textcolor{#3078db}{V^\pi(\mathbf{x}_t)} &\quad \textcolor{#3078db}{\textbf{state value}\text{: expected return of }\pi\text{ from }\mathbf{x}_t}
\\ \textcolor{#168874}{r_t + \gamma V^\pi(\mathbf{x}_{t+1})} &\quad \textcolor{#168874}{\textbf{TD target}\text{: one-step sample estimate of }Q^\pi}
\end{aligned}
```

   Drag the numbers in [`interactive_math/rl/07_gae.py`](../../../interactive_math/rl/07_gae.py).

   The approximation is the TD error. It needs only a state-value critic.

24. **A2C (Algorithm 7).** For each step of a sampled trajectory:
    1. Compute the value target $`y_t = r_t + \gamma V_\phi^\pi(\mathbf{x}_{t+1})`$.
    2. Update the critic on $`(y_t - V_\phi^\pi(\mathbf{x}_t))^2`$.
    3. Compute the advantage $`A_\phi^\pi(\mathbf{x}_t,\mathbf{u}_t) = y_t - V_\phi^\pi(\mathbf{x}_t)`$.
    4. Update the actor: $`\boldsymbol\theta \leftarrow \boldsymbol\theta + \alpha_{\boldsymbol\theta} \nabla_{\boldsymbol\theta} \log \pi_{\boldsymbol\theta}(\mathbf{u}_t \mid \mathbf{x}_t)\, A_\phi^\pi(\mathbf{x}_t,\mathbf{u}_t)`$.

    Judgment: Algorithm 7 prints the critic step with a plus sign. A descent step on the squared error is correct.
    Problem 3 uses the Monte Carlo target $`G_t`$ and stops the gradient through the advantage in the actor term.

### Model-based RL
25. **Model-based planning.**
    1. Run a base policy $`\pi_0`$.
    2. Collect $`\mathcal{D} = \{(\mathbf{x}_t, \mathbf{u}_t, r_t, \mathbf{x}_{t+1})\}`$.
    3. Fit a dynamics model $`p_{\boldsymbol\theta}`$ that minimizes $`\sum_{\mathcal{D}} \lVert p_{\boldsymbol\theta}(\mathbf{x}_t,\mathbf{u}_t) - \mathbf{x}_{t+1} \rVert^2`$.
    4. Plan an action sequence with the model.

26. **Planning with model uncertainty.** Estimate the posterior $`p(\boldsymbol\theta \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \boldsymbol\theta)\, p(\boldsymbol\theta)}{p(\mathcal{D})}`$.
    1. Sample $`K`$ models $`\boldsymbol\theta_1, \dots, \boldsymbol\theta_K`$.
    2. Score a plan with $`V(\mathbf{u}_1,\dots,\mathbf{u}_{T-1}) = \frac{1}{K} \sum_{k=1}^{K} \sum_{t=1}^{T-1} R(\mathbf{x}_t,\mathbf{u}_t)`$, with $`\mathbf{x}_{t+1} \sim p_{\boldsymbol\theta_k}`$.
    3. Execute the first action of the best plan.

27. **Dyna-Q (Algorithm 8).** In each environment step:
    1. Apply the Q-learning update with the real transition.
    2. Update the model $`p_{\boldsymbol\theta}(\mathbf{x}_{t+1}, r_t \mid \mathbf{x}_t, \mathbf{u}_t)`$ with the same transition.
    3. Sample a real pair $`(\mathbf{x}_t, \mathbf{u}_t)`$, $`n`$ times.
    4. Generate $`(\hat{\mathbf{x}}_{t+1}, \hat r_t)`$ from the model for each pair.
    5. Apply the Q-learning update with each synthetic transition.

    Use it when real samples cost more than computation.

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| Policy iteration, value iteration | Known $`p(\mathbf{x}' \mid \mathbf{x},\mathbf{u})`$. Small discrete spaces. | No contact model is exact. The table grows exponentially with the state dimension. |
| Monte Carlo prediction | Episodic task. Complete episodes. | Long or endless episodes give no update. The return has high variance. |
| TD(0) | The bootstrapped target is a usable estimate. | The target is biased while the value estimate is wrong. |
| Monte Carlo control | Exploring starts. | Real tasks do not start in each state-action pair. Unvisited actions keep wrong values. |
| Q-learning | Each state-action pair has nonzero visit probability. Tabular $`Q`$. | A small $`\epsilon`$ leaves actions untried. Continuous actions make the $`\max`$ intractable. |
| Fitted and deep Q-learning | The approximator generalizes. | The chapter names stability and convergence as open problems in high-dimensional spaces. |
| REINFORCE | On-policy samples. Enough episodes to average the noise. | High-variance gradient, slow convergence, low sample efficiency. |
| A2C | The critic is accurate. | The critic adds bias, compute cost and tuning effort. |
| All model-free methods | Many environment interactions are affordable. One fixed reward. | Real-robot data is too expensive. The policy is a single-task learner. Sparse rewards block learning. |
| Model-based planning | The dataset covers the state-action space. The model is accurate. | The optimizer exploits model errors: high predicted return, low real return. |
| Dyna-Q | Synthetic transitions are close to real transitions. | Model error enters the Q-function. Prediction error is not the task objective. |

## Use in Our Project

### Chapter concepts

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| MDP tuple | `SO101PickCube` in `third_party/mujoco_playground`: observations, actions, reward terms in `tasks/manipulation/pick_cube/mdp.py`. | Write the tuple for `SO101PickCube` on one page. List each `reward_*` function as a part of $`R`$. |
| Discount $`\gamma`$ | `RslRlPpoAlgorithmCfg.gamma = 0.99` in `_src/rl/rsl_rl/rsl_config.py`. `gamma` in `ex2_dqn_config.py`, `ex3_ppo_config.py`, `ex4_sac_config.py`. | Compute the effective horizon $`1/(1-\gamma)`$ in control steps. Compare it with the episode length. |
| Policy iteration, value iteration | `reinforcement_learning/exercises/ex1_mdp.py` on Cliff Walking. The TODO blocks are open on 2026-11-12. | Do `pora-exercises/ch18/policy_iteration.ipynb` first. Then fill `ex1_mdp.py`. |
| Monte Carlo return, TD error | `RolloutBuffer.compute_returns` in `reinforcement_learning/rl/buffers.py`. `PPO.compute_returns` in `rsl_rl/algorithms/ppo.py`. | Find the line `delta = r + gamma * V(s') - V(s)` in both files. It is the TD error. |
| Bootstrapping at a time-out | `vecenv_wrapper.py` sets `extras["time_outs"]`. `PPO.process_env_step` adds $`\gamma V`$ to the reward at a time-out. | Keep `is_finite_horizon = False` for `SO101PickCube`. A time-out is not a failure. |
| On-policy against off-policy | PPO in `ex3_ppo.py` and `rsl_rl` is on-policy. DQN and SAC in `ex2_dqn.py` and `ex4_sac.py` are off-policy. | Answer question 5 of exercise 4 in `reinforcement_learning/README.md` with the chapter's definitions. |
| Q-learning, $`\epsilon`$-greedy | `DQN.take_action` and `DQN.update` in `ex2_dqn.py`. | Tune `epsilon` in `ex2_dqn_config.py`. Plot the return for three values. |
| Fitted Q-learning, replay buffer | `ReplayBuffer` and the loss in `ex2_dqn.py`. | Do `pora-exercises/ch18/exercises/q_learning.py` (no target network). Then compare with `ex2_dqn.py`. |
| Policy gradient, Gaussian policy | `GaussianActor` in `reinforcement_learning/rl/networks.py`. `RslRlDistributionCfg` (`GaussianDistribution`, `init_std = 1.0`). | Derive the log-probability gradient of a Gaussian by hand once. |
| Reward-to-go, baseline | The return and advantage buffers of both PPO implementations. | Do the three REINFORCE variants in `pora-exercises/ch18/exercises/reinforce.py`. |
| Actor-critic, advantage | `self.actor` and `self.critic` in `ex3_ppo.py`. `actor` and `critic` models in `PickCubeRslRlOnPolicyRunnerCfg`. | Do `advantage_actor_critic.ipynb`. Then read `ex3_ppo.py` as A2C plus four additions (next table). |
| Sample efficiency limit | `nworld = 8192` and `num_steps_per_env = 24` give 196,608 transitions for each iteration. | Compute the total: 1000 iterations give about $`2 \times 10^8`$ transitions. A real arm cannot give this. |
| Single-task limit | One policy for `SO101PickCube`, a second one for `SO101PickCubeVision`. | Use imitation learning with task text (SmolVLA) for many tasks. See `imitation-learning.md`. |
| Sparse reward limit | `reward_reaching`, `reward_gripper_close`, `reward_cube_lift`, `reward_cube_to_target`, `reward_success` in `mdp.py`. | Set one shaping weight to zero in `pick_cube/task.py`. Record the change of `Metrics/success`. |
| Model-based planning | Not used directly. The simulator is the model. `TinySDP` and `MPCGPU` plan with a known model. | Read it as background for world models in `prospects.md`. |
| Dyna-Q | Not used directly. | Useful if you fine-tune on the real arm with few samples. |

### What the chapter does not derive

The chapter does not contain PPO, SAC, GAE or target networks. The formulas below come from our code.
Judgment: each row is an extension of one chapter result.

| Algorithm | Chapter result it extends | Extension, as written in the code | File |
|---|---|---|---|
| DQN | Fitted Q-learning, Algorithm 9 | Target network: `q_targets = r + gamma * max Q_target(s', a') * (1 - done)`. Hard copy each `target_update` steps. | `reinforcement_learning/exercises/ex2_dqn.py` |
| GAE | TD error, advantage | `advantage = delta + gamma * lam * advantage * not_terminal`. `returns = advantage + value`. | `reinforcement_learning/rl/buffers.py`, `rsl_rl/algorithms/ppo.py` |
| PPO | A2C | `ratio = exp(logp - old_logp)`. Loss: `-min(ratio * adv, clamp(ratio, 1 - clip, 1 + clip) * adv)`. | `ex3_ppo.py`, `rsl_rl/algorithms/ppo.py` |
| PPO | A2C | Several epochs on one rollout. Clipped value loss. Entropy bonus. Gradient-norm clip. KL-adaptive learning rate. | same files |
| SAC | Actor-critic with $`Q_\phi`$, off-policy | Target: `r + gamma * (1 - done) * (min(Q1_t, Q2_t) - alpha * logp')`. Actor loss: `mean(alpha * logp - min(Q1, Q2))`. Automatic `alpha`. Polyak update. | `reinforcement_learning/exercises/ex4_sac.py` |

Do these steps to connect the chapter to the PPO that trains the arm:

1. Read `advantage_actor_critic.ipynb` and Algorithm 7.
2. Read `PPOAgent.update` in `reinforcement_learning/exercises/ex3_ppo.py`.
3. Read the PPO paper and the GAE paper that `reinforcement_learning/README.md` names.
4. Read `update` and `compute_returns` in `third_party/mujoco_playground/.venv/lib/python3.12/site-packages/rsl_rl/algorithms/ppo.py`.
5. Compare the three PPO configurations in the next table.

| Parameter | Course `ex3_ppo_config.py` | `rsl_rl` for `SO101PickCube` | `rsl_rl` for `SO101PickCubeVision` | SB3 default (`web_sources.md`) |
|---|---|---|---|---|
| Parallel environments | 1 (`scripts/train_ppo.py`) | 8192 | 4096 | 1, or `SubprocVecEnv` |
| Steps for each environment | 2048 | 24 | 16 | 2048 |
| Epochs | 10 | 8 | 4 | 10 |
| Minibatches | 2 (size 1024) | 4 | 4 | 32 (size 64) |
| $`\gamma`$, GAE $`\lambda`$ | 0.99, 0.95 | 0.99, 0.95 | 0.99, 0.95 | 0.99, 0.95 |
| Clip | 0.2 | 0.2 | 0.2 | 0.2 |
| Learning rate | 3e-4, KL-adaptive | 1e-3, KL-adaptive | 1e-3, KL-adaptive | 3e-4, fixed |
| Target KL | 0.01 | 0.01 | 0.01 | None |
| Entropy coefficient | 0.005 | 0.005 | 0.005 | 0.0 |
| Value loss coefficient | 0.01 | 1.0 | 1.0 | 0.5 |
| Gradient-norm clip | 0.5 | 1.0 | 1.0 | 0.5 |
| Actor network | MLP 256, 128, 128 | MLP 512, 256, 128, observation normalization | CNN (16, 32) plus MLP 256, 256, 128 | MLP |
| Critic input | Same as actor | `critic` observation group (same terms, no noise) | `critic` observation group (state, no image) | Same as actor |

The `critic` group has no observation noise (`pick_cube/task.py`). In the vision task the actor gets no cube state.
Judgment: this is an asymmetric actor-critic. It is valid because the deployed policy needs only the actor.

## Exercises

| Notebook or script in `third_party/pora-exercises` | What it trains | Suggested order |
|---|---|---|
| `ch18/policy_iteration.ipynb` with `ch18/grid_world.py` | Policy evaluation and policy iteration on a grid world. Softmax policy with $`\beta`$. Complete example. | 1 |
| `ch18/exercises/widget_sales.ipynb` | Tabular Q-learning from a logged dataset. Q-value iteration from a known model. | 2 |
| `ch18/exercises/cartpole_balance.ipynb` with `q_learning.py` | Deep Q-learning with experience replay on the cart-pole. | 3 |
| `ch18/exercises/cartpole_balance.ipynb` with `reinforce.py` | REINFORCE: full return, reward-to-go, reward-to-go with baseline. | 4 |
| `ch18/exercises/advantage_actor_critic.ipynb` with `a2c_utils.py` | A2C with a Gaussian actor on `LunarLanderContinuous-v3`, in JAX. Needs `Xvfb`. | 5 |

After step 5, continue with `reinforcement_learning` exercises 1 to 4, then `slurms/playground_rl.sh`.

Self-check questions:

1. Why does a deterministic policy block Monte Carlo estimates of $`Q^\pi`$?
   It gives rewards for one action in each state. The agent cannot compare actions.
2. What does TD learning trade against Monte Carlo?
   It accepts bias from the bootstrapped target and gets lower variance.
3. Why is Q-learning off-policy?
   The target uses the greedy action. The behavior policy only selects which pairs get an update.
4. Why do the dynamics drop out of the policy gradient?
   $`\log p(\mathbf{x}_0)`$ and $`\log p(\mathbf{x}_{t+1} \mid \mathbf{x}_t,\mathbf{u}_t)`$ do not depend on $`\boldsymbol\theta`$.
5. Why can a planner fail with a learned model?
   It exploits model errors with high predicted performance and low realized performance.

## Further Reading

1. Sutton and Barto (2018), "Reinforcement Learning: An Introduction". The chapter calls it the definitive reference.
2. Bertsekas (2019). Rigorous links between RL, dynamic programming and optimal control.
3. Murphy (2022). Bayesian inference for the posterior over model parameters.
4. "Playing Atari with Deep Reinforcement Learning". The source of Algorithm 9.

The chapter cites the Q-learning, REINFORCE, A2C and Dyna-Q papers by number only. The local copy has no reference list.
