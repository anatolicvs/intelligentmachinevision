# Imitation Learning

Source: <https://porabook.com/book/imitation-learning/>. Part IV, Robot Decision Making, Chapter 19.
Notebook folder: none. `third_party/pora-exercises` has no `ch19` directory and the chapter has no exercise section.

## Core Idea

Reward design is hard, and exploration on a robot can be costly or unsafe.
Imitation learning uses a limited set of expert demonstrations to train the policy.
The chapter gives two strategies. Behavior cloning (BC) learns the policy directly with supervised learning.
Inverse reinforcement learning (IRL) learns a reward function first, then a policy that maximizes it.
Keep one mental model: the policy changes the states it sees. Small errors move the robot away from the demonstration data.
All BC remedies in the chapter collect or select data to match the learner's state distribution.

## Chapter Map

```mermaid
flowchart TD
    A[19.1 Design questions and problem formulation] --> B[19.2 Behavior cloning: supervised learning on demonstrations]
    A --> C[19.3 Inverse reinforcement learning: learn the reward]
    B --> D[19.2.1 Covariate shift: errors compound]
    D --> E[Confidence-based methods: ask the expert at low confidence]
    D --> F[Data aggregation: DAGGER]
    B --> G[19.2.2 RvS: use suboptimal data]
    G --> G1[Filter or weight demonstrations]
    G --> G2[Condition on goal or reward]
    C --> H[19.3.1 Feature expectation and reward ambiguity]
    H --> I[19.3.2 Apprenticeship learning: match feature expectations]
    I --> J[19.3.3 Maximum margin planning: slack for a suboptimal expert]
    H --> K[19.3.4 Maximum entropy IRL: distribution over trajectories]
    B -.->|not in the chapter| L[Action chunking, ACT, diffusion policies, VLA models]
```

| Section | What it establishes |
|---|---|
| 19.1 Imitation learning in robotics | Five design questions. Differences to supervised learning and to RL. |
| 19.1.2 Problem formulation | The dataset $\mathcal{D}$. The two strategies: BC and IRL. |
| 19.2 Behavior cloning | Algorithm 1: dataset, model, loss, optimization. |
| 19.2.1 Covariate shift | Why BC fails at deployment. Confidence-based methods (Algorithm 2). DAGGER (Algorithm 3). |
| 19.2.2 RvS | Reinforcement learning via supervised learning: filter, weight or condition on outcomes. |
| 19.3 Inverse reinforcement learning | The ill-posed reward recovery problem. The generic two-step loop (Algorithm 4). |
| 19.3.1 Feature expectation | Linear reward, $V = \mathbf{w}^\top \mu$, reward ambiguity. |
| 19.3.2 to 19.3.4 | Apprenticeship learning, maximum margin planning, maximum entropy IRL. |

## Key Results

Notation: $\mathbf{x}$ is the state, $\mathbf{u}$ the action, $\tau$ a trajectory, $\pi_{\boldsymbol\theta}$ the policy, $\mathbf{w}$ the reward parameters.

### Problem formulation

1. **Dataset.** $\mathcal{D} = \{(\tau_i, s_i)\}_{i=1}^{N}$ with $\tau_i = \{\mathbf{x}_{i,0}, \mathbf{u}_{i,0}, \dots, \mathbf{x}_{i,T}\}$ and a context $s_i$.
   The context is a task description or an environment configuration.
   The alternative form is state-action pairs, $\mathcal{D} = \{(\mathbf{x}_i, \mathbf{u}_i)\}_{i=1}^{N}$.

2. **Behavior cloning target.** Learn $\pi(s) = \tau$ or $\pi(\mathbf{x}) = \mathbf{u}$ with supervised learning.

3. **Inverse reinforcement learning target.** Learn $R(\mathbf{x},\mathbf{u})$ from the demonstrations, then solve

   $$\pi^*(\mathbf{x}) = \arg\max_\pi V^\pi = \arg\max_\pi \mathbb{E}_{\tau \sim p_\pi(\tau)}\Big[\sum_{t=0}^{T-1} \gamma^t R(\mathbf{x}_t,\mathbf{u}_t)\Big].$$

4. **Five design questions.**

   | Question | What the chapter says |
   |---|---|
   | Is imitation learning the right approach? | RL can be better if samples are cheap. A suboptimal or inconsistent expert limits the result. |
   | What do we imitate? | Demonstrations contain irrelevant signals. Extract only the task-relevant part. |
   | Who is the expert? | A human operator, an existing control policy, historical data, or a mixture of experts. |
   | How do we represent the policy? | Motor commands, symbolic actions or trajectories. Linear model or neural network. |
   | Which learning algorithm? | Each algorithm has its own strengths and limits. |

5. **Differences to supervised learning.** The chapter names four.

   | Difference | Meaning |
   |---|---|
   | Structure | The solution has physical constraints and temporal dependencies. |
   | Domain mismatch | The expert's embodiment can differ from the robot. Some demonstrated actions are not executable. |
   | Covariate shift | The learner meets states that the demonstrations do not contain. |
   | Data cost | Demonstrations are costly or slow to collect. |

### Behavior cloning

6. **Behavior cloning (Algorithm 1).**
   1. Collect a dataset $\mathcal{D}$ of expert demonstrations.
   2. Define a model architecture for the policy $\pi_{\boldsymbol\theta}$.
   3. Define a loss function $\mathcal{L}$.
   4. Minimize $\mathcal{L}$ with respect to $\boldsymbol\theta$.

   The chapter lists these losses: mean squared error, $\ell_1$, hinge loss, Kullback-Leibler divergence.
   The model must capture the expert's behavior. It must not overfit the available data.

7. **Covariate shift.** The training distribution and the deployment distribution do not match.
   Small prediction errors accumulate over time. The learner moves into states that the dataset does not cover.
   The chapter gives no quantitative error bound for this effect.

8. **Confidence-based method (Algorithm 2).** Inputs: $\mathcal{D}$, a confidence function $c(\mathbf{x})$, a threshold $c_0$.
   1. Train $\pi_{\boldsymbol\theta}$ on $\mathcal{D}$.
   2. Observe the state $\mathbf{x}_t$.
   3. Compute $c(\mathbf{x}_t)$.
   4. If $c(\mathbf{x}_t) < c_0$, or if the expert must intervene, get the expert action $\mathbf{u}_t^{\text{expert}}$.
   5. Add $(\mathbf{x}_t, \mathbf{u}_t^{\text{expert}})$ to $\mathcal{D}$.
   6. Train $\pi_{\boldsymbol\theta}$ on the updated $\mathcal{D}$.
   7. Go to step 2.

   Use it when the policy can estimate its own uncertainty, or when a human supervises each rollout.

9. **DAGGER (Algorithm 3).** Inputs: initial $\mathcal{D}$, initial policy $\pi_{\boldsymbol\theta}^1$, $N$ iterations. For $i = 1, \dots, N$:
   1. Collect trajectories $\tau = \{(\mathbf{x}_t, \mathbf{u}_t^{\text{robot}})\}$ with the policy $\pi_{\boldsymbol\theta}^i$.
   2. Label the visited states with expert actions: $\mathcal{D}^i = \{(\mathbf{x}_t, \mathbf{u}_t^{\text{expert}})\}$.
   3. Aggregate: $\mathcal{D} \leftarrow \mathcal{D} \cup \mathcal{D}^i$.
   4. Train $\pi_{\boldsymbol\theta}^{i+1}$ on $\mathcal{D}$.

   The robot's policy selects the states. The expert supplies the actions.
   Use it when the expert can label any state on request.

### Reinforcement learning via supervised learning (RvS)

10. **Filtered behavior cloning.** Rank the trajectories by their return

    $$r(\tau) = \sum_{t=0}^{T-1} \gamma^t R(\mathbf{x}_t,\mathbf{u}_t).$$

    Keep the top $k\%$: $\tilde{\mathcal{D}} = \{\tau \in \mathcal{D} \mid r(\tau) \geq \bar r\}$. Train $\pi_{\boldsymbol\theta}$ on $\tilde{\mathcal{D}}$.
    Use it when the data has a quality signal and mixed quality.

11. **Advantage-weighted behavior cloning.**

    $$\mathcal{L}(\boldsymbol\theta) = \mathbb{E}_{(\mathbf{x},\mathbf{u}) \sim \tilde{\mathcal{D}}}\big[-\log \pi_{\boldsymbol\theta}(\mathbf{u} \mid \mathbf{x})\, A(\mathbf{x},\mathbf{u})\big]$$

    $A$ is the advantage of the action. The loss weights each transition, not each trajectory.

12. **Outcome-conditioned behavior cloning.** Let $\omega$ be an outcome of a trajectory. Train $\pi_{\boldsymbol\theta}(\mathbf{u} \mid \mathbf{x}, \omega)$ with

    $$\mathcal{L}(\boldsymbol\theta) = \mathbb{E}_{(\mathbf{x},\mathbf{u},\omega) \sim \mathcal{D}}\big[-\log \pi_{\boldsymbol\theta}(\mathbf{u} \mid \mathbf{x}, \omega)\big].$$

    Goal-conditioned: $\omega = \mathbf{x} \in \mathcal{X}$, a target state. Reward-conditioned: $\omega = \sum_{t=0}^{T-1} R(\mathbf{x}_t,\mathbf{u}_t)$.
    The chapter expects a goal-conditioned policy to generalize better to new goals than an unconditioned policy.

### Inverse reinforcement learning

13. **Generic IRL loop (Algorithm 4).**
    1. Update the reward parameters $\mathbf{w}$.
    2. Update the policy parameters $\boldsymbol\theta$ to maximize the current reward estimate.
    3. Repeat until convergence.

14. **Feature expectation.** Assume a linear reward $R^*(\mathbf{x},\mathbf{u}) = \mathbf{w}_*^\top \phi(\mathbf{x},\mathbf{u})$ with features $\phi : \mathcal{X} \times \mathcal{U} \to [0,1]^d$. Then

    $$V_T^\pi(\mathbf{x}) = \mathbf{w}^\top \mu(\pi,\mathbf{x}), \qquad \mu(\pi,\mathbf{x}) = \mathbb{E}_{\tau \sim p_\pi(\tau)}\Big[\sum_{t=0}^{T-1} \gamma^t \phi(\mathbf{x}_t, \pi(\mathbf{x}_t)) \mid \mathbf{x}_0 = \mathbf{x}\Big].$$

    Expert optimality gives $\mathbf{w}_*^\top \mu(\pi^*,\mathbf{x}) \geq \mathbf{w}_*^\top \mu(\pi,\mathbf{x})$ for all $\mathbf{x}$ and all $\pi$.

15. **Reward ambiguity.** $\mathbf{w} = \mathbf{0}$ satisfies the inequality for all policies.
    Many reward functions induce the same optimal policy. Each IRL method adds a criterion to select one.

16. **Apprenticeship learning bound.** If $\|\mu(\pi,\mathbf{x}) - \mu(\pi^*,\mathbf{x})\|_2 \leq \epsilon$, then for any $\mathbf{w}$ with $\|\mathbf{w}\|_2 \leq 1$:

    $$|V_T^\pi(\mathbf{x}) - V_T^{\pi^*}(\mathbf{x})| = |\mathbf{w}^\top \mu(\pi,\mathbf{x}) - \mathbf{w}^\top \mu(\pi^*,\mathbf{x})| \leq \|\mathbf{w}\|_2\, \|\mu(\pi,\mathbf{x}) - \mu(\pi^*,\mathbf{x})\|_2 \leq \epsilon.$$

    Matching the feature expectations is sufficient. The true reward is not necessary.
    This is the only performance bound in the chapter.

17. **Apprenticeship learning (Algorithm 5).** Inputs: $\mu^* = \mu(\pi^*)$ and an initial policy $\pi_0$. In iteration $i$:
    1. Compute $\mu^{(i-1)} = \mu(\pi_{i-1})$, or estimate it with Monte Carlo rollouts.
    2. Solve

       $$(\mathbf{w}_i, t_i) \leftarrow \max_{\mathbf{w}, t}\; t \quad \text{subject to} \quad \mathbf{w}^\top \mu^* \geq \mathbf{w}^\top \mu^{(j)} + t \;\; \forall j \in \{0,\dots,i-1\}, \quad \|\mathbf{w}\|_2 \leq 1.$$

    3. If $t_i \leq \epsilon$, return the best feature-matching policy and $\mathbf{w}_i$.
    4. Compute an optimal policy $\pi_i$ for the reward with $\mathbf{w}_i$.

    The constraint means: the expert is better than each earlier policy by a margin of $t$ or more.

18. **Maximum margin planning (MMP).**

    $$\hat{\mathbf{w}}^* = \arg\min_{\mathbf{w},\xi}\; \|\mathbf{w}\|_2^2 + C\xi \quad \text{subject to} \quad \mathbf{w}^\top \mu^* \geq \mathbf{w}^\top \mu^{(j)} + m(\pi^*, \pi^{(j)}) - \xi \;\; \forall j.$$

    $m$ is a distance between two policies. $\xi$ is a slack variable. $C$ sets the penalty for a margin violation.
    Use it when the expert is suboptimal. Apprenticeship learning can then return $\mathbf{w}_i = \mathbf{0}$, $t_i = 0$.

19. **Maximum entropy IRL.** With $f(\tau) = \sum_{t=0}^{T-1} \gamma^t \phi(\mathbf{x}_t, \pi(\mathbf{x}_t))$, maximize the entropy

    $$\mathcal{H}(p(\tau)) = \int -p(\tau) \log p(\tau)\, d\tau$$

    subject to $\int p(\tau) f(\tau)\, d\tau = \int p_{\pi^*}(\tau) f(\tau)\, d\tau$ and $\int p(\tau)\, d\tau = 1$. The solution has the exponential form

    $$p(\tau \mid \mathbf{w}) = \frac{1}{Z(\mathbf{w})} \exp\big(\mathbf{w}^\top f(\tau)\big), \qquad Z(\mathbf{w}) = \int \exp\big(\mathbf{w}^\top f(\tau)\big)\, d\tau.$$

    This form holds only for deterministic dynamics. For stochastic dynamics:

    $$p(\tau \mid \mathbf{w}) = \frac{1}{Z(\mathbf{w})} \exp\big(\mathbf{w}^\top f(\tau)\big) \prod_{t=0}^{T-1} p(\mathbf{x}_{t+1} \mid \mathbf{x}_t, \mathbf{u}_t).$$

    Fit $\mathbf{w}$ with maximum likelihood: $\hat{\mathbf{w}}^* = \arg\max_{\mathbf{w}} \sum_{\tau \in \mathcal{D}} \ln p(\tau \mid \mathbf{w})$.
    Use it when no single reward is better than all alternatives.

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| Behavior cloning | The expert is optimal, or good. Deployment states match training states. | Errors compound. The robot reaches unseen states and can fail catastrophically. |
| Behavior cloning | The expert's actions are executable by the robot. | A human demonstration does not transfer to a robot with a different embodiment. |
| Confidence-based method | The confidence estimate $c(\mathbf{x})$ finds the unreliable states. | A wrong confidence estimate requests no data where the policy fails. |
| DAGGER | The expert can label the states that the learner visits. | The chapter notes the remaining dependence on demonstration quality. |
| Filtered BC | A return is available for each trajectory. | Teleoperation data often has no reward. Filtering reduces the dataset. |
| Advantage-weighted BC | An advantage or Q-value estimate exists. | Not stated in the chapter. Judgment: a wrong critic gives wrong weights. |
| Outcome-conditioned BC | Each trajectory has a usable outcome label $\omega$. | Not stated in the chapter. Judgment: an outcome outside the data gives undefined behavior. |
| IRL in general | Demonstrations identify the reward. | The problem is ill-posed. Many rewards explain the same behavior. |
| Feature-expectation methods | The reward is linear in known features $\phi$. | Not stated in the chapter. Judgment: wrong features make the expert's reward unreachable. |
| Apprenticeship learning | The expert is optimal for some $\mathbf{w}$. | A suboptimal expert gives the trivial solution $\mathbf{w}_i = \mathbf{0}$, $t_i = 0$. |
| Maximum margin planning | One reward is better than all alternatives. | It gives a point estimate where a distribution is more appropriate. |
| Maximum entropy IRL | The exponential form assumes deterministic dynamics. | Stochastic dynamics need the extra transition factor. |
| Apprenticeship learning, MMP | An RL solver computes an optimal policy in each iteration. | Judgment: each iteration costs one full RL run. |

## Use in Our Project

### Chapter concepts

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| "Is imitation learning the right approach?" | `SO101PickCube` trains in 20 minutes in simulation (`NAVIGATION.md`). Samples are cheap there. | Use RL in simulation first. Use imitation learning for tasks that have no reward function or no simulation. |
| "Who is the expert?" | A human with the leader arm: `mujoco_playground/tasks/teleop/so101`, Physical AI Studio. Or a trained RL checkpoint. | Record both kinds of episodes. Train ACT on each. Compare the success rates. |
| "What do we imitate?" | `--state-keys` and `--action-keys` of `imitation_learning/scripts/train.py`. Camera and state keys of a LeRobot dataset. | Start with the smallest state. The README of `imitation_learning` gives the same advice. |
| Policy representation | `imitation_learning/scripts/compute_actions.py`: joint, end-effector, or end-effector xyz actions as deltas $a_t = s_{t+1} - s_t$. | Train exercise 1 with two action spaces. Record the number of episodes that each needs. |
| Embodiment mismatch | The SO-101 leader has the kinematics of the follower. Its joint angles are executable. | Keep leader-follower teleoperation. Do not start with human video. |
| Dataset $\mathcal{D}$ with context $s_i$ | Zarr episodes that the recording script writes under `datasets/raw/` in `imitation_learning`. LeRobot v3 episodes with task text in `physical-ai-studio`. | Write one task sentence for each recorded task. It is the context for SmolVLA. |
| Behavior cloning (Algorithm 1) | `ObstaclePolicy` in `imitation_learning/hw3/model.py` (MSE on an action chunk). `physicalai fit --config configs/physicalai/act/pusht/default.yaml`. | Implement the TODO blocks in `model.py` and `train.py`. Then train ACT on the same task. |
| Loss choice | MSE in `ObstaclePolicy`. Judgment: ACT uses an $\ell_1$ action loss and a KL term. Both are in the chapter's list. | Read the ACT loss in the LeRobot source before you tune its weights. |
| Covariate shift | `python scripts/eval.py --adversarial-obstacle` in `imitation_learning`. The obstacle distribution changes and the success rate drops. | Measure the success rate with and without the flag. Watch the failed rollouts. |
| Confidence-based method | `scripts/dagger_eval.py`: the human watches and takes over. This is the expert-intervention branch of Algorithm 2. | Judgment: add a learned confidence later, for example ensemble disagreement. Not necessary now. |
| DAGGER | `scripts/dagger_eval.py` writes `datasets/raw/single_cube/dagger/`. `compute_actions.py` merges it with the teleoperation data. | Run the cycle: observe failure, take over, `compute_actions.py`, retrain. Change the model if you need many more than 25 episodes. |
| DAGGER with a policy as expert | Judgment: `rsl_rl/algorithms/distillation.py` trains a student to mimic a teacher. | Optional: distill the state policy of `SO101PickCube` into a camera policy. Compare with `SO101PickCubeVision` PPO. |
| Filtered BC | `Metrics/success` in the playground. Success checks in `hw3/eval_utils.py`. The `trossen-oss` episode query. | Delete failed and slow episodes before training. This is top-$k\%$ filtering with success as the return. |
| Advantage-weighted BC | Not used directly. | Useful for offline RL on logged real-robot data that has a reward. |
| Goal conditioning | Exercise 3 of `imitation_learning`: `MultiTaskPolicy` with `state_goal` (one-hot cube color) and `goal_pos`. | Pass both keys in `--state-keys`. This is $\pi_{\boldsymbol\theta}(\mathbf{u} \mid \mathbf{x}, \omega)$. |
| Goal conditioning with language | Judgment: the task text of SmolVLA is an outcome $\omega$ in text form. | Record two tasks with different sentences. Test if one SmolVLA checkpoint does both. |
| Reward conditioning | Not used directly. | Useful for datasets that mix operators of different skill. |
| Linear reward $\mathbf{w}^\top \phi$ | Judgment: `pick_cube/task.py` sums `mdp.reward_*` terms with a `weight` each. This is a linear reward with hand-set $\mathbf{w}$. | Read the weights (1.0, 3.0, 3.0, 2.0 for reach, lift, target, success). IRL would fit them from demonstrations. |
| IRL, apprenticeship learning, MMP, MaxEnt IRL | Not used directly. No code in the course directories or in `third_party`. | Useful to understand reward ambiguity when you tune reward weights by hand. |

### What the chapter does not contain

| Topic that our pipeline uses | State in the chapter | Where to read it |
|---|---|---|
| Quantitative bound for compounding errors | Absent. The chapter describes covariate shift in words only. | Ross et al. (2011), which the chapter cites for DAGGER. |
| Action chunking | Absent. | `BasePolicy` in `imitation_learning/hw3/model.py` (`chunk_size`). The ACT paper. |
| Generative policies (ACT, diffusion policy, flow matching) | Absent. | `third_party/_digests/physical-ai-studio.md`. The LeRobot policy sources. |
| VLA models (SmolVLA, Pi0.5) | Absent here. `prospects.md` and `preface.md` name them. | `third_party/_digests/pora/prospects.md`. |
| Notebook or exercise | Absent. | `imitation_learning` exercises 1 to 3. |

## Exercises

| Notebook or script | What it trains | Suggested order |
|---|---|---|
| `third_party/pora-exercises`: none for this chapter | Nothing. The repository ends at `ch18`. | - |
| Substitute: `imitation_learning/scripts/record_teleop_demos.py`, `compute_actions.py`, `train.py`, `eval.py` | BC with an action-chunk MLP on pick, avoid obstacle, place. 15 to 20 episodes. | 1 |
| Substitute: `imitation_learning/scripts/dagger_eval.py` | DAgger with human takeover on the adversarial obstacle distribution. | 2 |
| Substitute: `train.py --policy` with `MultiTaskPolicy` and `record_teleop_demos.py --multicube` | Goal-conditioned BC on three cubes and a random bin. | 3 |
| Substitute: `physicalai fit` with the ACT config in `third_party/physical-ai-studio/library` | ACT on PushT, then on your own LeRobot dataset. | 4 |

Self-check questions:

1. What is covariate shift in behavior cloning?
   Training and deployment distributions differ. Small errors compound and lead to states outside the data.
2. What is the difference between DAGGER and plain behavior cloning?
   DAGGER labels the states that the learner's own policy visits, then aggregates and retrains.
3. Why is IRL ill-posed?
   Many reward functions induce the same optimal policy. $\mathbf{w} = \mathbf{0}$ explains any behavior.
4. Why is feature-expectation matching sufficient?
   $|V_T^\pi - V_T^{\pi^*}| \leq \epsilon$ for all $\|\mathbf{w}\|_2 \leq 1$ when the feature expectations differ by $\epsilon$ or less.
5. When does MMP help more than apprenticeship learning?
   When the expert is suboptimal. The slack variable prevents the trivial solution.

## Further Reading

1. Osa et al. (2018). Survey of imitation learning in robotics, with behavior cloning and its variants.
2. Ross et al. (2011). The DAGGER paper.
3. Ng and Russell (2000). Foundation of inverse reinforcement learning.
4. Arora and Doshi (2021). Modern survey of inverse reinforcement learning.
5. Abbeel and Ng (2004). Apprenticeship learning.
6. Ziebart et al. (2008). Maximum entropy IRL.
