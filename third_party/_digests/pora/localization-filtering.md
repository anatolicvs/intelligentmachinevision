# Introduction to Localization and Filtering

Source: <https://porabook.com/book/localization-filtering/>. Book part: Part III, Robot Localization and Mapping, Chapter 11.
Notebook folder: `third_party/pora-exercises/ch11`.

## Core Idea

A robot cannot read its state. It must estimate the state from noisy, partial sensor data.
The chapter replaces one state guess with a belief: a probability distribution over all states.
A Markov model gives two distributions: a transition model and a measurement model.
The Bayes filter updates the belief in two steps: predict with the control, then correct with the measurement.
Prediction makes the belief wider. Correction makes the belief sharper.
Mental model: every later filter (Kalman, EKF, UKF, particle) is this predict-correct cycle with one approximation.

## Chapter Map

```mermaid
flowchart TD
    A[11.1 Probability: random variable, joint, conditional] --> B[Law of total probability]
    A --> C[Bayes rule]
    A --> D[Conditional independence]
    A --> E[Expectation, variance, covariance]
    D --> F[11.2 Markov model: transition model and measurement model]
    F --> G[11.3 Belief and predicted belief]
    B --> H[Prediction step]
    C --> I[Correction step]
    G --> H
    G --> I
    H --> J[Bayes filter]
    I --> J
    J --> K[Discrete Bayes filter]
    J --> L[Chapter 12: Kalman, EKF, UKF, histogram, particle]
    E --> L
```

| Section | What it establishes |
|---|---|
| Introduction | Perception is local. Localization gives a global state estimate with an uncertainty. |
| 11.1.1 Random Variables | Discrete variables have a PMF. Continuous variables have a PDF. A pose is continuous. |
| 11.1.2 Joint Distributions, Independence, Conditioning | Joint distribution, independence, conditional probability, conditional independence. |
| 11.1.3 Law of Total Probability | Marginalization: sum or integrate over the other variable. |
| 11.1.4 Bayes' Rule | The relation between $p(x \mid y)$ and $p(y \mid x)$. It is the base of inference. |
| 11.1.5 Expectation, Variance, Covariance | Compact statistics of a distribution. Expectation is linear. |
| 11.2 Markov Models | A complete state gives the Markov property. It simplifies both models. |
| 11.3 Bayes Filter | Belief, predicted belief, the algorithm and its derivation. |
| 11.3.3 Discrete Bayes Filter | Sums replace integrals for a finite state space. |
| 11.3.4 Practical Considerations | Exact filtering is intractable in continuous or large state spaces. |

## Key Results

Symbols: $\boldsymbol{x}_t$ is the state, $\boldsymbol{u}_t$ the control, $\boldsymbol{z}_t$ the measurement at time $t$.
The robot applies $\boldsymbol{u}_t$ first. Then it receives $\boldsymbol{z}_t$ from the new state $\boldsymbol{x}_t$.

**Independence.** Use it to multiply the probabilities of unrelated sensors.

$$p(x, y) = p(x)\,p(y)$$

**Conditional probability.** Use it to update a probability after an observation.

$$p(x \mid y) := \frac{p(x, y)}{p(y)}$$

**Conditional independence.** $X \perp Y \mid Z$. Use it to factor sensor models: two readings are independent given the true state.

$$p(x, y \mid z) = p(x \mid z)\,p(y \mid z), \qquad p(x \mid y, z) = p(x \mid z)$$

**Law of total probability.** Use it to remove a variable that you do not need (marginalization).

$$p(x) = \sum_{y} p(x \mid y)\,p(y), \qquad p(x) = \int p(x \mid y)\,p(y)\,dy$$

**Bayes' rule.** Use it to turn a sensor likelihood into a posterior over the state.

$$p(x \mid y) = \frac{p(y \mid x)\,p(x)}{p(y)}, \qquad p(x \mid y, z) = \frac{p(y \mid x, z)\,p(x \mid z)}{p(y \mid z)}$$

**Expectation, variance, covariance.** Use them to summarize a belief with a few numbers.

$$\mathbb{E}[X] = \int x\,p(x)\,dx, \qquad \mathbb{E}[aX + b] = a\,\mathbb{E}[X] + b$$

$$\text{Var}(X) = \mathbb{E}\left[(X - \mathbb{E}[X])^2\right]$$

$$\text{cov}(X, Y) = \mathbb{E}\left[(X - \mathbb{E}[X])(Y - \mathbb{E}[Y])^{\top}\right] = \mathbb{E}[XY^{\top}] - \mathbb{E}[X]\,\mathbb{E}[Y]^{\top}$$

**General state and measurement models.** They depend on the full history. They are the start point before the Markov property.

$$p(\boldsymbol{x}_t \mid \boldsymbol{x}_{0:t-1}, \boldsymbol{z}_{1:t-1}, \boldsymbol{u}_{1:t}), \qquad p(\boldsymbol{z}_t \mid \boldsymbol{x}_{0:t}, \boldsymbol{z}_{1:t-1}, \boldsymbol{u}_{1:t})$$

**Markov property.** Use it when the state is complete: the state holds all information to predict the future.

$$p(\boldsymbol{x}_t \mid \boldsymbol{x}_{t-1}, \boldsymbol{u}_t) \quad \text{(transition model)}, \qquad p(\boldsymbol{z}_t \mid \boldsymbol{x}_t) \quad \text{(measurement model)}$$

Without control inputs, the model is a hidden Markov model (HMM).

**Belief and predicted belief.** The belief includes $\boldsymbol{z}_t$. The predicted belief does not.

$$\text{bel}(\boldsymbol{x}_t) := p(\boldsymbol{x}_t \mid \boldsymbol{z}_{1:t}, \boldsymbol{u}_{1:t}), \qquad \overline{\text{bel}}(\boldsymbol{x}_t) := p(\boldsymbol{x}_t \mid \boldsymbol{z}_{1:t-1}, \boldsymbol{u}_{1:t})$$

**Bayes filter (Algorithm 1).** Use it as the reference for each state estimator.
Inputs: $\text{bel}(\boldsymbol{x}_{t-1})$, $\boldsymbol{u}_t$, $\boldsymbol{z}_t$. Output: $\text{bel}(\boldsymbol{x}_t)$.

1. Prediction (motion update), for each $\boldsymbol{x}_t$:
   $$\overline{\text{bel}}(\boldsymbol{x}_t) = \int p(\boldsymbol{x}_t \mid \boldsymbol{x}_{t-1}, \boldsymbol{u}_t)\,\text{bel}(\boldsymbol{x}_{t-1})\,d\boldsymbol{x}_{t-1}$$
2. Correction (measurement update), for each $\boldsymbol{x}_t$:
   $$\text{bel}(\boldsymbol{x}_t) = \eta\,p(\boldsymbol{z}_t \mid \boldsymbol{x}_t)\,\overline{\text{bel}}(\boldsymbol{x}_t)$$
3. Return $\text{bel}(\boldsymbol{x}_t)$.

The constant $\eta$ makes the belief integrate to one:

$$\eta = \frac{1}{p(\boldsymbol{z}_t \mid \boldsymbol{z}_{1:t-1}, \boldsymbol{u}_{1:t})}$$

**Derivation in three moves.**

1. Apply Bayes' rule to the belief:
   $$\text{bel}(\boldsymbol{x}_t) = \eta\,p(\boldsymbol{z}_t \mid \boldsymbol{x}_t, \boldsymbol{z}_{1:t-1}, \boldsymbol{u}_{1:t})\,p(\boldsymbol{x}_t \mid \boldsymbol{z}_{1:t-1}, \boldsymbol{u}_{1:t})$$
2. Apply the Markov property to the measurement term: $p(\boldsymbol{z}_t \mid \boldsymbol{x}_t, \boldsymbol{z}_{1:t-1}, \boldsymbol{u}_{1:t}) = p(\boldsymbol{z}_t \mid \boldsymbol{x}_t)$.
3. Apply the law of total probability over $\boldsymbol{x}_{t-1}$ and the Markov property to the predicted belief.

Step 3 also uses one fact: the control $\boldsymbol{u}_t$ does not change the previous state $\boldsymbol{x}_{t-1}$.

**Discrete Bayes filter (Algorithm 2).** Use it for a finite state set $\{x_k\}$ with probabilities $\{p_{k,t}\}$.

1. For each $k$, predict: $\bar{p}_{k,t} = \sum_i p(\boldsymbol{x}_t \mid \boldsymbol{x}_i, \boldsymbol{u}_t)\,p_{i,t-1}$.
2. For each $k$, correct: $p_{k,t} = \eta\,p(\boldsymbol{z}_t \mid \boldsymbol{x}_k)\,\bar{p}_{k,t}$.
3. Return $\{p_{k,t}\}$.

**Hallway example (Example 11.3.1).** One-dimensional position, commanded displacement, range to the next door.

$$\Delta x \sim \mathcal{N}(u_t, 0.1^2), \qquad p(\boldsymbol{z}_t \mid \boldsymbol{x}_t) = \mathcal{N}(\boldsymbol{z}_t;\ \text{true distance}(\boldsymbol{x}_t),\ 0.05^2)$$

Repeated doors make the belief multimodal. More measurements collapse it to one mode.

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| Markov model | The state is complete. Past states and measurements add no predictive power. | An incomplete state (hidden bias, unmodeled delay) makes the filter overconfident. Judgment: this is the usual sim-to-real case. |
| Measurement model $p(\boldsymbol{z}_t \mid \boldsymbol{x}_t)$ | The measurement depends on the current state only. | Correlated sensor errors break the factorization. |
| Prediction step | The control does not change the previous state. | The assumption holds by the time convention of the chapter. |
| Bayes filter, continuous state | The filter can evaluate the integral over the state space. | The integral is often intractable. The filter needs an approximation. |
| Discrete Bayes filter | The state space is finite and small. | The number of states grows fast with the dimension. The sums become too expensive. |
| Single-mode summary | Mean and covariance describe the belief. | Repeating structures give a multimodal belief. The mean then lies between the hypotheses. |
| Independence of sensors | One sensor value gives no information about the other sensor. | Sensors that share a cause are correlated. They are independent only given that cause. |

## Use in Our Project

These chapters target mobile robots. The SO-101 base is fixed, so the robot needs no localization.
The probability tools and the predict-correct cycle transfer. The hallway and map examples do not.

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Complete state, Markov property | The MDP of `SO101PickCube` in `third_party/mujoco_playground/mujoco_playground/tasks/manipulation/pick_cube/task.py`. The policy sees `ee_to_object` and `object_to_goal`. | Check that the observation is a complete state. Judgment: with a control delay it is not; `last_action` restores part of it. |
| Partial observability | `SO101PickCubeVision` in `pick_cube/so101/task.py`. The policy gets joints, end-effector pose and a 16 x 16 wrist image, not the cube position. | Treat this task as a partially observable problem. Read the asymmetric critic group `critic` as the privileged state. |
| Measurement model $p(\boldsymbol{z}_t \mid \boldsymbol{x}_t)$ | The observation noise in `pick_cube/so101/task.py`: bias and step noise on `joint_pos`, `ee_pos`, `ee_orientation`. | Measure the real encoder noise on the arm. Set the simulated ranges from the measured values. |
| Transition model $p(\boldsymbol{x}_t \mid \boldsymbol{x}_{t-1}, \boldsymbol{u}_t)$ | Domain randomization and `control_delay` in the same file sample this distribution. | Read each randomized term as process uncertainty. Widen a term when the real arm leaves the simulated range. |
| Belief $\text{bel}(\boldsymbol{x}_t)$ | Not used directly. PPO, ACT and SmolVLA map observations to actions without an explicit belief. | Judgment: use a belief for the cube position on the real arm if you deploy the state policy there. |
| Bayes' rule with a rare event | A cube detector on the overhead camera. Problem 1 (airport security) is the same calculation. | Compute the posterior of "cube present" from the detector rates before you trust a detection. |
| Conditional independence | Wrist camera and overhead camera both observe the cube. | Fuse the two detections as a product of likelihoods. See [sensor-fusion](sensor-fusion.md). |
| Discrete Bayes filter | Not used directly. The state of the arm is continuous and has more than 6 dimensions. | Use it only as the learning example in `ch11/discrete_bayes.ipynb`. |
| Robot localization | Not used directly. The base frame is fixed and the camera pose comes from calibration. | For a mobile base, continue with [robot-localization](robot-localization.md). |

Second explanation of the same material: Freiburg lectures 05 to 08 in [web_sources](../web_sources.md).
Place in the learning path: stage 5 in [NAVIGATION](../../NAVIGATION.md). Notebook list: [pora-exercises](../pora-exercises.md).

## Exercises

| Notebook or script | What it trains | Suggested order |
|---|---|---|
| Problem 1, Airport Security (by hand, no notebook) | Bayes' rule and the law of total probability with two detectors in series. | 1 |
| `third_party/pora-exercises/ch11/discrete_bayes.ipynb` (complete example, uses `ipywidgets`) | The discrete Bayes filter for the hallway example. You see the belief change with each step. | 2 |

Self-check questions:

1. Which two distributions define a Markov model? Answer: the transition model $p(\boldsymbol{x}_t \mid \boldsymbol{x}_{t-1}, \boldsymbol{u}_t)$ and the measurement model $p(\boldsymbol{z}_t \mid \boldsymbol{x}_t)$.
2. Which step makes the belief wider, and which step makes it sharper? Answer: prediction makes it wider. Correction with an informative measurement makes it sharper.
3. What is the role of $\eta$? Answer: it normalizes the belief so that it integrates or sums to one.
4. Why is the exact Bayes filter not practical? Answer: the integrals are intractable in continuous spaces, and the sums grow with the number of states.
5. Why can the belief stay multimodal in a hallway? Answer: repeating structures give similar readings at several positions until more observations arrive.

## Further Reading

- Thrun, Burgard, Fox (2005), "Probabilistic Robotics": the Bayes filter and its extensions.
- Siegwart, Nourbakhsh, Scaramuzza (2011): probabilistic reasoning and estimation in robotics.
- Maybeck (1982): foundations of estimation.
- Gelb et al. (1974): classical estimation theory for stochastic systems.
- "SLAM Handbook. From Localization and Mapping to Spatial Intelligence": a modern, unified treatment.
