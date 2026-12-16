# Interactive math

## Overview

These 81 [marimo](https://marimo.io) notebooks teach the mathematics under robot learning.
The topics are linear algebra, estimation, mapping, control and reinforcement learning.
More topics are learning from demonstrations, language models, vision-language-action models and one balancing robot.
In each notebook, the formula is the control.
You drag a colored number inside the formula.
A plot and the numbers in the text change at once.

Each notebook follows the Feynman technique: explain, compare, do, observe, teach back, find the gap.

| Part of a notebook | What you do |
|---|---|
| Idea | Read one short paragraph and its formula. |
| Formula widget | Drag a colored number to the left or to the right. The plot and the live numbers below the formula change. |
| **Analogy.** | Compare the idea with a thing that you know. |
| **Do.** | Predict a result. Then drag a number to check your prediction. |
| **Observe.** | Read the live numbers and what they show. |
| Derivation | Open the accordion. Each step names the test that checks it. |
| **Teach back.** | Explain the idea in your own words. Then open the answer. |
| **Gap check.** | Read again the part that you could not explain. |
| Recall | Answer 5 or 6 questions from memory. The recall app asks them again after some days. |

```mermaid
flowchart LR
    I[Idea and formula] --> D[Drag a number in the formula]
    D --> P[Plot and live numbers change]
    P --> T[Analogy, Do, Observe]
    T --> V[Derivation and its test]
    V --> B[Teach back, then Gap check]
    B -->|a gap| I
    B --> R[Recall cards: recall app or Anki]
```

The color of a draggable number gives its role.
The same color has the same role in every notebook and in every plot.

| Color | Role | Examples |
|---|---|---|
| blue `#246bce` | state | mean, position, angle, value, policy parameter |
| orange `#b45b1b` | uncertainty | variance, covariance, noise, error |
| green `#147a68` | data | measurement, observation, reward, sample, target |
| pink `#a23b78` | weight | gain, learning rate, step size, probability, temperature |
| purple `#6f5cbd` | model | discount, horizon, matrix entry, length, threshold, clip range |

| Term | Meaning in this document |
|---|---|
| notebook | One marimo file, for example `robotics/06_kalman_1d.py`. Python runs on your computer or on a server. |
| page | The single-file HTML export of one notebook, for example `pages/robotics/06_kalman_1d.html` after `check.py --wasm`. Python runs in the browser (Pyodide). |
| draggable number | A colored number in a formula. Drag it with the mouse, or click it and type a value. |
| lesson | A folder or file of this repository with the code of the same idea. Each notebook links to its lessons. A page shows such a link as plain text. |
| card | One question and its answer. The function `recall_cards()` of a notebook gives 5 or 6 cards. |
| deck | All cards of all notebooks: `recall/deck.json` and `recall/deck.tsv`. |
| check | One of the 8 checks of `check.py`. |
| `$IMV_DATA` | The folder for large data and Python environments, outside the repository. [`tools/env.sh`](../tools/env.sh) sets it. The default is `~/imv_data`. |

## Core Architecture

```mermaid
flowchart TD
    C[curriculum.json: paths, titles, lesson links, status] --> N[Notebooks: 7 areas]
    N -->|check.py| K[8 checks: PASS or FAIL]
    N -->|check.py --wasm| S[pages: one HTML page for each notebook]
    N -->|recall/build_deck.py| DK[recall/deck.json and recall/deck.tsv]
    DK --> RA[recall/recall.py: the recall app]
    DK --> AN[Anki import]
    C -->|deploy/build_site.py| W[Static web site]
    L[site_links.py: the links of a page] --> S
    L --> W
```

| Path | Content |
|---|---|
| [`foundations/`](foundations/) | 8 notebooks: matrices, rotations, derivatives, Bayes rule, Gaussians, sampling, least squares, entropy. |
| [`robotics/`](robotics/) | 21 notebooks: motion and sensor models, filters, mapping, SLAM, scan matching, LiDAR-inertial odometry, planning, control, MPPI. |
| [`rl/`](rl/) | 11 notebooks: MDPs, value iteration, bandits, TD learning, Q-learning, policy gradients, PPO, soft RL, offline RL, motion tracking rewards. |
| [`learning/`](learning/) | 5 notebooks: imitation learning, action tokens, diffusion and flow matching, success rates, attention. |
| [`linear_algebra/`](linear_algebra/) | 8 notebooks: linear systems, LU, rank and null space, Gram-Schmidt and QR, minimum-norm MPC, regression, root finding, Hessian and optimization. |
| [`math_for_robotics/`](math_for_robotics/) | 9 notebooks: projection theorem, recursive and weighted least squares, QR least squares, Schur complement, minimum-variance estimator, SVD, Newton-Raphson, contraction mapping. |
| [`ballbot/`](ballbot/) | 8 notebooks on one ball-balancing robot: motor and gearbox, motor heat, planar dynamics, omniwheels, IMU tilt, filtering, balance control, steering. |
| `pages/` | One single-file HTML page for each notebook. `check.py --wasm` writes them; they are not in git. |
| [`recall/`](recall/) | The deck builder `build_deck.py`, the deck and the recall app `recall.py`. |
| [`curriculum.json`](curriculum.json) | The notebook list: path, title, formulas, lesson links, status. Other documents link to these paths. |
| [`check.py`](check.py) | The 8 checks of a notebook. |
| [`site_links.py`](site_links.py), [`tests/`](tests/) | The links of a page, and their tests. See [Links on a page](#links-on-a-page). |
| [`AUTHORING.md`](AUTHORING.md) | The rules for a new notebook. Read it before you write or change a notebook. |
| [`install_env.sh`](install_env.sh), [`requirements.lock.txt`](requirements.lock.txt) | The Python environment for the checks and for the server. |

### Notebook map

The status `done` in `curriculum.json` tells that all 8 checks pass.
On 2026-12-09, all 71 notebooks have the status `done`.

#### Foundations (`foundations/`)

| No. | Notebook | Lesson in this repository |
|---|---|---|
| 01 | [Matrices as maps: determinant, eigenvectors, singular values](foundations/01_linear_maps.py) | [`mobile_robotics/sheet01_transforms/`](../mobile_robotics/sheet01_transforms/), [`mobile_robotics/sheet10_icp/`](../mobile_robotics/sheet10_icp/) |
| 02 | [Rotations and homogeneous transforms](foundations/02_rotations_transforms.py) | [`mobile_robotics/sheet01_transforms/`](../mobile_robotics/sheet01_transforms/), `pora_solutions/ch14/slam_utils.py` |
| 03 | [Derivatives, Jacobians and linearization](foundations/03_derivatives_jacobians.py) | [`mobile_robotics/sheet07_ekf/`](../mobile_robotics/sheet07_ekf/) |
| 04 | [Bayes rule and base rates](foundations/04_bayes_rule.py) | [`mobile_robotics/sheet03_bayes/`](../mobile_robotics/sheet03_bayes/) |
| 05 | [Gaussians in 1D and 2D](foundations/05_gaussians.py) | [`mobile_robotics/sheet07_ekf/`](../mobile_robotics/sheet07_ekf/), [`fundamentals/closed_loop/kalman.py`](../fundamentals/closed_loop/kalman.py) |
| 06 | [Sampling and Monte Carlo](foundations/06_sampling_monte_carlo.py) | [`mobile_robotics/sheet00_setup/`](../mobile_robotics/sheet00_setup/), [`mobile_robotics/sheet04_sampling_motion/`](../mobile_robotics/sheet04_sampling_motion/), [`fundamentals/mcl/`](../fundamentals/mcl/) |
| 07 | [Least squares, Gauss-Newton and gradient descent](foundations/07_least_squares.py) | [`mobile_robotics/lecture16_graph_slam/`](../mobile_robotics/lecture16_graph_slam/), [`mobile_robotics/sheet10_icp/`](../mobile_robotics/sheet10_icp/) |
| 08 | [Entropy, cross-entropy and KL divergence](foundations/08_entropy_kl.py) | `reinforcement_learning/README.md` |

#### Robotics (`robotics/`)

| No. | Notebook | Lesson in this repository |
|---|---|---|
| 01 | [Differential drive and the instantaneous centre of curvature](robotics/01_differential_drive.py) | [`mobile_robotics/sheet02_locomotion/`](../mobile_robotics/sheet02_locomotion/) |
| 02 | [Arm kinematics: forward kinematics, Jacobian, damped least squares](robotics/02_arm_kinematics.py) | `robot_control_mdps/`, [`vla/tutorials/01_urdf_anatomy_and_reach.py`](../vla/tutorials/01_urdf_anatomy_and_reach.py) |
| 03 | [The odometry motion model and its sample cloud](robotics/03_odometry_motion_model.py) | [`mobile_robotics/sheet04_sampling_motion/`](../mobile_robotics/sheet04_sampling_motion/), [`fundamentals/mcl/motion.py`](../fundamentals/mcl/motion.py) |
| 04 | [The beam sensor model and the likelihood field](robotics/04_beam_sensor_model.py) | [`mobile_robotics/sheet05_sensor_models/`](../mobile_robotics/sheet05_sensor_models/), [`fundamentals/mcl/sensor_models.py`](../fundamentals/mcl/sensor_models.py) |
| 05 | [The histogram (discrete Bayes) filter](robotics/05_histogram_filter.py) | [`mobile_robotics/sheet06_discrete_pf/`](../mobile_robotics/sheet06_discrete_pf/) |
| 06 | [Kalman filter in one dimension](robotics/06_kalman_1d.py) | [`mobile_robotics/sheet07_ekf/`](../mobile_robotics/sheet07_ekf/), `pora_solutions/_notes/ch12-kalman-filter.md`, [`fundamentals/closed_loop/kalman.py`](../fundamentals/closed_loop/kalman.py) |
| 07 | [EKF linearization against Monte Carlo and the unscented transform](robotics/07_ekf_linearization.py) | [`mobile_robotics/sheet07_ekf/`](../mobile_robotics/sheet07_ekf/) |
| 08 | [Particle filter: weights, resampling, effective sample size](robotics/08_particle_filter.py) | [`mobile_robotics/sheet06_discrete_pf/`](../mobile_robotics/sheet06_discrete_pf/), [`fundamentals/mcl/resampling.py`](../fundamentals/mcl/resampling.py) |
| 09 | [Occupancy grid mapping in log odds](robotics/09_occupancy_grid.py) | [`mobile_robotics/sheet08_mapping/`](../mobile_robotics/sheet08_mapping/) |
| 10 | [Landmark SLAM: correlations in EKF-SLAM and the Rao-Blackwellized factorization](robotics/10_slam_landmarks.py) | [`mobile_robotics/sheet09_fastslam/`](../mobile_robotics/sheet09_fastslam/), [`fundamentals/landmark_slam/`](../fundamentals/landmark_slam/) |
| 11 | [Pose-graph SLAM as least squares](robotics/11_pose_graph.py) | [`mobile_robotics/lecture16_graph_slam/`](../mobile_robotics/lecture16_graph_slam/) |
| 12 | [ICP and the SVD alignment](robotics/12_icp_procrustes.py) | [`mobile_robotics/sheet10_icp/`](../mobile_robotics/sheet10_icp/) |
| 13 | [Dijkstra, A* and weighted A*](robotics/13_path_planning.py) | [`mobile_robotics/sheet11_planning/`](../mobile_robotics/sheet11_planning/), `pora_solutions/ch04/exercises/a_star.py` |
| 14 | [PID control: the three terms and the step response](robotics/14_pid_control.py) | [`fundamentals/closed_loop/README.md`](../fundamentals/closed_loop/README.md) |
| 15 | [LQR: cost weights, the Riccati equation and the closed loop](robotics/15_lqr.py) | [`fundamentals/closed_loop/README.md`](../fundamentals/closed_loop/README.md) |
| 16 | [Model predictive control: horizon and input limits](robotics/16_mpc.py) | [`fundamentals/closed_loop/README.md`](../fundamentals/closed_loop/README.md) |
| 17 | [Pendulum dynamics: energy, equilibria and linearization](robotics/17_pendulum_dynamics.py) | `robot_control_mdps/` |
| 18 | [Ergodic coverage: the Fourier metric](robotics/18_ergodic_coverage.py) | [`fundamentals/ergodic_control/README.md`](../fundamentals/ergodic_control/README.md) |
| 19 | [MPPI: control by weighted random rollouts](robotics/19_mppi.py) | [`fundamentals/mppi/README.md`](../fundamentals/mppi/README.md) |
| 20 | [The linear solve of MPC: Schur complement and preconditioned CG](robotics/20_pcg_mpc.py) | [`fundamentals/gpu_mpc/README.md`](../fundamentals/gpu_mpc/README.md) |
| 21 | [LiDAR-inertial odometry: IMU drift, point-to-plane updates, degeneracy](robotics/21_lidar_inertial_odometry.py) | [`integrations/plain_slam/README.md`](../integrations/plain_slam/README.md) |
| 22 | [Which camera motion shows the focal length](robotics/22_focal_from_motion.py) | [`integrations/vipe/README.md`](../integrations/vipe/README.md) |

#### Reinforcement learning (`rl/`)

| No. | Notebook | Lesson in this repository |
|---|---|---|
| 01 | [Markov decision processes and the Bellman equation](rl/01_mdp_bellman.py) | `reinforcement_learning/exercises/ex1_mdp.py` |
| 02 | [Value iteration and policy iteration: the contraction](rl/02_value_iteration.py) | `reinforcement_learning/exercises/ex1_mdp.py` |
| 03 | [Bandits: epsilon-greedy, UCB and regret](rl/03_bandits_exploration.py) | `reinforcement_learning/README.md` |
| 04 | [Temporal-difference learning against Monte Carlo](rl/04_td_learning.py) | `reinforcement_learning/exercises/` |
| 05 | [Q-learning and the maximization bias](rl/05_q_learning_double_q.py) | `reinforcement_learning/exercises/` |
| 06 | [Policy gradient, REINFORCE and the baseline](rl/06_policy_gradient.py) | `reinforcement_learning/README.md` |
| 07 | [Generalized advantage estimation](rl/07_gae.py) | `reinforcement_learning/exercises/ex3_ppo.py` |
| 08 | [PPO: the clipped objective](rl/08_ppo_clip.py) | `reinforcement_learning/exercises/ex3_ppo.py` |
| 09 | [Entropy-regularized RL and the SAC temperature](rl/09_soft_rl_entropy.py) | `reinforcement_learning/README.md` |
| 10 | [Offline RL: distribution shift and conservative values](rl/10_offline_rl.py) | [`reinforcement_learning/offline_rl/README.md`](../reinforcement_learning/offline_rl/README.md) |
| 11 | [Motion tracking rewards and multi-critic advantages (HALO)](rl/11_tracking_rewards_multi_critic.py) | [`integrations/asimov_1/README.md`](../integrations/asimov_1/README.md) |
| 12 | [Offline actor-critic: three answers to actions that the data never shows](rl/12_offline_actor_critic.py) | [`reinforcement_learning/offline_actor_critic/README.md`](../reinforcement_learning/offline_actor_critic/README.md) |
| 13 | [Offline to online: the unlearning dip, action chunks and the best of N draws](rl/13_offline_to_online.py) | [`reinforcement_learning/offline_to_online/README.md`](../reinforcement_learning/offline_to_online/README.md) |
| 14 | [Language-model agents: a critic for each turn, or one score for the episode](rl/14_llm_agent_rl.py) | [`reinforcement_learning/llm_agent_rl/README.md`](../reinforcement_learning/llm_agent_rl/README.md) |

#### Robot learning (`learning/`)

| No. | Notebook | Lesson in this repository |
|---|---|---|
| 01 | [Imitation learning: compounding error of behavior cloning and DAgger](learning/01_compounding_error.py) | [`imitation_learning/tutorials/icml2018_il/`](../imitation_learning/tutorials/icml2018_il/) |
| 02 | [Action tokenization: bins and the DCT](learning/02_action_tokenization.py) | [`vla/README.md`](../vla/README.md), [`vla/tools/oxe_action_tokens.py`](../vla/tools/oxe_action_tokens.py) |
| 03 | [Diffusion and flow matching for actions](learning/03_diffusion_flow.py) | [`vla/README.md`](../vla/README.md) |
| 04 | [Success rates and their error bars](learning/04_success_rate_intervals.py) | [`vla/libero_eval/README.md`](../vla/libero_eval/README.md), [`vla/vla_lab/benchmark_stats.py`](../vla/vla_lab/benchmark_stats.py) |
| 05 | [Scaled dot-product attention](learning/05_attention.py) | [`vla/README.md`](../vla/README.md) |

#### LLM post-training (`post_training/`)

The notebooks carry the theory of the lesson [LLM post-training on your own GPUs](../reinforcement_learning/post_training/README.md). Its tests compare the functions of the notebooks with PyTorch.

| No. | Notebook | Lesson in this repository |
|---|---|---|
| 01 | [Supervised fine-tuning: the loss mask and next-token cross-entropy](post_training/01_sft_masked_cross_entropy.py) | [`reinforcement_learning/post_training/README.md`](../reinforcement_learning/post_training/README.md), [`reinforcement_learning/post_training/losses.py`](../reinforcement_learning/post_training/losses.py) |
| 02 | [LoRA: a low-rank correction of frozen weights](post_training/02_lora.py) | [`reinforcement_learning/post_training/README.md`](../reinforcement_learning/post_training/README.md), [`reinforcement_learning/post_training/local_session.py`](../reinforcement_learning/post_training/local_session.py) |
| 03 | [DPO: the preference margin and a custom loss in two passes](post_training/03_dpo_preference_margin.py) | [`reinforcement_learning/post_training/README.md`](../reinforcement_learning/post_training/README.md), [`reinforcement_learning/post_training/losses.py`](../reinforcement_learning/post_training/losses.py) |
| 04 | [GRPO: the group mean as baseline, and groups without a signal](post_training/04_grpo_group_advantage.py) | [`reinforcement_learning/post_training/README.md`](../reinforcement_learning/post_training/README.md), [`reinforcement_learning/llm_agent_rl/README.md`](../reinforcement_learning/llm_agent_rl/README.md) |
| 05 | [One ratio, six policy losses: PPO, GRPO, CISPO, DRO, DPPO and importance sampling](post_training/05_policy_loss_variants.py) | [`reinforcement_learning/post_training/README.md`](../reinforcement_learning/post_training/README.md), [`reinforcement_learning/post_training/losses.py`](../reinforcement_learning/post_training/losses.py) |
| 06 | [Distillation: forward KL, reverse KL and the per-token teacher signal](post_training/06_distillation_kl.py) | [`reinforcement_learning/post_training/README.md`](../reinforcement_learning/post_training/README.md), [`reinforcement_learning/post_training/losses.py`](../reinforcement_learning/post_training/losses.py) |
| 07 | [Multi-turn episodes, stale policies and the price of waiting](post_training/07_multi_turn_stale_policies.py) | [`reinforcement_learning/post_training/README.md`](../reinforcement_learning/post_training/README.md), [`reinforcement_learning/post_training/losses.py`](../reinforcement_learning/post_training/losses.py) |
| 08 | [Sampling temperature: a push that comes from the length of the answers](post_training/08_sampling_temperature.py) | [`reinforcement_learning/post_training/README.md`](../reinforcement_learning/post_training/README.md), [`reinforcement_learning/post_training/local_session.py`](../reinforcement_learning/post_training/local_session.py) |

#### Vision-language-action models (`vla/`)

The notebooks explain the three models of [openpi](https://github.com/Physical-Intelligence/openpi): pi0, pi0-FAST and pi0.5.

| No. | Notebook | Lesson in this repository |
|---|---|---|
| 01 | [pi0: an action chunk as a flow from noise](vla/01_pi0_flow_policy.py) | [`integrations/openpi/README.md`](../integrations/openpi/README.md), [`integrations/openpi/tiny_pi.py`](../integrations/openpi/tiny_pi.py), [`fundamentals/flow_matching/README.md`](../fundamentals/flow_matching/README.md) |
| 02 | [pi0-FAST: an action chunk as a short sentence](vla/02_pi0_fast_tokens.py) | [`integrations/openpi/README.md`](../integrations/openpi/README.md) |
| 03 | [pi0.5: time in the norm layers, and knowledge insulation](vla/03_pi05_knowledge_insulation.py) | [`integrations/openpi/README.md`](../integrations/openpi/README.md), [`integrations/openpi/tiny_pi.py`](../integrations/openpi/tiny_pi.py) |

#### Linear algebra (`linear_algebra/`)

The topics follow ROB 101 "Computational Linear Algebra" of Michigan Robotics ([course repository](https://github.com/michiganrobotics/rob101), GPL-3.0). The text, the code and the figures are ours.

| No. | Notebook | Lesson in this repository |
|---|---|---|
| 01 | [Linear systems and triangular solves](linear_algebra/01_linear_systems.py) | [`fundamentals/gpu_mpc/`](../fundamentals/gpu_mpc/) |
| 02 | [LU factorization: peeling, pivoting and the cost of a solve](linear_algebra/02_lu_factorization.py) | [`fundamentals/gpu_mpc/`](../fundamentals/gpu_mpc/) |
| 03 | [Linear independence, rank and null space](linear_algebra/03_rank_null_space.py) | `imitation_learning/robosplat/kinematics.py` |
| 04 | [Gram-Schmidt and QR: orthonormal vectors in floating point](linear_algebra/04_gram_schmidt_qr.py) | [`mobile_robotics/sheet10_icp/`](../mobile_robotics/sheet10_icp/) |
| 05 | [Minimum-norm solutions: from motor currents to a balancing robot](linear_algebra/05_minimum_norm_mpc.py) | [`fundamentals/closed_loop/mpc.py`](../fundamentals/closed_loop/mpc.py), `imitation_learning/robosplat/kinematics.py` |
| 06 | [Regression with basis functions: a terrain profile from sparse LiDAR](linear_algebra/06_regression_basis_functions.py) | [`integrations/vipe/depth_align.py`](../integrations/vipe/depth_align.py) |
| 07 | [Root finding: bisection, Newton, and closing a linkage](linear_algebra/07_root_finding.py) | `imitation_learning/robosplat/kinematics.py`, [`integrations/vipe/ba.py`](../integrations/vipe/ba.py) |
| 08 | [The Hessian and the margin: what optimization finds](linear_algebra/08_hessian_optimization.py) | [`mobile_robotics/sheet02_locomotion/`](../mobile_robotics/sheet02_locomotion/), [`integrations/vipe/ba.py`](../integrations/vipe/ba.py) |

#### Math for robotics (`math_for_robotics/`)

The topics follow ROB 501 "Mathematics for Robotics" of Michigan Robotics ([course repository](https://github.com/michiganrobotics/rob501), GPL-3.0). The text, the code and the figures are ours.

| No. | Notebook | Lesson in this repository |
|---|---|---|
| 01 | [The projection theorem: best approximation in any inner product space](math_for_robotics/01_projection_theorem.py) | [`fundamentals/ergodic_control/metric.py`](../fundamentals/ergodic_control/metric.py) |
| 02 | [Recursive least squares and the forgetting factor](math_for_robotics/02_recursive_least_squares.py) | [`integrations/real2worlds2real/calibration.py`](../integrations/real2worlds2real/calibration.py) |
| 03 | [Weighted least squares and BLUE: trust each sensor by its noise](math_for_robotics/03_blue_weighted_least_squares.py) | [`mobile_robotics/lecture16_graph_slam/solution.py`](../mobile_robotics/lecture16_graph_slam/solution.py) |
| 04 | [Least squares by QR: never square the condition number](math_for_robotics/04_qr_least_squares.py) | [`integrations/vipe/depth_align.py`](../integrations/vipe/depth_align.py) |
| 05 | [Schur complements: positive definite blocks and Gaussian conditioning](math_for_robotics/05_schur_complement.py) | [`fundamentals/landmark_slam/ekf_slam.py`](../fundamentals/landmark_slam/ekf_slam.py), [`integrations/vipe/ba.py`](../integrations/vipe/ba.py), [`fundamentals/gpu_mpc/schur.py`](../fundamentals/gpu_mpc/schur.py) |
| 06 | [The minimum variance estimator: projection with <u, v> = E[uv]](math_for_robotics/06_minimum_variance_estimator.py) | [`fundamentals/landmark_slam/ekf_slam.py`](../fundamentals/landmark_slam/ekf_slam.py) |
| 07 | [The SVD: best low-rank fits and the distance to a singular matrix](math_for_robotics/07_svd_low_rank.py) | [`fundamentals/lidar_inertial_odometry/voxel_map.py`](../fundamentals/lidar_inertial_odometry/voxel_map.py), [`integrations/drone_mujoco/splat/align.py`](../integrations/drone_mujoco/splat/align.py) |
| 08 | [Newton-Raphson: fast near the root, risky far from it](math_for_robotics/08_newton_raphson.py) | [`mobile_robotics/lecture16_graph_slam/solution.py`](../mobile_robotics/lecture16_graph_slam/solution.py) |
| 09 | [Contraction mappings: when an iteration must converge](math_for_robotics/09_contraction_mapping.py) | [`fundamentals/mujoco_basics/tests/test_mujoco_basics.py`](../fundamentals/mujoco_basics/tests/test_mujoco_basics.py) |

#### Ballbot (`ballbot/`)

The topics follow ROB 311 "How to Build Robots and Make Them Move" of Michigan Robotics ([course repository](https://github.com/michiganrobotics/rob311), GPL-3.0). The text, the code and the figures are ours.

| No. | Notebook | Lesson in this repository |
|---|---|---|
| 01 | [Motor and gearbox: the torque-speed line, power and the gear ratio](ballbot/01_motor_gearbox.py) | [`integrations/asimov_1/README.md`](../integrations/asimov_1/README.md), [`integrations/asimov_1/actuators.py`](../integrations/asimov_1/actuators.py) |
| 02 | [Motor heat: two time constants, continuous and peak current](ballbot/02_motor_heat.py) | [`integrations/asimov_1/README.md`](../integrations/asimov_1/README.md) |
| 03 | [The planar ball-bot: Lagrange equations, linearization and the unstable pole](ballbot/03_planar_dynamics.py) | [`interactive_math/robotics/15_lqr.py`](../interactive_math/robotics/15_lqr.py), [`interactive_math/robotics/17_pendulum_dynamics.py`](../interactive_math/robotics/17_pendulum_dynamics.py) |
| 04 | [Omni-wheel kinematics: three wheels, one ball](ballbot/04_omniwheel_kinematics.py) | [`interactive_math/foundations/03_derivatives_jacobians.py`](../interactive_math/foundations/03_derivatives_jacobians.py), [`interactive_math/robotics/01_differential_drive.py`](../interactive_math/robotics/01_differential_drive.py) |
| 05 | [IMU tilt: what the accelerometer and the gyro really measure](ballbot/05_imu_tilt.py) | [`interactive_math/robotics/06_kalman_1d.py`](../interactive_math/robotics/06_kalman_1d.py), [`interactive_math/robotics/21_lidar_inertial_odometry.py`](../interactive_math/robotics/21_lidar_inertial_odometry.py) |
| 06 | [Filtering: moving average, low-pass and the complementary filter](ballbot/06_filtering.py) | [`fundamentals/closed_loop/kalman.py`](../fundamentals/closed_loop/kalman.py), [`interactive_math/robotics/06_kalman_1d.py`](../interactive_math/robotics/06_kalman_1d.py) |
| 07 | [Balance control: a PD loop on the tilt, its drift, delay and duty limit](ballbot/07_balance_control.py) | [`fundamentals/closed_loop/pid.py`](../fundamentals/closed_loop/pid.py), [`interactive_math/robotics/14_pid_control.py`](../interactive_math/robotics/14_pid_control.py), [`interactive_math/robotics/15_lqr.py`](../interactive_math/robotics/15_lqr.py) |
| 08 | [Steering: speed loop, the course rules and a square path](ballbot/08_steering.py) | [`fundamentals/closed_loop/README.md`](../fundamentals/closed_loop/README.md), [`interactive_math/robotics/16_mpc.py`](../interactive_math/robotics/16_mpc.py) |

## Prerequisites

| Item | For | Value |
|---|---|---|
| Browser | all ways | A browser with WebAssembly. We tested headless Chrome 155. |
| Internet | way 1, way 2 | A page loads the marimo 0.26.0 front end from `cdn.jsdelivr.net`, then Pyodide and the Python packages. `uvx` gets its packages from PyPI. |
| uv | way 2 | Install uv: <https://docs.astral.sh/uv/>. |
| pixi | way 3, checks | Install pixi: <https://pixi.sh>. `install_env.sh` runs `pixi exec uv`. |
| Python environment | way 3, checks | `bash interactive_math/install_env.sh` builds `$IMV_DATA/interactive_math/venv`. The versions are in `requirements.lock.txt`: marimo 0.26.0, wigglystuff 0.6.2, Playwright and uv. |
| Headless Chrome | checks `drag` and `wasm` | `check.py` starts the browser at `~/.local/share/iris/chrome`. We used Chrome 155 (`chrome-headless-shell`). |
| STE linter | check `prose` | `check.py` runs `~/.agents/skills/writing-ste100/scripts/ste_lint.py`. This repository does not hold the linter. |

## Quickstart

Run each command from the repository root.
Each way opens the same notebook: the Kalman filter in one dimension.

### Way 1: open a page in a browser

This way needs no Python.
The build of the web site makes 46 pages.
On 2026-12-08, the web site https://intelligentmachinevision.xyz served all 46. Open a page there, or open a local file:

1. Open the page:

   ```bash
   xdg-open interactive_math/pages/robotics/06_kalman_1d.html
   ```

   On macOS, use `open` in place of `xdg-open`.
2. Wait until the formulas show colored numbers. In our test, a page needed 23 to 40 s in headless Chrome.
3. Drag a colored number to the left or to the right.

### Way 2: run a notebook with uv

1. Start the notebook:

   ```bash
   uvx marimo run --sandbox interactive_math/robotics/06_kalman_1d.py
   ```

   uv makes a temporary environment from the header of the notebook (PEP 723): marimo, wigglystuff 0.6.2 and numpy.
   Then marimo opens the notebook in your browser.
2. Stop the server with Ctrl+C.

### Way 3: run a notebook on a cluster node

Use this way when the repository and the Python environment are on a cluster.

1. On a login node, build the environment once:

   ```bash
   bash interactive_math/install_env.sh
   ```

2. Get a shell on a compute node, for example with an interactive Slurm job.
3. On the compute node, start the server:

   ```bash
   IM=${IMV_DATA:-$HOME/imv_data}/interactive_math
   "$IM/venv/bin/marimo" run --no-sandbox --headless --token --port 2718 interactive_math/robotics/06_kalman_1d.py
   ```

   marimo prints a URL with an access token: `http://localhost:2718?access_token=...`.
4. On the laptop, open the tunnel.
   Set `CLUSTER_USER` to your user name on the cluster.
   Set `NODE` to the name that `hostname -f` prints on the compute node.
   Set `JUMP` to a login node that your laptop can reach. The values below are examples.

   ```bash
   CLUSTER_USER=alice
   NODE=node-1.example.org
   JUMP=login.example.org
   ssh -N -o ExitOnForwardFailure=yes -L 2718:localhost:2718 -J "$CLUSTER_USER@$JUMP" "$CLUSTER_USER@$NODE"
   ```

5. On the laptop, open the URL that marimo printed.
6. Stop the tunnel with Ctrl+C.
7. Stop the server with Ctrl+C.

Other users of a compute node can reach its local ports.
The flag `--token` keeps them out: without the token, marimo shows its login page.
The flag `--no-sandbox` stops a question about a sandbox, because the environment of step 1 has all packages.
We tested the command of step 3 and the URL of step 5 on a cluster node with headless Chrome.
[`perception/object_map/README.md`](../perception/object_map/README.md), section 9.4, reports tests of the same tunnel between cluster nodes.

### Way 4: run a notebook on Kaggle

Each notebook has a Kaggle copy, for example https://www.kaggle.com/code/aytacozkan/kalman-filter-in-one-dimension.
Click **Copy & Edit**, then **Run All**. Change a `"value"` of a formula cell and run the cells below it.
The slider under `play(...)` works on the static page too.
[`kaggle/README.md`](kaggle/README.md) describes the converter, the shim and the proof of each run.

### Way 5: run a notebook in a GitHub Codespace

A Codespace is a Linux computer of GitHub with this repository already cloned. Your computer needs only a browser.

1. Open https://codespaces.new/anatolicvs/intelligentmachinevision?quickstart=1 and click **Create codespace**.
2. Wait until the terminal shows the line `[setup] done`. In two tests of the same image, the setup needed 65 and 90 s.
   Then open a new terminal: it has `marimo` on `PATH`.
3. Start the notebook:

   ```bash
   marimo edit interactive_math/robotics/06_kalman_1d.py --headless --port 2718
   ```

4. Open the page that VS Code offers for port 2718.

[`../.devcontainer/README.md`](../.devcontainer/README.md) describes the setup, its limits and its test.

## API/Interface

### A notebook as a Python file

A notebook is a Python file. You can run its tests or all its cells without a browser.

```bash
IM=${IMV_DATA:-$HOME/imv_data}/interactive_math
"$IM/venv/bin/python" -m pytest -q interactive_math/robotics/06_kalman_1d.py
"$IM/venv/bin/python" interactive_math/robotics/06_kalman_1d.py
```

The first command runs the `test_*` functions of the notebook: `6 passed` for this notebook.
The second command runs all cells and ends with exit status 0.
To write or change a notebook, follow [`AUTHORING.md`](AUTHORING.md).

### Recall app

The recall app asks the cards of all notebooks again, on a schedule.

```bash
IM=${IMV_DATA:-$HOME/imv_data}/interactive_math
"$IM/venv/bin/marimo" run --no-sandbox interactive_math/recall/recall.py
```

| Item | Value |
|---|---|
| Cards | `recall/deck.json`: 298 cards from 46 notebooks. |
| Schedule | 5 boxes. A known card moves up one box. It comes back after 2, 4, 8, then 16 days. A missed card goes back to box 1 and comes back the next day. |
| Progress | `~/.interactive_math/recall_state.json`, outside the repository. |

Run the 4 tests of the schedule:

```bash
IM=${IMV_DATA:-$HOME/imv_data}/interactive_math
"$IM/venv/bin/python" -m pytest -q interactive_math/recall/recall.py
```

After a change of `recall_cards()` in a notebook, build the deck again:

```bash
IM=${IMV_DATA:-$HOME/imv_data}/interactive_math
"$IM/venv/bin/python" interactive_math/recall/build_deck.py
```

The script prints `298 cards from 46 notebooks` and writes `recall/deck.json` and `recall/deck.tsv`.
The id of a card comes from its notebook path and its question.
Thus the recall app keeps the progress of a card when its question stays the same.

### Anki deck

`recall/deck.tsv` holds the same 268 cards for [Anki](https://apps.ankiweb.net).

1. In Anki, select File, then Import.
2. Select `interactive_math/recall/deck.tsv`.
3. Select Import.

The first 3 lines set three import options: tab separator, HTML fields, tags in column 3.
Anki 2.1.54 or newer reads these lines ([Anki manual, File Headers](https://docs.ankiweb.net/importing/text-files.html#file-headers)).
Each card has the tag of its notebook, for example `interactive_math::robotics::06_kalman_1d`.

### Checks

Check one notebook:

```bash
IM=${IMV_DATA:-$HOME/imv_data}/interactive_math
"$IM/venv/bin/python" interactive_math/check.py --drag --wasm interactive_math/robotics/06_kalman_1d.py
```

Check all notebooks:

```bash
IM=${IMV_DATA:-$HOME/imv_data}/interactive_math
"$IM/venv/bin/python" interactive_math/check.py --drag --wasm interactive_math/
```

`check.py` takes each file with a line `app = marimo.App(` as a notebook. It skips `pages/`, `recall/` and its own file.

| Check | Option | The check passes when |
|---|---|---|
| `script` | none | `python NOTEBOOK.py` runs all cells without an error. |
| `lint` | none | `marimo check NOTEBOOK.py` finds nothing. |
| `tests` | none | pytest finds 3 or more test functions in the notebook, and all pass. |
| `structure` | none | The notebook has a formula widget, the 5 Feynman labels and 3 or more recall cards. |
| `labels` | none | The text has no meta label from the forbidden list of `check.py`. |
| `prose` | none | The STE linter finds no sentence over 20 words in the text of the notebook. |
| `drag` | `--drag` | In headless Chrome, each draggable number changes an output outside its formula. No formula overflows its box. The browser console shows no error. The log of the marimo server has no `Traceback` and no `RuntimeWarning`. |
| `wasm` | `--wasm` | The page loads in headless Chrome, and a drag changes an output. `check.py` writes the page to `pages/AREA/NAME.html`. The page runs a copy of the notebook with the links of a page. |

| Output | Value |
|---|---|
| One line for each check | `PASS` or `FAIL`, the notebook, the check and a detail. |
| Exit status | 0 when all checks pass, 1 when one check fails. |
| `--json FILE` | Writes all results to `FILE`. |
| Screenshot | `$IMV_DATA/interactive_math/screens/AREA__NAME.png`, from the `drag` check. It shows the whole notebook. |

| Limit | What to do |
|---|---|
| The probes do not see overlaps or small plot text. | Look at the screenshot. |
| The clipping probe runs once, with the start values. A number with more digits after a drag can still overflow. | Drag each number to its longest value, then look at the formula. |

### Links on a page

A notebook links its lessons with relative paths, for example `../../mobile_robotics/sheet07_ekf/README.md`.
A page is one HTML file without the repository around it, so such a link gives a 404 there.
`site_links.py` changes the links in the copy of the notebook that the export reads:

| Link in the notebook | On the page |
|---|---|
| to another notebook of `curriculum.json`, for example `15_lqr.py` | a link to its page: `15_lqr.html` |
| to another file of the repository | the label as plain text |
| with a scheme (`https://...`) or to an anchor (`#...`) | no change |

`check.py --wasm` and the build of the web site use this copy.
Both stop when the copy still holds a link that a page cannot serve.
Run the tests of these rules:

```bash
IM=${IMV_DATA:-$HOME/imv_data}/interactive_math
"$IM/venv/bin/python" -m pytest -q -p no:cacheprovider interactive_math/tests
```

## Verification

The results below come from `check.py --drag --wasm`, with one run for each notebook, on 2026-11-30.
The other rows name their command.

| Check | Command or evidence | Result (2026-11-30) |
|---|---|---|
| 8 checks of each notebook | `check.py --drag --wasm NOTEBOOK.py` | 41 of 41 notebooks pass all 8 checks. |
| Tests in the notebooks | check `tests` | 612 tests pass: 6 to 25 for each notebook. |
| Text of the notebooks | check `prose` | 0 sentences over 20 words, 0 passive, 0 filler in each of the 41 notebooks. |
| Draggable numbers | check `drag` | 369 of 369 numbers change an output outside their formula. No formula overflows its box. 0 console errors. |
| Pages | check `wasm` | 41 pages of 79 to 258 KiB, 7.6 MiB in total. Each page loaded in 23 to 40 s, and a drag changed an output. |
| Pages are current | A new `marimo export html-wasm` of each notebook, compared byte for byte with `pages/` | 41 of 41 are identical. |
| Server log, whole screenshots | `check.py --drag interactive_math/`, a second run with the server-log rule | 41 of 41 notebooks pass 7 checks. The server logs show 0 tracebacks and 0 RuntimeWarnings. The 41 screenshots are 4,500 to 6,660 px tall. |
| Recall deck | `recall/build_deck.py` | 245 cards from 41 notebooks: 5 or 6 for each notebook. |
| Recall app | `pytest interactive_math/recall/recall.py`, then the app in headless Chrome | 4 tests pass. The app shows "245 cards are due today, of 245 cards in the deck". |
| Way 2 | `uvx marimo run --sandbox --headless` with an empty uv cache | The server answered after 23 s with marimo 0.26.0. The page showed the draggable numbers and 0 page errors. |
| Way 3, steps 3 and 5 | `marimo run --no-sandbox --headless --token` on a cluster node | The printed URL showed the notebook. Without the token, marimo sent the browser to `/auth/login`. |

On 2026-12-08, we checked the link rules of a page and the web site:

| Check | Command or evidence | Result (2026-12-08) |
|---|---|---|
| Link rules | `pytest interactive_math/tests` | 54 tests pass. Each of the 41 copies holds no repository link and is valid Python. |
| 7 checks of each notebook, pages written again | `check.py --wasm NOTEBOOK.py` | 41 of 41 notebooks pass all 7 checks. 612 tests pass. Each page loaded in 21 to 26 s. 369 of 369 numbers change an output on the pages. |
| Web site in headless Chrome | `deploy/tests/test_browser.py` with `IM_PAGES=all`, local nginx with the real rules | 41 of 41 pages load Python in 17 to 23 s, and a drag changes an output. 14 links between pages, 0 dead. 0 policy violations, 0 page errors. |
| Live web site, Cloud Run revision 00004 | `deploy/tests/test_browser.py` with `IM_BASE_URL=https://intelligentmachinevision.xyz` and `IM_PAGES=all`; `deploy/tests/check_http.sh` | On 2026-12-08, 46 of 46 pages loaded, and a drag changed an output on each. The page tests took 17 min 17 s. `check_http.sh` passed all checks. |
| HTTP rules | `deploy/tests/check_http.sh` on the local nginx | 57 of 57 checks pass. |
| Live site | `deploy/deploy.sh` to Cloud Run, then `check_http.sh https://intelligentmachinevision.xyz` | https://intelligentmachinevision.xyz serves the 41 pages. 57 of 57 checks pass on the domain and on the Cloud Run address. `version.json`: content `20b2d6a97bf63eab`, 41 notebooks. `deploy/tests/test_browser.py` with `IM_PAGES=all` on the domain: 5 of 5 tests pass. 41 of 41 pages load in 16.8 to 22.8 s and react to a drag. The 14 page links open, with 0 dead links, 0 CSP violations and 0 page errors. |

Later on 2026-12-08, 4 new notebooks made 45. We ran the checks again on all 45 notebooks:

| Check | Command or evidence | Result (2026-12-08, 45 notebooks) |
|---|---|---|
| 8 checks of each notebook | `check.py --drag --wasm interactive_math/`, one run of 1 h 46 min | 45 of 45 notebooks pass all 8 checks. |
| Tests in the notebooks | check `tests` | 658 tests pass: 6 to 25 for each notebook. |
| Text of the notebooks | check `prose` | 0 sentences over 20 words in each of the 45 notebooks. The linter also flags 5 passive forms and 4 filler words in 7 older notebooks. The check fails only on long sentences. |
| Draggable numbers | check `drag` | 399 of 399 numbers change an output outside their formula. No formula overflows its box. 0 console errors. The server logs show 0 tracebacks and 0 RuntimeWarnings. The 45 screenshots are 4,500 to 6,945 px tall. |
| Pages | check `wasm` | 45 pages of 79 to 258 KiB, 8.3 MiB in total. Each page loaded in 21 to 26 s. 399 of 399 numbers change an output on the pages. |
| Pages are current | A new `marimo export html-wasm` of each notebook, compared byte for byte with `pages/` | 45 of 45 are identical. |
| Link rules | `pytest interactive_math/tests` | 58 tests pass. Each of the 45 copies holds no repository link and is valid Python. |
| Recall deck | `recall/build_deck.py` | 268 cards from 45 notebooks: 5 or 6 for each notebook. |
| Recall app | `pytest interactive_math/recall/recall.py` | 4 tests pass. |
| Web site in headless Chrome | `deploy/tests/test_browser.py` with `IM_PAGES=all`, local nginx with the real rules | 5 of 5 tests pass in 17 min 24 s. 45 of 45 pages load Python in 17.0 to 22.7 s, and a drag changes an output. 26 relative links on 15 pages, 0 dead. 0 policy violations, 0 page errors. |
| HTTP rules | `deploy/tests/check_http.sh` on the local nginx | 57 of 57 checks pass. |

The table below gives the counts of the run with 45 notebooks.

| Area | Notebooks | Tests | Draggable numbers | Cards |
|---|---|---|---|---|
| Foundations | 8 | 140 | 81 | 48 |
| Robotics | 21 | 271 | 181 | 124 |
| Reinforcement learning | 11 | 179 | 101 | 66 |
| Robot learning | 5 | 68 | 36 | 30 |
| Total | 45 | 658 | 399 | 268 |


On 2026-12-09, 25 new notebooks made 71: 8 on linear algebra, 9 on mathematics for robotics and 8 on a ballbot.

| Check | Command or evidence | Result (2026-12-09) |
|---|---|---|
| 8 checks of each new notebook | `check.py --drag --wasm` on `linear_algebra/`, `math_for_robotics/` and `ballbot/` | 25 of 25 notebooks pass all 8 checks. |
| Tests in the notebooks | check `tests` | 199 tests pass: 5 to 12 for each notebook. |
| Text of the notebooks | check `prose` | 0 sentences over 20 words. |
| Draggable numbers | check `drag` | 180 of 180 numbers change an output outside their formula. 0 console errors. |
| Pages | check `wasm` | 25 pages of 98 to 152 KiB. Each page loaded in 17 to 18 s, and a drag changed an output. |
| No copied course text | Each line of 45 or more characters of the 25 notebooks, against the text files of the three course repositories | 0 shared lines. |
| Link rules and recall app | `pytest interactive_math/tests interactive_math/recall/recall.py` | 88 tests pass. |
| Recall deck | `recall/build_deck.py` | 452 cards from 71 notebooks. The new notebooks add 154. |
| Web site build | `deploy/build_site.py` | 71 pages in 51 s. |
| Web site in headless Chrome | `deploy/tests/test_browser.py` with `IM_PAGES=all`, local nginx with the real rules | 5 of 5 tests pass in 20 min 15 s. 71 of 71 pages load Python in 12.5 to 16.8 s, and a drag changes an output. 114 relative links on 41 pages, 0 dead. 0 policy violations, 0 page errors. |

| Area | Notebooks | Tests | Draggable numbers | Cards |
|---|---|---|---|---|
| Linear algebra | 8 | 80 | 60 | 46 |
| Math for robotics | 9 | 69 | 39 | 54 |
| Ballbot | 8 | 50 | 81 | 54 |
| Total of the new areas | 25 | 199 | 180 | 154 |

## License and author

The [Apache License 2.0](../LICENSE) covers the notebooks, the tools and the deck.
[NOTICE](../NOTICE) lists the third-party material of this repository.
Author: Aytac Oezkan ([github.com/anatolicvs](https://github.com/anatolicvs)).
