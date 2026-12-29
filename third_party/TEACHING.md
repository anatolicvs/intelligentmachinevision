# TEACHING: The Learning Pipeline

One path from the book to a robot that moves. Each step has a text to read, code to run, and a check that proves you did it.

---

## 1. Overview

| Question | Answer |
|---|---|
| What do I learn? | Robot fundamentals: dynamics, control, perception, estimation, decisions, learning. |
| From which sources? | The book PoRA, its 40 notebooks, and the code of this repository. |
| What is new here? | The notebooks run on the cluster with one command. |
| Where do I start? | Section 4, Quickstart. Then the path in section 6. |

| Term | Meaning |
|---|---|
| PoRA | The book "Principles of Robot Autonomy", <https://porabook.com/>. |
| upstream | The submodule `third_party/pora-exercises`. Never edit it. |
| example | A complete notebook. It must run without an error. |
| exercise | A notebook with empty `YOUR CODE` blocks. You fill them. |
| block | The code between `YOUR CODE STARTS HERE` and `YOUR CODE ENDS HERE`. |
| lesson | Our own runnable code for one chapter, in `fundamentals/`. |
| `$IMV_DATA` | The folder for large data and Python environments outside the repository. Default `~/imv_data`. |

<p align="center">
  <img src="../assets/guides/flow_teach-pora-loop.png" alt="Read the chapter, run the example notebook, fill the exercise blocks, run them to check them, compare with the lesson code in fundamentals/, see the idea on the SO-101 in SIM2REAL.md, then start the next chapter." width="920">
</p>

*Read the six steps from left to right; the dashed arrow starts the next chapter.*

## 2. Core Architecture

| Part | Path | Role |
|---|---|---|
| Upstream | `third_party/pora-exercises/` | 40 notebooks, 15 chapter directories. Commit `02ee142`. |
| Environment | `pixi.toml`, feature `pora` | All packages for all 40 notebooks, plus `mujoco` and `pytest`. |
| Lesson | `fundamentals/closed_loop/` | Chapter 3 as tested code. The first lesson. |
| Second control text | | Murray, "Optimization-Based Control": 28 cross-check tests, 13 notebooks run. |
| Lesson | `fundamentals/landmark_slam/` | FastSLAM 1.0 against EKF-SLAM as tested code, with a simulator that has ground truth. |
| Lesson | `fundamentals/mcl/` | Map-based Monte Carlo localization as tested code: beam model against likelihood field, four resampling schemes. |
| Course | `mobile_robotics/` | The Freiburg SS23 course as 14 lessons: scaffolds, our solutions, tests, measured figures and the progress tool `check.py`. Step D5b. |
| Lesson | `perception/object_map/` | An object-level map as tested code: Kalman filter, gate, Global Nearest Neighbor, track states. Rerun shows it, and a query script reads the recording back. |
| Second book runner | `slurms/gtbook_notebooks.sh` | Runs the gtbook notebooks in a uv environment outside the repository. |
| ROS 2 lab | `integrations/ros2/` | The software layer of the book's chapter "software". |
| Interactive math | [`interactive_math/`](../interactive_math/README.md) | 154 marimo notebooks for the formulas of the path. You drag a number in a formula, and a plot answers. Each notebook links its lesson. Recall app and Anki deck: 268 cards. |

The status of a notebook:

| Status | Type | Meaning |
|---|---|---|
| PASS | example | The last run had no error. |
| FAIL | example | The last run had an error. The environment has a defect. |
| OPEN | exercise | One or more blocks are identical to upstream. |
| FILLED | exercise | You changed all blocks. No run is on record. |
| DONE | exercise | You changed all blocks and the last run had no error. |
| ERROR | exercise | You changed all blocks and the last run had an error. |

DONE proves that the notebook runs to its end. It does not prove a correct result.
For that, compare your plots and numbers with the column "Done when" in section 6.

## 3. Prerequisites

| Item | Value |
|---|---|
| pixi | Install pixi (<https://pixi.sh>). |
| Slurm | Give `sbatch` your own options, for example `sbatch -p gpu --gres=gpu:1 slurms/NAME.sh`. |
| Internet | Only for the install and for the CIFAR-10 download of `ch09`. |
| GPU | Not necessary. `ch09/exercises/cnn.ipynb` uses one when it is present. |
| Display | Not necessary for the tool. The slider widgets need a browser. |

The upstream setup needs conda and `sudo apt install swig ffmpeg xvfb`. The pixi environment replaces both.

| Difference from the upstream `environment.yml` | Reason |
|---|---|
| `swig` and `ffmpeg` come from conda-forge. | No `sudo` on the cluster. |
| `scikit-learn` added. | `ch08/exercises/icp.ipynb` and `ch09/exercises/cnn.ipynb` import it. Upstream does not list it. |
| `open3d >= 0.19`, with `libc = "2.34"` declared. | `open3d` 0.18 with `numpy` 2 stops the kernel in `PointCloud.transform`. Found on 2026-11-13. |
| `ipywidgets`, `nbclient` added. | Widgets in 4 notebooks; the headless run. |
| `mujoco`, `pytest` added. | The lessons in `fundamentals/`. |
| The tool starts each notebook with the kernel `python3`. | 9 notebooks name a kernel `python2` that does not exist. |

## 4. Quickstart

Run each command from the repository root.

Install the environment once:

```bash
pixi install -e pora
```

Open JupyterLab on the work copy:

```bash
pixi run -e pora pora-lab
```

The command prints a URL with a token. Forward the port from your laptop with `ssh -L 8890:localhost:8890 NODE`. Use the name of your node for `NODE`.

## 5. API/Interface

Five exercises have their blocks in a `.py` file, not in the notebook:

| Notebook | File with the blocks |
|---|---|
| `ch04/exercises/a_star.ipynb` | `a_star.py` (and the notebook) |
| `ch04/exercises/rrt.ipynb` | `rrt.py` |
| `ch06/exercises/camera_extrinsics.ipynb`, `camera_intrinsics.ipynb` | `camera_calibration.py` |
| `ch18/exercises/cartpole_balance.ipynb` | `q_learning.py`, `reinforce.py` |

## 6. The path

Seven blocks. Do them in this order. The order follows the SO-101 pipeline, not the chapter numbers.
"X" is an example. "E" is an exercise; the number is its block count.

### Block A: How a robot moves and how to hold it on a path

Why first: the trained policy only sends targets. A PD loop in each servo does the real work. You must know that loop.

|---|---|---|---|---|---|
| A0 | **Lesson:** [`fundamentals/mujoco_basics/README.md`](../fundamentals/mujoco_basics/README.md) (official MuJoCo tutorial, 49 code cells) | code | [MuJoCo Python docs](https://mujoco.readthedocs.io/en/latest/python.html) | `sbatch slurms/mujoco_tutorial.sh` prints `49/49 code cells ok` and `39 passed`. You explain the accelerometer spikes of stage 10. | Exercises 1-3: state size 13/12/6, the servo as a spring, implicitfast vs Euler at 50 ms. |
| A1 | `ch01/numerical_integration.ipynb` | X | modeling-robot-dynamics | It runs. You can name two integration schemes. | Physics step 0.005 s inside a control step. |
| A2 | `ch01/exercises/simulation.ipynb` | E 4 | same | Your integrators simulate the damped pendulum and the bicycle. | You wrote a small simulator. |
| A3 | `ch01/exercises/nonholonomic_wheeled_robot_dynamics.ipynb` | E 2 | same | The wheeled robot follows its inputs in the plot. | Background. |
| A4 | `ch01/exercises/double_integrator_dynamics.ipynb` | E 2 | same | The batched dynamics class runs for many states at once. | Many arms at once is the idea of GPU simulation. |
| A5 | `ch03/lqr.ipynb` | X | closed-loop-control | It prints two eigenvalues with a negative real part. | Baseline for value functions. |
| A6 | `ch03/jax_linearization.ipynb` | X | same | It prints $A$ and $B$ of the pendulum. | Linear model near a pose. |
| A7 | `ch03/exercises/pid_control.ipynb` | E 3 | same | Closed-loop eigenvalues are stable. The pendulum settles from 80 degrees. | The servo PD loop. |
| A8 | `ch03/exercises/cartpole_lqr_control.ipynb` | E 3 | same | $K_\infty$ has the sizes 0.73, 231.85, 4.22, 68.25. The pole balances from 45 degrees. | Gain from a model, not by hand. |
| A9 | `ch03/exercises/cartpole_iterative_lqr.ipynb` | E 3 | same | Open loop fails the swing-up. Closed loop succeeds. | Why a plan needs feedback. |
| A10 | `ch03/exercises/linear_mpc.ipynb` | E 1 | same | The DARE terminal cost gives a lower closed-loop cost than $Q_f = Q$. | Action chunks are a receding horizon. |
| A11 | **Lesson:** [`fundamentals/closed_loop/README.md`](../fundamentals/closed_loop/README.md) | code | same | `pixi run --frozen -e pora fund-test` reports no failed test (2026-11-28: `220 passed, 6 skipped`). You explain the SO-101 table. | PD, PID and LQR on the arm model. |
| A12 | **Cross-check:** `sbatch slurms/obc_check.sh` | code | | The job log prints `49 passed`. You explain why horizon 3 is unstable and horizon 6 is stable (OBC Exercise 4.4). | An action chunk is a short horizon. A fixed-speed gain settles in distance, not in time. |
| A13 | **Lesson:** [`fundamentals/ergodic_control/README.md`](../fundamentals/ergodic_control/README.md) (ergodic control, arXiv 2609.13295) | code | `ergodic-control.md` | `pixi run --frozen -e pora python -m pytest -q fundamentals/ergodic_control` prints `45 passed`. You explain why iLQR reaches a lower metric than SMC. | Not on the arm. The robot is the TurtleBot3 Lime: it searches its room for one object. |
| A14 | **Lesson:** [`fundamentals/iterative_mpc/README.md`](../fundamentals/iterative_mpc/README.md) (iterative MPC, after `mcarfagno/mpc_python`) | code | `mpc_python.md` | `pixi run --frozen -e pora python -m pytest -q fundamentals/iterative_mpc` prints `32 passed`. You explain why the tracking error hides a crude model and the plan gap shows it. | Not on the arm. The robot is a small car (MuSHR) in MuJoCo. The same loop of linear copy and QP serves each nonlinear robot. |
| A15 | **Lesson:** [`fundamentals/mppi/README.md`](../fundamentals/mppi/README.md) (MPPI, after `MizuhoAOKI/python_simple_mppi`) | code | `python_simple_mppi.md` | `pixi run --frozen -e pora python -m pytest -q fundamentals/mppi` prints `47 passed`. You explain why more samples do not close the tracking gap to the MPC. | Not on the arm. The same car and track as A14. One notebook runs on a laptop, on the cluster and on Kaggle. |
| A16 | **Lesson:** [`fundamentals/gpu_mpc/README.md`](../fundamentals/gpu_mpc/README.md) (MPC on the GPU with PCG, after `A2R-Lab/MPCGPU`) | code | `MPCGPU.md` | `pixi run --frozen -e pora python -m pytest -q fundamentals/gpu_mpc` prints `35 passed, 1 skipped`. You explain why the stair preconditioner halves the CG iterations. | Upstream runs the iiwa14 arm in its own simulator. Our NumPy part uses the car of A14. Limits are not in the solve. |
| A17 | **Lesson:** [`fundamentals/lidar_inertial_odometry/README.md`](../fundamentals/lidar_inertial_odometry/README.md) (LiDAR-inertial odometry, after GenZ-LIO) | code | `genz-lio.md` | `pixi run --frozen -e pora python -m pytest -q fundamentals/lidar_inertial_odometry` prints `23 passed, 1 skipped`. You explain why a point residual helps in a corridor with clutter and does harm in a bare corridor. | Not on the arm. The sensors are a simulated spinning LiDAR and an IMU. |

The numbers in A8 to A10 come from our lesson code, which solves the same problems. Do the notebook first.
The sign of $K_\infty$ depends on the convention $u = K\tilde{s}$ or $u = -K\tilde{s}$.

### Block B: Decisions and learning

Why second: this is the theory under PPO, the algorithm that trains the SO-101 policy.

| Step | Notebook | Type | Read first | Done when | On the SO-101 |
|---|---|---|---|---|---|
| B1 | `ch17/exercises/markovian_drone.ipynb` | E 3 | decision-making | Dynamic programming gives a policy. The simulated drone follows it. | The Bellman equation under every RL method. |
| B2 | `ch18/policy_iteration.ipynb` | X | reinforcement-learning | It runs. You explain policy evaluation and policy improvement. | Actor and critic do these two jobs. |
| B3 | `ch18/exercises/widget_sales.ipynb` | E 3 | same | Q-learning and value iteration give similar profit curves. | Learning without a model. |
| B5 | `ch18/exercises/advantage_actor_critic.ipynb` | E 3 | same | The A2C return on `LunarLanderContinuous-v3` rises in training. | PPO is A2C with a clipped step. |
| B7 | [`SIM2REAL.md`](SIM2REAL.md), sections 7 to 9 | reading | | You explain each reward term and each PPO number. | The real training. |

The book stops at A2C. PPO, GAE and SAC are not in it. Read the papers that `reinforcement_learning/README.md` names.

### Block C: Cameras

Why third: the policy for the real arm sees the cube only through the wrist camera.

| Step | Notebook | Type | Read first | Done when | On the SO-101 |
|---|---|---|---|---|---|
| C1 | `ch06/exercises/camera_extrinsics.ipynb` | E 6 | camera-models | Your homography projects the chessboard corners onto the image. | Where the camera is. |
| C2 | `ch06/exercises/camera_intrinsics.ipynb` | E 6 | same | You get an intrinsic matrix from the 23 chessboard images. | Focal length and center of the USB camera. |
| C3 | `ch06/sift_feature_matching.ipynb` | X | same | It runs and draws the matches. | Background. |
| C4 | `ch08/exercises/correlation_filter.ipynb` | E 2 | classical-perception | Your filter blurs the test image. | The image is shrunk to 16 x 16 by such a filter. |
| C5 | `ch09/exercises/cnn.ipynb` | E 3 | deep-learning-perception | Your CNN trains on CIFAR-10. You read the confusion matrix. | The CNN encoder of the vision policy. |
| C6 | `ch10/exercises/object_detection.ipynb` | E 2 | object-detection | Two detectors draw boxes on the three test images. | A success check from a camera. |
| C7 | `ch08/exercises/icp.ipynb` | E 3 | classical-perception | Your ICP aligns the two bunny point clouds. | Depth camera work, later. |

Hand-eye calibration is not in the book and not in any repository here. Use `cv2.calibrateHandEye`.

### Block D: Noise and estimation

Why fourth: real sensors are noisy, biased and late. The simulator must imitate that. Section 8 of `SIM2REAL.md` lists how.

| Step | Notebook | Type | Read first | Done when | On the SO-101 |
|---|---|---|---|---|---|
| D1 | `ch11/discrete_bayes.ipynb` | X | localization-filtering | It runs. You explain predict and update. | Observation noise is a measurement model. |
| D2 | `ch12/exercises/kalman_filter.ipynb` | E 2 | approximate-filters | The landmark estimates converge. The error ellipses shrink. | A filter for the joint speed. |
| D3 | `ch12/ekf_ukf_range_bearing.ipynb` | X | same | It runs and compares the two filters. | Background. |
| D4 | `ch15/exercises/kalman_sensor_fusion.ipynb` | E 6 | sensor-fusion | The fused position is better than each sensor alone. | Bias and delay: the two main gaps. |
| D5 | **Cross-check:** [`fundamentals/closed_loop/kalman.py`](../fundamentals/closed_loop/kalman.py) | code | | The steady gain is $[0.44, 0.80]$, equal to `control.dlqe`. LQG cost 0.074; without a filter 1.48. | A filter for the joint speed in place of a finite difference. |
| D5b | **Course:** [`mobile_robotics/README.md`](../mobile_robotics/README.md) (Freiburg SS23 "Introduction to Mobile Robotics": 14 lessons, sheets 00 to 11, lectures 15 and 16) | code | freiburg_ss23; the deck and sheet pages that each lesson names | `pixi run --frozen -e pora python mobile_robotics/check.py run` shows `DONE` for all 14 lessons. You answer the teach-back questions of each lesson without notes. | None. This is a mobile-robot course. Its deeper lessons are D7 (sheets 04 to 06) and D6 (sheet 09). |
| D6 | **Lesson:** [`fundamentals/landmark_slam/README.md`](../fundamentals/landmark_slam/README.md) (Freiburg SS23 sheet 09, lectures 13 and 14) | code | slam, freiburg_ss23, the D5b lesson [`sheet09_fastslam`](../mobile_robotics/sheet09_fastslam/README.md) | `pixi run --frozen -e pora python -m pytest -q fundamentals/landmark_slam` prints `37 passed`. You explain why the NEES of FastSLAM stays far above 3 with 1000 particles. | None. This is a mobile-robot lesson. |
| D7 | **Lesson:** [`fundamentals/mcl/README.md`](../fundamentals/mcl/README.md) (Freiburg SS23 sheets 04 to 06, lectures 06, 07 and 09) | code | robot-localization, freiburg_ss23, the D5b lessons [`sheet04_sampling_motion`](../mobile_robotics/sheet04_sampling_motion/README.md) to [`sheet06_discrete_pf`](../mobile_robotics/sheet06_discrete_pf/README.md) | `pixi run --frozen -e pora python -m pytest -q fundamentals/mcl/tests` prints `53 passed`. You explain why resampling at every step can hurt. | None. This is a mobile-robot lesson. |
| D8 | **Lesson:** [`perception/object_map/README.md`](../perception/object_map/README.md) (object map with Rerun 0.44.0) | code | approximate-filters, sensor-fusion, rerun | `$IMV_DATA/rerun_env/venv/bin/python -m pytest -q perception/object_map` prints `51 passed`. You explain why M = 1 confirms 8.2 ghosts in a run and M = 3 confirms 4.4. | The trees `/seen`, `/belief` and `/truth` fit a wrist-camera run. |
| D9 | **Lesson:** [`integrations/plain_slam/README.md`](../integrations/plain_slam/README.md) (LiDAR-inertial odometry, SLAM and localization with `plain_slam_ros2`) | code | plain_slam_ros2, freiburg_ss23, the lessons `fundamentals/landmark_slam/` and `fundamentals/mcl/` | `pixi run --frozen -e ros python -m pytest -q -p no:cacheprovider integrations/plain_slam/tests` prints `40 passed`. You explain why the pose of a scan belongs to the scan end. You explain why the upstream loop test breaks the map of the building. | None. This is a mobile-robot lesson. The Lime robot has a 2D LiDAR; the node needs a 3D LiDAR. |
| D10 | **Lesson:** [`integrations/pelorus/README.md`](../integrations/pelorus/README.md) (LiDAR-inertial odometry in a browser tab, with Pelorus) | code | `pelorus.md`, the lessons `integrations/plain_slam/` and `fundamentals/lidar_inertial_odometry/` | `integrations/pelorus/serve_web.sh 8000` prints the address of the page; the tests print `11 passed` | None. This is a mobile-robot lesson and needs a 3D LiDAR. |

D5b is a course of 14 lessons. Do them in the order of its course map: sheets 00 to 11, then lectures 15 and 16.
After sheet 06, do D7 ([`fundamentals/mcl/`](../fundamentals/mcl/README.md)). After sheet 09, do D6 ([`fundamentals/landmark_slam/`](../fundamentals/landmark_slam/README.md)).
Lecture 20 has no lesson of its own. Its value iteration is in `reinforcement_learning/exercises/ex1_mdp.py`.

Work on one lesson from the repository root. `NN` is the number of the sheet or the lecture, for example `04` or `15`.

1. Read the deck pages that the lesson `README.md` names.
2. Read the lesson `README.md`.
3. Run `pixi run --frozen -e pora python mobile_robotics/check.py status`. It lists the open functions of each `exercise.py`.
4. Fill in the `exercise.py` of the lesson.
5. Run `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet NN` until the status is `DONE`.
6. Run the `run.py` of the lesson with `--target exercise`. Compare your figures with ours.
7. Answer the teach-back questions without notes.

`pixi run --frozen -e pora python mobile_robotics/check.py run --solution` tests our solutions in the same way.
The course material has no license, so the repository holds none of it. The lessons cite each deck and sheet by file and page.
The code reads its data files only at run time.
Without the copy, the tests that need it skip. All other tests run.

### Block E: Software

Why fifth: you now have algorithms. A robot needs them as programs that talk to each other.

| Step | Material | Read first | Done when |
|---|---|---|---|
| E1 | Quickstart | software | `pixi run -e ros ros-smoke` prints `SMOKE TEST PASSED`. |
| E2 | `integrations/ros2/so101_commander.py` and `so101_sim_node.py` | | You name each topic that the two nodes use. |
| E3 | A state machine (Idle, Homing, Running, Stopped) around the commander node | finite-state-machines | The arm stops on each fault that you inject. |
| E4 | `sbatch slurms/ros2srrc_build.sh` | | The job prints `RESULT PASS`. You answer this question: which station stops a `MoveJ` goal outside the joint limit? |

The book has no notebook for chapter 16 (state machines). E3 is your own design.

### Block F: The SO-101 pipeline

| Step | Material | Done when |
|---|---|---|
| F1 | [`SIM2REAL.md`](SIM2REAL.md), all sections | You explain why the state policy cannot run on the real arm. |
| F2 | `SIM2REAL.md`, section 10 | You run the sim-to-sim check and read `sim2sim_cpp.json`. |
| F3 | `imitation_learning/`, then `slurms/physicalai_fit.sh` | ACT trains. Read imitation-learning first. |
| F4 | [`NAVIGATION.md`](NAVIGATION.md), stages 9 to 11 | Each stage has its own check there. |
| F5 | `sbatch slurms/exploy_export.sh` | You explain why the exported file has 9 inputs and the policy has 84. |
| F6 | `sbatch slurms/rp1_audit.sh` | You explain why RP1 falls after 1.4 s under the PD law alone and walks with the policy. You read the 243 policy inputs from the layout table. |

### Block G: The complete picture

Do these when you need them. A fixed-base arm with a learned policy does not use them directly.

| Notebook | Type | Topic |
|---|---|---|
| `ch02/tpbvp.ipynb`, `zermelos_problem.ipynb`, `free_final_time_optimal_control.ipynb`, `differentially_flat_planar_quadrotor.ipynb` | X | Open-loop optimal control |
| `ch02/exercises/unicycle_optimal_control.ipynb` | E 6 | Unicycle optimal control |
| `ch03/exercises/unicycle_trajectory_tracking.ipynb` | E 4 | Flatness-based tracking. Our lesson has it too. |
| `ch04/prm_star.ipynb` | X | Sampling-based planning |
| `ch04/exercises/a_star.ipynb`, `rrt.ipynb` | E 5, E 4 | A* and RRT |
| `ch13/exercises/ekf_localization.ipynb`, `particle_filter_localization.ipynb` | E 5, E 3 | Robot localization |
| `ch14/pose_graph_slam.ipynb`, `range_bearing_ekf_slam.ipynb` | X | SLAM examples |
| `ch14/exercises/ekf_slam.ipynb` | E 6 | EKF SLAM |

### Block H: Mobile manipulation in Isaac Sim 6.2 (`isaac-sim/`)

Apply the algorithms of Blocks A–G to the **TurtleBot3 Lime**. The robot has a differential drive, a 6-DoF SARA arm, a RealSense D435, a 2D LiDAR and an IMU. The source is the repository `third_party/turtlebot3-lime-isaac-sim`. Each script runs on a NumPy twin of the robot, on the CPU (`--backend twin`). The option `--backend isaac` is for Isaac Sim 6.2 in a container, on a GPU with RT cores.

| Step | Script in `isaac-sim/tutorials/` | Transfers from | Done when |
|---|---|---|---|
| H1 | `01_lime_physics_and_control.py` | Block A (`fundamentals/closed_loop/`), Lime 01–05 | `--test` prints `PASS`: PID has less than half of the static arm error of PD. Flat tracking and LQR end closer to the goal than open loop. |
| H2 | `02_sensor_fusion_ekf.py` | Block D (`third_party/pora-exercises/ch12`, `ch15`), Lime 07 & 09 | `--test` prints `PASS`: the EKF with bias states finds the gyro bias. Its position RMSE is lower than that of odometry and of the EKF without bias states. |
| H3 | `03_lidar_slam_and_tsdf_map.py` | Block G (`third_party/pora-exercises/ch14`), `fundamentals/tsdf_mapping/`, Lime 08, 11, 14 | `--test` prints `PASS`. `scan_fix` (`-1 -> inf`) removes the phantom hits, EKF-SLAM maps the landmarks, and depth images give a TSDF. |
| H4 | `04_rl_navigation_ppo_sac.py` | Block B (`reinforcement_learning/` PPO, SAC, DQN) + Block D (EKF fusion) | `--test` prints `PASS`: `PPOAgent` or `SACAgent` trains on `LimeNavEnv`. The pose error of the EKF is below half of the odometry error. |
| H5 | `05_rl_arm_reaching_ppo_sac.py` | Block B (`reinforcement_learning/` PPO/SAC on SO-100) + Lime 12–13 | `--test` prints `PASS`: the reaching error of the policy falls during the training. The script also gives the errors of `top_down_ik` and `dls_ik`. |
| H6 | `06_full_autonomy_fusion_rl.py` | Blocks A, D and G, Lime 13 | `--test` prints `PASS`. The robot drives with the EKF pose, moves the arm through the pick and place poses and parks. No learned policy runs. |
| H7 | **Lesson:** [`integrations/turtlebot3_lime/README.md`](../integrations/turtlebot3_lime/README.md) (the robot of the 17 tutorials in MuJoCo; `pixi run --frozen -e pora python -m integrations.turtlebot3_lime.demo`) | `fundamentals/mujoco_basics/`, `fundamentals/mppi/`, Lime 01–15 | `pixi run --frozen -e pora python -m pytest -q integrations/turtlebot3_lime` prints `33 passed`. You explain why a caster friction of 0 changes nothing in MuJoCo without a contact priority. You also explain why a lidar reading of -1 makes a ghost point. |
| H8 | **Lesson:** [`integrations/asimov_1/README.md`](../integrations/asimov_1/README.md) (the Asimov 1 humanoid from its MJCF to motor limits and an mjlab policy; `MUJOCO_GL=egl pixi run --frozen -e pora python -m integrations.asimov_1.demo`) | `fundamentals/mujoco_basics/`, `fundamentals/closed_loop/`, `reinforcement_learning/` | `PYTHONNOUSERSITE=1 pixi run --frozen -e pora python -m pytest -q integrations/asimov_1` prints `34 passed, 1 skipped`. With the same gains, the ankle damping ratio falls from 1.27 in the air to 0.078 on the ground. You explain why. You also explain why a forward push of 0.25 m/s makes the PD-held robot fall backwards. |

### Block I: From URDF to a vision-language-action policy (`vla/`)

This block joins three parts: robot kinematics and control (`robot_control_mdps/`), Isaac Sim assets (`isaac-sim/`) and imitation learning (`imitation_learning/`). The result is one workflow: **URDF → LeRobot v2.1 → Flow-Matching / GR00T N1.7 VLA**. The source is the repository `third_party/urdf2vla`. The scripts use a NumPy tabletop simulator; each `--test` printed `PASS` on a CPU on 2026-12-09. The real pipeline (Isaac Sim, Isaac Lab Arena, GR00T N1.7) is lesson K48 ([`vla/urdf2vla/`](../vla/urdf2vla/README.md)).

| Step | Script in `vla/tutorials/` | Connects with | Done when |
|---|---|---|---|
| I1 | `01_urdf_anatomy_and_reach.py` | `third_party/urdf2vla`, `isaac-sim/` (`turtlebot3_lime.urdf`), `robot_control_mdps/` (`so100_pos_ctrl.xml`) | `--test` prints `PASS`. The script reads the models of Franka, Dual Franka, Lime (with the D435 camera) and SO-100. With a gripper that is 35 cm longer, the reach check moves the table 16 cm toward the robot. |
| I2 | `02_control_ik_splines_and_checks.py` | Block A (`robot_control_mdps/` ex1–2, `isaac-sim/` T01), `urdf2vla/sim/physics_checks.py` | `--test` prints `PASS`. The peak joint speed is 1.71 rad/s with a quintic spline and 3.91 rad/s with a step target. The grasp checks fail with 8 solver iterations and pass with 32 and 64. A hand-written rule sets this, not a solver. |
| I3 | `03_scripted_collection_and_gates.py` | Block F (`imitation_learning/`), `urdf2vla/sim/collect.py` | `--test` prints `PASS`: a scripted expert with eight phases collects the episodes (default: 40). The first episode passes `camera_frames_updated`, `first_frame_fresh` and `label_replay`. |
| I4 | `04_groot_dataset_and_tail_padding.py` | `third_party/urdf2vla` (`gr00t/convert.py`, `droid.py`, `episodes.py`) | `--test` prints `PASS`: the script writes the LeRobot v2.1 files and `modality.json` for the native and the DROID layout. The DROID layout fails `gripper_timing` without `hold_tail` and passes with it. |
| I6 | `06_closed_loop_vla_eval_and_bridge.py` | `integrations/robodojo/`, `urdf2vla/sim/evaluate.py`, `urdf2vla/failures.py` | `--test` prints `PASS`: the replay of episode 0 succeeds, and the best flow-matching run reaches 50 % or more. The script compares execution horizons of 4 and 8 steps and temporal ensembling. |

### Block J: Perception, a tool-using agent, policy tests and a real arm model (`perception/`, `agents/`, `benchmarks/`, `hardware/`)

These steps prepare the work with a real arm. The target is the **Seeed Studio `reBot-Arm B601-DM`**, a 6-DoF arm with Damiao motors. Steps J1 to J6 run in simulation or on synthetic data. Each one writes a figure and a JSON file.

| Step | Script or lesson | Read first | Done when |
|---|---|---|---|
| J1 | [`hardware/rebot_b601_dm/generate_figures.py`](../hardware/rebot_b601_dm/generate_figures.py) | `rebot-b601-dm.md` | The script reads `ReBot_Arm_DM.urdf` (4.93 kg) and samples the workspace (largest reach 0.809 m). With a payload of 1.5 kg, joint 2 needs up to 86.8 % of its torque limit. `B601SafetySupervisor` holds the arm after stale telemetry. |
| J2 | [`perception/metrictrail_lab.py`](../perception/metrictrail_lab.py) | `metrictrail.md`, `research/metrictrail_2611.07555.pdf` | On a simulated path of 8 m, the position error is 0.352 m without metric depth. The depth of one frame gives 0.030 m, an average over 8 frames 0.0016 m (5 seeds). You explain why the adapter with zero initialization changes nothing at step 0. |
| J3 | [`perception/nvblox_lab.py`](../perception/nvblox_lab.py) | `isaac_ros_nvblox.md`, [`fundamentals/tsdf_mapping/`](../fundamentals/tsdf_mapping/) | `1/z^2` weighting cuts surface RMSE by `81 ± 1.4 %` (10 seeds). Same camera path for all modes: a watched intruder clears in `0.4 s` (static) or `1.1 s` (occupancy modes). Out of view, `static_tsdf` keeps it `33.3 s`. ESDF gradients fix a colliding B601-DM path (`-72.5 mm -> +42.9 mm`). |
| J4 | [`perception/click3r_and_bispectrum_lab.py`](../perception/click3r_and_bispectrum_lab.py) | `click3r.md`, `bispectrum.md` | With 8 marked points, the median error of a wrong point map falls from 139.5 mm to 13.8 mm. `SO2onDisk` reaches 100 % accuracy over 25 camera rolls, a small CNN 44.5 %. Both networks train only with rolls from -15° to 15°. |
| J5 | [`agents/spatialclaw_workflow/robotics_kernel.py`](../agents/spatialclaw_workflow/robotics_kernel.py) | `SpatialClaw.md`, `research/spatialclaw_2606.13673.pdf` | Fixed Python cells take the place of the language model. The workflow with a persistent kernel solves 8 of 8 hand-made scenes, fixed tools 2 and one single cell 1. You explain why this result follows from the design of the scenes. |
| J6 | [`benchmarks/unified_policy_benchmark.py`](../benchmarks/unified_policy_benchmark.py) | `nemotron-sigma-vla.md`, `RoboLab.md`, `RoboDojo.md` | Six small networks train for seconds on a CPU. The script tests 7 policies in 4 regimes with 48 episodes each. It also gives latency, FLOPs and the motion smoothness (`ISJ`, `SPARC`). Under a large camera roll, only the policy with `SO2onDisk` succeeds (58.3 %; the others 0 %). |
| J7 | **Lesson:** [`integrations/rua/README.md`](../integrations/rua/README.md), `pixi run --frozen -e pora python -m pytest -q integrations/rua` | `rua.md`; neighbor: [`agents/spatialclaw_workflow/`](../agents/spatialclaw_workflow/) | Measured 2026-12-08. The test command prints `102 passed, 5 skipped` (107 pass with the built server). Our Python compiler gives the same decision as the server for 39 of 39 jobs. A scripted agent with 4 rules repairs 4 of 4 targets from the server texts. You explain why a compiled job can still stop in `preparation`. |
| J8 | **Lesson:** [`integrations/dimos/README.md`](../integrations/dimos/README.md), `pixi run --frozen -e pora python -m pytest -q integrations/dimos` | `dimos.md`; neighbors: [`integrations/rua/`](../integrations/rua/README.md), [`agents/spatialclaw_workflow/`](../agents/spatialclaw_workflow/) | Measured 2026-12-08. The test command prints `28 passed, 4 skipped` (32 pass with DimOS installed). Our model of the tool path agrees with the real DimOS 0.0.16 in tool records, protocol answers and lock decisions. Scripted agent: 35 of 35 goals. Real DimOS: `look` round trip 2.49 ms. The agent with a replayed model ends -3.5 degrees from the goal: it cannot read answers. |

### Block K: Learning from data, checked against the papers (`imitation_learning/tutorials/`, `reinforcement_learning/offline_rl/`, `vla/`)

Why here: Blocks B, F and I train policies. Block K asks why each method works and checks it against its source.
Each step is an experiment with a measured number and a test. The CMU 16-831 lectures give the theory.

| Step | Runnable lesson | Read first | Done when (measured 2026-11-28) |
|---|---|---|---|
| K1 | [`imitation_learning/tutorials/icml2018_il/`](../imitation_learning/tutorials/icml2018_il/README.md) | ICML 2018 IL tutorial (PDF in the folder), S28, S32 | BC cost grows with slope 1.82 in log-log, DAgger with 1.04 (theory 2 and 1). 3 tests pass. |
| K2 | [`reinforcement_learning/offline_rl/`](../reinforcement_learning/offline_rl/README.md), `sbatch slurms/offline_rl_lab.sh` | NeurIPS 2020 offline RL slides (PDF in the folder), S40, S55; L11 notes | Naive FQI on optimal-policy data: return 0.40. CQL-v1 with alpha 0.3 to 3: 1.00 in 5 of 5 seeds. 8 tests pass. |
| K3 | [`reinforcement_learning/tests/test_ppo_paper.py`](../reinforcement_learning/tests/test_ppo_paper.py) | `ppo.md`, `research/ppo_1707.06347.pdf`; L11 notes | 14 tests pass: the course PPO equals Eqs. 7 and 11-12. The value-loss coefficient 0.01 of the config is the c1 of Eq. 9 (`ex3_ppo.py:198`). |
| K4 | [`vla/tools/oxe_action_tokens.py`](../vla/tools/oxe_action_tokens.py) | `rt-x.md`, `research/rt2_2307.15818.pdf` | 7490 OXE frames as RT-2 strings; round-trip error 0.7 % to 1.8 % of the action std. 8 tests pass. |
| K5 | [`vla/vla_lab/gr00t2_methods.py`](../vla/vla_lab/gr00t2_methods.py) | `gr00t-2.md` | Bradley-Terry Elo, GRPO advantages and steering marks: 12 tests pass. |
| K6 | `sbatch slurms/nvblox_torch_check.sh` | `isaac_ros_nvblox.md`; L13 notes for the ESDF planner | Real nvblox (H200) and the NumPy lesson give the same TSDF: 138,756 voxels, 0.000 mm difference. |
| K7 | [`reinforcement_learning/experiments/`](../reinforcement_learning/experiments/README.md), `python -m experiments.run ppo ... --backend slurm` | Spinning Up "Running Experiments" | PPO clip 0.1 / 0.2 / 0.3 with 3 seeds on SO-100 (Slurm 26009180): return at 1M steps 41.8 / 33.4 / 8.5. With a fixed learning rate (26012920): 42.7 / 44.8 / 43.3. 39 tests pass. |
| K8 | [`vla/tools/iclr26_benchmark_ci.py`](../vla/tools/iclr26_benchmark_ci.py) | `iclr26_vla.md`, lesson A | 495/500 against 490/500 is not distinguishable. A 1-point gap near 99 % needs 2,319 trials per policy. 22 tests pass. |
| K9 | [`vla/tools/iclr26_action_tokenizers.py`](../vla/tools/iclr26_action_tokenizers.py), `sbatch slurms/vla_iclr26_lessons.sh` | `iclr26_vla.md`, lesson B; K4 | 1 s of xArm motion: 70 tokens become 15.8 at error 0.0165. Official FAST+: 17.6 tokens, the same error. 30 tests pass in the openpi environment. |
| K10 | [`vla/tools/iclr26_discrete_diffusion.py`](../vla/tools/iclr26_discrete_diffusion.py), `sbatch slurms/vla_iclr26_lessons.sh` | `iclr26_vla.md`, lesson C | Masked decoding in random order: 98.1 % valid chunks in 12 passes. Autoregressive: 98.2 % in 32 (Slurm 26014806). "Surest first" stays near 36 % from 6 to 16 passes, also after 20,000 steps (Slurm 26015965, 26015966). 13 tests pass. |
| K11 | `sbatch slurms/vla_openpi_check.sh` | `iclr26_vla.md`, lesson D | openpi on an A100 (Slurm 26014788): `pi05_droid` 82.7 ms per call, `pi0_fast_droid` 237.4 ms. Its own tests with FFmpeg 7: 58 passed (Slurm 26016179). Its short training test is not stable here. |
| K12 | [`vla/tools/openpi_real_frames.py`](../vla/tools/openpi_real_frames.py), `sbatch --export=ALL,RUN_TESTS=0,RUN_CHECK=0 slurms/vla_openpi_check.sh` | `iclr26_vla.md`, lesson D, part 2 | `pi05_droid` on 320 real DROID frames, open loop (Slurm 26016177): joint velocity error 0.119. Random-noise images: 0.230. Wrong instruction: 0.165. Zero action: 0.160. Repeat the last action: 0.131. It is an error, not a success rate. 26 tests pass. |
| K13 | [`vla/libero_eval/`](../vla/libero_eval/README.md), `sbatch --array=0-3 slurms/vla_libero_eval.sh` | `iclr26_vla.md`, lesson E; K8 for the error bars | `pi05_libero` on the 4 LIBERO task suites (Slurm 26016086, 26016088 to 26016090): 1,933 of 2,000 trials, 96.65 % (95.8 % to 97.4 %). Published 96.85 %: not distinguishable. Seed 8: 1,932. 37 tests pass. |
| K14 | [`integrations/cosmos3/`](../integrations/cosmos3/README.md), `sbatch slurms/cosmos3_infer.sh` | `cosmos-framework.md`; K5 for the world-action idea | One clip, three modes (Slurm 26018294, 26019137): inverse dynamics action MSE 0.0055, policy 0.139, forward dynamics 26.65 dB with Cosmos3-Nano. The Edge base model has 10 trained robot rows, none for LIBERO or SO-101. 115 tests pass. |
| K15 | `sbatch --array=0-4 --time=04:00:00 slurms/cosmos3_libero_eval.sh` | `cosmos-framework.md`, lesson 6 of the README; K8 for the interval; K13 for pi0.5 | Cosmos3-Nano LIBERO-10 policy 476 / 500 (Slurm 26018867) against 464 / 500 for `pi05_libero`: +2.4 points (-0.6 to +5.4), not distinguishable. One task gives the gap: 49 / 50 against 31 / 50. One model call: 1.59 s against 80 ms. |
| K16 | [`integrations/robotics_transformer/`](../integrations/robotics_transformer/README.md), `sbatch --export=ALL,RT1_HOME=$IMV_DATA/robotics_transformer_env slurms/robotics_transformer.sh` | `robotics_transformer.md`; K4 for the tokens | RT-1 on CPU (Slurm 26034618, 2026-11-30): 33 upstream tests pass, and the 3 checkpoints run. For embeddings of norm 0 or 1, the open-source code gives the SavedModel tokens at 8 of 8 steps. Our NumPy detokenize equals every SavedModel action bit for bit. In graph mode, our tokenizer is exact for up to 7 per-dimension bounds. 37 tests pass. |
| K17 | [`vla/tools/compvla_lesson.py`](../vla/tools/compvla_lesson.py), [`vla/vla_lab/compvla_methods.py`](../vla/vla_lab/compvla_methods.py) | `compvla.md`, `research/compvla_2609.23614.pdf` | Measured 2026-11-30. The label rule of CompVLA equals the official code on 400 released demonstrations: 100,492 frames, difference 0.0. A point mass presses with 14.94 N for a 15 N label, and with 0.00 N without the virtual displacement. 32 tests pass. |
| K18 | [`integrations/compvla/`](../integrations/compvla/README.md), `sbatch slurms/compvla_convert.sh`, `sbatch slurms/compvla_train.sh` | `compvla.md`, `third_party/CompVLA/README.md` | Measured 2026-11-30. The official conversion gives 400 training episodes and 42 held-out episodes (Slurm 26040756). The official training runs: 4.08 billion parameters, 3.36 s for each step on one H200 GPU (Slurm 26041025). 16 tests pass. |
| K19 | **Lesson:** [`fundamentals/flow_matching/README.md`](../fundamentals/flow_matching/README.md), `pixi run --frozen -e pora python -m fundamentals.flow_matching.demo` | `flow-matching-devsangho.md`; [`interactive_math/learning/03_diffusion_flow.py`](../interactive_math/learning/03_diffusion_flow.py) for the 1-D form | Measured 2026-12-08. `pixi run --frozen -e pora python -m pytest -q fundamentals/flow_matching` prints `42 passed`. The exact field has a training loss of 4.729, the network 4.841. You explain why 10 Euler steps do not copy the training points (0.05 %) and 1,000 steps do (98.4 %). Do this step before I5 and K10. |
| K20 | **Lesson:** [`integrations/real2worlds2real/README.md`](../integrations/real2worlds2real/README.md), `pixi run --frozen -e pora python -m integrations.real2worlds2real.experiments --quick` | `real2worlds2real.md` | Measured 2026-12-08. `pixi run --frozen -e pora python -m pytest -q integrations/real2worlds2real` prints `27 passed`. Default twin: 220.9 % friction error and 0 % transfer; twin loop: 1.36 % and 98 %. You explain why the point-mass formula gives a pendulum 5.35 % too short. You also explain why 1,000 demonstrations from 10 worlds beat 1,000 from one (99.2 % against 11.0 %). |
| K21 | **Lesson:** [`integrations/xsoma/README.md`](../integrations/xsoma/README.md), `pixi run --frozen -e pora python -m integrations.xsoma.imagination --iterations 600 --ckpt_iters 50` | `xsoma.md` | Measured 2026-12-08. `pixi run --frozen -e pora python -m pytest -q integrations/xsoma/tests` prints `31 passed`. You explain why horizon 48 passes and 16 fails, and you name 5 proof devices. |
| K22 | **Lesson:** [`integrations/modelopt_inference/README.md`](../integrations/modelopt_inference/README.md), `sbatch slurms/modelopt_inference.sh` | `nvidia_modelopt_save_load.md` | Measured 2026-12-08 (Slurm 26171641). The restored INT8 model equals the saved one bit for bit. You explain why weights without the ModelOpt state give the FP32 result with no error. You explain why INT8 gains only 1.11 times on a policy of 0.3 M weights. |
| K23 | [`vla/sketchvlm.md`](../vla/sketchvlm.md), [`vla/sketch_lab/sketch.py`](../vla/sketch_lab/sketch.py) | `sketchvlm.md` | Measured 2026-12-08. `pixi run --frozen -e pora python -m pytest -q vla/sketch_lab` prints `21 passed, 1 skipped`. A sketch of 36 numbers becomes 248 action numbers. The grid floor is c / √6: 4.18 px for 50 columns on 512 px. You explain why a sketch is only the slow, high layer. |
| K24 | **Lesson:** [`fundamentals/physics_priors/README.md`](../fundamentals/physics_priors/README.md), `pixi run --frozen -e pora python -m fundamentals.physics_priors.catalog counts` | `survey-physics-embedded-robot-learning.md`; map: [`fundamentals/physics_priors/MAP.md`](../fundamentals/physics_priors/MAP.md) | Measured 2026-12-08. `pixi run --frozen -e pora python -m pytest -q fundamentals/physics_priors` prints `30 passed`. With a prior 20 % too soft, the outside error is 3.91 (black box), 0.637 (encoded) and 1.83 rad/s² (informed). You explain why the informed learner copies a wrong prior. You also say which learners need the prior at inference. |
| K25 | **Lesson:** [`integrations/vabar/README.md`](../integrations/vabar/README.md), `pixi run --frozen -e pora python -m integrations.vabar.demo` | `VABAR.md` | Measured 2026-12-08 (Slurm 26172071, 26172240). `pixi run --frozen -e pora python -m pytest -q integrations/vabar` prints `44 passed`. You name the six parts of a task class. You explain why 22 of 30 and 20 of 30 can be the same system. |
| K26 | **Lesson:** [`integrations/openpi/README.md`](../integrations/openpi/README.md), `pixi run --frozen -e pora python -m integrations.openpi.train_tiny`, `sbatch slurms/openpi_lesson.sh` | `openpi.md` | Measured 2026-12-08 (Slurm 26172379, 26172423). `pixi run --frozen -e pora python -m pytest integrations/openpi/tests -q` prints `23 passed, 5 skipped`. You draw the token sequence and the mask of one call. You explain why the prefix pass runs one time and why one step loses the curve in the toy task. |
| K27 | **Lesson:** [`imitation_learning/kaggle/README.md`](../imitation_learning/kaggle/README.md), notebook `bc_dagger_compounding_error.ipynb` | K1 | Measured 2026-12-08. The notebook runs in 60 s to 90 s without the repository and prints `this run reproduces the repository: True` (118 of 118 numbers). You explain why a public notebook carries its files in `%%writefile` cells. |
| K28 | **Lesson:** the same README, notebook `compvla_hub_inference.ipynb`, `sbatch slurms/kaggle_imitation.sh` | [`integrations/compvla/README.md`](../integrations/compvla/README.md) | Measured 2026-12-08 (Slurm 26172333, 26172334, 26172479). On a 16 GB GPU the notebook prints `check passed: True` in 109 s. You explain why float32 does not fit and why two GPU types differ. You also explain why the test uses the mean difference. |
| K29 | **Lesson:** [`reinforcement_learning/kaggle/README.md`](../reinforcement_learning/kaggle/README.md), notebooks `offline_rl_fqi_cql_gridworld.ipynb` and `ppo_so100_clip_and_kl_lab.ipynb`, `sbatch slurms/kaggle_rl.sh` | K3, K4 | Measured 2026-12-08 (Slurm 26172248, 26172209). `pixi run --frozen python -m pytest -q reinforcement_learning/kaggle/tests` prints `27 passed`. You explain why a public notebook cannot carry the course files. You also explain why the numbers repeat on one CPU family and drift on another. |
| K30 | **Lesson:** [`integrations/ai4animation/README.md`](../integrations/ai4animation/README.md), `pixi run --frozen -e pora python -m integrations.ai4animation.demo` | `ai4animationpy.md` | Measured 2026-12-08. `pixi run --frozen -e pora python -m pytest -q integrations/ai4animation/tests` prints `22 passed`. You explain why a plain network lifts all four feet at the first step. You name 4 things that a kinematic motion model does not see on a robot. |
| K31 | **Lesson:** [`integrations/video_to_data/README.md`](../integrations/video_to_data/README.md), `MUJOCO_GL=egl pixi run --frozen -e pai python -m integrations.video_to_data.run_experiments` | `video_to_data.md` | Measured 2026-12-08. `pixi run --frozen -e pai python -m pytest integrations/video_to_data/tests -q` prints `29 passed, 3 skipped`. You explain why a reward on the contact wrench fits a robot hand of another shape. You name, for each of the six stages, what a large model does upstream. Task 9: with the contact terms, PPO lifts the box in 23 of 24 seeds. The object term alone gives 4 to 8 of 24. You explain why. You explain why a helper curriculum fails when it ends before the grip exists. |
| K32 | **Lesson:** [`integrations/vipe/README.md`](../integrations/vipe/README.md), `PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m integrations.vipe.demo` | `vipe.md` | Measured 2026-12-08. `PYTHONNOUSERSITE=1 MUJOCO_GL=egl .pixi/envs/pora/bin/python -m pytest -q integrations/vipe` prints `56 passed`. You explain why a camera turn, not a forward motion, reveals the focal length: on 160 MuJoCo drone videos ViPE ends within 0.4 % on yaw and PPO flights, and all 32 forward runs end more than 50 % off. You explain why a path with the right shape can be 0.38 times the true size. You explain how the shuttle test finds a moving object that the mask missed, without ground truth. Notebook: `interactive_math/robotics/22_focal_from_motion.py`. |
| K33 | **Lesson:** [`vla/lingbot_vla/README.md`](../vla/lingbot_vla/README.md), `marimo edit vla/lingbot_vla/explore.py`, `pixi run --frozen -e pora python -m vla.lingbot_vla.demo`, `sbatch slurms/lingbot_vla_lesson.sh` | `lingbot-vla.md` | Measured 2026-12-08 (Slurm 26173682). `pixi run --frozen -e pora python -m pytest -q vla/lingbot_vla` prints `36 passed, 2 skipped`. You draw the three blocks of the mask and say why the cache is exact. You explain why the upstream time sampler is not Beta(1.5, 1). You also explain why the real model loses the task with the top camera alone. |
| K34 | **Lesson:** [`vla/nemotron_vla/README.md`](../vla/nemotron_vla/README.md), `vla/nemotron_vla/install_env.sh`, `sbatch slurms/nemotron_vla.sh` | `nemotron-sigma-vla.md` | Measured 2026-12-08 (Slurm 26179729, 26182898). `pytest vla/nemotron_vla/tests -q` prints `22 passed` in the lesson venv. You run the 7 stages and get the upstream MetaWorld numbers back. You explain why the upstream DDPM never starts from pure noise and why its reverse step is not the posterior. You measure why the SO-101 VLA ignores left and right. You fix it with centered text vectors (40/40) and explain why new wordings still fail. You make the SO-101 physics equal on three CPU types. The Kaggle notebook [`vla/nemotron_vla/kaggle/build_kaggle.py`](../vla/nemotron_vla/kaggle/build_kaggle.py) runs the public model again: 80 of 80 cube positions equal to 0.1 mm on the H200 (Slurm 26184845); you explain why an A100 gives millimetre differences (EGL wrist-camera pixels) although the noise stream is equal. |
| K35 | **Lesson:** [`integrations/vlsplat/README.md`](../integrations/vlsplat/README.md), `CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m integrations.vlsplat.experiments`, `sbatch --export=ALL,TASKS="render@0 render@1 render@2 point+point_baseline@0" slurms/vlsplat_hypersim.sh` | `VLSplat.md` | Measured 2026-12-08. `CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vlsplat/tests` prints `28 passed`. You explain why the features need ProtoNCE although the codebook has two losses of its own. You explain why the step-1-only score does not measure the refinement, and what the Unified-Lift baseline and three seeds add. |
| K36 | **Lesson:** [`imitation_learning/diffusion_pusht_rerun/README.md`](../imitation_learning/diffusion_pusht_rerun/README.md), `sbatch --export=ALL,SMOKE=1 slurms/diffusion_pusht_rerun.sh`, `sbatch slurms/diffusion_pusht_rerun.sh` | [`README.md`](https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/README.md) of the fork at `4e3c0ef` | Measured 2026-12-08 (Slurm 26180778). `PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q imitation_learning/diffusion_pusht_rerun/tests` prints `32 passed, 2 skipped`. You explain why the policy plans 16 actions and does 8. You say where the frames of an evaluation sit on the step axis of Rerun. You read 33.8 % [29.8, 38.1] of our policy against 62.0 % [57.7, 66.1] of the reference on the same 500 seeds. You say why the upstream point of 58 % at step 20,000 does not show that our run is wrong. |
| K37 | **Lesson:** [`reinforcement_learning/gdpo/README.md`](../reinforcement_learning/gdpo/README.md), `marimo edit reinforcement_learning/gdpo/explore.py`, `pixi run --frozen -e pora python -m gdpo.experiment` (from `reinforcement_learning/`), `sbatch slurms/gdpo_gsm8k.sh` | `GDPO.md`, `research/gdpo_2601.05242.pdf`; K3 for the PPO objective | Measured 2026-12-08 (Slurm 26181208, 26183138, 26188241). `pixi run --frozen -e pora python -m pytest -q reinforcement_learning/gdpo` prints `77 passed`. You compute the GRPO and GDPO advantages of a 3-rollout group by hand. You explain why GRPO maps the totals (0, 1) and (0, 2) to the same advantages, and why the Section 3.1 example of the paper gives 0. You also explain why GDPO with equal weights stops the arm, and how the weights of Eq. 7 fix it. You explain why an end token that TRL does not see changes the GSM8K test score of GDPO, and why one vLLM seed for all questions makes the sampled score depend on a few random streams. |
| K38 | **Lesson:** [`integrations/drone_mujoco/rl/README.md`](../integrations/drone_mujoco/rl/README.md), `sbatch slurms/drone_rl.sh` | `autonomous-drone-mujoco.md`, `mujoco-drones-gym.md`, `mujoco-models-3.1.1.md` | Measured 2026-12-08 (Slurm 26187208). `pytest integrations/drone_mujoco/scene integrations/drone_mujoco/rl -q` prints `61 passed` in the lesson venv. You build the X2 rate loop and the mixer with desaturation, Dryden wind and domain randomization. You train PPO in two stages and measure, with paired intervals, that pretraining on the nominal track hurts. You find why randomized policies fail the fixed track. You export ONNX with a parity of 1e-6 and prove a Kaggle notebook as root. |
| K39 | **Lesson:** [`reinforcement_learning/rllib/README.md`](../reinforcement_learning/rllib/README.md), `sbatch slurms/rllib_compare.sh` | `rllib.md` | Measured 2026-12-08. `pytest reinforcement_learning/rllib -q` prints `34 passed` in the lesson venv. You run PPO, APPO and SAC on MuJoCo with Ray on Slurm and test V-trace against its equations. You measure how env runners and learners scale, stop env runners and watch the recovery, and export the SO-101 policy to ONNX. You find why `evaluate()` under-reports and why a bigger batch gives no more throughput when CPU MuJoCo sets the pace. |
| K40 | **Lesson:** [`integrations/rerun_web/README.md`](../integrations/rerun_web/README.md), `sbatch integrations/rerun_web/live/live_job.sh` | `vllm-pooling-0.35.0.md` | Measured 2026-12-08 (Slurm 26187850, 26188117, 26188671, 26188699). `pytest integrations/rerun_web -q` prints `41 passed` in the live venv. You put robot episodes into a browser four ways, serve the Nemotron text encoder with vLLM (mean pooling) and drive the SO-101 VLA live through Rerun. You measure embedding parity, the batch effect that flips verdicts (the batch-invariant mode refuses Mamba-2), the failure on new wordings with Wilson intervals, and where one GPU saturates. |
| K41 | **Lesson:** [`reinforcement_learning/openrlhf/README.md`](../reinforcement_learning/openrlhf/README.md), `bash reinforcement_learning/openrlhf/install_env.sh`, `sbatch slurms/openrlhf_pipeline.sh`, Kaggle notebook `reinforcement_learning/openrlhf/kaggle/qwen_rlhf_openrlhf.ipynb` | `openrlhf.md`; K3 for PPO, K37 for group advantages | Measured 2026-12-08 (Slurm 26185727, 26185862, 26188126, 26189017). `pytest reinforcement_learning/openrlhf` prints `44 passed` in the lesson venv. You compute the Bradley-Terry, DPO and REINFORCE++ values of a hand batch and match OpenRLHF. You explain where the KL enters: in the reward or in the loss. You explain why REINFORCE++ normalizes over the global batch. You say what the hybrid engine trades against async training. You test for reward hacking with two outside judges and a length check. You find the rollout bottleneck with `top` and py-spy. |
| K42 | **Lesson:** [`reinforcement_learning/epiflow/README.md`](../reinforcement_learning/epiflow/README.md), `bash reinforcement_learning/epiflow/install_env.sh`, `sbatch slurms/epiflow_boat.sh`, `sbatch --export=ALL,DATA=shared slurms/epiflow_drone.sh`; drone page [`integrations/drone_mujoco/safe_offline/README.md`](../integrations/drone_mujoco/safe_offline/README.md) | `epiflow.md`; K2 for offline RL, K38 for the X2 course | Measured 2026-12-08 (Slurm 26185934, 26187624, 26188110, 26188119). `pytest reinforcement_learning/epiflow -m "not slow"` prints `40 passed` in the lesson venv. You find `z*` by bisection and check the equations on a chain with a known answer. You explain why the safety backups of the paper and of the code have different fixed points. You measure that upstream EpiFlow keeps 81.2 % of the Boat episodes safe, not 100 %. You show that a `Q_s` filter lifts it to 89.9 %. You explain why the one-step actor loses the skill of its flow teacher on the drone. |
| K43 | **Lesson:** [`integrations/drone_mujoco/perception/README.md`](../integrations/drone_mujoco/perception/README.md), `bash integrations/drone_mujoco/perception/install_env.sh`, `sbatch slurms/drone_perception.sh` | K38 for the X2 course; Block C for the camera | Measured 2026-12-08 (Slurm 26187205, 26188121, 26188284). `pytest -q integrations/drone_mujoco/perception` prints `30 passed` in the lesson venv. You map the MuJoCo camera to the OpenCV model within 0.116 px. You show why a low reprojection RMS does not prove a good calibration. You explain why the 4th gate corner picks the true pose that P3P leaves open. You measure what pretraining, data size and batch size give the corner network. You find why the network fails on the course and fix it with data. You export ONNX and check it against PyTorch. |
| K44 | **Lesson:** [`integrations/anysplat/README.md`](../integrations/anysplat/README.md), `bash integrations/anysplat/install_env.sh`, `sbatch slurms/anysplat.sh` | `anysplat.md`; K35 for Gaussian splats, K43 for the gate-corner network | Measured 2026-12-08 (Slurm 26187647, 26188120). `pytest -q integrations/anysplat/tests` prints `31 passed, 3 skipped` without a GPU; 39 pass on an H200. You reproduce the VR-NeRF rows of Table 1 within their intervals. You explain why each pose comparison needs a Sim(3), and what a focal-length error does to depth. You explain why per-scene gsplat with true poses wins in simulation. You measure where AnySplat backgrounds help the gate-corner network and where they hurt. |
| K45 | **Lesson:** [`integrations/mujofil/README.md`](../integrations/mujofil/README.md), `bash integrations/mujofil/install.sh`, `sbatch slurms/mujofil_bench.sh` | `mujofil.md`; K38 for the X2 course | Measured 2026-12-08 (Slurm 26187672, 26187676, 26188066, 26188067). `pytest -q integrations/mujofil/tests` prints `6 passed` with a GPU, `5 passed, 1 skipped` without. You measure the camera frames per second of three renderers for 1 to 2048 worlds. You explain why the H200 rasterizes slowly: two shadow maps take 95 % of a frame. You find and fix the frozen camera of the stock batch class. You choose a renderer and a GPU type for pixel RL and for PBR data. |
| K46 | **Lesson:** [`integrations/drone_mujoco/splat/README.md`](../integrations/drone_mujoco/splat/README.md), `sbatch slurms/drone_splat_train.sh`, `sbatch slurms/drone_splat_exp.sh` | `gaussian-splatting-robot-learning.md`; K43, K44, K45 | `pytest -q integrations/drone_mujoco/splat/tests` prints `14 passed` with EGL. You train splats of two Mip-NeRF 360 scenes with gsplat. You align a splat to the course: gravity, scale and origin. You put the MuJoCo gates into the splat with a per-pixel depth test. You test whether a splat background helps the gate-corner network on an unseen scene. You measure what it costs in frames per second for pixel RL. |
| K47 | **Lesson:** [`vla/sagevla_a2/README.md`](../vla/sagevla_a2/README.md), `vla/sagevla_a2/install_env.sh`, `sbatch slurms/sagevla_a2.sh` | `sagevla-a2.md` | Measured 2026-12-09 (Slurm 26189048, 26192247). `pytest vla/sagevla_a2/tests -q` prints `16 passed` in the lesson venv. You install a pinned 5.4B VLA, convert demonstrations to LeRobot v3.0, pick the batch size by a memory probe, fine-tune with DeepSpeed ZeRO-2 + Muon on Hopper (tilelang fix for the fla guard, checked against an fp32 reference), and evaluate with the Nemotron-VLA protocol. You explain why the model picks the right side but misses the grasp. |
| K48 | **Lesson:** [`vla/urdf2vla/README.md`](../vla/urdf2vla/README.md), `bash vla/urdf2vla/install_cpu.sh`, `bash vla/urdf2vla/gr00t_track/install_env.sh`, `sbatch slurms/urdf2vla_gr00t_train.sh`, `sbatch slurms/urdf2vla_isaac_image.sh`, `sbatch --export=ALL,ACCEPT_EULA=Y slurms/urdf2vla_isaac.sh` | `urdf2vla.md`; Block I | Measured 2026-12-09. `pytest vla/urdf2vla/tests -q` prints `32 passed` in the lesson venv; the upstream suite prints `101 passed, 3 skipped`. You read a URDF in NumPy (FK, Jacobian, inertia), run the host skills on six robot set-ups, find and fix a wrong finger inference on the SO-101, check reach with damped least squares, explain why `hold_tail` makes the gripper release learnable (0 of 50 upstream demos in the DROID layout without it), write the GR00T N1.7 flow-matching step in NumPy, and fine-tune GR00T on 4 x H200 with a memory probe. Level B runs the Isaac Lab Arena steps in a Singularity image (you accept the Isaac Sim license yourself). |
| K49 | **Lesson:** [`integrations/cuvslam/README.md`](../integrations/cuvslam/README.md), `bash integrations/cuvslam/setup.sh`, `sbatch slurms/cuvslam.sh` | `cuvslam.md` | Measured 2026-12-09. `PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/cuvslam` prints `15 passed`. You explain why one camera cannot see the scale of its path and how a second camera or an IMU gives it back. You explain why an ATE needs an SE(3) fit for stereo and a Sim(3) fit for mono. You explain why loop closure lowers the error of a long loop but cannot save a scene with too few features. |
| K50 | **Lesson:** [`integrations/anyflow/README.md`](../integrations/anyflow/README.md), `bash integrations/anyflow/install_env.sh`, `sbatch slurms/anyflow_repro.sh` | `anyflow.md` | Measured 2026-12-11 (Slurm 26235871, 26236124). `pixi run --frozen python -m pytest -q -p no:cacheprovider integrations/anyflow/tests` prints `23 passed`. You run the 4-step student and the 50-step teacher on the same prompts and seed. You read 17.29 s against 357.13 s for one clip. You explain why 4 network calls replace 100. You say what the CLIP score of 37.63 against 38.87 measures and what it does not measure. You explain why a larger batch gives no more clips for each hour on one GPU. |
| K51 | **Lesson:** [`reinforcement_learning/offline_actor_critic/README.md`](../reinforcement_learning/offline_actor_critic/README.md), notebook `offline_actor_critic.ipynb`, `bash reinforcement_learning/offline_actor_critic/install_env.sh`, `sbatch slurms/offline_actor_critic.sh` | K2 for offline RL; [`interactive_math/rl/10_offline_rl.py`](../interactive_math/rl/10_offline_rl.py) | Measured 2026-12-11 (Slurm 26235810, 26236138). The 26 tests of `tests/test_losses.py` pass on a CPU in the lesson venv. You write the critic target and the actor loss of SAC+BC, IQL and FQL. You check each loss by hand. You explain why seeds 0 and 1 select the weight and seeds 10 to 15 give the report. You read FQL 41.0 % [33.0, 51.0] against IQL 20.3 % and SAC+BC 14.7 % on antsoccer. You explain why the cube task does not rank the agents. You say why a report of the best evaluation overstates each agent. |
| K52 | **Lesson:** [`reinforcement_learning/llm_agent_rl/README.md`](../reinforcement_learning/llm_agent_rl/README.md), notebook `llm_agent_rl.ipynb`, `bash reinforcement_learning/llm_agent_rl/install_env.sh`, `sbatch slurms/llm_agent_rl.sh` | K3 for PPO, K37 for group advantages, K41 for the reference functions | Measured 2026-12-11 (Slurm 26236189). The 15 tests of `tests/test_agent_rl.py` pass on a CPU in the lesson venv. You map state, action, actor, critic and reward to the tokens of a language model. You compute the GRPO advantage of a group and the GAE of an episode by hand. You explain why environment tokens get no log-probability and no gradient. You read PPO 0.964 against GRPO 0.992 on the 5 x 5 grid, with the interval of the difference. You explain why GRPO loses its signal when most groups tie. |
| K53 | **Lesson:** [`reinforcement_learning/offline_to_online/README.md`](../reinforcement_learning/offline_to_online/README.md), notebook `offline_to_online.ipynb`, `sbatch slurms/offline_to_online.sh`, `sbatch slurms/offline_to_online_deploy.sh` | K51 for the offline agents | The 67 unit tests of the lesson pass on a GPU in the lesson venv. You write the losses of SAC+BC, FQL, IFQL, DSRL and QSM. You explain the unlearning dip at the change from offline data to online rollouts. You test two fixes: offline data in the online buffer, and a warm-up with the offline policy (WSRL). You build QCFQL: action chunks, a best-of-N choice and symmetric batches. You deploy each policy on new episode seeds and measure its latency. On 8 fresh seeds, QCFQL ends at 99 ± 1 % on `cube-double` and at 60 ± 5 % on `antsoccer`. |
| K54 | **Presentation:** [`integrations/policy_api/README.md`](../integrations/policy_api/README.md), notebook [`demo.ipynb`](../integrations/policy_api/demo.ipynb), parts [`cv/`](../integrations/policy_api/cv/README.md), [`edge/`](../integrations/policy_api/edge/README.md) and [`ros2/`](../integrations/policy_api/ros2/README.md), `sbatch slurms/policy_api_pipeline.sh` | Block C for the camera; K22 for TensorRT; Block E for ROS 2 | Measured 2026-12-11. The test commands of the four READMEs report 87, 47, 13 and 10 passed tests. You correct the pixel-to-ground formula of the prototype and add the horizon check. You explain why a 397B teacher labels and a 2B student serves. You read 8, 16 and 24 real-time streams on 1, 2 and 4 GPUs. You explain why a low reprojection RMS does not prove a calibration. You explain why INT8 fails on this encoder and FP16 keeps a box IoU of 0.9998. You explain why a deep reliable queue makes each decision stale. |
| K55 | **Lesson:** [`vla/flow_rl_steering/README.md`](../vla/flow_rl_steering/README.md), `sbatch slurms/flow_rl_steering.sh` | `rl-for-vlas-iclr27.md`; K19 for flow matching, K3 for PPO | Measured 2026-12-11 (Slurm 26236608). `pixi run --frozen python -m pytest vla/flow_rl_steering/tests -q` prints `24 passed`. You train a frozen flow base policy and steer it two ways: a bounded residual and a start noise. You explain why noise steering stays at 0.0 % behind a taller box with narrow demonstrations. You explain why it reaches 15.2 % with wide demonstrations. You explain why the residual falls from 96.3 % to 1.1 % on the wide data. You use the oracle and the support probe before you spend RL compute. |
| K56 | **Lesson:** [`vla/flux3_action/README.md`](../vla/flux3_action/README.md), `bash vla/flux3_action/install_env.sh`, `sbatch slurms/flux3_action.sh` | `flux3-action.md`; K19 for flow matching | Measured 2026-12-11 (Slurm 26236639). The 58 tests of `vla/flux3_action/tests` pass on a CPU in the lesson venv. You name the five token streams of one chunk and the time of each stream. You compare the packages `root`, `gd`, `sd` and `fp8r` on 26 DROID windows: error, latency, memory. You explain why a one-step sampler has a lower L1 error. You run the loop of a hosted policy service in MuJoCo: collect, fine-tune a LoRA, serve, evaluate. You pick the LoRA batch with a memory probe. You explain what network delay does when the robot does not wait. |
| K57 | **Lesson:** [`vla/gr00t_n1/README.md`](../vla/gr00t_n1/README.md), `bash vla/gr00t_n1/install_env.sh`, `sbatch slurms/gr00t_n1.sh` | `gr00t-n1.md`; K19 for flow matching, K34 for Nemotron-VLA | Measured 2026-12-11 (Slurm 26235944). `pytest -q vla/gr00t_n1/tests` prints `30 passed, 2 skipped` on a CPU in the lesson venv. You trace one call from the image to 16 joint targets. Your Euler sampler gives the actions of the upstream head: difference 0.0. You explain why K = 1 has a lower open-loop MSE than K = 16. You separate the effect of the statistics (0.830 to 0.233) from post-training (0.0036). You compare both with the hold policy (0.087). |
| K58 | **Lesson:** [`imitation_learning/diffusion_pusht_rerun/lerobot07/README.md`](../imitation_learning/diffusion_pusht_rerun/lerobot07/README.md), `bash imitation_learning/diffusion_pusht_rerun/lerobot07/install_env.sh`, `sbatch slurms/diffusion_pusht_lerobot07.sh` | K36 for the fork run | Measured 2026-12-12 (Slurm 26245194). The 87 tests of the lesson pass on a CPU in the lesson venv. You name what the port to LeRobot 0.7.0 changes: data format, image normalization, `gym-pusht` version. You pack 13 training runs on one GPU and keep the batch size. You read 33.1 % [31.6, 34.5] over 26 seeds against 33.8 % of the fork run. You explain why 26 seeds say more than one seed. You say why the published policy reaches 63.6 %: it trained for 200,000 steps. |
| K59 | **Lesson:** [`perception/recosplat/README.md`](../perception/recosplat/README.md), `bash perception/recosplat/install_env.sh`, `sbatch slurms/recosplat.sh` | `recosplat.md`; K44 for AnySplat | Measured 2026-12-16 (Slurm 26292048 to 26292384, 26301814, 26301832). `pytest -q perception/recosplat/tests` prints `55 passed, 1 skipped` without a GPU; 66 pass on an A100. You reproduce the RealEstate10K picture scores of the paper within the upstream limit. You count the key/value cache of each compression step and match the running model. You explain why assembly poses are true in training and predicted at inference, and what render-and-compare feeds back. You measure that a wrong pose fades new points instead of moving them. |
| K60 | **Lesson:** [`perception/rememsplat/README.md`](../perception/rememsplat/README.md), `bash perception/rememsplat/install_env.sh`, `sbatch slurms/rememsplat.sh` | `rememsplat.md`; K44 for AnySplat, K35 for Gaussian splats | Measured 2026-12-16. `pytest -q perception/rememsplat/tests` prints `52 passed, 2 skipped` without a GPU; 62 pass on a GPU with the weights. You reproduce four TartanAir rows of the paper within their intervals. You explain why alpha blending lets the nearest wrong splat win, and how a render test decides where new Gaussians start. You measure what each part adds, why the refiner needs old views, and what a wrong unit of length costs. |
| K61 | **Lesson:** [`reinforcement_learning/post_training/README.md`](../reinforcement_learning/post_training/README.md), `bash reinforcement_learning/post_training/install_env.sh`, `sbatch slurms/post_training.sh` | `post-training-cookbook.md`; K52 for GRPO against PPO, K37 for group advantages, K41 for OpenRLHF; notebooks `interactive_math/post_training` 01 to 08 | Measured 2026-12-16 (97 runs, Slurm 26292025 to 26300914). The 72 tests pass on a CPU in the lesson venv. You read the trainer-generator ratio on fresh samples (0.99997 to 1.00005). You explain why 33.4 % of groups of 8 carry no signal when the formula says 3.5 %. You read the staleness cost of each policy loss with its interval. You explain why sampling at 0.7 with a temperature-1 loss collapses GRPO. You find reward hacking in a teacher before you distill it. |
| K62 | **Lesson:** [`integrations/mlsysbook/README.md`](../integrations/mlsysbook/README.md), `bash integrations/mlsysbook/install_env.sh`, `sbatch integrations/mlsysbook/slurm_cpu.sh`, `sbatch integrations/mlsysbook/slurm_gpu.sh` | `cs249r-book.md`; notebooks `interactive_math/mlsys` 01 to 06; K for ModelOpt and serving reliability | Measured 2026-12-18 (CPU job 26317655; GPU job 26317654). TinyTorch exports its 20 modules and passes its own suite (1,941 passed, 1 skipped). You price a kernel with the Iron Law and place it on a measured roofline. You count the 16 bytes of an Adam parameter and the activations of a batch, and trade them with checkpoints. You quantize a trained transformer in 7 ways and read the loss. You fit alpha and B of a ring AllReduce and predict the scaling efficiency. You check Little's law on a real queue and set a control-loop budget. |
| K63 | **Lesson:** [`integrations/stereo_vo/README.md`](../integrations/stereo_vo/README.md), `bash integrations/stereo_vo/install_env.sh`, `bash integrations/stereo_vo/build.sh`, `sbatch slurms/stereo_vo.sh`; notebooks [`interactive_math/robotics/23_stereo_depth.py`](../interactive_math/robotics/23_stereo_depth.py) to `27_vo_metrics.py` | K49 for the drone flights and the scoring; `stereo-vo.md` | Measured 2026-12-18 (Slurm 26317721, 26322013 and the interactive allocation 26317092). `pytest -q integrations/stereo_vo/tests` in the lesson environment prints `26 passed`. You build a ROS 2 package with GTSAM 4.3 from conda packages without root, and run it headless. You compute a depth and its error from a disparity, and explain why the error grows with Z squared. You explain why the drone rig (f b = 18 px m) sees much less far than KITTI (386 px m). You explain why motion blur and a sparse room stop the VO. |
| K64 | **Lesson:** [`real2sim2real/README.md`](../real2sim2real/README.md), `bash real2sim2real/envs/core.sh`, `sbatch real2sim2real/slurms/real2sim2real.sh`, `sbatch real2sim2real/slurms/r2s_pi05_data.sh`, `sbatch real2sim2real/slurms/r2s_pi05.sh`, `sbatch real2sim2real/slurms/artifixer_bench.sh`; notebooks [`interactive_math/real2sim2real/`](../interactive_math/real2sim2real/01_benchmark_map.py) 01 to 64 | `recova.md`, `openreal2sim.md`, `inspatio-r2s2r.md`, `artifixer.md`, `3dgrut-artifixer.md`, `spz.md`; K for openpi and MuJoCo Playground | Measured 2026-12-17 to 2026-12-19 (results files in `real2sim2real/results/`). You test each object before a robot uses it, and you learn to read success counts ([`real2sim2real/r2s2r/`](../real2sim2real/r2s2r/README.md)). You turn a scan into a MuJoCo scene with convex parts, mass and friction, and audit it for shortcuts. You run a scripted TidyBot and a walking G1 that pick and hold by friction alone. You train pi0.5 LoRA seeds on the expert episodes and read their spread. You measure when a video fixer helps a sparse splat. The notebooks teach each stage, tool and robot with draggable formulas. |
| K65 | **Method:** [`interactive_math/AUTHORING.md`](../interactive_math/AUTHORING.md), pilot notebooks [`foundations/04_bayes_rule.py`](../interactive_math/foundations/04_bayes_rule.py) and [`rl/04_td_learning.py`](../interactive_math/rl/04_td_learning.py), `interactive_math/check.py --methods` | Block of the notebook; the `learn` row for the learning design | Measured 2026-12-18. Both pilots pass 16 checks with `--drag --wasm --methods`. You predict each step before its section teaches it. A wrong pick shows the idea behind it. You mark how sure you are, and the live summary lists confident errors and lucky guesses. On a later day you solve problems that do not name their idea, one hint at a time. |
| K66 | **Lesson:** [`real2sim2real/openarm/README.md`](../real2sim2real/openarm/README.md), `python -m real2sim2real.openarm.run --truth-scene`, `sbatch real2sim2real/slurms/r2s_openarm.sh` | `openarm.md`; the real2sim2real testbed (notebooks `interactive_math/real2sim2real` 01 to 13, 40 to 43, 52 to 55) | Measured 2026-12-19 (Slurm 26326915, 26326934, 26326979). You expand a xacro robot without ROS and prove that its URDF and MJCF agree. You put an arm with fixed shoulder height at a table and read its reach map. You explain why the physics options of a robot model must move with it. You read a friction benchmark: 46 of 50 picks down to 0 of 50 when friction times squeeze force falls below the weight. You film a room so that the chain can find the floor and the scale. |
| K67 | **Lesson:** [`integrations/internnav/README.md`](../integrations/internnav/README.md), `bash integrations/internnav/install.sh`, `sbatch slurms/internnav_bench.sh` | `interndata-n1.md`; behavior cloning, frozen image features | Measured 2026-12-19 (Slurm 26326956). `integrations/internnav/tests` prints `15 passed` on a CPU. You explain how an instruction and a camera become moves and waypoints. You read what words, camera and depth are worth on unseen homes. You explain why an offline score on the expert path is not a simulator success. |
| K68 | **Lesson:** [`real2sim2real/softbody_eval/README.md`](../real2sim2real/softbody_eval/README.md), `bash real2sim2real/softbody_eval/install_env.sh`, `sbatch real2sim2real/slurms/r2s_softbody_eval.sh`; notebooks `interactive_math/real2sim2real` 70 to 72 | `real2sim-eval.md`; the real2sim2real testbed | Measured 2026-12-19 (Slurm 26327037). `pytest real2sim2real/softbody_eval/tests` prints `16 passed` on a CPU. You explain why a rope needs springs and a hull does not bend. You read Pearson r and MMRV with their intervals. You explain why a simulator can order checkpoints well and still give a wrong rate: 19 of 27 in simulation, 26 of 27 on the real robot. |
| K69 | **Lesson:** [`real2sim2real/benchmarks/omniworld/README.md`](../real2sim2real/benchmarks/omniworld/README.md), `sbatch real2sim2real/slurms/omniworld_colmap.sh`, `sbatch real2sim2real/slurms/omniworld_geometry.sh` | `omniworld.md`; notebooks `interactive_math/real2sim2real` 03, 04, 21, 22 | Measured 2026-12-22 (Slurm 26326971, 26341220, 26341221). 17 tests pass. You compare guessed depth and camera paths with exact truth. You explain what one scale for a frame hides, and what one scale for a video shows. You read an interval over sequences. You find out why a program crashes only on machines with many cores. |
| K70 | **Lesson:** [`integrations/pipeline_k8s/README.md`](../integrations/pipeline_k8s/README.md), `bash integrations/pipeline_k8s/install.sh`, `sbatch slurms/pipeline_k8s.sh` | Kubernetes v1.37.4 documentation: Job, Indexed Job, `KubeletInUserNamespace` | You split a benchmark into shards and run them on Kubernetes without root. You kill a program, a pod and a node, and you explain what starts again and after how long. You run the same image with Slurm and Apptainer, and you say when each one fits. |
| K71 | **Lesson:** `demos.openarm_preview` in [`real2sim2real/docs/robots.md`](../real2sim2real/docs/robots.md), "Preview before the motion", `bash real2sim2real/envs/mmp.sh` | `metamorphysics.md`; `real2sim2real/core/mmp_preview.py` | You choose a grasp by many short simulations under noise before the arm moves. You use the same noise for each candidate and explain why. You separate the gain of a longer candidate list from the gain of the preview. |
| K72 | **Lesson:** [`real2sim2real/openreal2sim/README.md`](../real2sim2real/openreal2sim/README.md), `python -m real2sim2real.openreal2sim.experiments`; plugin `assets.rest` | `openreal2sim.md`; notebooks `interactive_math/real2sim2real` 04, 07, 43 | Measured 2026-12-23 on a CPU. You explain why a point-cloud fit cannot see a half turn and why a photo can. You make a tilted scene pass the settle test. You use objects that nobody touched to measure the error of a pose tracker. You explain when a retargeted path runs away. |
| K73 | **Lesson:** [`integrations/real_agents/README.md`](../integrations/real_agents/README.md), notebook [`real_agents.ipynb`](../integrations/real_agents/real_agents.ipynb), `sbatch slurms/real_agents.sh` | `real.md`; K25 for benchmarks, K52 for GRPO | Measured 2026-12-23 on a CPU. `pytest -q integrations/real_agents` prints `14 passed`. You explain why looking cannot resolve a vague word. You write a reward as a graph difference and test if it tells two objects of one category apart. You derive why GSPO and GRPO share the first gradient. You say why 37 against 35 of 65 is too close to call. |
| K74 | **Lesson:** [`real2sim2real/recovery/README.md`](../real2sim2real/recovery/README.md), `python -m real2sim2real.recovery.benchmark`, `sbatch real2sim2real/slurms/r2s_recovery.sh`; plugin `demos.openarm_recover` | `recova.md`; K66 for the OpenArm pick | Measured 2026-12-23 on a CPU node. You name a failure and choose a recovery by its name. You explain why a blind repeat is the control for a recovery skill. You compare strategies from copies of one failed state. You explain why a look before the first try beats a recovery. You make a checksum test hold on CPUs with and without AVX-512. |
| K75 | **Lesson:** [`integrations/vggt/README.md`](../integrations/vggt/README.md), notebook [`vggt.ipynb`](../integrations/vggt/vggt.ipynb), `sbatch slurms/vggt.sh`; plugin `poses.vggt` | `vggt.md`; K44 for AnySplat, which starts from VGGT | Measured 2026-12-23: own model equals upstream up to rounding. ETH3D overall 0.355 m and 0.313 m. AUC@30 with 3 photos: VGGT 0.64, COLMAP 0.12 (ETH3D). A full walk around the rendered table fails, and the second look stops all 50 runs |
| K78 | **Lesson:** [`real2sim2real/rl/README.md`](../real2sim2real/rl/README.md), `sbatch real2sim2real/slurms/r2s_rl.sh`; plugins `train.dexrl_lift` and `eval.dexrl_lift` | `dex.md`; K71 for the planner | Measured 2026-12-23 on four H200. You explain why the lift reward counts only while both fingers hold the object. You explain what a curriculum on friction gives. You test a policy in a second engine and say why. You say why a fair comparison needs the planner and not only the script. |
| K80 | **Lesson:** [`reinforcement_learning/reward_kl/README.md`](../reinforcement_learning/reward_kl/README.md), `pixi run --frozen python -m reinforcement_learning.reward_kl.experiments`, `sbatch slurms/reward_kl.sh` | `flito.md` section 2; the flow matching lesson for score and velocity, K3 for the policy gradient | Measured 2026-12-24. `pytest reinforcement_learning/reward_kl/tests` prints `6 passed`. You write the best answer of reward minus KL as a formula. You explain why the picture gets better while the shape breaks. You say why a one-step generator leaves points between the clusters. You name the same parts in RL post-training of a language model. |
| K81 | **Lesson:** [`integrations/project_airsim/README.md`](../integrations/project_airsim/README.md), `bash integrations/project_airsim/build_upstream.sh`, `python -m integrations.project_airsim.experiments physics` in the lesson venv | `project-airsim.md`; K38 for the forces on a drone, K43 for the camera model | Measured 2026-12-25. `pytest integrations/project_airsim/tests` prints `13 passed`. You write one step of the drone physics and compare it with the C++ simulator. You explain why a wrong mass costs 57 m in 10 s and missing drag 4.4 m. You read the noise of an IMU from an Allan deviation. You correct the pose of a depth image that is one frame old. |

The CMU 16-831 lectures map onto the blocks:

| Lecture | Theory | Where you run it |
|---|---|---|
| L12 MBRL intro | Stability, Lyapunov, LQR, linearization, model-based RL | `fundamentals/closed_loop/` (`lqr.py`) |
| L13 Optimal control | Trajectory optimization, MPC, LQR, iLQR, MPPI | `fundamentals/closed_loop/` (`mpc.py`, `ilqr.py`), H3 of K6's lab |
| L21 Sim2Real | Domain randomization, system identification, adaptation | [`SIM2REAL.md`](SIM2REAL.md), `isaac-sim/` |

### Second book: the same ideas in gtbook notebooks

These four notebooks come from "Introduction to Robotics and Perception" (Dellaert, Hutchinson), not from PoRA.
Run them with `sbatch slurms/gtbook_notebooks.sh`. You complete a step when its notebook passes and you answer the teach-back question.

| After step | Notebook in `third_party/robotics/` | Adds |
|---|---|---|
| B3 | `S36_vacuum_RL.ipynb` | Q-learning in a table, before the deep Q-network of B4. |
| C2 | `S53_diffdrive_sensing.ipynb` | Pinhole and stereo cameras. It needs internet. |
| D1 | `S44_logistics_perception.ipynb` | Three Bayes filters on one map. |
| D4 | `S64_driving_perception.ipynb` | PoseSLAM with a loop closure. |

### Count

| Block | Examples | Exercises | Blocks to fill |
|---|---|---|---|
| A | 3 | 7 | 18 |
| B | 1 | 4 | 20 |
| C | 1 | 6 | 22 |
| D | 2 | 2 | 8 |
| G | 7 | 7 | 33 |
| Total | 14 | 26 | 101 |

The two `ch06` exercises share the 6 blocks of `camera_calibration.py`. The count has them two times. 95 blocks are different.
The count covers the PoRA notebooks only. The lessons and cross-checks are not in it: A11 to A17, D5, D5b, D6, D7, D8, D9. The gtbook notebooks are not in it either.

## 7. What the book does not give, and where to get it

| Topic | Source in this repository |
|---|---|
| PPO, GAE, SAC | `reinforcement_learning/`, [`SIM2REAL.md`](SIM2REAL.md) section 9 |
| Action chunking, ACT, VLA | `imitation_learning/`, the `physical-ai-studio` repository |
| Sim-to-real method | [`SIM2REAL.md`](SIM2REAL.md) |
| GPU-parallel simulation | The `mujoco_playground` repository |
| ROS 2 in practice | `integrations/ros2/` |
| Gain schedules, terminal cost and stability, LQG separation | `fundamentals/closed_loop/obc_crosscheck.py` |
| FastSLAM, particle path degeneracy, unknown data association | [`fundamentals/landmark_slam/README.md`](../fundamentals/landmark_slam/README.md) |
| Localization in a known map with a laser scan, global localization, the kidnapped robot | [`fundamentals/mcl/README.md`](../fundamentals/mcl/README.md) |
| Object-level maps: track states, ghosts, belief against truth in one recording, queries on a recording | [`perception/object_map/README.md`](../perception/object_map/README.md) |
| Coverage and search: ergodic metric, SMC, ergodic iLQR, HEDAC | [`fundamentals/ergodic_control/README.md`](../fundamentals/ergodic_control/README.md) |
| Nonlinear MPC in real time: linear copies around a guess, one QP for each cycle, warm start, soft corridor | [`fundamentals/iterative_mpc/README.md`](../fundamentals/iterative_mpc/README.md) |
| MPC by sampling: weighted rollouts, temperature, obstacles without a convex rule, JAX on an accelerator | [`fundamentals/mppi/README.md`](../fundamentals/mppi/README.md) |
| Linear solve of MPC on a GPU: Schur complement in the multipliers, block-tridiagonal PCG, stair preconditioner, warm start | [`fundamentals/gpu_mpc/README.md`](../fundamentals/gpu_mpc/README.md) |
| Flow matching: average velocity, loss floor, step count, guidance, the cache of pi0 | [`fundamentals/flow_matching/README.md`](../fundamentals/flow_matching/README.md) |
| A sketch between language and action: grid tokens, strokes, Bezier fit, grid floor | [`vla/sketchvlm.md`](../vla/sketchvlm.md) |
| Physics priors in a learner: guided, encoded and informed routes, Lagrangian network | [`fundamentals/physics_priors/README.md`](../fundamentals/physics_priors/README.md), [`MAP.md`](../fundamentals/physics_priors/MAP.md) |
| A benchmark for agentic manipulation: task class, frozen instances, trial unit, failure source, feedback loop | [`integrations/vabar/README.md`](../integrations/vabar/README.md) |
| A tool-calling robot agent that asks: world graph, reward by difference, GSPO, reward audit | [`integrations/real_agents/README.md`](../integrations/real_agents/README.md) |
| Inside a VLA of the pi0 family. Prefix and suffix tokens, two experts with one attention, block mask, prefix cache, denoising steps, normalization, LoRA freeze filter | [`integrations/openpi/README.md`](../integrations/openpi/README.md) |
| Camera poses, focal length and metric depth from a video. Dense BA with a depth prior and a free focal length. Masks of moving objects, affine depth alignment with momentum, the shuttle test | [`integrations/vipe/README.md`](../integrations/vipe/README.md) |
| Visual odometry and SLAM on the GPU. Stereo and mono scale, IMU fusion, loop closure. ATE with an SE(3) or a Sim(3) fit; stress tests with exact ground truth | [`integrations/cuvslam/README.md`](../integrations/cuvslam/README.md) |
| Open-vocabulary 3D segmentation on Gaussian splats. 2D masks with ids that differ per view, ProtoNCE, one codebook with a Hungarian match, anisotropic grouping into object boxes, a CLIP gate on candidate Gaussians, the render and point protocols | [`integrations/vlsplat/README.md`](../integrations/vlsplat/README.md) |
| LiDAR-inertial odometry: IMU propagation, deskew, voxel size by feedback, plane and point residuals with variances, degenerate corridor | [`fundamentals/lidar_inertial_odometry/README.md`](../fundamentals/lidar_inertial_odometry/README.md) |
| Neural motion models. Phase from a Fourier layer, codebook matching for two valid futures, drift on own output, kinematic poses as motor targets | [`integrations/ai4animation/README.md`](../integrations/ai4animation/README.md) |
| From human video to robot data. Segment the video, rebuild hand and object, retarget to a robot hand. Reward on the contact wrench, helper wrench with a curriculum | [`integrations/video_to_data/README.md`](../integrations/video_to_data/README.md) |
| A trained policy as a fast inference file: quantization, save and restore of the ModelOpt state, ONNX Q/DQ, TensorRT | [`integrations/modelopt_inference/README.md`](../integrations/modelopt_inference/README.md) |
| A policy as a monitored service: health, readiness, batching, fault injection, replicas | [`integrations/serving_reliability/README.md`](../integrations/serving_reliability/README.md) |
| Pose from raw 3D scans: scan matching, LiDAR-IMU fusion, drift, GICP loop closure, pose graph, localization in a point map | [`integrations/plain_slam/README.md`](../integrations/plain_slam/README.md) |
| RLHF on one node. Bradley-Terry reward model, DPO, PPO and REINFORCE++, the KL to the base model, hybrid engine, reward hacking | [`reinforcement_learning/openrlhf/README.md`](../reinforcement_learning/openrlhf/README.md) |
| Offline RL with a hard safety constraint. Epigraph value, safety critic, the best safe return `z*` by bisection, one-step flow policy, safety filter | [`reinforcement_learning/epiflow/README.md`](../reinforcement_learning/epiflow/README.md) |
| Camera geometry and a learned detector on a drone. Camera model, calibration, quaternions, two-view geometry, PnP, keypoint heatmaps, pretraining, ONNX export | [`integrations/drone_mujoco/perception/README.md`](../integrations/drone_mujoco/perception/README.md) |
| What a drone simulator computes. Velocity Verlet, rotor filter, drag, open-loop error growth, clock types, Allan deviation, Gauss-Markov drift, planar depth against range, the age of an image | [`integrations/project_airsim/README.md`](../integrations/project_airsim/README.md) |
| Gaussian splats from photos without poses. Sim(3) alignment, focal error against depth error, a 3D Gaussian as a 2D Gaussian, per-scene fit, background provider | [`integrations/anysplat/README.md`](../integrations/anysplat/README.md) |
| Online Gaussian splats from a stream. Key/value cache and its compression, assembly poses, render-and-compare, pose AUC over scenes | [`perception/recosplat/README.md`](../perception/recosplat/README.md) |
| Streaming Gaussian splats from posed pictures. Alpha blending and the nearest splat, render test for new tokens, token retrieval by visibility, refiner with error maps, unit of length, growth of the map | [`perception/rememsplat/README.md`](../perception/rememsplat/README.md) |
| Camera frames for many simulated worlds. PBR rasterization against raycasting, the shadow-map cost on a Hopper GPU, the EGL device of each renderer | [`integrations/mujofil/README.md`](../integrations/mujofil/README.md) |
| A real scene behind simulated objects. Splat training, gravity, scale and origin of a splat, per-pixel depth composite, frames-per-second budget of pixel RL | [`integrations/drone_mujoco/splat/README.md`](../integrations/drone_mujoco/splat/README.md) |
| Video generation in few steps. Flow-map steps between two noise levels, a curvature head, a teacher of 100 network calls. A CLIP score and a clip manifest | [`integrations/anyflow/README.md`](../integrations/anyflow/README.md) |
| Offline actor-critic agents. Behavior weight, expectile value, advantage-weighted actor, flow policy with a one-step actor, selection seeds and report seeds | [`reinforcement_learning/offline_actor_critic/README.md`](../reinforcement_learning/offline_actor_critic/README.md) |
| RL for an LLM agent. Tokens as actions, a critic with GAE against a group baseline, the KL to a reference model, the action mask | [`reinforcement_learning/llm_agent_rl/README.md`](../reinforcement_learning/llm_agent_rl/README.md) |
| LLM post-training on your own GPUs. Local trainer and generator, ratio parity, policy losses under a stale generator, groups without a signal, DPO margin, multi-teacher distillation and reward hacking | [`reinforcement_learning/post_training/README.md`](../reinforcement_learning/post_training/README.md) |
| From offline data to online rollouts. The unlearning dip, offline data in the online buffer, a warm-up with the offline policy. Action chunks, deployment on new seeds | [`reinforcement_learning/offline_to_online/README.md`](../reinforcement_learning/offline_to_online/README.md) |
| A vision-language policy as a measured service. Teacher and student, guided JSON, ground projection, calibration, TensorRT engines, ROS 2 QoS, the age of a decision | [`integrations/policy_api/README.md`](../integrations/policy_api/README.md) |
| Deployment of ROS 2 on Kubernetes: desired state, placement by label and GPU count, DDS discovery across pods, probes against QoS, rolling update, node loss, edge without the cloud | [`integrations/ros_k8s/README.md`](../integrations/ros_k8s/README.md) |
| Batch work on Kubernetes next to Slurm: shards, Indexed Job, retry for each index, a merge that refuses gaps, one image as OCI archive and SIF, a kubelet without root | [`integrations/pipeline_k8s/README.md`](../integrations/pipeline_k8s/README.md) |
| RL post-training of a frozen flow policy. Residual against noise steering, the image of the noise box, an oracle, a support probe | [`vla/flow_rl_steering/README.md`](../vla/flow_rl_steering/README.md) |
| A world action model as a policy. Video and action tokens in one transformer, sampler steps and guidance, packages. A LoRA loop with failure seeds, a gateway with network delay | [`vla/flux3_action/README.md`](../vla/flux3_action/README.md) |
| A humanoid VLA from its code to post-training. Backbone, embodiment slots, flow time, open-loop MSE, statistics of a data split, several seeds | [`vla/gr00t_n1/README.md`](../vla/gr00t_n1/README.md) |
| The port of a training recipe to a new library version. Data format, image normalization, decoder threads, many seeds on one GPU | [`imitation_learning/diffusion_pusht_rerun/lerobot07/README.md`](../imitation_learning/diffusion_pusht_rerun/lerobot07/README.md) |
| Formulas that you can drag: Kalman gain, Riccati equation, Bellman equation, PPO clip, attention. Spaced recall of 268 cards. | [`interactive_math/README.md`](../interactive_math/README.md) |
| Chapters 5, 7, 16, 19, 20 | No notebook exists. Read the chapter. |

## 8. Verification

Baseline on 2026-11-13, with all exercise blocks empty.

| Check | Result |
|---|---|
| Environment | `pixi install -e pora` passed. torch 2.15.0, jax 0.10.2, open3d 0.19.0, numpy 2.4.6. |
| Examples | 14 of 14 PASS. The slowest takes 9 s. |
| Exercises | 26 of 26 OPEN, 101 blocks, 0 filled. |
| Exercises stop at the first empty block | 26 of 26 stop with `NotImplementedError`. That is the correct baseline: no import fails, no data is missing. |
| `ch09/exercises/cnn.ipynb` | The CIFAR-10 download (170 MB) needs more than the 900 s limit. Run its cell once without a limit (see the notes below). |
| Lesson tests | `pixi run --frozen -e pora fund-test` on 2026-11-28: 220 passed, 6 skipped (7 lesson directories). On 2026-11-13 the result was 21 passed (one lesson). |
| OBC cross-check | `sbatch slurms/obc_check.sh` (Slurm 26013654): 49 passed with python-control. 10 of 13 OBC notebooks pass. |
| gtbook notebooks | `sbatch slurms/gtbook_notebooks.sh` (Slurm 26013600 and 26013688): 43 of 43 code notebooks pass. 18 notebooks have no code. |
| Landmark SLAM lesson | `sbatch slurms/landmark_slam.sh` (Slurm 26014067): 37 tests pass, 6,900 runs in 7 experiments. |
| MCL lesson | `sbatch slurms/mcl.sh` (Slurm 26014148): 53 tests pass, 3,400 runs in 280 s on 32 CPUs. |
| Mobile robotics course (D5b) | `mobile_robotics/check.py run --solution` on 2026-11-30: 14 of 14 lessons `DONE`, 299 tests passed. `check.py run` with the empty scaffolds: 14 of 14 `OPEN`, 0 failed. The studies on Slurm (26025295, 26025317, 26025304, 26033783) ended with status 0. |
| Object map lesson | `sbatch slurms/object_map_rerun.sh` (Slurm 26014509): 37 tests passed, 20 runs in 1 min 37 s on 8 CPUs. Precision 0.953, recall 0.954 over 5 seeds. With the web Viewer checks: 51 tests pass. |
| Ergodic control lesson | `sbatch slurms/ergodic_control.sh` (Slurm 26015262): 45 tests pass, 710 runs in 46.8 s on 32 CPUs. 6 of 6 sandbox notebooks pass. |
| Iterative MPC lesson | `sbatch slurms/iterative_mpc.sh` (Slurm 26171369): 32 tests pass, experiments E1 to E8 in 30 s on one CPU core. Lap error 0.0798 m with a cycle of 2.7 ms. |
| MPPI lesson | `sbatch slurms/mppi_lesson.sh` (Slurm 26171607): 47 tests pass. Experiments E1 to E7 take 154 s. The notebook runs 29 of 29 code cells. `slurms/mppi_accelerator.sh` (Slurm 26171642): the notebook selects the GPU by itself. |
| GPU MPC lesson | `sbatch slurms/mpcgpu_demo.sh` (Slurm 26171347, one A100, 55 min): the upstream programs build and run for 32 to 256 knots. `pixi run --frozen -e pora python -m pytest -q fundamentals/gpu_mpc`: 35 passed, 1 skipped. |
| XSoma lesson | `sbatch slurms/xsoma_lesson.sh` (Slurm 26171488): 55 trainings in 8 min 29 s. `sbatch slurms/xsoma_repro.sh` (Slurm 26171356, evaluation 26171455): 6 of 6 upstream runs pass the target. |
| Flow matching lesson | `pixi run --frozen -e pora python -m pytest -q fundamentals/flow_matching`: 42 tests pass in 12 s. `python -m fundamentals.flow_matching.experiments`: 9 experiments in 113 s on one CPU node (2026-12-08). |
| plain_slam lesson | `sbatch slurms/plain_slam.sh` (Slurm 26017718): 40 tests pass, 116 runs in 23 min with 10 workers. LIO: ATE 5.2 ± 0.9 cm on 132 m over 5 seeds. SLAM with the upstream loop parameters diverged in 5 of 5 seeds. With `error_average_th` 0.2 the ATE is 3.5 ± 0.2 cm. |
| exploy export step | `sbatch slurms/exploy_export.sh` on 2026-11-28 (Slurm 26014560): 60 exploy tests, 16 of our tests and 154 C++ tests passed. The ONNX file equals the PyTorch policy on 1,000 states (largest difference 7.63e-6). |
| RP1 audit and sim-to-sim | `sbatch slurms/rp1_audit.sh` on 2026-11-29 (Slurm 26017571): 67 tests passed. 6 shipped policies walk in plain MuJoCo: 0 falls in 240 episodes. |
| RP1 full training | `sbatch --export=ALL,MAX_ITERATIONS=9001 slurms/rp1_train.sh` (Slurm 26017925): 9,001 iterations in 5 h 15 min. Its policy tracks like the shipped one: forward speed error 0.034 against 0.022 m/s, not distinguishable on 20 paired commands. |
| Interactive math | `interactive_math/check.py --drag --wasm`, one run for each notebook, 2026-11-30: 41 of 41 notebooks pass all 8 checks. 612 tests pass. 369 of 369 draggable numbers change an output. Recall deck: 245 cards. The recall app passes 4 tests. |
| Interactive math, 45 notebooks | `interactive_math/check.py --drag --wasm interactive_math/`, one run, 2026-12-08: 45 of 45 notebooks pass all 8 checks. 658 tests pass. 399 of 399 draggable numbers change an output. Recall deck: 268 cards. The recall app passes 4 tests. |

| Note | What to do |
|---|---|
| CIFAR-10 download is slow from the cluster. | The download cell saves the data in `third_party/pora-exercises/ch09/exercises/data/`. Git does not track it. On a new machine, run the download cell one time without a limit. |
| `ch18/exercises/advantage_actor_critic.ipynb` starts a virtual display. | `Xvfb` is present on the nodes of our cluster at `/usr/bin/Xvfb`. No action is necessary. |
| Slider widgets do not move in a headless run. | The tool runs the cell with the start value. Use JupyterLab to move the slider. |
| The repository `pora-exercises` has no license file. | Do not publish your work copy. |
| The lesson code in `fundamentals/closed_loop/` solves the five `ch03` exercises. | Do the notebooks first. |
