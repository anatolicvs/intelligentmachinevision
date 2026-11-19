# TEACHING: The Learning Pipeline

One path from the book to a robot that moves. Each step has a text to read, code to run, and a check that proves you did it.

---

## 1. Overview

| Question | Answer |
|---|---|
| What do I learn? | Robot fundamentals: dynamics, control, perception, estimation, decisions, learning. |
| From which sources? | The book PoRA, its 40 notebooks, and the code of this repository. |
| What is new here? | The notebooks run on the cluster with one command. A tool counts your progress. |
| Where do I start? | Section 4, Quickstart. Then the path in section 6. |

| Term | Meaning |
|---|---|
| PoRA | The book "Principles of Robot Autonomy", <https://porabook.com/>. |
| chapter digest | Our summary of one chapter: `third_party/_digests/pora/NAME.md`. |
| upstream | The submodule `third_party/pora-exercises`. Never edit it. |
| work copy | The directory `pora_work/` in the repository root. You edit this one. |
| example | A complete notebook. It must run without an error. |
| exercise | A notebook with empty `YOUR CODE` blocks. You fill them. |
| block | The code between `YOUR CODE STARTS HERE` and `YOUR CODE ENDS HERE`. |
| lesson | Our own runnable code for one chapter, in `fundamentals/`. |

```mermaid
flowchart LR
    A[1: Read the chapter digest] --> B[2: Run the example notebook]
    B --> C[3: Fill the exercise blocks]
    C --> D[4: pora-status and pora-run: the tool checks]
    D --> E[5: Compare with the lesson code in fundamentals]
    E --> F[6: See the idea on the SO-101: SIM2REAL.md]
    F --> A
```

## 2. Core Architecture

```mermaid
flowchart TD
    UP[third_party/pora-exercises: upstream submodule, read only] -->|pora-init copies missing files| WORK[pora_work: your work copy, in git]
    WORK -->|you edit| WORK
    UP -->|block text| CMP{tools/pora_check.py: compare each block}
    WORK -->|block text| CMP
    CMP --> ST[pora_work/STATUS.md and status.json]
    WORK -->|pora-run executes headless| EX[pora_work/_executed: notebooks with outputs]
    EX --> ST
    ENV[pixi environment pora: Python 3.11] --> CMP
    ENV --> EX
```

| Part | Path | Role |
|---|---|---|
| Upstream | `third_party/pora-exercises/` | 40 notebooks, 15 chapter directories. Commit `02ee142`. |
| Work copy | `pora_work/` | Your answers. Git tracks it. Large data files stay out of git. |
| Tool | `tools/pora_check.py` | Makes the work copy, counts filled blocks, runs notebooks. |
| Environment | `pixi.toml`, feature `pora` | All packages for all 40 notebooks, plus `mujoco` and `pytest`. |
| Status | `pora_work/STATUS.md` | One row for each notebook. The tool writes it. |
| Chapter digests | `third_party/_digests/pora/` | 22 files. Equations, failure modes, links to the SO-101. |
| Lesson | `fundamentals/closed_loop/` | Chapter 3 as tested code. The first lesson. |
| ROS 2 lab | `integrations/ros2/` | The software layer of the book's chapter "software". |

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
| pixi | `module load maxwell pixi` |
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

Install the environment once:

```bash
cd repository root
module load maxwell pixi
pixi install -e pora
```

Make the work copy. The command never overwrites a file that exists:

```bash
cd repository root
pixi run -e pora pora-init
```

Open JupyterLab on the work copy:

```bash
cd repository root
pixi run -e pora pora-lab
```

The command prints a URL with a token. Forward the port from your laptop with `ssh -L 8890:localhost:8890 max-wng016`. Use the name of your node.

Count your progress. This command runs no notebook:

```bash
cd repository root
pixi run -e pora pora-status
```

Run the examples and the exercises that you filled:

```bash
cd repository root
pixi run -e pora pora-run
```

Run one chapter, with the open exercises too:

```bash
cd repository root
pixi run -e pora python tools/pora_check.py run --only ch03 --all
```

## 5. API/Interface

| Command | Action |
|---|---|
| `pora_check.py init` | Copies each upstream file that is missing in `pora_work/`. |
| `pora_check.py status` | Compares each block with upstream. Writes `STATUS.md`. |
| `pora_check.py run` | Runs the examples and the exercises with all blocks filled. Then writes `STATUS.md`. |
| `--only PREFIX` | Limits `run` to paths that start with `PREFIX`, for example `ch03` or `ch03/exercises/pid`. |
| `--all` | Runs the OPEN exercises too. They stop at the first empty block. |
| `--timeout N` | Seconds for one cell. Default 1800. |

| Rule of the tool | Detail |
|---|---|
| Where is a block? | In the notebook, and in each local `.py` file that the notebook imports. |
| When is a block "filled"? | When its text differs from the upstream text. White space does not count. |
| What if you delete the markers? | The file counts as open. Keep the two marker lines. |
| What if you change a block after a run? | The tool drops the old run record. Run again. |
| Where are the run outputs? | `pora_work/_executed/`, same paths. Open them to see plots and errors. |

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

| Step | Notebook in `pora_work/` | Type | Read first | Done when | On the SO-101 |
|---|---|---|---|---|---|
| A1 | `ch01/numerical_integration.ipynb` | X | [modeling-robot-dynamics](_digests/pora/modeling-robot-dynamics.md) | It runs. You can name two integration schemes. | Physics step 0.005 s inside a control step. |
| A2 | `ch01/exercises/simulation.ipynb` | E 4 | same | Your integrators simulate the damped pendulum and the bicycle. | You wrote a small simulator. |
| A3 | `ch01/exercises/nonholonomic_wheeled_robot_dynamics.ipynb` | E 2 | same | The wheeled robot follows its inputs in the plot. | Background. |
| A4 | `ch01/exercises/double_integrator_dynamics.ipynb` | E 2 | same | The batched dynamics class runs for many states at once. | Many arms at once is the idea of GPU simulation. |
| A5 | `ch03/lqr.ipynb` | X | [closed-loop-control](_digests/pora/closed-loop-control.md) | It prints two eigenvalues with a negative real part. | Baseline for value functions. |
| A6 | `ch03/jax_linearization.ipynb` | X | same | It prints $A$ and $B$ of the pendulum. | Linear model near a pose. |
| A7 | `ch03/exercises/pid_control.ipynb` | E 3 | same | Closed-loop eigenvalues are stable. The pendulum settles from 80 degrees. | The servo PD loop. |
| A8 | `ch03/exercises/cartpole_lqr_control.ipynb` | E 3 | same | $K_\infty$ has the sizes 0.73, 231.85, 4.22, 68.25. The pole balances from 45 degrees. | Gain from a model, not by hand. |
| A9 | `ch03/exercises/cartpole_iterative_lqr.ipynb` | E 3 | same | Open loop fails the swing-up. Closed loop succeeds. | Why a plan needs feedback. |
| A10 | `ch03/exercises/linear_mpc.ipynb` | E 1 | same | The DARE terminal cost gives a lower closed-loop cost than $Q_f = Q$. | Action chunks are a receding horizon. |
| A11 | **Lesson:** [`fundamentals/closed_loop/README.md`](../fundamentals/closed_loop/README.md) | code | same | `pixi run -e pora fund-test` prints `21 passed`. You explain the SO-101 table. | PD, PID and LQR on the arm model. |

The numbers in A8 to A10 come from our lesson code, which solves the same problems. Do the notebook first.
The sign of $K_\infty$ depends on the convention $u = K\tilde{s}$ or $u = -K\tilde{s}$.

### Block B: Decisions and learning

Why second: this is the theory under PPO, the algorithm that trains the SO-101 policy.

| Step | Notebook | Type | Read first | Done when | On the SO-101 |
|---|---|---|---|---|---|
| B1 | `ch17/exercises/markovian_drone.ipynb` | E 3 | [decision-making](_digests/pora/decision-making.md) | Dynamic programming gives a policy. The simulated drone follows it. | The Bellman equation under every RL method. |
| B2 | `ch18/policy_iteration.ipynb` | X | [reinforcement-learning](_digests/pora/reinforcement-learning.md) | It runs. You explain policy evaluation and policy improvement. | Actor and critic do these two jobs. |
| B3 | `ch18/exercises/widget_sales.ipynb` | E 3 | same | Q-learning and value iteration give similar profit curves. | Learning without a model. |
| B4 | `ch18/exercises/cartpole_balance.ipynb` | E 11 | same | Deep Q-learning and REINFORCE balance `CartPole-v1`. | `reinforcement_learning/exercises/ex2_dqn.py`. |
| B5 | `ch18/exercises/advantage_actor_critic.ipynb` | E 3 | same | The A2C return on `LunarLanderContinuous-v3` rises in training. | PPO is A2C with a clipped step. |
| B6 | Course code: `reinforcement_learning/exercises/ex3_ppo.py` | code | `reinforcement_learning/README.md` | Your PPO trains the SO-100 task. | The same algorithm as the playground run. |
| B7 | [`SIM2REAL.md`](SIM2REAL.md), sections 7 to 9 | reading | | You explain each reward term and each PPO number. | The real training. |

The book stops at A2C. PPO, GAE and SAC are not in it. Read the papers that `reinforcement_learning/README.md` names.

### Block C: Cameras

Why third: the policy for the real arm sees the cube only through the wrist camera.

| Step | Notebook | Type | Read first | Done when | On the SO-101 |
|---|---|---|---|---|---|
| C1 | `ch06/exercises/camera_extrinsics.ipynb` | E 6 | [camera-models](_digests/pora/camera-models.md) | Your homography projects the chessboard corners onto the image. | Where the camera is. |
| C2 | `ch06/exercises/camera_intrinsics.ipynb` | E 6 | same | You get an intrinsic matrix from the 23 chessboard images. | Focal length and center of the USB camera. |
| C3 | `ch06/sift_feature_matching.ipynb` | X | same | It runs and draws the matches. | Background. |
| C4 | `ch08/exercises/correlation_filter.ipynb` | E 2 | [classical-perception](_digests/pora/classical-perception.md) | Your filter blurs the test image. | The image is shrunk to 16 x 16 by such a filter. |
| C5 | `ch09/exercises/cnn.ipynb` | E 3 | [deep-learning-perception](_digests/pora/deep-learning-perception.md) | Your CNN trains on CIFAR-10. You read the confusion matrix. | The CNN encoder of the vision policy. |
| C6 | `ch10/exercises/object_detection.ipynb` | E 2 | [object-detection](_digests/pora/object-detection.md) | Two detectors draw boxes on the three test images. | A success check from a camera. |
| C7 | `ch08/exercises/icp.ipynb` | E 3 | classical-perception | Your ICP aligns the two bunny point clouds. | Depth camera work, later. |

Hand-eye calibration is not in the book and not in any repository here. Use `cv2.calibrateHandEye`.

### Block D: Noise and estimation

Why fourth: real sensors are noisy, biased and late. The simulator must imitate that. Section 8 of `SIM2REAL.md` lists how.

| Step | Notebook | Type | Read first | Done when | On the SO-101 |
|---|---|---|---|---|---|
| D1 | `ch11/discrete_bayes.ipynb` | X | [localization-filtering](_digests/pora/localization-filtering.md) | It runs. You explain predict and update. | Observation noise is a measurement model. |
| D2 | `ch12/exercises/kalman_filter.ipynb` | E 2 | [approximate-filters](_digests/pora/approximate-filters.md) | The landmark estimates converge. The error ellipses shrink. | A filter for the joint speed. |
| D3 | `ch12/ekf_ukf_range_bearing.ipynb` | X | same | It runs and compares the two filters. | Background. |
| D4 | `ch15/exercises/kalman_sensor_fusion.ipynb` | E 6 | [sensor-fusion](_digests/pora/sensor-fusion.md) | The fused position is better than each sensor alone. | Bias and delay: the two main gaps. |

### Block E: Software

Why fifth: you now have algorithms. A robot needs them as programs that talk to each other.

| Step | Material | Read first | Done when |
|---|---|---|---|
| E1 | [`_digests/ros2.md`](_digests/ros2.md), Quickstart | [software](_digests/pora/software.md) | `pixi run -e ros ros-smoke` prints `SMOKE TEST PASSED`. |
| E2 | ROS 2 stages R1 to R6 in the same digest | | Each stage has its own check. |
| E3 | A state machine (Idle, Homing, Running, Stopped) around the commander node | [finite-state-machines](_digests/pora/finite-state-machines.md) | The arm stops on each fault that you inject. |

The book has no notebook for chapter 16 (state machines). E3 is your own design.

### Block F: The SO-101 pipeline

| Step | Material | Done when |
|---|---|---|
| F1 | [`SIM2REAL.md`](SIM2REAL.md), all sections | You explain why the state policy cannot run on the real arm. |
| F2 | `SIM2REAL.md`, section 10 | You run the sim-to-sim check and read `sim2sim_cpp.json`. |
| F3 | `imitation_learning/`, then `slurms/physicalai_fit.sh` | ACT trains. Read [imitation-learning](_digests/pora/imitation-learning.md) first. |
| F4 | [`NAVIGATION.md`](NAVIGATION.md), stages 9 to 11 | The real arm, when it arrives. |

### Block G: The complete picture

Do these when you need them. A fixed-base arm with a learned policy does not use them directly.

| Notebook | Type | Topic | Chapter digest |
|---|---|---|---|
| `ch02/tpbvp.ipynb`, `zermelos_problem.ipynb`, `free_final_time_optimal_control.ipynb`, `differentially_flat_planar_quadrotor.ipynb` | X | Open-loop optimal control | [open-loop-control](_digests/pora/open-loop-control.md) |
| `ch02/exercises/unicycle_optimal_control.ipynb` | E 6 | Unicycle optimal control | same |
| `ch03/exercises/unicycle_trajectory_tracking.ipynb` | E 4 | Flatness-based tracking. Our lesson has it too. | closed-loop-control |
| `ch04/prm_star.ipynb` | X | Sampling-based planning | [motion-planning](_digests/pora/motion-planning.md) |
| `ch04/exercises/a_star.ipynb`, `rrt.ipynb` | E 5, E 4 | A* and RRT | same |
| `ch13/exercises/ekf_localization.ipynb`, `particle_filter_localization.ipynb` | E 5, E 3 | Robot localization | [robot-localization](_digests/pora/robot-localization.md) |
| `ch14/pose_graph_slam.ipynb`, `range_bearing_ekf_slam.ipynb` | X | SLAM examples | [slam](_digests/pora/slam.md) |
| `ch14/exercises/ekf_slam.ipynb` | E 6 | EKF SLAM | same |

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

## 7. What the book does not give, and where to get it

| Topic | Source in this repository |
|---|---|
| PPO, GAE, SAC | `reinforcement_learning/`, [`SIM2REAL.md`](SIM2REAL.md) section 9 |
| Action chunking, ACT, VLA | `imitation_learning/`, the `physical-ai-studio` digest |
| Sim-to-real method | [`SIM2REAL.md`](SIM2REAL.md) |
| GPU-parallel simulation | The `mujoco_playground` digest |
| ROS 2 in practice | [`_digests/ros2.md`](_digests/ros2.md), `integrations/ros2/` |
| Chapters 5, 7, 16, 19, 20 | No notebook exists. Read the chapter digest. |

## 8. Verification

Baseline on 2026-11-13, with all exercise blocks empty. Command: `python tools/pora_check.py run --all --timeout 900`.

| Check | Result |
|---|---|
| Environment | `pixi install -e pora` passed. torch 2.15.0, jax 0.10.2, open3d 0.19.0, numpy 2.4.6. |
| Work copy | `pora-init` copied 94 files. |
| Examples | 14 of 14 PASS. The slowest takes 9 s. |
| Exercises | 26 of 26 OPEN, 101 blocks, 0 filled. |
| Exercises stop at the first empty block | 26 of 26 stop with `NotImplementedError`. That is the correct baseline: no import fails, no data is missing. |
| `ch09/exercises/cnn.ipynb` | The first run stopped in the CIFAR-10 download (170 MB, slower than the 900 s limit). The data is in the work copy now. |
| Lesson tests | `pixi run -e pora fund-test`: 21 passed. |

| Note | What to do |
|---|---|
| CIFAR-10 download is slow from the cluster. | The data is in `pora_work/ch09/exercises/data/` on this machine. Git does not track it. On a new machine, run the download cell one time without a limit. |
| `ch18/exercises/advantage_actor_critic.ipynb` starts a virtual display. | `Xvfb` is present on the Maxwell nodes at `/usr/bin/Xvfb`. No action is necessary. |
| Slider widgets do not move in a headless run. | The tool runs the cell with the start value. Use JupyterLab to move the slider. |
| The repository `pora-exercises` has no license file. | Keep `pora_work/` in this private repository. Do not publish it. |
| The lesson code in `fundamentals/closed_loop/` solves the five `ch03` exercises. | Do the notebooks first. |
