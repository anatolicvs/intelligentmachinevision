# pora-exercises

## Overview

`pora-exercises` holds the Jupyter exercises of the book "Principles of Robot Autonomy".
The Stanford Autonomous Systems Lab (StanfordASL) publishes it.
Upstream URL: `https://github.com/StanfordASL/pora-exercises.git`.
License: not found in repo.
The repo holds 40 notebooks in 15 chapter directories (`ch01` to `ch18`, with gaps).
"Exercise" notebooks contain `YOUR CODE` blocks. "Example" notebooks are complete.

## Core Architecture

```mermaid
flowchart LR
    ENV[environment.yml: conda env pora] --> NB
    subgraph Chapter directory chNN
        EXA[chNN/*.ipynb: complete examples]
        NB[chNN/exercises/*.ipynb: YOUR CODE blocks]
        PY[chNN/exercises/*.py: helpers, some with YOUR CODE blocks]
        DATA[images, .ply point clouds, yolov5s.pt]
    end
    PY --> NB
    DATA --> NB
    A[ch01-04: dynamics, optimal control, control, planning] --> B[ch06-10: cameras, vision, CNN, detection]
    B --> C[ch11-15: Bayes filter, Kalman, localization, SLAM, fusion]
    C --> E[ch17-18: MDP, reinforcement learning]
```

| Directory | Role |
|---|---|
| `ch01/` | Numerical integration and robot dynamics simulation. |
| `ch02/` | Open-loop optimal control and trajectory generation. |
| `ch03/` | Closed-loop control: PD, LQR, iLQR, MPC, trajectory tracking. |
| `ch04/` | Motion planning: A*, RRT, PRM*. |
| `ch06/` | Camera calibration and SIFT features. 23 chessboard images. |
| `ch08/` | Image filters and ICP. Two Stanford bunny `.ply` files. |
| `ch09/` | CNN on CIFAR-10. |
| `ch10/` | Object detection. Holds `yolov5s.pt` and 3 test images. |
| `ch11/` to `ch15/` | Bayes filter, Kalman filters, localization, SLAM, sensor fusion. |
| `ch17/`, `ch18/` | MDP value iteration and reinforcement learning. |
| `environment.yml` | Conda env `pora`, Python 3.11. |

The repo has no `ch05`, `ch07` or `ch16` directory. Chapter titles are not found in repo.

## Key Facts

Type E is an exercise with `YOUR CODE` blocks. Type X is a complete example.

| Chapter | Notebook path | Type | Topic | Libraries used |
|---|---|---|---|---|
| ch01 | `ch01/numerical_integration.ipynb` | X | Numerical integration | numpy, matplotlib |
| ch01 | `ch01/exercises/simulation.ipynb` | E | Ex 1: numerical integration methods | numpy, scipy, matplotlib |
| ch01 | `ch01/exercises/nonholonomic_wheeled_robot_dynamics.ipynb` | E | Ex 2: nonholonomic wheeled robot simulation | numpy, matplotlib, `dynamics.py` |
| ch01 | `ch01/exercises/double_integrator_dynamics.ipynb` | E | Ex 3: double integrator simulation | numpy, matplotlib, `dynamics.py` |
| ch02 | `ch02/tpbvp.ipynb` | X | Two-point boundary value problems | numpy, scipy, matplotlib |
| ch02 | `ch02/zermelos_problem.ipynb` | X | Zermelo's problem by direct methods | numpy, scipy, matplotlib |
| ch02 | `ch02/free_final_time_optimal_control.ipynb` | X | Free final time optimal control | numpy, scipy, matplotlib |
| ch02 | `ch02/differentially_flat_planar_quadrotor.ipynb` | X | Differential flatness, planar quadrotor trajectory | numpy, `utils.py` |
| ch02 | `ch02/exercises/unicycle_optimal_control.ipynb` | E | Ex 5: unicycle optimal control | jax, matplotlib |
| ch03 | `ch03/lqr.ipynb` | X | Infinite-horizon continuous-time LQR | numpy, scipy, matplotlib |
| ch03 | `ch03/jax_linearization.ipynb` | X | Automatic differentiation and linearization | jax |
| ch03 | `ch03/exercises/pid_control.ipynb` | E | Ex 1: PD control of an inverted pendulum | jax, numpy, scipy, matplotlib |
| ch03 | `ch03/exercises/cartpole_lqr_control.ipynb` | E | Ex 2: cart-pole LQR | numpy, matplotlib, `cartpole_utils.py` |
| ch03 | `ch03/exercises/cartpole_iterative_lqr.ipynb` | E | Ex 3: cart-pole iLQR | jax, numpy, matplotlib, `cartpole_utils.py` |
| ch03 | `ch03/exercises/linear_mpc.ipynb` | E | Ex 4: linear MPC | cvxpy, numpy, scipy, tqdm, matplotlib |
| ch03 | `ch03/exercises/unicycle_trajectory_tracking.ipynb` | E | Ex 5: extended unicycle trajectory tracking | numpy, `unicycle_utils.py` |
| ch04 | `ch04/prm_star.ipynb` | X | PRM* sampling-based planning | numpy, scipy, shapely, matplotlib |
| ch04 | `ch04/exercises/a_star.ipynb` | E | Ex 1: A* planning | numpy, scipy, shapely, matplotlib, `a_star.py` |
| ch04 | `ch04/exercises/rrt.ipynb` | E | Ex 2: RRT planning (blocks in `rrt.py`) | numpy, shapely, matplotlib, `rrt.py` |
| ch06 | `ch06/sift_feature_matching.ipynb` | X | SIFT feature matching | cv2, numpy, matplotlib |
| ch06 | `ch06/exercises/camera_extrinsics.ipynb` | E | Ex 1: camera extrinsics (blocks in `camera_calibration.py`) | numpy, matplotlib, ipywidgets |
| ch06 | `ch06/exercises/camera_intrinsics.ipynb` | E | Ex 2: camera intrinsics (blocks in `camera_calibration.py`) | `camera_calibration.py` |
| ch08 | `ch08/exercises/correlation_filter.ipynb` | E | Ex 1: correlation and Gaussian smoothing filters | cv2, numpy, scipy, matplotlib |
| ch08 | `ch08/exercises/icp.ipynb` | E | Ex 2: ICP point cloud registration | open3d, sklearn, cv2, numpy, ipywidgets |
| ch09 | `ch09/exercises/cnn.ipynb` | E | Ex 1: CNN on CIFAR-10 | torch, torchvision, sklearn, numpy |
| ch10 | `ch10/exercises/object_detection.ipynb` | E | Ex 1: object detection with YOLOv5 | torch, torchvision, numpy |
| ch11 | `ch11/discrete_bayes.ipynb` | X | Discrete Bayes filter | numpy, scipy, ipywidgets |
| ch12 | `ch12/ekf_ukf_range_bearing.ipynb` | X | EKF against UKF, range-bearing sensor | numpy, matplotlib |
| ch12 | `ch12/exercises/kalman_filter.ipynb` | E | Ex 1: Kalman filter for landmark localization | numpy, matplotlib |
| ch13 | `ch13/exercises/ekf_localization.ipynb` | E | Ex 1: EKF robot localization | numpy, matplotlib |
| ch13 | `ch13/exercises/particle_filter_localization.ipynb` | E | Ex 2: particle filter localization | numpy, scipy, matplotlib |
| ch14 | `ch14/pose_graph_slam.ipynb` | X | Pose-graph SLAM against dead reckoning | numpy, matplotlib, `slam_utils.py` |
| ch14 | `ch14/range_bearing_ekf_slam.ipynb` | X | EKF SLAM with a range-bearing sensor | numpy, matplotlib, `slam_utils.py` |
| ch14 | `ch14/exercises/ekf_slam.ipynb` | E | Ex 1: EKF SLAM | numpy, matplotlib |
| ch15 | `ch15/exercises/kalman_sensor_fusion.ipynb` | E | Ex 2: Kalman sensor fusion | numpy, scipy, `utils.py` |
| ch17 | `ch17/exercises/markovian_drone.ipynb` | E | Ex 3: Markovian drone (MDP) | numpy, matplotlib |
| ch18 | `ch18/policy_iteration.ipynb` | X | Grid world policy iteration | numpy, scipy, ipywidgets, `grid_world.py` |
| ch18 | `ch18/exercises/widget_sales.ipynb` | E | Ex 1: Q-learning, widget sales | numpy, matplotlib |
| ch18 | `ch18/exercises/cartpole_balance.ipynb` | E | Ex 2: cart-pole balance (blocks in `q_learning.py`, `reinforce.py`) | torch, gymnasium `CartPole-v1` |
| ch18 | `ch18/exercises/advantage_actor_critic.ipynb` | E | Ex 3: A2C on `LunarLanderContinuous-v3` | jax, equinox, optax, gymnasium, pyvirtualdisplay, cv2 |

| Item | Value | Source |
|---|---|---|
| Python | 3.11 | `environment.yml` |
| Conda packages | jupyter, numpy, jax, matplotlib, shapely, scipy, seaborn, pytorch, tqdm, cvxpy | `environment.yml` |
| Pip packages | `gymnasium[box2d]`, equinox, optax, opencv-python, pyvirtualdisplay, torchvision, ultralytics, open3d | `environment.yml` |
| System packages | swig, ffmpeg, xvfb | `README.md` |
| GPU need | None. `ch09/exercises/cnn.ipynb` selects `cuda` when it is available. | notebook |
| Supported robots | No real robot. Simulated models: unicycle, double integrator, cart-pole, planar quadrotor, lunar lander. | notebooks |
| Solutions | Not found in repo. | - |

## Quickstart

The upstream `README.md` asks for conda and `sudo apt install swig ffmpeg xvfb`. Neither is possible on the cluster.
This repository replaces both with the pixi environment `pora`. Tested on 2026-11-13.
Install pixi (<https://pixi.sh>). Run the commands from the repository root.

```bash
pixi install -e pora
pixi run -e pora pora-init
pixi run -e pora pora-run
```

`pora-init` copies the notebooks to the work copy `pora_work/`. Do not edit the submodule.
`pora-run` runs the 14 example notebooks without a browser and writes `pora_work/STATUS.md`.
The full workflow, the learning order and the check for each notebook are in [`../TEACHING.md`](../TEACHING.md).

## How to Use It for Learning

| Order | Notebooks | What they teach | Sim-to-real value |
|---|---|---|---|
| 1 | `ch01` (3 exercises) | Euler and Runge-Kutta steps, a simulator loop | You write the simulator that all later exercises use. |
| 2 | `ch03` exercises 1 to 4 | PD, LQR, iLQR, linear MPC on pendulum and cart-pole | The classical control baseline before RL. |
| 3 | `ch18` (3 exercises, 1 example) | Policy iteration, Q-learning, REINFORCE, A2C | Small RL algorithms from scratch in torch and jax. |
| 4 | `ch12`, `ch13` | Kalman filter, EKF, particle filter | State estimation for a real robot with noisy sensors. |
| 5 | `ch06` | Camera intrinsics and extrinsics from chessboard images | Needed before any camera goes on a robot. |
| 6 | `ch04` | A* and RRT | Path planning for a mobile base. |
| 7 | `ch02`, `ch03` exercise 5 | Unicycle optimal control and tracking | Maps directly to a differential-drive robot. |
| 8 | `ch08`, `ch09`, `ch10`, `ch14`, `ch15`, `ch17` | ICP, CNN, YOLOv5, EKF SLAM, sensor fusion, MDP | Do these as the need comes. |

| Target | Result |
|---|---|
| Slurm cluster, headless | Notebooks with numpy, scipy, jax, cvxpy and torch only need no display. |
| Slurm cluster, GPU node | `ch09` CNN training uses the GPU. No other notebook needs it. |
| Needs a virtual display | `ch18/exercises/advantage_actor_critic.ipynb` starts `pyvirtualdisplay`, which needs the `Xvfb` program. |
| Needs a browser session | `ipywidgets` sliders in `ch06/exercises/camera_extrinsics.ipynb`, `ch08/exercises/icp.ipynb`, `ch11/discrete_bayes.ipynb`, `ch18/policy_iteration.ipynb`. |
| Real robot | Not needed. The repo has no hardware code. |

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| `open3d` 0.18 with `numpy` 2 stops the kernel in `ch08/exercises/icp.ipynb`. | The pixi environment `pora` pins `open3d >= 0.19`. |
| 9 notebooks name a kernel `python2`. | `tools/pora_check.py` starts each notebook with the kernel `python3`. In JupyterLab, select the Python 3 kernel. |
| The README requires `sudo apt install swig ffmpeg xvfb`. The cluster gives no root. | Use the pixi environment `pora`. It takes `swig` and `ffmpeg` from conda-forge. Tested. |
| `gymnasium[box2d]` builds Box2D with `swig`. | The pixi environment `pora` has `swig`. The build passed. |
| `ch18/exercises/advantage_actor_critic.ipynb` needs the `Xvfb` program. | The test node of our cluster has `/usr/bin/Xvfb`. Check other nodes with `which Xvfb`. |
| `ch09/exercises/cnn.ipynb` downloads CIFAR-10 (170 MB). The download is slow from the cluster. | Run the download cell one time without a time limit. |
| `ch10` uses YOLOv5. `yolov5s.pt` is in the repo; other model sizes are not. | Keep the `yolov5s` model, or allow a download. |
| Some exercises keep the `YOUR CODE` blocks in a `.py` file, not in the notebook. | Edit `rrt.py`, `a_star.py`, `camera_calibration.py`, `q_learning.py`, `reinforce.py`. |
| The notebook imports use local module names (`utils`, `dynamics`). | Start Jupyter with the notebook directory as the working directory. |
| Exercise numbers have gaps (for example `ch02` has Ex 5 only, `ch15` has Ex 2 only). | Read the book for the missing exercises. They are not in the repo. |
| The repo has no solutions and no tests. | Check a result against the complete example notebook of the same chapter. |
| The repo has no license file. | Do not redistribute the notebooks. |
| `.gitignore` excludes `lunar_lander_outputs/`, `cartpole_outputs/` and `*cifar*`. | Expect these output directories after the RL and CNN runs. |
