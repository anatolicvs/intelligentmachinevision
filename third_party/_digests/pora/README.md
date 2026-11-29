# Principles of Robot Autonomy: Chapter Digests

Source: <https://porabook.com/book/>. Each file digests one chapter in full.
The raw chapter text is in `third_party/_web/pora/`. The notebooks are in `third_party/pora-exercises/`.

Each digest has the same seven sections. They are: Core Idea, Chapter Map, Key Results, Assumptions and Failure Modes.
Then: Use in Our Project, Exercises, Further Reading.
A line that starts with "Judgment:" is the opinion of the digest author, not a statement of the book.

```mermaid
flowchart LR
    subgraph Act [Part I: Act]
        C1[1 Dynamics] --> C2[2 Open-loop control] --> C3[3 Closed-loop control] --> C4[4 Motion planning]
    end
    subgraph See [Part II: See]
        C5[5 Sensors] --> C6[6 Camera models] --> C7[7 Stereo, SFM] --> C8[8 Classical perception] --> C9[9 Deep perception] --> C10[10 Detection]
    end
    subgraph Think1 [Part III: Estimate]
        C11[11 Bayes filter] --> C12[12 KF, EKF, UKF, PF] --> C13[13 Localization] --> C14[14 SLAM] --> C15[15 Sensor fusion]
    end
    subgraph Think2 [Part IV: Decide]
        C16[16 State machines] --> C17[17 MDP, dynamic programming] --> C18[18 Reinforcement learning] --> C19[19 Imitation learning]
    end
    C3 --> C17
    C6 --> C13
    C12 --> C15
    C17 --> C18
    C3 -.LQR is dynamic programming.-> C18
```

## Chapter Table

| Ch. | Digest | Notebooks | Weight for the SO-101 project | Best link to the project |
|---|---|---|---|---|
| 0 | [preface](preface.md) | none | Low | The See, Think, Act loop. |
| 0 | [software](software.md) | none | Low | ROS concepts. The playground stack does not use ROS. |
| 1 | [modeling-robot-dynamics](modeling-robot-dynamics.md) | `ch01` | High | Simulation time step against control time step in the SO-101 model and task. |
| 2 | [open-loop-control](open-loop-control.md) | `ch02` | Medium | The quintic spline in `robot_control_mdps/exercises/ex2.py`. |
| 3 | [closed-loop-control](closed-loop-control.md) | `ch03` | High | The policy gives delta actions. A PD loop in the MJCF tracks them. |
| 4 | [motion-planning](motion-planning.md) | `ch04` | Low | No planner in the pipeline. Shaped rewards act as a potential field. |
| 5 | [robot-sensors](robot-sensors.md) | none | Medium | Bias and noise terms of the simulated sensors. |
| 6 | [camera-models](camera-models.md) | `ch06` | High | Intrinsics and extrinsics of the wrist and overhead cameras. |
| 7 | [stereo-vision](stereo-vision.md) | none | Medium | Triangulate the cube from two views for a metric success check. |
| 8 | [classical-perception](classical-perception.md) | `ch08` | Medium | A color-threshold cube detector as the cheapest success check. |
| 9 | [deep-learning-perception](deep-learning-perception.md) | `ch09` | Medium | The CNN encoder of `SO101PickCubeVision`. |
| 10 | [object-detection](object-detection.md) | `ch10` | Medium | Detection for evaluation and data filtering, not in front of the policy. |
| 11 | [localization-filtering](localization-filtering.md) | `ch11` | Low | The observation noise model is a measurement model. |
| 12 | [approximate-filters](approximate-filters.md) | `ch12` | Medium | A Kalman filter for the finite-difference joint velocity. |
| 13 | [robot-localization](robot-localization.md) | `ch13` | Low | Data association and gating of cube detections. |
| 14 | [slam](slam.md) | `ch14` | Low | Real-to-sim scene capture. System identification is the same least squares. |
| 15 | [sensor-fusion](sensor-fusion.md) | `ch15` | High | Bias and delay: check that the real values lie inside the randomized ranges. |
| 16 | [finite-state-machines](finite-state-machines.md) | none | Low | Task sequencing around a learned skill. |
| 17 | [decision-making](decision-making.md) | `ch17` | High | MDP and dynamic programming, the base of every RL method. |
| 18 | [reinforcement-learning](reinforcement-learning.md) | `ch18` | Highest | DQN, PPO and SAC in `reinforcement_learning/`, PPO in the playground. |
| 19 | [imitation-learning](imitation-learning.md) | none | Highest | Behavior cloning and DAgger in `imitation_learning/`, ACT and SmolVLA. |
| 20 | [prospects](prospects.md) | none | Low | Where the field goes after the book. |

The weight column is a judgment for a fixed-base arm with learned policies. A mobile robot gives Part III a high weight.

## Reading Order for This Project

1. Read chapters 17, 18 and 19 first. They explain the code that already trains.
2. Read chapters 1 and 3 next. They explain the simulator and the low-level control under the policy.
3. Read chapters 6 and 15 before the real arm arrives. They set the calibration and delay checks.
4. Read chapters 5, 7, 8, 9, 10 and 12 when you build the success check and the camera setup.
5. Read chapters 2, 4, 11, 13, 14 and 16 for the complete picture.

## What the Book Does Not Cover

| Gap | Where to get it |
|---|---|
| PPO, SAC, GAE, target networks | The papers named in `reinforcement_learning/README.md`, the SB3 PPO page. Chapter 18 stops at A2C and Dyna-Q. |
| ACT, diffusion policy, action chunking, VLA | The `physical-ai-studio` digest. Chapter 19 covers behavior cloning, DAgger and inverse RL. |
| A bound for covariate shift | Not in chapter 19. The chapter describes the effect in words. |
| Hand-eye calibration | `cv2.calibrateHandEye`. No package in `examples-monorepo` has it. |
| Semidefinite and GPU MPC | The `TinySDP` and `MPCGPU` papers and digests. |
| Sim-to-real method for manipulation | `mujoco_playground` deploy README, `NAVIGATION.md`. |
| GPU-parallel simulation | `mujoco_playground` and `mjlab-agility` digests. |
| Stability and safety of learned controllers | arXiv 2610.29187, in `web_sources.md`. |

## Errors Found in the Book Text

Report these on the book site if you confirm them. Each digest follows the version named here.

| Chapter | Observation |
|---|---|
| 1 | Algorithm 1.1 names `ch01/simulation.ipynb`. The complete example is `ch01/numerical_integration.ipynb`. |
| 3 | The delta-input MPC cost prints the first term as $`y_k^T Q \bar{x}_k`$. A likely typo. |
| 3 | The LQR gain sign differs between the text ($`K = R^{-1}B^TP`$, $`u=-Kx`$) and Algorithm 3.2.1. |
| 3 | The JAX listing writes `(1/m*l**2)*u`. The equation has $`1/(ml^2)`$. |
| 4 | Two theorems have the number 4.1. Section 4.3 defines "complete" with "the optimal path". |
| 6 and 7 | The essential matrix gives two solutions in chapter 6 and four candidates in chapter 7. |
| 10 | The YOLO loss text mentions a square root on width and height. The printed formula has none. |
| 12 | The EKF code listing differs from Algorithm 2 of the same chapter. |
| 14 | FastSLAM: the text writes $`Q_t`$ in the innovation covariance, Algorithm 3 writes $`R_t`$. |
| 18 | The value-approximation loss prints without a square. The A2C critic step prints a plus sign. |
