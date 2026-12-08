# SIM2REAL: One Policy, Three Worlds

This document shows how a policy for the SO-101 arm moves between three worlds.
The worlds are the training simulator, a second simulator and the real arm.
Every fact names its source file. Code reading and tests: 2026-11-13.
The line numbers refer to `mujoco_playground` at commit `9de9938`.

| Path prefix in this document | Full path below `third_party/` |
|---|---|
| `MP/` | `mujoco_playground/mujoco_playground/` |
| `PICK/` | `mujoco_playground/mujoco_playground/tasks/manipulation/pick_cube/` |
| `SO101/` | `mujoco_playground/mujoco_playground/robots/so101/` |
| `ROOT/` | The repository root, one level above `third_party/`. |

---

## 1. What this pipeline does

**Task.** The arm sees a cube on the table. It picks the cube and brings it to a target point in the air.

**Problem.** We train in a simulator, because a simulator is fast and cannot break. But a simulator is never equal to the real arm.
A policy that works in the simulator can fail on the real arm. This difference is the **sim-to-real gap**.

**Method.** We move the policy through three worlds. Each world is harder than the one before. A failure is cheap in the first two.

```mermaid
flowchart LR
    W1[World 1: training simulator. MuJoCo Warp on the GPU, 4096 arms at once] --> W2[World 2: second simulator. Plain MuJoCo on the CPU, 1 arm]
    W2 --> W3[World 3: real SO-101 arm]
    W3 -->|logs show a gap| FIX[Measure the arm, correct the model, widen the randomization]
    FIX --> W1
```

| World | Name of the step | What a failure tells you | State here |
|---|---|---|---|
| 1 to 2 | Sim-to-sim | The policy uses a quirk of the training simulator. | Tested. Section 10. |
| 2 to 3 | Sim-to-real | The model of the arm, the camera or the timing is wrong. | Not tested. No arm yet. |

### One-page summary

<details open>
<summary><b>1. Two policies. Know which one you have.</b></summary>

| | State policy | Vision policy |
|:---|:---|:---|
| **Environment name** | `SO101PickCube` | `SO101PickCubeVision` |
| **Sees the cube through** | Its exact position, from the simulator | The wrist camera, 16 x 16 pixels |
| **Control rate** | 50 Hz | 10 Hz |
| **Action** | Joint target, as an offset from the hover pose | Joint increment for each step |
| **Runs on the real arm** | **No.** No sensor gives the cube position. | **Yes.** The deploy code loads this one. |
| **Use** | Fast practice: 20 min of training | The real pipeline: 2 h 38 min of training |

</details>

<details open>
<summary><b>2. Three tools close the gap.</b></summary>

| Tool | Purpose | Section |
|:---|:---|:---|
| **System identification** | Measure the real motors. Put the numbers into the model. | 6 |
| **Domain randomization** | Train on many slightly different arms. The real arm is then one more of them. | 8 |
| **Sim-to-sim check** | Test in a different simulator before the real arm. | 10 |

</details>

<details open>
<summary><b>3. State on 2026-11-13.</b></summary>

| Stage | State |
|:---|:---|
| Train the state policy | Done. Success 0.997 in training. |
| Train the vision policy | Done. Success 0.953 in training. |
| Sim-to-sim, state policy | Done today. 99 of 100 episodes. |
| Sim-to-sim, vision policy | Done today. 87 of 100 episodes. |
| Policy server (RoboDojo protocol) | Done for the state policy. 5 of 5 episodes. |
| Calibrate, identify, deploy on the real arm | Not done. We do not have the arm yet. |

</details>

---

## 2. Quick reference

| Component | What it does | Code |
|---|---|---|
| **Model** | | |
| `so101.xml` | The arm: links, joints, wrist camera. | [`mujoco_menagerie/robotstudio_so101/so101.xml`](https://github.com/google-deepmind/mujoco_menagerie/blob/79a68d43c43bf2a2b281495be4c0fe7759506db2/robotstudio_so101/so101.xml) |
| `scene.so101()` | Loads the arm and overwrites the motor model with identified values. | [`SO101/sim/scene.py:38-71`](https://github.com/google-deepmind/mujoco_playground/blob/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/mujoco_playground/robots/so101/sim/scene.py#L38) |
| `sim/constant.py` | Identified gains, armature, friction. Action scale and limits. | [`SO101/sim/constant.py:27-85`](https://github.com/google-deepmind/mujoco_playground/blob/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/mujoco_playground/robots/so101/sim/constant.py#L27) |
| **Task** | | |
| `so101_pick_cube_env` | State task: robot, action, delay, rewards. | [`PICK/so101/task.py:189`](https://github.com/google-deepmind/mujoco_playground/blob/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/mujoco_playground/tasks/manipulation/pick_cube/so101/task.py#L189) |
| `so101_pick_cube_pixels_env` | Vision task: camera, delta action, bias, visual randomization. | [`PICK/so101/task.py:301`](https://github.com/google-deepmind/mujoco_playground/blob/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/mujoco_playground/tasks/manipulation/pick_cube/so101/task.py#L301) |
| Base task | Observations, rewards, reset, randomization. | [`PICK/task.py`](https://github.com/google-deepmind/mujoco_playground/blob/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/mujoco_playground/tasks/manipulation/pick_cube/task.py) |
| `mdp.py` | The formula of each observation and reward. | [`PICK/mdp.py`](https://github.com/google-deepmind/mujoco_playground/blob/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/mujoco_playground/tasks/manipulation/pick_cube/mdp.py) |
| **Training** | | |
| `train.py` | PPO with RSL-RL. Writes `model_N.pt`. | [`MP/rl/rsl_rl/train.py`](https://github.com/google-deepmind/mujoco_playground/blob/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/mujoco_playground/rl/rsl_rl/train.py) |
| `env_rl_config.py` | PPO numbers for both tasks. | [`MP/_src/rl/rsl_rl/env_rl_config.py:94-182`](https://github.com/google-deepmind/mujoco_playground/blob/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/mujoco_playground/_src/rl/rsl_rl/env_rl_config.py#L94) |
| `playground_rl.sh` | Slurm job that starts the training. | [`ROOT/slurms/playground_rl.sh`](../slurms/playground_rl.sh) |
| **Sim-to-sim** | | |
| `sim2sim_eval.py` | Runs a checkpoint in CPU MuJoCo. Writes the success rate. | [`ROOT/tools/sim2sim_eval.py`](../tools/sim2sim_eval.py) |
| `deploy/run.py --mode=sim` | The upstream route: the deploy loop on a simulated arm. | [`PICK/so101/deploy/run.py`](https://github.com/google-deepmind/mujoco_playground/blob/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/mujoco_playground/tasks/manipulation/pick_cube/so101/deploy/run.py) |
| **Policy server** | | |
| `playground_ppo_model.py` | Wraps a checkpoint in the RoboDojo policy contract. | [`ROOT/integrations/robodojo/playground_ppo_model.py`](../integrations/robodojo/playground_ppo_model.py) |
| `so101_client.py` | The SO-101 task as a client of that server. | [`ROOT/integrations/robodojo/so101_client.py`](../integrations/robodojo/so101_client.py) |
| **Real arm** | | |
| `get_calibration.py` | Finds the zero and the range of each servo. | [`SO101/real/get_calibration.py`](https://github.com/google-deepmind/mujoco_playground/blob/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/mujoco_playground/robots/so101/real/get_calibration.py) |
| `device.py` | Servo ticks to radians and back. Camera thread. | [`SO101/real/device.py`](https://github.com/google-deepmind/mujoco_playground/blob/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/mujoco_playground/robots/so101/real/device.py) |
| `sysid/so101/run.py` | Fits 24 motor parameters to a recorded motion. | [`MP/tasks/sysid/so101/`](https://github.com/google-deepmind/mujoco_playground/tree/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/mujoco_playground/tasks/sysid/so101) |
| `deploy/run.py --mode=real` | The control loop on the real arm. | [`PICK/so101/deploy/run.py`](https://github.com/google-deepmind/mujoco_playground/blob/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/mujoco_playground/tasks/manipulation/pick_cube/so101/deploy/run.py) |
| `teleop.py` | Leader arm moves the follower. Records episodes. | [`MP/tasks/teleop/so101/`](https://github.com/google-deepmind/mujoco_playground/tree/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/mujoco_playground/tasks/teleop/so101) |
| `view_log.py` | Shows a recorded episode in Rerun. | [`MP/_src/real/common/view_log.py`](https://github.com/google-deepmind/mujoco_playground/blob/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/mujoco_playground/_src/real/common/view_log.py) |
| **ROS 2 lab** | | |
| `so101_sim_node.py` | The simulated arm behind ROS topics. | [`ROOT/integrations/ros2/`](../integrations/ros2/) |

---

## 3. Words and abbreviations

| Word | Meaning in this document |
|---|---|
| policy | A neural network. Input: observation. Output: action. |
| observation | The numbers that the policy sees in one step. |
| action | The numbers that the policy sends in one step. |
| checkpoint | The file `model_N.pt` with the trained network. |
| hover pose | The start pose of the arm above the table. All actions refer to it. |
| control step | One cycle: observe, compute, act. |
| physics step | One step of the simulator, 0.005 s. A control step holds several. |
| actuator | The model of one servo: a PD loop with a torque limit. |
| gap | A difference between the simulator and the real arm. |
| episode | One try of the task, 20 s. |
| leader, follower | Two arms. You move the leader by hand. The follower copies it. |

| Abbreviation | Full form |
|---|---|
| DR | Domain Randomization |
| MJCF | The XML model format of MuJoCo |
| PD | Proportional-Derivative (the control loop of a servo) |
| PPO | Proximal Policy Optimization (the training algorithm) |
| SysID | System Identification |
| MCAP | A log file format for robot data |
| ONNX | Open Neural Network Exchange (a portable network file) |
| ACT | Action Chunking with Transformers (an imitation policy) |
| FK | Forward Kinematics: joint angles to gripper position |

| Symbol | Meaning | Unit |
|---|---|---|
| $`q`$ | Joint angles, 6 values | rad |
| $`q_{\text{hover}}`$ | Hover pose | rad |
| $`a`$ | Action from the policy, 6 values | none |
| $`k_p`$, $`k_d`$ | Stiffness and damping of the servo PD loop | N m/rad, N m s/rad |
| $`\Delta t_c`$ | Control step | s |

Joint order, everywhere: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`. Source: `SO101/real/constant.py:37-44`.

---

## 4. Pipeline in eleven stages

Each numbered stage has one section below with the same number plus 4.

```mermaid
flowchart TD
    subgraph REAL1 [Real arm, once]
        S1[1: Calibrate the servos] --> S2[2: Identify the motors]
    end
    subgraph SIM [Simulation, on the cluster]
        S3[3: Build the task] --> S4[4: Randomize] --> S5[5: Train with PPO]
        S5 --> S6[6: Sim-to-sim check]
        S6 --> S7[7: Serve the policy]
    end
    subgraph REAL2 [Real arm, each policy]
        S8[8: Deploy] --> S9[9: Log and compare]
    end
    S2 -->|identified numbers| S3
    S7 --> S8
    S9 -->|gap found| S2
    S9 --> S10[10: Teleoperate and record]
    S10 --> S11[11: Train an imitation policy]
    S11 --> S7
```

| # | Stage | Input | Output | Runs on | State |
|---|---|---|---|---|---|
| 1 | Calibrate | The real arm | `so101_calibration.json` | Workstation with the arm | Waits for the arm |
| 2 | Identify | One recorded motion | 24 numbers in `sim/constant.py` | Workstation | Waits. Upstream values are in use. |
| 3 | Build the task | MJCF and constants | An environment | Cluster | Done |
| 4 | Randomize | Ranges | A different arm in each world | Cluster | Done |
| 5 | Train | The environment | `model_N.pt` | Cluster GPU | Done |
| 6 | Sim-to-sim | `model_N.pt` | `sim2sim_cpp.json` | Cluster CPU | Done |
| 7 | Serve | `model_N.pt` | A WebSocket policy server | Any machine | Done for the state policy |
| 8 | Deploy | `model_N.pt` and the calibration | A moving arm | Workstation | Waits for the arm |
| 9 | Log | The run | MCAP, then Rerun `.rrd` | Workstation | Viewer tested on simulation only |
| 10 | Teleoperate | Leader arm | MCAP episodes | Workstation | Waits for the arm |
| 11 | Imitation | Episodes | ACT checkpoint, ONNX file | Cluster GPU | Tested on the PushT data only |

---

## 5. Stage 1: Calibrate the servos

A servo reports its position as a number from 0 to 4095. The policy thinks in radians.
Calibration finds which number means "zero" for each joint.

| Item | Value | Source |
|---|---|---|
| Servo | Feetech STS3215, 4096 ticks for one turn, motor ids 1 to 6 | `SO101/real/constant.py:37-56` |
| Conversion | `rad = relative_ticks(raw, zero) * 2π / 4096` | `SO101/real/device.py:403-413` |
| Gripper | Percent of its range, then radians in `(-0.1745, 1.7453)` | `SO101/real/constant.py:125-134` |
| File | `so101_calibration.json`: for each motor `id`, `zero`, `range_min`, `range_max` | `SO101/real/get_calibration.py:52-94` |

Procedure. Source: `SO101/real/get_calibration.py:201-301` and `SO101/real/README.md`.

1. Find the USB port of each arm with `get_ports --identify`.
2. Start `get_calibration --roles=follower`. The script switches the motor torque off.
3. Hold the arm, because it falls without torque.
4. Move the arm to the middle pose: upper arm vertical, elbow at 90 degrees, wrist straight.
5. Press ENTER. The script reads the zero of each joint.
6. Move each joint through its full range. The script records the minimum and the maximum.
7. Repeat steps 2 to 6 with `--roles=leader`.

| Risk | Effect | Source |
|---|---|---|
| You hold the middle pose by hand. | 1 to 2 cm error at the gripper. Grasps fail or the arm hits the table. | `SO101/real/README.md:93-101` |
| The README says that the script writes nothing to the servos. | Not true: the script writes the homing offset to the servo memory. | `SO101/real/get_calibration.py:28-30,214-216` |

The training expects this error. The vision task adds a joint offset of ±0.01 rad to each episode (section 8).

---

## 6. Stage 2: Identify the motors (SysID)

The simulated motor has four numbers for each joint. Wrong numbers make the simulated arm move unlike the real one.
SysID records a real motion. Then it searches the numbers that make the simulation repeat that motion.

| Parameter | Meaning | Search range | Source |
|---|---|---|---|
| `stiffness` ($`k_p`$) | How hard the servo pulls toward its target. | 1 to 2500 | `MP/tasks/sysid/so101/sysid.py:60-61` |
| `damping` ($`k_d`$) | How hard the servo brakes. | 0.01 to 100 | `sysid.py:71-72` |
| `armature` | The inertia of rotor and gears. | 0.0001 to 0.5 | `sysid.py:38-39` |
| `frictionloss` | Dry friction of the joint. | 0 to 2.0 | `sysid.py:49-50` |

6 joints times 4 parameters gives 24 numbers.

Procedure. Source: `MP/tasks/sysid/so101/README.md:16-49` and `MP/docs/sysid.rst:35-37`.

1. Record one teleoperation episode with `teleop --instruction="sysid_excitation" --num_episodes=1`.
2. In that episode, sweep all 6 joints with different speeds and with reversals.
3. Run `python -m mujoco_playground.tasks.sysid.so101.run`.
4. Open `.local/so101_sysid_results/report.html`.
5. Copy the identified values by hand into `SO101/sim/constant.py`.
6. Train again.

The values in the repository now, identified by the upstream authors on their arm (`SO101/sim/constant.py:27-63`):

| Joint | $`k_p`$ | $`k_d`$ | armature | frictionloss |
|---|---|---|---|---|
| shoulder_pan | 251.59 | 17.51 | 0.1088 | 0.0001 |
| shoulder_lift | 265.10 | 28.06 | 0.1472 | 0 |
| elbow_flex | 243.98 | 25.67 | 0.1224 | 0 |
| wrist_flex | 223.28 | 25.45 | 0.1133 | 0 |
| wrist_roll | 218.41 | 23.11 | 0.1146 | 0 |
| gripper | 223.35 | 34.16 | 0.1985 | 0.2517 |

Torque limit for all joints: 2.943 N m, from the stall torque of the servo (`constant.py:64`).

| Fact to keep in mind | Source |
|---|---|
| The menagerie file has other values: `kp=998.22`, `kv=2.731`. The playground overwrites them in code. | `so101.xml:38`, `SO101/sim/scene.py:58-70` |
| A tool that loads `so101.xml` directly gets the menagerie values, not the identified ones. Our ROS lab and `fundamentals/` do that. | `ROOT/integrations/ros2/so101_sim_node.py` |
| SysID reports the command delay. It does not fit the delay. | `MP/tasks/sysid/so101/run.py:80-96` |
| Backlash is not in the model. The menagerie file has a `backlash` class that no joint uses. | `so101.xml:41-44` |

---

## 7. Stage 3: Build the task

The task defines what the policy sees, what it can do, and what counts as good.

### 7.1 Timing

| Item | State policy | Vision policy | Source |
|---|---|---|---|
| Physics step | 0.005 s | 0.005 s | reaf_sim `builders/config.py:31` |
| Control step $`\Delta t_c`$ | 0.02 s (50 Hz) | 0.1 s (10 Hz) | `PICK/so101/task.py:315` |
| Physics steps in one control step | 4 | 20 | derived |
| Episode | 20 s = 1000 steps | 20 s = 200 steps | derived |
| Parallel arms in training | 8192 | 4096 | `env_rl_config.py:103,143` |

### 7.2 What the policy sees

State policy, 24 numbers. Source: `PICK/task.py:45-85`.

| # | Term | Size | Noise in each step |
|---|---|---|---|
| 1 | Joint angles minus hover pose | 6 | ±0.0025 |
| 2 | Joint speeds | 6 | ±0.2 |
| 3 | Vector from gripper to cube | 3 | ±0.0025 |
| 4 | Vector from cube to target | 3 | ±0.0025 |
| 5 | Last action | 6 | none |

Terms 3 and 4 need the cube position. Only a simulator knows it. Thus this policy cannot run on the real arm.

Vision policy, 33 numbers and one image. Source: `PICK/task.py:303-315`, `PICK/so101/task.py:406-441`.

| # | Term | Size | Offset for one episode | Noise in each step | On the real arm it comes from |
|---|---|---|---|---|---|
| 1 | Joint angles minus hover pose | 6 | ±0.01 | ±0.0025 | Servo position |
| 2 | Joint speeds | 6 | none | ±0.2 | Difference of two positions |
| 3 | Gripper position | 3 | ±0.0025 | ±0.001 | FK on the model |
| 4 | Gripper orientation | 9 | none | ±0.02 | FK on the model |
| 5 | Target, seen from the gripper | 3 | none | none | The `--target_pos` option |
| 6 | Last action | 6 | none | none | The loop |
| cam | Wrist camera, RGB | 3 x 16 x 16 | none | pixel noise 0.02 | USB camera, cropped and shrunk |

The critic sees the exact 24 numbers of the state task, without noise. The critic exists only in training.
This is an asymmetric actor-critic: the teacher sees more than the student. Source: `env_rl_config.py:136-141`.

### 7.3 What the policy does

| Item | State policy | Vision policy | Source |
|---|---|---|---|
| Law | $`q_{\text{target}} = q_{\text{hover}} + s \cdot a`$ | $`q_{\text{target}} \mathrel{+}= \text{smooth}(s \cdot \text{clip}(a, -1, 1))`$ | `PICK/so101/task.py:129-136,319-329` |
| Scale $`s`$ | About 0.15 rad for the arm, 0.33 rad for the gripper | 0.05 rad for the arm, 0.25 rad for the gripper | `task.py:124-127`, `sim/constant.py:68` |
| Smoothing | none | 0.5 | `sim/constant.py:69` |
| Limits | none | Joint limits from `ACTION_CLIP_MIN/MAX` | `sim/constant.py:70-85` |

The two laws turn one action into a joint target. The state policy sets a pose. The vision policy adds a small step.

```math
\begin{aligned}
\text{state policy:}\quad \textcolor{#3078db}{q_{\text{target}}} &= q_{\text{hover}} + \textcolor{#c05192}{s} \cdot \textcolor{#3078db}{a}
\\ \text{vision policy:}\quad \textcolor{#3078db}{q_{\text{target}}} &\mathrel{+}= \text{smooth}(\textcolor{#c05192}{s} \cdot \text{clip}(\textcolor{#3078db}{a}, \textcolor{#7d6cc4}{-1, 1}))
\end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{q_{\text{target}}} &\quad \textcolor{#3078db}{\textbf{joint target}\text{: the pose that the servo PD loop tracks}}
\\ \textcolor{#c05192}{s} &\quad \textcolor{#c05192}{\textbf{action scale}\text{: radians for one unit of action}}
\\ \textcolor{#3078db}{a} &\quad \textcolor{#3078db}{\textbf{action}\text{: the policy output, 6 values}}
\\ \textcolor{#7d6cc4}{-1, 1} &\quad \textcolor{#7d6cc4}{\textbf{clip range}\text{: bounds of the action before scaling}}
\end{aligned}
```

The vision policy can move a joint by 0.05 rad in one 0.1 s step at most. That is 0.5 rad/s.
A wrong action thus cannot throw the arm. The source comment names this reason: "for smooth control & scalable deploy".

The servo PD loop tracks $`q_{\text{target}}`$. The policy never sends a torque.
The lesson [`ROOT/fundamentals/closed_loop/`](../fundamentals/closed_loop/README.md) shows this loop in code.

### 7.4 What counts as good

Reward terms, the same for both policies. The total is the weighted sum times $`\Delta t_c`$. Source: `PICK/so101/task.py:149-186`, `PICK/mdp.py`.

| Term | Rewards | Weight |
|---|---|---|
| reaching | Gripper near the cube | 1.0 |
| grasp | Gripper at the cube and closed | 1.5 |
| lift | Cube height above the table | 3.0 |
| bringing | Lifted cube near the target | 3.0 |
| success | Cube above 0.04 m and closer than 0.05 m to the target | 2.0 |
| action_rate | Penalty for a fast change of the action | -0.02 |
| joint_vel_hinge | Penalty for joint speed above 0.4 rad/s | -0.015 |
| joint_pos_limits | Penalty near a joint limit | -10.0 |
| floor_contact | Penalty when the gripper or the camera touches the table | -1.0 |
| nominal pose, nominal orientation | Small pull toward the hover pose | 0.05 each |

The table penalty is high on purpose: "to prevent real robots continuously slamming the table" (`task.py:165-166`).
The logged metric `Metrics/success` uses 0.10 m, not 0.05 m (`PICK/task.py:168-175`).

### 7.5 How an episode starts

| Item | Range | Source |
|---|---|---|
| Arm | Hover pose ±0.1 rad on each joint | `PICK/reset.py:24-68` |
| Cube position | x 0.20 to 0.35 m, y -0.10 to 0.10 m, on the table | `PICK/so101/task.py:114-121` |
| Cube rotation | Any angle | `PICK/reset.py:54-56` |
| Target | x 0.20 to 0.30 m, y -0.10 to 0.10 m, z 0.08 to 0.20 m | `PICK/task.py:182` |
| New target in the episode | Each 4 to 7 s | `PICK/so101/task.py:122` |

---

## 8. Stage 4: Randomize (DR)

We do not know the real arm exactly. So we train on thousands of arms that differ a little.
A policy that works on all of them works on one more: the real one. This holds only if the real value is inside the range.

| What changes | Range | When | Policy | Source |
|---|---|---|---|---|
| Servo $`k_p`$ and $`k_d`$ | times 0.8 to 1.2 | Once for each world | both | `PICK/task.py:205-210` |
| Joint damping | times 0.8 to 1.2 | Once for each world | both | `PICK/task.py:211-216` |
| Fingertip friction | 0.3 to 1.5 | Once for each world | both | `PICK/task.py:189-198` |
| Cube half-size | 0.012 to 0.018 m | Once for each world | both | `PICK/so101/task.py:109-111` |
| Command delay | 0 to 0.004 s | Each episode | both | `PICK/so101/task.py:138-144` |
| Joint angle offset | ±0.01 rad | Each episode | vision | `PICK/so101/task.py:406-411` |
| Base height | ±0.0025 m | Once for each world | vision | `PICK/so101/task.py:454-464` |
| Colors of arm, cube, floor | Wide | Each episode | vision | `PICK/so101/task.py:238-298,466-480` |
| Lights | Position ±0.25, direction ±0.35, brightness times 0.7 to 1.3 | Once for each world | vision | `PICK/so101/task.py:482-501` |
| Wrist camera | Position ±0.005 m, angle up to 4 degrees, field of view times 0.9 to 1.1 | Once for each world | vision | `PICK/so101/task.py:503-526` |

| Gap | Answer in the simulation | What to measure on the real arm |
|---|---|---|
| Motor strength | $`k_p`$, $`k_d`$ ±20 % around the identified values | SysID report: are the fitted values inside ±20 %? |
| Timing | Delay 0 to 4 ms. With a 5 ms physics step that is 0 or 1 step. | SysID prints the mean command delay. Compare it with 4 ms. |
| Calibration | Joint offset ±0.01 rad, base height ±2.5 mm | The offset at a known pose. |
| Camera look | Colors, lights, camera pose | Compare a real frame with a simulated frame at 16 x 16. |
| Contact | Friction 0.3 to 1.5, cube size | Whether the cube slips in the grasp. |
| Sensor noise | Uniform noise on all terms | The noise of the joint speed at rest. |

**Not randomized here:** link mass, armature, dry friction, backlash. Section 15 names repositories that randomize the first three.

---

## 9. Stage 5: Train with PPO

Thousands of simulated arms try the task at once. PPO makes good actions more probable.

| Item | State policy | Vision policy | Source |
|---|---|---|---|
| Actor network | MLP 512, 256, 128 | CNN on the image (16 and 32 channels), then MLP 256, 256, 128 | `env_rl_config.py:109-112,149-164` |
| Critic network | MLP 512, 256, 128 | MLP 512, 256, 128 | `env_rl_config.py:114-116,165-169` |
| Steps for each arm in one iteration | 24 | 16 | `env_rl_config.py:105,145` |
| Iterations | 1000 | 3000 | `env_rl_config.py:104,144` |
| Learning rate | 0.001, adaptive | same | `env_rl_config.py:124-128` |
| Discount, GAE lambda, clip | 0.99, 0.95, 0.2 | same | `env_rl_config.py:120-127` |
| Observation normalization | On | On | `env_rl_config.py:110,161` |
| Checkpoint | `model_N.pt` each 100 iterations | each 50 iterations | `env_rl_config.py:106,146` |

Commands:

```bash
# Run from the repository root.
tools/submit.sh --time=0-06:00:00 --export=ALL,ENV_NAME=SO101PickCube slurms/playground_rl.sh
tools/submit.sh --time=1-00:00:00 --export=ALL,ENV_NAME=SO101PickCubeVision slurms/playground_rl.sh
```

Results on H200 nodes:

| Run | Slurm job | Time | `Metrics/success` at the end | Best value in the run |
|---|---|---|---|---|
| `SO101PickCube` | 25764966 | 20 min | 0.997 | 1.000 |
| `SO101PickCubeVision` | 25764967 | 2 h 38 min | 0.953 | 0.995 |

Both runs use one seed. One seed is no proof of a method. Use `--array=0-4` for a comparison.

---

## 10. Stage 6: Sim-to-sim check

Before the real arm, give the policy a second simulator. It has the same model but different code.
A policy that fails here would fail on the real arm too. The test costs minutes and no hardware.

| | World 1: training | World 2: check |
|---|---|---|
| Simulator | MuJoCo Warp | MuJoCo, the C library |
| Device | GPU | CPU |
| Arms | 4096 or 8192 | 1 |
| Camera | Warp ray renderer | MuJoCo OpenGL renderer |
| Selected by | `impl="warp"` | `impl="cpp"` |

Algorithm of `ROOT/tools/sim2sim_eval.py`:

1. Build the task with `impl="cpp"` and one world.
2. Load the newest `model_N.pt` of the run. Load the actor only.
3. Reset the task.
4. Give the observation to the actor. Send the action to the task.
5. At the end of an episode, read `Metrics/success`.
6. Repeat steps 4 and 5 for the number of episodes.
7. Write `sim2sim_cpp.json` with the success rate into the run directory.

```bash
# Run from the repository root.
PY=third_party/mujoco_playground/.venv/bin/python
$PY tools/sim2sim_eval.py --env SO101PickCube \
    --run "$HOME/rslrl_logs/SO101PickCube/seed0_25764966" --episodes 20
MUJOCO_GL=egl $PY tools/sim2sim_eval.py --env SO101PickCubeVision \
    --run "$HOME/rslrl_logs/SO101PickCubeVision/seed0_25764967" --episodes 100
```

| Policy | Checkpoint | Episodes | Success | Note |
|---|---|---|---|---|
| State | `model_999.pt` | 100 | 99 of 100 | Run on 2026-11-13, CPU only, 634 s. |
| Vision | `model_2999.pt` | 100 | 87 of 100 | Run on 2026-11-13 with `MUJOCO_GL=egl` on a node with a GPU. |

The vision result is the stronger proof. The second world also renders the camera image with a different renderer.

How to read the two results:

| Number | State policy | Vision policy |
|---|---|---|
| Success in training, world 1 | 0.997 | 0.953 |
| Success in the check, world 2 | 0.990 | 0.870 |
| 95 % interval of the check (Wilson) | 0.95 to 1.00 | 0.79 to 0.92 |
| Measured sim-to-sim gap | None | About 8 points. The training value is above the interval. |

The state policy loses nothing. Thus the physics of the two simulators agree for this task.
The vision policy loses 8 points. The suspects are the parts that only the vision task has:

| Suspect | Why |
|---|---|
| The renderer | World 1 uses the Warp ray renderer. World 2 uses MuJoCo OpenGL. Shadows and edges differ. |
| The randomization at the check | The check draws one set of lights, colors and camera pose for its one world. |

This is a small copy of the real problem: the camera image is the largest gap.
Next test: save one 16 x 16 frame from each world at the same pose. Then compare the two frames.

**A defect found and corrected on 2026-11-13.** The first vision check stopped with `'MjData' object has no attribute 'nworld'`.
The registry builder does not pass `impl` to the task function (`MP/_src/rl/env_registry.py:66-74`).
The vision task needs `impl` there, because the C backend uses a different camera device (`PICK/so101/task.py:375-401`).
`sim2sim_eval.py` now calls the task function with `impl`.

The upstream route does the same check with the deploy loop:

```bash
# Run from the repository root.
cd third_party/mujoco_playground
.venv/bin/python -m mujoco_playground.tasks.manipulation.pick_cube.so101.deploy.run \
    --mode=sim --impl=cpp --noviewer --num_episodes=5 \
    --mcap_log_dir="$HOME/logs/so101_deploy_sim" \
    --checkpoint="$HOME/rslrl_logs/SO101PickCubeVision/seed0_25764967"
```

Tested on 2026-11-13 with `MUJOCO_GL=egl`: 5 episodes ran and the loop wrote 5 MCAP files.
The loop prints no success number. Read the logs with `view_log`, or use `sim2sim_eval.py` for the rate.
Use this command as the last step before `--mode=real`: it runs the exact code of the real loop.

---

## 11. Stage 7: Serve the policy

Put the policy behind a small network server. The simulator and the real arm then talk to the same server.
You change the world without a change to the policy code.

```mermaid
flowchart LR
    C1[Client: SO-101 in CPU MuJoCo] -->|observation| S[Policy server: update_obs, get_action, reset]
    C2[Client: real SO-101, not written] -->|observation| S
    S -->|action| C1
    S -->|action| C2
```

| Item | Value | Source |
|---|---|---|
| Protocol | RoboDojo XPolicyLab: WebSocket, msgpack with numpy arrays | `RoboDojo/XPolicyLab/client_server/ws/protocol/codec.py:86-91` |
| Policy contract | `update_obs(obs)`, `get_action()`, `reset()` | `RoboDojo/XPolicyLab/model_template.py:42,67,85` |
| Our adapter | Loads a playground PPO checkpoint | `ROOT/integrations/robodojo/playground_ppo_model.py` |
| Our client | SO-101 task in CPU MuJoCo. Writes `_result.json`. | `ROOT/integrations/robodojo/so101_client.py` |
| Extra field | `additional_info.policy_obs`: the actor input | `so101_client.py:36-44` |
| Score | `success_rate`, and a staged score: half for a lift, half for success | `so101_client.py:95-103` |

```bash
# Run from the repository root.
PY=third_party/mujoco_playground/.venv/bin/python
RUN=$HOME/rslrl_logs/SO101PickCube/seed0_25764966
$PY integrations/robodojo/serve_policy.py --run "$RUN" --port 19000 &
$PY integrations/robodojo/so101_client.py --url ws://127.0.0.1:19000 --episodes 20 --out "$HOME/eval_result/so101"
kill %1
```

Result on 2026-11-12, state policy: 5 of 5 episodes, 2.1 ms mean inference time.
We did not test the vision policy through the server.

---

## 12. Stage 8: Deploy on the real arm

The same loop as in the simulator. Now the observation comes from servos and a camera.

One control step, 10 times each second. Source: `PICK/so101/deploy/run.py`, `deploy/env.py`, `SO101/real/device.py`.

1. Read the six servo positions in ticks.
2. Convert the ticks to radians with the calibration.
3. Compute the joint speed from the last two positions.
4. Compute the gripper pose with FK on the simulation model.
5. Read the newest wrist camera frame. Crop it to a square. Shrink it to 16 x 16.
6. Give all of this to the policy.
7. Clip the action to ±1, scale it, smooth it, add it to the target.
8. Clip the target to the joint limits.
9. Convert the target to ticks. Clamp it to the calibrated range.
10. Write the target to the servos.
11. Write the step to the MCAP log.

| Item | Value | Source |
|---|---|---|
| Policy file | `model_N.pt`. No ONNX export exists for the SO-101 task. The pattern for one: [`integrations/exploy/`](../integrations/exploy/README.md) exports a whole control step of the Digit V3 policy and verifies it. No exploy adapter exists for the `reaf` environment of the SO-101 task. | `deploy/run.py:215-227`, `_digests/exploy.md` |
| Start | Smooth move to the hover pose in 2.0 s | `deploy/env.py:114-127` |
| Target point | `--target_pos`, default `[0.25, 0.0, 0.15]` m in the arm base frame | `deploy/run.py:64-76` |
| Episode | 20 s | `deploy/run.py:64-76` |
| Stop | Ctrl-C. The arm moves to the rest pose and releases. | `deploy/run.py:318`, `deploy/env.py:151-164` |
| Camera | OpenCV, 320 x 240 at 30 frames each second, in a background thread | `SO101/real/constant.py:94-96`, `device.py:270-285` |
| Library | `lerobot[feetech]` | `SO101/real/README.md:9-10` |

**Safety. Read this before you power the arm.**

| Protection | Present | Source |
|---|---|---|
| Step limit: 0.05 rad for each step | Yes | `sim/constant.py:68` |
| Joint limits on the target | Yes | `sim/constant.py:70-85` |
| Clamp to the calibrated tick range | Yes | `device.py:429-431` |
| Emergency stop button | **No.** Only Ctrl-C. | `deploy/README.md:75` |
| Torque or current limit on the servos | **Not in this code.** | not found |
| Check for a stale camera frame or a stale servo reading | **Not in this code.** | not found |

Keep your hand on the power plug in the first runs. Section 15 names a safety pattern to copy.

```bash
# Run from the repository root.
cd third_party/mujoco_playground
.venv/bin/python -m mujoco_playground.tasks.manipulation.pick_cube.so101.deploy.run \
    --mode=real --checkpoint="$HOME/rslrl_logs/SO101PickCubeVision/seed0_25764967"
```

Not tested. It needs the arm, the extra `so101` (`uv sync --extra so101 --extra rl`) and a calibration file.
The upstream authors tested on three robot setups. A visual gap can remain with dark shadows (`deploy/README.md:77`).

---

## 13. Stage 9: Log and compare

When the real arm fails, you need to see why. Record each run. Put the real run next to a simulated run.

| Item | Value | Source |
|---|---|---|
| Log format | MCAP, one file for each episode | `MP/_src/real/common/logger.py:166` |
| Topics | `/timestep`, `/action`, `/policy_extra` | `MP/_src/real/common/log_reader.py:25-28` |
| Location | `.local/so101_sim2real_deploy_logs/YYYY/MM/DD/` | `deploy/README.md:84` |
| Same logger for `--mode=sim` and `--mode=real` | Yes | `deploy/run.py:266-276` |
| Viewer | `view_log`: Rerun, timelines `wall_clock` and `step`; `--save` writes `.rrd` | `MP/_src/real/common/view_log.py:166-254` |

Method for a failed real run:

1. Record the real episode.
2. Run `--mode=sim` with the same checkpoint and the same target.
3. Open both logs in Rerun.
4. Compare the joint angles on the `step` timeline.
5. Find the first step where the two differ.
6. Read the table below.

| First difference | Probable cause | Go back to |
|---|---|---|
| At step 0 | Calibration offset | Stage 1 |
| The real joint lags or overshoots | Motor model | Stage 2 |
| The real arm reacts one step late | Delay outside 0 to 4 ms | Stage 4, widen the delay |
| The joints agree, the arm misses the cube | Camera look or camera pose | Stage 4, vision ranges |
| The grasp slips | Friction, cube size | Stage 4 |

Browse recordings on the cluster with `ROOT/tools/serve_recordings.py`. See `NAVIGATION.md`, Quickstart step 5.

---

## 14. Stages 10 and 11: Real data and imitation

A second way to a policy: show the task by hand, then train a network to copy you.
It needs no reward and no simulator. It needs demonstrations.

| Stage | Tool | Entry point | Source |
|---|---|---|---|
| Teleoperate at 50 Hz | Leader arm moves the follower | `python -m mujoco_playground.tasks.teleop.so101.teleop` | `MP/tasks/teleop/so101/env.py:48` |
| Label | Keys: `a` start, `d` success, `s` invalid | In the teleoperation loop | `teleop/so101/runloop_operations.py:43-82` |
| Record | MCAP in `.local/so101_teleop_logs/` | automatic | `teleop/so101/env.py:54` |
| Convert | MCAP to LeRobot v3 | **Missing.** Nobody tested `rerun-lerobot` on these logs. | `_digests/web_sources.md` |
| Train | `physicalai fit`, ACT with chunks of 100 actions | `ROOT/slurms/physicalai_fit.sh` | `physical-ai-studio/library/src/physicalai/policies/act/config.py:86-87` |
| Export | `physicalai export`: ONNX, OpenVINO, Torch | in the same Slurm script | `physical-ai-studio/library/src/physicalai/export/backends.py:14-20` |
| Run on the arm | `physicalai run`, 30 Hz, with a Rerun callback | Workstation | installed package `physicalai/runtime/core.py:131-160` |

Teleoperation with `--sim` moves a simulated follower. It still needs a real leader arm.
Tested here: ACT on the public PushT data, Slurm job 25766181, 70,000 steps. No SO-101 episode exists yet.

---

## 15. What each repository in `third_party/` gives this pipeline

**Used in the pipeline now:**

| Repository | Stage | What we use |
|---|---|---|
| `mujoco_playground` | 1 to 10 | The task, the training, SysID, deploy, teleoperation, logs. The core. |
| `mujoco_menagerie` | 3 | `robotstudio_so101/so101.xml`. The playground loads it. |
| `RoboDojo` | 7 | The WebSocket protocol and the score rule. Its simulator does not run here. |
| `physical-ai-studio` | 11 | Training and export of ACT. Its SO-101 driver is in a separate package. We did not install it. |
| `pora-exercises` | Learning | The theory under each stage. See [`TEACHING.md`](TEACHING.md). |

**Patterns to copy. Not in the pipeline yet:**

| Missing piece in our pipeline | Repository that has it | Copy from |
|---|---|---|
| Portable policy file with its own description | `mjlab-agility` | `mjlab-agility/src/mjlab/rl/exporter_utils.py:22-82`: ONNX file with joint names, gains, default pose, action scale in the metadata. |
| Observation and action code inside the policy file | `exploy` | `integrations/exploy/export_trained_policy.py`: one ONNX file from robot state to joint targets. `verify_onnx.py`: 1,000 stored states prove that the file equals the PyTorch policy (Slurm 26014560). |
| Proof that an exported policy equals the original | `xmimic` | `xmimic/xmimic/runtime.py:55-70`: one stored observation and action pair inside each checkpoint. |
| Safety latch on the real robot | `ml-halo` | `ml-halo/tracker/deploy/g1/deploy_real.py:86-107`: stale or non-finite state switches to damping. |
| One config for simulated and real backend | `ml-halo` | `ml-halo/tracker/deploy/g1/configs/g1_v2.yaml` and `utils/backends/mujoco_backend.py:185-216`. |
| Randomized mass, armature, joint friction | `ml-halo`, `xsoma` | `ml-halo/.../motion_tracking_scene_postrl_cfg.py:94-134`; `xsoma/xsoma/task.py:259-269`. |
| Larger, re-drawn action delay | `ml-halo` | 15 to 40 ms, new for each step: `motion_tracking_scene_postrl_cfg.py:136-140`. |
| Check that a converted model equals the MuJoCo model | `isaaclab-microduck` | `scripts/dump_mjcf_reference.py`, `scripts/check_asset_parity.py:105`. |
| Motion quality numbers | `RoboLab` | `RoboLab/robolab/core/metrics/trajectory_metrics.py`: jerk, path length, smoothness. Plain NumPy. |
| Error bar on a success rate | ours (lesson A of `iclr26_vla.md`) | `vla/vla_lab/benchmark_stats.py`: `wilson_interval`, `difference_interval`. Section 17: 99 of 100 is 94.6 to 99.8 %; 87 of 100 is 79.0 to 92.2 %. |
| Query over many recorded episodes | `trossen-oss` | `src/trossen_oss/preprocessing.py:304` (MCAP to RRD), `query.py:50-112`. |
| Rerun log of a real run | `physical-ai-studio` | `RerunCallback`: joints, actions, loop time, stale observations. |

How six simulation repositories handle the gap. This table tells you what is normal and what we lack:

| Mechanism | Our SO-101 task | mjlab-agility | xsoma | xmimic | microduck | ml-halo | RP1 (`robolab`) |
|---|---|---|---|---|---|---|---|
| Friction randomized | yes | yes | yes | yes | yes | yes | yes |
| Motor gains randomized | yes | no | yes | no | no | yes | yes |
| Mass randomized | no | no | yes | no | yes | yes | yes |
| Armature or joint friction randomized | no | no | no | no | yes | yes | yes |
| Encoder offset randomized | yes (vision) | yes | no | yes | no | yes | yes |
| Observation noise | yes | yes | yes | yes | yes | yes | yes |
| Critic sees more than the actor | yes | yes | yes | yes | yes | yes | yes |
| Action delay in training | yes, 0 to 4 ms | no | yes | no | no | yes, 5 to 40 ms | yes, 0 to 10 ms |
| Model identified from the real robot | yes, upstream arm | no | no | no | no | yes | partly: motor limits from test reports |
| ONNX export | no | yes | no | no | yes | yes | yes |
| Sim-to-sim script for the policy | yes | no | no | yes | no | yes | no; ours is `integrations/rp1/eval_policy.py` |
| Real robot code with safety logic | code yes, safety thin | no | no | no | no | yes | yes, not run by us |

`mjlab-agility` has two ONNX files now: the policy-only file of mjlab and the whole-step file of `integrations/exploy/`.
The RP1 column comes from the `robolab` training code and the `roboparty_inference` deploy code. Section "Sim-to-real row for RP1" of `_digests/rp1.md` gives the file and line of each cell.

**No direct role. Know why, then do not spend time there for this pipeline:**

| Repository | Reason |
|---|---|
| `TinySDP`, `MPCGPU`, `GLASS` | Model predictive control solvers. No SO-101 model, no Python interface. They teach solver structure. |
| `VLSplat`, `splat_analyzer` | 3D understanding of a scanned scene, offline. No live cube position, no robot frame. |
| `examples-monorepo` | Useful parts exist (TensorRT export, Rerun rig logging). Its GPU setup needs glibc 2.35; the nodes have 2.34. |
| `VABAR` | Its solver is MuJoCo Warp too, thus no second physics. No SO-101 model. |
| `RoboLab` | Needs Isaac Sim. Use its metric file and its list of perturbations only. |
| `isaaclab-microduck`, `xsoma`, `xmimic`, `ml-halo`, `mjlab-agility` | Legged robots. They give patterns (table above), not SO-101 code. |
| `ros2srrc`, `ros_k8s` | No SO-101. `ros_k8s` needs Kubernetes. `ros2srrc` (branch `jazzy`) builds and runs here in its own pixi workspace: `ROOT/integrations/ros2srrc/`, Slurm 26016948. It shows one sim-to-real form: the same `/Move` request, a different hardware plugin. It has no learned policy. The ROS 2 lab in `ROOT/integrations/ros2/` stays the SO-101 path. The SO-101 behind `/Move` is open work. |
| `lerobot-rerun-train-viz` | An old LeRobot fork, dataset format v1.5. A logging pattern only. |
| `survey-physics-embedded-robot-learning`, `awesome-robotics-projects` | Reading lists. |

**Nothing in `third_party/` gives these. They are open:**

| Missing | Why it matters |
|---|---|
| Hand-eye calibration | Where the camera is in the arm frame. No repository has a solver. Use `cv2.calibrateHandEye`. |
| A live cube position for the state policy | Without it the state policy stays in simulation. |
| A converter from the SO-101 MCAP logs to LeRobot v3 | Without it teleoperation data cannot train ACT. |

---

## 16. Default numbers

| Group | Number | Value |
|---|---|---|
| Timing | Physics step | 0.005 s |
| Timing | Control step, state and vision | 0.02 s and 0.1 s |
| Timing | Episode | 20 s |
| Action | Step limit, vision | 0.05 rad arm, 0.25 rad gripper |
| Action | Smoothing, vision | 0.5 |
| Motor | Torque limit | 2.943 N m |
| Motor | $`k_p`$, $`k_d`$ | About 220 to 265, 17 to 34 |
| DR | Gains and damping | times 0.8 to 1.2 |
| DR | Delay | 0 to 0.004 s |
| DR | Joint offset, vision | ±0.01 rad |
| Task | Cube half-size | 0.015 m, randomized 0.012 to 0.018 m |
| Task | Success | Cube above 0.04 m and within 0.05 m of the target |
| PPO | Arms, state and vision | 8192 and 4096 |
| PPO | Iterations, state and vision | 1000 and 3000 |
| PPO | Discount, lambda, clip | 0.99, 0.95, 0.2 |
| Camera | Rendered and given to the policy | 64 x 64 and 16 x 16 |
| Real | Camera | 320 x 240 at 30 frames each second |
| Real | Teleoperation rate | 50 Hz |

---

## 17. Verification

| Check | Evidence | Result |
|---|---|---|
| State policy trains | Slurm 25764966 | `Metrics/success` 0.997 after 1000 iterations. |
| Vision policy trains | Slurm 25764967 | `Metrics/success` 0.953 after 3000 iterations. |
| Sim-to-sim, state | `seed0_25764966/sim2sim_cpp.json` | 99 of 100, on 2026-11-13. The run took 634 s. |
| Sim-to-sim, vision | `seed0_25764967/sim2sim_cpp.json` | 87 of 100, on 2026-11-13. The run took 380 s. |
| Policy server | `integrations/robodojo/`, login node | 5 of 5, state policy. |
| ROS 2 lab | `pixi run -e ros ros-smoke` | Passed. Joint error 0.0004 rad. See `_digests/ros2.md`. |
| Whole-step ONNX export (Digit V3, not SO-101) | Slurm 26014560, `slurms/exploy_export.sh` | Parity on 1,000 states: 7.63e-6. Rollout return equal within 0.29 % for each of 5 seeds. 0.040 ms for each call on one CPU thread. |
| Line numbers of `PICK/so101/task.py`, `SO101/sim/constant.py`, `SO101/sim/scene.py`, `SO101/real/device.py` | Read again on 2026-11-13 | They agree with this document. |
| Line numbers of the other repositories | One code reading on 2026-11-13 | Not checked a second time. |

| Not verified | Reason |
|---|---|
| Stages 1, 2, 8, 10 | They need the real arm. |
| Success rate of `deploy.run --mode=sim` | The loop ran 5 episodes. It gives no success number, and we did not open the logs. |
| Vision policy through the policy server | Not run. |

## 18. Next work, in order

| # | Work | Why first |
|---|---|---|
| 1 | Compare one camera frame of each simulator at the same pose, at 16 x 16. | The vision policy loses 8 points in the second simulator. The state policy loses none. |
| 2 | Add a stale-data and non-finite check to the real loop, after the `ml-halo` pattern. | Implemented & verified in [`hardware/rebot_b601_dm/deploy_bridge.py`](../hardware/rebot_b601_dm/deploy_bridge.py) (`B601SafetySupervisor` latches damped gravity hold on stale frames / NaNs). |
| 3 | Store one observation and action pair with each checkpoint, after the `xmimic` pattern. | It proves that server, export and deploy run the same network. Done for the Digit V3 export: `parity_dataset.npz` holds 1,000 pairs and `integrations/exploy/tests/test_exported_artifact.py` replays them. Open for the SO-101 checkpoints. |
| 4 | On the real arm: calibrate, record the SysID motion, compare the fitted values with the DR ranges. | Ready for both `SO-101` and the incoming **Seeed `reBot-Arm B601-DM`** ([`hardware/rebot_b601_dm/README.md`](../hardware/rebot_b601_dm/README.md)). |
| 5 | Write the MCAP to LeRobot v3 converter. | Covered for HDF5 v2 -> LeRobot v2.1 + `hold_tail` in [`vla/tutorials/04_groot_dataset_and_tail_padding.py`](../vla/tutorials/04_groot_dataset_and_tail_padding.py). |
| 6 | Upgrade from 5-DoF `SO-101` (`350 mm`, `~0.2 kg`) to 6-DoF **Seeed `reBot-Arm B601-DM`** (`600 mm` nominal / `767 mm` w/ gripper, `1.5 kg` payload, Damiao MIT CAN-FD). | Full URDF/MuJoCo twin, 3D Nvblox ESDF collision-free planner, and RoboDojo/LeRobot deployment bridge ready in [`hardware/rebot_b601_dm/`](../hardware/rebot_b601_dm/) & [`perception/nvblox_lab.py`](../perception/nvblox_lab.py). |
| 7 | Write an `ExportableEnvironment` adapter for the `reaf` SO-101 task, then export `seed0_25764966` with exploy. | It removes the hand-written observation and action code from the deploy loop. |
