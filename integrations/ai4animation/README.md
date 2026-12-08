# Lesson: AI4Animation, from a moving character to a walking robot (`integrations/ai4animation/`)

Source: `facebookresearch/ai4animationpy`, commit `0feae69` (2026-10-24), license CC BY-NC 4.0, in the submodule [`third_party/ai4animationpy`](https://github.com/facebookresearch/ai4animationpy/tree/0feae690aebd0a4cb47a084577a50a937dd7edd1).
Paper 2024: S. Starke, P. Starke, N. He, T. Komura, Y. Ye, "Categorical Codebook Matching for Embodied Character Controllers", SIGGRAPH 2024, [doi 10.1145/3658209](https://doi.org/10.1145/3658209).
Paper 2022: S. Starke, I. Mason, T. Komura, "DeepPhase: Periodic Autoencoders for Learning Motion Phase Manifolds", SIGGRAPH 2022, [PDF](https://github.com/sebastianstarke/AI4Animation/blob/master/Media/SIGGRAPH_2022/Paper.pdf).
Digest of the source: `ai4animationpy.md`, a private file outside this repository.
"Upstream" in this lesson means the source repository. A line number after an upstream file is a line of that commit.

## 1. Overview

### 1.1 One-page summary

A game character must walk where the player points. No animator can draw each step in advance.
A motion model solves this. It learns from recorded motion and writes the next poses for each command.
Upstream is the Python framework of the authors of such models. It runs them without a game engine.
The models are kinematic. They write joint poses and a root path. No force appears in them.

A robot needs the same skill: a command comes in, and a believable motion must come out.
But a robot has motors, mass and feet that slip. The pose is a result of forces, not an input.
This lesson takes three ideas of the animation side and carries them to a simulated robot dog.
Then it measures the part that the animation side does not model.

Analogy (ours): a choreographer writes the steps of a dance on paper. The paper never falls over.
A dancer must do the steps with a real body on a real floor.
The motion model is the choreographer. The robot controller is the dancer.

| Stage | Idea | Our file | Upstream part |
|---|---|---|---|
| 1. Skeleton and data | A motion clip is a pose for each frame. A skeleton turns joint angles into positions. | [`robot.py`](robot.py), [`gaits.py`](gaits.py) | `ai4animation/Animation/Motion.py`, `ai4animation/Math` |
| 2. Phase | A gait repeats. One angle, the phase, says where in the cycle the body is. | [`phase.py`](phase.py), [`models.py`](models.py) `PeriodicAutoencoder` | `ai4animation/AI/Models/PeriodicAutoencoder.py` |
| 3. Two valid futures | A plain network averages two valid motions. Codebook matching keeps them apart. | [`models.py`](models.py) `CodebookMatching` | `ai4animation/AI/Models/CodebookMatching.py`, `CxM.py` |
| 4. Own output | The generator reads its own last pose. Errors can grow or stay small. | [`generator.py`](generator.py) `rollout` | `Demos/Locomotion/Quadruped/Program.py` |
| 5. Robot | The generated poses become motor targets. Physics decides the result. | [`track.py`](track.py) | none: upstream has no dynamics |

```mermaid
flowchart LR
    C[Scripted trot clips<br/>12 joint angles at 60 Hz] --> P[Phase<br/>Fourier transform]
    C --> G[Generator<br/>pose + command to next 0.5 s]
    G -->|feeds on its own output| G
    G --> A[Animation playback<br/>poses are the result]
    G --> R[Robot in MuJoCo<br/>poses are motor targets]
    R --> M[Measured: speed, foot sliding,<br/>tilt, torque at the limit]
```

![Three panels: the generated trot as animation, on the robot, and on a robot with weak motors](figures/demo.gif)

The animation above comes from [`demo.py`](demo.py). Left: playback of the generated poses. The trunk follows the plan.
Middle: the simulated Unitree Go1 tracks the same poses with its motors. Right: the same robot with 25 % of its torque.

### 1.2 Quick reference

| Upstream part | Upstream file and lines | Our part | Use in robotics |
|---|---|---|---|
| Motion data: positions and quaternions for each joint and frame | [`Motion.py` 213-285](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/ai4animation/Animation/Motion.py#L213-L285) | [`gaits.py`](gaits.py) `clip`: joint angles for each frame | Reference motions for tracking controllers |
| Skeleton and forward kinematics | [`Skeleton.py` 63](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/ai4animation/Animation/Skeleton.py#L63) | [`robot.py`](robot.py) `leg_fk`, checked against MuJoCo | Foot positions from joint angles |
| Inverse kinematics (FABRIK) | [`FABRIK.py` 21](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/ai4animation/IK/FABRIK.py#L21) | [`robot.py`](robot.py) `leg_ik`, closed form for one leg | Joint angles for a wanted foot position |
| Features: root path, contacts, guidance | [`RootModule.py` 21](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/ai4animation/Animation/RootModule.py#L21), [`ContactModule.py` 13](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/ai4animation/Animation/ContactModule.py#L13) | [`generator.py`](generator.py) `samples`, `stance_mask` | Command and contact inputs of a policy |
| Phase extraction | [`PeriodicAutoencoder.py` 115-151](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/ai4animation/AI/Models/PeriodicAutoencoder.py#L115-L151) | [`phase.py`](phase.py), [`models.py`](models.py) `PeriodicAutoencoder` | Gait clock of a locomotion policy |
| Network for two valid futures | [`CodebookMatching.py` 13-57](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/ai4animation/AI/Models/CodebookMatching.py#L13-L57), [`CxM.py` 382](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/ai4animation/AI/Models/CxM.py#L382) | [`models.py`](models.py) `CodebookMatching` | Imitation policies that must not average actions |
| Training loop | [`CodebookMatching.py` 396](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/ai4animation/AI/Models/CodebookMatching.py#L396), toy tasks only | [`models.py`](models.py) `fit` | Supervised training of a motion prior |
| Run-time controller | [`Program.py` 273-286, 433-546](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/Demos/Locomotion/Quadruped/Program.py#L273-L286) | [`generator.py`](generator.py) `rollout` | Reference generator in front of a tracking controller |
| Viewer | `ai4animation/Standalone/`, on raylib | [`demo.py`](demo.py), MuJoCo renderer | Inspection of a motion before a robot runs it |
| Physics | [`Physics.py`](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/ai4animation/Core/Physics.py): one visibility test | [`track.py`](track.py) `track`: MuJoCo with motors | The part that a robot adds |

### 1.3 Source rule

The upstream license is CC BY-NC 4.0. It does not allow commercial use.
This repository has the Apache-2.0 license. The two licenses do not fit together.
So this directory holds no upstream file and no adapted upstream function.
The code here follows the equations of the two papers. A test compares each file with the upstream files.
[`upstream_check.py`](upstream_check.py) imports the upstream package at run time. It copies nothing.
The robot model is the Unitree Go1 of [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/79a68d43c43bf2a2b281495be4c0fe7759506db2/unitree_go1), BSD-3-Clause. The code loads it from the submodule.
The motion data is ours: a script writes each clip. No recorded motion of upstream is in this directory.

## 2. Terms

### 2.1 Words

| Term | Meaning in this lesson |
|---|---|
| Pose | The 12 joint angles of the robot at one instant |
| Clip | A sequence of poses at 60 frames per second |
| Command | The wanted trunk velocity: forward, sideways, turn rate |
| Gait | The pattern in which the feet lift. A trot lifts the two diagonal pairs in turn. |
| Stride frequency | Full gait cycles in one second |
| Phase | The position in the gait cycle, from 0 to 1 cycle |
| Generator | A network that reads a pose and a command and writes the next 0.5 s of poses |
| Plain network | A generator that training fits with the mean squared error |
| Codebook matching | The generator of paper 2024: it picks one entry of a learned table of motions |
| Kinematic | Positions and angles only. No mass, no force. |
| Playback | The animation side: the program shows the poses as they are, and the trunk follows the plan |
| Tracking | The robot side: each motor pulls its joint to the pose with a spring law |
| Foot sliding | The speed of a foot over the ground while it is on the ground |

### 2.2 Symbols

| Symbol | Meaning | Unit |
|---|---|---|
| $`q`$ | Pose: 12 joint angles | rad |
| $`X`$ | Input of the generator: pose, joint velocity, command | mixed |
| $`Y`$ | Output of the generator: 16 poses over the next 0.5 s | rad |
| $`Z_X`$, $`Z_Y`$ | Code probabilities that the input side and the output side predict | none |
| $`A`$, $`F`$, $`B`$, $`S`$ | Amplitude, frequency, offset and phase shift of a sinusoid | signal unit, Hz, signal unit, cycles |
| $`N`$ | Samples in one time window | none |
| $`k_p`$ | Gain of the motor position loop | N m / rad |
| $`\tau`$ | Motor torque | N m |

## 3. Core Architecture

```mermaid
flowchart TD
    subgraph Data
        S[gaits.py<br/>scripted trot, 80 clips] --> X[generator.samples<br/>X: pose, velocity, command<br/>Y: next 16 poses]
    end
    subgraph Learn
        X --> PN[models.Regressor<br/>plain network]
        X --> CM[models.CodebookMatching<br/>encoder, estimator, decoder]
        S --> PA[models.PeriodicAutoencoder<br/>phase of the gait]
    end
    subgraph Run
        PN --> RO[generator.rollout<br/>predict each 0.1 s, blend]
        CM --> RO
        RO --> PB[track.playback<br/>animation]
        RO --> TR[track.track<br/>MuJoCo, motor targets]
    end
    TR --> ME[track.metrics<br/>results/results.json]
    PB --> ME
```

The loop of `rollout` follows the upstream controller: one prediction each 0.1 s, 16 poses over 0.5 s.
Upstream sets these numbers in [`Program.py` 45-48](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/Demos/Locomotion/Quadruped/Program.py#L45-L48).

## 4. Prerequisites

| Item | Value |
|---|---|
| Environment | The pixi environment `pora` of this repository: NumPy, PyTorch, MuJoCo, Matplotlib, Pillow |
| Submodule for the robot | `git submodule update --init third_party/mujoco_menagerie` |
| Submodule for the upstream check | `git submodule update --init third_party/ai4animationpy` (305 MB) |
| Hardware | A CPU. The full run needs about 13 minutes with 2 threads. No GPU. |
| Renderer for the animation | EGL or OSMesa (`MUJOCO_GL=egl` is the default of `demo.py`) |

## 5. Quickstart

Run each command in the root folder of the repository.

```bash
pixi run --frozen -e pora python -m integrations.ai4animation.demo
```

The demo trains the generator, prints one table and writes `figures/demo.gif`. It needs about 2 minutes.

```bash
pixi run --frozen -e pora python -m integrations.ai4animation.experiments
pixi run --frozen -e pora python -m integrations.ai4animation.report --write
pixi run --frozen -e pora python -m pytest integrations/ai4animation/tests -q
```

The first command writes [`results/results.json`](results/results.json) and the figures.
The second command writes each measured table of this file from the results files.
On a cluster, one job does all steps: `tools/submit.sh slurms/ai4animation_lesson.sh` ([script](../../slurms/ai4animation_lesson.sh)).

## 6. Stage 1: the skeleton and the motion data

Animation stores a motion as one pose for each frame. A skeleton says how the joints hang together.
Upstream stores the position and the rotation of each joint for each frame, in one `.npz` file ([`Motion.py` 213-236](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/ai4animation/Animation/Motion.py#L213-L236)).
A robot stores less: the joint angles. Forward kinematics gives the positions when they are necessary.

**Analogy.** A flip book holds one drawing for each instant. The book does not know why the figure moves.

We do not use the recorded dog motion of upstream. Its license does not fit, and a dog has other limbs than the Go1.
A script writes the clips: a trot with a known phase, a known speed and a known foot path.
So each later measurement has a true value to compare with.

<!-- report:data -->
| Item | Value |
|---|---|
| Robot | Unitree Go1, MuJoCo Menagerie, 12 joints, 12.74 kg |
| Our forward kinematics against MuJoCo, largest difference | 1.7e-16 m |
| Inverse then forward kinematics, largest difference | 2.2e-16 m |
| Clips | 80, of which 40 start from standing |
| Motion data | 15600 frames at 60 frames per second = 260 s, 0.75 MB |
| Training pairs (pose and command, next 0.5 s) | 13200 |
<!-- /report:data -->

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.ai4animation.experiments e1
```

**Observe.** Experiment `e1`, [`results/results.json`](results/results.json), figure [`figures/01_skeleton_and_data.png`](figures/01_skeleton_and_data.png).

![Foot paths, foot heights and joint angles of one scripted trot clip](figures/01_skeleton_and_data.png)

<!-- report:script -->
| Command (m/s) | Stride frequency of the script (Hz) | Counted steps of one foot (1/s) | Foot lift (m) | Speed that the stance feet imply (m/s) | Foot sliding in playback (m/s) |
|---|---|---|---|---|---|
| 0.2 | 2.60 | 2.59 | 0.090 | 0.18 | 0.000 |
| 0.5 | 2.90 | 2.92 | 0.090 | 0.46 | 0.000 |
| 0.8 | 3.20 | 3.26 | 0.090 | 0.73 | 0.000 |
<!-- /report:script -->

The speed that the stance feet imply is a little below the command.
Our estimate counts a foot as a stance foot while it is within 1 cm of the lowest foot. So it also counts the start of each swing.
Playback shows no foot sliding, because the script moves the trunk with the stance feet.

**Teach back.**

1. Why does a robot clip need only joint angles, and an animation clip positions and rotations?
2. Which two facts does a scripted clip give that a recorded clip does not give?

**Gap check.**

- The clips hold one gait and flat ground. Upstream data holds turns, sits, jumps and styles.
- A script has no noise. Recorded motion has noise, and a model must work with it.

## 7. Stage 2: the phase

A trot repeats. If you know where in the cycle the body is, you know most of the pose.
Paper 2022 calls this position the phase. It takes the phase from a Fourier transform of a time window.
The transform turns a curve of $`N`$ samples into coefficients $`c_j`$. Three sums give the sinusoid that fits best.

**Analogy.** A clock hand shows where in the hour you are. The phase is the clock hand of a gait.

The power of each frequency gives the amplitude, the mean frequency and the offset of a curve. A robot uses them as its gait clock.

```math
\textcolor{#168874}{p_j} = \frac{2}{N}\,\lvert c_j \rvert^2, \qquad \textcolor{#3078db}{A} = \sqrt{\frac{2}{N}\sum_{j=1}^{K} p_j}, \qquad \textcolor{#3078db}{F} = \frac{\sum_{j=1}^{K} \textcolor{#7d6cc4}{f_j}\,p_j}{\sum_{j=1}^{K} p_j}, \qquad \textcolor{#3078db}{B} = \frac{c_0}{N}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{p_j} &\quad \textcolor{#168874}{\textbf{power}\text{: strength of frequency j in the window}}
\\ \textcolor{#3078db}{A} &\quad \textcolor{#3078db}{\textbf{amplitude}\text{: size of the swing}}
\\ \textcolor{#3078db}{F} &\quad \textcolor{#3078db}{\textbf{frequency}\text{: power-weighted mean, in Hz}}
\\ \textcolor{#7d6cc4}{f_j} &\quad \textcolor{#7d6cc4}{\textbf{bin frequency}\text{: j divided by the window time}}
\\ \textcolor{#3078db}{B} &\quad \textcolor{#3078db}{\textbf{offset}\text{: mean of the window}}
\end{aligned}
```

These are equations 2 and 3 of paper 2022. Our code is [`phase.py`](phase.py) `fft_parameters`.

The four numbers build the curve back. Paper 2022 feeds this clean curve to the decoder, so the network must think in cycles.

```math
\hat{L}(t) = \textcolor{#3078db}{A}\,\sin\!\big(2\pi\,(\textcolor{#3078db}{F}\,t - \textcolor{#3078db}{S})\big) + \textcolor{#3078db}{B}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{A} &\quad \textcolor{#3078db}{\textbf{amplitude}\text{: from the Fourier sums}}
\\ \textcolor{#3078db}{F} &\quad \textcolor{#3078db}{\textbf{frequency}\text{: from the Fourier sums}}
\\ \textcolor{#3078db}{S} &\quad \textcolor{#3078db}{\textbf{phase shift}\text{: from one linear layer and atan2}}
\\ \textcolor{#3078db}{B} &\quad \textcolor{#3078db}{\textbf{offset}\text{: from the Fourier sums}}
\end{aligned}
```

This is equation 5 of paper 2022. Our code is `phase.sinusoid` and the method `forward` of `PeriodicAutoencoder`.

The phase becomes a point on a circle. A controller turns the point forward with the frequency and gets the phase of the next instant.

```math
P = \big(\textcolor{#3078db}{A}\,\sin(2\pi S),\; \textcolor{#3078db}{A}\,\cos(2\pi S)\big), \qquad \textcolor{#3078db}{S(t + \Delta t)} = S(t) - \textcolor{#3078db}{F}\,\textcolor{#7d6cc4}{\Delta t}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{A} &\quad \textcolor{#3078db}{\textbf{amplitude}\text{: radius of the circle}}
\\ \textcolor{#3078db}{S(t + \Delta t)} &\quad \textcolor{#3078db}{\textbf{next phase shift}\text{: the clock one step later}}
\\ \textcolor{#3078db}{F} &\quad \textcolor{#3078db}{\textbf{frequency}\text{: speed of the clock hand}}
\\ \textcolor{#7d6cc4}{\Delta t} &\quad \textcolor{#7d6cc4}{\textbf{time step}\text{: 0.1 s in our test}}
\end{aligned}
```

The left part is equation 8 of paper 2022. The right part is the rotation in its equation 9. Our code: `phase.manifold`, `phase.advance`.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.ai4animation.experiments e2
```

**Observe.** Experiment `e2`, [`results/results.json`](results/results.json), figure [`figures/02_phase.png`](figures/02_phase.png).

![One joint curve with its sinusoid, the learned frequency, the learned phase and the phase manifold](figures/02_phase.png)

First test: the equations on a pure sinusoid in a window of 1 s.

<!-- report:pure_sinusoid -->
| Cycles in the window | True frequency (Hz) | F of equation 3 (Hz) | A of equation 3 (true: 1) |
|---|---|---|---|
| 2.0 | 1.97 | 1.97 | 1.00 |
| 3.0 | 2.95 | 2.95 | 1.00 |
| 2.6 | 2.56 | 3.52 | 1.02 |
| 2.9 | 2.85 | 3.03 | 1.02 |
| 3.2 | 3.15 | 3.33 | 0.98 |
<!-- /report:pure_sinusoid -->

The equations are exact when the window holds a whole number of cycles.
For other frequencies, the sharp ends of the window spread power to high frequencies. Then $`F`$ is too high.

Second test: the equations on one raw joint curve of the trot, the thigh angle of one leg.

<!-- report:phase_fft -->
| Command (m/s) | Stride frequency (Hz) | F of equation 3 (Hz) | Spread of F over the clip (Hz) | Phase error (cycles) | Error of the rebuilt sinusoid / variance |
|---|---|---|---|---|---|
| 0.2 | 2.60 | 3.61 | 0.30 | 0.008 | 1.92 |
| 0.5 | 2.90 | 3.46 | 0.05 | 0.001 | 0.99 |
| 0.8 | 3.20 | 3.72 | 0.29 | 0.003 | 0.86 |
<!-- /report:phase_fft -->

The phase of the largest Fourier bin follows the true gait phase well.
The frequency $`F`$ is wrong for a raw curve, so the rebuilt sinusoid does not fit the window.
This is why paper 2022 does not use the transform on raw curves. It uses it on curves that a network learns.

Third test: a periodic autoencoder on windows of all 12 joint velocities, 1500 training steps, 2 runs for each row.

<!-- report:phase_pae -->
| Model | Harmonic of each channel (runs apart by ;) | Frequency error, best channel (Hz) | Phase error (cycles) | Clock error after 0.1 s (cycles) | Rebuild error / variance |
|---|---|---|---|---|---|
| Ours: fft layer, 2 channels | 2, 1; 2, 2 | 0.05 | 0.003 | 0.006 | 0.018 |
| Ours: fft layer, 1 channel | 2; 2 | 0.23 | 0.012 | 0.033 | 0.141 |
| Ours: learned heads, 2 channels | 1, 1; 1, 1 | 2.17 | 0.034 | 0.215 | 0.073 |
| Upstream model class, 2 channels, same data, 1 run | 1, 1 | 1.43 | 0.117 | not measured | 0.065 |
<!-- /report:phase_pae -->

A harmonic of 1 means that the channel turns once for each stride. A harmonic of 2 means twice.
With the Fourier layer, the best channel knows the frequency and works as a clock.
Without that layer, the model learns the phase at the window center but not the frequency.
Paper 2022 reports the same for its own data. Without the Fourier layer it gets "a very noisy phase manifold".
The upstream Python model has no Fourier layer. It learns frequency and amplitude with network heads ([`PeriodicAutoencoder.py` 115-151](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/ai4animation/AI/Models/PeriodicAutoencoder.py#L115-L151)).
The last row is that upstream class on our windows, with our short training. It is one run, not a verdict on upstream.

**Teach back.**

1. Why does the mean frequency of equation 3 fail for 2.6 cycles in the window?
2. A channel has harmonic 2. Which two instants of a stride can it not tell apart?
3. Why can a model know the phase and still be a bad clock?

**Gap check.**

- The clock test uses clean scripted data. A real gait changes its frequency from step to step.
- Two runs are a small sample. In one run, no channel locked to the stride itself.
- We did not train a controller with the learned phase as input. Paper 2022 does that with a mixture of experts.

## 8. Stage 3: two valid futures

The robot stands. The command says "go". A trot can start with the left diagonal pair or with the right one.
Both starts are correct. The data holds both, half and half.
A plain network that training fits with the mean squared error learns the mean of both starts.
The mean lifts all four feet a little. That is no step of any gait.

**Analogy.** Two cars pass a tree, one on the left and one on the right. The mean path goes through the tree.

Codebook matching (paper 2024) gives the network a table of discrete codes. One encoder reads the future motion $`Y`$ and picks a code.
A second network, the estimator, reads only the input $`X`$ and must predict the same code probabilities.
At run time nobody knows the future. The estimator gives probabilities, and the model draws one code from them.
The decoder writes one motion for this code. One code stands for one of the two starts, not for their mean.

The loss has two terms: rebuild the motion from its code, and make both sides agree on the code. A robot policy can use the same loss for actions.

```math
L = \operatorname{MSE}\big(\textcolor{#168874}{Y},\, \textcolor{#3078db}{Y'}\big) + \operatorname{MSE}\big(\textcolor{#3078db}{Z_X},\, \textcolor{#168874}{Z_Y}\big)
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{Y} &\quad \textcolor{#168874}{\textbf{future motion}\text{: 16 poses of the data}}
\\ \textcolor{#3078db}{Y'} &\quad \textcolor{#3078db}{\textbf{rebuilt motion}\text{: decoder output for the drawn code}}
\\ \textcolor{#3078db}{Z_X} &\quad \textcolor{#3078db}{\textbf{estimated code}\text{: probabilities from the input alone}}
\\ \textcolor{#168874}{Z_Y} &\quad \textcolor{#168874}{\textbf{target code}\text{: probabilities from the future motion}}
\end{aligned}
```

These are equations 2, 3 and 5 of paper 2024. Our code is the method `loss` of `CodebookMatching` in [`models.py`](models.py).
The model draws the code with the Gumbel-softmax method, as in the paper. Our function is `gumbel_codes`.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.ai4animation.experiments e3
```

**Observe.** Experiment `e3`, [`results/results.json`](results/results.json), figure [`figures/03_two_futures.png`](figures/03_two_futures.png).

![Data with two answers, the plain network, codebook matching, and the first step of the robot gait](figures/03_two_futures.png)

First a task that you can draw. For each input $`x`$ the answer is a sine curve of size $`x`$. The same curve with a minus sign is as correct.

<!-- report:two_answers -->
| Model (code book: channels x classes) | Runs | Distance to the nearer answer / size of the answer | Size of the output / size of the answer | Outputs nearer to + |
|---|---|---|---|---|
| Ours: plain network, mean squared error | 3 | 0.97 (worst 0.98) | 0.03 | 100 % |
| Ours: codebook matching, 8 x 8, one-hot codes | 3 | 0.40 (worst 0.42) | 0.64 | 51 % |
| Ours: codebook matching, 8 x 8, soft codes in training | 3 | 0.45 (worst 0.56) | 0.58 | 53 % |
| Ours: codebook matching, 1 x 64, one-hot codes | 3 | 0.11 (worst 0.12) | 1.02 | 52 % |
| Ours: codebook matching, 1 x 64, soft codes in training | 3 | 0.11 (worst 0.11) | 0.99 | 51 % |
| Ours: codebook matching, 32 x 2, one-hot codes | 3 | 0.06 (worst 0.06) | 1.00 | 54 % |
| Ours: codebook matching, 32 x 2, soft codes in training | 3 | 0.20 (worst 0.49) | 0.84 | 57 % |
| Upstream class: MultiLayerPerceptron.Model | 1 | 0.98 | 0.03 | 62 % |
| Upstream class: CodebookMatching.DenseModel, 8 x 8 | 1 | 0.42 | 0.58 | 43 % |
| Upstream class: CodebookMatching.DenseModel, 1 x 64 | 1 | 0.33 | 0.67 | 90 % |
| Upstream class: CodebookMatching.DenseModel, 32 x 2 | 1 | 0.38 | 0.62 | 60 % |
<!-- /report:two_answers -->

The plain network gives an output near zero: the mean of the curve and its mirror image.
Codebook matching gives one of the two answers, but the shape of the code book matters.
With 8 channels of 8 classes, many outputs lie between the two answers.
We did not find the cause. One possible cause: the model draws each channel on its own, so the channels can disagree.
The upstream class at 8 x 8 gives about the same numbers as ours. For the other two shapes it stays behind ours.
Upstream trains with soft codes, and it adds a second network after the draw. We did not separate these effects.
This check is in [`upstream_check.py`](upstream_check.py) `part_toy`. It is one run for each row.
The released upstream networks also hold that second network, the denoiser ([`CxM.py` 144-153](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/ai4animation/AI/Models/CxM.py#L144-L153)).

Then the gait: the robot stands, and the command asks for a speed between 0.2 and 0.8 m/s.

<!-- report:first_step -->
| Source of the first 0.17 s after the command | One-sidedness (1 = one pair only) | Lift of the pair that lifts more (m) | Lift of the other pair (m) | Pair FR + RL first |
|---|---|---|---|---|
| Data, 40 starts | 1.00 | 0.029 | 0.000 | 50 % |
| Plain network | 0.10 | 0.017 | 0.015 | one output only |
| Codebook matching, 64 samples for each command | 0.53 | 0.015 | 0.005 | 49 % |
<!-- /report:first_step -->

The data always lifts one pair. The plain network lifts both pairs by about the same height.
Codebook matching lifts one pair more than the other, and it picks each side in about half of the draws.

**Teach back.**

1. Why is the mean of two correct answers not a correct answer here?
2. At run time, which network reads the future motion?
3. What does the matching term of the loss force the estimator to learn?

**Gap check.**

- Our code book has 8 channels of 8 classes for the gait. Paper 2024 uses 128 channels of 8 classes.
- The released upstream networks hold 256 channels of 4 classes (section 12). We did not train at that size.
- Other methods solve the same problem: diffusion and flow matching. See [`fundamentals/flow_matching/README.md`](../../fundamentals/flow_matching/README.md).

## 9. Stage 4: the generator on its own output

At run time no data pose exists. The generator reads the pose that it wrote itself 0.1 s before.
A small error in one prediction becomes the input of the next prediction. Errors can pile up.
Paper 2024 draws several codes, decodes each one, and keeps the candidate that starts nearest to the current pose.

**Analogy.** A singer who hears only his own voice drifts off the key. A singer with a fixed set of notes stays on it.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.ai4animation.experiments e4
```

**Observe.** Experiment `e4`, [`results/results.json`](results/results.json), figure [`figures/04_own_output.png`](figures/04_own_output.png).
Each generator runs on its own output for 30 s. The table shows the last 5 s, as a mean over 3 training runs.

![Foot height after 27 s on its own output, foot lift and implied speed for three commands](figures/04_own_output.png)

<!-- report:own_output -->
| Command (m/s) | Source | Foot lift / foot lift of the data | Steps of one foot (1/s) | Speed that the stance feet imply (m/s) | Distance to the nearest data pose (rad) |
|---|---|---|---|---|---|
| 0.3 | data | 1.00 | 2.70 | 0.28 | 0.00 |
|  | plain network | 1.59 (worst run 1.75) | 2.61 | 0.51 | 0.27 |
|  | codebook matching | 1.04 (worst run 1.05) | 2.68 | 0.26 | 0.02 |
| 0.5 | data | 1.00 | 2.90 | 0.46 | 0.00 |
|  | plain network | 1.61 (worst run 1.79) | 2.94 | 0.58 | 0.25 |
|  | codebook matching | 1.02 (worst run 1.05) | 2.88 | 0.44 | 0.02 |
| 0.7 | data | 1.00 | 3.11 | 0.64 | 0.00 |
|  | plain network | 1.64 (worst run 2.15) | 3.03 | 0.75 | 0.24 |
|  | codebook matching | 1.03 (worst run 1.03) | 3.08 | 0.62 | 0.02 |
<!-- /report:own_output -->

The plain network leaves the data. Its feet lift much higher than any clip, and its poses are far from each data pose.
Codebook matching stays near the data in each run. Its decoder can only write motions that some code stands for.
Paper 2024 compares the code book with the database of motion matching (its section 7.1).

**Teach back.**

1. Why does a training loss near zero not protect the plain network at run time?
2. What keeps the codebook generator near the data?

**Gap check.**

- "Near the data" is a kinematic statement. It says nothing about balance or forces.
- The command stays constant in each run. We did not test fast command changes.

## 10. Stage 5: the same motion on a robot

Now the poses are no longer the result. They are targets for 12 motors.
Each motor of the Go1 model acts as a spring between the target angle and the measured angle.

**Analogy.** Playback is a film of a walk. Tracking is a puppet on rubber bands: you move the bands, and the puppet follows as it can.

The motor law turns the angle error into torque, up to a limit. A heavy or fast motion can ask for more than the limit.

```math
\textcolor{#3078db}{\tau} = \operatorname{clip}\big(\textcolor{#c05192}{k_p}\,(\textcolor{#168874}{q^{\mathrm{ref}}} - q),\; \pm\,\textcolor{#7d6cc4}{\tau_{\max}}\big) - \textcolor{#7d6cc4}{d}\,\dot{q}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\tau} &\quad \textcolor{#3078db}{\textbf{torque}\text{: what moves the joint}}
\\ \textcolor{#c05192}{k_p} &\quad \textcolor{#c05192}{\textbf{gain}\text{: 100 N m for each rad}}
\\ \textcolor{#168874}{q^{\mathrm{ref}}} &\quad \textcolor{#168874}{\textbf{target angle}\text{: one pose of the generator}}
\\ \textcolor{#7d6cc4}{\tau_{\max}} &\quad \textcolor{#7d6cc4}{\textbf{torque limit}\text{: 23.7 N m, knee 35.55 N m}}
\\ \textcolor{#7d6cc4}{d} &\quad \textcolor{#7d6cc4}{\textbf{joint damping}\text{: brakes fast joint motion}}
\end{aligned}
```

The values come from the model file [`go1.xml`](https://github.com/google-deepmind/mujoco_menagerie/blob/79a68d43c43bf2a2b281495be4c0fe7759506db2/unitree_go1/go1.xml). A test reads them from the loaded model.
No balance controller runs. The robot gets the poses and nothing else. This is the weakest fair bridge from animation to a robot.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.ai4animation.experiments e5
```

**Observe.** Experiment `e5`, [`results/results.json`](results/results.json), figure [`figures/05_robot.png`](figures/05_robot.png). Each run lasts 10 s.

![Speed that arrives on the robot, foot sliding, and one reference in seven worlds](figures/05_robot.png)

In playback, the speed is the command by definition, because the program moves the trunk.
On the robot, the speed is a result of foot forces.

<!-- report:robot_references -->
| Command | Reference | Animation: foot sliding (m/s) | Robot: speed / command | Robot: foot sliding (m/s) | Robot: largest tilt (deg) | Robot: joint error, RMS (rad) | Robot: torque at the limit | Robot fell |
|---|---|---|---|---|---|---|---|---|
| 0.3 m/s, 0.0 rad/s | scripted | 0.01 | 0.54 | 0.07 | 4 | 0.052 | 0.0 % | no |
|  | codebook | 0.09 | 0.44 | 0.07 | 3 | 0.052 | 0.0 % | no |
|  | plain | 0.24 | 0.82 | 0.18 | 30 | 0.069 | 0.2 % | no |
| 0.5 m/s, 0.0 rad/s | scripted | 0.02 | 0.68 | 0.09 | 5 | 0.056 | 0.0 % | no |
|  | codebook | 0.09 | 0.58 | 0.09 | 5 | 0.055 | 0.0 % | no |
|  | plain | 0.32 | 0.67 | 0.23 | 35 | 0.077 | 1.6 % | no |
| 0.7 m/s, 0.0 rad/s | scripted | 0.03 | 0.75 | 0.12 | 7 | 0.059 | 0.0 % | no |
|  | codebook | 0.10 | 0.68 | 0.12 | 6 | 0.059 | 0.0 % | no |
|  | plain | 0.25 | 0.79 | 0.19 | 14 | 0.070 | 0.6 % | no |
| 0.4 m/s, 0.5 rad/s | scripted | 0.03 | 0.61, turn 0.90 | 0.08 | 4 | 0.055 | 0.0 % | no |
|  | codebook | 0.10 | 0.44, turn 0.79 | 0.09 | 7 | 0.055 | 0.0 % | no |
|  | plain | 0.27 | 0.44, turn 0.46 | 0.16 | 8 | 0.062 | 0.0 % | no |
<!-- /report:robot_references -->

The robot does not fall in these runs, but it moves slower than the plan.
The reference of the plain network makes the trunk tilt most. Its high steps are not in the data.

Then one reference, from codebook matching at 0.5 m/s, in seven worlds. The generator sees none of the changes.

<!-- report:robot_worlds -->
| World | Speed / command | Foot sliding (m/s) | Largest tilt (deg) | Joint error, RMS (rad) | Torque at the limit | Fell |
|---|---|---|---|---|---|---|
| as the model file | 0.58 | 0.09 | 5 | 0.055 | 0.0 % | no |
| payload +3 kg | 0.48 | 0.10 | 5 | 0.067 | 0.0 % | no |
| payload +6 kg | 0.39 | 0.11 | 5 | 0.079 | 0.0 % | no |
| friction 0.3 | 0.79 | 0.18 | 6 | 0.054 | 0.0 % | no |
| friction 0.1 | 0.69 | 0.35 | 8 | 0.056 | 0.0 % | no |
| torque limit 40 % | 0.26 | 0.09 | 5 | 0.069 | 21.5 % | no |
| torque limit 25 % | 0.02 | 0.05 | 13 | 0.169 | 45.8 % | no |
<!-- /report:robot_worlds -->

A payload and weak motors slow the robot. With a quarter of the torque it almost stands still.
A floor with less friction makes the robot faster in this test. We did not expect that.
A possible cause: the feet touch the ground during the swing, and a smooth floor brakes them less. We did not test this.
The animation is the same in each world. That is the point of this table.

The first step shows the cost of the mean motion on a robot.

<!-- report:first_step_robot -->
| Generator | Runs | Both pairs lifted at the same time (m) | Deepest push of a foot below standing (m) | Pair FR + RL first | Robot: trunk drop in the first 0.5 s (m) |
|---|---|---|---|---|---|
| Plain | 1 | 0.048 (worst 0.048) | -0.048 | one output only | 0.025 |
| Codebook, 8 candidates | 8 | 0.005 (worst 0.011) | -0.046 | 75 % | 0.013 |
| Codebook, 1 candidate | 8 | 0.003 (worst 0.008) | -0.062 | 25 % | 0.009 |
<!-- /report:first_step_robot -->

The plain network lifts both pairs at the same time. For an instant the robot stands on no pair, and its trunk drops.
Codebook matching lifts one pair at a time. The choice among 8 candidates changes little in this test.
Each generator pushes some foot below the standing height at the start. No clip does that.
So the start is the weakest part of each generator here.

**Teach back.**

1. In which world does playback differ from the plan? Why?
2. Why does a perfect kinematic motion not give a perfect robot motion?
3. Which sensor signals does a robot need that the generator never reads?

**Gap check.**

- The robot is a simulation. No hardware ran.
- A real system adds a controller that reads the trunk state. Section 11 names the usual ways.
- We did not tune the scripted gait for this robot. A tuned gait can give a higher speed share.

## 11. Where animation ends and robot control starts

| Question | Character animation (upstream) | Robot control (this lesson, stage 5) |
|---|---|---|
| What is the output? | Poses of bones. The program writes them to the skeleton. | Targets for motors. Physics decides the pose. |
| Who moves the trunk? | The network predicts the root path, and the program sets it ([`Program.py` 467-471](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/Demos/Locomotion/Quadruped/Program.py#L467-L471)). | Only the forces of the feet on the ground. |
| What is a contact? | A label from a second network. Inverse kinematics pins the foot. | A force with a friction limit. The foot can slip. |
| Is balance checked? | No. The file `Core/Physics.py` holds one visibility test. | In each instant. A fall ends the run. |
| Are there torque limits? | No. | Yes: 23.7 N m, at the knee 35.55 N m, for the Go1. |
| What does the model read back? | Its own last output. | The measured state, if a controller uses it. Our tracking does not. |
| What is a good result? | The motion looks natural and follows the stick. | The robot reaches the goal, does not fall and stays in its limits. |

Robot learning uses the three ideas of this lesson in its own way.

A gait clock is an input of many locomotion policies. The clock advances with a frequency, as in section 7.

```math
\textcolor{#3078db}{\phi_{t+1}} = \textcolor{#3078db}{\phi_t} + 2\pi\,\textcolor{#7d6cc4}{f}\,\textcolor{#7d6cc4}{\Delta t}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\phi_{t+1}} &\quad \textcolor{#3078db}{\textbf{next phase}\text{: input of the next policy step}}
\\ \textcolor{#3078db}{\phi_t} &\quad \textcolor{#3078db}{\textbf{phase}\text{: gait clock, in rad}}
\\ \textcolor{#7d6cc4}{f} &\quad \textcolor{#7d6cc4}{\textbf{gait frequency}\text{: drawn at each reset}}
\\ \textcolor{#7d6cc4}{\Delta t} &\quad \textcolor{#7d6cc4}{\textbf{control step}\text{: time of one policy step}}
\end{aligned}
```

| Idea | Where robot learning uses it | Evidence |
|---|---|---|
| Phase as a clock | MuJoCo Playground, Berkeley Humanoid: the phase advances by a drawn gait frequency. | [`joystick.py` 228-229, 329-330](https://github.com/google-deepmind/mujoco_playground/blob/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/rss2025/mujoco_playground/_src/locomotion/berkeley_humanoid/joystick.py#L228-L229) |
| Phase as an input | The policy reads the cosine and the sine of the phase. | [`joystick.py` 400-401](https://github.com/google-deepmind/mujoco_playground/blob/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/rss2025/mujoco_playground/_src/locomotion/berkeley_humanoid/joystick.py#L400-L401) |
| Phase as a foot plan | A reward compares the foot height with a curve over the phase. | [`joystick.py` 648-659](https://github.com/google-deepmind/mujoco_playground/blob/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/rss2025/mujoco_playground/_src/locomotion/berkeley_humanoid/joystick.py#L648-L659), [`gait.py` 32-42](https://github.com/google-deepmind/mujoco_playground/blob/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/rss2025/mujoco_playground/_src/gait.py#L32-L42) |
| Kinematic motion as a reference | A policy learns in simulation to track a reference motion with forces. | Peng et al., DeepMimic, [arXiv 1804.02717](https://arxiv.org/abs/1804.02717) |
| Two valid futures | Imitation policies for arms draw one action sequence from a learned distribution. | [`fundamentals/flow_matching/README.md`](../../fundamentals/flow_matching/README.md) |

The difference to upstream: Playground sets the clock by a formula. Paper 2022 learns it from data.
We did not train a tracking policy in this lesson. Stage 5 uses the motor springs alone.

## 12. How to run the original

Upstream asks for Python 3.12 and a Conda environment (its documentation, page "Installation").
We used `uv` and a CPU build of PyTorch, in a folder outside the repository.
The commands below do not install into the submodule. `PYTHONPATH` makes the upstream package visible.

```bash
git submodule update --init third_party/ai4animationpy
ENV=$HOME/imv_data/ai4animationpy/venv
uv venv --python 3.12 "$ENV"
uv pip install --python "$ENV/bin/python" --index-url https://download.pytorch.org/whl/cpu torch torchvision torchaudio
uv pip install --python "$ENV/bin/python" raylib numpy scipy matplotlib scikit-learn einops pygltflib pyscreenrec tqdm pyyaml sounddevice soundfile
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=third_party/ai4animationpy:. "$ENV/bin/python" -m integrations.ai4animation.upstream_check
```

The last command writes [`results/upstream_check.json`](results/upstream_check.json). It needs no display.
With a display, upstream starts its quadruped demo with `python Demos/Locomotion/Quadruped/Program.py` in the upstream folder.

The release holds these motion files:

<!-- report:upstream_motions -->
| Folder under Demos/_ASSETS_ | Motion files | Joints | Frames per second | Seconds | MB |
|---|---|---|---|---|---|
| Cranberry | 5 | 29 | 120 | 410 | 36.5 |
| Geno | 5 | 23 | 60 | 1155 | 40.6 |
| Quadruped | 5 | 27 | 60 | 139 | 5.0 |
<!-- /report:upstream_motions -->

The release holds these trained networks:

<!-- report:upstream_networks -->
| File under Demos/ | Class | Parameters | Inputs | Outputs | Code book (channels x classes) | Widest layer | One forward pass, CPU (ms) |
|---|---|---|---|---|---|---|---|
| `Locomotion/Quadruped/Network.pt` | CxM.MotionModel | 15.05 M | 339 | 16 x 327 | 256 x 4 | 1024 | 3.9 |
| `Locomotion/Quadruped/Postprocessor.pt` | CategoricalEncoderDecoder.Model | 0.41 M | 504 | 64 | 64 x 4 | 256 | 0.3 |
| `Locomotion/Biped/Network.pt` | CxM.MotionModel | 15.16 M | 441 | 16 x 279 | 256 x 4 | 1024 | 4.3 |
| `Locomotion/Biped/PostProcessor.pt` | CategoricalEncoderDecoder.Model | 0.40 M | 456 | 64 | 64 x 4 | 256 | 0.4 |
| `Authoring/Models/Network.pt` | CxM.MotionModel | 15.16 M | 441 | 16 x 279 | 256 x 4 | 1024 | 4.3 |
| `Authoring/Models/PostProcessor.pt` | CategoricalEncoderDecoder.Model | 0.40 M | 456 | 64 | 64 x 4 | 256 | 0.4 |
<!-- /report:upstream_networks -->

The locomotion networks are of the class `CxM.MotionModel`. It is codebook matching with a denoiser after the estimator.
Paper 2024 names 128 channels of 8 classes and layers of 1024 units. The released files hold 256 channels of 4 classes.
At run time the upstream program does not draw a code. It calls the network with `sample=False` ([`CxM.py` 48-49](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/ai4animation/AI/Models/CxM.py#L48-L49), [`Program.py` 460-462](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/Demos/Locomotion/Quadruped/Program.py#L460-L462)).
Then the code is the plain softmax of the estimate, and the denoiser refines it.
The release holds no training program for these networks, and no test.

We ran the upstream quadruped controller without a window. A fixed stick input replaced the gamepad.

<!-- report:upstream_controller -->
| Item | Value |
|---|---|
| Default character `dog` | ValueError: Actor: selected bones ['HeadSite'] absent from scene entities (full namespace has 26 entities). |
| Network file name | the program asks for PostProcessor.pt, the release holds Postprocessor.pt |
| Device | the network files hold CUDA tensors; mapped to the CPU in this process |
| Character that ran | wolf |
| Simulated time | 8 s in 240 frames |
| Speed of the update loop, CPU | 72 frames per second |
| Target speed of the program | 1.00 m/s |
| Root speed, second half | 1.10 m/s |
| Distance of the root | 8.73 m |
<!-- /report:upstream_controller -->

Three things stopped the unchanged program on our machine:

1. The default character `dog` does not start. Its model file lacks the bone `HeadSite` that the bone list names ([`Actor.py` 53-58](https://github.com/facebookresearch/ai4animationpy/blob/0feae690aebd0a4cb47a084577a50a937dd7edd1/ai4animation/Components/Actor.py#L53-L58)).
2. The program opens `PostProcessor.pt`. The file of the release has the name `Postprocessor.pt`. Linux tells the two names apart.
3. The network files hold CUDA tensors, and the program loads them without a device map. A machine without CUDA cannot load them.

Our check works around each point inside its own process. It uses the character `wolf`, a file search without case and a CPU map.
It changes no upstream file.

## 13. API/Interface

### Command lines

| Command | Purpose |
|---|---|
| `python -m integrations.ai4animation.demo [--no-gif]` | Train, generate, track, print one table, write `figures/demo.gif` |
| `python -m integrations.ai4animation.experiments [e1 ... e5] [--quick]` | Run experiments, write `results/results.json` and figures |
| `python -m integrations.ai4animation.report [--write]` | Print the measured tables, or write them into this file |
| `python -m integrations.ai4animation.upstream_check [PART ...]` | Run the upstream package, write `results/upstream_check.json` |

### Functions

| Function | Input | Output |
|---|---|---|
| `robot.leg_fk(q)`, `robot.leg_ik(p)` | Joint angles `(..., 4, 3)` or foot positions | Foot positions in the hip frames, or joint angles |
| `gaits.clip(gait, command, duration, start_phase, from_stand)` | A gait name and a command | A dictionary with `q`, `psi`, `freq`, `contact`, `root_velocity` |
| `phase.fft_parameters(curves, dt)` | Curves `(..., N)` | `A`, `F`, `B` of equations 2 and 3 |
| `models.CodebookMatching(x_dim, y_dim, channels, classes)` | Sizes | A module with `loss`, `sample`, `probabilities` |
| `models.fit(model, data, steps)` | A model with a method `loss` | The loss terms of the last 50 steps |
| `generator.rollout(model, command, k)` | A trained model and a command for each frame | A `Rollout` with the poses `q` |
| `track.track(q_ref, fps, payload, friction, torque_scale)` | Poses and world changes | A `Log` of the simulated robot |
| `track.metrics(log, command)` | A `Log` | Speed share, foot sliding, tilt, torque at the limit, fall |

### Files

| File | Content |
|---|---|
| [`results/results.json`](results/results.json) | Each number of sections 6 to 10 |
| [`results/upstream_check.json`](results/upstream_check.json) | Each number of section 12 |
| `figures/0*.png`, `figures/demo.gif` | Made by `experiments.py` and `demo.py` |

## 14. Verification

| Check | Command | Result |
|---|---|---|
| Tests | `pixi run --frozen -e pora python -m pytest integrations/ai4animation/tests -q` | `22 passed`, in Slurm job 26172490 and on a second machine |
| Experiments, upstream check, tables, tests in one job | `tools/submit.sh slurms/ai4animation_lesson.sh` | Slurm job 26172490 on a CPU node with 2 threads, 2026-12-08: 12 min 26 s. Experiments 637 s, upstream check 91 s. |
| Tables of this file | `python -m integrations.ai4animation.report --write` | A test fails when a table differs from the results files |
| No upstream code | Test `test_package_holds_no_upstream_file` | Fewer than 3 shared long lines for each file pair |

Each number of sections 6 to 12 comes from that job. The animation `figures/demo.gif` comes from a run of `demo.py` on a machine with EGL.
The tests compare our code with independent references. These are the MuJoCo model, a plain loop for the Fourier sums and counts of samples.

## 15. What did not run, and what the tests do not cover

| Item | State | Reason |
|---|---|---|
| Upstream demos with a window | Not run | Our machine has no display. The upstream viewer needs a window. |
| Upstream biped and authoring demos | Networks loaded and called. Programs not run. | Time. The check covers the quadruped program only. |
| Unchanged upstream quadruped program | Does not start on Linux without CUDA | The three points of section 12 |
| Foot sliding of the upstream controller | No reliable number | The results file holds `foot_skate_mps`: the speed of a foot within 2 cm of its lowest height. We did not read the contact labels of the program, so we do not use this number. |
| Upstream training examples in `Demos/AI` and in `CodebookMatching.py` | Not run | The demo programs start in window mode (`Demos/AI/ToyExample/Program.py` 97). The toy functions draw live plots. We trained the upstream classes with our own loop. |
| Training of the released upstream networks | Not possible | The release holds no training program and only samples of the data. |
| Upstream motion data on the robot | Not done | The license is non-commercial, and a dog skeleton needs retargeting to the Go1. |
| A tracking policy or a balance controller | Not done | Stage 5 measures the bare bridge. Section 11 names the next step. |
| Real robot | Not done | No hardware. |
| GPU | Not used | Each run fits on a CPU. |

The tests do not cover the figures and the animation. They do not prove the cause of the code book effect in section 8.
