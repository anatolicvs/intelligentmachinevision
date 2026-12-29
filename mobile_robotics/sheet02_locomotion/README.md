# Sheet 02: Differential drive and control paradigms

## Overview

A differential-drive robot steers with two wheel speeds. One command $(v_l, v_r, t)$ drives it along one circular arc.
A straight line and a turn on the spot are the two limit cases. The robot can never move sideways.
This sheet asks how many arcs you need between two poses. Then you turn the arc into code.
Two extensions follow: Euler integration of the arc, and a potential-field controller from the control-paradigm lecture.

| Item | Value |
|---|---|
| Sheet | `sheet02.pdf`, pages 1 and 2 |
| Lecture | `03-locomotion.pdf` p3-6 (ICC, forward kinematics), p16-18 (non-holonomic constraints). `02-paradigms.pdf` p16-20 (potential fields). |
| Official solution | `files/exercises/solutions/02/sheet02sol.pdf`, pages 1 to 5 (course copy) |
| Your file | [`exercise.py`](exercise.py): 9 functions to fill in |
| Our solution | [`solution.py`](solution.py). Code that is not a task: [`helpers.py`](helpers.py) (SciPy reference integrator, map, plots). |
| Deeper lesson | None. Related code: `isaac-sim/lime_lab/kinematics.py:47` (`diff_drive_forward`, wheel speeds to $v, \omega$); the Euler unicycle step of PoRA ch01 (`third_party/pora-exercises/ch01/exercises/nonholonomic_wheeled_robot_dynamics.ipynb`, cell 10). |
| Time | About 2 hours |
| After this sheet | You can predict the pose after a wheel command and plan short command sequences. You can judge an integrator and explain a local minimum. |

One command moves the robot in four steps:

<p align="center">
  <img src="assets/flow_mr-s02-command.png" alt="The command (v_l, v_r, t) gives the speed v = (v_r + v_l) / 2 and the turn rate omega = (v_r - v_l) / l. The robot turns by dtheta = omega t and moves the chord v t sinc(dtheta / 2) along theta + dtheta / 2. The result is the new pose (x', y', theta + dtheta)." width="840">
</p>

*Read from left to right: from the wheel speeds to the new pose.*

## Prerequisites

| Item | Value |
|---|---|
| Environment | pixi environment `pora` (NumPy, SciPy, Matplotlib, pytest). Install pixi (https://pixi.sh). |
| Working directory | The repository root |
| Local course copy | Not needed. No test reads it. You need it only to read the sheet and the slides. |
| Background | Sheet 01: rotation matrices. Sine and cosine of a sum. |

## Quickstart

```bash
pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 02
pixi run --frozen -e pora python mobile_robotics/sheet02_locomotion/run.py --target exercise
```

The first command tests your `exercise.py`. At the start it reports `OPEN`: 19 open tests and 1 passed test.
The passed test checks the SciPy reference integrator. It needs no task.
The second command writes your figures with the suffix `_exercise` into `figures/`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
Do Ex 2a first: the checks of Ex 1 drive your `diffdrive`.

### Ex 2a: forward kinematics, `diffdrive` (sheet02.pdf p1)

Two wheels at different speeds roll about one common point, the instantaneous centre of curvature (ICC).
The robot turns about the ICC like a door about its hinge. With equal wheel speeds the ICC is infinitely far away, and the robot drives straight.
The lecture gives the rates and the ICC (03-locomotion p4):

$$
\omega=\frac{v_r-v_l}{l},\qquad v=\frac{v_r+v_l}{2},\qquad R=\frac{v}{\omega}=\frac{l}{2}\,\frac{v_l+v_r}{v_r-v_l},\qquad ICC=(x-R\sin\theta,\ y+R\cos\theta)
$$

The forward kinematics turns the robot by $\Delta\theta=\omega t$ about the ICC (03-locomotion p5). We rewrite that rotation.
The robot starts at $p-ICC=R(\sin\theta,\,-\cos\theta)$. After the turn it is at $R(\sin(\theta+\Delta\theta),\,-\cos(\theta+\Delta\theta))$. The difference is

$$
p'-p=2R\sin\frac{\Delta\theta}{2}\begin{bmatrix}\cos(\theta+\Delta\theta/2)\\ \sin(\theta+\Delta\theta/2)\end{bmatrix}
= v\,t\,\frac{\sin(\Delta\theta/2)}{\Delta\theta/2}\begin{bmatrix}\cos(\theta+\Delta\theta/2)\\ \sin(\theta+\Delta\theta/2)\end{bmatrix},
\qquad \theta'=\theta+\Delta\theta .
$$

The second form uses $R\,\Delta\theta=v\,t$. It has no division by $v_r-v_l$. For $\Delta\theta\to 0$ the factor goes to 1: the straight line.
For $v=0$ the chord is 0: the turn on the spot. So one formula covers all three cases.

**Analogy.** A door on its hinge. The ICC is the hinge and the robot is the door handle. Equal wheel speeds move the hinge to infinity.

**Do.** Fill in `diffdrive` and `apply_commands`. Use the ICC form of the deck or the chord form above.
Trap 1: a test `v_l == v_r` with `==`. `test_ex2_near_straight_command_stays_exact` uses $v_r-v_l=10^{-13}$. The ICC form then divides by $10^{-13}$.
Trap 2: `np.sinc(z)` is $\sin(\pi z)/(\pi z)$. So the factor above is `np.sinc(dtheta / (2 * np.pi))`.

**Observe.** `test_ex2_arc_matches_the_integral_of_the_deck` compares `diffdrive` with a SciPy solution of the motion equations (03-locomotion p5-6). The difference stays below $10^{-9}$ on 30 random commands.
The trap, from `results.json` (`ex2a_near_straight`): start (1.3, 2.1, 1.0), $v_l$ = 0.3 m/s, t = 3 s.

| $v_r - v_l$ [m/s] | ICC form with `==` | Our chord form |
|---|---|---|
| $10^{-6}$ | $1.8\times10^{-11}$ m | $5.0\times10^{-16}$ m |
| $10^{-9}$ | $6.4\times10^{-9}$ m | $6.3\times10^{-16}$ m |
| $10^{-11}$ | $7.1\times10^{-7}$ m | $9.9\times10^{-16}$ m |
| $10^{-13}$ | $1.1\times10^{-4}$ m | $4.4\times10^{-16}$ m |

A test also compares the rates with `diff_drive_forward` of `isaac-sim/lime_lab/kinematics.py:47`. That function takes wheel speeds in rad/s and a wheel radius.

**Teach back.** Where is the ICC for $v_l=-v_r$? Where is it for $v_l=0$?

**Gap check.** If the answer does not come, reread 03-locomotion p4. Put $v_l=-v_r$ and then $v_l=0$ into the formula for $R$.

**Course pitfall.** The official `diffdrive` tests the straight case with `v_l == v_r` (solution 02 p3). For the commands of the sheet that is harmless.
For nearly equal wheel speeds it loses digits, as the table above shows.

### Ex 1: the fewest commands and the shortest path (sheet02.pdf p1)

One command moves the robot along one arc. By the formula of Ex 2a, the move points along the mean heading $\theta+\Delta\theta/2$.
The goal lies 0.5 m to the right of the start, with the same heading $\pi/2$. So the turns of all commands must add up to $0$ or a full turn.

| Part | Our reasoning |
|---|---|
| (a) | One command must turn by $2\pi k$. For $k=0$ it drives straight ahead (along $+y$). For $k\neq0$ the chord is 0, because $\sin(\pi k)=0$. Neither reaches a point at the side. So one command is not enough. |
| (a) | Two commands turn by $\varphi_1$ and $\varphi_2=2\pi k-\varphi_1$. Chord 1 points along $\theta+\varphi_1/2$. Chord 2 points along $\theta+\varphi_1/2+\pi k$, which is the same line. The goal direction is $\theta-\pi/2$. So $\varphi_1=\pm\pi$: two half circles. The answer is 2. |
| (b) | A half circle with the chord $c$ has the length $\pi\lvert c\rvert/2$. With the chords $u$ and $d-u$ the length is $L(u)=\tfrac{\pi}{2}(\lvert u\rvert+\lvert d-u\rvert)\ge\tfrac{\pi d}{2}=\tfrac{\pi}{4}$ m. Each $u$ in $[0, d]$ reaches the bound. |
| (c) | No path is shorter than the straight distance $d$. Turn right by $\pi/2$ on the spot, drive $d$, turn left by $\pi/2$. A turn on the spot with wheel speeds $\pm v$ has $\lvert\omega\rvert=2v/l$, so it takes $\pi l/(4v)$. |
| (d) | The centre travels $d=0.5$ m. The turns on the spot add 0 m. |

The sheet keeps the wheel speed limit $v$ as a symbol. We use $v$ = 0.2 m/s and $l$ = 0.5 m.

**Analogy.** Parallel parking. A car cannot slide sideways into a gap. It needs an S-shaped move: two arcs.

**Do.** Fill in `two_arc_commands`, `turn_drive_turn_commands` and `path_length`.
Trap: after the first half circle the robot faces the other way. Its right side is now the other side of the road.
`path_length` measures the robot centre, not the wheels.

**Observe.** From `results.json` (`ex1`). Every plan ends at the goal with an error below $10^{-15}$ m:

| Plan | Commands $(v_l, v_r, t)$ | Length | Time |
|---|---|---|---|
| Two half circles, $u$ = 0 | (0.2, -0.2, 3.927 s), (0, 0.2, 7.854 s) | 0.7854 m | 11.78 s |
| Two half circles, $u$ = 0.25 m | (0.2, -0.0667, 5.890 s), (-0.0667, 0.2, 5.890 s) | 0.7854 m | 11.78 s |
| Turn, drive, turn | (0.2, -0.2, 1.963 s), (0.2, 0.2, 2.5 s), (-0.2, 0.2, 1.963 s) | 0.5 m | 6.43 s |

We swept 101 values of $u$ from -0.25 m to 0.75 m. Each $u$ from 0 to 0.5 m gives the shortest length, 0.785398 m (= $\pi/4$).
Outside that range the second half circle has to come back, and the path is longer.
In the turn-drive-turn plan each wheel travels 1.2854 m, while the centre travels 0.5 m.

![Ex 1: two-half-circle plans for five values of u, and the turn-drive-turn plan](figures/sheet02_plans.png)

![Ex 1b: path length against the first chord u](figures/sheet02_length_vs_u.png)

`test_ex1_chord_points_along_the_mean_heading` checks the lemma of part (a) on 30 random commands. `test_ex1_one_command_cannot_reach_the_goal` checks the one-command case.

**Teach back.** Why does each $u$ between 0 and $d$ give the same length? Answer with the length of a half circle.

**Gap check.** If the answer does not come, reread 03-locomotion p16-18 (non-holonomic constraints). Then draw the plans for $u=0$ and $u=d$.

**Course pitfall.** The title of the official solution reads "Exercise 3 solutions" (solution 02 p1). That is the number of this sheet in the 2016 course.
The official solution writes the function header of Ex 2a in MATLAB form, `function [x_n y_n theta_n]=diffdrive(...)` (solution 02 p2). The sheet asks for Python (sheet02.pdf p1).

### Ex 2b: the command sequence of the sheet (sheet02.pdf p2)

The sheet starts the robot at (1.5 m, 2.0 m, $\pi/2$) with $l$ = 0.5 m. The command c1 drives straight and c2 turns on the spot.
For c3, $v_l$ = 0.2 m/s and $v_r$ = 0 give $\omega=-0.4$ rad/s and $R=-0.25$ m $=-l/2$. So the ICC is the right wheel, which stands still. The robot swings about it.

**Analogy.** A dance in three steps: walk, turn on your heels, then swing around your right foot.

**Do.** Run `apply_commands` with `helpers.COMMANDS`. Trap: c2 has $v_r<0$; keep the sign.

**Observe.** From `results.json` (`ex2`):

| Pose | Ours $(x, y, \theta)$ | Official (solution 02 p4) |
|---|---|---|
| after c1 | (1.5, 2.9, 1.570796) | (1.500000, 2.900000, 1.570796) |
| after c2 | (1.5, 2.9, 1.170796) | (1.500000, 2.900000, 1.170796) |
| after c3 | (1.639676, 3.035655, 0.370796) | (1.639676, 3.035655, 0.370796) |

The largest difference is $2.7\times10^{-7}$ m: the official solution prints 6 decimals.

![Ex 2b: the path of the three commands](figures/sheet02_sequence.png)

**Teach back.** Why does the position stay the same during c2?

**Gap check.** If the answer does not come, compute $v=(v_r+v_l)/2$ for c2.

### Extension (03-locomotion p5-6): Euler steps against the exact arc

The lecture writes the pose as integrals of $v\cos\theta$, $v\sin\theta$ and $\omega$ (03-locomotion p5-6).
Euler steps replace each integral by short straight steps along the current heading. Each step cuts the corner of the arc.
The error after a fixed time shrinks in proportion to the step $h$:

$$
x_{k+1}=x_k+v\,h\cos\theta_k,\qquad y_{k+1}=y_k+v\,h\sin\theta_k,\qquad \theta_{k+1}=\theta_k+\omega\,h .
$$

**Analogy.** You draw a circle with a ruler. Short segments give a better circle, but never a perfect one.

**Do.** Fill in `euler_diffdrive`. Trap: update the heading after the position, as in the formula.

**Observe.** From `results.json` (`extension_euler`): the position error after c1, c2, c3 against the exact pose.

| Step $h$ [s] | 0.5 | 0.1 | 0.01 | 0.001 |
|---|---|---|---|---|
| Euler | $1.9\times10^{-2}$ m | $3.9\times10^{-3}$ m | $3.9\times10^{-4}$ m | $3.9\times10^{-5}$ m |
| Midpoint rule (`helpers`) | $3.2\times10^{-4}$ m | $1.3\times10^{-5}$ m | $1.3\times10^{-7}$ m | $1.3\times10^{-9}$ m |

The fitted slopes on the log-log plot are 1.000 (Euler) and 2.000 (midpoint).
PoRA ch01 steps its unicycle with $h$ = 0.01 s (`third_party/pora-exercises/ch01/exercises/dynamics.py:6`). On this sequence that gives 0.39 mm.
Only c3 adds error: c1 keeps $\theta$ constant and c2 has $v=0$, so Euler is exact for both.

![Euler and midpoint error against the step size](figures/sheet02_euler.png)

**Teach back.** Why is Euler exact for c1 and c2 but not for c3?

**Gap check.** If the answer does not come, write one Euler step for $\omega=0$ and one for $v=0$.

### Extension (02-paradigms p16-20): a potential field and its trap

The robot is a ball that rolls downhill in a landscape (02-paradigms p16). The goal is a valley and the walls are hills.
The robot follows the force $F=-\nabla U$. The goal pulls and the walls push. Where the two cancel, the robot stops: a local minimum (02-paradigms p19).
The deck gives no formula. Our potential has the attractive part and one repulsive part for each wall within $d_0$:

$$
U(p)=\tfrac12 k_{att}\lVert p-g\rVert^2+\sum_{\text{walls},\,d<d_0}\tfrac12 k_{rep}\Big(\frac1d-\frac1{d_0}\Big)^2,
\qquad
F=-k_{att}(p-g)+\sum_{\text{walls},\,d<d_0}k_{rep}\Big(\frac1d-\frac1{d_0}\Big)\frac{1}{d^2}\,\frac{p-c}{d}.
$$

Here $d$ is the distance to the closest point $c$ of the wall, and $\nabla d=(p-c)/d$. We use $k_{att}=k_{rep}=1$ and $d_0$ = 1 m.
The map copies the idea of 02-paradigms p19: a cup that opens away from the goal.

**Analogy.** A marble on a sloped table with a cup on it. A marble that rolls into the open side of the cup stays there.

**Do.** Fill in `potential`, `force` and `follow_field`. Trap: the sign. The force points downhill, $F=-\nabla U$.
`test_extension_force_is_minus_the_gradient` compares your force with central differences of your potential.

**Observe.** From `results.json` (`extension_potential_field`):

| Start | Result | Steps | End point | Distance to the goal | $\lVert F\rVert$ at the end |
|---|---|---|---|---|---|
| (1.0, 1.5) | reaches the goal | 213 | (8.47, 4.96) | 0.049 m | 0.049 |
| (1.0, 5.0) | stuck in the cup | 98 | (5.46, 5.00) | 3.035 m | $4.2\times10^{-7}$ |

The stuck point is a true local minimum. $U$ is higher at all 16 points of a ring with radius 5 cm.
On a grid of 339 start points (spacing 0.5 m), 266 reach the goal and 73 end in the cup.

![Potential field: the two paths, and the outcome for a grid of start points (green: goal, red: stuck)](figures/sheet02_potential_field.png)

**Teach back.** 02-paradigms p19 lists cures for local minima. Pick two and say why each one helps here.

**Gap check.** If the answer does not come, reread 02-paradigms p19-20.
One cure on p19 is a harmonic function. The HEDAC controller of this repository (`fundamentals/ergodic_control/hedac.py:9`) follows a field that solves a diffusion equation.

## Our numbers against the official solution

| Item | Official solution | Ours | Source of ours |
|---|---|---|---|
| Ex 1a | 2 commands: two half circles (solution 02 p1) | 2. One command cannot reach the goal. A two-command plan must start with a half turn. | tests, derivation above |
| Ex 1b | $\pi/4$ m for any diameters $u+v=d$ (solution 02 p1-2) | 0.785398 m for each $u$ in [0, 0.5]; longer outside | `results.json` |
| Ex 1c | $(v,-v,\tfrac{\pi l}{4v})$, $(v,v,\tfrac{d}{v})$, $(-v,v,\tfrac{\pi l}{4v})$ (solution 02 p2) | The same. With $v$ = 0.2 m/s: (0.2, -0.2, 1.963 s), (0.2, 0.2, 2.5 s), (-0.2, 0.2, 1.963 s) | `results.json` |
| Ex 1d | 0.5 m (solution 02 p2) | 0.5 m | `results.json` |
| Ex 2b | (1.500000, 2.900000, 1.570796), (1.500000, 2.900000, 1.170796), (1.639676, 3.035655, 0.370796) (solution 02 p4) | The same to 6 decimals; largest difference $2.7\times10^{-7}$ m | `results.json` |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `diffdrive(x, y, theta, v_l, v_r, t, l)` | Ex 2a | `(x_n, y_n, theta_n)` |
| `apply_commands(pose, commands, l)` | Ex 2b | array (k + 1, 3): the start pose and the pose after each command |
| `two_arc_commands(u, d=0.5, v=0.2, l=0.5)` | Ex 1a | two commands `(v_l, v_r, t)`: half circles with the chords u and d - u |
| `turn_drive_turn_commands(d=0.5, v=0.2, l=0.5)` | Ex 1c | three commands |
| `path_length(commands)` | Ex 1b, 1d | length of the path of the robot centre [m] |
| `euler_diffdrive(x, y, theta, v_l, v_r, t, l, dt)` | Extension | pose after Euler steps |
| `potential(p, goal, segments, k_att=1, k_rep=1, d0=1)` | Extension | $U(p)$ |
| `force(p, goal, segments, k_att=1, k_rep=1, d0=1)` | Extension | $-\nabla U(p)$, shape (2,) |
| `follow_field(start, goal, segments, ...)` | Extension | `(path, reached)` |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 02` | Tests `exercise.py`. |
| `pixi run --frozen -e pora python mobile_robotics/check.py show 02 diffdrive` | Prints our solution of `diffdrive`. |
| `pixi run --frozen -e pora python mobile_robotics/sheet02_locomotion/run.py` | Writes the figures and `results.json` of our solution (about 10 s). |

## Verification

| Check | Command | Result on 2026-11-29 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python mobile_robotics/check.py run --solution --sheet 02` | `DONE`: 20 passed |
| The scaffold | `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 02` | `OPEN`: 1 passed, 19 open, 0 failed |
| Figures | `pixi run --frozen -e pora python mobile_robotics/sheet02_locomotion/run.py` | 5 PNG files and `results.json` |
