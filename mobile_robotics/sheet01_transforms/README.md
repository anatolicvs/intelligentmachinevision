# Sheet 01: Homogeneous transforms and a laser scan

## Overview

A robot, its sensor and the world each have their own frame. One 3x3 matrix moves a point from one frame to the next.
You chain two of these matrices to put a laser scan into the world. The scan of this sheet then shows an odd property: some beams pass through a wall.

| Item | Value |
|---|---|
| Sheet | `sheet01.pdf`, pages 1 and 2, in the private copy `third_party/_web/freiburg_ss23/files/exercises/` |
| Lecture | `01-transformations.pdf` p2-7: rotation matrix, homogeneous matrix, chained matrices. `04-sensors.pdf` p5, p7, p9, p11: time of flight, sources of error, sonar timing, laser end points. |
| Official solution | `files/exercises/solutions/01/sheet01sol.pdf`, pages 1 to 5 (private) |
| Data | `files/exercises/download/laserscan.dat` (private, 361 ranges). The code reads it at run time. |
| Your file | [`exercise.py`](exercise.py): 12 functions to fill in |
| Our solution | [`solution.py`](solution.py). Code that is not a task: [`helpers.py`](helpers.py) (ray caster, synthetic rooms, plots). |
| Deeper lesson | None. PoRA has the same algebra on pose vectors: `pora_solutions/ch14/slam_utils.py:24-43` (`se2_compose`, `se2_inverse`, `se2_between`). A test compares the two. |
| Time | About 1.5 hours |
| After this sheet | You can move points between frames, invert a pose, chain a sensor mount and question a scan. |

A point travels through the frames in this order. Each arrow is one matrix product.

```mermaid
flowchart LR
    S["Range r and beam angle a"] -->|"r (cos a, sin a)"| L["Point in the laser frame"]
    L -->|"T_robot_laser = T(0.2, 0, pi)"| R["Point in the robot frame"]
    R -->|"T_world_robot = T(1.0, 0.5, pi/4)"| W["Point in the world frame"]
```

## Prerequisites

| Item | Value |
|---|---|
| Environment | pixi environment `pora` (NumPy, Matplotlib, pytest). Install pixi (https://pixi.sh). |
| Working directory | The repository root |
| Private course copy | Optional. Two tests and the figures of the real scan need `laserscan.dat`. Without the copy they skip. The synthetic tests still run. |
| Background | Sheet 00. Matrix product and matrix inverse. |

## Quickstart

```bash
pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 01
pixi run --frozen -e pora python mobile_robotics/sheet01_transforms/run.py --target exercise
```

The first command tests your `exercise.py`. With the private copy, it reports `OPEN` at the start: 13 open tests and 3 passed tests.
The passed tests check the helpers and the data file. They need no task. Without the copy, the 2 private tests skip.
The second command writes your figures with the suffix `_exercise` into `figures/`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.

### Ex 1: a landmark between two frames (sheet01.pdf p1)

A pose $(x, y, \theta)$ is also a machine that moves points. Its matrix $T$ takes a point from the robot frame into the global frame.
The inverse matrix takes the point back. Two poses give a relative pose: first go back from $x_1$ to the world, then forward to $x_2$.

$$
T(x,y,\theta)=\begin{bmatrix}\cos\theta & -\sin\theta & x\\ \sin\theta & \cos\theta & y\\ 0 & 0 & 1\end{bmatrix}=\begin{bmatrix}R & t\\ 0 & 1\end{bmatrix},
\qquad
T^{-1}=\begin{bmatrix}R^\top & -R^\top t\\ 0 & 1\end{bmatrix}
$$

The inverse is correct because $R R^\top = I$ for a rotation (01-transformations p2):
$T\,T^{-1}=\begin{bmatrix}RR^\top & -RR^\top t+t\\ 0 & 1\end{bmatrix}=I$.
With the landmark in homogeneous form $l=(l_x, l_y, 1)$, the four parts of the task are four products:

| Part | Question | Answer |
|---|---|---|
| (a) | Landmark in the global frame | ${}^{g}l = T_1\,{}^{x_1}l$ |
| (b) | Landmark back in the frame of $x_1$ | ${}^{x_1}l = T_1^{-1}\,{}^{g}l$ |
| (c) | Pose $x_2$ seen from $x_1$ | $T_{12} = T_1^{-1}\,T_2$ |
| (d) | Landmark in the frame of $x_2$ | ${}^{x_2}l = T_{12}^{-1}\,{}^{x_1}l = T_2^{-1}\,T_1\,{}^{x_1}l$ |

The sheet gives symbols only. We use our own example: $x_1=(2, 1, \pi/2)$, $x_2=(4, 2, \pi)$ and $l=(1, 0)$ in the frame of $x_1$.

**Analogy.** A friend says: "the shop is 1 m in front of me." You can put the shop on the map only if you know where your friend stands and faces.

**Do.** Fill in `se2`, `invert`, `to_global`, `to_local`, `relative` and `landmark_in_frame2`.
Trap: the order of a product. $T_1^{-1}T_2$ is the pose of $x_2$ seen from $x_1$. $T_2\,T_1^{-1}$ is a different matrix.
Write the inverse in closed form. A test blocks `np.linalg.inv`.

**Observe.** Our example from [`figures/results.json`](figures/results.json) (`ex1_example`). You can check each line by hand:

| Part | Result | Check by hand |
|---|---|---|
| (a) | ${}^{g}l=(2, 2)$ | $x_1$ faces $+y$. 1 m in front of $(2, 1)$ is $(2, 2)$. |
| (b) | ${}^{x_1}l=(1, 0)$ | The round trip gives the start value. |
| (c) | $T_{12}$ is the pose $(1, -2, \pi/2)$ | $x_2$ is 1 m in front of $x_1$ and 2 m to its right. Its heading differs by $\pi/2$. |
| (d) | ${}^{x_2}l=(2, 0)$ | $x_2$ faces $-x$. The landmark $(2, 2)$ is 2 m in front of $(4, 2)$. |

![Ex 1: the global frame, the frames x1 and x2, and the landmark](figures/sheet01_frames.png)

The tests also check the identities on 50 random pose pairs. They compare `relative` with `se2_between` of PoRA on 20 random pairs.

**Teach back.** Why is $T_{12}=T_1^{-1}T_2$ and not $T_2\,T_1^{-1}$? Answer with the words "go back" and "go forward".

**Gap check.** If the answer does not come, reread 01-transformations p5-7 (the chain $A\,B\,p$). Then redo part (c) on paper with the example numbers.

**Course pitfall.** The sheet calls the pose matrix $T$ and $T_1$ (sheet01.pdf p1). The official solution calls it $X$, $X_1$ and ${}^{g}T_{x_1}$ (solution 01 p1).
The title of the official solution reads "Exercise 2 solutions" (solution 01 p1). That is the number of this sheet in the 2016 course.

### Ex 2a and 2c: the scan in the laser frame and in the world frame (sheet01.pdf p1-2)

A laser gives ranges only. Each beam has a fixed angle, so each range becomes a point $r(\cos a, \sin a)$ in the laser frame (04-sensors p11).
The laser sits on the robot, and the robot sits in the world. Two matrices carry each point into the world:

$$
p_{\text{world}} = T_{\text{world,robot}}\;T_{\text{robot,laser}}\;p_{\text{laser}},
\qquad T_{\text{world,robot}}=T(1.0,\ 0.5,\ \tfrac{\pi}{4}),
\qquad T_{\text{robot,laser}}=T(0.2,\ 0,\ \pi)
$$

The mount angle $\pi$ turns the laser around: it looks backward.

**Analogy.** A rear-view camera on a car. Its left side is the right side of the car. It shows what lies behind the car.

**Do.** Fill in `beam_angles`, `scan_to_points`, `laser_in_world` and `points_to_world`.
Traps: a forgotten flip $\pi$, the wrong order of the two matrices, and angles in degrees.
`test_ex2_world_points_land_on_the_walls` scans a synthetic room from the true laser pose. Your world points must land on the walls within $10^{-9}$ m.
The same test shows that a forgotten flip misses the walls by more than 0.5 m.

**Observe.** From `results.json` (`ex2_real_scan`):

| Quantity | Value |
|---|---|
| Beams | 361, 0.5° apart, from -90° to +90° |
| Ranges | 0.51 m to 10.71 m |
| Laser centre in the world | (1.1414 m, 0.6414 m) |
| Laser heading in the world | $5\pi/4$, stored as $-3\pi/4 = -2.3562$ rad |
| End points in the world | x from -7.56 m to 7.04 m, y from -10.04 m to 1.46 m |

![Ex 2a and 2b: the scan in the laser frame, see-through beams in red](figures/sheet01_scan_laser.png)

![Ex 2c: robot, laser and end points in the world frame](figures/sheet01_scan_world.png)

The robot faces north-east (blue arrow). The laser faces south-west (orange arrow). So the scan lies behind the robot.
`isaac-sim/lime_lab/mapping.py:62` (`integrate_scan`) computes the same end points for a laser at the robot centre, with no mount.

**Teach back.** Compute by hand the world position of a point 1 m straight in front of the laser. (Answer: (0.4343, -0.0657).)

**Gap check.** If you got (1.8485, 1.3485), you forgot the flip. Reread 01-transformations p5-7 and 04-sensors p11.

**Course pitfall.** The hint of the sheet calls `np.linspace(..., endpoint='true')` with a string (sheet01.pdf p2, solution 01 p4).
NumPy treats each non-empty string as True. So `endpoint='false'` also ends at $+\pi/2$. `run.py` checks it: `pitfall_linspace_endpoint_string` is `true`.
Pass the bool `True`.

### Ex 2b: the odd property: the laser sees through walls

A solid wall stops each beam that reaches it. In this scan, neighbouring beams 0.5° apart often end 6 m to 8 m apart.
Some beams end behind the line that their neighbours hit. So that line is not solid: the laser sees through it.

Our rule `see_through` looks at one beam $i$ at a time. It finds the nearest shorter beams $j$ (left) and $k$ (right).
Shorter means: shorter by more than 1 m. The rule flags beam $i$ if the end points of $j$ and $k$ are less than 0.3 m apart.
Then beam $i$ passed a hole narrower than 0.3 m.

The angle of the beam to the line gives a clue. Take a fence of square posts with side $a$ and centre distance $s$.
A beam at the angle $\varphi$ to the fence line meets the shadow $a + a\cot\varphi$ of each post. The open fraction is

$$
f(\varphi)=\max\!\Big(0,\ 1-\frac{a}{s}-\frac{a}{s}\cot\varphi\Big),
\qquad f(\varphi)=0 \text{ for } \varphi<\arctan\frac{a}{s-a}.
$$

For $a = 5$ cm and $s = 15$ cm, the fence is opaque below 26.6°.

**Analogy.** A picket fence seen from the side looks like a solid wall. Seen from the front, you see the garden through the gaps.

**Do.** Fill in `see_through`. Trap: a doorway is also a gap. The `max_gap` rule keeps wide openings out: the 0.9 m doorway of `helpers.opaque_room` gives no flag.

**Observe.** The real scan, from `results.json` (`ex2_real_scan`). The lines are in the laser frame:

| Line in the laser frame | Beam angles | Beams that end on the line | What the other beams do |
|---|---|---|---|
| y ≈ 0.5 m | 3° to 22° | 39 of 39 | none |
| y ≈ 0.5 m | 22.5° to 90° | 43 of 136 | 93 pass the line and end farther away |
| y ≈ 7.0 m | 40.5° to 60.5° | 27 of 41 | 14 end at the near line y ≈ 0.5 m. None reaches y ≈ 8.7 m. |
| y ≈ 7.0 m | 61° to 88° | 22 of 55 | 22 pass the line and end at y ≈ 8.7 m |

The rule flags 75 beams, all from 22.5° to 88.5°. With `max_gap` from 0.3 m to 0.5 m the count stays at 75 (0.1 m: 60, 1.0 m: 79).
On synthetic scans, the opaque room gives 0 flags. The fence room gives 50 flags for 53 passing beams, and 0 false flags.

![Fraction of see-through beams by beam angle: real scan, synthetic fence, fence formula](figures/sheet01_see_through_by_angle.png)

![Synthetic room with a fence of posts at y = 1 m: the same pattern as the real scan](figures/sheet01_fence_scan.png)

Both lines of the real scan are opaque at grazing angles and partly open at steep angles. A fence or railing of posts explains this pattern.
`test_fence_is_opaque_at_grazing_angles` proves it for the synthetic fence: no beam passes below 26.6°, and the open fraction follows $f(\varphi)$ within 0.06.
The official solution also names glass. Our angle check does not test glass.

**Teach back.** A robot builds a map from this scan. What does the map show at the line y ≈ 7 m, and why is that dangerous?

**Gap check.** If the answer does not come, reread 04-sensors p7 (sources of error). Then explain why a fence looks solid at a grazing angle.

### Deck 04 (lecture extension): the time of one sonar scan

A sonar measures the time of flight of an echo: $d = v\,t/2$ (04-sensors p5).
To hear an echo from 10 m, one sonar waits $t = 2 \cdot 10 / 330 = 0.0606$ s. A ring of sonars fired one after the other needs that time for each sonar.

**Analogy.** A teacher asks 24 pupils one after the other. Each time, the teacher waits for the answer.

**Do.** Fill in `sonar_scan_time`. Trap: round only at the end.

**Observe.** From `results.json` (`deck04_sonar`): 24 sonars (15° each), 0.0606 s for each reading, 1.4545 s for one scan.
At 0.5 m/s the robot moves 0.73 m during one scan. So the slide calls a sequential scan too slow for control (04-sensors p9).

**Teach back.** Why does a parallel firing of the sonars increase the risk of crosstalk?

**Gap check.** If the answer does not come, reread 04-sensors p7 and p9.

**Course pitfall.** 04-sensors p9 rounds the time for one reading to 0.06 s, then gives 24 x 0.06 s = 1.45 s.
24 x 0.06 s is 1.44 s (`scan_time_with_rounded_reading_s`). The 1.45 s comes from the unrounded 0.0606 s.

## Our numbers against the official solution

| Item | Official solution | Ours | Source of ours |
|---|---|---|---|
| Ex 1 (a) to (d) | Four products: ${}^{g}T_{x_1}\,{}^{x_1}l$, its inverse, $({}^{g}T_{x_1})^{-1}\,{}^{g}T_{x_2}$, $({}^{g}T_{x_2})^{-1}\,{}^{g}T_{x_1}\,{}^{x_1}l$ (solution 01 p1-2) | The same products. Checked on our example, on 50 random pose pairs and against PoRA `se2_between`. | tests |
| Ex 2c laser pose | Not printed. The code multiplies robot matrix times mount matrix (solution 01 p5). | (1.1414 m, 0.6414 m, $-3\pi/4$) | `results.json` |
| Ex 2c world plot | Axes from about -8 to 7 (x) and -10 to 1.5 (y) (solution 01 p4) | x from -7.56 to 7.04, y from -10.04 to 1.46 | `results.json` |
| Ex 2b odd property | The laser sees through walls: a semi-transparent obstacle such as a grid, a fence or glass (solution 01 p3) | Agreed. 75 see-through beams from 22.5° to 88.5°. Opaque at grazing angles, as a fence of posts. | `results.json`, tests |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `se2(x, y, theta)` | Ex 1 | 3x3 homogeneous matrix of a pose |
| `invert(T)` | Ex 1b | $T^{-1}$ in closed form |
| `to_global(T1, l)` | Ex 1a | $T_1 l$; `l` of shape (2,) or (n, 2), same shape out |
| `to_local(T1, l_global)` | Ex 1b | $T_1^{-1} l$ |
| `relative(T1, T2)` | Ex 1c | $T_{12}=T_1^{-1}T_2$ |
| `landmark_in_frame2(T1, T2, l)` | Ex 1d | landmark in the frame of $x_2$ |
| `beam_angles(n, fov=pi)` | Ex 2a | n angles from $-\text{fov}/2$ to $+\text{fov}/2$ |
| `scan_to_points(ranges, angles)` | Ex 2a | end points (n, 2) in the laser frame |
| `laser_in_world(robot_pose, mount)` | Ex 2c | $T_{\text{world,laser}}$ |
| `points_to_world(points_laser, robot_pose, mount)` | Ex 2c | end points (n, 2) in the world frame |
| `see_through(ranges, angles, jump=1.0, max_gap=0.3)` | Ex 2b | bool mask of the see-through beams |
| `sonar_scan_time(opening_deg=15, max_range=10, speed=330)` | Deck 04 | (sensors, time per reading, time per scan) |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 01` | Tests `exercise.py`. |
| `pixi run --frozen -e pora python mobile_robotics/check.py show 01 see_through` | Prints our solution of `see_through`. |
| `pixi run --frozen -e pora python mobile_robotics/sheet01_transforms/run.py` | Writes the figures and `results.json` of our solution. |

## Verification

| Check | Command | Result on 2026-11-29 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python mobile_robotics/check.py run --solution --sheet 01` | `DONE`: 16 passed |
| The scaffold | `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 01` | `OPEN`: 3 passed, 13 open, 0 failed |
| Figures | `pixi run --frozen -e pora python mobile_robotics/sheet01_transforms/run.py` | 5 PNG files and `results.json` |
| Without the private copy | The same commands in a copy of the repository without `third_party/` | Solution: `DONE`, 14 passed, 2 skipped. Scaffold: `OPEN`, 2 passed, 12 open, 2 skipped. `run.py`: 3 PNG files. |
