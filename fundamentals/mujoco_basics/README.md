# Lesson: MuJoCo Basics (`fundamentals/mujoco_basics/`)

Source: the official MuJoCo Python tutorial, `google-deepmind/mujoco`, file `python/tutorial.ipynb`.
Commit `4fd026999f64dc280c3e9de96d48d3a4527e211b` (2026-10-22), Apache-2.0. See section 13.
"Cell N" in this lesson means cell N of the pinned copy [`tutorial.ipynb`](tutorial.ipynb), counted from 0.
"Ours" marks a statement, a number or a check that the notebook does not make.
"Measured" numbers come from Slurm job 26012851 (A100 node, MuJoCo 4.0.1) or from the tests, on 2026-11-28.

---

## 1. Overview

### 1.1 One-page summary

| Question | Answer |
|---|---|
| What is it? | The MuJoCo tutorial as a lesson, with tests and measured numbers. It runs in Jupyter or headless on a GPU node. |
| What do you learn? | The parts of a MuJoCo simulation: model, data, step, contact, actuator, sensor, camera. |
| What do you need first? | Python, NumPy arrays, and Newton's law $`F = m a`$. |
| How long does it take? | One hour to run and read. One afternoon for the three SO-101 exercises. |
| How do you know it is right? | All 49 code cells run in Slurm job 26033767, in the runner and in a Jupyter kernel. 48 tests check the statements. |
| Where is the robot? | Section 10 maps each idea to the SO-101 code of this repository. Section 11 has exercises. |

**The one idea of the tutorial.** MuJoCo keeps two objects.
The model holds what never changes. The data holds the state and everything computed from it.
Functions read the model and write the data. Nothing updates by itself.

<p align="center">
  <img src="assets/flow_fun-mujoco-model-data.png" alt="The MJCF text (XML, cell 4) goes through the compiler, MjModel.from_xml_string, into MjModel: the constants such as ngeom, opt.timestep and geom_rgba. MjData(model) makes MjData: the state (time, qpos, qvel, ctrl) and the derived values (geom_xpos, contact, sensordata). mj_kinematics or mj_forward fills the derived values and keeps the time; mj_step gives the next state at time + timestep. Renderer.update_scene(data) turns either MjData into the mjvScene of visual geoms, and Renderer.render() gives the pixels: RGB, depth or segmentation." width="920">
</p>

*Read from left to right. mj_forward fills the derived values at the same time; mj_step, the arrow down, moves the time ahead. Renderer.update_scene takes either MjData to the scene.*

Sources: cells 5, 6, 21, 25, 29, 35 and 30.

### 1.2 Quick reference

Run each command from the repository root.
The column "Test" names a function in [`tests/test_mujoco_basics.py`](tests/test_mujoco_basics.py).

| Stage | Idea | Cells | Test | Our code |
|---|---|---|---|---|
| 1. MJCF and MjModel | A text file describes the world. The compiler turns it into constants. | 3-8 | `test_mjcf_defaults_fill_the_missing_position_and_type` | `so101.py:44` |
| 2. Named access | Ask for a part by its name, not by its index. | 9-20 | `test_named_access_is_a_shortcut_for_mj_name2id` | `so101.py:55` |
| 3. MjData | The state, plus values that you must compute. | 21-26 | `test_derived_positions_stay_zero_until_mj_kinematics` | `so101.py:88-91` |
| 4. Rendering | A camera turns the data into pixels. | 27-34 | runner only | none |
| 5. Simulation, DoFs | `mj_step` moves time. Joints give the freedom to move. | 35-46 | `test_flipping_the_sign_of_gravity_reverses_the_fall` | `so100_rl_env.py:93-96` |
| 6. Free joint | A free body has 7 position numbers and 6 velocity numbers. | 47-54 | `test_the_tippe_top_turns_upside_down` | `scene_box.xml:21` (the box) |
| 7. Chaos, timestep | Tiny errors grow. A smaller timestep is more accurate. | 55-65 | `test_a_smaller_timestep_keeps_the_energy_closer_to_constant` | `so101.xml:2` |
| 8. Contacts | The floor pushes back. The push carries the weight. | 66-71 | `test_a_resting_box_has_4_contacts_and_carries_its_weight` | none |
| 9. Friction | A steep slope and low friction let a box slide. | 72-73 | `test_below_the_friction_cone_the_box_slides_with_the_coulomb_acceleration` | none |
| 10. Actuators, sensors | Motors push joints. Sensors report numbers. | 74-80 | `test_a_motor_force_is_gear_times_ctrl` | `so_arm100_torque.xml:163-167` |
| 11. Advanced rendering | Depth, object ids, camera matrix, extra drawings, moving cameras. | 81-96 | `test_the_camera_matrix_maps_the_look_at_point_to_the_image_center` | `so101.py:102-128` |

| Task | Command |
|---|---|
| Open the notebook in Jupyter | `pixi run --frozen -e pora jupyter lab fundamentals/mujoco_basics/tutorial.ipynb` |
| Run all 49 code cells on a GPU node | `sbatch slurms/mujoco_tutorial.sh` |
| Run the 48 tests (CPU, 13 s) | `pixi run --frozen -e pora python -m pytest -q fundamentals/mujoco_basics/tests` |
| Read the results of a run | `less $IMV_DATA/mujoco_tutorial/slurm<job>_egl/gallery.md` |

---

## 2. Terms

| Term | Meaning |
|---|---|
| MJCF | The XML language of MuJoCo models (cell 5). |
| model | The `MjModel` object: all quantities that do not change in time (cell 6). |
| data | The `MjData` object: the state and all quantities computed from it (cell 21). |
| state | Time, generalized positions `qpos` and generalized velocities `qvel` (cell 21). |
| derived quantity | A value in the data that a function computes from the state, for example `geom_xpos` (cell 25). |
| body | A part that moves and has inertia (cell 37). |
| geom | A shape on a body: it collides and it is visible (cell 4). |
| joint | A permission for a body to move relative to its parent (cell 37). |
| degree of freedom (DoF) | One independent way to move. The model has `nv` of them (cell 45). |
| free joint | A joint with all 6 DoFs: 3 translations, 3 rotations (cell 47). |
| keyframe | A saved state in the model (cell 49). |
| timestep | The time between two states: `model.opt.timestep` (cell 39). |
| integrator | The rule that turns accelerations into the next state: Euler, RK4 or implicitfast (cell 49). |
| contact | A point where two geoms touch, with a frame and a force (cell 71). |
| actuator | A motor that turns the control `ctrl` into a force (cell 77). |
| sensor | A device in the model that writes into `sensordata` (cell 77). |
| scene | The `mjvScene`: the list of visual geoms that the renderer draws (cell 29). |
| renderer | The `mujoco.Renderer` object: it makes pixels from a scene (cell 27). |
| runner | Our script [`run_tutorial.py`](run_tutorial.py). It runs all code cells without a browser. |
| run directory | The output directory of one runner run, below `$IMV_DATA/mujoco_tutorial/`. |

| Symbol | Meaning |
|---|---|
| `nq`, `nv`, `nu` | Number of position numbers, of DoFs, of actuators. |
| `qpos`, `qvel`, `qacc` | Generalized positions, velocities, accelerations. |
| `ctrl` | Control input of each actuator. |
| $`g`$ | Gravity, 9.81 m/s². |
| $`\mu`$ | Friction coefficient. |
| $`\theta`$ | Slope angle of the floor in cell 73: $`\tan\theta = 0.3`$, $`\theta = 16.7^\circ`$. |

| Abbreviation | Full form |
|---|---|
| MuJoCo | Multi-Joint dynamics with Contact |
| MJCF | MuJoCo XML format |
| DoF | Degree of freedom |
| RK4 | Runge-Kutta method of order 4 |
| EGL | The OpenGL interface without a window. It uses the NVIDIA GPU. |
| OSMesa | Off-screen Mesa: OpenGL in software, on the CPU |
| SO-101 | The 6-joint arm of this repository (`third_party/mujoco_menagerie/robotstudio_so101`) |

---

## 3. Core Architecture

### 3.1 What `mj_forward` and `mj_step` do

`mj_forward` computes everything for the current instant. `mj_step` also moves time ahead.

<p align="center">
  <img src="assets/flow_fun-mujoco-forward-step.png" alt="From the state (qpos, qvel, ctrl), MuJoCo computes the positions of the bodies and geoms (mj_kinematics, cell 26), the contacts (data.contact, cell 71), the forces of the actuators, damping, gravity and contacts (cells 71, 77), the accelerations qacc (cell 71), and the sensors and energy (cells 61, 77). mj_forward ends here with all values for this instant (cell 29). mj_step continues (cell 35) with the integrator, Euler, RK4 or implicitfast (cell 49), to the next state at time + timestep." width="920">
</p>

*Read the top row from left to right, then down: mj_forward stops at the tile on the left, mj_step goes on to the right through the integrator.*

The order of the boxes is ours. It follows the MuJoCo documentation, chapter "Computation".
The notebook states only the two ends: `mj_forward` up to the accelerations, `mj_step` one step further.

### 3.2 How the runner runs the notebook

<p align="center">
  <img src="assets/flow_fun-mujoco-runner.png" alt="tutorial.ipynb has 97 cells, 49 of them code cells. The runner transforms each code cell (the upstream file only: it drops the ! and % lines) and runs it with exec in one namespace, like one Jupyter kernel. A patched mediapy.show_* writes PNG and MP4 files, and Matplotlib figures are saved with savefig at the end of the cell; both go to the run directory media/. report.json holds the status, the time and the error of each cell, and gives gallery.md." width="870">
</p>

*Read from left to right: each code cell is transformed and run; its pictures go to the run directory, and its status goes to the report and the gallery.*

Our copy of the notebook installs nothing. Two of its cells differ from the upstream notebook:

| Change in our copy | Cell | Reason |
|---|---|---|
| A setup without `pip`, `apt`, Colab or root rights | 2 | The pixi environment `pora` has every package. The cell selects EGL on a GPU node without a display. |
| One download of `humanoid.xml` with a SHA-256 check, into a cache | 92 | The upstream cell clones the whole MuJoCo repository for one file. See section 12.3. |

The runner then changes only the display, never the computation:

| Change of the runner | Cell | Reason |
|---|---|---|
| Replace `mediapy.show_image(s)` and `show_video(s)` | all | No browser. The runner writes PNG and MP4 files. Each video also gets a strip of 4 frames. |
| Seed the global NumPy generator with 0 | 34, 61, 69, 71, 92 | Upstream draws without a seed. A seed makes two runs equal. |
| Give cell 92 the pinned `humanoid.xml` through `MUJOCO_TUTORIAL_HUMANOID` | 92 | The job then needs no internet. |
| Upstream file only (`--notebook`): drop `!` and `%` lines and the Colab import | 2, 92 | The upstream notebook targets Colab. |

A dropped line becomes `pass`. Thus a traceback shows the line number of the original cell.
[`run_notebook_jupyter.py`](run_notebook_jupyter.py) runs the notebook itself in a real Jupyter kernel, as a check that it works without the runner.

---

## 4. Prerequisites

| Need | Value |
|---|---|
| Environment | The pixi environment `pora` of [`pixi.toml`](../../pixi.toml): MuJoCo 4.0.1, mediapy 1.2.7, Matplotlib, Jupyter, nbclient, pytest. |
| ffmpeg | `.pixi/envs/media/bin/ffmpeg`, version 9.0.2, with libx264. |
| Rendering | A GPU node with EGL (A100, L40S, H100, H200). Or a CPU node with OSMesa, see section 12.2. |
| Internet | Only once, on a login node, for `humanoid.xml` (11 kB). |
| Lesson after this one | [`fundamentals/gpu_physics/`](../gpu_physics/) and [`fundamentals/tsdf_mapping/`](../tsdf_mapping/README.md) use the same API on the SO-101. |

Install pixi (<https://pixi.sh>). Then install the environment once, from the repository root:

```bash
pixi install -e pora --frozen
```

---

## 5. Quickstart

1. Go to the repository root. To work through the notebook yourself, open it in Jupyter.
   On a cluster node, use an SSH tunnel to the Jupyter port.

   ```bash
   pixi run --frozen -e pora jupyter lab fundamentals/mujoco_basics/tutorial.ipynb
   ```

2. Fill the download cache once. Use a login node: compute nodes may have no internet.

   ```bash
   pixi run --frozen -e pora python fundamentals/mujoco_basics/run_tutorial.py --prefetch
   ```

3. Submit the notebook run. The job also runs the tests.

   ```bash
   sbatch slurms/mujoco_tutorial.sh
   ```

4. Read the summary at the end of the job log (folder `$IMV_LOGS`, default `logs/`). Replace `26033767` with your job number.

   ```bash
   grep -E "code cells ok|jupyter|passed|done" logs/mujoco_tutorial_26033767.out
   ```

5. Open the gallery of the run. It shows each cell with its output, images and video strips.

   ```bash
   less "$IMV_DATA/mujoco_tutorial/slurm26033767_egl/gallery.md"
   ```

6. Run the tests on the login node. They need no GPU.

   ```bash
   pixi run --frozen -e pora python -m pytest -q fundamentals/mujoco_basics/tests
   ```

Each stage below uses one loop: explanation, analogy, do, observe, teach back, gap check.
"Do" gives the tests of that stage. The cells of the stage run in step 3.

---

## 6. Stages 1 to 3: model, names, data

### Stage 1: MJCF and MjModel (cells 3-8)

You write the world as XML text. `MjModel.from_xml_string` compiles it into a binary model (cell 5).
The model holds only what never changes: number of geoms, colors, sizes, the timestep (cell 6).

**Analogy.** MJCF is the building plan. The model is the printed plan on the site office wall.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/mujoco_basics/tests -k mjcf_defaults
```

**Observe.** Cell 7 prints `2` geoms. Cell 8 prints the colors `[[1, 0, 0, 1], [0, 1, 0, 1]]`.

**Teach back.** The `red_box` has no `pos`. The `green_sphere` has no `type`. Why does the model load?
Answer: MJCF attributes have defaults: position `0 0 0`, geom type `sphere` (cell 5).

**Gap check.** All model values are writable (cell 33). Cell 34 writes a color, which is safe.
Most other writes can make an invalid model. Ours: [`so101.py:45-50`](../gpu_physics/so101.py) edits a model with `MjSpec` and compiles it again.

### Stage 2: Named access (cells 9-20)

Each element has an index. `model.geom('green_sphere')` finds the index by name for you (cell 15).

**Analogy.** A phone book: you look up the name, the book gives the number.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/mujoco_basics/tests -k "named_access or wrong_name"
```

**Observe.** Cell 10 prints `Invalid name ''. Valid names: ['green_sphere', 'red_box']`.
Cell 18 prints id `1` for `green_sphere` and the name `world` for body 0.

**Teach back.** What is `model.body(0)` in every model? Answer: the world. You cannot rename it (cell 19).

**Gap check.** Named access exists on the model and on the data: `data.geom('green_sphere').xpos` (cell 26).

### Stage 3: MjData and derived quantities (cells 21-26)

The data holds the state: `time`, `qpos`, `qvel` (cell 21).
It also holds values computed from the state, for example the world position of each geom (cell 23).
MuJoCo computes these values only when you call a function (cell 25).

**Analogy.** A spreadsheet with manual recalculation. You change a cell. The totals change only after you press "calculate".

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/mujoco_basics/tests -k "derived_positions or mj_forward_computes"
```

**Observe.** Cell 24 prints two rows of zeros. After `mj_kinematics`, cell 26 prints `[0.2 0.2 0.2]` for the sphere.

**Teach back.** Why does a new `MjData` show the sphere at the origin? Answer: `geom_xpos` is a derived quantity. No function filled it yet.

**Gap check.** Ours: `mj_resetData` sets the derived values back to zero (`test_mj_resetdata_sets_the_derived_positions_back_to_zero`).
Cells 59, 69, 73 and 77 render their first frame directly after `mj_resetData`.
Measured: frame 0 of each of these four videos has mean brightness 0.0. Frame 1 has 4.8 to 31.4.

---

## 7. Stages 4 to 6: render, step, free joint

### Stage 4: Rendering (cells 27-34)

A `Renderer` copies the data into a scene, then draws the scene into pixels (cells 27-30).

**Analogy.** A photographer. `update_scene` arranges the set. `render` presses the shutter.

**Do.** The tests do not render. Run step 3 of section 5, then open the images of cells 28 to 34.

```bash
ls "$IMV_DATA"/mujoco_tutorial/slurm26033767_egl/media/cell0{28,30,32,34}_image1.png
```

**Observe.**

| Cell | What it does | Measured mean brightness (0-255) |
|---|---|---|
| 28 | Renders without `mj_forward` and without `update_scene` | 0.0: the image is one black value |
| 30 | Calls `mj_forward` and `update_scene` first | 9.7 |
| 32 | Adds a light | 16.5 |
| 34 | Writes a random color into the model | 29.5 |

![Cell 32: the first lit render](figures/cell032_first_render.png)

**Teach back.** Why is the image of cell 28 black? Answer: the data has no positions yet, and the scene is empty (cell 29).

**Gap check.** `update_scene` copies the data at that instant. A render after `mj_step` needs a new `update_scene`.

### Stage 5: Simulation and degrees of freedom (cells 35-46)

`mj_step` moves the state forward by one timestep (cell 35).
A body moves only if a joint gives it a DoF (cell 37). MuJoCo adds DoFs, it does not remove them (cell 44).

**Analogy.** A door with one hinge: one number, the angle, describes it fully.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/mujoco_basics/tests -k "no_degree or default_timestep or one_degree or gravity"
```

**Observe.**

| Number | Value | Source |
|---|---|---|
| Default timestep | 0.002 s | cell 40 |
| Default gravity | (0, 0, -9.81) m/s² | cell 42 |
| DoFs with one hinge | 1 | cell 45 |
| Frames of each 3.8 s video | 229 at 60 fps | cells 36, 38, 42, measured |
| `qacc` at rest, normal gravity and gravity (0, 0, 10) | -17.59 and +17.94 rad/s². Ratio exactly -10/9.81. | ours, test |
| Center of mass after 0.2 s | falls by 0.12 m, or rises by 0.10 m | ours, test |

**Teach back.** Cell 36 renders a video, but nothing moves. Why? Answer: the model has no joint, thus `nv = 0` (cell 37).

**Gap check.** Cell 45 prints `qpos [1.392]` and `qvel [-3.79]`, not zeros.
Ours: these are the last state of the gravity video of cell 42. One namespace keeps the state across cells.

### Stage 6: Free joint, the tippe top (cells 47-54)

A free joint gives a body all 6 DoFs (cell 47).
The orientation needs 4 numbers, a unit quaternion. The angular velocity needs 3 (cell 51).

**Analogy.** A spinning egg on a table. Nothing holds it. Physics alone decides its path.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/mujoco_basics/tests -k "free_joint or quaternion or tippe"
```

**Observe.** Cell 50 prints 7 positions `[0 0 0.02 1 0 0 0]` and 6 velocities.
The keyframe starts the spin at 200 rad/s (cell 48). The top flips onto its stem:

![Cell 52: tippe top, frames 0, 140, 280, 420](figures/cell052_tippe_top_strip.png)

![Cell 54: angular velocity and stem height](figures/cell054_tippe_top_plot.png)

| Measured (RK4, timestep 2 ms) | Value |
|---|---|
| Body z axis first points down | at 3.71 s |
| Stem height | 0.040 m at the start, 0.008 m after the flip |
| Spin `qvel[5]`, about the body z axis | +200 rad/s at the start, -52 rad/s at 7 s |

**Teach back.** Why 7 position numbers but 6 velocity numbers? Answer: 3 for the position plus 4 for the quaternion. Velocities need 3 plus 3 (cell 51).

**Gap check.** Ours: the last frame of the strip is empty. The top drifts 8 cm by 7 s and leaves the fixed close-up camera.
Ours: with the default Euler integrator the body z axis reaches -0.82. The top does not stay inverted: -0.20 at 7 s.

---

## 8. Stage 7: the chaotic pendulum (cells 55-65)

Two runs with nearly the same start end far apart: chaos (cell 60).
The energy should stay constant, but it drifts because time is discrete (cell 62). A large timestep explodes (cell 64).

**Analogy.** A ruler that you balance on a fingertip. A tiny difference at the start decides the side of the fall.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/mujoco_basics/tests -k "same_start or perturbation or smaller_timestep or large_timestep"
```

**Observe: timing (cell 59).** Measured on the A100 node of job 26012851, images 320 x 240:

| Work | Time | Rate |
|---|---|---|
| One `mj_step` | 2.67 µs | 374,522 Hz |
| One render | 414 µs | 2,413 Hz |

Rendering one frame costs as much as 155 physics steps. Job 26009078 measured 4.6 µs and 621 µs.
OSMesa on a CPU node (job 26012852, EPYC 9554): 2.47 µs per step, 9,830 µs per render.

**Observe: chaos (cell 61).** Eight runs differ by `1e-7 * randn` in the start velocity.

![Cell 61: root angle and total energy of 8 runs](figures/cell061_chaos.png)

| Measured root angle difference (3 seeds, test) | Value |
|---|---|
| At 1 s | 4e-8 to 2e-7 rad |
| At 5 s | 4.6e-4 to 2.7e-3 rad |
| Largest within 10 s | 0.98 to 2.55 rad |

**Observe: timestep and accuracy (cell 63).** Range of the total energy over 10 s, start velocity 9 rad/s:

| Timestep | 10 ms | 3.2 ms | 1 ms | 0.32 ms | 0.1 ms |
|---|---:|---:|---:|---:|---:|
| Energy range (J) | 1.174 | 0.368 | 0.183 | 0.0217 | 0.0185 |

![Cell 63: energy for five timesteps](figures/cell063_energy_vs_timestep.png)

**Observe: divergence (cell 65).** Start velocity 11 rad/s. Each run stops with the warning `mjWARN_BADQACC`:

| Timestep (ms) | 10 | 12 | 15 | 18 | 22 | 26 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stop at step | 385 | 322 | 166 | 105 | 84 | 61 | 45 |
| Stop at time (s) | 3.85 | 3.90 | 2.44 | 1.87 | 1.81 | 1.59 | 1.42 |

![Cell 65: energy until the divergence](figures/cell065_divergence.png)

**Teach back.** MuJoCo is deterministic. Where does the spread of cell 61 come from?
Answer: from the perturbation only. Two runs with the same start are equal to the last bit (`test_the_same_start_gives_the_same_trajectory`).

**Gap check.** Ours: even 10 ms diverges at 11 rad/s. At 9 rad/s, the 10 ms run of cell 63 reaches 10 s without a warning.
The safe timestep depends on the speed of the motion, not only on the model.

---

## 9. Stages 8 to 11: contacts, friction, actuators, rendering

### Stage 8: Contacts and contact forces (cells 66-71)

When two geoms touch, MuJoCo makes a contact. The contact gets a force that stops the overlap.
At rest, the contact forces carry the weight of the body.

**Analogy.** A book on a table. The table pushes up exactly as hard as the book weighs.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/mujoco_basics/tests -k "contacts or qfrc_constraint or free_fall"
```

**Observe.** Cell 71 starts the box with a random spin (seed 0) and plots 1 s:

![Cell 71: contact force, contacts, acceleration, velocity, penetration](figures/cell071_contact_forces.png)

| Measured | Value | Source |
|---|---|---|
| First contact | 0.288 s. Free fall formula $`\sqrt{2 \cdot 0.4 / g}`$: 0.2856 s. | ours, test |
| Peak normal force at the first impact | about 10,400 N | cell 71 figure |
| Deepest penetration at the first impact | about 4.5 mm | cell 71 figure |
| At rest after 3 s: contacts | 4 | ours, test |
| At rest: sum of normal forces | 87.356 N = $`m g`$, mass 8.905 kg | ours, test |
| At rest: penetration | below 1 µm (stiff floor, `solref=".001 1"`) | ours, test |

**Teach back.** Cell 71 asks why `data.qfrc_constraint[0:3]` also gives the force. Do you see why?
Answer: the first 3 DoFs of a free joint are world translations. Their constraint force is the sum of all contact forces in world axes.
`test_qfrc_constraint_of_the_free_joint_is_the_total_contact_force` checks this at over 100 steps of rolling.

**Gap check.** `mj_contactForce` gives the force in the contact frame: normal first, then two tangents.
Cell 71 adds the 3 numbers of all contacts. This sum is a world force only on a flat floor.

### Stage 9: Friction (cell 72-73)

Friction stops sliding up to a limit: tangent force at most $`\mu`$ times the normal force.
On a slope, a box slides when $`\mu \lt\tan\theta`$.
Then gravity speeds the box up along the floor, and friction brakes it.

```math
\textcolor{#3078db}{a} = g\,\big(\textcolor{#7d6cc4}{\sin\theta} - \textcolor{#c05192}{\mu}\,\textcolor{#7d6cc4}{\cos\theta}\big)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{a} &\quad \textcolor{#3078db}{\textbf{acceleration}\text{: speed gain of the box along the slope}}
\\ \textcolor{#7d6cc4}{\sin\theta} &\quad \textcolor{#7d6cc4}{\textbf{slope share}\text{: part of gravity along the floor}}
\\ \textcolor{#c05192}{\mu} &\quad \textcolor{#c05192}{\textbf{friction coefficient}\text{: brake per unit of normal force}}
\\ \textcolor{#7d6cc4}{\cos\theta} &\quad \textcolor{#7d6cc4}{\textbf{normal share}\text{: part of gravity into the floor}}
\end{aligned}
```

**Analogy.** A coin on a book that you tilt. Above some angle it slides.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/mujoco_basics/tests -k "friction"
```

**Observe.** The floor of cell 73 has $`\tan\theta = 0.3`$. The two boxes have friction 1 and 0.33.

![Cell 73: friction, frames 0, 19, 39, 59](figures/cell073_friction_strip.png)

| Measured (ours) | Value |
|---|---|
| Box friction 0.1, acceleration 1 s to 2 s | 1.874 m/s². Coulomb $`g(\sin\theta - \mu\cos\theta)`$: 1.879 m/s². |
| Box friction 0.2 | 0.932 m/s². Coulomb: 0.940 m/s². |
| Box friction 0.25 | 0.467 m/s². Coulomb: 0.470 m/s². |
| Box friction 0.33 | slides from the landing, stops near 2 s. 3.0 mm from 2 s to 3 s. |
| Box friction 1 | 1.5 mm from 2 s to 3 s: the soft contact creeps. |

**Teach back.** The floor has friction 0.1. Why does a box with friction 0.05 slide exactly like a box with 0.1?
Answer: a contact uses the larger friction of its two geoms (`test_a_contact_uses_the_larger_friction_of_its_two_geoms`).

**Gap check.** The notebook gives no numbers for friction. Ours: below the cone, MuJoCo matches Coulomb to 0.8 %.
Ours: the first frame of the video is black (stage 3 gap check).

### Stage 10: Tendons, actuators and sensors (cells 74-80)

An actuator turns `ctrl` into a joint force. A motor gives force = gear × ctrl (cell 75, 77).
A tendon is a wire between sites. A sensor writes numbers into `sensordata` (cell 77).

**Analogy.** A bat on a motor hits a piñata on a rope. A phone in the piñata records the shocks.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/mujoco_basics/tests -k "motor or damping or tendon or accelerometer"
```

**Observe.**

![Cell 79: accelerometer of the piñata](figures/cell079_accelerometer.png)

| Measured | Value | Source |
|---|---|---|
| Motor force with `ctrl = 20`, `gear = 1` | 20 N m | cell 77, test |
| Damping force | exactly `-damping * qvel` | ours, test |
| Wire length at the start, range limit | 0.424 m, 0.35 m | ours, test |
| Longest wire from 1 s to 3 s | 0.354 m | ours, test |
| Accelerometer in free fall, at rest | 0, then (0, 0, +9.81) m/s² | ours, test |

**Teach back.** Why does an accelerometer at rest read +9.81 upward? Answer: it measures acceleration minus gravity.
In free fall the two cancel. The piñata falls freely from 0.05 s to 0.28 s: the reading stays below 1.2 m/s².

**Gap check.** Cell 80 says the bat hits are visible in the plot. They are, but the largest spike is not a hit.

| Time | Peak | Cause (ours, test) |
|---|---:|---|
| 0.290 s | 200.9 m/s² | The wire goes taut. The tendon limit is active. The bat does not touch the box. |
| 0.596 s | 62.2 m/s² | First bat hit. |
| 1.512 s | 79.4 m/s² | Second bat hit. |

### Stage 11: Advanced rendering (cells 81-96)

The renderer can give depth in meters and object ids, not only colors (cells 84, 85).
A camera matrix maps a 3D point to a pixel (cells 86-88). You can add your own shapes to the scene (cells 89-92).
A moving camera follows the action (cells 93-96).

**Analogy.** Depth is a tape measure for each pixel. Segmentation is a name tag for each pixel.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/mujoco_basics/tests -k "camera_matrix or visual_capsule or get_geom_speed or addgeoms"
```

These tests use the notebook's own functions (cells 87 and 90) on a CPU stand-in of the renderer.
The stand-in calls `mjv_defaultFreeCamera` and `mjv_updateScene`, like `Renderer.update_scene`.

**Observe.**

| Depth (cell 84) | Segmentation (cell 85) | Camera matrix (cell 88) |
|---|---|---|
| ![depth](figures/cell084_depth.png) | ![segmentation](figures/cell085_segmentation.png) | ![camera matrix](figures/cell088_camera_matrix.png) |

![Cell 92: the humanoid and its ghost, frames 0, 60, 120, 180](figures/cell092_ghost_humanoid_strip.png)

| Measured | Value | Source |
|---|---|---|
| Gray levels in the segmentation image | 3: background, box, sphere | cell 85 |
| Look-at point of the free camera | lands on pixel (159.5, 119.5), the image center | ours, test |
| One visual capsule | the scene gains 1 geom, the model keeps 2 | cell 90, test |
| `mjv_addGeoms` with `mjCAT_DYNAMIC` | adds the 2 moving geoms, not the floor | cell 92, test |
| Humanoid video | 181 frames, 640 x 480, played at 30 fps: half real time | cell 92 |
| Dominos videos | 151 and 721 frames, 1440 x 1024 | cells 95, 96 |

**Teach back.** In cell 88 one white cross sits on the green sphere. Which box corner is it?
Answer: the corner at (0.2, 0.2, 0.2). The sphere has its center there (cell 82).

**Gap check.** Ours: `get_geom_speed` of cell 90 takes the norm of 6 numbers. Three are angular (rad/s), three are linear (m/s).
Measured at 0.4 s: 9.36 from the function, 5.33 m/s linear speed. The trace colors use the mixed value.

---

## 10. This repository's MuJoCo code

| Tutorial idea | Cell | Our code | What our code does |
|---|---|---|---|
| Load MJCF | 4 | [`so101.py:44`](../gpu_physics/so101.py), `so100_rl_env.py:25-26`, `so100_tracking_env.py:16-17` | `MjModel.from_xml_path` with a file, not a string. |
| Edit a model safely | 33 | [`so101.py:45-50`](../gpu_physics/so101.py) | Ours: `MjSpec.from_file`, `add_camera`, `compile`. Not in the notebook. |
| MJCF in a Python string | 4 | [`scenes.py:17-31`](../tsdf_mapping/scenes.py) | The ball scene for the mapping lab. |
| Named access, keyframe | 12-18, 48 | [`so101.py:55`](../gpu_physics/so101.py), `so100_rl_env.py:74,98` | `model.key("pickup")`, `data.body("Base").xpos`, `data.site("ee_site").xpos`. |
| Set `qpos`, then `mj_forward` | 25, 29 | [`so101.py:88-91`](../gpu_physics/so101.py), `so100_rl_env.py:71-72` | Without the call, `cam_xpos` and `site_xpos` stay zero. |
| Timestep, integrator | 39, 49 | `third_party/mujoco_menagerie/robotstudio_so101/so101.xml:2` | SO-101: 5 ms, `implicitfast`. Course SO-100: 2 ms (`so100_pos_ctrl.xml:2`). |
| Kinematic tree | 39 | [`scenes.py:62-73`](../tsdf_mapping/scenes.py) | Walks `body_parentid` to find all bodies of the arm. |
| Quaternions | 51 | [`so101.py:33,98`](../gpu_physics/so101.py) | `mju_mat2Quat` and `mju_quat2Mat` for camera poses. |
| Motor actuator | 75-77 | `robot_control_mdps/so101_gym/assets/trs_so_arm100/so_arm100_torque.xml:163-167` | `<motor gear="50">`: force = 50 × ctrl. |
| Position actuator | ours | `so101.xml:38`, [`so101.py:59-64`](../gpu_physics/so101.py) | A servo: force = kp (ctrl - q) - kv qvel. The targets stay inside `ctrlrange`. See exercise 2. |
| Depth image | 84 | [`so101.py:102-128`](../gpu_physics/so101.py) | Ours: `mj_multiRay` on the CPU. No GPU, no OpenGL. |
| Segmentation | 85 | [`so101.py:125-126`](../gpu_physics/so101.py), [`scenes.py:90-92`](../tsdf_mapping/scenes.py) | The ray gives the geom id. The mapping lab hides the arm with it. |
| Camera matrix | 87 | [`so101.py:70-79`](../gpu_physics/so101.py) | `pinhole` from `cam_fovy`: the same focal length formula as cell 87. |
| Camera pose | 87 | [`so101.py:82-91`](../gpu_physics/so101.py) | Reads `cam_xmat` and `cam_xpos`. The view direction is -z. |

### 10.1 From measurements to a scene file

A room scan ends in a few numbers: the place, the size and the height of the table.
[`measured_scene.py`](measured_scene.py) turns them into a scene with a floor, a table and one tin.
Run it from the repository root. It needs no GPU.

```bash
pixi run --frozen -e gpusim python fundamentals/mujoco_basics/measured_scene.py
```

Each line of the scene file answers one question of the simulator.

| Line | Question | Why this value |
|---|---|---|
| `<geom name="floor" type="plane">` | What stops a falling object? | A plane has no edge in physics. The size only sets how much of it you see. |
| `size="{half[0]} {half[1]} .02"` | How large is the table top? | A box takes half sizes. This one is 4 cm thick. |
| `pos="... {table_z - .02}"` | Where is the middle of the slab? | `pos` is the centre. Subtract the half thickness, and the upper face has the measured height. |
| `<body name="table">` without a joint | Can the table move? | No joint means fixed to the world. |
| `pos="... {table_z + .05}"` | Where does the tin start? | The tin is 10 cm high. Its centre is 5 cm above the table, so it touches and does not overlap. |
| `<freejoint/>` | Can the tin move? | It adds 6 degrees of freedom: 3 to slide and 3 to turn. |
| `mass=".35"` | How heavy is it? | No photo shows the mass. This number is an assumption. MuJoCo computes the inertia from mass and shape. |
| `friction="1 .005 .0001"` | How well does it grip? | Three numbers: slide, spin and roll. They are assumptions too. |
| `condim="4"` | Which motions does friction resist? | 3 resists sliding. 4 also resists spin around the contact normal, which helps a hand to hold the tin. |

Now change one thing and leave the tin alone for 2 s. The script prints this table:

| The tin starts | Height at the end | Push of the table | Degrees of freedom |
|---|---|---|---|
| on the table | -0.07 mm | 3.43 N | 6 |
| 2 cm above it | -0.07 mm | 3.43 N | 6 |
| 5 mm inside it | -0.07 mm | 3.43 N | 6 |
| 2 cm above it, no free joint | 20.00 mm | 0.00 N | 0 |

The first three tins come to rest on the table. It pushes with 3.43 N, which is the weight $`0.35 \cdot 9.81`$.
The soft contact lets the tin sink by 0.07 mm. The last tin hangs in the air, because nothing in the file allows it to move.

**Teach back.** You measure the table 2 cm too high. What does the simulator report?
Answer: nothing. The scene is valid and calm. Only a robot in the real room would notice, so check a measured scene against the room.

---

## 11. Exercises on the SO-101

Each exercise has a test that holds the answer. Try first, then run the test.

### Exercise 1: count the state

1. Predict `nq`, `nv` and `nu` of the SO-101 scene. Use stage 5 and stage 6.
2. Load the scene.

   ```bash
   pixi run --frozen -e pora python -c "from fundamentals.gpu_physics import so101; m = so101.load(False); print(m.nq, m.nv, m.nu, m.opt.timestep)"
   ```

3. Check your answer.

   ```bash
   pixi run --frozen -e pora python -m pytest -q fundamentals/mujoco_basics/tests -k exercise_1
   ```

Answer: 13, 12, 6. Six hinges give 6 and 6. The free joint of the box gives 7 and 6, like the tippe top.

### Exercise 2: the servo is a spring

1. Read `so101.xml:38`: `kp="998.22" kv="2.731" forcerange="-2.94 2.94"`.
2. Predict the hold error of the shoulder lift joint: gravity torque divided by `kp`.
3. Predict the force for a target that is 0.1 rad away.
4. Check your answers.

   ```bash
   pixi run --frozen -e pora python -m pytest -q fundamentals/mujoco_basics/tests -k exercise_2
   ```

Answer: the arm hangs 3.94e-4 rad below its target. Gravity torque 0.393 N m divided by 998.22 gives the same value.
A 0.1 rad error asks for about 100 N m. The force range clips it to 2.94 N m.

### Exercise 3: integrator and timestep on the arm

1. Set the SO-101 timestep to 50 ms. Hold the keyframe `pickup` for 2 s.
2. Do it with `implicitfast`, then with Euler. Measure the largest joint error.
3. Check your answer.

   ```bash
   pixi run --frozen -e pora python -m pytest -q fundamentals/mujoco_basics/tests -k exercise_3
   ```

Answer: `implicitfast` holds within 3.9e-4 rad. Euler ends 0.28 rad off. No warning appears in 2 s.
The stiff servo (`kp` 998) needs the implicit integrator, or a smaller timestep (stage 7).

---

## 12. API/Interface

### 12.1 `run_tutorial.py`

| Option | Default | Effect |
|---|---|---|
| `--notebook PATH` | `tutorial.ipynb` next to the script | The notebook to run. |
| `--out-root DIR` | `$IMV_DATA/mujoco_tutorial` | Parent of the run directories. |
| `--run-id NAME` | `slurm<job id>_<MUJOCO_GL>`, or a time stamp | Name of the run directory. |
| `--ffmpeg PATH` | `.pixi/envs/media/bin/ffmpeg` | The ffmpeg for mediapy. |
| `--seed N` | 0 | Seed of the global NumPy generator. |
| `--max-cell N` | none | Stop after cell N. For a quick check. |
| `--prefetch` | off | Put `humanoid.xml` into the download cache, then stop. |
| `--copy-figures RUN_DIR` | off | Copy the files of `README_FIGURES` into `figures/`. Refuse above 3 MB. |
| Exit status | | 0 if all code cells pass, else 1. |

| File in the run directory | Content |
|---|---|
| `report.json` | For each code cell: status, seconds, dropped lines, output text, files, error and traceback. |
| `gallery.md` | One section for each code cell with its text output and images. Videos appear as 4-frame strips. |
| `media/` | `cellNNN_imageK.png`, `cellNNN_figK.png`, `cellNNN_videoK.mp4`, `cellNNN_videoK_strip.png`. |
| `mujoco/model/humanoid/humanoid.xml` | The copy for cell 92, only for the upstream file (`--notebook`). |
| `jupyter/` | `jupyter_report.json` and `tutorial_executed.ipynb` of [`run_notebook_jupyter.py`](run_notebook_jupyter.py). |
| `MUJOCO_LOG.TXT` | The warnings of MuJoCo, for example the 7 divergence warnings of cell 65. |

### 12.2 `slurms/mujoco_tutorial.sh`

| Variable | Default | Effect |
|---|---|---|
| `MUJOCO_GL` | `egl` | `egl` on a GPU node, or `osmesa` on a CPU node. |
| `OSMESA_PREFIX` | `$IMV_DATA/mujoco_tutorial/osmesa/.pixi/envs/default` | Directory with `lib/libOSMesa.so`. |
| `PYTHON` | `.pixi/envs/pora/bin/python` | The interpreter of the pixi environment `pora`. |
| `OUT_ROOT` | `$IMV_DATA/mujoco_tutorial` | Parent of the run directories. |
| `RUN_ID` | `slurm<job id>_<MUJOCO_GL>` | Name of the run directory. |
| `RUN_JUPYTER` | 1 | 1 also runs the notebook in a Jupyter kernel. 0 skips it. |
| `RUN_TESTS` | 1 | 1 runs the 48 tests after the notebook. 0 skips them. |
| `EXTRA_ARGS` | empty | More runner options, for example `--max-cell 60`. |

Run on a CPU node with OSMesa. Mesa 25.1 removed OSMesa, thus the install pins `mesalib` 24.3 (conda-forge).
The OSMesa run takes 188 s instead of 26 s. Cell 90 alone takes 95 s: its trace adds more capsules each frame.

1. Install OSMesa once on a login node.

   ```bash
   mkdir -p "$IMV_DATA/mujoco_tutorial/osmesa" && cd "$IMV_DATA/mujoco_tutorial/osmesa" && pixi init . && pixi add "mesalib=24.3"
   ```

2. Submit the job to a CPU partition. `IMV_CPU_PARTITION` comes from your shell.

   ```bash
   sbatch --partition="$IMV_CPU_PARTITION" --time=0-03:00:00 --export=ALL,MUJOCO_GL=osmesa slurms/mujoco_tutorial.sh
   ```

### 12.3 The humanoid of cell 92

The upstream cell 92 clones the whole MuJoCo repository to read one file.
Our cell 92 downloads only that file from the pinned commit and checks its SHA-256 `acc91675...99406`.
It keeps the file in the cache `$IMV_DATA/mujoco_tutorial/_downloads/mujoco_4fd02699/model/humanoid/humanoid.xml`.
The variable `MUJOCO_TUTORIAL_HUMANOID` can name another copy. The runner finds the file in this order and passes it in that variable:

1. A file named `humanoid.xml` in `third_party/mujoco_menagerie` or in the installed `mujoco` package, with the pinned SHA-256.
2. The download cache.
3. One download from `raw.githubusercontent.com` at the pinned commit, into the cache.

Measured: Menagerie and the mujoco package have no `humanoid.xml`.
The copies in `third_party/mujoco_warp` differ: they change the solver options (`iterations`, `eulerdamp`). Thus the runner uses the cache.

---

## 13. Verification

| Check | Command | Result |
|---|---|---|
| All code cells and the notebook in Jupyter, pixi `pora`, EGL | `sbatch slurms/mujoco_tutorial.sh` | 2026-11-30, Slurm 26033767, NVIDIA A100 80GB PCIe. Runner: 49 of 49 cells ok in 24.6 s. Jupyter kernel: 49 of 49 cells, 0 errors, 27.5 s. 44 tests passed. Job: 61 s. |
| Images of the `pora` run against the older run | compare `media/` of Slurm 26033754 and 26012851 | 2026-11-30: all 31 PNG files equal, pixel for pixel. |
| All code cells, EGL, older environment | the same job | 2026-11-28, Slurm 26012851, NVIDIA A100-PCIE-40GB: 49 of 49 cells ok in 25.5 s. Job 47 s. |
| First EGL run | same, `RUN_TESTS=0` | 2026-11-28, Slurm 26009078, A100-PCIE-40GB: 49 of 49 cells ok in 34.9 s. |
| All code cells, OSMesa, older environment | section 12.2 | 2026-11-28, Slurm 26012852, EPYC 9554, llvmpipe (Mesa 24.3.4): 49 of 49 cells ok in 187.9 s. 39 tests passed. |
| OSMesa images equal EGL images | compare `media/` of the two runs | Mean absolute difference 0.05, 0.22 and 0.01 gray levels (cells 32, 84, 85). |
| Tests on a login node | `pixi run --frozen -e pora python -m pytest -q fundamentals/mujoco_basics/tests` | 2026-11-30: 44 passed in 5.8 s. |
| Notebook copy | `sha256sum fundamentals/mujoco_basics/tutorial.ipynb` | `90227131...4cec7`, pinned in `run_tutorial.py`. The upstream file: `51f30737...7cc083`. |
| Figures | `run_tutorial.py --copy-figures` | 13 files, 0.68 MB, from run `slurm26012851_egl`. |

| Run directory | Size |
|---|---|
| `$IMV_DATA/mujoco_tutorial/slurm26033767_egl/` | 17 MB: the runner media and the executed notebook |
| `$IMV_DATA/mujoco_tutorial/slurm26012851_egl/` | 9.6 MB: 12 videos, 12 images, 7 figures |
| `$IMV_DATA/mujoco_tutorial/slurm26012852_osmesa/` | 9.4 MB |

### Scope and limits

| Item | Note |
|---|---|
| Our changes to the notebook | Cells 0, 2 and 92 only, see section 3.2. The model cells are unchanged. |
| OSMesa run | The OSMesa run of 2026-11-28 used the environment before `pora`. |
| GL renderer name in `report.json` | PyOpenGL reads it through the copy of libglvnd in `pora`, which has no current context. The images do not change. |
| Inline HTML display of mediapy | Replaced by files. No test looks at the pixels of a video. |
| Pixel content | The tests do not render. Only the runner renders. We checked the images by eye and by brightness. |
| Random cells | Upstream draws without a seed. Our seed 0 makes the figures of cells 34, 61, 69, 71, 92 one sample. |
| Timing of cell 59 | Changes from node to node: 2.67 µs and 4.6 µs per step on two A100 nodes. |
| `mediapy.read_video` | Fails with ffmpeg 9: mediapy 1.2.7 passes `-vsync`, which ffmpeg 9 removed. The notebook does not read videos. |
| The interactive viewer | Not in the notebook. It needs a display. |

---

## 14. Source and license

| Item | Value |
|---|---|
| Upstream | <https://github.com/google-deepmind/mujoco/blob/4fd026999f64dc280c3e9de96d48d3a4527e211b/python/tutorial.ipynb> |
| License | Apache License 2.0. Copyright 2021 DeepMind Technologies Limited. Cell 0 holds the notice. |
| Our copy | [`tutorial.ipynb`](tutorial.ipynb): the upstream file with cells 0, 2 and 92 changed, SHA-256 `90227131add488e17eef6d15cf2b507bce26f5b3ecce388965e2828553e4cec7`. Cell 0 states the changes. |
| `humanoid.xml` | Same repository and commit, `model/humanoid/humanoid.xml`, Apache-2.0. Not in this repository. |
| Ours | `measured_scene.py`, `run_tutorial.py`, `run_notebook_jupyter.py`, `tests/`, `slurms/mujoco_tutorial.sh`, this README, the strips in `figures/`, the changes in cells 0, 2 and 92. |
| Figures | Outputs of the upstream cells, made by our runner in Slurm job 26012851. |
