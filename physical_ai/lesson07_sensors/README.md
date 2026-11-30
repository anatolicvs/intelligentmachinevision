# Lesson 07: a depth pixel and a lidar beam are both one ray

## Overview

A depth camera and a lidar measure the same thing.
Each pixel or beam is one ray. The sensor reports the distance along the ray to the first surface it can see.
The sensor model decides which surfaces count. A camera sees what has a visual; a physics lidar sees what has a collider.
This lesson builds the rays of a USD camera and a ray caster for planes, spheres and boxes.
Then it casts a lidar scan in the form that ROS expects.

| Item | Value |
|---|---|
| Sources | Physical AI Agent Bootcamp, [Establish the Cube Link](https://docs.nvidia.com/learning/physical-ai/physical-ai-agent-bootcamp/latest/lab-1-rtx-viewport/establish-the-cube-link.html): section "1. Inspect — Treat the Camera as a Virtual Sensor" |
| | Isaac Sim, [Adding Sensors](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/building-your-first-robot-in-isaac-sim/03-adding-sensors.html) (SimpleRobot): sections "Ensuring Object Detection" and "Adjusting Lidar Parameters" |
| | Isaac Sim, [Accessing Data](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/building-your-first-robot-in-isaac-sim/04-accessing-data.html): section "Running and Visualizing in RViz" |
| | Isaac Sim, [Adding Sensors](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/ingesting-robot-assets-and-simulating-your-robot-in-isaac-sim/03-adding-sensors.html) (Carter): sections "Enable Visualization for Lidar Beams" and "Make Obstacles Physics Objects" |
| | Physical AI Agent Bootcamp, [Add Machine Perception](https://docs.nvidia.com/learning/physical-ai/physical-ai-agent-bootcamp/latest/lab-1-rtx-viewport/give-r17-machine-perception.html): section "Find the Sensor Skills" |
| | ROS REP 117, [Informational Distance Measurements](https://www.ros.org/reps/rep-0117.html): the values for "no return" and "too close" |
| Your file | [`exercise.py`](exercise.py): 6 functions in 3 tasks |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): the scene format, the room, a small robot, Newton and MuJoCo ray casters, pxr checks, plots |
| Related code in this repository | [`fundamentals/gpu_physics/so101.py`](../../fundamentals/gpu_physics/so101.py): `pinhole` and `ray_cast_depth` (MuJoCo rays for the SO-101 camera). [`isaac-sim/lime_lab/sensor_fusion.py`](../../isaac-sim/lime_lab/sensor_fusion.py): `sanitize_lidar_scan` sets every range outside the limits to +inf, also a range that is too close. REP 117 asks for -inf there. |
| Time | About 2 hours |
| After this lesson | You can turn a USD camera into pixel rays. You can render depth and shape-index images with a ray caster you wrote. You can say which surfaces a sensor sees and write a scan the way ROS expects. |

The NVIDIA pages have no open license. This lesson states their ideas in its own words and cites each page by its URL and section.

```mermaid
flowchart LR
    L[USD camera: focal length, apertures] --> R[Ex 1: one ray per pixel]
    R --> C[Ex 2: first surface of each ray]
    S[scene: planes, spheres, boxes; visual and collider flags] --> C
    C --> D[depth image, shape-index image]
    B[lidar: beams in a plane] --> C2[Ex 3: the same cast, other rays]
    S --> C2
    C2 --> SC[scan: ranges, +inf for no return]
```

| Term | Meaning in this lesson |
|---|---|
| ray | A start point and a unit direction. The sensor measures along it. |
| first surface | The nearest surface that the ray hits at a distance above 1e-9 m |
| depth | The distance along the ray to the first surface |
| forward depth | The distance along the optical axis: depth times the cosine of the angle between the ray and the axis |
| shape index | The position of the first surface in the scene list; -1 for no hit |
| visual | A shape that a camera can see |
| collider | A shape that a physics query can hit |
| aperture | The size of the film, horizontal or vertical, in tenths of a scene unit (USD) |
| range | One value of a lidar scan: a distance, +inf or -inf |

## Prerequisites

| Item | Value |
|---|---|
| Environment | `newton`: Newton 1.8.0, MuJoCo 3.17.0, pxr 26.8 and NumPy in one interpreter. Install it once with `pixi install --frozen -e newton` (needs internet). |
| Working directory | The repository root |
| Private copy of the NVIDIA pages | Not needed. Only `check.py cite` and `check.py copycheck` read it. |
| GPU | Not needed. The test marked `gpu` runs in `slurms/physical_ai_gpu.sh`. |
| Background | [Lesson 00](../lesson00_setup/README.md) (environments). Vectors, dot products and the pinhole camera. |

## Quickstart

```bash
pixi run --frozen -e pora python physical_ai/check.py run --lesson 07
pixi run --frozen -e newton python physical_ai/lesson07_sensors/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 17 open tests.
The second command writes your figures and results to `figures/quick/exercise/`.
The first run on a new CPU model compiles the Warp kernels of Newton's camera once.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
All numbers come from [`figures/results.json`](figures/results.json) (Slurm job 26042418, 2026-11-30) or from the test that the text names.
The numbers of many worlds on a GPU come from [`figures/results_gpu.json`](figures/results_gpu.json) (Slurm job 26042075).

### Ex 1: a pixel is a ray

A USD camera has no pixels. It has a focal length and a film with two apertures, all in tenths of a scene unit.
The image size comes from the renderer. Each axis gets its own focal length in pixels: image size times focal length over aperture.
A pixel center then defines one ray from the camera center through the film.
USD cameras and Newton cameras look along their own -Z axis, with +Y up in the image.

The focal length in pixels and the field of view follow from the two ratios.

```math
\textcolor{#3078db}{f_x} = \textcolor{#7d6cc4}{W}\,\frac{\textcolor{#168874}{f}}{\textcolor{#168874}{a_h}},
\qquad
\textcolor{#3078db}{\mathrm{HFOV}} = 2\arctan\frac{\textcolor{#168874}{a_h}}{2\,\textcolor{#168874}{f}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{f_x} &\quad \textcolor{#3078db}{\textbf{focal length in pixels}\text{: horizontal}}
\\ \textcolor{#7d6cc4}{W} &\quad \textcolor{#7d6cc4}{\textbf{image width}\text{: pixels, set by the renderer}}
\\ \textcolor{#168874}{f} &\quad \textcolor{#168874}{\textbf{focal length}\text{: an attribute of the USD camera}}
\\ \textcolor{#168874}{a_h} &\quad \textcolor{#168874}{\textbf{horizontal aperture}\text{: same unit as } f}
\\ \textcolor{#3078db}{\mathrm{HFOV}} &\quad \textcolor{#3078db}{\textbf{horizontal field of view}}
\end{aligned}
```

The vertical axis has the same form with the image height and the vertical aperture.

**Analogy.** A window with a fly screen. Each hole of the screen lets one line of sight through. The lens and the window size fix the angles of these lines.

**Do.** Fill in `intrinsics`, `camera_rays` and `project`.
Three traps. The image v axis points down, and the camera y axis points up. Each axis uses its own aperture. A film offset moves the principal point.

**Observe.** The bootcamp camera has focal length 50 and horizontal aperture 36 (key `camera`).
Its horizontal field of view is 39.5978 degrees in our code and in pxr's `Gf.Camera`.
On a 640 x 480 image, two vertical apertures give two cameras:

| Vertical aperture | `fx` [px] | `fy` [px] | `fy / fx` | Vertical field of view |
|---|---|---|---|---|
| 27 (square pixels for 4:3) | 888.89 | 888.89 | 1.0 | 30.22 degrees |
| 15.2908 (the USD fallback) | 888.89 | 1569.57 | 1.766 | 17.39 degrees |

![The same room with two vertical apertures](figures/lesson07_aperture.png)

The left image keeps the ball round. With the fallback aperture the ball becomes a tall ellipse.
The image then shows a smaller part of the room vertically.
Newton reads the apertures of a USD camera prim and builds its own rays. Its rays and ours differ by at most 4.5e-8 rad (key `camera.newton_usd_rays`).

**Teach back.** You get a USD camera with focal length 24 and horizontal aperture 36. What do you need before you can compute its vertical field of view?

<details>
<summary>Model answer</summary>

The vertical aperture, or the rule of the renderer. Newton and `Gf.Camera` use the vertical aperture of the prim.
Without an authored value, USD uses the fallback 15.2908. A renderer that forces square pixels computes it from the image size instead.

</details>

**Gap check.** Compute the horizontal field of view of the bootcamp camera by hand: $`2\arctan(36/100) = 39.60`$ degrees.
A ratio has no unit, so the unit of the apertures does not matter. Then reread "1. Inspect — Treat the Camera as a Virtual Sensor" of the bootcamp page.

**Source pitfall.** The bootcamp page gives focal length 50 and horizontal aperture 36, and no vertical aperture.
These two numbers fix only the horizontal view. `test_ex1_two_numbers_do_not_fix_the_vertical_view` shows the effect of the fallback: Newton's rays span 17.39 degrees vertically, not 30.22.

### Ex 2: the first surface along each ray

A ray caster tests each ray against each shape and keeps the nearest hit.
Three closed forms do the work. A ray hits a plane at one distance and a sphere at the root of a quadratic.
It hits a box where three slabs overlap.
The image of a camera is this cast for all pixel rays. The depth is the hit distance; the shape index is the hit shape.

A sphere seen on the optical axis covers a disk in the image. Its radius in pixels follows from the tangent rays.

```math
\textcolor{#3078db}{R} = \frac{\textcolor{#168874}{f_x}\,\textcolor{#7d6cc4}{r}}{\sqrt{\textcolor{#7d6cc4}{z}^2 - \textcolor{#7d6cc4}{r}^2}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{R} &\quad \textcolor{#3078db}{\textbf{disk radius}\text{: pixels}}
\\ \textcolor{#168874}{f_x} &\quad \textcolor{#168874}{\textbf{focal length}\text{: pixels}}
\\ \textcolor{#7d6cc4}{r} &\quad \textcolor{#7d6cc4}{\textbf{sphere radius}\text{: metres}}
\\ \textcolor{#7d6cc4}{z} &\quad \textcolor{#7d6cc4}{\textbf{distance}\text{: camera to sphere center}}
\end{aligned}
```

**Analogy.** A blind person with a cane. Each tap reports how far the cane went before it touched something.

**Do.** Fill in `cast` and `render`. Write the three intersections yourself: the tests compare them with Newton and MuJoCo (`[forbid]` in `lesson.toml`).
Three traps. A ray that starts inside a sphere or a box sees its far side. A plane counts only from the side of its normal. A ray parallel to a box face needs its own case.

**Observe.** The room of `helpers.room_scene()` holds a floor, a crate, a ball, a pillar and a cabinet.
It also holds a poster with a visual and no collider, and a barrier with a collider and no visual.
The camera sees the floor, the crate, the ball and the poster (key `depth.labels_seen`). The poster hides the cabinet.

![Depth and shape index of the room, our ray caster](figures/lesson07_depth.png)

Two other engines render the same 160 x 120 image (key `depth`):

| Engine | Number type | Pixels with another shape index | Largest depth difference |
|---|---|---|---|
| MuJoCo `mj_multiRay` | float64 | 0 of 19200 | 2.1e-13 m |
| Newton `SensorCamera` on the CPU | float32 | 0 of 19200 | 7.7e-5 m, at a grazing ray on the ball |

Newton's error grows as one over the cosine of the angle of incidence. Its largest relative error times that cosine is 18.7 float32 epsilons (key `depth.newton_cpu`).
`test_ex2_newton_camera_agrees` allows 64. The sphere test counts 2756 pixels for $`R = 29.70`$, inside the bound of $`\pi(R \pm 0.71)^2`$ (key `depth.sphere_disk`).
Our NumPy caster takes 0.013 s for the image. Newton's warm render takes 0.0021 s on the same CPU (key `depth.seconds`).
On an A100, Newton renders 4096 copies of the room in one call in 18.8 ms (key `many_worlds`).
That is 4.19e9 rays per second.
Every copy gives the same image, and it agrees with our caster within 17.7 float32 epsilons.

**Teach back.** A ray hits the ball at a grazing angle. Why does a float32 renderer lose more digits there than on the floor?

<details>
<summary>Model answer</summary>

The sphere intersection takes a square root of $`b^2 - c`$, a difference of two nearly equal numbers at a grazing ray.
A small error in the ray direction also moves the hit point far along the surface.

</details>

**Gap check.** The center pixel of a 160 x 120 image lies 0.5 px off the optical axis in u and v. Its forward depth is the depth times a cosine near 1.
Key `depth.forward_over_depth_center` gives 0.999995. Compute it: $`f_x = 160 \cdot 50 / 36 = 222.2`$ px and the offset is 0.71 px.
So the cosine is $`1 - 0.71^2/(2 \cdot 222.2^2) = 0.999995`$.

### Ex 3: a lidar scan is the same cast with other rays

A planar lidar casts a fan of beams in one plane. Each beam uses the cast of Ex 2.
ROS REP 117 fixes the value of each beam. A beam without a return, or beyond the maximum range, gets +inf.
A surface nearer than the minimum range gives -inf.
Two sensor models differ in the shapes they test. The physics lidar of the SimpleRobot course needs colliders. The RTX lidar of the bootcamp sees renderable geometry.

**Analogy.** A bat flies by echoes. A hologram of a wall gives no echo, and a clean glass pane gives one. Eyes see it the other way round.

**Do.** Fill in `scan`. Beam k has the angle $`-\pi + 2\pi k / n`$ in the sensor frame, as `sensor_msgs/LaserScan` lists it.

**Observe.** One scan position, 720 beams, two sensor models (key `scan`):

![The same scan position with two sensor models](figures/lesson07_scan.png)

| Sensor model | Surfaces | Shapes hit | Beams with a return | Beams with +inf |
|---|---|---|---|---|
| physics lidar | colliders | ball, barrier, cabinet, crate, pillar | 274 | 446 |
| camera-style lidar | visuals | ball, crate, pillar, poster | 157 | 563 |

The physics lidar passes through the poster and hits the cabinet behind it: 30 beams. It also sees the barrier: 131 beams.
The camera-style lidar stops at the poster: 44 beams. MuJoCo, with one geom group for each flag, gives the same shapes and ranges within 2.9e-15 m.

A low lidar sees its own robot. The small robot of `helpers.robot_parts()` stands on four spherical wheels of radius 0.1 m:

![Beams that hit the own wheels against the lidar height](figures/lesson07_self_hits.png)

At a height of 0.1 m, 172 of 360 beams hit the wheels (key `self_hits`). Our scan equals the closed form at all 25 heights.
Above the body plate, at 0.26 m and higher, no beam hits the robot. With a minimum range of 0.2 m, 140 of the 172 wheel beams become -inf.

**Teach back.** Your lidar reports a wall where the camera shows nothing. Name two causes.

<details>
<summary>Model answer</summary>

The wall is a collider without a visual, and the lidar is a physics lidar. Or the beam hits a part of the own robot, which the camera does not see.

</details>

**Gap check.** Count the beams on one wheel by hand at the height 0.1 m. The cut circle has radius 0.1 m; the wheel center lies 0.272 m away.
The half angle is $`\arcsin(0.1/0.272) = 21.6`$ degrees, so about 43 beams of 1 degree hit each wheel, 172 for four wheels.
Then reread "Running and Visualizing in RViz" of the Accessing Data page. Its note warns about a lidar that is too low.

**Source pitfall.** Two pages give two rules for what a lidar sees.
The Carter page says that colliders define what the lidar beams detect. The bootcamp page says that RTX lidar returns come from renderable geometry, not from colliders.
Each rule holds for one sensor model only. `test_ex3_physics_lidar_and_camera_lidar_see_other_surfaces` shows both on one scene.

### Recall questions

Later lessons ask these questions again.

| Question | Lesson that asks again |
|---|---|
| Which two numbers give the focal length in pixels along the vertical axis? | Lesson 08: the labels and the boxes of a rendered image |
| What does a shape-index image hold where a ray hits nothing? | Lesson 08: labels from IDs |
| Which value does a scan carry for a beam without a return? | Lesson 12: a scan over ROS 2 |

## Not run here

| NVIDIA page | Step | Why this lesson does not run it |
|---|---|---|
| Isaac Sim, Adding Sensors (SimpleRobot and Carter) | The camera in the viewport, the PhysX rotating lidar and its debug lines | Isaac Sim does not install on these nodes (lesson 00, Ex 3). This lesson casts the same beams with its own code, Newton and MuJoCo. |
| Isaac Sim, Accessing Data | ROS 2 Humble, the action graph that publishes the scan, RViz | No display and no Isaac Sim. Lesson 12 runs ROS 2 Jazzy topics. |
| Bootcamp, Add Machine Perception | The RTX lidar of `ovrtx`, non-visual materials, the browser stream | The `ovrtx` wheels need glibc 2.35. Our caster has no materials, so no return intensity. |
| Bootcamp, Establish the Cube Link | The camera preset in a viewer-owned layer | Lesson 01 covers layers. This lesson takes only the lens numbers. |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `intrinsics(focal_length, horizontal_aperture, vertical_aperture, width, height, h_offset=0, v_offset=0)` | Ex 1 | `{"fx", "fy", "cx", "cy", "hfov_deg", "vfov_deg"}` |
| `camera_rays(K, width, height)` | Ex 1 | Unit directions (H, W, 3) in the camera frame |
| `project(points, K)` | Ex 1 | Image coordinates (N, 2); NaN behind the camera |
| `cast(origins, directions, scene, surfaces="visual")` | Ex 2 | `(distance (N,), shape index (N,))`; +inf and -1 for no hit |
| `render(scene, cam, surfaces="visual")` | Ex 2 | `{"depth", "forward", "ids"}`, each (H, W) |
| `scan(scene, origin, yaw, n_beams, range_min, range_max, surfaces="collision")` | Ex 3 | `(angles (n,), ranges (n,))` by REP 117 |

Public API for later lessons. Lesson 08 renders with it in the environment `pora`: the solution and the helpers import only NumPy at load time.

| Name | Signature | Contract |
|---|---|---|
| `course.load("07", "solution").render` | `render(scene, cam, surfaces="visual") -> dict` | Depth images of a `helpers.Camera` |
| `course.load("07", "solution").project` | `project(points, K) -> (N, 2)` | Image coordinates of camera-frame points |
| `helpers.Shape` | `Shape(kind, pos, size, rot=eye(3), visual=True, collision=True, label="")` | Kinds `plane`, `sphere`, `box` |
| `helpers.Camera` | `Camera(focal_length, horizontal_aperture, vertical_aperture, width, height, rot, pos, h_offset, v_offset)` | `rot` columns: camera x, y, z in world coordinates |
| `helpers.look_at` | `look_at(position, target, up=(0, 0, 1)) -> (3, 3)` | The camera looks along its -Z axis at the target |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python physical_ai/check.py run --lesson 07` | Tests `exercise.py` |
| `pixi run --frozen -e pora python physical_ai/check.py show 07 cast` | Prints our solution of one function |
| `pixi run --frozen -e newton python physical_ai/lesson07_sensors/run.py` | Writes the figures and `results.json` of our solution |
| `pixi run --frozen -e newton python physical_ai/lesson07_sensors/run.py --gpu` | The GPU part: writes `figures/results_gpu.json` |

## Verification

| Check | Command | Result on 2026-11-30 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --lesson 07` | `DONE`: 17 passed in 3.2 s (CPU, job 26042418) |
| Our solution, GPU test | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --gpu --lesson 07` | `DONE`: 1 passed (A100, job 26042075) |
| The scaffold | `pixi run --frozen -e pora python physical_ai/check.py run --lesson 07` | `OPEN`: 17 open, 0 passed, 0 failed (job 26042418) |
| Figures | `pixi run --frozen -e pora python physical_ai/check.py figures --lesson 07` | 4 PNG files and `results.json`; `run.py` 4.8 s (job 26042418) |
| Citations | `pixi run --frozen -e pora python physical_ai/check.py cite --lesson 07` | 7 references, every fact on its page |
| Copy check | `pixi run --frozen -e pora python physical_ai/check.py copycheck --lesson 07` | 0 findings in 8 files |
| Audit | `pixi run --frozen -e pora python physical_ai/check.py audit --lesson 07` | 0 errors |
| Slurm, CPU | `tools/submit.sh --export=ALL,LESSONS="07 08 15" slurms/physical_ai.sh` | Job 26042418: status 0 (all CPU rows above) |
| Slurm, GPU | `tools/submit.sh --export=ALL,LESSONS="07 15" slurms/physical_ai_gpu.sh` | Job 26042075: status 0 |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py physical_ai/lesson07_sensors/README.md` | 0 `long` findings |
| Formula cards | `python3 tools/formula_check.py check physical_ai/lesson07_sensors/README.md` | 0 errors |

| Not tested | Reason |
|---|---|
| Lidar return intensity, noise and dropouts | The caster returns geometry only. The depth randomization of Isaac Lab adds noise models on top. |
| Rolling lidar timing and motion during a sweep | Each scan here is instantaneous |
| Meshes and cylinders | The caster knows planes, spheres and boxes. Newton and MuJoCo know more shapes. |
