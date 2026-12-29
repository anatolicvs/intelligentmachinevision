# Lesson: Project AirSim without a display (`integrations/project_airsim/`)

This lesson runs the drone simulator Project AirSim on a compute node. It rebuilds the drone physics in NumPy and measures the clock, the sensors and the depth camera.

## 1. Overview

A drone policy or a visual odometry method needs flights, and a simulator gives them.
Before you train on a simulator, find out what it computes.
This lesson answers four questions with measurements.

[Project AirSim](https://github.com/iamaisim/ProjectAirSim) (IAMAI, MIT license) continues Microsoft AirSim.
Its core is C++: physics, flight controllers, sensors and a server that talks to Python.
Unreal Engine draws the camera images. A second program, the runtime, does all other work without Unreal.

| Question | Answer |
|---|---|
| Which equations move the drone? | About 120 lines of NumPy follow the simulator to 2.5 cm after 10 s and 86 m of flight. No controller corrects the path. |
| How fast does the simulated time run? | One drone runs 192 simulated seconds in one real second, without a GPU. |
| Do the sensors follow their settings? | The noise of accelerometer, gyroscope and barometer is within 2 % of the settings. The slow drift of the barometer is far smaller than its setting. |
| Can I trust the depth image? | At rest, the error is below 0.1 %. In motion, each image is one frame older than the pose that it carries. |

<p align="center"><img src="figures/blocks.jpg" width="640" alt="A quadrotor stands on a gray box between other gray boxes, a blue cone, an orange ball and four colored squares"></p>

*The environment "Blocks", drawn off-screen on one GPU. The drone stands on the box in the middle.*

## 2. Core Architecture

<p align="center"><img src="assets/flow_int-project-airsim.png" alt="session.py writes a scene from the upstream example files and starts the runtime or Blocks. The same rotor signals go to the NumPy drone in physics.py. experiments.py compares the answers and writes one JSON file for each measurement."></p>

*Read from left to right. One scene goes to a server and to our NumPy drone. The experiments compare the answers of the server with the NumPy drone, with the configuration, or with a known height.*

| Term | Meaning |
|---|---|
| Runtime | `projectairsim-runtime`: physics, controllers, IMU, GPS and barometer. No camera, no GPU. |
| Blocks | The released Unreal environment. It adds cameras and needs one GPU with Vulkan. |
| Step | One update of the whole simulation. Here one step is 3 ms of simulated time. |
| NED | The axes of the simulator: x north, y east, z down. A drone at 10 m height has z = -10. |
| Wrench | A force and a torque together. |
| Open loop | We choose all rotor signals before the flight. Nothing corrects an error. |
| IMU | The inertial sensor: accelerometer and gyroscope. |

One step runs five parts in this order (`core_sim/src/scene.cpp` 1040-1165):

1. The physics moves the body with the stored wrench.
2. The environment computes the air density at the new height.
3. The sensors read the new state and add noise.
4. The controller writes one signal between 0 and 1 for each rotor.
5. The rotors turn the signals into the wrench for the next step.

All upstream paths in this file start at the submodule `third_party/ProjectAirSim`.

## 3. Prerequisites

| Need | Why |
|---|---|
| Linux x86-64, [pixi](https://pixi.sh) | The build script gets compiler, CMake and uv from conda-forge. |
| 7 GB of disk space in `$IMV_DATA` | Tools, build, Python environment and Blocks |
| One GPU with a Vulkan driver | Only for the camera experiment |

The server listens on every network address, and by default it asks for no password.
Run it on a machine that you trust, or close its two ports in the firewall.

## 4. Quickstart

Run all commands from the repository root.

```bash
git submodule update --init third_party/ProjectAirSim
bash integrations/project_airsim/build_upstream.sh     # runtime and Python environment, about 12 minutes
bash integrations/project_airsim/get_blocks.sh         # 0.9 GB, only for the camera experiment

export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=$IMV_DATA/project_airsim/venv/bin/python
$PY -m integrations.project_airsim.experiments physics   # 15 s
$PY -m integrations.project_airsim.experiments clock     # 40 s
$PY -m integrations.project_airsim.experiments noise     # 70 s
$PY -m integrations.project_airsim.experiments camera --gpu 0
$PY -m integrations.project_airsim.figures
```

A first flight of your own needs a few lines. Save them in a file and run it with `$PY` from the repository root:

```python
import asyncio
from integrations.project_airsim.session import Simulator

async def fly(drone):
    drone.enable_api_control()
    drone.arm()
    await (await drone.takeoff_async())
    await (await drone.move_by_velocity_async(v_north=2, v_east=0, v_down=-1, duration=3))

with Simulator("runtime") as sim:                 # or Simulator("blocks", gpu=0)
    world, drone = sim.load(xyz=(0, 0, 0), paused=False)
    asyncio.run(fly(drone))
    print(drone.get_ground_truth_pose()["translation"])
```

## 5. The equations of the drone

[`physics.py`](physics.py) repeats parts 1, 2, 4 and 5 of the step. It reads the same robot file as the simulator.

### 5.1 Rotor: from a signal to a force

A motor does not change its speed at once. A first-order filter with a time constant of 5 ms models that delay:

$$u_f \leftarrow e^{-\Delta t/\tau}\, u_f + (1 - e^{-\Delta t/\tau})\, u$$

The filtered signal $u_f$ scales the largest thrust of the propeller:

$$T = u_f \; C_T\, \rho_0\, n^2 D^4 \cdot \frac{\rho}{\rho_{sea}}$$

$C_T$ is the thrust coefficient and $D$ the diameter of the propeller.
$n$ is the largest speed in turns per second, and $\rho$ is the air density.
One propeller of the example drone gives up to 4.18 N. Four of them give 1.4 times the weight of the 1.22 kg drone.
Thin air gives less thrust, so the hover signal grows with the height.
At 242 m above sea level it is 0.733.

### 5.2 Body: from forces to motion

Force changes the velocity, and torque changes the turn rate:

$$a = \frac{F}{m} + g, \qquad \dot\omega = I^{-1}\,(\tau - \omega \times I\omega)$$

The simulator integrates both with the velocity Verlet scheme.
The position moves with the speed at the middle of the step.
The velocity uses the mean of the old and the new acceleration:

$$p \leftarrow p + \Delta t\,(v + \tfrac{1}{2} a\,\Delta t), \qquad v \leftarrow v + \tfrac{1}{2}\Delta t\,(a + a_{new})$$

A plain Euler step would use the old velocity for the whole step. Verlet costs one more addition and has a much smaller error.

### 5.3 Drag

The drone has six faces. The drag of a face grows with the square of the speed at which it meets the air.
The force points against the motion and acts at the center of mass, so drag never turns this drone.

### 5.4 Which details matter

We send the same 3333 rows of rotor signals to the runtime and to NumPy.
The signals contain pushes in roll, pitch and yaw. Then we leave out one detail at a time.

| NumPy version | Distance to the simulator after 10 s |
|---|---|
| Full model | 0.025 m |
| Force turned with the current attitude, not with the attitude one step before | 0.063 m |
| No drag | 4.4 m |
| Mass of the frame only (1.00 kg, not 1.22 kg) | 57 m |

![Four curves of the distance between NumPy drone and simulator over 10 s, on a logarithmic scale](figures/physics.png)

*Read the height of a curve as the damage that one missing detail does. The lowest curve is the full model.*

The second row is a detail that you find only in the code.
The simulator computes the wrench at the end of a step.
It turns that wrench with the attitude from the start of the step (`physics/src/fast_physics.cpp` 110-146).

The last row matters when you compare versions. Release 1.1.0 counts the mass of the frame only.
The source since 2026-12-22 counts all links. A controller that you tuned on the release sees a heavier drone after it.

During the climb at the start, NumPy and simulator agree in every digit, because both compute in 32 bit.
The difference starts after the first tilt, with a turn rate error near 0.00001 rad/s.
That is the size of 32-bit rounding. In open loop nothing removes it, so it grows.

## 6. The clock

The clock type decides who advances the time (`samples/projectairsim_runtime/README.md`, section "Clock Types").

| Clock | Behavior | Use it for |
|---|---|---|
| `steppable` | Follows the real clock at a rate that you set. It can pause and run N steps. | Reinforcement learning, exact comparisons |
| `engine-driven` | The host runs one step after the other without a wait. | Many flights with the controllers inside the simulator |

![Simulated seconds per real second for 1 to 16 drones](figures/clock.png)

*A longer bar means more simulated time in the same real time. All drones share one scene.*

The runtime works on one drone after the other. Twice as many drones therefore cut the speed to about half.
For more flights, start several runtimes on separate CPU cores.

The fast clock has a cost for Python controllers. One request takes 0.15 ms of real time.
At 192 times real time, the drone flies on for 29 ms during that request.
A controller in Python therefore needs the `steppable` clock with a pause between the steps.

A detail for exact comparisons: the clock reports a pause when the last step starts, before its physics ends.
The answer of `world.step` can still hold the state before that step.
`session.step` reads the state until its time stamp matches the clock.

## 7. The sensors

The drone rests on the ground for one simulated hour. At rest, each change of a sensor value is noise.

### 7.1 IMU: Allan deviation

A data sheet does not state the noise of one sample, because that number depends on the sample rate.
It states the random walk. The Allan deviation reads it from a recording:

1. Cut the recording into windows of the same length.
2. Take the mean of each window.
3. Measure how much neighboring means differ.
4. Repeat for longer windows.

White noise averages out, so the curve falls with the square root of the window length.
Its value at 1 s is the random walk.

| Sensor | Setting | Measured |
|---|---|---|
| Accelerometer, velocity random walk | 0.002353 m/s²/√Hz | 0.002350 m/s²/√Hz |
| Gyroscope, angle random walk | 0.0000873 rad/s/√Hz | 0.0000856 rad/s/√Hz |
| Barometer, noise of one sample | 2.70 Pa | 2.70 Pa, or 0.23 m of height |

![Left: Allan deviation of accelerometer and gyroscope on the line of the configuration. Right: barometer drift within 2 cm over one hour](figures/noise.png)

*Left: the solid curves lie on the dashed line of the settings. They leave it after 100 s, where the slow bias takes over. Right: one-minute means of the barometer height.*

### 7.2 Barometer: a drift that stays small

Weather changes the air pressure, so a real barometer drifts by meters in an hour.
The simulator models that with a first-order Gauss-Markov process.
Such a value forgets its past slowly and gets a small random push in each step:

$$x \leftarrow \alpha x + g\,\sigma w, \qquad \alpha = e^{-\Delta t/\tau}$$

The textbook gain $g = \sqrt{1-\alpha^2}$ keeps the spread at the setting $\sigma$.
The code uses $g = 1-\alpha$ (`core_sim/include/core_sim/sensors/noise_model_utils.hpp`, `GaussianMarkov::Update`).
At 3 ms steps and $\tau$ = 3600 s, that gain is 1549 times smaller.

| Spread of the height after one hour | Value |
|---|---|
| Settings with the textbook gain | 14 m |
| Settings with the gain in the code | 0.009 m |
| Measured range of the one-minute means | 0.020 m |

A height filter that works on this barometer has not seen real drift yet.
Add your own drift to the pressure before you train or tune on it.

### 7.3 The noise repeats

The random generators start from fixed seeds. We compared two runs at 4890 equal time stamps.
All values were identical. That helps when you search for an error.
For training on varied noise, add your own noise with your own seed.

## 8. The depth camera

Two image types carry depth, both in meters with 16 bit per pixel.

| Type | Value of a pixel | Relation |
|---|---|---|
| 1, planar depth | Distance along the viewing direction of the camera | $z$ |
| 2, range | Straight distance from the camera to the surface | $z\sqrt{1+u^2+v^2}$ |

$u$ and $v$ are the pixel coordinates, measured from the image center and divided by the focal length.

### 8.1 At rest

The camera looks down on a flat box from ten known heights between 0.7 m and 99.7 m.
The largest error of planar depth is 0.075 %, which is one rounding step of a 16-bit number.
At 99.7 m that step is 6 cm.

Range agrees with the formula to 0.13 %, up to 2.56 m. Beyond that distance, the range image of release 1.1.0 holds 0 in our runs.
Use planar depth and compute the range from it.

### 8.2 In motion

The drone climbs at a constant speed. Each image message carries the camera pose.
Pose and image do not belong together: the image shows the scene one frame earlier.

![Left: lag of the image against the time between two images, all points on the diagonal. Right: depth error with the own label and with the label before](figures/camera.png)

*Left: each point is one climb. All points lie on the line "lag = one frame", on an idle and on a busy GPU. Right: the depth error with the pose of the same message and with the pose of the message before.*

At 5 m/s and 3840 x 2160 pixels, the error is 29 cm. With the pose of the message before, it is 0.7 cm.
Shift the poses by one message before you use the images for visual odometry, mapping or a dataset.
On a busy GPU the frames come every 0.15 s to 0.24 s.
Without the shift, the error then grows to 0.92 m.

## 9. API/Interface

| Name | What it does | Code |
|---|---|---|
| `Simulator(kind, gpu)` | Starts `runtime` or `blocks` on free ports and connects the client. Leaving the `with` block stops both. | [`session.py`](session.py) |
| `Simulator.load(robot, xyz, clock, drones)` | Loads the example quadrotor or your robot dictionary into a new scene. | [`session.py`](session.py) |
| `drone_config(control, cameras)` | The example robot as a dictionary. `control="manual"` accepts rotor signals from Python. | [`session.py`](session.py) |
| `step(world, drone, steps)` | Advances a paused scene and returns the state of exactly the new time. | [`session.py`](session.py) |
| `Drone(config, position, home_altitude)` | The NumPy drone. `Drone.step(signals)` does one simulator step. | [`physics.py`](physics.py) |
| `allan_deviation(x, sizes)` | Allan deviation with overlapping windows. | [`experiments.py`](experiments.py) |

`AIRSIM_HOME` replaces the default folder `$IMV_DATA/project_airsim`.

## 10. Verification

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
$IMV_DATA/project_airsim/venv/bin/python -m pytest -q integrations/project_airsim/tests
```

The command prints `13 passed`. The tests cover three areas:

- The NumPy step against closed formulas: free fall, hover, drag force, torque signs.
- The stored results against the statements of this file.
- A flight of 1.5 s against the real runtime, with a limit of 1 mm. The test skips itself without the build.

| Scope | Value |
|---|---|
| Runtime | Built from the submodule (source of 2026-12-24), Release mode, clang 18 |
| Blocks | Release 1.1.0 of 2026-09-24, Unreal Engine 5.7 |
| Vehicle | `robot_quadrotor_fastphysics.jsonc` of the upstream examples |
| Not covered | Ground contact, wind, wheels and wings, JSBSim, PX4, LiDAR and radar |

The measured speeds depend on the CPU and on the load of the machine.

### Neighbors in this repository

| Neighbor | Relation |
|---|---|
| [`integrations/drone_mujoco/rl`](../drone_mujoco/rl/README.md) | A drone policy in MuJoCo. Its physics runs on the GPU in parallel. |
| [`integrations/drone_mujoco/perception`](../drone_mujoco/perception/README.md) | Finds gates in camera images. It can use the depth images of Blocks. |
| [`integrations/stereo_vo`](../stereo_vo/README.md) | Visual odometry. The pose shift of section 8.2 matters there. |
