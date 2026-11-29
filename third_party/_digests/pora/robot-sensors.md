# Introduction to Robot Sensors

Source: <https://porabook.com/book/robot-sensors/>. Book part: perception, chapter 5. Notebook folder: none (`pora-exercises` has no `ch05`).

## Core Idea

A robot must select sensors and know how much to trust each measurement.
The chapter gives a vocabulary for that decision: sensor class, design metric, in situ metric, error type.
Keep one mental model: each measurement is the true value plus a systematic error plus a random error.
Calibration removes the systematic error. A probability distribution describes the random error.
The usual distribution is zero-mean, symmetric and unimodal. The chapter warns that real sensors break this assumption.

## Chapter Map

```mermaid
flowchart TD
    A[5.1 Sensor classes] --> B[5.2 Sensor performance]
    B --> B1[5.2.1 Design metrics: dynamic range, resolution, linearity, bandwidth]
    B --> B2[5.2.2 In situ metrics: sensitivity, error, accuracy, precision]
    B2 --> C[5.3 Systematic and random errors]
    C --> C1[Calibration corrects systematic errors]
    C --> C2[Probability distribution models random errors]
    A --> D[5.4 Common sensors]
    D --> D1[Proprioceptive: encoder, IMU, heading sensor]
    D --> D2[Exteroceptive: active ranging, beacon, vision sensor]
    C --> D
    D2 --> E[Chapters 6 to 10: cameras and vision]
```

| Section | What it establishes |
|---|---|
| 5.1 Sensor Classifications | Two axes: proprioceptive or exteroceptive, passive or active. |
| 5.2.1 Design Specification Metrics | Metrics that a laboratory can measure: dynamic range, resolution, linearity, bandwidth. |
| 5.2.2 In Situ Performance Metrics | Metrics that depend on the environment: sensitivity, cross-sensitivity, error, accuracy, precision. |
| 5.3 Sensor Errors and Uncertainty Modeling | Systematic error against random error. Error analysis. Distribution assumptions and their limits. |
| 5.4.1 Proprioceptive Sensors | Encoders, IMU and drift, heading sensors. |
| 5.4.2 Exteroceptive Sensors | Time-of-flight and geometric active ranging, beacons, vision sensors. |
| 5.5 Summary | The rest of the book part uses vision sensors only. |

## Key Results

### Definitions

| Term | Definition in the chapter |
|---|---|
| Proprioceptive sensor | Measures values internal to the robot: motor speed, joint angle, battery voltage. |
| Exteroceptive sensor | Acquires information from the environment: distance, light intensity, sound amplitude. |
| Passive sensor | Measures ambient energy that enters the sensor. Example: a camera. |
| Active sensor | Emits energy and measures the reaction. Examples: ultrasonic sensor, lidar, radar. |
| Resolution | The minimum difference between two values that the sensor can detect. |
| Linearity | States if the output depends linearly on the input. |
| Bandwidth | The rate of measurements, in Hz. |
| Sensitivity | The ratio of output change to input change. |
| Cross-sensitivity | Sensitivity to environment parameters that are unrelated to the target quantity. |
| Precision | The reproducibility of the sensor results. Precision is not accuracy. |
| Systematic error | Deterministic, thus reproducible and predictable. A model can describe it. Calibration error is a common source. |
| Random error | Stochastic and unpredictable. No model predicts it. |
| Drift | The slow accumulation of errors over time in an IMU. |

### Dynamic range

The dynamic range compares the upper and the lower input limit of a sensor in normal operation.
A robot needs a sensor whose input span covers all values of its task.

```math
\text{DR} = \textcolor{#7d6cc4}{10 \log_{10}}(\textcolor{#7d6cc4}{r}) \; [\text{dB}]
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{10 \log_{10}} &\quad \textcolor{#7d6cc4}{\textbf{decibel scale}\text{: ten times the ratio adds 10 dB}}
\\ \textcolor{#7d6cc4}{r} &\quad \textcolor{#7d6cc4}{\textbf{input ratio}\text{: upper input limit over lower input limit}}
\end{aligned}
```

$`r`$ is the ratio between the upper limit and the lower limit of the sensor input.
Use it to compare the usable input span of two sensors. Check the absolute minimum range too.

### Error

The error compares one measurement of a sensor with the true value.
Error analysis uses it to decide how much to trust a sensor.

```math
\textcolor{#bd601c}{e} := \textcolor{#168874}{m} - \textcolor{#3078db}{v}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{e} &\quad \textcolor{#bd601c}{\textbf{error}\text{: positive when the sensor reads too high}}
\\ \textcolor{#168874}{m} &\quad \textcolor{#168874}{\textbf{measured value}\text{: the output of the sensor}}
\\ \textcolor{#3078db}{v} &\quad \textcolor{#3078db}{\textbf{true value}\text{: the real quantity, often hard to get}}
\end{aligned}
```

$`m`$ is the measured value. $`v`$ is the true value.
Use it to quantify one measurement in one operating context.

### Accuracy

The accuracy rates how close a measurement comes to the true value, as a proportion.
A robot designer uses it to compare sensors.

```math
a := 1 - \frac{\textcolor{#bd601c}{|m - v|}}{\textcolor{#3078db}{v}}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{|m - v|} &\quad \textcolor{#bd601c}{\textbf{absolute error}\text{: the error without its sign}}
\\ \textcolor{#3078db}{v} &\quad \textcolor{#3078db}{\textbf{true value}\text{: scales the error to a proportion}}
\end{aligned}
```

A small error gives a high accuracy. The true value $`v`$ is often hard or impossible to get.
Use it to state conformity as a proportion, for example 97.5 %.

### Time-of-flight range

A time-of-flight sensor emits a wave and measures the time until the reflection returns.
A robot uses these direct distances for localization and for maps of the environment.

```math
d = \frac{\textcolor{#7d6cc4}{c}\,\textcolor{#168874}{t}}{\textcolor{#7d6cc4}{2}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{c} &\quad \textcolor{#7d6cc4}{\textbf{wave speed}\text{: speed of sound or of light}}
\\ \textcolor{#168874}{t} &\quad \textcolor{#168874}{\textbf{round-trip time}\text{: measured from emission to return}}
\\ \textcolor{#7d6cc4}{2} &\quad \textcolor{#7d6cc4}{\textbf{two-way path}\text{: the wave covers the distance twice}}
\end{aligned}
```

$`d`$ is the distance to the target. $`c`$ is the wave propagation speed. $`t`$ is the round-trip time.
Use it for ultrasonic sensors, lidar and time-of-flight depth cameras.

### IMU integration (Figure 5.1)

1. Integrate the gyroscope data. The result is the orientation.
2. Read the acceleration on each of the three axes.
3. Transform the acceleration into the local navigation frame with the orientation estimate.
4. Subtract the gravity vector.
5. Integrate the acceleration. The result is the velocity. This step needs the initial velocity.
6. Integrate the velocity. The result is the position. This step needs the initial position.

Use it to see why drift grows: an error in one step corrupts every later step.

### Error analysis (Section 5.3)

1. Identify all sources of systematic error.
2. Model the random errors with a probability distribution.
3. Assess the cumulative effect of the errors on the sensor output.

Use it before you trust a sensor in a control loop.

### Geometric active ranging

| Sensor | Principle |
|---|---|
| Optical triangulation (1D) | A collimated beam hits the target. A lens projects the reflection onto a position-sensitive device. |
| Structured light (2D or 3D) | A projector sends a known pattern. A receiver sees the reflection. Triangulation gives the range. |

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| Random error model | Zero mean, symmetric, unimodal distribution. | A sonar with coherent reflections over-estimates distance. The true distribution is bimodal and asymmetric. |
| Split of systematic and random error | The operating environment is fixed. | The environment changes when the robot moves. The two error types blur. |
| Laboratory design metrics | Laboratory values extrapolate to deployment. | In situ metrics depend on the environment. A laboratory cannot characterize them. |
| Optical encoder | Perfect accuracy. Downstream errors are much larger. | The encoder bandwidth is too low for the shaft speed. The counter then misses pulses. |
| IMU integration | Known initial velocity and position. | Gyroscope drift gives a wrong gravity cancellation. Velocity and position then drift. |
| Compass | The magnetic field is the field of the Earth. | Ferrous building materials disturb it indoors. The cross-sensitivity makes the sensor useless. |
| Time-of-flight ranging | Exact arrival time, narrow beam, cooperative target. | Timing error, beam dispersal, target interaction and motion of robot or target lower the quality. |
| Optical rangefinder | The target is beyond the minimum range. | The sensor gives spurious data below the minimum range. |
| Passive camera | Good ambient light. | Poor light gives poor images. |
| High sensitivity | Input noise is low. | The sensor amplifies the input noise. |

## Use in Our Project

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Proprioceptive sensor, encoder | Feetech STS3215 servo position readout. `mujoco_playground/robots/so101/real/device.py` reads it. | Judgment: do not assume perfect accuracy. Backlash sits after the encoder. |
| Systematic error and calibration | `mujoco_playground/robots/so101/real/get_calibration.py`. Sensor bias randomization in `SO101PickCubeVision`. | Run the joint calibration before each recording session. Keep the bias randomization on. |
| Random error model | Observation noise terms in the playground task config (`pick_cube/so101/task.py`). | Judgment: log a still arm for 60 s. Compare the joint noise histogram with the simulated noise. |
| Bandwidth | `cfg.sim.control_timestep = 0.1` (10 Hz) in `so101_pick_cube_pixels_env`. `CAMERA_FPS = 30` in `real/constant.py`. | Check that the real camera delivers a fresh frame in each 100 ms control step. |
| Dynamic range, passive sensor | Two USB cameras, wrist and overhead. Light randomization (`light_diffuse`, `light_pos`) in the vision task. | Fix exposure and white balance on both cameras. Judgment: auto-exposure adds a cross-sensitivity to light. |
| Exteroceptive sensor needs interpretation | The policy consumes the 64 x 64 wrist image directly. | No separate interpretation stage exists in `SO101PickCubeVision`. Add one only for success checks. |
| Structured light, time-of-flight, stereo infrared | Not used directly. The purchase list has a later depth camera (RealSense). | Read chapter 6 section 6.3 before you buy it. |
| IMU, drift | Not used directly. The SO-101 has no IMU. | Useful for the legged repositories (`xsoma`, `mjlab-agility`) and visual-inertial SLAM. |
| Compass, GNSS, beacons | Not used directly. | Useful for mobile robots outdoors. Motion capture is the indoor ground-truth variant. |
| Error analysis | Sim-to-real method in `NAVIGATION.md`, step "Compare real and simulated logs joint by joint". | Judgment: write one table per sensor: systematic sources, random model, effect on the policy input. |

Links to perception packages:

| Package | Link to this chapter |
|---|---|
| `examples-monorepo` `simplecv` | Logs camera streams to Rerun. Use it to inspect frame rate and exposure of both cameras. |
| `examples-monorepo` `monoprior` | Estimates metric depth from a passive camera. It replaces an active ranging sensor at lower accuracy (Judgment). |
| `VLSplat` | Needs posed RGB images only. No active sensor is necessary. |

## Exercises

| Notebook or script | What it trains | Suggested order |
|---|---|---|
| None for this chapter | `third_party/pora-exercises` has no `ch05` folder. | Go to `ch06/exercises/camera_extrinsics.ipynb` next. |
| `ch12/exercises/kalman_filter.ipynb` (related) | A Gaussian model of random sensor error in a filter. | Do it in stage 5 of the learning path. |

Self-check questions:

| Question | Answer from the chapter |
|---|---|
| What is the difference between accuracy and precision? | Accuracy is conformity to the true value. Precision is reproducibility of the results. |
| Why is high sensitivity often not wanted? | The sensor amplifies noise on the input. |
| Which error type can calibration correct? | Systematic error. It is deterministic and thus predictable. |
| Why does an IMU position estimate drift? | Gyroscope error corrupts the gravity cancellation. Two integrations then accumulate the acceleration error. |
| Why is electromagnetic time-of-flight hard to build? | The round-trip time is nanoseconds for distances of meters. |

## Further Reading

| Reference | Why the chapter recommends it |
|---|---|
| Siegwart, Nourbakhsh, Scaramuzza (2011), "Introduction to Autonomous Mobile Robots" | A comprehensive overview of sensor types and their applications. |
| Dudek and Jenkin (2008) | Details of robotic sensors. |
