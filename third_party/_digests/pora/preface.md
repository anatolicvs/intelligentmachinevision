# Preface

Source: <https://porabook.com/book/preface/>. Front matter, before Part I.
Notebook folder: none.

## Core Idea

The preface defines robot autonomy and gives the structure of the book.
Robot autonomy is the capacity to perceive the environment and act toward a goal without direct human guidance.
Keep one mental model: the See-Think-Act cycle. Perception feeds estimation and decisions. Decisions feed motion. Motion changes the next observation.
A real stack is not one loop. It is a graph of components that run at different rates.
End-to-end models blur the three stages, but each function must still exist.

## Chapter Map

```mermaid
flowchart LR
    A[What is robot autonomy] --> B[Autonomy, automation, embodied AI]
    B --> C[See-Think-Act cycle]
    C --> D[Stack as a graph of asynchronous components]
    D --> E[Communication through ROS: Robot Autonomy Software chapter]
    C --> F[Part I Act: motion planning and control]
    C --> G[Part II See: perception]
    C --> H[Part III Think: localization and mapping]
    C --> I[Part IV Think: decision making]
    I --> J[Prospects chapter]
```

| Section | What it establishes |
|---|---|
| What is robot autonomy? | Autonomous robots are between fixed industrial automation and general artificial agents. |
| Autonomy vs. automation vs. AI | Automation structures the environment. Autonomy makes decisions in weakly structured environments. |
| How is robot autonomy achieved? | The See-Think-Act cycle and its implementation as an asynchronous graph. |
| Learning objectives | Theory, algorithms and practice of the autonomy stack. |
| Structure of the book | Software chapter, four parts, Prospects chapter, notebooks and exercises. |

## Key Results

The preface has no equations. Its results are definitions.

| Name | Definition from the preface | When to use it |
|---|---|---|
| Robot autonomy | Perceive the environment and act toward objectives without direct external guidance. | To decide if a system is autonomous or only automated. |
| Automation | Reduce human involvement in tasks. It often structures the environment to remove decisions. | For a fixed, engineered workspace. |
| Embodied (physical) AI | Intelligence grounded in a body that interacts with the world. | For learned, end-to-end systems. |
| End-to-end design | One model maps sensor inputs to actions. The module boundaries blur. | To classify a vision policy or a VLA model. |
| VLA model | A vision-language-action model. It joins multimodal inputs with action generation. | To place SmolVLA and Pi0.5. |
| World model | A model that predicts the future evolution of the environment from sensor data. | See `prospects.md`. |
| See | Process raw sensor signals into local semantic and geometric observations. | Part II. |
| Think | Integrate observations over time into a global estimate. Then select behaviors. | Parts III and IV. |
| Act | Translate decisions into feasible trajectories. Execute them with closed-loop control. | Part I. |

Example rates from the quadrotor example:

| Component | Rate |
|---|---|
| Object detection and tracking | about 30 Hz |
| 3D map update | about 2 Hz |
| Trajectory planner | about 10 Hz |
| Flight controller | about 200 Hz |
| Inertial measurements | up to 1000 Hz |

Book structure: Part I is Act, Part II is See, Part III and Part IV are Think.
The book starts with Act on purpose. Motion is the final outcome of autonomy.

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| Classical automation | The workspace is engineered with the robot. Variations are anticipated at design time. | A situation without a predefined response needs a human supervisor. |
| See-Think-Act as one sequential loop | All stages run at one rate. | Real components run asynchronously at different rates. The loop model hides this. |
| End-to-end models | One model can replace the modules. | The functions do not disappear. The robot still needs each capability. |
| The book's exercises | The preface says the exercises use ROS for communication. | Judgment: `third_party/pora-exercises` imports no ROS package. The notebooks run without ROS. |

## Use in Our Project

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| See | The wrist camera and the overhead camera. The CNN of `PickCubeVisionRslRlOnPolicyRunnerCfg`. | Check the camera calibration and image crop before each real run. |
| Think | The policy network. No localization or map: the arm has a fixed base. | Skip Part III for the arm. Read it later for a mobile base. |
| Act | Joint position targets to the Feetech servos. The servo position loop is the feedback controller. | Read Part I for the servo model. It sets the actuator gap in sim-to-real. |
| End-to-end design | `SO101PickCubeVision` maps pixels and joint angles to joint targets. ACT and SmolVLA do the same. | Use `SO101PickCube` (state input) as the modular baseline for each vision result. |
| Components at different rates | Camera frames at 30 FPS (Physical AI Studio docs). Control rate from `--control_freq_hz` in `so101/deploy/run.py`. | Measure the real loop time. Compare it with the control step of the simulation. |
| VLA model | SmolVLA and Pi0.5 in `third_party/physical-ai-studio`. | Stage 8 of the learning path in `NAVIGATION.md`. |
| ROS as the communication layer | Not used directly. See `software.md`. | Use the playground and LeRobot run loops. |
| Learning by doing | `third_party/pora-exercises`, 40 notebooks. | Follow the order in `third_party/_digests/pora-exercises.md`. |

## Exercises

| Notebook or script in `third_party/pora-exercises` | What it trains | Suggested order |
|---|---|---|
| None for the preface. The repository root `README.md` gives the setup. | Nothing. | Read before stage 1 of the learning path. |

Self-check questions:

1. What separates autonomy from automation?
   Autonomy puts the emphasis on active decision making under weak assumptions about the environment.
2. What does each stage of See-Think-Act produce?
   See: local observations. Think: a global estimate and a decision. Act: trajectories and control commands.
3. Why is the stack a graph and not one loop?
   Components run asynchronously at different rates and exchange the newest data.
4. Which parts of the book cover Think?
   Part III (localization and mapping) and Part IV (decision making).

## Further Reading

The preface recommends no papers. It names two resources:

1. Notebooks and exercises: <https://github.com/StanfordASL/pora-exercises.git>
2. Book website with teaching materials: <https://porabook.com/>
