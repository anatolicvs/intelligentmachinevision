# Prospects

Source: <https://porabook.com/book/prospects/>. Closing chapter, after Part IV.
Notebook folder: none.

## Core Idea

The chapter looks back at the See-Think-Act cycle and forward at three research trends.
The field moves from modular stacks to end-to-end models that learn the full cycle as one process.
Keep one mental model: the modular view does not disappear. It becomes the baseline, the safety layer and the debugging lens.
The three trends are foundation models, simulation and physical AI safety.
The chapter names simulation as a central substrate for training and evaluation. It gives no sim-to-real method.

## Chapter Map

```mermaid
flowchart TD
    A[Review: See, Think, Act] --> B[From modular pipelines to end-to-end autonomy]
    B --> C[Classical modules stay: baseline, safety layer, fallback, data and evaluation tools]
    B --> D[The road ahead]
    D --> E[Foundation models: broad priors, multimodal, language interface]
    E --> E1[VLA models]
    E --> E2[Reasoning models]
    E --> E3[World models: predict, imagine, generate data]
    D --> F[Simulation and closing the gap to reality]
    D --> G[Physical AI safety]
    E3 --> F
    F --> G
```

| Section | What it establishes |
|---|---|
| A journey through the landscape | One paragraph for each stage of See-Think-Act and the parts that cover it. |
| From modular pipelines to end-to-end autonomy | Why end-to-end learning grows. Why the classical material stays relevant. |
| Foundation models | Definition, three properties, VLA models, reasoning models, world models. |
| Simulation and closing the gap to reality | Simulation fidelity grows. Generative simulation complements physics simulators. |
| Physical AI safety | Learned models fail outside their training distribution. Safety needs a full-pipeline view. |

## Key Results

The chapter has no equations. Its results are definitions and claims.

| Name | What the chapter says | When to use it |
|---|---|---|
| End-to-end autonomy | Data-driven systems blur or collapse the borders between perception, estimation, planning and control. | To describe a pixel-to-action policy. |
| Enablers of end-to-end learning | Large datasets, realistic simulation, large compute. | To judge if a task is ready for it. |
| Role of classical modules | Strong baselines. Safety layers, fallbacks and constraint enforcement around learned policies. | In each deployment of a learned policy. |
| Data-centric challenges | Datasets, labels, simulation environments, metrics and benchmarks become more critical. | When results depend more on data than on the model. |
| Foundation model (Bommasani et al., 2021) | A model trained on broad data, generally with self-supervision at scale, that adapts to many downstream tasks. | The term names a class of models, not an architecture. |
| Three properties | Broad priors about the world. Multimodal inputs. A language interface between human and robot. | Reasons to start from a pretrained model. |
| VLA model | It couples vision and language representations to action outputs. Pretrained on vision and language, fine-tuned on robot data. | Language-conditioned manipulation. |
| Reasoning model | It computes an explicit intermediate deliberation before it commits to an action. | Complex or safety-critical situations. |
| Reasoning challenge | The reasoning must agree with geometry, dynamics and the executed action. | To detect explanations that are only a narrative. |
| World model | It learns how the world evolves from images, video and depth. | Planning by evaluation of imagined futures. Synthetic data for rare cases. |
| Forms of world models | Prediction of future video frames. Prediction in a compact latent space. Structured object and causal representations. | The best form is an open research question. |
| Data bottleneck | Robot interaction data is expensive, embodiment-specific and small. Video data is abundant. | The reason for world models and pretraining. |
| Simulation | Physics engines, high-fidelity rendering, differentiable simulators and synthetic data improve. | Large-scale training, evaluation and red-teaming. |
| Physical AI safety | Learned models hallucinate and extrapolate poorly outside the training distribution. | Combine learning with control-theoretic guarantees and stress tests. |

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| End-to-end learning | Enough data, simulation and compute exist for the task. | Without them, a modular stack stays the better baseline. |
| Foundation models in robots | Broad pretraining transfers to the robot. | Robot data is embodiment-specific. Fine-tuning data is still necessary. |
| Reasoning models | The text reasoning matches the executed action. | A mismatch makes the reasoning a post-hoc narrative. |
| World models | The learned prediction is accurate enough to plan with. | The correct form is an open question. See also the model-error limits in `reinforcement-learning.md`. |
| Learned policies in general | Deployment inputs are close to the training distribution. | Hallucination and poor extrapolation have physical consequences. |
| Simulation | Fidelity is high enough for the task. | The chapter names the gap to reality but gives no procedure to close it. |

## Use in Our Project

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Simulation as training substrate | MuJoCo Warp with 8192 worlds in `third_party/mujoco_playground`. | Stage 7 of the learning path: `slurms/playground_rl.sh` with `SO101PickCube`. |
| Closing the gap to reality | Not covered as a method in this chapter. Our method is in `NAVIGATION.md`, section "Sim-to-real method". | Read `mujoco_playground/docs/sim2real.rst` and `sysid.rst` for stage 10. Do not expect it from this chapter. |
| Classical modules as baseline | `SO101PickCube` with state input is the baseline for `SO101PickCubeVision`. A PD or IK controller from `robot_control_mdps` is a second baseline. | Report each learned result next to one classical or state-based result. |
| Classical modules as safety layer | No explicit safety layer in the repositories. | Judgment: add joint limits, a speed limit and a stop state before `--mode=real`. See `finite-state-machines.md`. |
| Evaluation and benchmarks | `physicalai benchmark` (PushT, LIBERO, RoboCasa). `RoboLab` and `RoboDojo` digests. `Metrics/success` in TensorBoard. | Fix the evaluation protocol first: number of episodes, seeds, success definition. |
| VLA model | SmolVLA and Pi0.5 in `third_party/physical-ai-studio`. | Stage 8: fine-tune SmolVLA on your teleoperated episodes. Compare it with ACT. |
| Language interface | The task text of a LeRobot episode. | Write one clear task sentence for each task. |
| World model | The `xmimic` digest names a world model for G1 motion tracking. Not used for the SO-101. | Read it in stage 11. |
| Synthetic data and generative simulation | Vision randomization in `SO101PickCubeVision`. Gaussian-splat scenes: `VLSplat`, Isaac Sim NuRec. | Randomize colors, camera pose and light first. Add splat scenes if the camera gap stays. |
| Training-distribution limit | Domain randomization ranges in `pick_cube/so101/task.py`. | Measure the real friction, delay and camera pose. Check that each value is inside its range. |
| Reasoning models | Not used directly. | Useful for long multi-step tasks with a larger VLA. |

## Exercises

| Notebook or script in `third_party/pora-exercises` | What it trains | Suggested order |
|---|---|---|
| None. The chapter has no exercise. | Nothing. | Read after stage 8. |

Self-check questions:

1. How does the chapter define a foundation model?
   A model trained on broad data, generally with self-supervision at scale, that adapts to many downstream tasks.
2. Which three properties make foundation models relevant for robots?
   Broad priors about the world, multimodal inputs, and a language interface for human-robot interaction.
3. What can a world model do for a robot?
   It predicts and imagines futures for planning. It generates synthetic data for rare cases.
4. Where do classical algorithms stay in an end-to-end system?
   As baselines, safety layers, fallback strategies and constraint enforcement.
5. Why is safety harder with learned components?
   They hallucinate and extrapolate poorly outside the training distribution. Failures have physical consequences.

## Further Reading

1. Bommasani et al. (2021). The source of the foundation model definition.
2. NVIDIA Halos. A platform for end-to-end safety validation of autonomous systems.

The chapter cites 21 more works on LLMs, VLA models, world models, simulation and safety by number only.
The local copy has no reference list. Open the chapter page for the full list.
