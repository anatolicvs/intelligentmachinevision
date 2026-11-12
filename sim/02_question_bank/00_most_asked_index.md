# Most Asked First: Cross-Topic Study Order

*Updated 2026-09-10. Every question bank in this folder was simplified into plain language and re-ordered by how often each question is asked. This page is the entry point.*

**Interactive version:** open [`../05_interview_field_guide.html`](../05_interview_field_guide.html) in a browser (search, flashcard drill, 14 diagrams, glossary tooltips, progress tracking).

## How to answer any technical question

1. **Answer first.** One plain sentence that directly answers the question. No warm-up.
2. **Explain why.** The mechanism in two or three sentences: what causes what.
3. **Put a number on it.** A result, a formula, or a figure you can defend ("16/20 is 58-92%").
4. **Name the trade-off.** What it costs, when it breaks, or what you'd check next.

## Frequency tags

| Tag | Meaning | Count |
|---|---|---|
| 🔥🔥🔥 Asked constantly | Shows up in most robotics/ML loops or was reported verbatim at robot-learning companies. | 57 |
| 🔥🔥 Common | Regularly asked for robot-learning roles; expect several of these. | 103 |
| 🔥 Deep cut | Role-specific or senior/staff depth. Rarer, but it's what separates strong candidates. | 24 |

## Banks at a glance

| Bank | Questions | 🔥🔥🔥 | 🔥🔥 | 🔥 | New in this update |
|---|---|---|---|---|---|
| [Imitation Learning & Vision-Language-Action Models](01_imitation_learning_and_vla.md) | 14 | 4 | 8 | 2 | 2 |
| [Reinforcement Learning for Robotics](02_reinforcement_learning.md) | 16 | 7 | 7 | 2 | 1 |
| [Data Collection Systems and Pipelines](03_data_collection_and_pipelines.md) | 15 | 2 | 12 | 1 | 0 |
| [Data Valuation and Curation](04_data_valuation_and_curation.md) | 15 | 1 | 8 | 6 | 0 |
| [Simulation, Synthetic Data & Sim-to-Real](05_simulation_and_synthetic_data.md) | 14 | 3 | 6 | 5 | 1 |
| [Evaluation and Deployment](06_evaluation_and_deployment.md) | 14 | 6 | 7 | 1 | 1 |
| [System Design Cases: the Data-to-Model Pipeline](07_system_design_cases.md) | 6 | 2 | 4 | 0 | 0 |
| [Behavioral and Leadership](08_behavioral_and_leadership.md) | 15 | 7 | 8 | 0 | 1 |
| [Production Python and Software Engineering](09_python_and_software_engineering.md) | 29 | 6 | 18 | 5 | 6 |
| [Robot Control Fundamentals](10_robot_control_fundamentals.md) | 17 | 5 | 10 | 2 | 3 |
| [ML and Deep Learning Basics](11_ml_and_deep_learning_basics.md) | 13 | 8 | 5 | 0 | 13 |
| [Computer Vision and Perception](12_computer_vision_and_perception.md) | 16 | 6 | 10 | 0 | 16 |

## Study these first: all 🔥🔥🔥 questions

**Imitation Learning & Vision-Language-Action Models**

- [Q1](01_imitation_learning_and_vla.md#q1) Behavior cloning drifts at test time. Why, and what does DAgger fix (and not fix)? *(Skild AI)*
- [Q2](01_imitation_learning_and_vla.md#q2) What does action chunking buy you, what does it cost, and is open-loop chunk execution realistic? *(Figure AI)*
- [Q4](01_imitation_learning_and_vla.md#q4) Draw a pi0 / GR00T-style VLA. Where do the parameters live, and why is it split that way?
- [Q13](01_imitation_learning_and_vla.md#q13) You have 10,000 hours of teleop data and 100 hours of real autonomous rollouts. How do you train one policy? *(Skild AI)*

**Reinforcement Learning for Robotics**

- [Q3](02_reinforcement_learning.md#q3) Why does DQN need a replay buffer and a target network? What breaks without each? What's the deadly triad? *(RL engineer lists)*
- [Q5](02_reinforcement_learning.md#q5) Derive the policy gradient. How do you reduce its variance?
- [Q7](02_reinforcement_learning.md#q7) Write PPO's clipped objective. Why does it need both min and clip? *(RL engineer lists)*
- [Q9](02_reinforcement_learning.md#q9) Explain SAC end to end. Why learn the temperature, and what target entropy for a 6-DoF arm?
- [Q11](02_reinforcement_learning.md#q11) On-policy vs off-policy: what's the real trade-off? SAC or PPO for a real robot? *(RL engineer lists)*
- [Q13](02_reinforcement_learning.md#q13) Train a manipulation policy from scratch in a GPU-parallel simulator. Algorithm, reward, randomization, validation?
- [Q16](02_reinforcement_learning.md#q16) The reward is sparse and the robot never stumbles into success. What do you try before reward shaping? *(Skild AI)*

**Data Collection Systems and Pipelines**

- [Q1](03_data_collection_and_pipelines.md#q1) Design a teleoperation system for a 7-DoF arm doing precision assembly. Which device, and what do you log? *(Figure, 1X, BD guides)*
- [Q8](03_data_collection_and_pipelines.md#q8) An episode fails. Delete it or keep it?

**Data Valuation and Curation**

- [Q10](04_data_valuation_and_curation.md#q10) "Diversity beats volume": state the data scaling law for imitation learning, with numbers.

**Simulation, Synthetic Data & Sim-to-Real**

- [Q3](05_simulation_and_synthetic_data.md#q3) Define domain randomization mathematically. What does it approximate, and what does it cost? *(Skild AI)*
- [Q10](05_simulation_and_synthetic_data.md#q10) Locomotion sim-to-real is largely solved. Why is contact-rich precision assembly so much harder?
- [Q14](05_simulation_and_synthetic_data.md#q14) Your sim-trained policy fails on the real robot (e.g. a quadruped on ice it never saw). Where does sim-to-real break first, and what do you change? *(Skild AI · Figure · 1X · BD)*

**Evaluation and Deployment**

- [Q1](06_evaluation_and_deployment.md#q1) Two policies: 16/20 vs 13/20 successes. Is the first one better?
- [Q2](06_evaluation_and_deployment.md#q2) Design a real-world evaluation protocol that can't be gamed by your own training choices. *(NVIDIA)*
- [Q7](06_evaluation_and_deployment.md#q7) The control loop runs at 30 Hz but the model takes 120 ms. How do you make it work? *(NVIDIA (Jetson latency))*
- [Q10](06_evaluation_and_deployment.md#q10) Edge vs remote inference for robots: how do you decide? *(MLOps lists)*
- [Q11](06_evaluation_and_deployment.md#q11) Describe your safety layering for a learned policy on a collaborative arm doing assembly.
- [Q13](06_evaluation_and_deployment.md#q13) Design a canary rollout across a fleet of assembly cells. What must a model-registry entry contain for safe rollback? *(MLOps lists)*

**System Design Cases: the Data-to-Model Pipeline**

- [Case 1](07_system_design_cases.md#case1) Design the full data-to-model pipeline for a VLA doing connector insertion on torque-sensing arms (10 cells now, 100 next year). *(JD core ask)*
- [Case 5](07_system_design_cases.md#case5) Design teleop and egocentric human data collection: 5,000 usable robot episodes per month, with QA good enough that training stops finding bad data. *(Figure, 1X, BD guides)*

**Behavioral and Leadership**

- [Q1](08_behavioral_and_leadership.md#q1) Walk me through a project you owned end to end, from data to deployment. What was the hardest decision? *(NVIDIA · Waymo)*
- [Q3](08_behavioral_and_leadership.md#q3) Tell me about a time you convinced someone to change their mind. *(Waymo)*
- [Q4](08_behavioral_and_leadership.md#q4) Describe a conflict with a partner team and how you resolved it. *(Waymo)*
- [Q5](08_behavioral_and_leadership.md#q5) Tell me about turning a research idea into something that shipped. *(NVIDIA)*
- [Q7](08_behavioral_and_leadership.md#q7) Your first hypothesis was wrong, or a collection decision hurt you later. How did you find out and fix it? *(NVIDIA)*
- [Q8](08_behavioral_and_leadership.md#q8) Tell me about pushing back on a request because the work wasn't ready. *(NVIDIA)*
- [Q12](08_behavioral_and_leadership.md#q12) Why Agile Robots, and why this role? *(Asked everywhere)*

**Production Python and Software Engineering**

- [LC11](09_python_and_software_engineering.md#lc11) Compute discounted returns for a reward sequence in one reverse pass, O(n). *(Skild AI)*
- [LC12](09_python_and_software_engineering.md#lc12) Implement batch normalization (forward, train and eval mode) in NumPy. *(Waymo · Apple)*
- [LC13](09_python_and_software_engineering.md#lc13) Implement a vectorized 2D convolution in NumPy, and count its parameters. *(Tesla · Meta)*
- [LC14](09_python_and_software_engineering.md#lc14) Implement scaled dot-product attention, with the backward pass. *(Tesla)*
- [LC15](09_python_and_software_engineering.md#lc15) Implement IoU and non-maximum suppression for boxes [x1, y1, x2, y2]. *(CV FAQ lists)*
- [LC16](09_python_and_software_engineering.md#lc16) Implement k-means clustering. *(Top-10 ML question)*

**Robot Control Fundamentals**

- [Q1](10_robot_control_fundamentals.md#q1) What is the manipulator Jacobian, and why do you need it for both IK and force control? *(Robotics FAQ lists)*
- [Q2](10_robot_control_fundamentals.md#q2) How does damped least squares IK work, and what does the damping term solve? *(Robotics FAQ lists)*
- [Q7](10_robot_control_fundamentals.md#q7) Explain PID control. What happens as you keep increasing Kp? What do Kd and Ki add? *(Robotics FAQ lists)*
- [Q10](10_robot_control_fundamentals.md#q10) Explain Cartesian impedance control and hybrid force/position control. Why do they matter for precision assembly?
- [Q14](10_robot_control_fundamentals.md#q14) What safety limits does a robot control stack need, and where do they live? *(Robotics FAQ lists)*

**ML and Deep Learning Basics**

- [Q1](11_ml_and_deep_learning_basics.md#q1) What is overfitting, how do you spot it, and how do you fix it? *(Top-10 ML question)*
- [Q2](11_ml_and_deep_learning_basics.md#q2) Explain the bias-variance trade-off. *(Top-10 ML question)*
- [Q3](11_ml_and_deep_learning_basics.md#q3) Explain gradient descent: batch vs mini-batch vs SGD, and what Adam adds. *(OpenAI · Snap)*
- [Q4](11_ml_and_deep_learning_basics.md#q4) How does batch normalization work? When would you use layer norm instead? *(Nvidia · Apple)*
- [Q5](11_ml_and_deep_learning_basics.md#q5) What are vanishing and exploding gradients, and how do you fix them? *(FAANG ML lists)*
- [Q6](11_ml_and_deep_learning_basics.md#q6) Explain attention and the transformer. Why divide by √d? *(Tesla (with backward))*
- [Q7](11_ml_and_deep_learning_basics.md#q7) Precision, recall, F1, ROC-AUC: when does each matter? *(Top ML lists)*
- [Q10](11_ml_and_deep_learning_basics.md#q10) Your model's accuracy is low. What do you do first? *(Pinterest)*

**Computer Vision and Perception**

- [Q1](12_computer_vision_and_perception.md#q1) How does a CNN work, and why are convolutions a good fit for images? *(Nvidia (top-10))*
- [Q2](12_computer_vision_and_perception.md#q2) One-stage vs two-stage object detectors: YOLO vs Faster R-CNN? *(CV FAQ lists)*
- [Q3](12_computer_vision_and_perception.md#q3) Explain IoU, non-maximum suppression, and mAP. *(CV FAQ lists)*
- [Q7](12_computer_vision_and_perception.md#q7) Explain the pinhole camera model. How do you calibrate a camera? *(Robotics perception lists)*
- [Q12](12_computer_vision_and_perception.md#q12) Explain the Kalman filter. When do you need an EKF, UKF, or particle filter? *(Robotics FAQ lists)*
- [Q15](12_computer_vision_and_perception.md#q15) Make a vision model run in real time on an edge GPU (e.g. a 22M-param ViT at 30 FPS in 50 ms). *(NVIDIA (ViT at 30 FPS))*

## What changed in this update

- All 184 questions rewritten in plain language with the same shape: 30-second answer, an everyday picture, key points with numbers, formula, what not to say, follow-ups.
- Each bank is ordered most-asked first; original question numbers are kept as IDs so the interview script's references still work.
- The original long-form answers and sources are preserved unchanged in [detailed/](detailed/).
- 44 questions added where the 2026 frequency sweep found gaps: two new banks ([ML & deep learning basics](11_ml_and_deep_learning_basics.md), [computer vision & perception](12_computer_vision_and_perception.md)), plus IL Q13-Q14, RL Q16, Sim Q14, Eval Q14, Behavioral Q15, Control Q15-Q17, and live coding LC11-LC16.
- 14 diagrams exported as SVG to [diagrams/](diagrams/) and embedded in the relevant answers.

## How the ranking was built

Frequency tags combine the harvested interview research ([../research_notes/02_interview_questions_harvested.md](../research_notes/02_interview_questions_harvested.md), questions reported at Skild AI, Waymo, NVIDIA, Tesla, Figure AI and others) with a 2026-09-10 sweep of 2026 interview lists for robotics, ML, deep learning, and computer vision. "Reported" on a question names where it was seen. Tiers are a judgment call from these sources, not a measured count.

- [Skild AI interview guide (techinterview.org)](https://www.techinterview.org/post/3233477142/skild-ai-interview-guide/)
- [Interviewing at Figure, 1X, Boston Dynamics, 2026 (techinterview.org)](https://www.techinterview.org/post/3233475397/interviewing-ai-robotics-companies-2026-figure-1x-boston-dynamics/)
- [Top ML interview questions (Exponent)](https://www.tryexponent.com/blog/top-machine-learning-interview-questions)
- [Top deep learning interview questions (Exponent)](https://www.tryexponent.com/blog/top-deep-learning-interview-questions)
- [NVIDIA ML engineer loop (interview101)](https://www.interview101.com/interviews/nvidia/machine-learning-engineer)
- [Waymo interview process (Exponent)](https://www.tryexponent.com/blog/waymo-interview-process)
- [RL engineer questions (index.dev)](https://www.index.dev/interview-questions/reinforcement-learning-engineer)
- [MLOps interview questions (DataCamp)](https://www.datacamp.com/blog/mlops-interview-questions)
- [40 robotics interview questions (MentorCruise)](https://mentorcruise.com/questions/robotics/)
- [40 computer vision interview questions (MentorCruise)](https://mentorcruise.com/questions/computervision/)
- [25 robotics engineer questions (Final Round AI)](https://www.finalroundai.com/blog/robotics-engineer-interview-questions)
- [ML robotics interview prep (GitHub)](https://github.com/BarisYazici/ml_robotics_interview_prep)
- [VLA robot data survey (Label Studio)](https://labelstud.io/blog/vla-robot-data-problem/)
