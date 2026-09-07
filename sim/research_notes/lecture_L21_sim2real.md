# Lecture digest: CMU 16-831 L21 "Robot Simulation and Sim2Real"

- Source: `/data/dust/user/oezkanay/src/ethz-course-2026/sim/materials/Lecture_21-Simulation_and_Sim2Real.pdf`
- Course: 16-831 Introduction to Robot Learning, Spring 2024, CMU Robotics Institute, instructor Guanya Shi (LeCAR lab). Topic group 8 "Specialized topics".
- Deck length: 42 slides (slide 42 is "Thank You"). Slide credits: "some slides are from 22F, 23F, Berkeley CS 285, and CMU 10-703".
- Reading method: all 42 slides were rendered as images and read; text was legible. Where an equation on a slide is only a figure fragment (RMA, DATT, CAJun) or where I add material that is not on the slide, the reconstruction is marked **[reconstructed]** or **[beyond deck]**. Facts about papers that go beyond what the slide shows are marked **[from memory of the paper, verify before quoting]**.
- Slide typos to be aware of: "intentia" = inertia (slide 20), "fraction" = friction (slide 34), "Joonho et al." = Joonho Lee et al. (slide 18).

---

## 1. Outline of the deck

| Slides | Section | Content |
|---|---|---|
| 1-5 | Front matter | Title (humanoid retargeting in sim + real-time whole-body teleoperation, human2humanoid.com), recording reminder, course structure, outline. |
| 6-13 | Robot simulators | Physics-based vs data-driven simulators, simulately.wiki taxonomy table, Isaac Gym, MuJoCo/MJX, PyBullet, Gazebo, simulators beyond robotics (games, medical, digital twins, Taichi). |
| 14-21 | Why sim2real is useful but hard | RL sample inefficiency (>10M interactions), four advantages of sim data, "Learning to Fly in Seconds" throughput numbers, free ground-truth labels + automatic terrain curriculum, parametric vs non-parametric mismatch. |
| 22-28 | Method 1: Domain randomization | Randomize `e` in `x_{t+1} = f(x_t, u_t, e)`, single robust policy `pi(x)`, Tobin et al. 2017 perception DR, Agile But Safe (ABS) DR table, DR vs data augmentation, Human2Humanoid (H2O) DR table. |
| 29-37 | Method 2: Learning to adapt | Adaptive policy `pi(x, e)`, privileged teacher -> student pipeline (IL), Learning by Cheating, Lee et al. quadruped locomotion (TCN student on proprioceptive history), variants where the student does not imitate actions: RMA (latent), ABS (rays), DATT (unknown dynamics via L1 adaptive control). |
| 38-41 | Method 3: Learning higher-level policies | Learn `pi_RL(x)` on top of a model-based controller `pi_m(x, pi_RL)`; CAJun: centroidal RL + QP-based MPC for ground reaction forces; advantages vs end-to-end RL. |
| 42 | Close | Thank you. |

The three methods are presented as a ladder of control-theoretic analogies: DR ~ robust control, learning to adapt ~ adaptive control (and both together ~ robust adaptive control), hierarchical policies ~ abstraction so that RL never has to close the loop on the mismatched low-level dynamics.

---

## 2. Key ideas slide-by-slide (condensed)

### Slides 6-13: Robot simulators
- **S6**: "Thanks to computer graphics and computational physics, there are many simulators." The lecture focuses on *physics-based* simulators, i.e. the simulation process is governed by *explicit* physical laws. Non-physics-based (data-driven) simulators exist too, e.g. OpenAI Sora (video generation shown: off-road car, pirate ships in a coffee cup).
- **S7-S8**: Simulator taxonomy from simulately.wiki (table columns: physics engine, rendering, sensors, dynamics, GPU-accelerated simulation, open source):
  - **Isaac Sim**: PhysX 5; rasterization + ray tracing; RGBD, Lidar, force/effort, IMU, contact, proximity; rigid/soft/cloth/fluid; GPU-accelerated yes; open source no.
  - **Isaac Gym**: PhysX 5, Flex; rasterization; RGBD, force, contact; rigid/soft/cloth; GPU yes; open source no.
  - **SAPIEN**: PhysX 5, Warp; rasterization + ray tracing; RGBD, force, contact; rigid/soft/fluid; GPU no; open source yes.
  - **PyBullet**: Bullet; rasterization; RGBD, force, IMU, tactile; rigid/soft/cloth; GPU no; open source yes.
  - **MuJoCo**: MuJoCo engine; rasterization; RGBD, force, IMU, tactile; rigid/soft/cloth; GPU yes (marked with a caveat symbol, i.e. via MJX); open source yes.
  - **CoppeliaSim**: MuJoCo/Bullet/ODE/Newton/Vortex; rasterization + ray tracing; RGBD, force, contact; rigid/soft/cloth; GPU no; open source yes.
  - **Gazebo**: Bullet/ODE/DART/Simbody; rasterization; RGBD, Lidar, force, IMU; rigid/soft/cloth; GPU no; open source yes.
- **S9 Isaac Gym**: end-to-end GPU accelerated; massive parallelization of thousands of environments (thumbnails: Ant, humanoid, Shadow-hand cube, quadruped, Franka, Ingenuity helicopter, etc.).
- **S10 MuJoCo** ("Multi-Joint dynamics with Contact"): free and open source; MuJoCo XLA (MJX) allows GPU/TPU acceleration; 11 MuJoCo tasks in Gym: Ant, Half Cheetah, Hopper, Humanoid Standup, Humanoid, Inverted Double Pendulum, Inverted Pendulum, Pusher, Reacher, Swimmer, Walker2D.
- **S11 PyBullet**: free, open source, Python.
- **S12 Gazebo**: interfaces nicely with ROS; C++.
- **S13 Beyond robotics**: simulators are also central to games/VR/AR/graphics, medical, manufacturing (digital twins); Taichi Lang shown (differentiable physics / MPM demos).

### Slides 14-21: Why sim2real is useful but challenging
- **S15**: Many robot learning algorithms, especially RL, are very sample inefficient. Illustration: rope manipulation loop `x_t -> pi(x_t; theta) -> a_t -> x_{t+1}, r_{t+1}`, objective `max_theta sum_{t=1}^T r_t`, needing "over 10,000,000 robot interactions".
- **S16**: Advantages of simulated data: (1) cheap, fast, scalable; (2) safe; (3) labeled (access to an "oracle"/ground truth); (4) avoids wear and tear of the robot.
- **S17** "Extremely fast and scalable" - *Learning to Fly in Seconds* (Eschmann, Albani, Loianno; RLtools): multirotor dynamics simulator on an NVIDIA T2000 laptop GPU attains **1284 million steps/s**; 64 blocks x 128 threads = **8192 environments** run **1,000,000 steps each**, kernel time **6380 ms**; at a **100 Hz** simulation frequency that is about **5 months of simulated flight per second**; about **6420x faster** than Flightmare (200,000 steps/s on a laptop). Policy trained for **18 s on a 2020 MacBook Pro (M1)**.
- **S18** "Get expensive labels for free": ground truth in PyBullet (segmentation, depth, optical flow, surface normals, object coordinates). Right panel: automatic terrain curriculum from Lee et al., *Learning quadrupedal locomotion over challenging terrain*, Science Robotics 2020 - parameterized terrains (hills: roughness/frequency/amplitude; steps: width/height; stairs: width/height); loop = randomly sample initial terrain parameters `<c_{T,0}, w_0>` -> propagate particles via random walk `c_{T,i-1} -> c_{T,i}` -> generate trajectories -> reward; the sim provides *privileged terrain information*.
- **S19**: "However, sim2real is never easy": hard to exactly replicate the real world; **non-parametric mismatches** (the simulator does not model some effects at all); **parametric mismatches** (the simulator uses different parameter values than reality).
- **S20-21** (recap of MBRL lectures): parametric = robot mass/inertia, friction, etc.; non-parametric = complex aerodynamics, fluid dynamics, tire dynamics. Dynamics written as `xdot = dx/dt = f(x, u)` (continuous) and `x_{t+1} = f(x_t, u_t)` (discrete). Examples: Go1 in sim vs on carpet; aerodynamics in wind (Neural-Fly); fluid dynamics (MIT van Rees lab); off-road vehicle dynamics (UW Racer team).

### Slides 22-28: Domain randomization (DR)
- **S23 key idea**: randomize `e` in `x_{t+1} = f(x_t, u_t, e)`; train a *single* RL policy `pi(x)` that works for *many* `e`; "an approximation of **robust control**". The original paper (Tobin, Fong, Ray, Schneider, Zaremba, Abbeel, *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World*) focused on perception: an object detector trained on hundreds of thousands of low-fidelity rendered images with random camera positions, lighting, object positions and non-realistic textures, then used in the real world with no additional training. Since then DR is used on all parts of the simulation: perception, dynamics, sensor input, delay, etc.
- **S24-25 ABS** (*Agile But Safe: Learning Collision-Free High-Speed Legged Locomotion*, He, Zhang, Xiao, He, Liu, Shi; Unitree Go1). Table II "Domain randomization settings for agile policy training":
  - Observation: illusion enabled; joint position noise U(-0.01, 0.01) rad; joint velocity noise U(-1.5, 1.5) rad/s; angular velocity noise U(-0.2, 0.2) rad/s; projected gravity noise U(-0.05, 0.05); log(ray distance) noise U(-0.2, 0.2).
  - Dynamics: ERFI-50 = 0.78 N m x difficulty level (external random force injection on joints); friction factor U(0.4, 1.1); added base mass U(-1.5, 1.5) kg; joint position biases U(-0.08, 0.08) rad.
  - Episode: length U(7.0, 9.0) s; initial position x = y = 0; initial yaw U(-pi, pi) rad; initial twist U(-0.5, 0.5) m/s or rad/s; goal x ~ U(1.5, 7.5) m, y ~ U(-2.0, 2.0) m; goal heading arctan2(y_goal, x_goal) + U(-0.3, 0.3) rad.
- **S26**: DR is related to, but different from, *data augmentation* in supervised learning. Data augmentation = augmenting a fixed labeled dataset (example in ABS: depth images -> ray-prediction network, augmented with horizontal flip, random erase, Gaussian blur, Gaussian noise). DR = randomizing the *generating process* (the MDP) that the policy is optimized against.
- **S27-28 H2O** (*Human2Humanoid*, He*, Luo*, Xiao, Zhang, Kitani, Liu, Shi; Unitree H1). DR table:
  - Dynamics randomization: friction U(0.2, 1.1); base CoM offset U(-0.1, 0.1) m; link mass U(0.7, 1.3) x default kg; P gain U(0.75, 1.25) x default; D gain U(0.75, 1.25) x default; torque RFI 0.1 x torque limit N m; control delay U(20, 60) ms.
  - External perturbation: push robot every 5 s with v_xy = 0.5 m/s.
  - Randomized terrain: flat, rough, low obstacles.
  - Fig. 7: the policy keeps balance under powerful kicking, for both stable and dynamic teleoperated motions (boxing glove, box handover, stroller, soccer balls).

### Slides 29-37: Learning to adapt
- **S30 key idea**: same randomized `e`, but train an *adaptive* policy `pi(x, e)` - "an approximation of **adaptive control**". Does not conflict with DR; doing both = robust adaptive control. Problem: `e` is usually *unknown* in the real world. Standard pipeline = **learning from a privileged teacher**: (1) sim: train teacher `pi(x, e)` with privileged information; (2) sim: student `pi_s(x, info available in the real world)` learns from `pi(x, e)`; (3) real: deploy `pi_s`. Phase 2 is an imitation learning problem (Lecture 6 of the course).
- **S31 Learning by Cheating** (Chen, Zhou, Koltun, Krähenbühl; driving in CARLA): Stage 1 a "privileged agent" that sees ground-truth state (traffic lights, other vehicles' pose/velocity) imitates the expert; Stage 2 a sensorimotor agent (camera input) imitates the privileged agent. Both stages are IL.
- **S32-34 Locomotion** (Lee et al. 2020, ANYmal on mud, snow, rubble, forest, stairs): privileged information = "almost everything available in sim" (contact states, contact forces, terrain profile, friction coefficient, disturbances); the student sees only *proprioceptive history* (IMU, joint angles...). Teacher is trained with RL (PPO) - unlike the driving example where the teacher was itself learned by IL. Architecture: teacher = privileged info `x_t` -> MLP encoder -> latent `l_t`; `(o_t, l_t)` -> MLP -> action `a_bar_t`. Student = proprioceptive history `H = (h_{t-1}, ..., h_{t-N})` -> TCN encoder -> `l_t`; the MLP action head is *copied* from the teacher; student trained to imitate. Proprioceptive measurements saved every 0.02 s (50 Hz).
- **S35 RMA** (*Rapid Motor Adaptation for Legged Robots*, Kumar, Fu, Pathak, Malik): the student does not have to learn in action space - RMA regresses in *latent space*. Phase 1: env factors `e_t` (mass, COM, friction, terrain height, motor strength) -> env factor encoder `mu` -> `z_t`; base policy `pi(x_t, a_{t-1}, z_t) -> a_t`. Phase 2: adaptation module `phi` maps the history `(x_{t-51}, a_{t-51}), ..., (x_{t-1}, a_{t-1})` to `z_hat_t`, trained by regression to `z_t`; base policy is frozen. Deploy with `z_hat_t`.
- **S36 ABS variant**: the student predicts *rays*: agile-policy rollouts in sim -> reach-avoid dataset -> reach-avoid value network; sim -> perception dataset (depth image, ray distances) -> ray-prediction network.
- **S37 DATT** (*Deep Adaptive Trajectory Tracking*, CoRL 2023 oral): the student predicts *unknown dynamics*. Quadrotor model `pdot = v`, `m vdot = m g + R e_3 f_Sigma + d`, `Rdot = R S(omega)`, `J omegadot = J omega x omega + tau` where `d` is the unknown disturbance. Architecture: reference trajectory `p^d_t ... p^d_{t+H}` rotated into the body frame (`R_t^T`) -> feedforward encoder `phi` -> feedforward embedding `h_t`; state `x_t`; feedback error in body frame; nominal model + **L1 adaptive control** -> disturbance estimate `d_hat_t`; all -> policy net `pi` -> desired `f_Sigma` and `omega` -> low-level controller. Plot compares L1-nonlinear baseline, L1-MPC, L1-DATT on a star-shaped trajectory (long-exposure photo of the real flight).

### Slides 38-41: Learning higher-level policies
- **S39**: Abstraction - learn higher-level policies, not low-level controllers, *because the low-level dynamics are very different between simulation and reality*. Block diagram: RL produces `pi_RL(x)`; a model-based controller consumes it: `pi_m(x, pi_RL)` -> robot.
- **S40 CAJun** (*Continuous Adaptive Jumping using a Learned Centroidal Controller*, Yang et al., CoRL 2023, Go1): high-level centroidal RL outputs desired base velocity, gait frequency, swing-leg residual trajectory (`p_s + p_r`); low-level MPC optimizes ground reaction forces (GRF) with a QP: `min_f ||qddot - qddot^ref||_U + ||f||_V` s.t. `qddot = A f + g`, `f_{i,z} = 0` (swing legs), `f_min <= f_{i,z} <= f_max`, `-mu f_{i,z} <= f_{i,x} <= mu f_{i,z}`, `-mu f_{i,z} <= f_{i,y} <= mu f_{i,z}` (friction cone, pyramid approximation).
- **S41**: Robust and adjustable continuous jumping. Advantages of CAJun over end-to-end RL: longer jumping distances, more robust, data efficient (**20 min training**), **little domain randomization**. Plot "Pronking distance vs payload": CAJun ~5.0 m and flat from 0 to +4 kg (approx 4.95 -> 5.08 m); E2E ~4.2 m at 0 kg decaying to ~3.9 m at +4 kg (values read off the plot).

---

## 3. Key equations and algorithms

Notation: state `x`, action/control `u` (the slides use `a` for policy output and `u` for control input interchangeably), environment/uncertainty parameter `e`, policy parameters `theta`.

### 3.1 Dynamics with an uncertainty parameter (slides 20, 23, 30)
```
continuous:  xdot = f(x, u)              discrete:  x_{t+1} = f(x_t, u_t)
with explicit environment parameters:    x_{t+1} = f(x_t, u_t, e)
```
- Parametric mismatch: `f` has the right structure but `e_sim != e_real` (mass, inertia, friction, motor gains, delays).
- Non-parametric mismatch: `f_sim` omits terms entirely, e.g. `f_real(x,u) = f_sim(x,u,e) + d(x,u)` with an unmodeled residual `d` (aerodynamics, fluids, tire/soil interaction, cable drag, backlash) **[reconstructed: the residual form is my formalization, the slide only names the categories]**.

### 3.2 RL objective and why simulation (slide 15)
```
max_theta  E_tau [ sum_{t=1}^T r_t ]     with  a_t = pi(x_t; theta),  x_{t+1} ~ f
```
Sample counts of 10^7 interactions are routine for model-free RL; at 10 Hz on a real robot that is ~12 days of nonstop interaction before failures, resets and hardware wear - hence simulation.

### 3.3 Domain randomization as robust control (slide 23) **[reconstructed]**
```
theta* = argmax_theta  E_{e ~ p(e)}  E_{tau ~ p(tau | theta, e)} [ sum_t gamma^t r_t ]
```
- The policy `pi_theta(x)` has *no access to e*; it must be good on average over `p(e)`. Classical robust control is worst-case, `max_theta min_{e in E} J(theta, e)`; DR as usually implemented optimizes the *expected* return over `p(e)`, which is why the slide calls it an *approximation* of robust control. Worst-case/adversarial DR variants push it toward the min-max form **[beyond deck]**.
- Practical rule: the support of `p(e)` must cover `e_real`; too narrow -> transfer fails, too wide -> a conservative, lower-performance policy (CAJun slide 41 lists "little domain randomization" as an advantage precisely because heavy DR costs performance).
- Sampling granularity: per episode (ABS/H2O tables), sometimes per step for noise terms (observation noise is resampled every step; friction/mass per episode) **[beyond deck, standard practice]**.

### 3.4 DR vs data augmentation (slide 26)
- Data augmentation: fixed dataset `D = {(o_i, y_i)}`, minimize `E_{(o,y) ~ D} E_{T ~ aug} L(g(T(o)), y)`. Labels do not change under `T`; it regularizes a *supervised* model.
- DR: the *MDP* is randomized; the resulting trajectories and rewards change with `e`; it regularizes a *policy* against dynamics/observation shift. Both can be combined (ABS augments depth images for the ray predictor and randomizes dynamics for the policy).

### 3.5 Learning to adapt = adaptive control (slide 30) **[reconstructed]**
```
theta* = argmax_theta  E_{e ~ p(e)}  E_tau [ sum_t gamma^t r_t ]   with  a_t = pi_theta(x_t, e)
```
Since `e` is unobserved at deployment, infer it (or a sufficient statistic) from what is observable: a history `H_t = (o_{t-N}, a_{t-N}, ..., o_{t-1}, a_{t-1})`. The identifiability assumption: `e` (or its effect on the dynamics) is recoverable from `H_t`.

**Privileged teacher -> student algorithm** (slides 30, 34) **[reconstructed pseudo-code]**
```
Phase 1 (sim, RL):
    sample e ~ p(e); roll out; update teacher pi_T(o_t, e_t) with PPO until converged.
Phase 2 (sim, IL / DAgger-style):
    init student pi_S(o_t, H_t; phi)  (TCN encoder over H_t, action head copied from teacher)
    repeat:
        sample e ~ p(e); roll out with the *student* (or a mixture with the teacher)
        record (o_t, H_t, e_t); label with teacher action a_bar_t = pi_T(o_t, e_t)
                                 and teacher latent l_bar_t = enc_T(e_t)
        update phi to minimize  ||pi_S(o_t, H_t) - a_bar_t||^2  (+ ||l_t - l_bar_t||^2)
Phase 3 (real): run pi_S on proprioception only.
```
- Why DAgger-style rollouts: if the student only sees teacher-generated states, covariate shift appears the moment its actions differ (exactly the hw3 Exercise 2 lesson). Lee et al. explicitly use a DAgger-like data aggregation **[from memory of the paper, verify before quoting]**.
- The teacher is trained with RL because there is no human expert for blind locomotion; in Learning by Cheating the teacher is itself trained by IL from human driving.

**RMA (slide 35)** **[reconstructed]**
```
Phase 1:  z_t = mu(e_t)  (extrinsics latent);   a_t = pi(x_t, a_{t-1}, z_t);  train mu and pi jointly with PPO under DR.
Phase 2:  z_hat_t = phi(x_{t-k:t-1}, a_{t-k:t-1}),  k = 50 (slide shows t-51 ... t-1)
          min_phi  E[ || z_hat_t - z_t ||^2 ]   on rollouts collected with (pi, z_hat_t); pi frozen.
Deploy:   a_t = pi(x_t, a_{t-1}, z_hat_t).
```
- Regressing the latent instead of the action: supervised targets are low-dimensional and smooth; the base policy is never retrained, so nothing drifts. In the original paper `z` is 8-dim, the adaptation module runs at 10 Hz and the base policy at 100 Hz on a Unitree A1 **[from memory of the paper, verify before quoting]**.

**ABS student (slide 36)**: `rays_hat = g(depth)` trained on (depth, ray) pairs from sim; the policy consumes rays, so the sim2real burden of vision sits in a small supervised module that can be validated separately. The reach-avoid value network `V_RA(x)` is trained from agile-policy rollouts and used as a safety shield that switches to a recovery policy when the value indicates imminent collision **[from memory of the paper, verify before quoting]**.

**DATT (slide 37)**: quadrotor rigid-body dynamics
```
pdot = v
m vdot = m g + R e_3 f_Sigma + d          (d: unknown force disturbance, e_3 = [0,0,1]^T)
Rdot = R S(omega)                          (S(.) = skew-symmetric hat map)
J omegadot = J omega x omega + tau         (equivalently  J omegadot = -omega x J omega + tau)
```
The policy input is `(h_t, body-frame tracking error, d_hat_t)` where `h_t = phi(R_t^T p^d_{t:t+H})` encodes the upcoming reference and `d_hat_t` comes from an **L1 adaptive controller**: a state predictor `vdot_hat = m^{-1}(m g + R e_3 f_Sigma + d_hat) - A_s (v_hat - v)`, an adaptation law that drives the prediction error to zero, and a low-pass filter on `d_hat` **[reconstructed from L1 theory; the slide only shows the block]**. The student here "predicts unknown dynamics" in the sense that `d_hat` is an online estimate of the non-parametric residual; the RL policy learns to exploit it.

### 3.6 Hierarchical policy (slides 39-40)
```
u_t = pi_m( x_t, pi_RL(x_t) )        pi_RL: learned, high-level, low-rate;  pi_m: model-based, high-rate
```
CAJun low-level QP (per control step, over stance-foot contact forces `f = [f_1, ..., f_4]`):
```
min_f   || qddot - qddot^ref ||_U^2 + || f ||_V^2
s.t.    qddot = A f + g                       (centroidal dynamics, linear in f)
        f_{i,z} = 0                           for swing legs i
        f_min <= f_{i,z} <= f_max
        -mu f_{i,z} <= f_{i,x} <= mu f_{i,z},   -mu f_{i,z} <= f_{i,y} <= mu f_{i,z}
```
`qddot^ref` is a PD-style target acceleration on the centroidal state (position, orientation, velocities) built from the RL-commanded base velocity; `A` stacks the mapping from foot forces to CoM linear/angular acceleration; `g` is gravity. The RL policy sets the reference velocity, gait frequency and swing-leg residual `p_s + p_r`; joint torques come from `tau = J_i^T f_i` for stance legs and swing-leg PD tracking **[reconstructed; standard centroidal MPC/QP form]**.

### 3.7 Real-to-sim (system identification) **[beyond deck, but the natural complement]**
```
e_hat = argmin_e  sum_t || x^real_{t+1} - f(x^real_t, u^real_t, e) ||^2
```
Identify `e_hat` from real logs, then randomize `p(e)` *around* `e_hat` rather than around nominal CAD values. This is the "real2sim" half of real-to-sim-to-real and directly shrinks the required DR width (which the CAJun slide shows costs performance).

---

## 4. Claims and numbers worth remembering

Simulation throughput and cost
- Model-free RL on a manipulation task can need **> 10,000,000 robot interactions** (slide 15).
- *Learning to Fly in Seconds*: **1.284e9 sim steps/s** on a T2000 laptop GPU; 8192 parallel envs x 1e6 steps in 6380 ms; at 100 Hz that is about **5 months of flight per wall-clock second**; **6420x** faster than Flightmare (2e5 steps/s); quadrotor policy trained in **18 s on an M1 MacBook Pro**.
- Isaac Gym: "thousands of environments" in parallel, end-to-end on GPU. MuJoCo: 11 Gym tasks; MJX gives GPU/TPU via XLA.

Four advantages of simulated data: cheap/fast/scalable, safe, labeled (oracle), no wear and tear. Free labels listed: segmentation, depth, optical flow, surface normals, object coordinates, contact states/forces, terrain profile, friction, disturbances.

Two kinds of gap: **parametric** (mass, inertia, friction, gains, delays) vs **non-parametric** (aerodynamics, fluids, tires, soil - effects with no term in the simulator).

Domain randomization ranges used on real robots (good anchors when asked "what would you randomize?")
- ABS (Go1): friction U(0.4, 1.1); added base mass +-1.5 kg; joint position bias +-0.08 rad; joint position noise +-0.01 rad; joint velocity noise +-1.5 rad/s; angular velocity noise +-0.2 rad/s; projected-gravity noise +-0.05; log-ray noise +-0.2; ERFI-50 0.78 N m x difficulty; episodes 7-9 s; goals 1.5-7.5 m ahead, +-2 m lateral.
- H2O (H1 humanoid): friction U(0.2, 1.1); CoM offset +-0.1 m; link mass 0.7-1.3x; P and D gains 0.75-1.25x; torque RFI 0.1 x torque limit; **control delay 20-60 ms**; pushes every 5 s at 0.5 m/s; terrain flat/rough/low obstacles.
- Pattern: friction spans ~2-5x, masses +-30 %, gains +-25 %, delays tens of ms, sensor noise at the level of the real sensor's spec.

Learning to adapt
- Teacher sees "almost everything available in sim"; student sees proprioceptive history only; history sampled every **0.02 s**; teacher trained with **PPO**; student trained by **IL** (Lecture 6 of 16-831; DAgger in hw3 of the ETH course).
- RMA: history of **50** (x, a) pairs -> latent `z_hat`; base policy frozen.
- Three places a student can learn: action space (Lee et al.), latent space (RMA), rays / disturbance (ABS, DATT).

Hierarchy
- CAJun: RL outputs base velocity, gait frequency, swing residual; QP-MPC outputs GRFs; **20 min training**, **little DR**, pronking ~**5.0 m** independent of payload up to +4 kg vs E2E ~4.2 m dropping to ~3.9 m.
- Rationale in one sentence (slide 39): low-level dynamics differ most between sim and real, so do not let RL own them.

Control-theory mapping: DR = robust control; learning to adapt = adaptive control; both = robust adaptive control; hierarchy = abstraction.

---

## 5. Interview questions derivable from this lecture (with strong answers)

**Q1. Why do we bother with simulation for robot learning, and what does it cost us?**
Four benefits from the lecture: cheap/fast/scalable, safe, labeled, and no hardware wear. The scale argument is quantitative: model-free RL on a rope task needs >10M interactions; a GPU simulator such as the *Learning to Fly in Seconds* one reaches 1.28e9 steps/s, i.e. five months of simulated flight per second, and Isaac Gym/MJX run thousands of environments in parallel. Free labels matter as much as speed for a data pipeline: segmentation, depth, normals, contact forces, friction and terrain are all available for free in sim, and in a real lab each of those is an expensive or impossible annotation. The cost is the reality gap: parametric (wrong mass, friction, gains, delay) and non-parametric (missing physics: aerodynamics, fluids, cable drag, compliance). Everything downstream of sim, from evaluation numbers to deployed behavior, inherits that gap, so a pipeline that uses sim must also budget for gap measurement and gap reduction.

**Q2. Define parametric vs non-parametric sim2real mismatch and explain why the distinction changes your mitigation strategy.**
Parametric: `x_{t+1} = f(x_t, u_t, e)` with the right `f` but `e_sim != e_real` (mass/inertia, friction, motor gains, latency). Mitigations: system identification of `e` from real logs (real2sim), DR over `p(e)`, or online adaptation to `e`. Non-parametric: `f_sim` lacks a term entirely (`f_real = f_sim + d`), e.g. aerodynamic wind effects (Neural-Fly), fluid loads, soil/tire interaction. DR over `e` cannot fix this because no value of `e` reproduces `d`; you need either a richer simulator, a learned residual model, an online disturbance estimator (DATT's L1 estimate of `d`), or a hierarchical design in which the model-based low level absorbs the residual through feedback. In a precision-assembly context the parametric list is part compliance, friction, gripper backlash and controller latency; the non-parametric list is cable drag, part-to-part surface variation and F/T sensor drift - so I would sys-ID the first group and design feedback/adaptation for the second.

**Q3. Write down domain randomization as an optimization problem and say precisely why the lecture calls it "an approximation of robust control".**
`theta* = argmax_theta E_{e~p(e)} E_tau[sum_t gamma^t r_t]` with a single policy `pi_theta(x)` that never observes `e`. Robust control asks for a guarantee for every `e` in a set (worst case, `max_theta min_e J`); DR optimizes the expected return under a sampling distribution, so it is an average-case surrogate - the "approximation". Consequences: (i) coverage: `p(e)` must contain `e_real`, otherwise there is no reason to expect transfer; (ii) conservatism: widening `p(e)` trades peak performance for robustness (CAJun lists "little DR" as an advantage precisely for that reason); (iii) worst-case variants (adversarial or curriculum DR) exist if you need tail guarantees. The cure for the conservatism is Q6: give the policy a way to infer `e`.

**Q4. Domain randomization vs data augmentation: what is the difference, and can you use both?**
Data augmentation transforms samples in a *fixed supervised dataset* (`(o, y) -> (T(o), y)`; flips, erasing, blur, noise on depth images in ABS) and regularizes the classifier/regressor. DR randomizes the *generating process* - the MDP's dynamics, sensors, delays, scene - so the trajectories, rewards and optimal actions themselves change with `e`; it regularizes a *policy* against distribution shift in closed loop. They compose: ABS trains its ray-prediction network with augmented depth images and trains the locomotion policy with dynamics DR. For a VLA/IL pipeline the same split applies: image augmentation on the recorded dataset, plus DR (or procedural scene generation) when generating synthetic episodes.

**Q5. You are asked to design the DR configuration for an RL insertion policy on a 7-DoF arm with a wrist F/T sensor, to be trained in Isaac Sim or MuJoCo. What would you randomize and roughly how much?**
I would anchor on published tables and then tighten around identified values. Dynamics: friction coefficient across roughly 2-3x (ABS 0.4-1.1, H2O 0.2-1.1), link/payload mass +-30 % (H2O 0.7-1.3x), P/D or impedance gains +-25 %, joint position bias +-0.05-0.08 rad, control/observation delay 20-60 ms (H2O), external random force injection on joints (ERFI). Observation: joint position noise ~0.01 rad, velocity noise ~1 rad/s, F/T sensor noise and bias at the datasheet level plus a slow drift term, camera extrinsics jitter, lighting/texture randomization if vision is in the loop. Task/scene: part pose and orientation offsets, hole chamfer/clearance, part CAD tolerance. Episode: initial pose, goal pose, episode length. Then the systems point: the width of each range is a data-generation decision that shows up as either a failed transfer (too narrow) or a timid policy with lower success rate and longer cycle time (too wide), so I would run real2sim identification first and evaluate on a held-out `e` distribution plus a small real batch, not on the training ranges.

**Q6. Explain the "learning to adapt" pipeline and why its second stage is an imitation learning problem.**
An adaptive policy `pi(x, e)` can outperform a robust `pi(x)` because it can commit to the current `e`. But `e` is unobserved on the real robot, so: (1) in sim, train a teacher `pi_T(o_t, e_t)` with privileged info (contacts, friction, terrain, disturbances) using RL (PPO in Lee et al.); (2) in sim, train a student `pi_S(o_t, H_t)` that only sees what the real robot sees (proprioceptive history through a TCN) to reproduce the teacher; (3) deploy the student. Stage 2 has an expert (the teacher) and an imitator (the student), so it is IL; and because the student's own actions drift from the teacher's, states must be collected under the student's distribution and labeled by the teacher - DAgger. That is exactly the hw3 loop "observe failure -> DAgger -> recompute actions -> retrain", except the expert is a network instead of a human, which makes the labeling free and unlimited.

**Q7. What does RMA change relative to the teacher-student scheme, and why regress in latent space instead of action space?**
RMA keeps a single base policy `pi(x_t, a_{t-1}, z_t)` and only replaces how `z_t` is obtained: from the privileged encoder `mu(e_t)` in training, from an adaptation module `phi(history of 50 (x, a) pairs)` at deployment, trained by MSE regression `z_hat -> z` with the base policy frozen. Benefits: the supervised target is low-dimensional and smooth, so the regression is easy and stable; the base policy is never modified, so there is no risk of the student degrading control quality; the adaptation module can run at a lower rate than the policy. Limitations: identifiability - if two different `e` produce the same proprioceptive history, `z` is ambiguous; and the history window bounds how fast the estimate can react to a sudden change (a payload dropped mid-task). ABS (student predicts rays) and DATT (estimator predicts the disturbance `d`) are the same idea with different intermediate targets.

**Q8. When would you choose DR, adaptation, or both?**
DR alone when the uncertainty is small enough that one conservative policy is acceptable and latency/compute for adaptation is not available (e.g. a fast reflexive loop). Adaptation when the range of `e` is wide and the performance cost of conservatism is real (payload changes, tool changes, part-to-part friction), and when `e` is identifiable from available signals - for manipulation, a wrist F/T sensor is the ideal source for that history. Both ("robust adaptive control" in the slide) is the default for anything deployed on a fleet: DR covers what adaptation cannot identify, adaptation recovers performance inside the DR set. The decision is coupled to the data pipeline: adaptation needs the sim to log the privileged `e` alongside every trajectory, so the dataset schema must carry it from day one.

**Q9. Learning by Cheating: what is the privileged agent and how does the idea generalize to manipulation?**
In CARLA the privileged agent sees ground-truth map, traffic lights and other vehicles' poses/velocities and imitates the human expert; the sensorimotor agent then imitates the privileged agent from camera images. Two stages make each IL problem easier: the first removes perception, the second has an unlimited, queryable expert (no human in the loop, so DAgger is free). In manipulation the privileged state is object pose, contact state, in-hand slip, part clearance; a privileged teacher trained in sim can then supervise a vision- or F/T-based student, and the same teacher can label synthetic data for a VLA at zero human cost. The failure mode is teacher-student information asymmetry: if the teacher relies on information the student cannot infer, the student learns an averaged, hesitant behavior - so the privileged set must be chosen with the student's observability in mind.

**Q10. Why do hierarchical (learned high-level + model-based low-level) policies transfer better, and what did CAJun show?**
Slide 39's reasoning: the low-level dynamics are where sim and real differ most (contact, actuator dynamics, latency), so an RL policy that emits torques ends up overfitting to sim's version of those dynamics. If RL instead emits a low-rate abstraction (desired base velocity, gait frequency, swing-leg residual) and a QP-based MPC computes ground reaction forces at high rate from a centroidal model, the feedback in the MPC absorbs most of the mismatch. CAJun's evidence: 20 min of training, little DR, ~5 m pronking distance that stays flat with +4 kg payload, versus an end-to-end policy at ~4.2 m that degrades to ~3.9 m. The price: you need a decent model and solver at the low level, and the abstraction limits what the learner can invent.

**Q11. For precision assembly at Agile Robots (force-moment sensing plus image processing), where would you put learning versus MPC/impedance control?**
I would keep the innermost loop model-based: a Cartesian impedance or admittance controller (or a short-horizon MPC) closed on the force-moment sensor at kHz rate, with well-identified stiffness/damping, which is exactly the CAJun pattern where the low level "absorbs" the sim2real gap. Learning goes above it in one of three places: (a) a high-level policy that outputs target pose/wrench trajectories or impedance-gain schedules at 10-50 Hz (the `pi_RL -> pi_m` structure); (b) an adaptation module that estimates part/tool-specific parameters from the F/T history (RMA-style `z_hat`), feeding the low level; (c) perception, where DR/procedural rendering in Isaac Sim gives free labels for pose estimation. This layering also makes the deployment path safer: the low-level controller enforces force limits regardless of what the network outputs, and each learned block can be validated in isolation (rays/latents/poses are checkable quantities). I would treat end-to-end torque policies for assembly as a research bet, not the production baseline. (Which controllers Agile Robots actually runs internally is unverified; the argument is from the lecture's evidence.)

**Q12. What do the *Learning to Fly in Seconds* numbers imply for how you architect a data-generation pipeline?**
1.284e9 steps/s from 8192 environments on a laptop GPU means throughput is no longer the bottleneck for low-dimensional dynamics; fidelity and diversity are. So: (i) separate the fast dynamics-only simulator (MJX / Isaac Gym, thousands of envs, no rendering) used for RL and DR sweeps from the slower rendered simulator (Isaac Sim with ray tracing) used to produce vision data and labels; (ii) budget engineering effort toward the gap (real2sim identification, contact modeling, sensor models) rather than toward more steps; (iii) treat the "5 months of flight per second" figure as an argument for cheap large-scale evaluation - you can sweep the whole `p(e)` for every checkpoint, which turns evaluation from a sample into a census; (iv) the 18 s training time is a reminder that the wall clock of a sim-based pipeline is dominated by the human loop (defining tasks, tuning rewards, validating on hardware), which is where tooling investment pays off.

**Q13. How do you choose a simulator? Compare MuJoCo and Isaac Sim for this role.**
Use the taxonomy axes: physics engine (contact quality, soft bodies, fluids), rendering (rasterization vs ray tracing for photoreal synthetic data), sensor models (RGBD, F/T, IMU, tactile, Lidar), GPU parallelism, licensing/openness, and ecosystem (ROS, URDF/USD import, existing tasks). MuJoCo: open source, excellent contact-rich rigid-body dynamics, MJX for GPU/TPU, rasterized rendering only, lightweight - ideal for RL, sys-ID, DR sweeps and for CI-style evaluation (the ETH homework uses it for the SO-100/SO-101 arm). Isaac Sim: PhysX 5, ray tracing, rich sensor set including force/effort and proximity, USD scene tooling - ideal for procedural scene generation and free labels for vision, but closed source and heavier. For the job I would run both: MuJoCo/MJX as the fast dynamics engine for policy training and evaluation, Isaac Sim for synthetic perception data and digital-twin visualization, with one shared scene/asset definition so that the two never drift apart.

**Q14. Which ground-truth signals would you log from simulation and how do they feed data valuation and evaluation?**
Everything the lecture lists as privileged: segmentation, depth, optical flow, normals, object coordinates, contact states and forces, friction, terrain/scene parameters, disturbances, and the sampled `e`. Uses: (i) supervision targets for students (rays, latents, poses); (ii) coverage metrics - the joint distribution of `e`, contact events and scene parameters tells you which regions of the task space your dataset actually covers, which is the "coverage/diversity" axis of data valuation; (iii) evaluation stratification - success rate as a function of friction, clearance, delay, instead of a single number; (iv) curricula - Lee et al.'s automatic terrain curriculum is a data-selection policy that keeps sampling near the frontier of what the policy can do, which is active learning by another name. The pipeline consequence: privileged fields must be first-class columns in the dataset schema, not a side file.

**Q15. How would you quantify the sim2real gap before deploying?**
Three layers. Dynamics level: replay real (x, u) logs through the simulator and measure one-step and multi-step prediction error; fit `e_hat` by least squares and inspect the residual - a large structured residual signals a non-parametric gap. Policy level: measure the policy's sensitivity to `e` inside the DR set (success vs each parameter), and its behavior on the real robot under a fixed protocol; compute the sim-vs-real correlation of success rates across a set of task variants - if the ranking of variants agrees, sim is a usable proxy for evaluation even when absolute numbers differ. Signal level: compare sensor statistics (F/T noise spectra, depth image noise) between sim and real. The lecture's implicit metric is the width of DR needed to transfer: the narrower the `p(e)` that still transfers, the smaller the gap.

**Q16. Non-parametric gaps: how do DATT and Neural-Fly handle what the simulator cannot model, and how would you port that to a force-controlled arm?**
Both accept that the residual `d` in `m vdot = m g + R e_3 f_Sigma + d` is unmodelable offline and estimate it online. DATT uses an L1 adaptive controller (state predictor + adaptation law + low-pass filter) to produce `d_hat_t`, and the RL policy is trained in sim *with* `d_hat_t` as an input so it learns to exploit the estimate. Neural-Fly (from the slide's examples) learns a residual aerodynamic model with online-adapted linear coefficients. On an arm with a wrist F/T sensor the analogue is direct: the measured wrench minus the model-predicted wrench is the residual; feed either the raw residual history or an adaptive estimate into the policy/impedance loop, and train the policy in sim with a randomized residual so that it has seen non-zero `d_hat` before. That converts an unmodeled effect into an observed input rather than an unobserved disturbance.

**Q17. Why is domain randomization alone insufficient for H2O-style humanoid teleoperation, and what else did they randomize?**
Dynamics DR (friction, CoM, link mass, gains, torque noise, 20-60 ms delay) covers parametric uncertainty, but a teleoperated humanoid also faces external contacts that are not part of the nominal task: pushes, handovers, kicks. H2O therefore adds external perturbations (push every 5 s at 0.5 m/s) and randomized terrain (flat, rough, low obstacles), and the result is a policy that keeps balance under kicks during both stable and dynamic motions. The lesson for any pipeline: the randomization set must include *events*, not just *parameters*, and the evaluation protocol must include those same events, otherwise the robustness you measure in sim is not the robustness you get.

**Q18. Sketch the Human2Humanoid pipeline and say why it matters for a robot-data pipeline built on human data.**
Human motion data is retargeted onto the humanoid's kinematics, filtered to what the robot can physically execute, and used as goals for an RL policy trained in sim with heavy DR; at deployment a camera plus pose estimator provides the human's motion in real time and the policy tracks it on the H1 (details beyond the slides are from memory of the paper; verify). The relevance: it is a worked example of turning cheap human data (video, mocap) into robot behavior without robot-collected demonstrations, using sim as the bridge - the same shape as "egocentric human video -> retargeting -> simulated rollouts -> VLA training data". The two things that make it work, and that a pipeline must own, are the retargeting/feasibility filter (bad targets poison training) and the sim2real layer (DR + perturbations) that makes the tracked motions survive contact.

**Q19. Give a concrete example of a decision at the data-generation stage silently changing your evaluation results.**
DR range choice. If training and evaluation both sample `e` from the same `p(e)`, a wider range makes the *evaluation* task harder, so a policy trained with wider DR can show a lower sim success rate while being strictly better on hardware; conversely tuning the range to make eval numbers look good produces an optimistic, non-transferable policy. Fixes: freeze a held-out evaluation `p_eval(e)` (and a set of perturbation events) that does not change when training DR changes; report stratified success vs each parameter; keep a small real-hardware evaluation as the ground truth for the sim-real correlation. Same logic applies to observation noise, delays, and procedural-scene generators: whoever owns generation must also own the eval-set definition, or the two drift.

**Q20. "Student learning does not have to happen in the action space" - what are the three variants in the lecture and what is the engineering benefit?**
(1) RMA: student regresses a latent `z` that summarizes `e`; (2) ABS: student predicts ray distances from depth, i.e. a perception intermediate; (3) DATT: an adaptive estimator predicts the disturbance `d`. The benefit is modularity: each intermediate is a checkable quantity with its own ground truth in sim, so you can unit-test, monitor and retrain it independently of the policy, and you can swap sensors (a new depth camera only retrains the ray predictor). It also lowers the IL burden: regressing a small vector is far easier than reproducing a full closed-loop behavior. The cost is that the intermediate must be sufficient for control; an information bottleneck chosen badly caps performance.

**Q21. What is the automatic terrain curriculum in Lee et al. and how does it relate to data valuation?**
Terrains are parameterized (hills: roughness/frequency/amplitude; steps and stairs: width/height). A set of particles over terrain parameters is initialized, propagated by random walk, and re-weighted by how the current policy performs on them, so training keeps sampling terrains near the policy's capability frontier - neither trivially easy nor impossible. This is a data-valuation rule embedded in generation: the value of a synthetic sample is high when it is informative for the current model. For a manipulation pipeline the same mechanism applies to part clearance, pose offsets and friction, and it tells you what *not* to generate (regions already solved), which is the "discard" side of data curation.

**Q22. Rank the three gap-reduction methods by how much simulator fidelity they demand.**
Hierarchy demands the least from the simulator for the low level (the model-based controller runs on the real robot's own model and feedback), but it demands a good model. DR demands moderate fidelity plus a correct guess at the uncertainty set. Learning to adapt demands the most: the simulator must expose the privileged `e` and reproduce its effect on observable signals faithfully enough that the student's inference transfers. In practice the ordering of investment is: identify what you can (real2sim), randomize what you cannot identify, adapt to what is identifiable online, and abstract away what the simulator gets structurally wrong.

---

## 6. How this connects to the Agile Robots role

Company facts used here are limited to those in the brief: Agile Robots SE, Munich, production site in Kaufbeuren, 2300+ employees, mission "bridge AI and robotics with force-moment sensing and image processing for intelligent precision assembly". Anything about their internal simulators, controllers or data stack is **unverified** and is phrased as a proposal, not a description.

1. **Data generation (job bullet "synthetic and simulation-based data generation, real-to-sim-to-real, procedural task and scene generation")**
   - The lecture's four advantages of sim data are the business case for a generation pipeline; the "free labels" slide is the list of what the pipeline should emit (segmentation, depth, normals, object coordinates, contact forces, `e`).
   - Real-to-sim-to-real maps onto Section 3.7 plus DR: identify `e_hat` from real F/T and joint logs, randomize `p(e)` around it (ranges anchored on ABS/H2O tables), generate, then close the loop on hardware.
   - Procedural task/scene generation is the manipulation analogue of the terrain curriculum: parameterize parts, clearances, poses, lighting; sample near the policy's frontier; log the parameters so that evaluation can be stratified.
   - Simulator choice: MuJoCo/MJX or Isaac Gym for fast dynamics and RL; Isaac Sim for ray-traced perception data (both named in the job's "beneficial" list).

2. **MPC vs learned policies for precision assembly**
   - The lecture's strongest empirical statement is CAJun: RL on top of a model-based low level beats end-to-end RL on robustness, data efficiency (20 min) and DR needs. For an assembly cell with force-moment sensing, the analogous split is: impedance/MPC loop closed on the F/T sensor at high rate; learned policy (IL/VLA or RL) emitting pose/wrench targets, gain schedules or skill selection at low rate; adaptation module estimating part/tool parameters from the F/T history.
   - This split also defines the deployment path the job asks to "own": the low level is a safety envelope (force limits, workspace limits), each learned block has a checkable intermediate (Q20), and sim evaluation of the high-level policy is meaningful because the low level is the same in sim and real.

3. **Model evaluation in sim and on hardware**
   - Held-out `p_eval(e)` and perturbation events frozen independently of training DR (Q19); stratified success-vs-parameter reports; sim-real ranking correlation as the metric that tells you whether sim can be trusted as a proxy (Q15).
   - GPU-scale simulation makes evaluation a census over `p(e)` for every checkpoint rather than a sample.

4. **Data valuation and curation**
   - DR width, curriculum sampling and privileged-label logging are the generation-side levers that determine coverage, redundancy and task relevance. The terrain curriculum is a concrete "keep/generate/discard" rule. Adaptation-based methods need `e` stored per trajectory, so the schema decision is a valuation decision.

5. **Data collection and human data**
   - H2O shows human motion -> retargeting -> sim RL -> real teleoperation. The same structure supports egocentric/hand-tracking data for VLA training: a feasibility filter and a sim2real layer are the two components that decide whether human data becomes useful robot data.
   - Teacher-student (learning by cheating) means that a privileged sim policy can autonomously label unlimited synthetic episodes, complementing teleoperation and scripted policies.

6. **Systems-level reasoning talking points**
   - A DR range is a data-generation decision that changes evaluation numbers and deployment behavior at the same time.
   - The sim/real gap is not one number: parametric vs non-parametric, and each has its own owner (sys-ID vs residual estimation vs hierarchy).
   - Throughput is cheap; fidelity, identifiability of `e`, and eval-set discipline are where engineering investment moves model performance.

Cross-references inside this repo: hw2 (`hw2_robot_control_mdps`) implements IK, PID and PPO on the SO-100/SO-101 arm in MuJoCo - the model-based low level and the RL high level of Section 3.6 in miniature; hw3 (`hw3_imitation_learning`) implements teleop, zarr datasets, DAgger and obstacle/cube position randomization (`hw3/sim_env.py`, Gaussian noise with std 0.006-0.01 m) - the IL stage of the teacher-student pipeline and a tiny domain-randomization example; hw4 covers PPO/SAC, the teacher-training algorithms.
