# SPDX-License-Identifier: Apache-2.0
"""Figures of the lessons in fundamentals/.

Regenerate: python3 -m tools.readme_figures all --area fundamentals
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, G, S, grid, row
from tools.readme_figures.render import Loop

CL = "fundamentals/closed_loop/README.md"
ERG = "fundamentals/ergodic_control/README.md"
FM = "fundamentals/flow_matching/README.md"
GM = "fundamentals/gpu_mpc/README.md"
IM = "fundamentals/iterative_mpc/README.md"
LS = "fundamentals/landmark_slam/README.md"
LIO = "fundamentals/lidar_inertial_odometry/README.md"
MCL = "fundamentals/mcl/README.md"
MPPI = "fundamentals/mppi/README.md"
MJB = "fundamentals/mujoco_basics/README.md"
PP = "fundamentals/physics_priors/README.md"
TSDF = "fundamentals/tsdf_mapping/README.md"

ENTRIES = [
    # ---------------------------------------------------------------- closed_loop
    Entry(
        CL,
        grid(
            "fun-closed-loop-feedback", "Feedback: measure the state and correct the input",
            "The reference says where the robot should be. The error is the reference minus the measurement. "
            "The controller turns the error into the input u, and the robot moves. The sensor measures the "
            "state x and sends the measurement back to the error. A disturbance (a push, friction or a wrong "
            "model) acts on the robot.",
            (
                S("r", "Reference", "input", "bullseye", "where I want to be", col=0, row=0),
                S("e", "Error", "step", "sigma", "reference - measurement", col=1, row=0),
                S("c", "Controller", "step", "dial", "computes the input u", col=2, row=0),
                S("p", "Robot", "step", "arm", "moves", col=3, row=0),
                S("m", "Sensor", "step", "eye", "measures the state x", col=4, row=0),
                S("d", "Disturbance", "input", "bolt", "push, friction, wrong model", col=3, row=1),
            ),
            (E("r", "e"), E("e", "c"), E("c", "p"), E("p", "m")),
        ),
        caption="Read from left to right. The arrow above the row is the feedback from the sensor; the "
                "disturbance pushes on the robot from below.",
        note="Mermaid block 0",
        loops=(Loop("m", "e", "measurement", dashed=False, via="above"),
               Loop("d", "p", dashed=False, via="above")),
    ),
    Entry(
        CL,
        grid(
            "fun-closed-loop-ilqr", "One run of iLQR",
            "1 start with zero inputs and roll the model forward. 2 linearize the dynamics along the plan. "
            "3 expand the cost along the plan. 4 the backward pass solves an affine LQR and gives K_t and k_t. "
            "5 the forward pass rolls out with the new law. 6 the rollout becomes the new plan. 7 if the inputs "
            "changed, go back to step 2; if not, the result is the plan and the feedback gains.",
            (
                S("s1", "1. Start", "input", "flag", "zero inputs, roll forward", col=0, row=0),
                S("s2", "2. Linearize", "step", "axes", "dynamics along the plan", col=1, row=0),
                S("s3", "3. Expand cost", "step", "sigma", "along the plan", col=2, row=0),
                S("s4", "4. Backward pass", "step", "matrix", "affine LQR: K_t, k_t", col=3, row=0),
                S("s5", "5. Forward pass", "step", "track", "roll out, the new law", col=3, row=1),
                S("s6", "6. New plan", "step", "refresh", "the rollout", col=2, row=1),
                S("s7", "7. Inputs\nchanged?", "guard", "question", col=1, row=1),
                S("done", "Result", "data", "database", "plan, feedback gains", col=0, row=1),
            ),
            (E("s1", "s2"), E("s2", "s3"), E("s3", "s4"), E("s5", "s6"), E("s6", "s7"),
             E("s7", "done", "no")),
        ),
        caption="Read the top row from left to right, then the lower row from right to left. While the inputs "
                "change, the arrow goes back up to step 2.",
        note="Mermaid block 1",
        loops=(Loop("s4", "s5", dashed=False), Loop("s7", "s2", "yes", dashed=False, via="above")),
    ),
    Entry(
        CL,
        grid(
            "fun-closed-loop-choose", "Which control method do I use?",
            "Without a model, use PID. With a model and hard limits on the state or the input, use MPC. Without "
            "limits and with a model that is linear near the task, use LQR. If the model is not linear and the "
            "system is differentially flat, use flat tracking with PD; if it is not flat, use iLQR.",
            (
                S("q1", "Have a model?", "guard", "question", col=0, row=0),
                S("q2", "Hard limits?", "guard", "question", "on state or input", col=1, row=0),
                S("q3", "Linear model?", "guard", "question", "near the task", col=2, row=0),
                S("q4", "Flat system?", "guard", "question", "differentially flat", col=3, row=0),
                S("ilqr", "iLQR", "step", "refresh", col=4, row=0),
                S("pid", "PID", "step", "dial", col=0, row=1),
                S("mpc", "MPC", "step", "clock", col=1, row=1),
                S("lqr", "LQR", "step", "matrix", col=2, row=1),
                S("flat", "Flat tracking", "step", "track", "with PD", col=3, row=1),
            ),
            (E("q1", "q2", "yes"), E("q2", "q3", "no"), E("q3", "q4", "no"), E("q4", "ilqr", "no")),
        ),
        caption="Answer the questions from left to right; each arrow down gives the method for that answer.",
        note="Mermaid block 2",
        loops=(Loop("q1", "pid", "no", dashed=False), Loop("q2", "mpc", "yes", dashed=False),
               Loop("q3", "lqr", "yes", dashed=False), Loop("q4", "flat", "yes", dashed=False)),
    ),
    # ---------------------------------------------------------------- ergodic_control
    Entry(
        ERG,
        grid(
            "fun-ergodic-architecture", "The files of the ergodic control lesson",
            "Three reused parts of this repository feed the lesson: isaac-sim/lime_lab (kinematics, constants, "
            "mapping), fundamentals/closed_loop (lqr_affine, riccati_step, tracking_control, euler_step) and "
            "fundamentals/tsdf_mapping (esdf.cost_map). maps.py builds the room and the target density q from "
            "lime_lab and tsdf_mapping. metric.py computes the coefficients c_k for smc.py (stage 2) and "
            "trajopt.py (stage 3); hedac.py (stage 4) uses the map directly. The three stages and baselines.py go "
            "to systems.simulate with limits and walls, which also uses lime_lab and closed_loop. metric.py "
            "measures phi_k and D, search.py runs stage 5, and experiments.py writes the JSON and the figures.",
            (
                S("ts", "tsdf_mapping", "input", "layers", "esdf.cost_map", col=0, row=0),
                S("ll", "lime_lab", "input", "base", "kinematics, constants", sub2="mapping", col=1, row=0),
                S("cl", "closed_loop", "input", "dial", "lqr_affine, riccati_step",
                  sub2="tracking_control, euler_step", col=2, row=0),
                S("m", "maps.py", "step", "map", "room, target density q", col=0, row=1),
                S("f", "metric.py", "step", "sigma", "coefficients c_k", col=1, row=1),
                S("s3", "trajopt.py", "step", "track", "Stage 3", col=2, row=1),
                S("s2", "smc.py", "step", "wave", "Stage 2", col=2, row=2),
                S("s4", "hedac.py", "step", "points", "Stage 4", col=2, row=3),
                S("sim", "systems.simulate", "step", "gear", "limits, walls", col=3, row=1),
                S("bl", "baselines.py", "step", "stack", col=3, row=2),
                S("meas", "metric.py", "step", "ruler", "phi_k, D", col=4, row=1),
                S("se", "search.py", "step", "search", "Stage 5", col=4, row=2),
                S("ex", "experiments.py", "data", "chart", "JSON, figures", col=5, row=1),
            ),
            (
                E("m", "f"), E("f", "s3"), E("f", "s2"), E("m", "s4", bend="src"),
                E("s3", "sim"), E("s2", "sim"), E("s4", "sim"),
                E("sim", "meas"), E("sim", "se"), E("meas", "ex"), E("se", "ex"),
            ),
            (G("ts ll cl", "Reused parts of this repository"),),
            pitch=280,
            margin=165,
        ),
        caption="Read from top left. The reused parts in the frame feed the lesson files from above; the "
                "lesson files run from maps.py on the left to experiments.py on the right.",
        note="Mermaid block 0",
        loops=(Loop("ts", "m", dashed=False), Loop("ll", "m", dashed=False),
               Loop("ll", "sim", dashed=False, lane=1), Loop("cl", "s3", dashed=False),
               Loop("cl", "sim", dashed=False), Loop("bl", "sim", dashed=False, via="above")),
    ),
    Entry(
        ERG,
        grid(
            "fun-ergodic-iteration", "One iteration of the ergodic trajectory optimization",
            "Start from the controls u. Roll out the path (trajopt.rollout). Compute the gradients a and b of "
            "ErgodicCost (4.56). Solve the LQR problem (4.54) with closed_loop.lqr.lqr_affine. That gives the "
            "change v of the controls. A backtracking line search takes u + alpha v (page 61), and the next "
            "iteration starts from the new controls.",
            (
                S("u", "Controls u", "input", "dial", col=0, row=0),
                S("r", "Roll out", "step", "track", "the path", sub2="trajopt.rollout", col=1, row=0),
                S("g", "Gradients a, b", "step", "axes", "ErgodicCost (4.56)", col=2, row=0),
                S("l", "LQR problem", "step", "matrix", "(4.54)", sub2="closed_loop.lqr.lqr_affine", col=3, row=0),
                S("v", "Change v", "step", "wand", "of the controls", col=4, row=0),
                S("ls", "Line search", "step", "search", "backtracking (page 61)", col=5, row=0),
            ),
            (E("u", "r"), E("r", "g"), E("g", "l"), E("l", "v"), E("v", "ls")),
            pitch=270,
        ),
        caption="Read from left to right; the arrow under the row starts the next iteration with the new "
                "controls u + alpha v.",
        note="Mermaid block 1",
        loops=(Loop("ls", "u", "u + alpha v", dashed=False),),
    ),
    # ---------------------------------------------------------------- flow_matching
    Entry(
        FM,
        grid(
            "fun-flow-matching-architecture", "The files of the flow matching lesson",
            "paths.py (line, line velocity, targets, time density) feeds fields.py (average velocity, Euler "
            "sampler, measures), train.py (network, regression loss) and guidance.py (condition, constraint). "
            "fields.py also feeds train.py, guidance.py and experiments.py. experiments.py (E1 to E9) also takes "
            "train.py, guidance.py, action_chunk.py (diffusion against flow matching) and kv_cache.py (block "
            "mask, cache), and writes figures/ (a result file, 6 figures) and demo.py (the numbers of one stage). "
            "Dashed arrows link three related parts of this repository: fields.py has the same formulas as the "
            "notebook interactive_math/learning/03_diffusion_flow.py, train.py the same loss as FlowMatchingVLA "
            "in vla/vla_lab/models.py, and paths.py the time convention of third_party/openpi, the code of pi0.",
            (
                S("op", "openpi", "step", "code", "the code of pi0", col=0, row=0),
                S("nb", "Notebook", "step", "book", "1-D, numbers to drag", sub2="03_diffusion_flow.py",
                  col=1, row=0),
                S("vla", "FlowMatchingVLA", "step", "arm", "the real action head", sub2="vla_lab/models.py",
                  col=2, row=0),
                S("p", "paths.py", "input", "track", "line, velocity, time density", col=0, row=1),
                S("f", "fields.py", "step", "axes", "average velocity, sampler", col=1, row=1),
                S("t", "train.py", "step", "network", "network, regression loss", col=2, row=1),
                S("g", "guidance.py", "step", "bullseye", "condition, constraint", col=2, row=2),
                S("a", "action_chunk.py", "input", "stack", "diffusion vs flow matching", col=3, row=0),
                S("e", "experiments.py", "step", "terminal", "E1 to E9", col=3, row=1),
                S("k", "kv_cache.py", "input", "layers", "block mask, cache", col=3, row=2),
                S("r", "figures/", "data", "chart", "result file, 6 figures", col=4, row=1),
                S("d", "demo.py", "step", "eye", "numbers of one stage", col=4, row=2),
            ),
            (
                E("p", "f"), E("f", "t"), E("t", "e"), E("g", "e"), E("e", "r"), E("e", "d"),
            ),
            (G("op nb vla", "Related parts of this repository"),),
            pitch=290,
            margin=165,
        ),
        caption="Read from paths.py on the left to experiments.py and its outputs on the right. The dashed "
                "arrows go up to related parts of this repository.",
        note="Mermaid block 0",
        loops=(Loop("p", "t", dashed=False), Loop("p", "g", dashed=False),
               Loop("f", "g", dashed=False, lane=1), Loop("f", "e", dashed=False, lane=1),
               Loop("a", "e", dashed=False), Loop("k", "e", dashed=False, via="above"),
               Loop("p", "op", "time convention", via="above"), Loop("f", "nb", "same formulas", via="above"),
               Loop("t", "vla", "same loss", via="above")),
    ),
    # ---------------------------------------------------------------- gpu_mpc
    Entry(
        GM,
        grid(
            "fun-gpu-mpc-solver-step", "One solver step of MPCGPU on the GPU",
            "The guess (states, inputs and multipliers) is on the GPU. Kernel group 1 runs one CUDA block for "
            "each knot: it builds the cost blocks, model blocks and defects (kkt.cuh:29), then the block rows of "
            "S and gamma and the stair preconditioner (linsys_setup.cuh:583). Kernel group 2 is one launch over "
            "the full grid: GBD-PCG with products, sums and neighbor exchange (pcg.cuh:79). Kernel group 3 "
            "computes the step from the multipliers (dz.cuh:5) and runs 8 trials of the line search on 8 "
            "streams (merit.cuh:23). The CPU waits once (sqp.cuh:287). If a trial lowers the merit, take the "
            "best step size and lower rho (sqp.cuh:318); if not, raise rho and keep the guess (sqp.cuh:312). "
            "Both go back to the guess.",
            (
                S("x", "Guess on GPU", "input", "database", "states, inputs, multipliers", col=0, row=0),
                S("k", "Blocks", "step", "stack", "cost, model, defects", sub2="kkt.cuh:29", gpu=True,
                  col=1, row=0),
                S("s", "S and gamma", "step", "matrix", "stair preconditioner", sub2="linsys_setup.cuh:583",
                  gpu=True, col=2, row=0),
                S("p", "GBD-PCG", "step", "refresh", "products, sums, exchange", sub2="pcg.cuh:79", gpu=True,
                  col=3, row=0),
                S("d", "Step", "step", "axes", "from the multipliers", sub2="dz.cuh:5", gpu=True, col=4, row=0),
                S("m8", "Line search", "step", "search", "8 trials on 8 streams", sub2="merit.cuh:23", gpu=True,
                  col=5, row=0),
                S("w", "CPU waits", "step", "clock", "once", sub2="sqp.cuh:287", col=5, row=1),
                S("a", "Merit lower?", "guard", "question", "for a trial", col=4, row=1),
                S("u", "Best step", "step", "bullseye", "lower rho", sub2="sqp.cuh:318", col=2, row=1),
                S("r", "Raise rho", "step", "dial", "no: keep the guess", sub2="sqp.cuh:312", col=3, row=2),
            ),
            (
                E("x", "k"), E("k", "s"), E("s", "p"), E("p", "d"), E("d", "m8"),
                E("w", "a"), E("a", "u", "yes"), E("a", "r"),
            ),
            (G("k s", "Kernel group 1"), G("p", "Kernel group 2"), G("d m8", "Kernel group 3")),
            pitch=280,
            margin=165,
        ),
        caption="Read the top row from left to right, then the lower rows from right to left. Kernel group 1 "
                "runs one CUDA block for each knot; group 2 is one launch over the full grid. Both answers go "
                "back to the guess.",
        note="Mermaid block 0",
        loops=(Loop("m8", "w", dashed=False), Loop("u", "x", dashed=False, via="above"),
               Loop("r", "x", dashed=False, via="above")),
    ),
    Entry(
        GM,
        grid(
            "fun-gpu-mpc-numpy", "The NumPy functions of one solver step",
            "car_problem (car.py:43), schur_system (schur.py:105), symmetric_stair (pcg.py:42), pcg (pcg.py:56), "
            "recover_step (schur.py:133), line_search (car.py:100) and apply_step (car.py:86) run in this order. "
            "The next solver step starts again at car_problem, with the multipliers as start value.",
            (
                S("a", "car_problem", "input", "car", "car.py:43", col=0, row=0),
                S("b", "schur_system", "step", "matrix", "schur.py:105", col=1, row=0),
                S("c", "symmetric_stair", "step", "stack", "pcg.py:42", col=2, row=0),
                S("d", "pcg", "step", "refresh", "pcg.py:56", col=3, row=0),
                S("e", "recover_step", "step", "axes", "schur.py:133", col=4, row=0),
                S("f", "line_search", "step", "search", "car.py:100", col=5, row=0),
                S("g", "apply_step", "step", "track", "car.py:86", col=6, row=0),
            ),
            (E("a", "b"), E("b", "c"), E("c", "d"), E("d", "e"), E("e", "f"), E("f", "g")),
            pitch=230,
        ),
        caption="Read from left to right, one function for each box of the GPU figure; the dashed arrow starts "
                "the next solver step.",
        note="Mermaid block 1",
        loops=(Loop("g", "a", "next solver step: multipliers as start value"),),
    ),
    # ---------------------------------------------------------------- iterative_mpc
    Entry(
        IM,
        grid(
            "fun-iterative-mpc-cycle", "One control cycle of the iterative MPC",
            "Measure the state (x, y, v, heading). Build the reference: 26 path points, 0.2 s apart (path.py "
            "reference). Move it into the ego frame with the car at the origin (path.py to_ego). The sensor finds "
            "the nearest obstacle (scene.py detect); with the ego frame it gives the corridor, the side bounds for "
            "26 steps (scene.py corridor_bounds). The guess is the last plan, moved one step (controller.py "
            "initial_guess). Make 25 linear copies A_k, B_k, c_k (model.py linearize) and solve the QP with OSQP "
            "inside the corridor: 179 variables, 279 limits (controller.py solve). While the change is above the "
            "tolerance and it is not the last QP, linearize again. Then apply the first input (a, steering "
            "angle) to the car (the model or MuJoCo) for 0.2 s and measure again. The QP solution is also the "
            "guess of the next cycle.",
            (
                S("s", "Sensor", "input", "lidar", "nearest obstacle", sub2="scene.py detect", col=1, row=0),
                S("c", "Corridor", "step", "ruler", "side bounds, 26 steps", sub2="scene.py corridor_bounds",
                  col=2, row=0),
                S("m", "Measure", "input", "dial", "x, y, v, heading", col=0, row=1),
                S("r", "Reference", "step", "track", "26 points, 0.2 s apart", sub2="path.py reference",
                  col=1, row=1),
                S("e", "Ego frame", "step", "axes", "car at the origin", sub2="path.py to_ego", col=2, row=1),
                S("g", "Guess", "step", "refresh", "last plan, moved one step", sub2="controller.py initial_guess",
                  col=3, row=1),
                S("l", "25 linear copies", "step", "stack", "A_k, B_k, c_k", sub2="model.py linearize",
                  col=4, row=1),
                S("q", "QP with OSQP", "step", "matrix", "179 variables, 279 limits", sub2="controller.py solve",
                  col=5, row=1),
                S("t", "Below tolerance?", "guard", "question", "or the last QP", col=6, row=1),
                S("p", "Car", "step", "car", "model or MuJoCo, 0.2 s", col=5, row=2),
                S("u", "Apply input", "step", "bolt", "first: a, steering angle", col=6, row=2),
            ),
            (
                E("m", "r"), E("r", "e"), E("e", "g"), E("g", "l"), E("l", "q"), E("q", "t"),
                E("s", "c"), E("c", "q"), E("u", "p"),
            ),
            pitch=260,
        ),
        caption="Read the middle row from left to right. The corridor joins the QP from above; the dashed "
                "arrow carries the plan to the next cycle, and the car closes the loop back to the measurement.",
        note="Mermaid block 0",
        loops=(Loop("e", "c", dashed=False, via="above"), Loop("q", "g", "next cycle", via="above"),
               Loop("t", "l", "no", dashed=False), Loop("t", "u", "yes", dashed=False),
               Loop("p", "m", dashed=False, via="above")),
    ),
    Entry(
        IM,
        grid(
            "fun-iterative-mpc-files", "The files of the iterative MPC lesson",
            "path.py (path, reference, frames) feeds scene.py (lane, obstacles, sensor) and simulate.py. "
            "model.py (car, linear copy) and scene.py feed controller.py (QP, cycle). controller.py feeds "
            "simulate.py, the loop on the model. simulate.py feeds mujoco_car.py (the loop in MuJoCo), "
            "experiments.py (E1 to E8) and demo.py. mujoco_car.py also feeds experiments.py. viz.py (drawing) "
            "feeds experiments.py and demo.py.",
            (
                S("path", "path.py", "input", "track", "path, reference, frames", col=0, row=0),
                S("scene", "scene.py", "step", "lidar", "lane, obstacles, sensor", col=1, row=0),
                S("model", "model.py", "input", "car", "car, linear copy", col=1, row=1),
                S("ctrl", "controller.py", "step", "matrix", "QP, cycle", col=2, row=0),
                S("sim", "simulate.py", "step", "refresh", "loop on the model", col=3, row=0),
                S("mj", "mujoco_car.py", "step", "cube_check", "loop in MuJoCo", col=4, row=0),
                S("viz", "viz.py", "input", "eye", "drawing", col=4, row=1),
                S("exp", "experiments.py", "step", "chart", "E1 to E8", col=5, row=0),
                S("demo", "demo.py", "step", "terminal", col=5, row=1),
            ),
            (
                E("path", "scene"), E("scene", "ctrl"), E("model", "ctrl"), E("ctrl", "sim"), E("sim", "mj"),
                E("mj", "exp"), E("viz", "exp", bend="src"), E("viz", "demo"),
            ),
            pitch=260,
        ),
        caption="Read the top row from left to right. The arrow above the row joins path.py to simulate.py; the "
                "arrows under it take simulate.py to experiments.py and demo.py.",
        note="Mermaid block 1",
        loops=(Loop("path", "sim", dashed=False, via="above"), Loop("sim", "exp", dashed=False),
               Loop("sim", "demo", dashed=False)),
    ),
    # ---------------------------------------------------------------- landmark_slam
    Entry(
        LS,
        grid(
            "fun-landmark-slam-factorization", "FastSLAM splits the SLAM posterior",
            "The SLAM posterior p(x_1:t, l_1..l_M | z, u) splits by Rao-Blackwellization (L14 p12-p19) into "
            "the path posterior p(x_1:t | z, u), held by N particles, and one small posterior for each "
            "landmark: landmark 1 is p(l_1 | x_1:t, z), a 2x2 EKF, and so are landmark 2 up to landmark M. Each "
            "particle carries its own M EKFs.",
            (
                S("p", "SLAM posterior", "input", "formula", "p(x_1:t, l_1..l_M | z, u)", col=0, row=0),
                S("a", "Path posterior", "step", "points", "p(x_1:t | z, u), N particles", col=0, row=1),
                S("b", "Landmark 1", "step", "pin", "p(l_1 | x_1:t, z), 2x2 EKF", col=1, row=1),
                S("c", "Landmark 2", "step", "pin", "2x2 EKF", col=2, row=1),
                S("d", "Landmark M", "step", "pin", "2x2 EKF", col=3, row=1),
            ),
            (E("a", "b", "own M EKFs", dashed=True),),
            pitch=290,
        ),
        caption="Read from the top: the arrow down the left is the Rao-Blackwellization; the dashed arrow says "
                "that each particle carries its own M EKFs.",
        note="Mermaid block 0",
        loops=(Loop("p", "a", "Rao-Blackwellization, L14 p12-p19", dashed=False),
               Loop("p", "b", dashed=False), Loop("p", "c", dashed=False), Loop("p", "d", dashed=False)),
    ),
    Entry(
        LS,
        grid(
            "fun-landmark-slam-step", "One step of FastSLAM 1.0",
            "Start from the particle set at t-1: N times a pose, M landmark EKFs and a weight. 1 sample a pose "
            "for each particle, x_t ~ p(x_t | x_t-1, u_t) (Alg. p2 line 4, L06 p24). For each reading (id j, "
            "range, bearing): if landmark j is new, 2a initializes its mean mu = h^-1(z, x) and its covariance "
            "Sigma = H^-1 R H^-T with the weight factor p0 (Alg. p2 lines 7-10); if it was seen before, 2b runs "
            "the EKF update with Q = H Sigma H^T + R and w = w * N(z - h; 0, Q) (Alg. p4 lines 12-18). Our code "
            "then computes the estimate, the weighted mean and covariance, for NEES. The resampling policy "
            "decides: always (the course) or when n_eff is below N/2 (L15 p35), 3 SUS draws N pointers with one "
            "random number and copies the maps of the drawn particles (L09 p25, sheet 09 (c)); else the weights "
            "stay. The result is the particle set at t.",
            (
                S("s", "Particles at t-1", "input", "points", "N x (pose, M EKFs, weight)", col=0, row=0),
                S("p", "1. Sample pose", "step", "dice", "x_t ~ p(x_t | x_t-1, u_t)",
                  sub2="Alg. p2 line 4, L06 p24", col=1, row=0),
                S("r", "Each reading", "guard", "question", "id j, range, bearing", col=2, row=0),
                S("i", "2a. Initialize", "step", "pin", "mu = h^-1(z, x), factor p0",
                  sub2="Alg. p2 lines 7-10", col=3, row=0),
                S("u", "2b. EKF update", "step", "refresh", "w = w * N(z - h; 0, Q)",
                  sub2="Alg. p4 lines 12-18", col=2, row=1),
                S("e", "Estimate", "step", "chart", "weighted mean, for NEES", col=3, row=1),
                S("d", "Resample?", "guard", "question", "resampling policy", col=4, row=1),
                S("k", "Keep weights", "step", "weight", col=5, row=1),
                S("x", "3. SUS", "step", "dice", "N pointers, copy the maps",
                  sub2="L09 p25, sheet 09 (c)", col=4, row=2),
                S("s2", "Particles at t", "data", "points", col=5, row=2),
            ),
            (
                E("s", "p"), E("p", "r"), E("r", "i", "new"), E("u", "e"), E("e", "d"),
                E("d", "k", "else"), E("x", "s2"),
            ),
            pitch=290,
        ),
        caption="Read the top row from left to right, then down: a new landmark is initialized, a known one "
                "gets an EKF update, and the policy decides whether SUS resamples.",
        note="Mermaid block 1",
        loops=(Loop("r", "u", "seen before", dashed=False), Loop("i", "e", dashed=False),
               Loop("d", "x", "always, or n_eff < N/2", dashed=False), Loop("k", "s2", dashed=False)),
    ),
    Entry(
        LS,
        grid(
            "fun-landmark-slam-files", "The files of the landmark SLAM lesson",
            "models.py (motion, sensor, Jacobians) feeds fastslam.py (FastSLAM1, FastSLAM1ML, SUS) and ekf_slam.py "
            "(EKFSLAM, EKFSLAMNN, noise fit). _repo.py takes wrap_angle, ATE and compute_nees from pora_solutions "
            "and isaac-sim and feeds metrics.py (ATE, RMSE, NEES). fastslam.py, ekf_slam.py, simulator.py "
            "(worlds with ground truth) and metrics.py feed experiments.py (7 experiments, process pool), which "
            "feeds plots.py (figures/0*.png) and writes figures/landmark_slam_results.json. Apart from that, "
            "course_data.py (a port of read_data.py) feeds demo.py, which runs sheet 09 on the course data.",
            (
                S("fs", "fastslam.py", "step", "points", "FastSLAM1, FastSLAM1ML, SUS", col=1, row=0),
                S("mod", "models.py", "input", "formula", "motion, sensor, Jacobians", col=0, row=1),
                S("ekf", "ekf_slam.py", "step", "matrix", "EKFSLAM, EKFSLAMNN, noise fit", col=1, row=1),
                S("sim", "simulator.py", "input", "map", "worlds with ground truth", col=1, row=2),
                S("repo", "_repo.py", "input", "code", "wrap_angle, ATE, compute_nees",
                  sub2="pora_solutions, isaac-sim", col=0, row=3),
                S("met", "metrics.py", "step", "ruler", "ATE, RMSE, NEES", col=1, row=3),
                S("exp", "experiments.py", "step", "terminal", "7 experiments, process pool", col=2, row=1),
                S("pl", "plots.py", "step", "chart", "figures/0*.png", col=3, row=1),
                S("j", "Results", "data", "database", "landmark_slam_results.json", col=3, row=2),
                S("cd", "course_data.py", "input", "file_out", "read_data.py port", col=2, row=3),
                S("demo", "demo.py", "step", "eye", "sheet 09 on the course data", col=3, row=3),
            ),
            (
                E("mod", "fs"), E("mod", "ekf"), E("repo", "met"), E("fs", "exp"), E("ekf", "exp"),
                E("sim", "exp"), E("met", "exp"), E("exp", "pl"), E("exp", "j"), E("cd", "demo"),
            ),
            pitch=300,
            margin=160,
        ),
        caption="Read from left to right: four files feed experiments.py, which gives the plots and the results "
                "file. course_data.py and demo.py at the bottom right run on their own.",
        note="Mermaid block 2",
    ),
    # ---------------------------------------------------------------- lidar_inertial_odometry
    Entry(
        LIO,
        grid(
            "fun-lio-cycle", "One cycle of the LiDAR-inertial odometry: one scan",
            "Take the IMU samples of one scan. Stage 1 propagates the state and the covariance to the scan end, "
            "then deskews: all points go into the frame of the scan end. Stage 2 probes with the leaf size of "
            "the last scan, computes the scale indicator, the setpoint and a PD step to get the new leaf size d, "
            "and builds the map cloud at d/2 and the update cloud at d. Stage 3 searches a plane for each point, "
            "else the nearest stored point. Stage 4 computes the residuals, Jacobians and variances of both "
            "kinds. Stage 5 runs the iterated Kalman update, up to 4 passes; while it has not converged, it goes "
            "back to stage 3. Then the map cloud goes into the voxel map, and the next scan starts.",
            (
                S("a", "IMU samples", "input", "wave", "of one scan", col=0, row=0),
                S("b", "Propagate", "step", "track", "state and covariance", col=1, row=0),
                S("c", "Deskew", "step", "lidar", "into the scan-end frame", col=2, row=0),
                S("d", "Probe", "step", "ruler", "leaf size of the last scan", col=3, row=0),
                S("e", "New leaf size d", "step", "dial", "scale, setpoint, PD step", col=4, row=0),
                S("f", "Two clouds", "step", "layers", "map at d/2, update at d", col=5, row=0),
                S("g", "Stage 3: search", "step", "search", "plane, else nearest point", col=5, row=1),
                S("h", "Stage 4: residuals", "step", "sigma", "Jacobians, variances", col=4, row=1),
                S("i", "Stage 5: Kalman", "step", "refresh", "iterated, up to 4 passes", col=3, row=1),
                S("j", "Voxel map", "data", "database", "insert the map cloud", col=2, row=1),
            ),
            (
                E("a", "b"), E("b", "c"), E("c", "d"), E("d", "e"), E("e", "f"),
                E("g", "h"), E("h", "i"), E("i", "j"),
            ),
            (G("b c", "Stage 1"), G("d e f", "Stage 2")),
            pitch=290,
            margin=160,
        ),
        caption="Read the top row from left to right, then the lower row from right to left. The arrow under "
                "the lower row repeats stage 3 until the update converges; the arrow above it starts the next "
                "scan.",
        note="Mermaid block 0",
        loops=(Loop("f", "g", dashed=False), Loop("i", "g", "not converged", dashed=False),
               Loop("j", "a", "next scan", dashed=False, via="above")),
    ),
    # ---------------------------------------------------------------- mcl
    Entry(
        MCL,
        grid(
            "fun-mcl-loop", "One step of Monte Carlo localization",
            "The particles are pose guesses. 1 move: sample the odometry model (L06 p24) to get the moved "
            "particles. 2 weight: p(z given x, m), with the beam model (L07 p11) or the likelihood field "
            "(L07 p25), gives the weighted particles. If n_eff is below N/2 (L15 p35), resample: systematic "
            "resampling (L09 p25) gives N copies with equal weights; if not, keep the weights. 3 inject random "
            "particles (L09 p66, optional) and start again. The pose estimate is the weighted mean near the "
            "heaviest bin of the weighted particles.",
            (
                S("p", "Particles", "input", "points", "pose guesses", col=0, row=0),
                S("q", "Moved", "step", "track", "odometry model", sub2="L06 p24", col=1, row=0),
                S("w", "Weighted", "step", "weight", "p(z | x, m)", sub2="beam L07 p11, field L07 p25",
                  col=2, row=0),
                S("d", "Resample?", "guard", "question", "n_eff below N/2?", sub2="L15 p35", col=3, row=0),
                S("r", "N copies", "step", "dice", "equal weights", sub2="systematic, L09 p25", col=4, row=0),
                S("i", "3. Inject", "step", "plug", "random particles, optional", sub2="L09 p66", col=5, row=0),
                S("e", "Pose estimate", "data", "pin", "mean near the heaviest bin", col=2, row=1),
                S("k", "Keep weights", "step", "weight", col=3, row=1),
            ),
            (
                E("p", "q", "1. move"), E("q", "w", "2. weight"), E("w", "d"), E("d", "r", "yes"),
                E("r", "i"), E("k", "i"),
            ),
            pitch=280,
            margin=150,
        ),
        caption="Read from left to right; the arrow above the row starts the next step. The arrows down give the "
                "pose estimate and the branch that keeps the weights.",
        note="Mermaid block 0",
        loops=(Loop("i", "p", "next step", dashed=False, via="above"), Loop("w", "e", "weighted mean", dashed=False),
               Loop("d", "k", "no", dashed=False)),
    ),
    Entry(
        MCL,
        grid(
            "fun-mcl-files", "The files of the MCL lesson",
            "sampling.py (uniform to normal) feeds motion.py (the odometry model). world.py (grid, ray casting, "
            "scanner, paths) feeds sensor_models.py (beam, likelihood field, EM) and mcl.make_scenario (truth, "
            "odometry and scans), which also takes motion.py. mcl.MCL.step (move, weight, resample, inject) "
            "takes motion.py, sensor_models.py and resampling.py (4 schemes, n_eff, exact variances). "
            "mcl.run_filter takes the scenario and the step and gives errors, success, n_eff and timings to "
            "experiments.py (3,400 runs, JSON, figures) and demo.py (one run with knobs). Two dashed links: a "
            "test checks that fundamentals/tsdf_mapping/esdf.py gives the same distance transform as world.py, "
            "and isaac-sim/lime_lab/mapping.py:142 gives the Lime room grid.",
            (
                S("res", "resampling.py", "input", "dice", "4 schemes, n_eff, variances", col=3, row=0),
                S("esdf", "esdf.py", "input", "layers", "distance transform (test)",
                  sub2="fundamentals/tsdf_mapping", col=0, row=1),
                S("w", "world.py", "step", "map", "grid, rays, scanner, paths", col=1, row=1),
                S("sm", "sensor_models.py", "step", "lidar", "beam, likelihood field, EM", col=2, row=1),
                S("f", "mcl.MCL.step", "step", "refresh", "move, weight, resample, inject", col=3, row=1),
                S("lime", "mapping.py:142", "input", "base", "Lime room grid", sub2="isaac-sim/lime_lab",
                  col=0, row=2),
                S("sc", "mcl.make_scenario", "step", "track", "truth, odometry, scans", col=3, row=2),
                S("rf", "mcl.run_filter", "step", "chart", "errors, success, n_eff, timings", col=4, row=2),
                S("x", "experiments.py", "data", "database", "3,400 runs, JSON, figures", col=5, row=2),
                S("s", "sampling.py", "input", "dice", "uniform to normal", col=1, row=3),
                S("m", "motion.py", "step", "car", "odometry model", col=2, row=3),
                S("demo", "demo.py", "step", "dial", "one run with knobs", col=5, row=3),
            ),
            (
                E("esdf", "w", dashed=True), E("lime", "w", dashed=True), E("w", "sm"), E("sm", "f"),
                E("s", "m"), E("m", "sc"), E("m", "f"), E("f", "rf"), E("sc", "rf"), E("rf", "x"),
                E("rf", "demo"),
            ),
            pitch=300,
            margin=160,
        ),
        caption="Read from left to right: world.py and motion.py feed the scenario and the filter step, and "
                "mcl.run_filter feeds the experiments and the demo. The dashed arrows come from other lessons.",
        note="Mermaid block 1",
        loops=(Loop("res", "f", dashed=False), Loop("w", "sc", dashed=False)),
    ),
    Entry(
        MCL,
        grid(
            "fun-mcl-beam-vs-field", "Beam model against likelihood field",
            "Beam model (L07 p9-11): the particle pose and the beam angle go into ray casting in the map, about "
            "40 cells per beam; that gives the expected range z_exp, and the mixture hit + short + max + rand "
            "is evaluated at z. Likelihood field (L07 p24-25): the particle pose, the beam angle and z give the "
            "end point of the beam; one table lookup gives the distance d to the nearest obstacle; the result "
            "is z_hit N(d; 0, sigma) + z_rand / z_max. The distance field is computed once per map with scipy "
            "distance_transform_edt and feeds the table lookup.",
            (
                S("b1", "Pose, beam angle", "input", "pin", "of a particle", col=0, row=0),
                S("b2", "Ray casting", "step", "lidar", "about 40 cells per beam", col=1, row=0),
                S("b3", "Expected range", "step", "ruler", "z_exp", col=2, row=0),
                S("b4", "Mixture at z", "step", "sigma", "hit + short + max + rand", col=3, row=0),
                S("l1", "Pose, angle, z", "input", "pin", "of a particle", col=0, row=1),
                S("l2", "End point", "step", "bullseye", "of the beam", col=1, row=1),
                S("l3", "Table lookup", "step", "table", "d to the nearest obstacle", col=2, row=1),
                S("l4", "Mixture at d", "step", "sigma", "z_hit N(d; 0, sigma)", sub2="+ z_rand / z_max",
                  col=3, row=1),
                S("t", "Distance field", "data", "map", "once per map", sub2="scipy distance_transform_edt",
                  col=2, row=2),
            ),
            (
                E("b1", "b2"), E("b2", "b3"), E("b3", "b4"), E("l1", "l2"), E("l2", "l3"), E("l3", "l4"),
            ),
            (G("b1 b2 b3 b4", "Beam model, L07 p9-11"), G("l1 l2 l3 l4", "Likelihood field, L07 p24-25")),
            pitch=290,
            margin=165,
        ),
        caption="Read each frame from left to right. The beam model casts a ray for each beam; the likelihood "
                "field looks the distance up in a table that is built once per map.",
        note="Mermaid block 2",
        loops=(Loop("t", "l3", dashed=False, via="above"),),
    ),
    # ---------------------------------------------------------------- mppi
    Entry(
        MPPI,
        grid(
            "fun-mppi-cycle", "One MPPI cycle, as core.py runs it",
            "The measured state and the plan, 25 inputs from the last cycle, go into 1 sample: each try is the "
            "plan plus noise, 1000 times (sample_noise, perturb). 2 roll out: the model drives each try inside "
            "the input limits (car.rollout). 3 cost: one number for each rollout (car.total_cost). 4 weights: a "
            "low cost gives a large weight (information_weights). 5 update: the plan plus the smoothed weighted "
            "mean of the noise (weighted_update). The car gets the first input. The shift drops the first input "
            "and repeats the last one, and that gives the plan of the next cycle.",
            (
                S("x", "Measured state", "input", "dial", col=0, row=0),
                S("s1", "1. Sample", "step", "dice", "plan + noise, 1000 times", sub2="sample_noise, perturb",
                  col=1, row=0),
                S("s2", "2. Roll out", "step", "track", "each try, inside the limits", sub2="car.rollout",
                  col=2, row=0),
                S("s3", "3. Cost", "step", "sigma", "one number per rollout", sub2="car.total_cost", col=3, row=0),
                S("p", "Plan", "data", "database", "25 inputs, last cycle", col=0, row=1),
                S("sh", "Shift", "step", "refresh", "drop first, repeat last", col=1, row=1),
                S("s5", "5. Update", "step", "wand", "plan + weighted mean of noise", sub2="weighted_update",
                  col=2, row=1),
                S("s4", "4. Weights", "step", "weight", "low cost, large weight", sub2="information_weights",
                  col=3, row=1),
                S("a", "Car", "step", "car", "gets the first input", col=2, row=2),
            ),
            (
                E("x", "s1"), E("p", "s1"), E("s1", "s2"), E("s2", "s3"), E("s4", "s5"), E("s5", "sh"),
            ),
            pitch=300,
            margin=150,
        ),
        caption="Read the top row from left to right, then the middle row from right to left. The update gives "
                "the car its first input, and the shift makes the plan of the next cycle.",
        note="Mermaid block 0",
        loops=(Loop("s3", "s4", dashed=False), Loop("s5", "a", dashed=False),
               Loop("sh", "p", "next cycle", dashed=False)),
    ),
    Entry(
        MPPI,
        grid(
            "fun-mppi-notebook", "How the MPPI notebook is built and run",
            "build_notebook.py puts the lesson code (mppi, iterative_mpc, closed_loop/lqr.py) into "
            "mppi_path_tracking.ipynb. The notebook runs on Kaggle or Colab (CPU, GPU or TPU) or on a cluster "
            "node with slurms/mppi_lesson.sh and slurms/mppi_accelerator.sh; the second script runs on a GPU. "
            "Both write mppi_out/mppi_results.json, the figures and two animations.",
            (
                S("a", "Lesson code", "input", "code", "mppi, iterative_mpc", sub2="closed_loop/lqr.py",
                  col=0, row=0),
                S("b", "build_notebook.py", "step", "gear", col=1, row=0),
                S("c", "Notebook", "data", "book", "mppi_path_tracking.ipynb", col=2, row=0),
                S("d", "Kaggle or Colab", "step", "cloud", "CPU, GPU or TPU", col=3, row=0),
                S("e", "Cluster node", "step", "server", "slurms/mppi_lesson.sh",
                  sub2="slurms/mppi_accelerator.sh", gpu=True, col=3, row=1),
                S("f", "Results", "data", "chart", "figures, two animations", sub2="mppi_out/mppi_results.json",
                  col=4, row=0),
            ),
            (E("a", "b"), E("b", "c"), E("c", "d"), E("c", "e"), E("d", "f"), E("e", "f")),
            pitch=290,
        ),
        caption="Read from left to right: one notebook carries the lesson code and runs in the cloud or on a "
                "cluster node; both write the same results.",
        note="Mermaid block 1",
    ),
    # ---------------------------------------------------------------- mujoco_basics
    Entry(
        MJB,
        grid(
            "fun-mujoco-model-data", "MjModel, MjData and the renderer",
            "The MJCF text (XML, cell 4) goes through the compiler, MjModel.from_xml_string, into MjModel: the "
            "constants such as ngeom, opt.timestep and geom_rgba. MjData(model) makes MjData: the state (time, "
            "qpos, qvel, ctrl) and the derived values (geom_xpos, contact, sensordata). mj_kinematics or "
            "mj_forward fills the derived values and keeps the time; mj_step gives the next state at time + "
            "timestep. Renderer.update_scene(data) turns either MjData into the mjvScene of visual geoms, and "
            "Renderer.render() gives the pixels: RGB, depth or segmentation.",
            (
                S("x", "MJCF text", "input", "doc", "XML, cell 4", col=0, row=0),
                S("m", "MjModel", "step", "table", "constants", sub2="ngeom, opt.timestep, geom_rgba", col=1, row=0),
                S("d", "MjData", "step", "database", "time, qpos, qvel, ctrl",
                  sub2="geom_xpos, contact, sensordata", col=2, row=0),
                S("d2", "MjData", "step", "database", "derived values, time stays", col=3, row=0),
                S("s", "mjvScene", "step", "cube_check", "visual geoms", sub2="Renderer.update_scene(data)",
                  col=4, row=0),
                S("p", "Pixels", "data", "camera", "RGB, depth or segmentation", col=5, row=0),
                S("d3", "MjData", "step", "database", "next state", sub2="time + timestep", col=2, row=1),
            ),
            (
                E("x", "m", "from_xml_string"), E("m", "d", "MjData(model)"), E("d", "d2", "mj_forward"),
                E("d2", "s"), E("d3", "s"), E("s", "p", "render()"),
            ),
            pitch=310,
            margin=165,
        ),
        caption="Read from left to right. mj_forward fills the derived values at the same time; mj_step, the "
                "arrow down, moves the time ahead. Renderer.update_scene takes either MjData to the scene.",
        note="Mermaid block 0",
        loops=(Loop("d", "d3", "mj_step", dashed=False),),
    ),
    Entry(
        MJB,
        grid(
            "fun-mujoco-forward-step", "What mj_forward and mj_step do",
            "From the state (qpos, qvel, ctrl), MuJoCo computes the positions of the bodies and geoms "
            "(mj_kinematics, cell 26), the contacts (data.contact, cell 71), the forces of the actuators, "
            "damping, gravity and contacts (cells 71, 77), the accelerations qacc (cell 71), and the sensors and "
            "energy (cells 61, 77). mj_forward ends here with all values for this instant (cell 29). mj_step "
            "continues (cell 35) with the integrator, Euler, RK4 or implicitfast (cell 49), to the next state at "
            "time + timestep.",
            (
                S("a", "State", "input", "dial", "qpos, qvel, ctrl", col=0, row=0),
                S("k", "Positions", "step", "axes", "bodies and geoms", sub2="mj_kinematics, cell 26",
                  col=1, row=0),
                S("c", "Contacts", "step", "points", "data.contact", sub2="cell 71", col=2, row=0),
                S("f", "Forces", "step", "bolt", "actuators, damping, gravity", sub2="cells 71, 77", col=3, row=0),
                S("q", "Accelerations", "step", "chart", "qacc", sub2="cell 71", col=4, row=0),
                S("e", "Sensors, energy", "step", "dial", sub2="cells 61, 77", col=4, row=1),
                S("h", "This instant", "data", "flag", "all values", sub2="cell 29", col=3, row=1),
                S("i", "Integrator", "step", "refresh", "Euler, RK4, implicitfast", sub2="cells 35, 49",
                  col=5, row=1),
                S("n", "Next state", "data", "clock", "time + timestep", col=5, row=2),
            ),
            (
                E("a", "k"), E("k", "c"), E("c", "f"), E("f", "q"),
                E("e", "h", "mj_forward ends"), E("e", "i", "mj_step goes on"),
            ),
            pitch=290,
        ),
        caption="Read the top row from left to right, then down: mj_forward stops at the tile on the left, "
                "mj_step goes on to the right through the integrator.",
        note="Mermaid block 1",
        loops=(Loop("q", "e", dashed=False), Loop("i", "n", dashed=False)),
    ),
    Entry(
        MJB,
        grid(
            "fun-mujoco-runner", "How the runner runs the notebook",
            "tutorial.ipynb has 97 cells, 49 of them code cells. The runner transforms each code cell (the "
            "upstream file only: it drops the ! and % lines) and runs it with exec in one namespace, like one "
            "Jupyter kernel. A patched mediapy.show_* writes PNG and MP4 files, and Matplotlib figures are saved "
            "with savefig at the end of the cell; both go to the run directory media/. report.json holds the "
            "status, the time and the error of each cell, and gives gallery.md.",
            (
                S("nb", "tutorial.ipynb", "input", "book", "97 cells, 49 code cells", col=0, row=0),
                S("t", "Transform", "step", "scissors", "each code cell", sub2="upstream only: drop ! and %",
                  col=1, row=0),
                S("x", "exec", "step", "terminal", "one namespace", sub2="like one Jupyter kernel", col=2, row=0),
                S("mp", "mediapy.show_*", "step", "film", "patched: PNG and MP4", col=3, row=0),
                S("pl", "Matplotlib", "step", "chart", "savefig at the cell end", col=3, row=1),
                S("rj", "report.json", "data", "doc", "status, time, error per cell", col=3, row=2),
                S("rd", "Run directory", "data", "folder", "media/", col=4, row=0),
                S("gm", "gallery.md", "data", "doc", col=4, row=2),
            ),
            (
                E("nb", "t"), E("t", "x"), E("x", "mp"), E("x", "pl"), E("x", "rj"),
                E("mp", "rd"), E("pl", "rd"), E("rj", "gm"),
            ),
            pitch=290,
        ),
        caption="Read from left to right: each code cell is transformed and run; its pictures go to the run "
                "directory, and its status goes to the report and the gallery.",
        note="Mermaid block 2",
    ),
    # ---------------------------------------------------------------- physics_priors
    Entry(
        PP,
        grid(
            "fun-physics-priors-doors", "One prior, four learners",
            "The physics prior is the nominal pendulum: 20 % too soft and without friction. It enters the guided "
            "learner network(x, prior(x)) as one more input, the encoded learner prior(x) + network(x) as a "
            "fixed part of the output, and the informed learner network(x) as one more loss term. The black box "
            "network(x) gets no prior. All four learn from 60 noisy samples of small swings, and all four are "
            "tested outside the data, on large swings.",
            (
                S("p", "Physics prior", "input", "formula", "nominal pendulum",
                  sub2="20 % too soft, no friction", col=2, row=0),
                S("d", "60 noisy samples", "input", "points", "from small swings", col=0, row=1),
                S("g", "Guided", "step", "network", "network(x, prior(x))", sub2="prior: one more input",
                  col=1, row=1),
                S("e", "Encoded", "step", "network", "prior(x) + network(x)", sub2="prior: fixed output part",
                  col=2, row=1),
                S("i", "Informed", "step", "network", "network(x)", sub2="prior: one more loss term",
                  col=3, row=1),
                S("b", "Black box", "step", "box", "network(x)", sub2="no prior", col=4, row=1),
                S("t", "Test", "guard", "bullseye", "outside the data: large swings", col=2.5, row=2),
            ),
            (E("d", "g"),),
            pitch=300,
        ),
        caption="Read from the top: the prior enters three learners in three ways (the blue line under each "
                "learner), the samples feed all four, and all four meet the same test outside the data.",
        note="Mermaid block 0",
        loops=(Loop("p", "g", dashed=False), Loop("p", "e", dashed=False), Loop("p", "i", dashed=False),
               Loop("d", "e", dashed=False, via="above"), Loop("d", "i", dashed=False, via="above"),
               Loop("d", "b", dashed=False, via="above"),
               Loop("g", "t", dashed=False), Loop("e", "t", dashed=False), Loop("i", "t", dashed=False),
               Loop("b", "t", dashed=False)),
    ),
    Entry(
        PP,
        grid(
            "fun-physics-priors-architecture", "The files of the physics priors lesson",
            "catalog.py loads, counts and selects the catalog of the survey (a submodule: exports/papers.csv and "
            "bib/) and writes results/catalog_stats.json and results/catalog_extract.json, the rows of the "
            "selected references. nets.py (perceptron, Adam loop) feeds routes.py (pendulum, four learners) and "
            "lagrangian.py (cart with a pole, two learners); both feed experiments.py (E1 to E7, one process for "
            "each training), which writes results/physics_priors_results.json, results/curves.json and "
            "figures/. report.py takes the two catalog files, the results, repo_map.py (one row for each class) "
            "and the results files of 5 other lessons, and writes MAP.md, READING_LIST.md and the tables of "
            "this README.",
            (
                S("s", "Catalog", "input", "book", "survey submodule", sub2="exports/papers.csv, bib/",
                  col=0, row=0),
                S("c", "catalog.py", "step", "search", "load, counts, select", col=1, row=0),
                S("st", "Catalog stats", "data", "chart", sub2="results/catalog_stats.json", col=2, row=0),
                S("ex", "Catalog extract", "data", "table", "rows of selected references",
                  sub2="results/catalog_extract.json", col=2, row=1),
                S("n", "nets.py", "input", "network", "perceptron, Adam loop", col=0, row=2),
                S("r", "routes.py", "step", "balance", "pendulum, four learners", col=1, row=2),
                S("l", "lagrangian.py", "step", "formula", "cart-pole, two learners", col=1, row=3),
                S("x", "experiments.py", "step", "terminal", "E1 to E7", col=2, row=2),
                S("res", "Results", "data", "database", "results, curves, figures/",
                  sub2="physics_priors_results.json", col=3, row=2),
                S("m", "repo_map.py", "input", "map", "one row for each class", col=4, row=1),
                S("rep", "report.py", "step", "doc", col=4, row=2),
                S("o", "5 other lessons", "input", "folder", "their results files", col=4, row=3),
                S("map", "MAP.md", "data", "map", col=5, row=1),
                S("rl", "READING_LIST.md", "data", "book", col=5, row=2),
                S("rm", "README tables", "data", "table", col=5, row=3),
            ),
            (
                E("s", "c"), E("c", "st"), E("c", "ex"), E("n", "r"), E("n", "l"), E("r", "x"), E("l", "x"),
                E("x", "res"), E("res", "rep"), E("st", "rep"), E("ex", "rep"),
                E("rep", "map"), E("rep", "rl"), E("rep", "rm"),
            ),
            pitch=300,
            margin=160,
        ),
        caption="Read from left to right: the catalog files (top) and the experiment results (middle) meet in "
                "report.py, which writes MAP.md, the reading list and the README tables.",
        note="Mermaid block 1",
        loops=(Loop("m", "rep", dashed=False), Loop("o", "rep", dashed=False, via="above")),
    ),
    # ---------------------------------------------------------------- tsdf_mapping
    Entry(
        TSDF,
        grid(
            "fun-tsdf-pipeline", "From depth images to a cost map and the arm clearance",
            "Depth images and camera poses (scenes.py: MuJoCo ray casting) and the robot mask "
            "(so101_map.build_map with hide_arm=True) go into step 1, the TSDF (tsdf.integrate). Step 2 computes "
            "the ESDF (esdf.esdf), and step 3 extracts the mesh (mesh.extract_mesh). From the ESDF come the 2D "
            "cost map (esdf.obstacle_slice and cost_map) and step 4, the arm clearance (collision.clearance).",
            (
                S("d", "Depth images", "input", "camera", "and camera poses", sub2="scenes.py: MuJoCo ray casting",
                  col=0, row=0),
                S("r", "Robot mask", "input", "mask", "so101_map.build_map", sub2="hide_arm=True", col=0, row=1),
                S("t", "1. TSDF", "step", "layers", "tsdf.integrate", col=1, row=0),
                S("e", "2. ESDF", "step", "map", "esdf.esdf", col=2, row=0),
                S("m", "3. Mesh", "step", "box", "mesh.extract_mesh", col=2, row=1),
                S("c2", "2D cost map", "data", "table", "obstacle_slice + cost_map", col=3, row=0),
                S("cl", "4. Arm clearance", "step", "shield", "collision.clearance", col=3, row=1),
            ),
            (E("d", "t"), E("r", "t"), E("t", "e"), E("t", "m"), E("e", "c2"), E("e", "cl")),
            pitch=290,
        ),
        caption="Read from left to right: the depth images and the robot mask make the TSDF; the ESDF gives the "
                "cost map and the clearance of the arm.",
        note="Mermaid block 0",
    ),
]
