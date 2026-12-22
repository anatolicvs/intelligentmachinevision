# SPDX-License-Identifier: Apache-2.0
"""Figures of the mobile robotics course: mobile_robotics/README.md, the sheets and the lectures.

Regenerate: python3 -m tools.readme_figures all --area mobile_robotics
"""
from __future__ import annotations

from tools.readme_figures.core import E, Entry, S, grid
from tools.readme_figures.render import Loop

MR = "mobile_robotics"

ENTRIES = [
    # ---------------------------------------------------------------- course README
    Entry(
        f"{MR}/README.md",
        grid(
            "mr-course-loop", "The loop of one lesson",
            "Read the lecture deck, then the lesson README with the idea and an analogy. Fill in exercise.py and "
            "run check.py. OPEN or FAIL sends you back to exercise.py; DONE lets you run run.py for the figures "
            "and numbers. Then teach back and do the gap check, and go on to the next sheet.",
            (
                S("s", "Slides", "input", "book", "lecture deck", col=0, row=0),
                S("l", "Lesson README", "step", "doc", "idea, analogy", col=1, row=0),
                S("e", "exercise.py", "step", "exercise", "you fill in", col=2, row=0),
                S("c", "check.py run", "guard", "shield", col=3, row=0),
                S("r", "run.py", "step", "chart", "figures, numbers", col=4, row=0),
                S("t", "Teach back", "step", "chat", "gap check", col=5, row=0),
                S("n", "Next sheet", "step", "flag", col=6, row=0),
            ),
            (E("s", "l"), E("l", "e"), E("e", "c"), E("c", "r", "DONE"), E("r", "t"), E("t", "n")),
            pitch=240,
        ),
        caption="Read from left to right; the arrow under the row sends an OPEN or FAIL result back to "
                "exercise.py.",
        note="Mermaid block 0",
        loops=(Loop("c", "e", "OPEN or FAIL", dashed=False),),
    ),
    # ---------------------------------------------------------------- lecture 15: grid SLAM
    Entry(
        f"{MR}/lecture15_grid_slam/README.md",
        grid(
            "mr-l15-particle-step", "One step of one particle of the grid RBPF",
            "A particle at t-1 has a pose x, a map m and a log weight. The guess is x (+) u from the odometry. "
            "Task 3 runs the scan matcher in the map m. If it fails, task 2 draws x_t from the motion model and "
            "adds log p(z | x_t, m) to the weight. If it finds x*, task 4 takes K points around the maximum, "
            "fits a Gaussian N(mu, Sigma), draws x_t and adds log(eta dV) to the weight. Both use task 1, "
            "p(z | x, m) in the particle's own map. The scan at x_t goes into the map m (sheet 08). Task 5: if "
            "n_eff < N/2, resample and copy the poses and maps; then the next step.",
            (
                S("p", "Particle i, t-1", "input", "points", "pose x, map m, log weight", col=0, row=0),
                S("g", "Guess", "step", "track", "x (+) u, odometry", col=1, row=0),
                S("s", "Scan matcher", "guard", "question", "Task 3, in map m", col=2, row=0),
                S("m", "Motion model", "step", "dice", "fails: Task 2, draw x_t",
                  sub2="weight += log p(z | x_t, m)", col=3, row=0),
                S("k", "Gaussian proposal", "step", "bullseye", "x*: Task 4, N(mu, Sigma)",
                  sub2="weight += log(eta dV)", col=4, row=1),
                S("l", "Likelihood", "input", "formula", "Task 1: p(z | x, m)", sub2="in the particle's own map",
                  col=4, row=2),
                S("u", "Update map", "step", "map", "m += scan at x_t", sub2="sheet 08", col=4, row=0),
                S("r", "n_eff < N/2?", "guard", "question", "Task 5", col=5, row=0),
                S("c", "Resample", "step", "refresh", "copy poses and maps", col=5, row=1),
                S("n", "Next step", "step", "flag", "no: without resampling", col=6, row=1),
            ),
            (
                E("p", "g"), E("g", "s"), E("s", "m"), E("s", "k", bend="src"), E("m", "u"),
                E("u", "r"), E("r", "n"), E("c", "n"),
            ),
            pitch=270,
            margin=150,
        ),
        caption="Read the top row from left to right. A failed scan match takes the motion model, a found "
                "maximum x* the Gaussian proposal below; the dashed arrows show where task 1 is used.",
        note="Mermaid block 0",
        loops=(Loop("k", "u", dashed=False, via="above"), Loop("l", "k", via="above"),
               Loop("l", "m", via="above"), Loop("r", "c", "yes", dashed=False)),
    ),
    # ---------------------------------------------------------------- lecture 16: graph SLAM
    Entry(
        f"{MR}/lecture16_graph_slam/README.md",
        grid(
            "mr-l16-graph-slam", "The back end of graph SLAM",
            "The front end (odometry, place recognition) gives the edges z and Omega of the pose graph. Task 1 "
            "computes the error e and the Jacobians A and B. Task 2 builds the sparse H and b and fixes one pose. "
            "Solve H dx = -b, then x = x + dx and wrap the angles. Task 3: while the cost still falls, go back to "
            "task 1; then the map comes from the poses. Task 4, the kernel weights, acts on H and b; task 5, the "
            "sparsity and the ordering, acts on the solve.",
            (
                S("k", "Kernel weights", "input", "weight", "Task 4", col=3, row=0),
                S("o", "Sparsity, ordering", "input", "stack", "Task 5", col=4, row=0),
                S("f", "Front end", "input", "lidar", "odometry, place recognition", col=0, row=1),
                S("g", "Pose graph", "step", "graph", col=1, row=1),
                S("e", "Error, Jacobians", "step", "sigma", "Task 1: e, A, B", col=2, row=1),
                S("s", "Sparse H, b", "step", "matrix", "Task 2: fix one pose", col=3, row=1),
                S("d", "Solve", "step", "axes", "H dx = -b", col=4, row=1),
                S("u", "Update", "step", "refresh", "x = x + dx, wrap angles", col=4, row=2),
                S("t", "Cost still falls?", "guard", "question", "Task 3", col=3, row=2),
                S("m", "Map", "data", "map", "from the poses", col=2, row=2),
            ),
            (
                E("f", "g", "edges z, Omega"), E("g", "e"), E("e", "s"), E("s", "d"), E("u", "t"),
                E("t", "m", "no"),
            ),
            pitch=290,
        ),
        caption="Read the middle row from left to right, then the lower row from right to left. While the cost "
                "falls, the arrow goes back to task 1; tasks 4 and 5 act from above.",
        note="Mermaid block 0",
        loops=(Loop("k", "s"), Loop("o", "d"), Loop("d", "u", dashed=False),
               Loop("t", "e", "yes", dashed=False, via="above")),
    ),
    # ---------------------------------------------------------------- sheet 00
    Entry(
        f"{MR}/sheet00_setup/README.md",
        grid(
            "mr-s00-workflow", "How to work through sheet 00",
            "Read the task in this README, fill in exercise.py and run check.py run --sheet 00. OPEN or FAIL "
            "sends you back to exercise.py; DONE lets you run run.py --target exercise. Compare the result with "
            "figures/ and solution.py, then answer the teach-back questions.",
            (
                S("a", "Read the task", "input", "book", "in this README", col=0, row=0),
                S("b", "Fill in", "step", "exercise", "exercise.py", col=1, row=0),
                S("c", "check.py run", "guard", "shield", "--sheet 00", col=2, row=0),
                S("d", "run.py", "step", "terminal", "--target exercise", col=3, row=0),
                S("e", "Compare", "step", "eye", "figures/, solution.py", col=4, row=0),
                S("f", "Teach back", "step", "chat", "answer the questions", col=5, row=0),
            ),
            (E("a", "b"), E("b", "c"), E("c", "d", "DONE"), E("d", "e"), E("e", "f")),
        ),
        caption="Read from left to right; the arrow under the row sends an OPEN or FAIL result back to "
                "exercise.py.",
        note="Mermaid block 0",
        loops=(Loop("c", "b", "OPEN or FAIL", dashed=False),),
    ),
    # ---------------------------------------------------------------- sheet 01
    Entry(
        f"{MR}/sheet01_transforms/README.md",
        grid(
            "mr-s01-frames", "A laser point through three frames",
            "The range r and the beam angle a give the point r (cos a, sin a) in the laser frame. T_robot_laser = "
            "T(0.2, 0, pi) takes it into the robot frame, and T_world_robot = T(1.0, 0.5, pi/4) into the world "
            "frame. Each arrow is one matrix product.",
            (
                S("s", "Range, angle", "input", "lidar", "r and a", col=0, row=0),
                S("l", "Laser frame", "step", "axes", "the point", col=1, row=0),
                S("r", "Robot frame", "step", "base", "the point", col=2, row=0),
                S("w", "World frame", "data", "map", "the point", col=3, row=0),
            ),
            (E("s", "l", "r (cos a, sin a)"), E("l", "r", "T_robot_laser = T(0.2, 0, pi)"),
             E("r", "w", "T_world_robot = T(1.0, 0.5, pi/4)")),
            pitch=450,
        ),
        caption="Read from left to right; each arrow is one matrix product, written on the arrow.",
        note="Mermaid block 0",
    ),
    # ---------------------------------------------------------------- sheet 02
    Entry(
        f"{MR}/sheet02_locomotion/README.md",
        grid(
            "mr-s02-command", "One wheel command moves the robot in four steps",
            "The command (v_l, v_r, t) gives the speed v = (v_r + v_l) / 2 and the turn rate omega = (v_r - v_l) "
            "/ l. The robot turns by dtheta = omega t and moves the chord v t sinc(dtheta / 2) along "
            "theta + dtheta / 2. The result is the new pose (x', y', theta + dtheta).",
            (
                S("c", "Command", "input", "dial", "(v_l, v_r, t)", col=0, row=0),
                S("vw", "Speeds", "step", "formula", "v = (v_r + v_l) / 2", sub2="omega = (v_r - v_l) / l",
                  col=1, row=0),
                S("t", "Turn", "step", "refresh", "dtheta = omega t", col=2, row=0),
                S("m", "Move the chord", "step", "track", "v t sinc(dtheta / 2)", sub2="along theta + dtheta / 2",
                  col=3, row=0),
                S("p", "New pose", "data", "pin", "(x', y', theta + dtheta)", col=4, row=0),
            ),
            (E("c", "vw"), E("vw", "t"), E("t", "m"), E("m", "p")),
            pitch=280,
        ),
        caption="Read from left to right: from the wheel speeds to the new pose.",
        note="Mermaid block 0",
    ),
    # ---------------------------------------------------------------- sheet 03
    Entry(
        f"{MR}/sheet03_bayes/README.md",
        grid(
            "mr-s03-bayes-step", "One step of the Bayes filter",
            "The action u turns the prior P(x0) into the prediction P(x1 given u): the sum over x0 of "
            "P(x1 given u, x0) P(x0). The reading z turns the prediction into the posterior P(x1 given z, u): "
            "multiply by P(z given x1) and normalize.",
            (
                S("p", "Prior", "input", "chart", "P(x0)", col=0, row=0),
                S("b", "Prediction", "step", "sigma", "P(x1 given u)", sub2="sum over x0: P(x1 | u, x0) P(x0)",
                  col=1, row=0),
                S("q", "Posterior", "data", "chart", "P(x1 given z, u)", sub2="times P(z | x1), normalize",
                  col=2, row=0),
            ),
            (E("p", "b", "action u"), E("b", "q", "reading z")),
            pitch=340,
        ),
        caption="Read from left to right: the action predicts, the reading corrects. The blue lines give the "
                "formula of each step.",
        note="Mermaid block 0",
    ),
    # ---------------------------------------------------------------- sheet 04
    Entry(
        f"{MR}/sheet04_sampling_motion/README.md",
        grid(
            "mr-s04-sampling", "From uniform numbers to motion samples",
            "Uniform numbers (rng.random, rng.uniform) feed three ways to normal samples N(mu, var): Ex 1a, half "
            "the sum of 12; Ex 1b, rejection; Ex 1c, Box-Muller. Ex 1d times them with timeit. Ex 2a, "
            "sample_motion_model, uses the normal samples, and Ex 2b and 2c draw 5000 poses with it. Apart from "
            "that, Ex 3 finds the circle center from the velocities v, w and from two poses.",
            (
                S("u", "Uniform numbers", "input", "dice", "rng.random, rng.uniform", col=0, row=1),
                S("a", "Ex 1a", "step", "sigma", "half the sum of 12", col=1, row=0),
                S("b", "Ex 1b", "step", "funnel", "rejection", col=1, row=1),
                S("c", "Ex 1c", "step", "wave", "Box-Muller", col=1, row=2),
                S("n", "Normal samples", "data", "points", "N(mu, var)", col=2, row=1),
                S("t", "Ex 1d", "step", "clock", "timeit", col=3, row=0),
                S("m", "Ex 2a", "step", "base", "sample_motion_model", col=3, row=1),
                S("s", "Ex 2b, 2c", "step", "points", "5000 poses", col=4, row=1),
                S("v", "Velocities", "input", "dial", "v, w", col=2, row=3),
                S("k", "Ex 3", "step", "bullseye", "circle center", col=3, row=3),
                S("p", "Two poses", "input", "pin", col=4, row=3),
            ),
            (
                E("u", "a"), E("u", "b"), E("u", "c"), E("a", "n"), E("b", "n"), E("c", "n"),
                E("n", "t"), E("n", "m"), E("m", "s"), E("v", "k"), E("p", "k"),
            ),
            pitch=270,
        ),
        caption="Read from left to right: three ways from uniform to normal samples, then the motion model. "
                "The bottom row, Ex 3, stands on its own.",
        note="Mermaid block 0",
    ),
    # ---------------------------------------------------------------- sheet 05
    Entry(
        f"{MR}/sheet05_sensor_models/README.md",
        grid(
            "mr-s05-likelihood", "From a place to a likelihood",
            "A place m or a pose x gives the expected reading: distance and bearing. With the reading z it gives "
            "the likelihood p(z given m), a product of normal densities. The likelihood goes into Bayes rule with "
            "a prior, p(m given z), and into two checks: the integral over z is 1, and samples follow the "
            "density.",
            (
                S("m", "Place or pose", "input", "pin", "m or x", col=0, row=0),
                S("h", "Expected reading", "step", "ruler", "distance, bearing", col=1, row=0),
                S("z", "Reading z", "input", "lidar", col=1, row=1),
                S("l", "Likelihood", "step", "sigma", "p(z given m)", sub2="product of normal densities",
                  col=2, row=0),
                S("p", "Bayes rule", "step", "balance", "with a prior: p(m given z)", col=3, row=0),
                S("c", "Checks", "guard", "shield", "integral over z = 1", sub2="samples follow the density",
                  col=3, row=1),
            ),
            (E("m", "h"), E("h", "l"), E("z", "l"), E("l", "p"), E("l", "c")),
            pitch=280,
        ),
        caption="Read from left to right: the expected reading and the real reading meet in the likelihood.",
        note="Mermaid block 0",
    ),
    # ---------------------------------------------------------------- sheet 06
    Entry(
        f"{MR}/sheet06_discrete_pf/README.md",
        grid(
            "mr-s06-particle-filter", "The particle filter of sheet 06",
            "The particles start global. Ex 2a moves them with the odometry and noise, Ex 2b weights them with "
            "the range-only p(z given x), and Ex 2c resamples them with stochastic universal sampling; then the "
            "next step moves them again. The mean pose is judged with residuals on the course data and with the "
            "error to the truth on simulated data.",
            (
                S("s", "Particles", "input", "points", "global start", col=0, row=0),
                S("a", "Ex 2a: move", "step", "track", "odometry + noise", col=1, row=0),
                S("b", "Ex 2b: weight", "step", "weight", "range-only p(z given x)", col=2, row=0),
                S("c", "Ex 2c: resample", "step", "dice", "stochastic universal sampling", col=3, row=0),
                S("e", "Mean pose", "data", "pin", col=4, row=0),
                S("r", "Judge", "guard", "chart", "course data: residuals", sub2="simulated: error to truth",
                  col=5, row=0),
            ),
            (E("s", "a"), E("a", "b"), E("b", "c"), E("c", "e"), E("e", "r")),
            pitch=300,
        ),
        caption="Read from left to right; the arrow under the row is the next step of the filter.",
        note="Mermaid block 0",
        loops=(Loop("c", "a", "next step", dashed=False),),
    ),
    # ---------------------------------------------------------------- sheet 07
    Entry(
        f"{MR}/sheet07_ekf/README.md",
        grid(
            "mr-s07-ekf", "One step of the EKF",
            "The belief N(mu, Sigma) at t-1 and the odometry u_t (rot1, trans, rot2) give the prediction "
            "mu_bar = g(u, mu) and Sigma_bar = G Sigma G^T + Q. The ranges z_t to known landmarks give the "
            "correction K = Sigma_bar H^T (H Sigma_bar H^T + R)^-1 and mu = mu_bar + K (z - h(mu_bar)). The "
            "result is the belief N(mu, Sigma) at t, which starts the next step.",
            (
                S("b0", "Belief at t-1", "input", "chart", "N(mu, Sigma)", col=0, row=0),
                S("u", "Odometry u_t", "input", "track", "rot1, trans, rot2", col=0, row=1),
                S("p", "Prediction", "step", "formula", "mu_bar = g(u, mu)", sub2="Sigma_bar = G Sigma G^T + Q",
                  col=1, row=0),
                S("z", "Ranges z_t", "input", "lidar", "to known landmarks", col=1, row=1),
                S("c", "Correction", "step", "formula", "K = Sigma_bar H^T (H Sigma_bar H^T + R)^-1",
                  sub2="mu = mu_bar + K (z - h(mu_bar))", col=2, row=0),
                S("b1", "Belief at t", "data", "chart", "N(mu, Sigma)", col=3, row=0),
            ),
            (E("b0", "p"), E("u", "p"), E("p", "c"), E("z", "c"), E("c", "b1")),
            pitch=420,
        ),
        caption="Read from left to right: the odometry joins the prediction, the ranges join the correction, "
                "and the arrow above the row starts the next step.",
        note="Mermaid block 0",
        loops=(Loop("b1", "b0", "next step", dashed=False, via="above"),),
    ),
    # ---------------------------------------------------------------- sheet 08
    Entry(
        f"{MR}/sheet08_mapping/README.md",
        grid(
            "mr-s08-log-odds", "One reading updates the occupancy grid",
            "A reading z_t at a known pose x_t gives the perceptual field: the cells that the beam touches. The "
            "inverse sensor model gives p(m_i | z_t, x_t) for each cell, and the log odds update for each cell "
            "is l_t = l_t-1 + l(p) - l_0. The map is p = 1 - 1 / (1 + e^l). The next reading starts again at the "
            "perceptual field.",
            (
                S("z", "Reading z_t", "input", "lidar", "at known pose x_t", col=0, row=0),
                S("f", "Perceptual field", "step", "search", "cells the beam touches", col=1, row=0),
                S("i", "Inverse sensor model", "step", "eye", "p(m_i | z_t, x_t) per cell", col=2, row=0),
                S("l", "Log odds update", "step", "sigma", "l_t = l_t-1 + l(p) - l_0", sub2="per cell",
                  col=3, row=0),
                S("m", "Map", "data", "map", "p = 1 - 1 / (1 + e^l)", col=4, row=0),
            ),
            (E("z", "f"), E("f", "i"), E("i", "l"), E("l", "m")),
            pitch=290,
        ),
        caption="Read from left to right; the arrow under the row brings the next reading back to the "
                "perceptual field.",
        note="Mermaid block 0",
        loops=(Loop("l", "f", "next reading", dashed=False),),
    ),
    # ---------------------------------------------------------------- sheet 09
    Entry(
        f"{MR}/sheet09_fastslam/README.md",
        grid(
            "mr-s09-fastslam", "One step of FastSLAM in sheet 09",
            "The particle set at t-1 holds N times a pose, one 2x2 EKF for each landmark and a log weight. "
            "(a) sample_motion_model moves each pose with its own odometry noise. For each reading (id j, range, "
            "bearing): a new landmark j gets (b) init_landmark with mu = h^-1(z, x) and Sigma = H^-1 Q_t H^-T; "
            "a landmark seen before gets (b) update_landmark, the EKF update with log w += log N(z - z_hat; 0, "
            "Q). Then (c) resample_particles uses stochastic universal sampling and copies the maps. The result "
            "is the particle set at t.",
            (
                S("s", "Particles at t-1", "input", "points", "N x (pose, EKFs, log w)", col=0, row=0),
                S("a", "(a) sample_motion_model", "step", "track", "own odometry noise", col=1, row=0),
                S("r", "Each reading", "guard", "question", "id j, range, bearing", col=2, row=0),
                S("i", "(b) init_landmark", "step", "pin", "mu = h^-1(z, x)", sub2="Sigma = H^-1 Q_t H^-T",
                  col=3, row=0),
                S("u", "(b) update_landmark", "step", "refresh", "EKF update",
                  sub2="log w += log N(z - z_hat; 0, Q)", col=2, row=1),
                S("c", "(c) resample_particles", "step", "dice", "stochastic universal sampling",
                  sub2="copy the maps", col=3, row=1),
                S("s2", "Particles at t", "data", "points", col=4, row=1),
            ),
            (E("s", "a"), E("a", "r"), E("r", "i", "new"), E("u", "c"), E("c", "s2")),
            pitch=320,
            margin=160,
        ),
        caption="Read the top row from left to right, then down: a new landmark is initialized, a landmark "
                "seen before gets the EKF update, and both go to resampling.",
        note="Mermaid block 0",
        loops=(Loop("r", "u", "seen", dashed=False), Loop("i", "c", dashed=False)),
    ),
    # ---------------------------------------------------------------- sheet 10
    Entry(
        f"{MR}/sheet10_icp/README.md",
        grid(
            "mr-s10-icp", "The ICP loop",
            "1 select points of the current scan. 3 pair each point with its closest reference point. 4 reject "
            "pairs by distance or by trimming. 2 weight the pairs. Solve the motion with the SVD or point-to-"
            "line, and move the current scan. While the error still falls, pair again; then output the pose.",
            (
                S("s", "1. Select", "input", "points", "points of the current scan", col=0, row=0),
                S("a", "3. Pair", "step", "graph", "closest reference point", col=1, row=0),
                S("r", "4. Reject", "step", "funnel", "distance or trimmed", col=2, row=0),
                S("w", "2. Weight", "step", "weight", "the pairs", col=3, row=0),
                S("m", "Solve motion", "step", "matrix", "SVD or point-to-line", col=4, row=0),
                S("p", "Move", "step", "track", "the current scan", col=4, row=1),
                S("e", "Error still falls?", "guard", "question", col=3, row=1),
                S("o", "Pose", "data", "pin", "the output", col=2, row=1),
            ),
            (E("s", "a"), E("a", "r"), E("r", "w"), E("w", "m"), E("p", "e"), E("e", "o", "no")),
            pitch=280,
        ),
        caption="Read the top row from left to right, then the lower row from right to left. The numbers are "
                "the four stages of the deck; while the error falls, the arrow goes back to the pairing.",
        note="Mermaid block 0",
        loops=(Loop("m", "p", dashed=False), Loop("e", "a", "yes", dashed=False, via="above")),
    ),
    # ---------------------------------------------------------------- sheet 11
    Entry(
        f"{MR}/sheet11_planning/README.md",
        grid(
            "mr-s11-search", "One loop of Dijkstra and A*",
            "From the open cells, pick the cell with the smallest f = g + factor * h and close it. If it is the "
            "goal, follow the predecessors back: that is the path. If not, take its 8 neighbours (Ex 1a), the "
            "edge cost of each step (Ex 1b), and update g and the predecessor if cheaper (Ex 1c); the neighbours "
            "go into the open cells.",
            (
                S("o", "Open cells", "input", "table", col=0, row=0),
                S("s", "Pick a cell", "step", "search", "smallest f = g + factor * h", col=1, row=0),
                S("c", "Close it", "step", "lock", col=2, row=0),
                S("g", "Goal?", "guard", "question", col=3, row=0),
                S("p", "Path", "data", "track", "follow the predecessors", col=4, row=0),
                S("n", "Ex 1a", "step", "graph", "its 8 neighbours", col=3, row=1),
                S("e", "Ex 1b", "step", "ruler", "edge cost of each step", col=2, row=1),
                S("u", "Ex 1c", "step", "refresh", "if cheaper: g, predecessor", col=1, row=1),
            ),
            (E("o", "s"), E("s", "c"), E("c", "g"), E("g", "p", "yes"), E("n", "e"), E("e", "u")),
            pitch=280,
        ),
        caption="Read the top row from left to right, then the lower row from right to left; the arrow above "
                "the lower row returns the updated cells to the open cells.",
        note="Mermaid block 0",
        loops=(Loop("g", "n", "no", dashed=False), Loop("u", "o", dashed=False, via="above")),
    ),
]
