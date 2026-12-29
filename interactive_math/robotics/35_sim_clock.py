# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.23.3", "wigglystuff==0.6.2", "numpy"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import math
    import numpy as np

    # The scene of physical_ai/lesson12_sim_time_ros2/helpers.py: a differential-drive robot starts at (0, 0, 0) and drives to GOAL.
    DT_NS, EVERY = 5_000_000, 4   # one simulator step in ns (200 steps in a second); the controller acts on every 4th step (50 Hz)
    V_MAX, W_MAX, TRACK, RADIUS = 2.0, 3.0, 0.413, 0.14   # limits (m/s, rad/s), wheel distance and wheel radius (m) of the simulator
    GOAL, K_V, V_GO, K_W, NEAR = (2.0, 1.0), 0.8, 0.6, 2.5, 0.02   # the goal (m) and the numbers of the go-to-point law, goto_command
    DT_MS, STEPS, RUNS = DT_NS / 1e6, 1000, 8   # run.py of the lesson: a free run has 1000 steps (5 s), and 8 free runs repeat it
    LATE = 500.0   # run.py: the late controller starts 0.5 s of wall clock after the simulator


@app.function
def step_pose(pose, v, w, dt):
    # from physical_ai/lesson12_sim_time_ros2/solution.py: the pose after dt seconds at constant v and w, on the exact arc
    x, y, th = pose
    half = 0.5 * w * dt
    factor = math.sin(half) / half if abs(half) > 1e-9 else 1.0 - half * half / 6.0
    chord = v * dt * factor   # the robot moves along the chord of the arc, in the direction th + w dt / 2
    return x + chord * math.cos(th + half), y + chord * math.sin(th + half), th + 2.0 * half


@app.function
def sim_step(pose, v, w):
    # make_step of helpers.py with clamp_twist and wheel_speeds of solution.py: one simulator step
    v, w = max(-V_MAX, min(V_MAX, v)), max(-W_MAX, min(W_MAX, w))
    half = 0.5 * TRACK * w
    left, right = (v - half) / RADIUS, (v + half) / RADIUS   # the wheel speeds in rad/s, then back to the twist of the body
    return step_pose(pose, RADIUS * (left + right) / 2.0, RADIUS * (right - left) / TRACK, DT_NS * 1e-9)


@app.function
def goto_command(pose):
    # goto_command of helpers.py: the speed grows with the distance to the goal, the turn rate with the heading error
    dx, dy = GOAL[0] - pose[0], GOAL[1] - pose[1]
    dist = math.hypot(dx, dy)
    if dist < NEAR:
        return 0.0, 0.0
    err = math.atan2(dy, dx) - pose[2]
    err = math.atan2(math.sin(err), math.cos(err))
    return min(K_V * dist, V_GO) * max(0.0, math.cos(err)), K_W * err


@app.function
def may_step(step, every, command_step):
    # from solution.py: the simulator may leave a control step only after the command of that step arrived
    return step % every != 0 or command_step == step


@app.function
def run(steps=STEPS, lockstep=True, late=0.0, jitter=0.0, seed=0):
    # run, SimNode.step and ControllerNode of helpers.py without ROS. The wall clock is a number: late and jitter are in ms.
    ticks = late + EVERY * DT_MS * np.arange(1, steps // EVERY + 2)   # free run: the timer of the controller, 20 ms of wall clock
    ticks = ticks + np.random.default_rng(seed).uniform(-jitter, jitter, ticks.size)
    pose, cmd, odom, used, n = (0.0, 0.0, 0.0), (0.0, 0.0), [], [], 0
    for k in range(steps):
        odom.append(pose)   # the simulator publishes the odometry of step k with the stamp k dt
        if lockstep and not may_step(k, EVERY, used[-1] if used else None):   # it waits here, however long the answer takes
            cmd = goto_command(pose)   # the controller answers the odometry of this control step
            used.append(k)
        while not lockstep and n < ticks.size and ticks[n] < k * DT_MS:   # free run: step k comes at k dt of wall clock
            cmd = goto_command(odom[int(ticks[n] // DT_MS)])   # a tick answers the newest odometry; the newest command wins
            used.append(k)
            n += 1
        pose = sim_step(pose, *cmd)
    return np.array(odom + [pose]), used   # the poses of steps 0 to `steps`, and the steps at which a command took effect


@app.function
def distance(a, b):
    # deviation of run.py: the distance of two paths at the same simulation time
    return np.hypot(a[:, 0] - b[:, 0], a[:, 1] - b[:, 1])


@app.function
def course_numbers():
    # numbers that the lesson measured with ROS 2: name -> (results file, key, value as the text shows it)
    lock, free, file = "lockstep.", "free_run.", "physical_ai/lesson12_sim_time_ros2/figures/results.json"
    keys = {"final_x": (lock + "final_xy_m.0", 1.982732), "final_y": (lock + "final_xy_m.1", 0.99),
            "commands": (lock + "commands_used", 500), "lock_steps": (lock + "steps", 2000),
            "same_path": (lock + "same_path_both_start_orders", True), "sim_s": ("clock.sim_seconds", 10), "wall_s": ("clock.wall_seconds", 0.96),
            "late_step": (free + "first_command_step_controller_late", 105), "late_m": (free + "controller_late_max_deviation_m", 0.315),
            "step4_m": (free + "max_deviation_from_lockstep_m.3", 0.012), "step5_m": (free + "max_deviation_from_lockstep_m.0", 0.015),
            "group_m": (free + "max_distance_to_free_run_1_m.2", 0.003), "runs": (free + "runs", 8), "free_steps": (free + "steps", 1000),
            **{f"first {i}": (free + f"first_command_step.{i}", step) for i, step in enumerate((5, 5, 5, 4, 5, 5, 5, 4))}}
    return {name: (file, key, value) for name, (key, value) in keys.items()}


@app.function
def test_simulator_and_lockstep_equal_the_lesson():
    n, r = {name: value for name, (_, _, value) in course_numbers().items()}, 0.5 / 1.2
    turn = [1.0 - r * math.sin(0.3) + r * math.sin(0.54), 2.0 + r * math.cos(0.3) - r * math.cos(0.54), 0.54]   # about the centre
    line = [1.0 + 0.1 * math.cos(0.3), 2.0 + 0.1 * math.sin(0.3), 0.3]
    assert np.allclose(step_pose((1.0, 2.0, 0.3), 0.5, 1.2, 0.2), turn, atol=1e-12)
    assert np.allclose(step_pose((1.0, 2.0, 0.3), 0.5, 0.0, 0.2), line, atol=1e-15)
    assert np.allclose(sim_step((0.0, 0.0, 0.0), 5.0, 0.0), (V_MAX * DT_NS * 1e-9, 0.0, 0.0))   # the limit of the speed
    assert may_step(1, 4, None) and may_step(7, 4, 4) and may_step(8, 4, 8) and not may_step(0, 4, None) and not may_step(8, 4, 4)
    odom, used = run(n["lock_steps"])   # the lockstep run of the lesson: 10 s
    assert used == list(range(0, n["lock_steps"], EVERY)) and len(used) == n["commands"]
    assert (round(odom[-1, 0], 6), round(odom[-1, 1], 6)) == (n["final_x"], n["final_y"])


@app.function
def test_free_run_equals_the_lesson():
    n, lock = {name: value for name, (_, _, value) in course_numbers().items()}, run()[0]
    assert (STEPS, RUNS) == (n["free_steps"], n["runs"])
    late, used = run(lockstep=False, late=LATE)
    assert used[0] == n["late_step"] and round(distance(late, lock).max(), 3) == n["late_m"]
    (five, at5), (four, at4) = run(lockstep=False), run(lockstep=False, late=-0.5)   # a first tick at 20 ms, and one just before
    assert (at5[0], at4[0]) == (5, 4) and {n[f"first {i}"] for i in range(RUNS)} == {4, 5}
    assert round(distance(five, lock).max(), 3) == n["step5_m"] and round(distance(four, lock).max(), 3) == n["step4_m"]
    assert round(distance(five, four).max(), 3) == n["group_m"] and set(np.diff(at5)) == {EVERY}


@app.function
def test_the_answers():
    lock, n, step = run()[0], {name: value for name, (_, _, value) in course_numbers().items()}, V_GO * DT_NS * 1e-9
    for late, jitter, seed in ((LATE, 0.0, 0), (0.0, 1.0, 3), (900.0, 10.0, 7)):   # lockstep: no wall-clock number moves the path
        assert np.array_equal(run(late=late, jitter=jitter, seed=seed)[0], lock) and n["same_path"]
    late, punctual = run(lockstep=False, late=LATE)[0], run(lockstep=False)[0]
    assert not late[:n["late_step"] + 1].any() and np.array_equal(late[100:], punctual[:-100])   # answer 1: still, then the same drive
    assert abs(step * n["late_step"] - distance(late, lock).max()) < 1e-4   # speed times delay
    free = {j: [run(lockstep=False, jitter=j, seed=seed) for seed in range(1, RUNS + 1)] for j in (0.0, 0.5, 1.0, 4.5, 10.0)}
    apart = {j: max(distance(a, b).max() for a, _ in runs for b, _ in runs) for j, runs in free.items()}
    first = {j: {used[0] for _, used in runs} for j, runs in free.items()}
    assert apart[0.0] == 0.0 and first[0.0] == {5}   # answer 2: without jitter the free runs are one path
    assert first[1.0] == {4, 5} and abs(apart[1.0] - step) < 1e-4 and apart[1.0] > 4 * V_GO * 1e-3   # a whole step, not 1 ms of driving
    assert all(np.array_equal(a, b) for j in (0.5, 4.5) for (a, _), (b, _) in zip(free[j], free[1.0]))   # the size does not count
    assert len(first[10.0]) > 2 and abs(apart[10.0] - step * (max(first[10.0]) - min(first[10.0]))) < 1e-4   # each step adds as much


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    lock, cn = run()[0], {name: value for name, (_, _, value) in course_numbers().items()}
    shown = np.r_[0:12, 12:STEPS + 1:4]   # the plots draw the first steps and then each control step
    t = shown * (DT_NS * 1e-9)   # their simulation time in s; a browser has 32-bit integers, too small for steps times ns

    def number(latex, note, **parameter):
        return mo.ui.anywidget(TangleLatex(latex=latex, parameters={"v": parameter}, notes={"v": note}, theme="light"))

    def plot(base, free, y, label):   # blue: lockstep, orange: one line for each free run
        return ObservablePlot("""Plot.plot({
            width, height, marginLeft: 60, marginRight: 20, marginTop: 34, marginBottom: 48, style: { fontSize: "15px" },
            x: { label: "simulation time (s)" }, y: { domain: y, grid: true, label },
            marks: [
                Plot.line(base, { stroke: "#246bce", strokeWidth: 7 }),
                Plot.line(free, { x: "0", y: "1", z: "2", stroke: "#b45b1b", strokeWidth: 2.5 }),
            ] })""", variables={"base": np.c_[t, base[shown]].tolist(), "y": y, "label": label,
                                "free": [[a, b, i] for i, line in enumerate(free) for a, b in zip(t.tolist(), line[shown].tolist())]},
            width=640, height=360)
    return cn, lock, mo, number, plot


@app.cell(hide_code=True)
def _(mo, number):
    start = number(r"t_n = \note{v}{\tangle{v}}\,\mathrm{ms} + (n + 1) \cdot 20\,\mathrm{ms}", "start of the controller",
                   value=0, min_value=0, max_value=1000, step=50, digits=0, color="#6f5cbd")
    mo.vstack([mo.md(rf"""
    # Who owns the clock: lockstep and free run

    A robot program can run against a simulator instead of a robot: software in the loop (SIL).
    Now two clocks exist. The simulator counts simulation time: its step count times {DT_MS:g} ms. The computer has a wall clock.
    Source: [`physical_ai/lesson12_sim_time_ros2`](../../physical_ai/lesson12_sim_time_ros2/README.md).
    The lesson's test repeats bit for bit: the simulator owns the clock, and the controller acts on simulator steps.
    The lesson runs both sides as ROS 2 nodes. This page carries its simulator, its controller and its timing in NumPy.

    The scene of the lesson: a differential-drive robot starts at (0, 0) m. It drives to the goal ({GOAL[0]:g}, {GOAL[1]:g}) m.
    The simulator moves the robot on an exact arc, {10**9 // DT_NS} steps in a second.
    Every {EVERY}th step is a control step. There the controller sets a speed $v$ and a turn rate $\omega$ (`goto_command` in `helpers.py`):
    $v = \min({K_V}\,d,\ {V_GO}) \cdot \max(0, \cos e)$ and $\omega = {K_W}\,e$.
    Here $d$ is the distance to the goal and $e$ is the heading error.

    The lesson joins the two sides in two ways (`SimNode` and `ControllerNode` in `helpers.py`):

    | | The simulator | The controller |
    |:---|:---|:---|
    | lockstep | waits at each control step for the command of that step | answers the odometry of each control step |
    | free run | follows the wall clock and applies the newest command | answers the newest odometry on a wall-clock timer |

    ## 1. Delay: a controller that starts late

    The timer of the free-run controller ticks every {EVERY * DT_MS:g} ms of wall clock. Tick $n$ comes at this time:
    """), start, mo.md(rf"""
    A tick answers the newest odometry. On this page its command takes effect at the next simulator step.

    Predict: the controller starts {LATE:g} ms after the simulator. Which run changes, and how far? Then drag the number.
    """)])
    return (start,)


@app.cell(hide_code=True)
def _(lock, mo, plot, start):
    _free, _used = run(lockstep=False, late=float(start.values["v"]))
    mo.vstack([plot(lock[:, 0], [_free[:, 0]], [0, 2.1], "x (m)"), mo.md(f"""
    Blue: lockstep. Orange: free run. Both runs have a controller that starts {start.values["v"]:.0f} ms late.
    In free run the first command takes effect at step **{_used[0]}**.
    At the same simulation time the free robot is up to **{distance(_free, lock).max():.3f} m** from the lockstep robot.
    """)])
    return


@app.cell(hide_code=True)
def _(cn, mo, number):
    _still, _first = cn["late_step"] * DT_MS, run(lockstep=False)[1][0]
    jitter = number(r"t_n = (n + 1) \cdot 20\,\mathrm{ms} + \varepsilon_n, \qquad |\varepsilon_n| \le \note{v}{\tangle{v}}\,\mathrm{ms}",
                    "jitter", value=0.0, min_value=0.0, max_value=10.0, step=0.5, digits=1, color="#b45b1b")
    mo.vstack([mo.accordion({"The answer": mo.md(rf"""
    Only the free run changes. Its simulator follows the wall clock, so the simulation time runs without the controller.
    The robot stands still for {cn["late_step"]} steps, {_still:g} ms. After that it drives its path as before, only later.
    The robot drives at most {V_GO} m/s. So the largest distance is speed times delay:
    {V_GO} m/s × {_still / 1000:g} s = {V_GO * _still / 1000:.3f} m.
    The lesson measured the same with ROS 2: step {cn["late_step"]} and {cn["late_m"]} m.
    A punctual free-run controller is late too. Its timer ticks first after {EVERY * DT_MS:g} ms, so its first command acts at step {_first}.

    In lockstep the simulator may not leave step 0 before the command of step 0 arrived: `may_step` in `solution.py`.
    It waits {LATE:g} ms of wall clock. The simulation time stands still, so no simulator step sees the delay.
    The lesson started the controller first and {LATE:g} ms late: its two lockstep paths are equal to the last bit.
    Lockstep is also free to run faster than the wall clock.
    The lesson's {cn["sim_s"]} s of simulation time took {cn["wall_s"]} s of wall clock.
    """)}), mo.md(rf"""
    ## 2. Jitter: a timer that ticks a little early or late

    Now the controller starts on time. In the lesson the free runs still differ, and the spread depends on the load of the machine.
    This page has no second process and no load. So a seeded random number $\varepsilon_n$ moves each tick:
    """), jitter, mo.md(rf"""
    The lesson repeats its free run {cn["runs"]} times. The plot does the same with {RUNS} seeds.
    It shows how far each run is from the lockstep run at the same simulation time.

    Predict: each tick comes up to 1 ms early or late, and the robot drives {V_GO} m/s.
    How far apart are two of the free paths? Then drag the jitter.
    """)])
    return (jitter,)


@app.cell(hide_code=True)
def _(jitter, lock, mo, plot):
    _j = float(jitter.values["v"])
    _runs = [run(lockstep=False, jitter=_j, seed=seed) for seed in range(1, RUNS + 1)]
    _apart = max(distance(a, b).max() for a, _ in _runs for b, _ in _runs)
    _gaps = sorted({int(d) for _, used in _runs for d in np.diff(used)})
    _lines = [1000 * distance(path, lock) for path, _ in _runs]
    mo.vstack([plot(1000 * distance(run(jitter=_j, seed=1)[0], lock), _lines, [-1, 21], "distance to the lockstep path (mm)"), mo.md(f"""
    Orange: the {RUNS} free runs. Blue: a lockstep run with the same jitter.
    The first commands of the free runs take effect at step {", ".join(str(used[0]) for _, used in _runs)}.
    Two free paths lie up to **{1000 * _apart:.1f} mm** apart.
    Simulator steps between two commands: {" to ".join(map(str, _gaps[::max(1, len(_gaps) - 1)]))} in free run, {EVERY} in lockstep.
    """)])
    return


@app.cell(hide_code=True)
def _(cn, mo):
    _step = V_GO * DT_MS   # mm that the robot drives in one simulator step
    mo.accordion({"The answer": mo.md(rf"""
    Up to {_step:g} mm, not the {V_GO * 1.0:g} mm that the robot drives in 1 ms. The simulator applies a command only at a step.
    The first tick comes at about {EVERY * DT_MS:g} ms, and step {EVERY} comes at {EVERY * DT_MS:g} ms.
    A tick that comes 1 ms before step {EVERY} takes effect at step {EVERY}. A tick 1 ms after it takes effect at step {EVERY + 1}.
    So 1 ms of jitter becomes one whole step: {V_GO} m/s × {DT_MS:g} ms = {_step:g} mm.
    Below {DT_MS:g} ms the size of the jitter does not count. Only the side of the step counts.
    A larger jitter spreads the first command over more steps, and each step adds {_step:g} mm.
    Without jitter the {RUNS} free runs of this page are one path.

    The lesson's {cn["runs"]} runs with ROS 2 fall into two groups.
    Their first commands took effect at step {", ".join(str(cn[f"first {i}"]) for i in range(cn["runs"]))}.
    The groups lie {1000 * cn["step4_m"]:.0f} mm and {1000 * cn["step5_m"]:.0f} mm from the lockstep path.
    They lie {1000 * cn["group_m"]:.1f} mm from each other.

    In lockstep no wall-clock time is an input. The controller answers the odometry of a control step.
    The simulator waits for that answer. So {EVERY} steps lie between two commands, always.
    The lesson counted {cn["commands"]} commands in {cn["lock_steps"]} steps.
    """)})
    return


if __name__ == "__main__":
    app.run()
