# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.23.3", "wigglystuff==0.6.2", "numpy"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import numpy as np

    # the scene of physical_ai/lesson13_lerobot_data/helpers.py: the SO-101 arm and the contract of its simulated vial task
    JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
    CAMERAS = ["observation.images.ego", "observation.images.external_D455"]
    TASK_SIM, TASK_REAL = "Pick up the vial and place it in the rack", "Pick up the vial and place it in the yellow rack"
    CONTRACT = {"fps": 30, "robot_type": "so101_follower", "joints": JOINTS, "dtype": "float32", "cameras": CAMERAS,
                "tasks": [TASK_SIM], "timestamp_tolerance_s": 1e-4}
    WAYPOINTS = np.array([   # home, above the vial, down to the vial, close, lift, above the rack, open
        [0, -90, 90, 40, -60, 30], [-20, -40, 60, 50, -60, 30], [-20, -25, 55, 60, -60, 30], [-20, -25, 55, 60, -60, 2],
        [-20, -45, 60, 40, -60, 2], [25, -40, 55, 45, -30, 2], [25, -40, 55, 45, -30, 30]], float)
    MUTATIONS = ["camera", "joint", "fps", "timestamp", "dtype", "task"]
    RULES = ["fps", "robot_type", "camera", "joint", "dtype", "timestamp", "episodes", "task"]   # the rules of `validate`
    RESULTS = "physical_ai/lesson13_lerobot_data/figures/results.json"
    # key `contract` of RESULTS: the rules that each course dataset breaks (test_the_quoted_tables_equal_the_results_file)
    COURSE = {"rack_left": [], "sim_and_real": ["episodes", "task"], "real_2": ["robot_type", "task"],
              "real_50": ["camera", "task"], "augment_02": ["episodes"], "cosmos_70": ["episodes"]}
    # from run.py of the lesson: the training map of the GR00T page (input: camera), the evaluation map (camera: input)
    TRAIN, EVALUATE = {"front": "ego", "wrist": "external_D455"}, {"external_D455": "front", "ego": "wrist"}


@app.function
def scripted_episode(rng, fps=30):
    # from helpers.py (scripted_episode with its min_jerk): one demonstration as (action, state), a row for each frame
    points = WAYPOINTS + np.r_[rng.normal(0.0, 4.0, 5), 0.0] * (np.arange(len(WAYPOINTS)) > 0)[:, None]
    parts = []
    for a, b in zip(points[:-1], points[1:]):   # a smooth move between two way-points, 0.8 to 1.6 s long
        s = np.linspace(0.0, 1.0, int(fps * rng.uniform(0.8, 1.6)), endpoint=False)[:, None]
        parts.append(a + (b - a) * (10 * s**3 - 15 * s**4 + 6 * s**5))
    action = np.vstack(parts + [points[-1][None, :]])
    state = action.copy()
    for t in range(1, len(action)):   # the servo follows its target with a lag
        state[t] = state[t - 1] + 0.35 * (action[t - 1] - state[t - 1])
    state += rng.normal(0.0, 0.05, state.shape)
    return action.astype(np.float32), state.astype(np.float32)


@app.function
def make_dataset(episodes=6, fps=30, seed=7):
    # from helpers.make_dataset and solution.read_v3, cut: the columns and the tables of meta/ in memory, no parquet file
    rng = np.random.default_rng(seed)
    eps = [scripted_episode(rng, fps) for _ in range(episodes)]
    n = np.array([len(action) for action, _ in eps])
    to, frame = np.cumsum(n), np.concatenate([np.arange(k) for k in n])
    data = {"action": np.vstack([a for a, _ in eps]), "observation.state": np.vstack([s for _, s in eps]),
            "timestamp": (frame / fps).astype(np.float32), "frame_index": frame, "episode_index": np.repeat(np.arange(episodes), n)}
    index = [{"episode_index": e, "length": int(n[e]), "from": int(to[e] - n[e]), "to": int(to[e])} for e in range(episodes)]
    features = {key: {"dtype": "float32", "names": list(JOINTS)} for key in ("observation.state", "action")}
    features.update({camera: {"dtype": "video"} for camera in CAMERAS})
    return {"info": {"fps": fps, "robot_type": "so101_follower", "features": features}, "tasks": {0: TASK_SIM},
            "episodes": index, "data": data}


@app.function
def mutate(kind, n=0):
    # from helpers.mutate, cut: the small dataset in memory with one broken rule of the contract
    ds = make_dataset()
    info, data = ds["info"], ds["data"]
    if kind == "camera":       # a real camera name where the sim name belongs
        info["features"]["observation.images.wrist"] = info["features"].pop("observation.images.ego")
    if kind == "joint":        # the gripper column without its unit suffix
        info["features"]["observation.state"]["names"][-1] = info["features"]["action"]["names"][-1] = "gripper"
    if kind == "fps":
        info["fps"] = 25
    if kind == "timestamp":    # episode 1 lost its first frame: time starts at one frame
        data["timestamp"] = data["timestamp"] + np.float32(1.0 / info["fps"]) * (data["episode_index"] == 1)
    if kind == "dtype":        # the state stored as float64
        info["features"]["observation.state"]["dtype"] = "float64"
        data["observation.state"] = data["observation.state"].astype(np.float64)
    if kind == "task":         # the words of the real runs
        ds["tasks"] = {0: TASK_REAL}
    if kind == "episodes":     # not in helpers.mutate: the index range of episode 1 ends n rows too far
        ds["episodes"][1]["to"] += n
    return ds


@app.function
def validate(ds, contract):
    # from solution.validate, cut: arrays for the parquet tables, and no rule for data files that do not exist
    info, data, problems = ds["info"], ds["data"], []
    if info["fps"] != contract["fps"]:
        problems.append(f"fps: {info['fps']} instead of {contract['fps']}")
    if info["robot_type"] != contract["robot_type"]:
        problems.append(f"robot_type: {info['robot_type']!r} instead of {contract['robot_type']!r}")
    cams = sorted(k for k, v in info["features"].items() if v["dtype"] in ("video", "image"))
    if cams != sorted(contract["cameras"]):
        problems.append(f"camera: {cams} instead of {sorted(contract['cameras'])}")
    for key in ("observation.state", "action"):
        feature = info["features"][key]
        if feature["names"] != contract["joints"]:
            problems.append(f"joint: {key} names {feature['names']}")
        if feature["dtype"] != contract["dtype"] or data[key].dtype != np.dtype(contract["dtype"]):
            problems.append(f"dtype: {key} is {feature['dtype']} in info.json and {data[key].dtype} in the data")
    error = np.abs(data["timestamp"].astype(np.float64) - data["frame_index"] / contract["fps"])
    if error.max() > contract["timestamp_tolerance_s"]:
        bad = sorted(set(data["episode_index"][error > contract["timestamp_tolerance_s"]].tolist()))
        problems.append(f"timestamp: off by up to {error.max():.4f} s in episodes {bad[:5]}")
    wrong = [e["episode_index"] for e in ds["episodes"] if e["to"] - e["from"] != e["length"]
             or not np.all(data["episode_index"][e["from"]:e["to"]] == e["episode_index"])]
    if wrong:
        problems.append(f"episodes: {len(wrong)} episodes have an index range that does not hold their rows, "
                        f"for example episode {wrong[0]}")
    extra = sorted(set(ds["tasks"].values()) - set(contract["tasks"]))
    if extra:
        problems.append(f"task: unknown task strings {extra}")
    return problems


@app.function
def camera_feeds(modality, rename):
    # from solution.camera_feeds: {policy input: (camera in training, camera in evaluation)}
    evaluation = {policy: camera for camera, policy in rename.items()}
    return {policy: (camera, evaluation.get(policy)) for policy, camera in sorted(modality.items())}


@app.function
def course_numbers():
    # numbers that the lesson measured: name -> (results file, key, value as the text shows it)
    cosmos = "index_ranges_cosmos_70"   # its rows_cut: the rows of an episode minus the rows of its index range
    return {"episodes": (RESULTS, "synthetic.episodes", 6), "rows": (RESULTS, "synthetic.frames", 1285),
            "ranges": (RESULTS, "datasets.cosmos_70.episodes", 145), "ranges_off": (RESULTS, f"{cosmos}.broken", 60),
            "first_off": (RESULTS, f"{cosmos}.first_episode", 85), "too_far": (RESULTS, f"{cosmos}.rows_cut.0", -53),
            "too_short": (RESULTS, f"{cosmos}.rows_cut.5", 16)}


@app.function
def test_the_small_dataset_keeps_the_contract_and_each_change_breaks_its_own_rule():
    ds = make_dataset()
    assert len(ds["episodes"]) == course_numbers()["episodes"][2] and len(ds["data"]["action"]) == course_numbers()["rows"][2]
    assert validate(ds, CONTRACT) == validate(mutate("nothing"), CONTRACT) == []
    for kind in MUTATIONS:
        assert {message.split(":")[0] for message in validate(mutate(kind), CONTRACT)} == {kind}


@app.function
def test_a_range_that_is_off_cuts_or_mixes_and_the_check_names_it():
    ds = make_dataset()
    labels, e = ds["data"]["episode_index"], ds["episodes"][1]
    for n in (-course_numbers()["too_short"][2], -course_numbers()["too_far"][2]):
        rows = labels[e["from"]:e["to"] + n]   # the rows that episode_table of solution.py returns for this range
        assert (rows == 2).sum() == max(n, 0) and e["length"] - (rows == 1).sum() == max(-n, 0)
        assert [message.split(":")[0] for message in validate(mutate("episodes", n), CONTRACT)] == ["episodes"]


@app.function
def test_the_quoted_tables_equal_the_results_file():
    import json
    import pathlib
    measured = json.loads((pathlib.Path(__file__).resolve().parents[2] / RESULTS).read_text(encoding="utf-8"))
    assert {name: sorted({m.split(":")[0] for m in said}) for name, said in measured["contract"].items()} == COURSE
    assert measured["synthetic"]["mutations"] == {kind: [kind] for kind in MUTATIONS}
    assert {k: tuple(v) for k, v in measured["camera_feeds"].items()} == camera_feeds(TRAIN, EVALUATE)
    assert all(training != evaluation for training, evaluation in camera_feeds(TRAIN, EVALUATE).values())


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    ds = make_dataset()   # the small dataset of the lesson
    quoted = {name: value for name, (_, _, value) in course_numbers().items()}
    return ObservablePlot, TangleLatex, ds, mo, quoted


@app.cell(hide_code=True)
def _(mo, quoted):
    change = mo.ui.radio(["nothing", "camera: a real name, wrist for ego", "joint: gripper without its unit suffix",
                          "fps: 25 in meta/info.json", "timestamp: episode 1 lost its first frame", "dtype: the state as float64",
                          "task: the words of the real runs"], value="nothing", label="One change in the small dataset:")
    mo.vstack([mo.md(rf"""
    # The data contract of a LeRobot dataset

    A robot policy learns from recorded demonstrations. The course Sim-to-Real SO-101 merges simulated and real ones.
    A merge works only when the datasets agree on joint names, units, camera keys, task words, frame rate and index.
    A mismatch raises no error: the training runs, and the policy learns from the wrong signal.
    A data contract is the written list of these rules. A check tests each dataset against it before the training.
    Source: [`physical_ai/lesson13_lerobot_data`](../../physical_ai/lesson13_lerobot_data/README.md), its `solution.py` and `helpers.py`.

    ## 1. Break one rule

    The lesson builds a small dataset in the LeRobot v3.0 layout: a scripted pick-and-place of the SO-101 arm.
    It has {quoted['episodes']} episodes and {quoted['rows']} rows. An episode is one demonstration. A row is one frame of it:

    | Field of a row | Content |
    |:---|:---|
    | `action` | {len(JOINTS)} target values: {len(JOINTS) - 1} joint angles in degrees, and the gripper from 0 to 100 |
    | `observation.state` | the {len(JOINTS)} measured values of the same joints |
    | `timestamp`, `frame_index` | the time in seconds and the frame number, both counted from the start of the episode |
    | `episode_index`, `index` | the number of the episode, and the number of the row in the whole dataset |

    The file `meta/info.json` holds the frame rate `fps`, the robot type, the joint names and the camera keys.
    Each episode also carries a task string, the language instruction.
    The contract of the simulated task fixes these values. Its rule for the time is
    $|\,\text{{timestamp}} - \text{{frame\_index}} / {CONTRACT['fps']}\,| \le {CONTRACT['timestamp_tolerance_s']:g}$ seconds.
    The lesson's `validate` returns the broken rules as messages. The lesson's `mutate` makes the changes below.

    The top row of the plot is the small dataset. The six rows below are the course datasets, as the lesson measured them.
    Which change gives the small dataset the row of `real_50`? Decide, then choose a change.
    """), change])
    return (change,)


@app.cell(hide_code=True)
def _(ObservablePlot, change, mo):
    _said = validate(mutate(change.value.split(":")[0]), CONTRACT)
    _rows = {"small dataset": [message.split(":")[0] for message in _said], **COURSE}
    _front, _wrist = camera_feeds(TRAIN, EVALUATE).values()   # (camera in training, camera in evaluation) of each policy input
    _plot = ObservablePlot("""
        Plot.plot({
            width, height, marginLeft: 125, marginTop: 75, padding: 0.06, style: { fontSize: "15px" },
            x: { domain: rules, axis: "top", tickRotate: -30, label: null }, y: { domain: names, label: null },
            color: { domain: [false, true], range: ["#d9e4e1", "#b45b1b"] },
            marks: [Plot.cell(cells, { x: "rule", y: "name", fill: "breaks" })],
        })
        """, variables={"rules": RULES, "names": list(_rows), "cells": [
            {"name": name, "rule": rule, "breaks": rule in broken} for name, broken in _rows.items() for rule in RULES]},
        width=620, height=330)
    mo.vstack([_plot, mo.md("Orange: the dataset breaks the rule. The check says: " + ("".join(f"\n\n`{m}`" for m in _said) or "nothing.")),
               mo.accordion({"Answer": mo.md(f"""
    No single change gives it. `real_50` breaks two rules: its camera names are `front` and `wrist`, and its task says "yellow rack".
    A policy trained on "place it in the rack" never saw that instruction. A camera name decides which picture feeds which policy input.
    The GR00T page of the course trains the input `front` on the camera `{_front[0]}` and `wrist` on `{_wrist[0]}`.
    The Sim Evaluation page gives `front` the camera `{_front[1]}` and `wrist` the camera `{_wrist[1]}`.
    A policy trained as the GR00T page shows then sees the other camera at each input. The lesson's `camera_feeds` finds this.
    The Sim Evaluation page loads a finished checkpoint and does not show its map.
    The Operating page warns that swapped cameras make the policy fail.
    Only `rack_left` keeps each rule: the contract comes from this dataset.
    """)})])
    return


@app.cell(hide_code=True)
def _(TangleLatex, mo, quoted):
    shift = mo.ui.anywidget(TangleLatex(
        latex=r"\text{rows of episode 1} = \text{data}\,[\,\text{from} : \text{to} + \note{n}{\tangle{n}}\,]",
        parameters={"n": {"value": 0, "min_value": -quoted["too_short"], "max_value": -quoted["too_far"], "step": 1, "digits": 0,
                          "color": "#b45b1b"}}, notes={"n": "rows too far"}, theme="light"))
    mo.vstack([mo.md("""
    ## 2. An index range that is off

    The v3.0 layout keeps many episodes in one data file. A table of episodes holds the index range of each one.
    So a reader finds an episode by its range, not by a file name. That is the lesson's `episode_table`.
    Now the range of episode 1 of the small dataset ends $n$ rows too far.

    Does the reader fail when the range is wrong? Decide, then drag $n$ to both ends.
    """), shift])
    return (shift,)


@app.cell(hide_code=True)
def _(ObservablePlot, ds, mo, quoted, shift):
    _n, _e, _action = int(shift.values["n"]), ds["episodes"][1], ds["data"]["action"]
    _first, _length, _far, _short = _e["from"], _e["length"], -quoted["too_far"], quoted["too_short"]
    _said = validate(mutate("episodes", _n), CONTRACT)
    _part = lambda a, b: [{"row": k, "value": float(_action[_first + k, j]), "joint": j} for j in (1, 5) for k in range(a, b)]
    _plot = ObservablePlot("""
        Plot.plot({
            width, height, marginLeft: 55, marginBottom: 45, style: { fontSize: "15px" },
            x: { domain: [0, length + 60], label: "row of the slice" },
            y: { domain: [-110, 45], grid: true, label: "target: gripper (top), shoulder lift (bottom)" },
            marks: [
                Plot.ruleX([length], { stroke: "#444444", strokeWidth: 2, strokeDasharray: "6,5" }),
                ...[[missed, "#999999"], [own, "#246bce"], [foreign, "#b45b1b"]].map(([rows, stroke]) =>
                    Plot.line(rows, { x: "row", y: "value", z: "joint", stroke, strokeWidth: 3.5 })),
            ],
        })
        """, variables={"length": _length, "own": _part(0, _length + min(_n, 0)), "missed": _part(_length + _n - 1, _length),
                        "foreign": _part(_length - 1, _length + _n)}, width=620, height=330)
    _lift = _action[_first:_e["to"] + 1, 1]   # the shoulder lift of episode 1 and of the first row after it
    _jump, _step, _grip = abs(_lift[-1] - _lift[-2]), np.abs(np.diff(_lift[:-1])).max(), _action[_e["to"] - _short - 1, 5]
    mo.vstack([_plot, mo.md(f"The reader returns {_length + _n} rows. Blue: rows of episode 1. Orange: {max(_n, 0)} rows of episode 2. "
                            f"Gray: {max(-_n, 0)} lost rows. The dashed rule is the true end. The check says: "
                            + (f"\n\n`{_said[0]}`" if _said else "nothing.")),
               mo.accordion({"Answer": mo.md(f"""
    No. It returns the rows of the range and raises no error.
    At $n = {_far}$ the shoulder lift target jumps by {_jump:.0f} degrees between two rows: episode 2 starts at home.
    Inside episode 1 the largest step is {_step:.1f} degrees.
    At $n = -{_short}$ the slice ends with the gripper at {_grip:.0f}. The open gripper is at {WAYPOINTS[-1, 5]:.0f}.
    The lesson found both in the course dataset `cosmos_70`: {quoted['ranges_off']} of its {quoted['ranges']} ranges do not hold their rows.
    The first is episode {quoted['first_off']}. Some ranges end up to {_short} rows early. Others run up to {_far} rows into the next one.
    So the lesson takes the rows of an episode from the column `episode_index`.
    """)})])
    return


if __name__ == "__main__":
    app.run()
