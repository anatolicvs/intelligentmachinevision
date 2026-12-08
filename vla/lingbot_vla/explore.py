# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.3",
#     "wigglystuff==0.6.2",
#     "numpy",
#     "scipy",
# ]
# ///
"""LingBot-VLA, live: the small model of the lesson runs in this notebook, in NumPy.

Run from the repository root (the notebook imports vla/lingbot_vla/*.py):

    marimo edit vla/lingbot_vla/explore.py
"""

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import json
    import math
    import pathlib
    import sys

    import numpy as np

    _ROOT = pathlib.Path(__file__).resolve().parents[2]
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from vla.lingbot_vla import mechanisms as mech
    from vla.lingbot_vla import tiny_numpy
    from vla.lingbot_vla import toy_task as T

    RESULTS = _ROOT / "vla" / "lingbot_vla" / "results"
    INSTRUCTIONS = {
        "press the red bell with the left arm": (0, 0, 0),
        "press the blue bell with the left arm": (0, 1, 0),
        "press the red bell with the right arm": (1, 0, 0),
        "press the blue bell with the right arm": (1, 1, 0),
        "use the left hand to tap blue": (0, 1, 1),
        "right arm press red bell": (1, 0, 2),
        "(empty prompt)": (None, None, 0),
    }
    GROUPS = ("top camera", "left wrist", "right wrist", "words", "state", "actions")
    RATE_SCENES = 16    # scenes of the success rate in section 3: small, so that a drag answers fast


@app.function
def load_model():
    """The trained tiny model (results/tiny_lingbot_base.npz) in the NumPy mirror."""
    return tiny_numpy.TinyNumpy(RESULTS / "tiny_lingbot_base.npz")


@app.function
def one_scene(seed: int, arm=None, color=None, template: int = 0) -> T.Scenes:
    """Scene number `seed` of the notebook. arm and color pick the instruction (None keeps the scene's own)."""
    sc = T.make_scenes(1, np.random.default_rng(1000 + int(seed)))
    if arm is not None:
        sc.arm = np.array([arm])
    if color is not None:
        sc.color = np.array([color])
    sc.template = np.array([template])
    return sc


@app.function
def inputs(sc: T.Scenes, hands=None, grip=None, cams=(1, 1, 1), empty=False, state_dx=0.0) -> dict:
    """The model inputs of one moment: three images, the words, the state (robot units).

    cams sets img_masks (0 = camera off). empty removes all words. state_dx moves the measured x of the named hand.
    """
    n = len(sc)
    hands = sc.hands.copy() if hands is None else hands
    grip = np.ones((n, 2)) if grip is None else grip
    demo = {"hands": hands[:, None].repeat(T.EPISODE + 1, 1), "grip": grip[:, None].repeat(T.EPISODE + 1, 1)}
    batch = T.batch_at(sc, demo, np.zeros(n, dtype=int))
    batch["img_masks"] = np.broadcast_to(np.asarray(cams, bool), (n, 3)).copy()
    if empty:
        batch["lang_masks"] = np.zeros_like(batch["lang_masks"])
    state = batch["state"].astype(np.float64)
    state[np.arange(n), 3 * sc.arm] += state_dx
    batch["state"] = state
    return batch


@app.function
def noise_for(seed: int, n: int = 1) -> np.ndarray:
    return np.random.default_rng(int(seed)).normal(size=(n, T.HORIZON, T.MAX_DIM))


@app.function
def denoise(model, sc, steps: int, seed: int, cams=(1, 1, 1), empty=False) -> dict:
    """One call: noise -> chunk in `steps` Euler steps. The chunk at each step, in robot units, for the named hand."""
    batch = inputs(sc, cams=cams, empty=empty)
    chunk, path, times = model.act(batch, noise_for(seed), steps, return_path=True)
    robot = model.stats.unnorm(path)                     # [steps + 1, 1, H, 10]
    hands, _ = T.from_vector(robot[:, 0])                # [steps + 1, H, 2, 3]
    a = int(sc.arm[0])
    demo = T.episodes(sc)
    truth = T.batch_at(sc, demo, np.zeros(1, dtype=int))["actions"][0]
    t_hands, _ = T.from_vector(truth)
    return {"path": hands[:, :, a], "times": times, "chunk": chunk[0], "truth_hand": t_hands[:, a],
            "error": float(np.abs(chunk[0] - truth)[:, :8].mean()),
            "end_error": float(np.linalg.norm(hands[-1, -1, a] - t_hands[-1, a]))}


@app.function
def attention_groups(model, sc, seed: int, cams=(1, 1, 1), empty=False) -> dict:
    """Share of the attention of the action tokens, summed for each group of tokens (mean over layers and heads)."""
    batch = inputs(sc, cams=cams, empty=empty)
    share = model.look(batch, noise_for(seed))[0]
    t = model.tokens_per_view
    words = np.asarray(batch["lang_tokens"]).shape[1]
    bounds = [0, t, 2 * t, 3 * t, 3 * t + words, 3 * t + words + 1, len(share)]
    return {g: float(share[a:b].sum()) for g, a, b in zip(GROUPS, bounds[:-1], bounds[1:])}


@app.function
def closed_loop(model, sc, execute: int, steps: int = 10, seed: int = 0, push=0.0, push_step: int = 8,
                state_dx: float = 0.0, cams=(1, 1, 1)) -> dict:
    """Run the policy for one episode. It replans every `execute` steps. The bell slides by `push` at `push_step`."""
    n = len(sc)
    sc = T.Scenes(sc.bells.copy(), sc.heights.copy(), sc.hands.copy(), sc.arm, sc.color, sc.template)
    hands, grip = sc.hands.copy(), np.ones((n, 2))
    idx = np.arange(n)
    track, plans, calls = [hands[idx, sc.arm].copy()], [], 0
    rng = np.random.default_rng(int(seed))
    plan, used = None, execute
    for step in range(T.EPISODE):
        if push and step == push_step:
            sc.bells[idx, sc.color, 0] += push
        if plan is None or used >= execute:
            batch = inputs(sc, hands, grip, cams=cams, state_dx=state_dx)
            plan, used = model.act(batch, rng.normal(size=(n, T.HORIZON, T.MAX_DIM)), steps), 0
            calls += 1
            p_hands, _ = T.from_vector(plan)
            plans.append(p_hands[idx, :, sc.arm])
        hands, grip = T.from_vector(plan[:, used])
        used += 1
        track.append(hands[idx, sc.arm].copy())
    goal = sc.goal()
    error = np.linalg.norm(hands[idx, sc.arm] - goal, axis=1)
    other = np.linalg.norm(hands[idx, 1 - sc.arm] - sc.hands[idx, 1 - sc.arm], axis=1)
    success = (error < T.SUCCESS_RADIUS) & (grip[idx, sc.arm] < 0.5)
    return {"track": np.stack(track, 1), "plans": plans, "goal": goal, "bells": sc.bells, "calls": calls,
            "error": error, "success": success, "other": other}


@app.function
def success_over_scenes(model, execute: int, push: float, state_dx: float, count: int = RATE_SCENES) -> float:
    """Success rate on `count` fixed scenes (seeds 500 ...), one batch."""
    sc = T.make_scenes(count, np.random.default_rng(500))
    return float(closed_loop(model, sc, execute, push=push, state_dx=state_dx)["success"].mean())


@app.function
def camera_cells(batch: dict) -> list:
    """The three camera images as colored cells for Observable Plot (red bell, blue bell, hands in gray)."""
    rows = []
    names = ("top", "left wrist", "right wrist")
    for v in range(3):
        img = (np.asarray(batch["images"][0, v]) + 1.0) / 2.0
        on = bool(batch["img_masks"][0, v])
        for y in range(img.shape[1]):
            for x in range(img.shape[2]):
                r, b, h = img[0, y, x], img[1, y, x], img[2, y, x]
                if not on:
                    color = "#dddddd"
                else:
                    red = 255 - int(255 * min(1.0, b + 0.6 * h))
                    green = 255 - int(255 * min(1.0, r + b + 0.6 * h) * 0.9)
                    blue = 255 - int(255 * min(1.0, r + 0.6 * h))
                    color = f"rgb({red},{green},{blue})"
                rows.append({"view": names[v], "x": x, "y": y, "fill": color})
    return rows


@app.function
def real_results() -> dict:
    """results/real_model.json of slurms/lingbot_vla_lesson.sh (empty when the file is missing)."""
    path = RESULTS / "real_model.json"
    return json.loads(path.read_text()) if path.exists() else {}


@app.function
def recall_cards():
    return [
        ("Which tokens can the prefix read in LingBot-VLA?",
         "Only prefix tokens: images and words. The state and action tokens are later blocks."),
        ("What does one Euler step do?", "x <- x + dt v(x, t) with dt = -1/N, from time 1 (noise) to time 0."),
        ("Why does the prefix cache save time?",
         "Images and words do not read the actions, so their keys and values are the same in every step."),
        ("How does the time reach the action expert?",
         "Twice: concatenated with each action in an MLP, and as scale and shift of each RMSNorm (AdaRMSNorm)."),
        ("What does the joint mask do?", "It keeps the real joints of this robot in the 75 numbers; the loss uses only them."),
        ("What do the depth queries read?", "Only the image tokens and the queries of their own camera."),
    ]


@app.function
def test_prefix_never_reads_the_suffix():
    pad = np.ones((1, 10 + 1 + 4), bool)
    allowed = mech.make_att_2d_masks(pad, mech.block_flags(10, 4)[None])
    assert not allowed[0, :10, 10:].any() and not allowed[0, 10, 11:].any() and allowed[0, 11:, :].all()


@app.function
def test_euler_with_the_ideal_field_of_one_demo_is_exact():
    demo = np.array([[0.3, -1.2, 2.0]])
    x = mech.euler_sample(lambda x, t: mech.ideal_velocity(x, t, demo), np.array([[1.0, 0.5, -0.5]]), 3)
    assert np.allclose(x, demo, atol=1e-9)


@app.function
def test_bounds_99_round_trip():
    stats = {"q01": np.array([-2.0, 0.0]), "q99": np.array([2.0, 1.0])}
    x = np.array([[0.5, 0.25]])
    assert np.allclose(mech.unnormalize(mech.normalize(x, stats, "bounds_99"), stats, "bounds_99"), x)


@app.function
def test_upstream_time_sampler_mean():
    # Monte Carlo with 200000 draws: the standard error of the mean is 0.0005, the margin 0.01 is 20 errors.
    t = mech.sample_beta_upstream(1.5, 1.0, 200_000, np.random.default_rng(0))
    assert abs(t.mean() - 0.6) > 0.03 and abs(t.mean() - 0.558) < 0.01


@app.function
def test_rope_depends_on_distance_only():
    q, k = np.ones((1, 1, 1, 8)), np.arange(8.0).reshape(1, 1, 1, 8)
    d1 = float((mech.apply_rope(q, np.array([[5]])) * mech.apply_rope(k, np.array([[2]]))).sum())
    d2 = float((mech.apply_rope(q, np.array([[30]])) * mech.apply_rope(k, np.array([[27]]))).sum())
    assert abs(d1 - d2) < 1e-9


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    model = load_model()
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo, model


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # LingBot-VLA, live

    LingBot-VLA reads three camera images, one sentence and the joint state of two arms.
    It writes the next 50 joint targets in one call, with flow matching.
    This notebook runs a small model with the same structure, trained on a toy two-arm task, in NumPy.
    You change the inputs of one call and watch the actions change.

    | Where this idea lives in the repository | File |
    |---|---|
    | The lesson: formula cards, results, comparison with pi0 and pi0.5 | [`README.md`](README.md) |
    | The mechanisms in NumPy, tested against the upstream code | [`mechanisms.py`](mechanisms.py) |
    | The small model in PyTorch, and its NumPy mirror | [`tiny_lingbot.py`](tiny_lingbot.py), [`tiny_numpy.py`](tiny_numpy.py) |
    | The toy task: three cameras, two arms, two bells | [`toy_task.py`](toy_task.py) |
    | One call of the real 4.2-billion-weight model, opened | [`real_model.py`](real_model.py) |
    | The pi0 lesson with the same flow and cache | [`integrations/openpi/README.md`](../../integrations/openpi/README.md) |

    The toy: a red and a blue bell stand on pedestals of height $h$. The sentence names one arm and one bell.
    The named hand must reach the top of the bell and close its gripper. The other hand must stay still.
    The top camera shows a higher bell as a larger disk: the height is only in the size.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. One call: from noise to a chunk in N steps

    The action expert starts from noise $x_1$ at time 1 and walks to the chunk $x_0$ at time 0.
    Each step adds the predicted velocity: $x_{t+\Delta t} = x_t + \Delta t\, v_\theta(x_t, t)$ with $\Delta t = -1/N$.
    The images and the words enter the walk only through the stored keys and values of the prefix.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    instruction = mo.ui.dropdown(options=list(INSTRUCTIONS), value="press the red bell with the left arm",
                                 label="instruction")
    flow = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\Delta t &= -1/\note{n}{\tangle{steps}} \\"
                r"x_1 &\sim \mathcal{N}(0, I),\ \text{seed}\ \note{s}{\tangle{seed}} \\"
                r"\text{scene}\ &\note{c}{\tangle{scene}}"
                r"\end{aligned}"
            ),
            parameters={
                "steps": {"value": 10, "min_value": 1, "max_value": 20, "step": 1, "digits": 0, "color": WEIGHT},
                "seed": {"value": 0, "min_value": 0, "max_value": 50, "step": 1, "digits": 0, "color": UNCERTAINTY},
                "scene": {"value": 3, "min_value": 0, "max_value": 40, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"n": "denoising steps N", "s": "which noise sample", "c": "which table"},
            theme="light",
        )
    )
    return flow, instruction


@app.cell(hide_code=True)
def _(ObservablePlot, flow, instruction, mo, model):
    _arm, _color, _tmpl = INSTRUCTIONS[instruction.value]
    _empty = _arm is None
    scene = one_scene(flow.values["scene"], None if _empty else _arm, None if _empty else _color, _tmpl)
    call = denoise(model, scene, int(flow.values["steps"]), int(flow.values["seed"]), empty=_empty)
    call0 = denoise(model, scene, int(flow.committed_values["steps"]), int(flow.committed_values["seed"]),
                    empty=_empty)
    _rows = []
    _n = len(call["times"]) - 1
    for _k, _hand in enumerate(call["path"]):
        for _h, _p in enumerate(_hand):
            _rows.append({"k": _k, "h": _h, "x": float(_p[0]), "y": float(_p[1]), "z": float(_p[2]),
                          "share": _k / max(_n, 1)})
    _truth = [{"h": _h, "x": float(_p[0]), "y": float(_p[1]), "z": float(_p[2])}
              for _h, _p in enumerate(call["truth_hand"])]
    _before = [{"h": _h, "x": float(_p[0]), "y": float(_p[1]), "z": float(_p[2])}
               for _h, _p in enumerate(call0["path"][-1])]
    _bells = [{"x": float(scene.bells[0, _c, 0]), "y": float(scene.bells[0, _c, 1]),
               "r": float(10 * (1 + 0.8 * scene.heights[0, _c])), "name": ("red", "blue")[_c]} for _c in range(2)]
    _top = ObservablePlot(
        """
        Plot.plot({
          width, height, x: {domain: [0, 1], label: "table x"}, y: {domain: [0, 1], label: "table y"},
          color: {type: "linear", range: ["#cccccc", "#246bce"]},
          marks: [
            Plot.dot(bells, {x: "x", y: "y", r: "r", fill: "name", fillOpacity: 0.35}),
            Plot.line(rows, {x: "x", y: "y", z: "k", stroke: "share", strokeWidth: 1.2}),
            Plot.line(before, {x: "x", y: "y", stroke: "#888888", strokeDasharray: "4,4"}),
            Plot.line(truth, {x: "x", y: "y", stroke: "#222222", strokeWidth: 2.5, strokeOpacity: 0.5}),
            Plot.dot(rows.filter(d => d.share == 1), {x: "x", y: "y", fill: "#246bce", r: 2.5}),
          ],
        })
        """,
        variables={"rows": _rows, "truth": _truth, "before": _before, "bells": _bells},
        width=330, height=300,
    )
    _z = ObservablePlot(
        """
        Plot.plot({
          width, height, x: {label: "chunk index h"}, y: {label: "hand height z", domain: [0, 1.6]},
          color: {type: "linear", range: ["#cccccc", "#246bce"]},
          marks: [
            Plot.line(rows, {x: "h", y: "z", z: "k", stroke: "share"}),
            Plot.line(truth, {x: "h", y: "z", stroke: "#222222", strokeWidth: 2.5, strokeOpacity: 0.5}),
            Plot.line(before, {x: "h", y: "z", stroke: "#888888", strokeDasharray: "4,4"}),
          ],
        })
        """,
        variables={"rows": _rows, "truth": _truth, "before": _before},
        width=300, height=300,
    )
    mo.vstack([
        mo.hstack([instruction, flow], justify="start", gap=1.5),
        mo.hstack([_top, _z], justify="start"),
        mo.md(
            f"Gray to blue: the chunk of the named hand after each of the {_n} steps. "
            f"Thick gray: the demonstration. Dashed: the final chunk before your last drag. "
            f"Mean error of the final chunk: {call['error']:.3f}; end point off by {call['end_error']:.3f}."
        ),
    ], gap=0.6)
    return call, scene


@app.cell(hide_code=True)
def _(call, flow, mo):
    _n = int(flow.values["steps"])
    mo.md(rf"""
    **Analogy.** A sculptor starts from a rough block and removes material in $N$ passes.
    Each pass looks at the same photo of the goal: the stored prefix.

    **Do.** Predict first, then drag to check:

    1. Set $N$ to 1. Does one jump already land near the thick gray line?
    2. Change the noise seed at $N = 10$. How much does the final chunk move?
    3. Pick the empty prompt. Which bell does the hand go to now?

    **Observe.** With $N = {_n}$ the final chunk is off by {call['error']:.3f} on average.
    The time of the last step is {call['times'][-2]:.2f}, so the last step jumps to time 0.
    The real model gives a similar picture: see section 4.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. What the action tokens read

    LingBot-VLA puts all tokens in one attention, in three blocks: [images, words], [state], [actions].
    A token reads token $j$ only if $j$ is real and its block is not later: $\text{pad}_j \wedge c_j \le c_i$.
    A camera that is off gets $\text{pad} = 0$, so no token reads its image tokens.
    The bars show how the action tokens share their attention between the groups.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, mo):
    cameras = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"m = (\note{a}{\tangle{top}},\ \note{b}{\tangle{left}},\ \note{c}{\tangle{right}})"
            ),
            parameters={
                "top": {"value": 1, "min_value": 0, "max_value": 1, "step": 1, "digits": 0, "color": DATA},
                "left": {"value": 1, "min_value": 0, "max_value": 1, "step": 1, "digits": 0, "color": DATA},
                "right": {"value": 1, "min_value": 0, "max_value": 1, "step": 1, "digits": 0, "color": DATA},
            },
            notes={"a": "top camera on", "b": "left wrist on", "c": "right wrist on"},
            theme="light",
        )
    )
    return (cameras,)


@app.cell(hide_code=True)
def _(ObservablePlot, cameras, flow, instruction, mo, model, scene):
    _cams = (int(cameras.values["top"]), int(cameras.values["left"]), int(cameras.values["right"]))
    _empty = INSTRUCTIONS[instruction.value][0] is None
    look = attention_groups(model, scene, int(flow.values["seed"]), cams=_cams, empty=_empty)
    look_call = denoise(model, scene, 10, int(flow.values["seed"]), cams=_cams, empty=_empty)
    _bars = [{"group": g, "share": v} for g, v in look.items()]
    _cells = camera_cells(inputs(scene, cams=_cams))
    _bar = ObservablePlot(
        """
        Plot.plot({
          width, height, marginLeft: 90, x: {domain: [0, 1], label: "share of attention"},
          y: {domain: groups, label: null},
          marks: [Plot.barX(bars, {y: "group", x: "share", fill: "#147a68"}), Plot.ruleX([0])],
        })
        """,
        variables={"bars": _bars, "groups": list(GROUPS)},
        width=330, height=220,
    )
    _img = ObservablePlot(
        """
        Plot.plot({
          width, height, fx: {label: null}, x: {axis: null}, y: {axis: null, reverse: true},
          marks: [Plot.cell(cells, {fx: "view", x: "x", y: "y", fill: d => d.fill, inset: 0})],
        })
        """,
        variables={"cells": _cells},
        width=380, height=150,
    )
    mo.vstack([
        cameras,
        mo.hstack([_bar, _img], justify="start"),
        mo.md(f"With these cameras the chunk is off by {look_call['error']:.3f} (all cameras: "
              f"{denoise(model, scene, 10, int(flow.values['seed']))['error']:.3f})."),
    ], gap=0.6)
    return (look,)


@app.cell(hide_code=True)
def _(look, mo):
    _img = look["top camera"] + look["left wrist"] + look["right wrist"]
    mo.md(rf"""
    **Analogy.** A cook reads the recipe and looks at the pan. Cover the pan, and the cook still reads the recipe,
    but guesses the heat.

    **Do.** Predict first, then drag to check:

    1. Switch the top camera off. Where does the attention go?
    2. Switch both wrist cameras off. Does the error grow more or less than without the top camera?
    3. Pick the empty prompt in section 1. What happens to the share of the words?

    **Observe.** The action tokens give {_img:.2f} of their attention to image tokens,
    {look["words"]:.2f} to the words and {look["state"] + look["actions"]:.2f} to the suffix itself.
    In the real model, the top camera off raised the error far more than the wrists off (section 4).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Closed loop: how many actions before the next call

    The robot runs $k$ actions of each chunk, then calls the model again with new images and state.
    LingBot-VLA runs 50 actions on RoboTwin and 25 on real robots (deploy/lingbot_vla_policy.py, `use_length`).
    A small $k$ reacts fast to a push of the bell. A large $k$ needs fewer calls.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    loop = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"k &= \note{k}{\tangle{execute}} \text{ of } H = 12 \\"
                r"\Delta x_\text{bell} &= \note{p}{\tangle{push}} \text{ at step 8} \\"
                r"\tilde s_x &= s_x + \note{d}{\tangle{dx}}"
                r"\end{aligned}"
            ),
            parameters={
                "execute": {"value": 4, "min_value": 1, "max_value": 12, "step": 1, "digits": 0, "color": MODEL},
                "push": {"value": 0.12, "min_value": 0.0, "max_value": 0.2, "step": 0.02, "digits": 2,
                         "color": UNCERTAINTY},
                "dx": {"value": 0.0, "min_value": -0.2, "max_value": 0.2, "step": 0.02, "digits": 2, "color": STATE},
            },
            notes={"k": "actions run per call", "p": "the bell slides", "d": "error in the measured state"},
            theme="light",
        )
    )
    return (loop,)


@app.cell(hide_code=True)
def _(ObservablePlot, loop, mo, model, scene):
    _k, _p, _dx = int(loop.values["execute"]), float(loop.values["push"]), float(loop.values["dx"])
    run = closed_loop(model, scene, _k, push=_p, state_dx=_dx)
    rate = success_over_scenes(model, _k, _p, _dx)
    _track = [{"x": float(p[0]), "y": float(p[1]), "step": i} for i, p in enumerate(run["track"][0])]
    _plans = [{"x": float(p[0]), "y": float(p[1]), "call": c} for c, plan in enumerate(run["plans"]) for p in plan[0]]
    _color = int(scene.color[0])
    _start = scene.bells[0, _color]
    _bells = [{"x": float(_start[0]), "y": float(_start[1]), "when": "before the push"},
              {"x": float(run["bells"][0, _color, 0]), "y": float(run["bells"][0, _color, 1]), "when": "after"}]
    _plot = ObservablePlot(
        """
        Plot.plot({
          width, height, x: {domain: [0, 1], label: "table x"}, y: {domain: [0, 1], label: "table y"},
          marks: [
            Plot.dot(bells, {x: "x", y: "y", r: 12, stroke: "#b45b1b", fill: d => d.when == "after" ? "#b45b1b" : "none",
                             fillOpacity: 0.3}),
            Plot.line(plans, {x: "x", y: "y", z: "call", stroke: "#6f5cbd", strokeOpacity: 0.5, strokeDasharray: "3,3"}),
            Plot.line(track, {x: "x", y: "y", stroke: "#246bce", strokeWidth: 2}),
            Plot.dot(track, {x: "x", y: "y", fill: "#246bce", r: 2}),
          ],
        })
        """,
        variables={"track": _track, "plans": _plans, "bells": _bells},
        width=400, height=330,
    )
    mo.vstack([
        loop, _plot,
        mo.md(f"Blue: the path of the named hand. Dashed purple: the chunk of each of the {run['calls']} calls. "
              f"Orange: the bell before and after the push. This scene: "
              f"{'success' if run['success'][0] else 'no success'}, end error {run['error'][0]:.3f}. "
              f"Success on {RATE_SCENES} other scenes: {rate:.2f}."),
    ], gap=0.6)
    return rate, run


@app.cell(hide_code=True)
def _(loop, mo, rate, run):
    mo.md(rf"""
    **Analogy.** A driver who looks at the road only every few seconds still drives straight.
    In a curve, the driver needs to look more often.

    **Do.** Predict first, then drag to check:

    1. Set the push to 0.12 and $k$ to 12. Does the hand find the moved bell?
    2. Now set $k$ to 2. How many calls does the episode need?
    3. Set the state error to 0.10. Does the model trust the camera or the state?

    **Observe.** With $k = {int(loop.values["execute"])}$ the episode needs {run["calls"]} calls.
    The success rate on {RATE_SCENES} scenes is {rate:.2f}. The training script measures the same effect on 200 scenes.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. The real model: the same knobs

    `slurms/lingbot_vla_lesson.sh` ran the released LingBot-VLA-4B, post-trained on RoboTwin 2.0, on 16 public frames.
    It changed one input at a time. The error is the mean absolute difference to the recorded 50 actions.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    real_view = mo.ui.dropdown(options=["denoising steps", "cameras", "prompt"], value="denoising steps",
                               label="experiment")
    return (real_view,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, real_view):
    _r = real_results()
    if not _r or "experiments" not in _r:
        _out = mo.md("`results/real_model.json` is missing. Run `slurms/lingbot_vla_lesson.sh`.")
    else:
        _e = _r["experiments"]
        if real_view.value == "denoising steps":
            _rows = [{"label": f"N = {n}", "mae": v["mae"]} for n, v in _e["steps"].items() if n != "noise_seeds"]
        elif real_view.value == "cameras":
            _rows = [{"label": "all cameras", "mae": _e["model_10_steps"]["mae"]}] + [
                {"label": n.replace("_", " "), "mae": v["mae"]} for n, v in _e["cameras"].items()]
        else:
            _rows = [{"label": "own prompt", "mae": _e["model_10_steps"]["mae"]}] + [
                {"label": n.replace("_", " "), "mae": v["mae"]} for n, v in _e["prompt"].items()]
        _rows.append({"label": "hold the state", "mae": _e["baseline_hold_state"]["mae"]})
        _plot = ObservablePlot(
            """
            Plot.plot({
              width, height, marginLeft: 150, x: {type: "log", label: "mean absolute error (rad, gripper 0..1)"},
              y: {domain: rows.map(d => d.label), label: null},
              marks: [Plot.barX(rows, {y: "label", x: "mae", fill: "#444444"}),
                      Plot.text(rows, {y: "label", x: "mae", text: d => d.mae.toFixed(4), dx: 22})],
            })
            """,
            variables={"rows": _rows},
            width=600, height=40 + 28 * len(_rows),
        )
        _t = _r["one_call"]["timing"]
        _out = mo.vstack([real_view, _plot, mo.md(
            f"GPU: {_r['gpu']}, job {_r['job']}. One call with 10 steps took {_t['sample_actions_10_steps_s']:.3f} s: "
            f"a prefix pass of {_t['prefix_pass_s']:.3f} s and {_t['one_suffix_step_s']:.4f} s for each step.")])
    _out
    return


@app.cell(hide_code=True)
def _(mo):
    _r = real_results()
    _e = _r.get("experiments", {})
    _steps = _e.get("steps", {})
    _cams = _e.get("cameras", {})
    _best = min((k for k in _steps if k != "noise_seeds"), key=lambda k: _steps[k]["mae"], default="?")
    mo.md(rf"""
    **Analogy.** The tiny model and the big model are the same kind of machine at two sizes.
    The knobs act the same way, but the sizes of the effects differ.

    **Observe.** On these frames the real model was best at $N = {_best}$ steps, not at the default 10.
    The frames are likely in its training data, so the errors are small and say little about new scenes.
    Top camera only gave an error of {_cams.get("top_only", {}).get("mae", float("nan")):.3f}.

    ## Teach back

    **Teach back.** Explain to a friend why the prefix pass runs only one time for 10 denoising steps.
    Then explain why one step of the real model still costs about 60 % of the prefix pass.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Answer": mo.md(
            "The prefix (images and words) never reads the state or the actions. So its keys and values do not change "
            "between steps. The model computes them one time. Each step runs only the 51 suffix tokens through the "
            "action expert, which reads the stored prefix. One step is still not cheap: 0.036 s against 0.059 s for the "
            "prefix pass on an L40S (`results/real_model.json`). The step has few multiply-adds, but 36 layers, as many "
            "as the VLM, and two more linear layers in each AdaRMSNorm. At batch 1 the count of small GPU operations "
            "sets the time."
        ),
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Gap check.** If you cannot explain why the state token cannot read the actions, reread the block mask in
    section 2 and card 2 of the README. If you cannot explain the time drift of the real sampler, read card 8.

    ## Recall
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({q: mo.md(a) for q, a in recall_cards()})
    return


if __name__ == "__main__":
    app.run()
