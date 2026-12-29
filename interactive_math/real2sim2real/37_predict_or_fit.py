# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.3",
#     "wigglystuff==0.6.2",
#     "numpy",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import math

    import numpy as np


@app.function
def measured():
    """All measured numbers of this notebook. One run for each row.

    Source: real2sim2real/results/splat_race.json, tokengs_start.json, rays.json and kitchen_methods.json.
    race: (method, kind, needs, seconds or None, seconds hold the program start, Gaussians or None, PSNR in dB on 14 hidden photos).
    alone: tuning steps of the network: (PSNR, seconds).
    fits: start: rows of (steps, PSNR, seconds with the network, mean depth error, median depth error, Gaussians).
    rays: (how, PSNR, PSNR of the render program, ms for one picture, ms of it on the GPU, minutes of training).
    kitchen: name: (PSNR at full size, PSNR at half size, minutes, ms for one picture), version "matrix", 100 hidden photos.
    """
    return {
        "race": [
            ("3DGUT + ArtiFixer3D", "fit and network", "cameras", None, False, None, 33.992),
            ("Splatfacto", "fit", "cameras", 145, True, 238279, 31.814),
            ("3DGUT", "fit", "cameras", None, False, None, 31.407),
            ("gsplat, our own loop", "fit", "cameras", 38, False, 536126, 30.788),
            ("ReCoSplat", "network", "cameras", 2, False, 1725137, 25.032),
            ("ReMemSplat", "network", "cameras, rough depth", 9, False, 500237, 24.424),
            ("Splatfacto, cameras may move", "fit", "cameras", 204, True, 256502, 22.948),
            ("TokenGS, tuned on this scene", "network, tuned", "cameras, rough depth", 53, False, 1835008, 22.226),
            ("ReCoSplat, finds the cameras itself", "network", "photos, focal length", 2, False, 1721524, 19.451),
            ("TokenGS", "network", "cameras, rough depth", 12, False, 1835008, 17.405),
            ("AnySplat", "network", "photos only", 5, False, 6124762, 14.649),
        ],
        "alone": {0: (16.95, 26.1), 5: (19.27, 34.5), 15: (23.09, 48.4), 50: (22.7, 82.0)},
        "fits": {
            "depth maps": [(250, 17.7, 5.3, 0.127, 0.115, 300000), (500, 18.76, 7.8, 0.11, 0.097, 300000),
                           (1000, 20.04, 15.2, 0.097, 0.083, 300000), (3000, 22.74, 44.6, 0.085, 0.072, 339692),
                           (7000, 23.15, 118.2, 0.083, 0.069, 592455)],
            "TokenGS, 0": [(250, 26.49, 33.1, 0.277, 0.119, 763416), (500, 27.73, 38.5, 0.24, 0.11, 763416),
                           (1000, 28.64, 50.6, 0.205, 0.1, 763416), (3000, 29.88, 101.2, 0.13, 0.07, 853208),
                           (7000, 29.59, 207.3, 0.105, 0.058, 912168)],
            "TokenGS, 5": [(250, 26.98, 40.0, 0.298, 0.114, 532412), (500, 27.85, 43.9, 0.247, 0.106, 532412),
                           (1000, 28.63, 53.3, 0.205, 0.098, 532412), (3000, 29.77, 94.0, 0.125, 0.055, 643899),
                           (7000, 29.66, 180.5, 0.098, 0.047, 735024)],
            "TokenGS, 15": [(250, 27.1, 52.8, 0.385, 0.127, 302352), (500, 27.77, 54.4, 0.31, 0.115, 302352),
                            (1000, 28.6, 60.4, 0.252, 0.106, 302352), (3000, 29.62, 88.6, 0.144, 0.059, 440634),
                            (7000, 29.2, 153.9, 0.102, 0.044, 565760)],
            "TokenGS, 50": [(250, 27.31, 85.6, 0.423, 0.133, 257576), (500, 27.82, 87.6, 0.341, 0.12, 257576),
                            (1000, 28.63, 93.1, 0.278, 0.114, 257576), (3000, 29.77, 119.6, 0.142, 0.055, 403177),
                            (7000, 29.7, 182.6, 0.109, 0.055, 542776)],
        },
        "rays": [("3DGUT rasterizes", 30.3, 30.329, 7, 5, 4), ("3DGRT traces rays", 30.2, 28.941, 71, 68, 20)],
        "kitchen": {
            "gsplat, drawn by gsplat": (30.88, 30.69, 22.9, 1.71),
            "3DGUT, drawn by 3DGUT": (30.53, 31.06, 37.1, 5.56),
            "3DGUT, drawn by plain gsplat": (18.05, 18.11, 37.1, 1.9),
            "3DGUT, drawn by gsplat along the ray": (30.54, 31.07, 37.1, 3.03),
        },
    }


@app.function
def crossing(guess, noise):
    """The number of photos at which the fit of the toy in section 1 has the same error as the guess."""
    return (noise / guess) ** 2


@app.function
def patch_scene(guess, noise, n, seed=5, patches=24):
    """One draw of the toy in section 1: (true gray values, the guess, the mean of n noisy photos)."""
    rng = np.random.default_rng(seed)
    true = 0.5 + 0.22 * np.sin(np.arange(patches) / 3.0) + 0.1 * np.cos(np.arange(patches) / 1.3)
    return true, true + guess * rng.standard_normal(patches), true + noise * rng.standard_normal((96, patches))[:n].mean(0)


@app.function
def error_ratio(decibels):
    """How many times smaller the mean squared error is when the PSNR is larger by `decibels`."""
    return 10.0 ** (decibels / 10.0)


@app.function
def best_within(seconds):
    """The row of the race with the highest PSNR among the methods that need at most `seconds`; None if there is none."""
    rows = [r for r in measured()["race"] if r[3] is not None and r[3] <= seconds]
    return max(rows, key=lambda r: r[6]) if rows else None


@app.function
def bar_error(m, width=1.0):
    """The error of the toy picture in section 3: 0 if the drawn bar lies on the photo, near 1 if they do not touch.

    Both bars have the brightness exp(-(x - centre)^2 / (2 width^2)). The error is the sum of the squared differences,
    divided by the sum for two bars far apart.
    """
    return 1.0 - np.exp(-np.square(m) / (4.0 * width**2))


@app.function
def bar_slope(m, width=1.0):
    """The slope of bar_error at the distance m."""
    return m / (2.0 * width**2) * np.exp(-np.square(m) / (4.0 * width**2))


@app.function
def descend(start, steps, rate=0.5):
    """The distances of the drawn bar from the photo during gradient descent: steps + 1 values."""
    path = [float(start)]
    for _ in range(int(steps)):
        path.append(path[-1] - rate * float(bar_slope(path[-1])))
    return np.array(path)


@app.function
def steps_needed(start, goal=0.01):
    """The first step at which the error of the toy falls below `goal`."""
    path, k = float(start), 0
    while bar_error(path) >= goal:
        path, k = path - 0.5 * float(bar_slope(path)), k + 1
    return k


@app.function
def pixel_errors(share, large, small=0.1, pixels=100):
    """The toy of section 4: `share` percent of the pixels have the depth error `large`, the others `small`. Sorted."""
    bad = int(round(share * pixels / 100))
    return np.sort(np.r_[np.full(pixels - bad, small), np.full(bad, float(large))])


@app.function
def reach(steps, rate=1.6e-4, last=0.01):
    """The sum of the learning rates of a position over a fit, as a share of the size of the scene.

    recon_gsplat.py starts with 1.6e-4 times the scene size and shrinks the rate evenly to 1 % at the last step.
    """
    q = last ** (1.0 / steps)
    return rate * (1.0 - q**steps) / (1.0 - q)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What is the difference between a feed-forward network and a fit, when both write the 3D Gaussians of a scene?",
         "The network learned from other scenes and writes the numbers in one pass. The fit changes the numbers until the drawn photos match this scene."),
        ("One method has 6 dB more PSNR than another. What does this say about the squared error?",
         "It is about four times smaller: 10 to the power 0.6."),
        ("Why does a fit need many steps when a drawn bar does not touch the bar in the photo?",
         "A small move changes nothing in the picture. The slope of the error is almost zero, and so is each step."),
        ("What is a feed-forward network good for in the pipeline?",
         "A preview in seconds, and a near start for a short fit."),
        ("Two scenes have the same median depth error, and one has twice the mean. What does this say?",
         "Half of the pixels are equally good. The other scene has some pixels that are far off."),
        ("Why does a high PSNR not prove a right shape?",
         "A point keeps its pixel when it moves along the ray of a camera. Only another camera sees the move."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "An average calms the noise",
         "The average of n independent measurements with the spread σ has the spread σ/√n."),
        ("T2", "PSNR from the squared error",
         "For colors between 0 and 1, the PSNR is 10 times the base-10 logarithm of 1 divided by the mean squared error."),
        ("T3", "A step follows the slope",
         "A gradient step moves a number against the slope of the error, and the step is as long as the rate times the slope."),
        ("T4", "The median ignores the tail",
         "The median of a list stays the same when its largest values grow. The mean grows with them."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("F", "A fit overtakes a guess", ["T1"]),
        ("R", "Eleven ways, one video", ["F", "T2"]),
        ("S", "A near start saves steps", ["R", "T3"]),
        ("D", "Good picture, doubtful shape", ["S", "T4"]),
        ("W", "Raster or rays, same picture", ["R", "T2"]),
        ("G", "When to guess, when to fit", ["D", "W"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation)."""
    return [
        ("footing", "One photo gives a gray value with the noise 0.4. What is the noise of the average of 16 photos?",
         "0.1", ["0.025", "0.4"],
         "The noise falls with the square root of the number: 0.4 / 4 = 0.1 (T1). If this was new, read [Sampling](../foundations/06_sampling_monte_carlo.py)."),
        ("footing", "What does a 3D Gaussian of a scene store?",
         "Place, size, turn, color, opacity", ["A triangle and its texture", "One pixel of one photo"],
         "It is a soft ellipsoid in space. If this was new, read [Gaussian splatting](30_gaussian_splatting.py)."),
        (1, "The guess gets twice as good: g falls to one half. How many photos does the fit now need to catch up?",
         "Four times as many", ["Twice as many", "The same number"],
         "The crossing lies at (σ/g)². Half of g makes it four times larger."),
        (2, "gsplat reaches 30.8 dB and ReCoSplat 25.0 dB. How do their mean squared errors compare?",
         "Almost four times smaller for gsplat", ["Almost six times smaller for gsplat", "About 23 % smaller for gsplat"],
         "5.8 dB more is a factor of 10 to the power 0.58, about 3.8 (T2)."),
        (2, "Which method got the least help from outside?",
         "AnySplat", ["TokenGS", "gsplat"],
         "AnySplat got photos only. The other two also got the cameras, and TokenGS a rough depth."),
        (3, "The drawn bar starts far from the bar in the photo. Why does the first step move it so little?",
         "The slope is almost zero there", ["The error is almost zero there", "The rate is almost zero there"],
         "The bars do not touch. A small move changes nothing in the picture, so the slope and the step are tiny (T3)."),
        (3, "What did the experiment with the two starts change?",
         "Everything about the start at once", ["Only the positions of the start", "Only the number of Gaussians"],
         "The network also sets the size, the turn, the color, the opacity and the number. So the test does not say which one helped."),
        (4, "The median depth error is equal for two scenes, and the mean is larger for the second. What is true?",
         "Some pixels of the second are far off", ["All pixels of the second are worse", "The second has more pixels"],
         "The largest errors move the mean and leave the median alone (T4)."),
        (5, "Raster and rays give 30.3 and 30.2 dB. What differs in this test?",
         "The time for a picture", ["The photos of the test", "The number of steps"],
         "7 ms against 71 ms. Both trained for 10,000 steps on the same video."),
    ]


@app.function
def quiz_options(card):
    """The options of a quiz card in a fixed mixed order: the right answer is not always first."""
    _, question, right, wrongs, _ = card
    options = [right, *wrongs]
    order = np.random.default_rng(sum(map(ord, question))).permutation(len(options))
    return [options[i] for i in order]


@app.function
def quiz_group(where):
    """(numbered question, options) for the quiz cards of `where`, in order."""
    cards = [c for c in quiz_cards() if c[0] == where]
    return [(f"{k}. {c[1]}", quiz_options(c)) for k, c in enumerate(cards, start=1)]


@app.function
def quiz_feedback(where, values):
    """(title, text) for each quiz question of `where`, given the chosen options (None: no answer yet)."""
    cards = [c for c in quiz_cards() if c[0] == where]
    out = []
    for k, (card, value) in enumerate(zip(cards, values), start=1):
        right, why = card[2], card[4]
        if value is None:
            out.append((f"Question {k}: answer first, then open", f"The answer: {right}. {why}"))
        elif value == right:
            out.append((f"Question {k}: right", why))
        else:
            out.append((f"Question {k}: not this one", f"The answer: {right}. {why}"))
    return out


@app.function
def map_mermaid():
    """The dependency map as Mermaid code: the given truths on top, the goal at the bottom."""
    lines = ["graph TD"]
    lines += [f'    {tid}(["{tid}: {label}"])' for tid, label, _ in given_truths()]
    for nid, label, parents in idea_map():
        lines.append(f'    {nid}["{label}"]')
        lines += [f"    {p} --> {nid}" for p in parents]
    return "\n".join(lines)


@app.function
def test_guess_against_fit_by_simulation():
    # 40 scenes of 24 patches for each of five seeds: the mean square error of the fit must follow noise^2 / n (T1).
    # A sample variance of 960 values has the relative standard error sqrt(2 / 960) = 4.6 %; the tolerance is 25 %.
    for seed in range(5):
        for n in (1, 4, 16, 64):
            misses = [np.square(np.subtract(*patch_scene(0.1, 0.4, n, seed=100 * seed + k)[::2])).mean() for k in range(40)]
            assert abs(np.mean(misses) / (0.4**2 / n) - 1.0) < 0.25
    assert crossing(0.1, 0.4) == 16.0 and abs(crossing(0.05, 0.4) - 4 * 16.0) < 1e-9


@app.function
def test_bar_error_against_a_drawn_row():
    # Second way: draw both bars on 60,001 pixels and sum the squared differences. The slope by central differences.
    x = np.linspace(-30.0, 30.0, 60_001)
    bar = lambda centre: np.exp(-0.5 * (x - centre) ** 2)
    for m in (0.3, 1.0, 2.5, 4.0):
        assert abs(np.sum((bar(0.0) - bar(m)) ** 2) / (2.0 * np.sum(bar(0.0) ** 2)) - bar_error(m)) < 1e-9
        assert abs((bar_error(m + 1e-5) - bar_error(m - 1e-5)) / 2e-5 - bar_slope(m)) < 1e-8


@app.function
def test_a_near_start_needs_fewer_steps():
    need = [steps_needed(m) for m in np.arange(0.5, 5.01, 0.25)]
    assert all(b >= a for a, b in zip(need, need[1:]))
    assert [steps_needed(m) for m in (1.0, 3.0, 4.0, 5.0)] == [7, 20, 48, 219]
    path = descend(4.0, 60)
    assert bar_error(path[47]) >= 0.01 > bar_error(path[48]) and np.all(np.diff(path) < 0)


@app.function
def test_reach_against_a_sum():
    for steps in (250, 7000):
        rates, now = [], 1.6e-4
        for _ in range(steps):
            rates.append(now)
            now *= 0.01 ** (1.0 / steps)
        assert abs(sum(rates) - reach(steps)) < 1e-10
    assert round(100 * reach(250), 1) == 0.9 and round(100 * reach(7000)) == 24


@app.function
def test_pixel_errors():
    row = pixel_errors(10, 2.0)
    assert abs(row.mean() - 0.29) < 1e-12 and np.median(row) == 0.1
    assert np.median(pixel_errors(49, 3.0)) == 0.1


@app.function
def test_numbers_that_the_text_quotes():
    m = measured()
    race = {r[0]: r for r in m["race"]}
    assert best_within(1) is None and best_within(37)[0] == "ReCoSplat" and best_within(38)[0] == "gsplat, our own loop"
    assert best_within(250)[0] == "Splatfacto"
    gain = race["gsplat, our own loop"][6] - race["ReCoSplat"][6]
    assert round(gain, 1) == 5.8 and round(error_ratio(gain), 1) == 3.8
    assert round(race["Splatfacto"][6] - race["gsplat, our own loop"][6], 1) == 1.0
    fixed = [r[6] for r in m["race"] if r[1].startswith("fit") and "may move" not in r[0]]
    assert min(fixed) > 30.7 > 25.1 > max(r[6] for r in m["race"] if r[1].startswith("network"))
    depth, five = m["fits"]["depth maps"], m["fits"]["TokenGS, 5"]
    assert round(five[0][1] - depth[0][1], 1) == 9.3 and round(five[4][1] - depth[4][1], 1) == 6.5
    assert five[0][2] < depth[4][2] and five[0][1] > depth[4][1]
    assert round(five[0][1] - m["alone"][5][0], 1) == 7.7
    assert round(five[0][3] / depth[0][3], 1) == 2.3 and five[4][4] < depth[4][4] < depth[4][3] < five[4][3]
    nets = [rows for name, rows in m["fits"].items() if name != "depth maps"]
    assert all(rows[4][1] < rows[3][1] for rows in nets)
    assert min(r[0][5] for r in nets) == 257576 and max(r[0][5] for r in nets) == 763416
    assert all(rows[k][3] > depth[k][3] for rows in nets for k in range(5))
    assert all(rows[k][4] < depth[k][4] for rows in nets for k in (3, 4))
    kitchen = m["kitchen"]
    assert kitchen["gsplat, drawn by gsplat"][0] > kitchen["3DGUT, drawn by 3DGUT"][0]
    assert kitchen["gsplat, drawn by gsplat"][1] < kitchen["3DGUT, drawn by 3DGUT"][1]


@app.function
def test_quiz_answers():
    assert 0.4 / math.sqrt(16) == 0.1 and round(10**0.6) == 4
    assert abs(crossing(0.05, 0.4) / crossing(0.1, 0.4) - 4.0) < 1e-9


@app.function
def test_learning_design():
    seen = {t[0] for t in given_truths()}
    for nid, _, parents in idea_map():
        assert parents and all(p in seen for p in parents)
        seen.add(nid)
    for card in quiz_cards():
        options = quiz_options(card)
        assert card[2] in options and len(options) == 1 + len(card[3])
    assert sum(len(quiz_group(w)) for w in {c[0] for c in quiz_cards()}) == len(quiz_cards())


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # One color for each role, the same in every chapter (AUTHORING.md).
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Guess the scene or fit it: what a network is good for

    A network can write the 3D Gaussians of a scene in seconds. Our pipeline still fits them to the photos for minutes.
    A 3D Gaussian is a soft ellipsoid with a place, a size, a turn, a color and an opacity.
    Many of them together draw a photo, as [Gaussian splatting](30_gaussian_splatting.py) shows.
    Why spend the minutes? This notebook compares both ways on photos that were hidden from all of them.
    Then it looks for the job that the network does well.

    | Where this idea lives in the repository | File |
    |:---|:---|
    | Eleven methods on one phone video | [`splat_race.py`](../../real2sim2real/experiments/splat_race.py), [`splat_race.json`](../../real2sim2real/results/splat_race.json) |
    | Two kinds of start for the same fit | [`tokengs_start.py`](../../real2sim2real/experiments/tokengs_start.py), [`tokengs_start.json`](../../real2sim2real/results/tokengs_start.json) |
    | The fit and the network as steps of the pipeline | [`recon_gsplat.py`](../../real2sim2real/plugins/recon_gsplat.py), [`recon_tokengs.py`](../../real2sim2real/plugins/recon_tokengs.py) |
    | Raster against rays | [`rays.json`](../../real2sim2real/results/rays.json) |
    | A second scene, the Eyeful Tower kitchen | [`kitchen_methods.json`](../../real2sim2real/results/kitchen_methods.json) |

    The measurements cover recorded photos only. The phone video is an iPhone film of a table from the public data set WildRGB-D.
    The kitchen is the one of the Eyeful Tower data set of Meta, also public.
    Each row is one run. No robot took part.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    footing_quiz = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group("footing")])
    mo.vstack(
        [
            mo.md(r"""
            ## Before you start

            These questions check what this notebook builds on. Pick an answer, then open its line below.
            A wrong answer names the notebook to read first.
            """),
            *footing_quiz,
        ]
    )
    return (footing_quiz,)


@app.cell(hide_code=True)
def _(footing_quiz, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback("footing", footing_quiz.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## What this notebook takes as given

            These facts hold without exceptions. Every idea below rests on them.
            """),
            mo.md("| Id | Fact |\n|---|:---|\n" + "\n".join(f"| {t} | {s} |" for t, _, s in given_truths())),
            mo.mermaid(map_mermaid()),
            mo.md(r"""
            Read the map from the top. An arrow means: the upper box is needed for the lower box.
            The bottom box is the goal of this notebook.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Two ways to get the numbers of a scene

    A scene of 3D Gaussians is a long list of numbers. Something must fill in the list.

    - A guess: a network learned from many other scenes. It reads your photos once and writes the list.
      The field calls this feed-forward. [AnySplat](../../integrations/anysplat/README.md),
      [ReCoSplat](../../perception/recosplat/README.md) and [TokenGS](https://arxiv.org/abs/2604.15239) work this way.
    - A fit: start with rough numbers, draw a photo, and compare it with the real one. Change the numbers a little and repeat.
      gsplat, Splatfacto and 3DGUT work this way, for thousands of steps.

    A toy shows when each one wins. The scene is a row of 24 gray patches. The guess misses each patch by about $g$,
    because your scene differs from the scenes of its training. In this toy more photos do not help the guess.
    The fit knows nothing at the start. It averages $n$ photos, and each photo has the noise $\sigma$ (T1).
    All values are gray levels between 0 and 1.
    Predict before you drag: from how many photos on does the fit win?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    duel = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"e_{\text{guess}} &= g = \note{gg}{\tangle{g}},\qquad e_{\text{fit}} = \frac{\sigma}{\sqrt{n}},\qquad n = \note{nn}{\tangle{n}} \\[8pt]"
                r"\sigma &= \note{ss}{\tangle{sigma}},\qquad n^{*} = \left(\frac{\sigma}{g}\right)^{2}"
                r"\end{aligned}"
            ),
            parameters={
                "g": {"value": 0.10, "min_value": 0.02, "max_value": 0.30, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
                "n": {"value": 4, "min_value": 1, "max_value": 96, "step": 1, "digits": 0, "color": DATA},
                "sigma": {"value": 0.40, "min_value": 0.05, "max_value": 0.80, "step": 0.01, "digits": 2, "color": UNCERTAINTY},
            },
            notes={"gg": "miss of the guess", "nn": "photos", "ss": "noise of one photo"},
            theme="light",
        )
    )
    return (duel,)


@app.cell(hide_code=True)
def _(ObservablePlot, duel, mo):
    _g, _n, _s = duel.values["g"], int(duel.values["n"]), duel.values["sigma"]
    _true, _guess, _fit = patch_scene(_g, _s, _n)
    _star = crossing(_g, _s)
    _grid = np.geomspace(1, 96, 60)
    duel_curves = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 38,
            x: { type: "log", domain: [1, 100], label: "photos n (log scale)", ticks: [1, 3, 10, 30, 100], tickFormat: d => String(d) },
            y: { domain: [0, 0.8], label: "error, gray levels", grid: true },
            color: { legend: true, domain: ["guess", "fit"], range: ["#b45b1b", "#246bce"] },
            marks: [
                Plot.ruleX([n], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "n", y: "e", stroke: "who", strokeWidth: 2, clip: true }),
                Plot.dot(now, { x: "n", y: "e", fill: "who", r: 5 }),
            ],
        })
        """,
        variables={"rows": [{"n": float(k), "e": e, "who": w} for k in _grid for w, e in (("guess", _g), ("fit", _s / math.sqrt(k)))],
                   "now": [{"n": _n, "e": _g, "who": "guess"}, {"n": _n, "e": _s / math.sqrt(_n), "who": "fit"}], "n": _n},
        width=310,
        height=250,
    )
    duel_row = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 38,
            x: { domain: [0, 25], label: "patch of the scene", ticks: [1, 8, 16, 24] },
            y: { domain: [-0.3, 1.3], label: "gray level", grid: true },
            color: { legend: true, domain: ["true", "guess", "fit"], range: ["#444444", "#b45b1b", "#246bce"] },
            marks: [
                Plot.line(rows.filter(d => d.who == "true"), { x: "i", y: "v", stroke: "who", strokeWidth: 2 }),
                Plot.dot(rows.filter(d => d.who != "true"), { x: "i", y: "v", fill: "who", r: 3, clip: true }),
            ],
        })
        """,
        variables={"rows": [{"i": i + 1, "v": float(v[i]), "who": w} for w, v in (("true", _true), ("guess", _guess), ("fit", _fit))
                            for i in range(24)]},
        width=370,
        height=250,
    )
    _winner = "The two are equal." if abs(_n - _star) < 1e-9 else ("The fit is better." if _n > _star else "The guess is better.")
    mo.vstack(
        [
            duel,
            mo.hstack([duel_curves, duel_row], justify="start", gap=1),
            mo.md(rf"""
            Left: the expected errors. Right: one draw of the toy. With {_n} photos the guess misses by {_g:.2f} and the fit by {_s / math.sqrt(_n):.2f}.
            **{_winner}** The two errors are equal at $n^* = {_star:.1f}$ photos.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(rf"""
    **Analogy.** Guess the weight of an apple by its look, or put it on a shaky scale. One reading can be worse than your guess.
    The average of many readings beats it.

    **Do.** Predict first, then drag to check:

    1. Drag $n$ from 4 to 64. When does the blue dot fall below the orange one?
    2. Set $g = 0.05$, a guess twice as good. Where does the crossing $n^*$ go?
    3. Set $\sigma = 0.80$, a bad camera. Who wins with 60 photos and $g = 0.10$?

    **Observe.** Take $g = 0.10$ and $\sigma = 0.40$. With 4 photos the fit misses by $0.40/\sqrt{{4}} = 0.20$, and the guess wins.
    At {crossing(0.1, 0.4):.0f} photos both miss by 0.10. With 64 photos the fit misses by 0.05.
    Half of the miss $g$ moves the crossing to {crossing(0.05, 0.4):.0f} photos, four times as many.
    With $\sigma = 0.80$ and 60 photos the fit misses by {0.8 / math.sqrt(60):.2f}, so the guess still wins, but only just.

    The toy leaves much out. A real network reads the photos, and a real fit can end in a wrong scene.
    Which one wins on real photos is a question for a test.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_duel = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_duel])
    return (check_duel,)


@app.cell(hide_code=True)
def _(check_duel, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_duel.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Eleven ways, one video, 14 hidden photos

    The script `splat_race.py` gives one phone video to eleven methods and hides every eighth photo.
    Each method then draws the 14 hidden views, and the script compares them with the photos.
    The score is the PSNR, the peak signal-to-noise ratio in decibels: $\text{PSNR} = 10\log_{10}(1/E)$.
    $E$ is the mean squared error of the colors, which lie between 0 and 1. See [Reconstruction in the chain](05_recon_depth_loss.py).

    Two scores tell how the errors compare: $E_1/E_2 = 10^{(\text{PSNR}_2 - \text{PSNR}_1)/10}$.
    For example, 30 dB against 20 dB means a ten times smaller squared error.
    Now give each method the same time $t$, and take the best one that is ready. $t_i$ is the time of method $i$, in seconds.
    Predict before you drag: at how many seconds does a fit take the lead?
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, mo):
    budget = mo.ui.anywidget(
        TangleLatex(
            latex=r"\text{best} = \max\{\,\text{PSNR}_i : t_i \le t\,\},\qquad t = \note{tt}{\tangle{t}}\ \text{s}",
            parameters={"t": {"value": 10, "min_value": 1, "max_value": 250, "step": 1, "digits": 0, "color": DATA}},
            notes={"tt": "seconds you can wait"},
            theme="light",
        )
    )
    return (budget,)


@app.cell(hide_code=True)
def _(ObservablePlot, budget, mo):
    _t = int(budget.values["t"])
    _best = best_within(_t)
    _rows = [{"name": r[0].replace(", our own loop", "").replace(" on this scene", "").replace(", finds the cameras itself", ", own cameras"),
              "kind": "fit" if r[1] == "fit" else "network", "t": r[3], "p": r[6], "ready": r[3] <= _t}
             for r in measured()["race"] if r[3] is not None]
    race_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 40, marginRight: 20,
            x: { type: "log", domain: [1, 300], label: "seconds (log scale)", ticks: [1, 3, 10, 30, 100, 300], tickFormat: d => String(d) },
            y: { domain: [12, 34], label: "PSNR on the hidden photos, dB", grid: true },
            color: { legend: true, domain: ["fit", "network"], range: ["#246bce", "#b45b1b"] },
            marks: [
                Plot.rectX([{ a: 1, b: t }], { x1: "a", x2: "b", y1: 12, y2: 34, fill: "#147a68", fillOpacity: 0.07 }),
                Plot.ruleX([t], { stroke: "#147a68", strokeDasharray: "4,4" }),
                Plot.dot(rows, { x: "t", y: "p", stroke: "kind", strokeWidth: 2, r: 5, fill: d => d.ready ? (d.kind == "fit" ? "#246bce" : "#b45b1b") : "white" }),
                Plot.text(rows.filter(d => d.t < 100), { x: "t", y: "p", text: "name", dx: 9, textAnchor: "start", fill: "#444444", fontSize: 11 }),
                Plot.text(rows.filter(d => d.t >= 100), { x: "t", y: "p", text: "name", dy: -13, dx: 14, textAnchor: "end", fill: "#444444", fontSize: 11 }),
            ],
        })
        """,
        variables={"rows": _rows, "t": _t},
        width=660,
        height=330,
    )
    _line = (f"The best picture within {_t} s comes from **{_best[0]}** with {_best[6]:.1f} dB."
             if _best else f"No method is ready within {_t} s.")
    mo.vstack(
        [
            budget,
            race_plot,
            mo.md(rf"""
            Each dot is one method. Filled dots are ready within your time. {_line}
            The result file gives no seconds for the two rows with 3DGUT. So they stand only in the table below.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    def _seconds(row):
        return "minutes, not in the file" if row[3] is None else f"{row[3]}" + (" with program start" if row[4] else "")

    _race = measured()["race"]
    _table = "\n".join(f"    | {r[0]} | {r[1]} | {r[2]} | {_seconds(r)} | {'not in the file' if r[5] is None else f'{r[5]:,}'} | {r[6]:.1f} |" for r in _race)
    _p = {r[0]: r[6] for r in _race}
    _gain = _p["gsplat, our own loop"] - _p["ReCoSplat"]
    mo.md(rf"""
    **Analogy.** An experienced painter sketches your face from a glance. A patient one compares every line with you. The sketch is ready first.

    **Do.** Predict first, then drag to check:

    1. Start at 10 s. Which method leads, and what did it need besides the photos?
    2. Drag from 37 to 38 s. How large is the jump?
    3. Drag to 250 s. How much does the longer wait add?

    **Observe.** From 2 to 37 s ReCoSplat leads with {_p["ReCoSplat"]:.1f} dB. At 38 s our gsplat loop takes over with {_p["gsplat, our own loop"]:.1f} dB.
    That is {_gain:.1f} dB more, so its squared error is {error_ratio(_gain):.1f} times smaller. Splatfacto adds {_p["Splatfacto"] - _p["gsplat, our own loop"]:.1f} dB at 145 s.

    | Method | Kind | Needs besides the photos | Seconds | Gaussians | PSNR, dB |
    |:---|:---|:---|:---|---:|---:|
{_table}

    Every fit with fixed cameras lies above every network. The fit that could also move its cameras fell to {_p["Splatfacto, cameras may move"]:.1f} dB.
    The files give no cause for that. ArtiFixer3D is a network that repairs the drawn views, and a second fit then learns from them.
    See [ArtiFixer3D](36_artifixer3d_distillation.py).
    More Gaussians do not mean a better picture: AnySplat wrote the most and has the lowest score.

    Five limits belong to this table:

    - It is one video, and the pictures have only 224 x 224 pixels. Do not read it as a general ranking.
    - The methods got different help. AnySplat read 64 photos and nothing else, the others read 96.
    - Two rows find the cameras themselves. The script then moves the hidden cameras into their world, and an error there costs PSNR too.
    - The seconds leave out the search for the cameras. They also leave out the program start, except where the table says so.
    - All rows used an image center that lies half a pixel off, in the training and the hidden photos. The effect is not measured.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_race = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_race])
    return (check_race,)


@app.cell(hide_code=True)
def _(check_race, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_race.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The start decides a short fit

    So the network loses as a painter. It can still help the fit, because a fit must start somewhere.

    A toy first. A photo shows one bright bar on a row of pixels. We draw a second bar, both 1 cm wide ($s$), at the distance $m$.
    The error $E$ is 0 if the bars lie on each other, and near 1 if they do not touch.
    Each step moves the bar against the slope of the error (T3), with the rate $\lambda = 0.5\ \text{cm}^2$:

    $$E(m) = 1 - e^{-m^2/(4s^2)},\qquad m \leftarrow m - \lambda\,\frac{m}{2s^2}\,e^{-m^2/(4s^2)}.$$

    At $m = 1$ cm the first step is $0.5 \cdot 0.5 \cdot e^{-0.25} = 0.19$ cm. At $m = 4$ cm it is $0.5 \cdot 2 \cdot e^{-4} = 0.018$ cm.
    Predict before you drag: how many more steps does a start need that is four times as far away?
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    far = mo.ui.anywidget(
        TangleLatex(
            latex=r"m_0 = \note{mm}{\tangle{m}}\ \text{cm},\qquad \text{steps} = \note{kk}{\tangle{k}}",
            parameters={
                "m": {"value": 4.0, "min_value": 0.5, "max_value": 5.0, "step": 0.1, "digits": 1, "color": STATE},
                "k": {"value": 20, "min_value": 0, "max_value": 100, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"mm": "your start", "kk": "steps of the fit"},
            theme="light",
        )
    )
    return (far,)


@app.cell(hide_code=True)
def _(ObservablePlot, far, mo):
    _m, _k = far.values["m"], int(far.values["k"])
    _near, _far = descend(1.0, 100), descend(_m, 100)
    _x = np.linspace(-3.5, 8.5, 121)
    _bars = [{"x": float(x), "b": float(np.exp(-0.5 * (x - c) ** 2)), "who": w} for w, c in (("photo", 0.0), ("your bar", _far[_k])) for x in _x]
    bar_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 38,
            x: { domain: [-3.5, 8.5], label: "place on the row, cm" }, y: { domain: [0, 1.05], label: "brightness", grid: true },
            color: { legend: true, domain: ["photo", "your bar"], range: ["#147a68", "#246bce"] },
            marks: [
                Plot.areaY(rows.filter(d => d.who == "photo"), { x: "x", y: "b", fill: "who", fillOpacity: 0.2 }),
                Plot.line(rows, { x: "x", y: "b", stroke: "who", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _bars},
        width=330,
        height=240,
    )
    fit_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 38,
            x: { domain: [0, 100], label: "steps" }, y: { domain: [0, 1.05], label: "error E", grid: true },
            color: { legend: true, domain: ["start at 1 cm", "your start"], range: ["#b45b1b", "#246bce"] },
            marks: [
                Plot.ruleX([k], { stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "k", y: "e", stroke: "who", strokeWidth: 2 }),
                Plot.dot(rows.filter(d => d.k == k), { x: "k", y: "e", fill: "who", r: 5 }),
            ],
        })
        """,
        variables={"rows": [{"k": i, "e": float(bar_error(p[i])), "who": w} for w, p in (("start at 1 cm", _near), ("your start", _far))
                            for i in range(101)], "k": _k},
        width=330,
        height=240,
    )
    mo.vstack(
        [
            far,
            mo.hstack([bar_plot, fit_plot], justify="start", gap=1),
            mo.md(rf"""
            After {_k} steps your bar is {_far[_k]:.2f} cm away, with the error {bar_error(_far[_k]):.3f}. The start at 1 cm has {bar_error(_near[_k]):.3f}.
            Your start needs **{steps_needed(_m)} steps** to get below an error of 0.01, the start at 1 cm needs {steps_needed(1.0)}.
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(rf"""
    **Analogy.** You search a radio station by ear. Near the station the noise tells you where to turn. Far away all noise sounds the same.

    **Do.** Predict first, then drag to check:

    1. Keep the start at 4 cm and drag the steps from 0 to 60. When does the error begin to fall?
    2. Set the start to 3 cm, then to 5 cm. How do the needed steps change?

    **Observe.** From 1 cm the fit needs {steps_needed(1.0)} steps, and from 3 cm {steps_needed(3.0)}. From 4 cm it needs {steps_needed(4.0)}, and from 5 cm {steps_needed(5.0)}.
    Far away the bars do not touch, so a small move changes nothing in the picture. The slope is almost zero, and so is the step.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo):
    _names = list(measured()["fits"])
    _colors = ["#b45b1b", "#a9c8f5", "#6fa3e8", "#246bce", "#123a75"]
    _rows = [{"start": name, "steps": r[0], "p": r[1], "t": r[2]} for name, rows in measured()["fits"].items() for r in rows]
    _spec = """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 38,
            x: XAXIS, y: { domain: [16, 31], label: "PSNR on the hidden photos, dB", grid: true },
            color: { domain: names, range: colors, legend: LEGEND },
            marks: [
                XMARK
                Plot.line(rows, { x: "XKEY", y: "p", stroke: "start", strokeWidth: 2 }),
                Plot.dot(rows, { x: "XKEY", y: "p", fill: "start", r: 3.5 }),
            ],
        })
        """
    start_steps = ObservablePlot(
        _spec.replace("XAXIS", '{ type: "log", domain: [220, 8000] }')
        .replace("XMARK", 'Plot.axisX([250, 500, 1000, 3000, 7000], { text: d => String(d), label: "steps of the fit" }),').replace("XKEY", "steps").replace("LEGEND", "true"),
        variables={"rows": _rows, "names": _names, "colors": _colors}, width=335, height=270,
    )
    start_seconds = ObservablePlot(
        _spec.replace("XAXIS", '{ domain: [0, 215], label: "seconds, with the time of the network" }').replace("XMARK", "").replace("XKEY", "t").replace("LEGEND", "true"),
        variables={"rows": _rows, "names": _names, "colors": _colors}, width=335, height=270,
    )
    mo.vstack(
        [
            mo.md(r"""
            ### The measurement: one fit, two kinds of start

            The script `tokengs_start.py` ran the same fit with gsplat from two kinds of start. The photos, the settings and the loss stayed the same.

            - Depth maps: 300,000 round Gaussians. Each one takes its place from a pixel of a depth map and its color from the photo.
              All start with the opacity 0.1. A depth map is a picture of distances. For this video a network guessed it from each photo.
            - TokenGS: the Gaussians that this network wrote, each with its own size, turn, color and opacity.
              TokenGS reads 16 photos at a time, and it needs the same depth maps to set its scale.
              The number behind its name counts the tuning steps on this scene before the fit: 0, 5, 15 or 50.

            The 14 hidden photos have 480 x 640 pixels here. So do not compare these PSNR values with section 2.
            """),
            mo.hstack([start_steps, start_seconds], justify="start", gap=1),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    _fits, _alone = _m["fits"], _m["alone"]
    _table = "\n".join(f"    | {rows[0][0]:,} | " + " | ".join(f"{r[1]:.2f} dB, {r[2]:.0f} s" for r in rows) + " |" for rows in zip(*_fits.values()))
    _depth, _five = _fits["depth maps"], _fits["TokenGS, 5"]
    _solo = ", ".join(f"{p:.2f}" for p, _ in _alone.values())
    mo.md(rf"""
    | Steps of the fit | Depth maps | TokenGS, 0 | TokenGS, 5 | TokenGS, 15 | TokenGS, 50 |
    |---:|:---|:---|:---|:---|:---|
{_table}

    Read the row with 250 steps. The depth start reaches {_depth[0][1]:.2f} dB, and TokenGS with 5 tuning steps {_five[0][1]:.2f} dB.
    That is {_five[0][1] - _depth[0][1]:.1f} dB more. The network costs {_alone[5][1]:.1f} s, so this picture is ready after {_five[0][2]:.1f} s.
    The depth start has only {_depth[4][1]:.2f} dB after {_depth[4][2]:.1f} s. If you have less than half a minute, only the depth start gives you a fit.

    The network needs the fit just as much. Drawn without any fit, its Gaussians give {_solo} dB for 0, 5, 15 and 50 tuning steps.
    After 5 tuning steps, 250 steps of the fit add {_five[0][1] - _alone[5][0]:.1f} dB.

    The gap between the two starts shrinks from {_five[0][1] - _depth[0][1]:.1f} to {_five[4][1] - _depth[4][1]:.1f} dB after 7,000 steps. It does not close.
    All four network starts lose a little between 3,000 and 7,000 steps. These are single runs, so small differences may be chance.

    The toy shows one mechanism, a far start with a flat slope. The experiment does not prove that this one decides.
    It changed the place, the size, the opacity and the number of the Gaussians together.
    A network is also no must: the gsplat loop of section 2 starts from the points of [COLMAP](21_colmap_sfm.py), with other settings.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_start = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_start])
    return (check_start,)


@app.cell(hide_code=True)
def _(check_start, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_start.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. A good picture does not prove a good shape

    A robot touches surfaces, so the distance to a surface counts as much as its color.
    The same script therefore compares the drawn depth of each pixel with the depth map: $\lvert \text{drawn} - \text{map} \rvert / \text{map}$.
    A value of 0.1 means 10 % too near or too far. The file has two summaries, the mean and the median (the middle value).
    It takes both in each hidden photo and averages the 14 photos.
    They answer different questions (T4). In this toy most pixels have the error 0.1, and a share $q$ has the large error $e$.
    Predict before you drag: which summary notices a few bad pixels?
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, UNCERTAINTY, mo):
    tail = mo.ui.anywidget(
        TangleLatex(
            latex=r"\text{mean} = (1-q)\cdot 0.1 + q\,e,\qquad q = \note{qq}{\tangle{q}}\ \%,\qquad e = \note{ee}{\tangle{e}}",
            parameters={
                "q": {"value": 10, "min_value": 0, "max_value": 45, "step": 1, "digits": 0, "color": UNCERTAINTY},
                "e": {"value": 2.0, "min_value": 0.2, "max_value": 3.0, "step": 0.1, "digits": 1, "color": UNCERTAINTY},
            },
            notes={"qq": "bad pixels", "ee": "their error"},
            theme="light",
        )
    )
    return (tail,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, tail):
    _row = pixel_errors(tail.values["q"], tail.values["e"])
    tail_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 38, marginRight: 60,
            x: { domain: [0, 101], label: "100 pixels, sorted by their error" }, y: { domain: [0, 3.1], label: "depth error", grid: true },
            marks: [
                Plot.ruleX(rows, { x: "i", y1: 0, y2: "e", stroke: "#b9c4cf", strokeWidth: 4 }),
                Plot.ruleY(lines, { y: "v", stroke: "c", strokeWidth: 2 }),
                Plot.text(lines, { x: 101, y: "v", text: "name", textAnchor: "start", dx: 5, dy: "dy", fill: "c" }),
            ],
        })
        """.replace('dy: "dy", ', ""),
        variables={"rows": [{"i": i + 1, "e": float(v)} for i, v in enumerate(_row)],
                   "lines": [{"v": float(_row.mean()), "name": "mean", "c": "#b45b1b"}, {"v": float(np.median(_row)), "name": "median", "c": "#246bce"}]},
        width=640,
        height=200,
    )
    mo.vstack(
        [
            tail,
            tail_plot,
            mo.md(rf"""The mean is **{_row.mean():.3f}**, the median **{np.median(_row):.3f}**. This is the toy, not a measurement."""),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo):
    _names = list(measured()["fits"])
    _colors = ["#b45b1b", "#a9c8f5", "#6fa3e8", "#246bce", "#123a75"]
    _rows = [{"start": name, "steps": r[0], "mean": r[3], "median": r[4]} for name, rows in measured()["fits"].items() for r in rows]
    _spec = """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 38,
            x: { type: "log", domain: [220, 8000] },
            y: { domain: [0, 0.45], label: "KIND depth error", grid: true },
            color: { domain: names, range: colors, legend: true },
            marks: [
                Plot.axisX([250, 500, 1000, 3000, 7000], { text: d => String(d), label: "steps of the fit" }),
                Plot.line(rows, { x: "steps", y: "KIND", stroke: "start", strokeWidth: 2 }),
                Plot.dot(rows, { x: "steps", y: "KIND", fill: "start", r: 3.5 }),
            ],
        })
        """
    depth_plots = [ObservablePlot(_spec.replace("KIND", kind), variables={"rows": _rows, "names": _names, "colors": _colors}, width=335, height=250)
                   for kind in ("mean", "median")]
    mo.vstack([mo.md("### The measurement: the depth of the same fits"), mo.hstack(depth_plots, justify="start", gap=1)], gap=0.6)
    return


@app.cell(hide_code=True)
def _(mo):
    _depth, _five = measured()["fits"]["depth maps"], measured()["fits"]["TokenGS, 5"]
    _table = "\n".join(f"    | {a[0]:,} | {a[3]:.3f} | {b[3]:.3f} | {a[4]:.3f} | {b[4]:.3f} |" for a, b in zip(_depth, _five))
    mo.md(rf"""
    **Analogy.** Nine people in a room earn little, and one owns a bank. The mean income is high, and the median does not notice the banker.

    **Do.** Predict first, then drag to check:

    1. Set $q = 0$, then drag it to 10 %. Which line moves?
    2. Keep $q = 10$ % and drag $e$ to 3. What does the median do?

    **Observe.** With 10 % bad pixels of the error 2 the mean is {pixel_errors(10, 2.0).mean():.2f}, and the median stays at 0.10. Now the measured values:

    | Steps | Mean, depth start | Mean, TokenGS 5 | Median, depth start | Median, TokenGS 5 |
    |---:|---:|---:|---:|---:|
{_table}

    After 250 steps the medians are almost equal, {_depth[0][4]:.3f} and {_five[0][4]:.3f}. The mean of the network start is {_five[0][3] / _depth[0][3]:.1f} times as large.
    So a part of its pixels is far off (T4). In the same moment its picture is {_five[0][1] - _depth[0][1]:.1f} dB better.
    After 7,000 steps the network start has the better median, and the depth start still has the better mean.
    The plots show the same for the other three network starts: a larger mean at every step, and a better median from 3,000 steps on.

    How can a good picture hide a wrong distance? A point keeps its pixel when it moves along the ray of that camera.
    Only a camera at another place sees the move. [Sparse views](33_sparse_views.py), section 2, computes by how much.

    Be careful with these errors. The depth maps are guesses of a network ([metric depth](22_depth_anything_metric.py)), and the script used no measured depth.
    The depth start is made from such maps, and the loss pulls both fits towards them. So this score favors the depth start.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_depth = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(4)])
    mo.vstack([mo.md("Check section 4 before you go on. Answer, then open the line below."), *check_depth])
    return (check_depth,)


@app.cell(hide_code=True)
def _(check_depth, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(4, check_depth.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    _rays = "\n".join(f"    | {r[0]} | {r[1]:.1f} | {r[2]:.1f} | {r[3]} ms | {r[4]} ms | {r[5]} min |" for r in _m["rays"])
    _kitchen = "\n".join(f"    | {name} | {r[0]:.2f} | {r[1]:.2f} | {r[2]:.1f} | {r[3]:.2f} |" for name, r in _m["kitchen"].items())
    _k = _m["kitchen"]
    mo.md(rf"""
    ## 5. Raster or rays: the same picture, another price

    A fit draws thousands of pictures, so the way to draw is a choice too.
    A rasterizer projects each Gaussian onto the picture and blends them there. [3DGUT](32_3dgut_unscented.py) works this way.
    A ray tracer sends a ray from each pixel through the Gaussians. [3DGRT](31_3dgrt_ray_tracing.py) works this way.
    Both trained on the phone video for 10,000 steps, with pictures of 480 x 640 pixels on the same type of GPU:

    | How | PSNR after training | PSNR, drawn again | One picture | Of that on the GPU | Training |
    |:---|---:|---:|---:|---:|---:|
{_rays}

    After training the pictures are equally good, and a traced picture takes ten times as long. So the step `recon.3dgrut` of the pipeline trains with 3DGUT.
    A robot camera with 30 pictures each second leaves 33 ms for one picture. The rasterizer fits into that, the ray tracer does not.
    Rays earn their time where light bends or bounces, for example at a glass or a mirror.
    The README of [3DGRUT](https://github.com/nv-tlabs/3DGRUT-ArtiFixer) names reflection, refraction and shadows.
    One number does not fit. The render program draws the same 3DGRT file with 28.9 dB, and we have no explanation for the difference.

    ### A larger room

    The second scene is the kitchen of the Eyeful Tower data set (Meta), a whole room.
    It tests two fits, with 4,470 photos to learn from and 100 hidden ones.
    No network ran there, so this says nothing about section 3. It shows how the price of a fit grows, here for 30,000 steps:

    | Trained by, drawn by | PSNR, full size | PSNR, half size | Training, min | One picture, ms |
    |:---|---:|---:|---:|---:|
{_kitchen}

    The two fits differ by less than half a decibel. At half size 3DGUT leads, because plain gsplat loses quality in smaller pictures.
    If you shrink the full pictures instead, gsplat leads again.
    We tuned the gsplat settings on this kitchen, and 3DGUT ran with the settings of its authors. That favors gsplat.
    Both fits started from points on a mesh of the room, and that mesh knew the hidden places too.
    The third row is a trap. Plain gsplat draws the 3DGUT file with {_k["3DGUT, drawn by plain gsplat"][0]:.2f} dB instead of {_k["3DGUT, drawn by 3DGUT"][0]:.2f} dB.
    3DGUT weighs a Gaussian along the ray of each pixel, and plain rasterization flattens it into the picture first.
    So a file of Gaussians needs a renderer that works like the one of its training.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_rays = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(5)])
    mo.vstack([mo.md("Check section 5 before you go on. Answer, then open the line below."), *check_rays])
    return (check_rays,)


@app.cell(hide_code=True)
def _(check_rays, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(5, check_rays.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: where the fit catches up with the guess": mo.md(r"""
            The guess misses each patch by about $g$, for any number of photos. The fit averages $n$ values with the noise $\sigma$.
            By T1 it misses by $\sigma/\sqrt{n}$. Both are equal when $g = \sigma/\sqrt{n}$, so $\sqrt{n} = \sigma/g$ and

            $$n^{*} = \left(\frac{\sigma}{g}\right)^{2}.$$

            For $\sigma = 0.40$ and $g = 0.10$ this is $4^2 = 16$. `test_guess_against_fit_by_simulation` draws 200 scenes for each $n$.
            """),
            "Derivation: the error of two bars": mo.md(r"""
            Both bars have the brightness $e^{-(x-c)^2/(2s^2)}$, with the centres $c = 0$ and $c = m$.
            The squared difference has three parts: two squares and minus twice the product of the bars.
            Each square adds up to $s\sqrt{\pi}$. The product adds up to $s\sqrt{\pi}\,e^{-m^2/(4s^2)}$. Divide by the two squares:

            $$E(m) = 1 - e^{-m^2/(4s^2)}.$$

            The chain rule gives the slope $\frac{m}{2s^2}e^{-m^2/(4s^2)}$. It is largest at $m = \sqrt{2}\,s$ and dies out beyond.
            `test_bar_error_against_a_drawn_row` draws both bars on 60,001 pixels and compares.
            """),
            "How far can a Gaussian travel in our fit?": mo.md(rf"""
            The plugin moves the places with the optimizer Adam. One step of Adam moves a number by at most about the learning rate (Kingma and Ba, 2015, section 2.1).
            In `recon_gsplat.py` this rate starts at $1.6 \cdot 10^{{-4}}$ times the size of the scene. It shrinks evenly to 1 % of that at the last step.
            The size of the scene is 1.1 times the largest distance of a camera from the middle of all cameras.

            Add up the rates $r_0 q^k$ with $q = 0.01^{{1/N}}$ over all $N$ steps: $r_0(1 - q^N)/(1 - q)$.
            For $N = 250$ the sum is {100 * reach(250):.1f} % of the scene size, for $N = 7000$ it is {100 * reach(7000):.0f} %.
            So a short fit can hardly correct a wrong place. This is a calculation from the settings, not a measurement.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    _five = _m["fits"]["TokenGS, 5"][0]
    mo.md(rf"""
    ## 6. For your own scan

    | You want | What the measurements suggest |
    |:---|:---|
    | A preview while you still film | A network. ReCoSplat took 2 s for 96 photos with known cameras |
    | A good picture in one minute | A network start and a short fit: {_five[1]:.1f} dB after {_five[2]:.0f} s. Or a gsplat fit from COLMAP points |
    | A scene that a robot touches | The long fit, for the depth. Then measure one length in the room and compare |
    | A mirror or a glass in the scene | A ray tracer, and a GPU with ray-tracing cores (README of 3DGRUT, not measured here) |

    The code of TokenGS is open. Its weights have a license of NVIDIA for internal research, so read it before you build on them.
    The lesson on [AnySplat](../../integrations/anysplat/README.md), section 8, compares a guess and a fit in simulation, where the true cameras are known.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 7. Teach back

            **Teach back.** A colleague says: "The network needs 12 seconds and the fit needs minutes. Let us drop the fit."
            What do the hidden photos say? What job do you give to the network instead? And why do you still check the depth?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            On this video TokenGS alone gives 17.4 dB, and the fits with fixed cameras give more than 30 dB.
            The network writes the start of the fit. Then 250 steps already give a better picture than 7,000 steps from the depth maps.
            The depth of this short fit has a large mean error, although the picture looks good. For a robot, a wrong depth is a wrong place to reach for.
            """)}),
            mo.md(r"""
            **Gap check.** If you doubt that a fit can beat a trained network, reread section 1. If the flat slope did not come to mind, reread section 3.
            For the ideas behind the fit, read [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079) by Kerbl and others.
            For a scene with only a few photos, see [Sparse views](33_sparse_views.py) and [VGGT](25_vggt_few_photos.py).
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 8. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
