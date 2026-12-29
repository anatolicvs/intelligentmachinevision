# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.3",
#     "wigglystuff==0.6.2",
#     "numpy",
#     "scipy",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import math

    import numpy as np
    from scipy.special import ndtri


@app.function
def processed_size(w, h, process_res=504, patch=14):
    """Image size that Depth Anything 3 processes (method upper_bound_resize, the default).

    Mirrors depth_anything_3 at commit 3d835ec, utils/io/input_processor.py: the longest side goes to
    process_res (lines 324 to 334), then each side is rounded to the nearest multiple of 14, ties up (365 to 383).
    """
    longest = max(w, h)
    scale = process_res / float(longest)
    nw, nh = (w, h) if longest == process_res else (max(1, int(round(w * scale))), max(1, int(round(h * scale))))

    def nearest(x):
        down = (x // patch) * patch
        up = down + patch
        return up if abs(up - x) <= abs(x - down) else down

    return max(1, nearest(nw)), max(1, nearest(nh))


@app.function
def processed_focal(fx, fy, w, h, wp, hp):
    """Focal length at the processed resolution (metric_depths in real2sim2real/plugins/metric_mono.py)."""
    return 0.5 * (fx * wp / w + fy * hp / h)


@app.function
def canonical_output(Z, f_p, f_canonical=300.0):
    """Output of a perfect DA3 metric network for a pixel at depth Z: the depth that a camera with focal 300 px
    would need to see the same pixel size (Depth Anything 3, arXiv 2511.10647, Section 4.4)."""
    return np.asarray(Z, dtype=float) * f_canonical / f_p


@app.function
def metres_from_output(o, f_p, f_canonical=300.0):
    """Metric depth from the network output: Z = f o / 300 (depth_anything_3 utils/alignment.py, lines 118 to 133)."""
    return np.asarray(o, dtype=float) * f_p / f_canonical


@app.function
def ratio_sample(s, sigma, eps, k, n, seed):
    """n depth ratios: a share 1 - eps of inliers s (1 + sigma e), e ~ N(0, 1), and a share eps of outliers k s. Seeded."""
    rng = np.random.default_rng(seed)
    r = s * (1.0 + sigma * rng.standard_normal(n))
    n_out = int(round(eps * n))
    r[:n_out] = k * s
    return r


@app.function
def median_closed_form(s, sigma, eps, k):
    """Median of the ratio mixture of ratio_sample() for many points.

    With outliers above the median: (1 - eps) Phi((m/s - 1)/sigma) = 1/2. With outliers below: (1 - eps) Phi(.) + eps = 1/2.
    If k s lies between the two roots, the point mass of the outliers holds the median.
    """
    up = s * (1.0 + sigma * float(ndtri(0.5 / (1.0 - eps))))
    down = s * (1.0 + sigma * float(ndtri((0.5 - eps) / (1.0 - eps))))
    if k * s >= up:
        return up
    if k * s <= down:
        return down
    return k * s


@app.function
def mean_closed_form(s, eps, k):
    """Mean of the ratio mixture: s ((1 - eps) + eps k)."""
    return s * ((1.0 - eps) + eps * k)


@app.function
def mad_over_sigma():
    """MAD / sigma of a Gaussian: the 75 % quantile of N(0, 1), about 0.6745."""
    return float(ndtri(0.75))


@app.function
def median_ratio_scale(network_depths, sfm_depths, min_points=20):
    """Scale from per-frame lists of (network depth, SfM depth) pairs.

    Mirrors sfm_scale in real2sim2real/plugins/metric_mono.py: scale = median of all ratios,
    MAD = median |r - scale|, and the median ratio s_k of each frame with at least 20 points.
    """
    ratios = [np.asarray(d, float) / np.asarray(z, float) for d, z in zip(network_depths, sfm_depths)]
    per_frame = [float(np.median(r)) if len(r) >= min_points else math.nan for r in ratios]
    r = np.concatenate(ratios)
    med = float(np.median(r))
    mad = float(np.median(np.abs(r - med)))
    return {"scale": med, "ratio_mad": mad, "ratio_mad_rel": mad / med, "per_frame": per_frame}


@app.function
def frames_with_scale_errors(s, tau, n_frames, points=80, sigma=0.05, seed=3):
    """Toy capture: frame k has its own scale s_k = s exp(tau g_k); each network depth adds noise sigma. Seeded.

    Returns the SfM depths, the network depths, the scales s_k and the depths after the rescale d s / s_k
    (mono_depth in metric_mono.py).
    """
    rng = np.random.default_rng(seed)
    s_k = s * np.exp(tau * rng.standard_normal(n_frames))
    sfm = [rng.uniform(2.0, 8.0, points) for _ in range(n_frames)]
    net = [sk * z * (1.0 + sigma * rng.standard_normal(points)) for sk, z in zip(s_k, sfm)]
    est = median_ratio_scale(net, sfm)
    after = [d * est["scale"] / f for d, f in zip(net, est["per_frame"])]
    return {"s_k": s_k, "sfm": sfm, "net": net, "after": after, "est": est,
            "after_est": median_ratio_scale(after, sfm)}


@app.function
def upright_turns(up_cam):
    """Quarter turns k (np.rot90) that make a frame upright, from world up (a, b, c) in OpenCV camera axes.

    Mirrors upright_turns in real2sim2real/plugins/metric_mono.py: image up is -y, one turn maps (a, b) to (b, -a).
    """
    a, b = up_cam[0], up_cam[1]
    if abs(a) > abs(b):
        return 1 if a > 0 else 3
    return 0 if b < 0 else 2


@app.function
def measured():
    """Measured numbers of the benchmark used in this notebook. Each value names its results file and key."""
    return {
        "photos": 25,  # results/public_scan_kitchen.json stages["capture.images"].result.frames
        "width": 779,  # stages["capture.images"].result.width
        "height": 520,  # stages["capture.images"].result.height
        "registered": 24,  # stages["poses.colmap"].result.registered
        "sfm_points": 1905,  # stages["poses.colmap"].result.points
        "focal_px": 808.8805256953618,  # stages["poses.colmap"].result.focal_px
        "scale": 0.18582759873337015,  # stages["metric.mono_depth"].result.scale
        "ratio_mad_rel": 0.09631348528721945,  # stages["metric.mono_depth"].result.ratio_mad_rel
        "floor_source": "table_height_prior",  # stages["metric.mono_depth"].result.floor_source
        "support_height_m": 0.75,  # stages["metric.mono_depth"].result.support_heights_m[0]
        "up_correction_deg": 7.2864268189891455,  # stages["metric.mono_depth"].result.up_correction_deg
        "segment_frames": 24,  # stages["segment.florence_sam2"].result.frames
    }


@app.function
def kitchen_focal():
    """Processed size and focal of the kitchen photos at process_res 504, and the factor of a wrong focal."""
    m = measured()
    wp, hp = processed_size(m["width"], m["height"])
    fp = processed_focal(m["focal_px"], m["focal_px"], m["width"], m["height"], wp, hp)
    return {"wp": wp, "hp": hp, "f_p": fp, "factor": m["focal_px"] / fp}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    kf = kitchen_focal()
    return [
        ("Why does a metric depth network need the focal length?",
         "A pixel size fixes only depth / focal (T1). The network predicts the depth of a canonical camera with "
         "focal 300 px; metres = f o / 300."),
        ("Which focal length goes into Z = f o / 300?",
         f"The focal at the processed resolution. For the kitchen photo: {kf['f_p']:.1f} px, not "
         f"{measured()['focal_px']:.1f} px."),
        ("How does metric.mono_depth find the scale of the SfM world?",
         "The median over all SfM points of network depth / SfM depth at the pixel where each point projects."),
        ("Why the median and not the mean of the ratios?",
         "Outliers from edges and reflections pull the mean. The median moves only a little while they stay under half."),
        ("What does MAD / s tell you, and what was it on the kitchen photos?",
         f"The spread of the ratios. Kitchen: {measured()['ratio_mad_rel']:.3f}; for Gaussian ratios that is "
         f"sigma = {measured()['ratio_mad_rel'] / mad_over_sigma():.3f}."),
        ("What does the plugin do with the depth map of frame k after the scale?",
         "It multiplies it by s / $s_{k}$, with $s_{k}$ the median ratio of frame k alone. Then every frame agrees with one world."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Pinhole pixel size",
         "A pinhole camera with focal length f pixels shows an object of size S at depth Z as f S / Z pixels."),
        ("T2", "Scale leaves pixels unchanged",
         "Scaling every 3D point and every camera centre by one positive factor leaves every pixel where it is."),
        ("T3", "Median: half below, half above",
         "At most half of the values of a list lie below its median, and at most half lie above it."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("C", "Canonical camera with focal 300", ["T1"]),
        ("M", "Metres need the processed focal", ["C"]),
        ("R", "Scale is the median ratio", ["M", "T2", "T3"]),
        ("G", "Metric depth maps, one world", ["R"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    kf = kitchen_focal()
    return [
        ("footing", "A camera with f = 500 px shows a 0.5 m box 250 px wide. How far away is the box?",
         "1.0 m", ["2.0 m", "0.5 m", "4.0 m"],
         "Z = f S / (pixel size) = 500 x 0.5 / 250 = 1.0 m. The answer 2.0 m is f / pixel size: it forgets S. "
         "If this was new, read [Cameras and frames](02_cameras_frames.py), section 1."),
        ("footing", "You scale every SfM point and every camera centre by 2. What happens to the pixels?",
         "Every pixel stays", ["Every pixel moves outward", "The image shrinks to half"],
         "Each camera sees the same rays, only longer. So structure from motion cannot see the scale. "
         "If this was new, read [Poses from photos](03_poses_sfm.py), section 3."),
        (1, "A perfect network sees a wall 2 m away at $f_{p}$ = 600 px. What does it output?",
         "1.0", ["2.0", "4.0", "0.5"],
         "o = 300 Z / $f_{p}$ = 300 x 2 / 600 = 1.0. The answer 2.0 assumes the output is in metres already."),
        (1, "You scale the kitchen output with the photo focal, not the processed one. The world comes out:",
         f"{kf['factor']:.2f} times too large", [f"{kf['factor']:.2f} times too small", "Exactly right"],
         f"Z = f o / 300 with f = {measured()['focal_px']:.1f} instead of {kf['f_p']:.1f} px multiplies every depth by "
         f"{kf['factor']:.2f}. The scale s carries that factor into every metre of the scene."),
        (2, "A tenth of the ratios hit a reflection and read 3 s; the rest spread by 10 %. What moves?",
         "Mean +20 %, median +1.4 %", ["Both +20 %", "Mean +1.4 %, median +20 %", "Both +1.4 %"],
         "Mean: 0.9 s + 0.1 x 3 s = 1.2 s. The median only needs a little more of the inliers below it: "
         "(1 - 0.1) Phi(m) = 1/2 gives +1.4 %. Treating both alike forgets T3."),
        (2, "The kitchen ratios have MAD / s = 0.0963. If they were Gaussian, what spread sigma is that?",
         "0.143", ["0.0963", "0.065"],
         "For a Gaussian, MAD = 0.6745 sigma, so sigma = 0.0963 / 0.6745 = 0.143. The answer 0.0963 takes MAD for sigma."),
        (3, "Frame k has the median ratio $s_{k}$ = 1.1 s. What does the plugin multiply its depth map by?",
         "0.909", ["1.100", "1.000"],
         "s / $s_{k}$ = 1 / 1.1 = 0.909. Multiplying by 1.1 doubles the error instead of removing it."),
        (3, "World up in camera axes is (0.9, 0.1, 0.4). How many quarter turns does upright_turns return?",
         "1", ["3", "0", "2"],
         "Up points to the image right (a > 0 and larger than b), so one counter-clockwise turn brings it to the top. "
         "The answer 3 turns the wrong way."),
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
def test_canonical_depth_matches_the_pinhole():
    # Independent route (T1): an object of size S at depth Z covers f S / Z pixels. Solve 300 S / Z_c for the
    # same pixel size: Z_c is the canonical depth. Then metres_from_output must give Z back.
    rng = np.random.default_rng(0)
    for _ in range(200):
        f, Z, S = rng.uniform(200, 3000), rng.uniform(0.2, 10.0), rng.uniform(0.01, 2.0)
        pixels = f * S / Z
        Z_c = 300.0 * S / pixels
        assert abs(float(canonical_output(Z, f)) - Z_c) < 1e-9 * Z_c
        assert abs(float(metres_from_output(Z_c, f)) - Z) < 1e-9 * Z


@app.function
def test_processed_size_matches_hand_values():
    # Hand values of the DA3 rule: 779 x 520 -> 504 x 336.4 -> 504 x 336 (336 = 24 x 14);
    # 1920 x 1440 -> 504 x 378 (27 x 14); 640 x 480 -> 504 x 378; 520 x 779 (portrait) -> 336 x 504.
    assert processed_size(779, 520) == (504, 336)
    assert processed_size(1920, 1440) == (504, 378)
    assert processed_size(640, 480) == (504, 378)
    assert processed_size(520, 779) == (336, 504)
    for w, h in ((4032, 3024), (1280, 720), (333, 777)):
        wp, hp = processed_size(w, h)
        assert wp % 14 == 0 and hp % 14 == 0 and max(wp, hp) in (504, 504 + 14, 504 - 14)


@app.function
def test_median_of_the_mixture_matches_monte_carlo():
    # 400,000 seeded ratios. The sample median has a standard error near 1 / (2 f(m) sqrt(n)) with f the density
    # at the median: about 0.03 % of s here. A 0.3 % tolerance fails a correct formula with p far below 1e-12.
    for sigma, eps, k in ((0.1, 0.1, 3.0), (0.05, 0.3, 0.2), (0.2, 0.0, 1.0), (0.1, 0.2, 1.02)):
        r = ratio_sample(1.0, sigma, eps, k, 400_000, seed=5)
        assert abs(float(np.median(r)) - median_closed_form(1.0, sigma, eps, k)) < 0.003
        assert abs(float(np.mean(r)) - mean_closed_form(1.0, eps, k)) < 0.003


@app.function
def test_mad_of_a_gaussian():
    # Textbook value: the 75 % quantile of N(0, 1) is 0.6745. 400,000 seeded draws give MAD / sigma to about 0.2 %;
    # a 1 % tolerance fails a correct claim with a probability far below 1e-9.
    assert abs(mad_over_sigma() - 0.6745) < 1e-4
    r = ratio_sample(1.0, 0.1, 0.0, 1.0, 400_000, seed=6)
    est = median_ratio_scale([r], [np.ones_like(r)])
    assert abs(est["ratio_mad_rel"] / (0.1 * mad_over_sigma()) - 1.0) < 0.01


@app.function
def test_rescale_gives_every_frame_one_scale():
    # After d_k s / s_k every frame has the median ratio s: the frames agree with one world.
    run = frames_with_scale_errors(0.1858, 0.15, 24)
    s = run["est"]["scale"]
    assert np.allclose(run["after_est"]["per_frame"], s, rtol=1e-12)
    assert np.ptp(run["est"]["per_frame"]) > 0.05 * s


@app.function
def test_upright_turns_put_up_at_the_top():
    # Independent route: draw a marker in the direction (a, b) from the centre of an image, apply np.rot90 k times,
    # and check that the marker lies above the centre (image up is -y). 360 seeded directions.
    rng = np.random.default_rng(7)
    for phi in rng.uniform(0.0, 2.0 * math.pi, 360):
        a, b = math.cos(phi), math.sin(phi)
        if abs(abs(a) - abs(b)) < 0.02:
            continue
        img = np.zeros((41, 41))
        img[20 + int(round(15 * b)), 20 + int(round(15 * a))] = 1.0
        out = np.rot90(img, upright_turns((a, b, 0.0)))
        y, x = np.argwhere(out == 1.0)[0]
        assert y - 20 < 0 and abs(y - 20) >= abs(x - 20)


@app.function
def test_measured_numbers_agree():
    m = measured()
    # No floor plane below the table: the plugin sets the floor 0.75 m under the support,
    # so the reported support height equals the prior of plugins.yaml (table_height_m: 0.75).
    assert m["floor_source"] == "table_height_prior" and abs(m["support_height_m"] - 0.75) < 1e-12
    # Every registered photo got a metric camera: the segment stage ran on all of them.
    assert m["registered"] <= m["photos"] and m["segment_frames"] == m["registered"]
    assert 0.0 < m["ratio_mad_rel"] < 0.5


@app.function
def test_quiz_answers():
    assert abs(500.0 * 0.5 / 250.0 - 1.0) < 1e-12
    assert abs(float(canonical_output(2.0, 600.0)) - 1.0) < 1e-12
    kf = kitchen_focal()
    assert (kf["wp"], kf["hp"]) == (504, 336) and abs(kf["factor"] - 1.5466) < 1e-3
    assert abs(mean_closed_form(1.0, 0.1, 3.0) - 1.2) < 1e-12
    assert round(100 * (median_closed_form(1.0, 0.1, 0.1, 3.0) - 1.0), 1) == 1.4
    assert round(measured()["ratio_mad_rel"], 4) == 0.0963
    assert round(0.0963 / mad_over_sigma(), 3) == 0.143 and round(0.0963 * mad_over_sigma(), 3) == 0.065
    assert round(1.0 / 1.1, 3) == 0.909
    assert upright_turns((0.9, 0.1, 0.4)) == 1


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
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    mo.md(rf"""
    # Depth Anything 3 metric depth: canonical depth, focal scaling and the median ratio

    Photos without LiDAR give a scene without metres: structure from motion fixes the shape, not its size.
    A robot needs metres: a small tin and a large tin of the same shape need different grasps.
    The plugin `metric.mono_depth` asks a depth network for metres and checks it against the SfM points.
    On the kitchen photos it finds {_m["scale"]:.4f} m per SfM unit, with a ratio spread of {100 * _m["ratio_mad_rel"]:.1f} %.

    | Where this idea lives in the repository | File |
    |---|---|
    | `metric.mono_depth`: focal scaling, median ratio, per-frame rescale | [`real2sim2real/plugins/metric_mono.py`](../../real2sim2real/plugins/metric_mono.py) |
    | Plugin defaults: `process_res` 504, `table_height_m` 0.75 | [`real2sim2real/plugins.yaml`](../../real2sim2real/plugins.yaml) |
    | SfM points and poses of the photos | [`real2sim2real/plugins/poses_colmap.py`](../../real2sim2real/plugins/poses_colmap.py) |
    | Kitchen result | [`real2sim2real/results/public_scan_kitchen.json`](../../real2sim2real/results/public_scan_kitchen.json) |

    Sources outside the repository: the Depth Anything 3 paper (Lin et al., arXiv 2511.10647, Section 4.4 "Teaching Metric Model").
    The package `depth_anything_3` at commit 3d835ec of ByteDance-Seed/Depth-Anything-3, with its README section on metric depth.
    The weights are `depth-anything/DA3METRIC-LARGE` at revision 4010e39 (`DA3_REPO` and `DA3_REVISION` in metric_mono.py).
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
    _kf = kitchen_focal()
    mo.md(rf"""
    ## 1. Canonical depth: why the network needs the focal length

    A network sees only pixels. By T1, a box of size $S$ at depth $Z$ covers $f S / Z$ pixels.
    A wide lens close by and a long lens far away give the same picture. So pixels alone cannot give metres.
    Depth Anything 3 removes the lens from the problem. Its metric model learns a depth for a fixed camera with $f_c = 300$ px.
    The target is $Z \cdot f_c / f$, the depth at which that camera sees the same picture
    (paper, Section 4.4). The paper takes this idea from Metric3D v2. At use time you invert it: $Z = f \cdot o / 300$.
    The package does this in `apply_metric_scaling` (`utils/alignment.py`, lines 118 to 133), with $f$ the mean of $f_x$ and $f_y$.

    Which $f$? The network runs on a resized photo. The default `process_res` 504 sets the longest side to 504 px.
    Then both sides round to a multiple of 14 (`utils/io/input_processor.py`, lines 324 to 334 and 365 to 383).
    The plugin rescales the focal to that size, then applies the formula
    (`metric_depths` in [`metric_mono.py`](../../real2sim2real/plugins/metric_mono.py)).
    For a kitchen photo of {measured()["width"]} x {measured()["height"]} px this gives {_kf["wp"]} x {_kf["hp"]} px.
    The widget keeps the kitchen aspect and one focal for both axes.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    lens = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"f &= \note{ff}{\tangle{f}}\ \text{px},\quad w = \note{ww}{\tangle{w}}\ \text{px} \\[6pt]"
                r"f_p &= \tfrac{1}{2}\big(f\,w_p / w + f\,h_p / h\big) \\[6pt]"
                r"o &= 300 \cdot \note{zz}{\tangle{Z}}\ \text{m} \,/\, f_p \\[6pt]"
                r"\hat Z &= f_p \cdot o \,/\, 300"
                r"\end{aligned}"
            ),
            parameters={
                "f": {"value": 808.9, "min_value": 200.0, "max_value": 3000.0, "step": 0.1, "digits": 1,
                      "color": MODEL},
                "w": {"value": 779, "min_value": 320, "max_value": 4032, "step": 1, "digits": 0, "color": MODEL},
                "Z": {"value": 1.5, "min_value": 0.2, "max_value": 6.0, "step": 0.05, "digits": 2, "color": STATE},
            },
            notes={"ff": "focal length of the photo", "ww": "photo width, kitchen aspect",
                   "zz": "true depth of one pixel"},
            theme="light",
        )
    )
    return (lens,)


@app.cell(hide_code=True)
def _(ObservablePlot, lens, mo):
    _v = lens.values
    _w = int(_v["w"])
    _h = max(1, int(round(_w * 520 / 779)))
    _wp, _hp = processed_size(_w, _h)
    focal_p = processed_focal(_v["f"], _v["f"], _w, _h, _wp, _hp)
    out_now = float(canonical_output(_v["Z"], focal_p))
    _zs = np.linspace(0.2, 6.0, 59)
    _rows = []
    for _name, _f in [("processed focal", focal_p), ("photo focal", _v["f"])]:
        _rows += [{"Z": float(z), "est": float(metres_from_output(canonical_output(z, focal_p), _f)), "f": _name}
                  for z in _zs]
    _rows += [{"Z": float(z), "est": float(canonical_output(z, focal_p)), "f": "raw output o"} for z in _zs]
    _dots = [{"Z": _v["Z"], "est": _v["Z"] * _v["f"] / focal_p}, {"Z": _v["Z"], "est": _v["Z"]}]
    lens_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["processed focal", "photo focal", "raw output o"],
                     range: ["#246bce", "#b45b1b", "#888888"] },
            x: { label: "true depth Z (m)" },
            y: { grid: true, label: "depth from the network (m)" },
            marks: [
                Plot.line(rows, { x: "Z", y: "est", stroke: "f", strokeWidth: 2 }),
                Plot.dot(dots, { x: "Z", y: "est", fill: "#222222", r: 4 }),
            ],
        })
        """,
        variables={"rows": _rows, "dots": _dots},
        width=620,
        height=290,
    )
    lens_factor = _v["f"] / focal_p
    mo.vstack(
        [
            lens,
            lens_plot,
            mo.md(
                rf"""
                The network sees {_wp} x {_hp} px, so $f_p = {focal_p:.1f}$ px. A perfect network outputs $o = {out_now:.3f}$.
                $\hat Z$ with $f_p$ gives {_v["Z"]:.2f} m back. The photo focal gives {_v["Z"] * lens_factor:.2f} m,
                {lens_factor:.3f} times too far. Blue: processed focal. Orange: photo focal. Gray: the raw output.
                """
            ),
        ],
        gap=0.6,
    )
    return focal_p, lens_factor


@app.cell(hide_code=True)
def _(focal_p, lens_factor, mo):
    _kf = kitchen_focal()
    mo.md(rf"""
    **Analogy.** A ruler printed at 50 % still shows numbers. You must know the print scale to read real centimetres.

    **Do.** Predict first, then drag to check:

    1. Double $f$. What happens to the raw output $o$, and to $\hat Z$?
    2. Drag $w$ down to 504. When does the photo focal give the right depth?
    3. Drag $w$ to 4032. How far off is the photo focal now?

    **Observe.** Now $f_p = {focal_p:.1f}$ px, and the photo focal is off by the factor {lens_factor:.3f}.
    The kitchen photos use $f = {measured()["focal_px"]:.1f}$ px, so $f_p = {_kf["f_p"]:.1f}$ px.
    A wrong focal there would scale the whole kitchen by {_kf["factor"]:.2f}: no SfM point can catch it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_lens = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_lens])
    return (check_lens,)


@app.cell(hide_code=True)
def _(check_lens, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_lens.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    mo.md(rf"""
    ## 2. The median ratio: one scale for the SfM world

    The SfM world has the right shape but an unknown unit (T2). The network gives metres, but each pixel has an error.
    How do you combine them? Take every SfM point (notebook [21](21_colmap_sfm.py)) and project it into each frame.
    Read the network depth at that pixel and divide it by the SfM depth: $r_i = d_i / z_i$.
    If both were exact, every $r_i$ would equal the scale $s$, in metres per SfM unit.
    Real ratios scatter, and some points land on an edge or a reflection: outliers.
    The plugin takes the median (T3), $\hat s = \operatorname{{median}}_i\, r_i$, and reports the spread
    $\mathrm{{MAD}}/\hat s$ with $\mathrm{{MAD}} = \operatorname{{median}}_i \lvert r_i - \hat s\rvert$
    (`sfm_scale` in [`metric_mono.py`](../../real2sim2real/plugins/metric_mono.py)).
    It uses only points with a reprojection error under 2 px, seen by at least 3 photos (`mono_depth`).
    Kitchen: $\hat s = {_m["scale"]:.4f}$ m per SfM unit, $\mathrm{{MAD}}/\hat s = {_m["ratio_mad_rel"]:.4f}$.

    The widget draws 2,000 seeded ratios around a true scale $s$ = the kitchen value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    ratios = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\sigma &= \note{sg}{\tangle{sig}},\quad k = \note{kk}{\tangle{k}},\quad \varepsilon = \note{ep}{\tangle{eps}} \\[8pt]"
                r"r_i &= s\,(1 + \sigma\,e_i),\ e_i \sim \mathcal N(0, 1),\ \text{share } 1 - \varepsilon \\[4pt]"
                r"r_i &= k\,s,\ \text{share } \varepsilon \\[4pt]"
                r"\hat s &= \operatorname{median}_i\, r_i"
                r"\end{aligned}"
            ),
            parameters={
                "sig": {"value": 0.10, "min_value": 0.01, "max_value": 0.30, "step": 0.01, "digits": 2,
                        "color": UNCERTAINTY},
                "k": {"value": 3.0, "min_value": 0.2, "max_value": 6.0, "step": 0.1, "digits": 1, "color": DATA},
                "eps": {"value": 0.10, "min_value": 0.0, "max_value": 0.45, "step": 0.01, "digits": 2,
                        "color": WEIGHT},
            },
            notes={"sg": "spread of a good ratio", "kk": "ratio of an outlier, in s",
                   "ep": "share of outliers"},
            theme="light",
        )
    )
    return (ratios,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, ratios):
    _v = ratios.values
    _s = measured()["scale"]
    _r = ratio_sample(_s, _v["sig"], _v["eps"], _v["k"], 2000, seed=11)
    _est = median_ratio_scale([_r], [np.ones_like(_r)])
    ratio_now = {
        "median": _est["scale"], "mean": float(np.mean(_r)), "mad_rel": _est["ratio_mad_rel"],
        "median_cf": median_closed_form(_s, _v["sig"], _v["eps"], _v["k"]),
        "mean_cf": mean_closed_form(_s, _v["eps"], _v["k"]),
    }
    _hi = max(1.0 + 4 * _v["sig"], _v["k"] * 1.05, 1.3)
    _lo = min(1.0 - 4 * _v["sig"], _v["k"] * 0.95, 0.7)
    _edges = np.linspace(_lo, _hi, 81)
    _cnt, _ = np.histogram(_r / _s, bins=_edges)
    _bars = [{"x1": float(a), "x2": float(b), "n": int(c)} for a, b, c in zip(_edges[:-1], _edges[1:], _cnt)]
    _lines = [{"x": 1.0, "what": "true s"}, {"x": ratio_now["median"] / _s, "what": "median"},
              {"x": ratio_now["mean"] / _s, "what": "mean"}]
    ratio_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["true s", "median", "mean"], range: ["#222222", "#246bce", "#b45b1b"] },
            x: { label: "ratio r / s" },
            y: { grid: true, type: "sqrt", label: "points of 2,000" },
            marks: [
                Plot.rectY(bars, { x1: "x1", x2: "x2", y: "n", fill: "#147a68", fillOpacity: 0.6, inset: 0.3 }),
                Plot.ruleX(lines, { x: "x", stroke: "what", strokeWidth: 2.5 }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"bars": _bars, "lines": _lines},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            ratios,
            ratio_plot,
            mo.md(
                rf"""
                Median of the 2,000 ratios: {100 * (ratio_now["median"] / _s - 1):+.2f} % from $s$; the closed form for many points gives {100 * (ratio_now["median_cf"] / _s - 1):+.2f} %.
                Mean: {100 * (ratio_now["mean"] / _s - 1):+.2f} %; closed form {100 * (ratio_now["mean_cf"] / _s - 1):+.2f} %.
                $\mathrm{{MAD}}/\hat s = {ratio_now["mad_rel"]:.4f}$. Teal: the ratios, on a square-root axis.
                """
            ),
        ],
        gap=0.6,
    )
    return (ratio_now,)


@app.cell(hide_code=True)
def _(mo, ratio_now, ratios):
    _m = measured()
    mo.md(rf"""
    **Analogy.** Ask 20 people the time and take the middle answer. Two broken watches cannot drag the middle far.

    **Do.** Predict first, then drag to check:

    1. Set the outlier share to 0. Do the mean and the median agree?
    2. Raise the share to 0.45. How far does the median move now?
    3. Drag $k$ from 6 down to 0.2. Does the median follow the outliers to the other side?

    **Observe.** The mean sits {100 * abs(ratio_now["mean"] / ratio_now["median"] - 1):.1f} % away from the median now.
    For Gaussian ratios without outliers, $\mathrm{{MAD}} = {mad_over_sigma():.4f}\,\sigma$.
    The kitchen value {_m["ratio_mad_rel"]:.4f} would then mean $\sigma = {_m["ratio_mad_rel"] / mad_over_sigma():.3f}$.
    That spread {"exceeds" if _m["ratio_mad_rel"] / mad_over_sigma() > ratios.values["sig"] else "is within"} the spread you set.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_ratio = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_ratio])
    return (check_ratio,)


@app.cell(hide_code=True)
def _(check_ratio, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_ratio.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Every frame to one scale, every frame upright

    The network makes its own scale error in each photo.
    Two depth maps then disagree where they overlap, and the reconstruction sees two surfaces.
    So the plugin measures the median ratio $s_k$ of each frame alone, with at least 20 points (`sfm_scale`).
    Then it multiplies depth map $k$ by $\hat s / s_k$ (`mono_depth`). After that, every frame has the median ratio $\hat s$.
    The plugin also scales the camera positions by $\hat s$. Poses and depth maps then share one metric world.
    With metric ARKit poses the factor is $1 / s_k$ instead, and the pose scale stays.

    One more step comes first for a phone capture with gravity.
    ARKit stores each frame in the native orientation of the sensor (Apple, `ARCamera.imageResolution`). Such a frame can lie on its side.
    The plugin gives the network upright pictures: `upright_turns` finds the quarter turns from the world up direction.
    For an odd number of turns, `metric_depths` swaps $f_x$ and $f_y$.
    The kitchen photos have no gravity, so no turn applies there.
    After the scale, the plugin finds up and the floor from the depth points: notebook [04](04_metric_world.py).
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    frames = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"s_k &= s \cdot \exp\big(\note{tt}{\tangle{tau}} \cdot g_k\big),\quad g_k \sim \mathcal N(0, 1) \\[6pt]"
                r"k &= 1, \dots, \note{nf}{\tangle{nf}} \\[6pt]"
                r"d_k &\leftarrow d_k \cdot \hat s \,/\, s_k"
                r"\end{aligned}"
            ),
            parameters={
                "tau": {"value": 0.10, "min_value": 0.0, "max_value": 0.40, "step": 0.01, "digits": 2,
                        "color": UNCERTAINTY},
                "nf": {"value": 24, "min_value": 2, "max_value": 60, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"tt": "scale error between frames", "nf": "frames of the capture"},
            theme="light",
        )
    )
    return (frames,)


@app.cell(hide_code=True)
def _(ObservablePlot, frames, mo):
    _v = frames.values
    _s = measured()["scale"]
    _run = frames_with_scale_errors(_s, _v["tau"], int(_v["nf"]))
    _shat = _run["est"]["scale"]
    _rows = [{"k": i + 1, "r": float(f / _shat), "when": "before"} for i, f in enumerate(_run["est"]["per_frame"])]
    _rows += [{"k": i + 1, "r": float(f / _shat), "when": "after"} for i, f in enumerate(_run["after_est"]["per_frame"])]
    frame_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["before", "after"], range: ["#b45b1b", "#246bce"] },
            x: { label: "frame k" },
            y: { grid: true, label: "median ratio of frame k / s" },
            marks: [
                Plot.ruleY([1], { stroke: "#222222", strokeDasharray: "4,4" }),
                Plot.dot(rows, { x: "k", y: "r", fill: "when", r: 4 }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=620,
        height=260,
    )
    _pf = np.array(_run["est"]["per_frame"])
    frame_gap_mm = 1000.0 * float(np.ptp(_pf)) / _shat
    mo.vstack(
        [
            frames,
            frame_plot,
            mo.md(
                rf"""
                Before the rescale, the frame scales span {100 * np.ptp(_pf) / _shat:.1f} % of $\hat s$.
                Two frames that see one surface 1 m away then disagree by up to {frame_gap_mm:.0f} mm.
                After the rescale every orange dot moves onto the dashed line: the blue dots.
                """
            ),
        ],
        gap=0.6,
    )
    return (frame_gap_mm,)


@app.cell(hide_code=True)
def _(frame_gap_mm, mo):
    mo.md(rf"""
    **Analogy.** Several tape measures stretched by different amounts: calibrate each one against the same door.

    **Do.** Predict first, then drag to check:

    1. Set the scale error to 0. What does the rescale change?
    2. Raise it to 0.4. How large is the disagreement at 1 m?
    3. Use only 2 frames. Does the rescale still bring both onto one scale?

    **Observe.** Without the rescale, two frames would disagree by up to {frame_gap_mm:.0f} mm on a surface 1 m away.
    The rescale removes the frame-to-frame part. The point-to-point spread inside a frame stays.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_frames = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_frames])
    return (check_frames,)


@app.cell(hide_code=True)
def _(check_frames, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_frames.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: canonical depth from the pinhole": mo.md(r"""
            Why does a canonical camera help? A picture fixes only the pixel size $p = f S / Z$ (T1).
            Ask: at which depth $Z_c$ would a camera with $f_c = 300$ px show the same pixel size?
            From $f_c S / Z_c = f S / Z$ follows $Z_c = Z \cdot f_c / f$. That is the training target of the paper.
            Why invert with the processed $f$? The network saw the processed picture, so its $f$ is the one of that size.
            Then $Z = f_p \cdot Z_c / f_c$. The test `test_canonical_depth_matches_the_pinhole` checks this for 200 seeded cases.
            """),
            "Derivation: the median of a ratio mixture": mo.md(r"""
            Why a closed form? It shows how little the outliers move the median.
            A share $1 - \varepsilon$ of the ratios is Gaussian around $s$, a share $\varepsilon$ sits at $k s$ above it.
            The median $m$ has half of all ratios below it (T3). Below $m$ there are only inliers:
            $(1 - \varepsilon)\,\Phi\big((m/s - 1)/\sigma\big) = 1/2$, so $m = s\,\big(1 + \sigma\,\Phi^{-1}\big(\tfrac{1}{2(1-\varepsilon)}\big)\big)$.
            The mean moves to $s\,((1 - \varepsilon) + \varepsilon k)$, without a limit in $k$.
            The test `test_median_of_the_mixture_matches_monte_carlo` checks both with 400,000 seeded ratios.
            """),
            "Derivation: the quarter turns": mo.md(r"""
            Why turns at all? A stored frame can lie on its side, and the plugin gives the network upright pictures.
            World up in camera axes is $(a, b, c)$. In the picture, up is $-y$, so the up direction on screen is $(a, b)$.
            One counter-clockwise quarter turn (`np.rot90`) maps the picture direction $(a, b)$ to $(b, -a)$.
            If up points right ($a > 0$, $\lvert a\rvert > \lvert b\rvert$), one turn gives $(b, -a)$ with $-a < 0$: up. So $k = 1$.
            Up to the left needs $k = 3$, up along $+y$ needs $k = 2$.
            The test `test_upright_turns_put_up_at_the_top` turns a marked picture and checks where the mark lands.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A friend runs the plugin on 4032 x 3024 photos with $f = 3000$ px.
            Before the median step, which focal turns the network output into metres? What goes wrong with the photo focal?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(
                rf"DA3 processes {processed_size(4032, 3024)[0]} x {processed_size(4032, 3024)[1]} px, so "
                rf"$f_p = {processed_focal(3000.0, 3000.0, 4032, 3024, *processed_size(4032, 3024)):.1f}$ px. "
                rf"The photo focal would make every depth "
                rf"{3000.0 / processed_focal(3000.0, 3000.0, 4032, 3024, *processed_size(4032, 3024)):.2f} times too large. "
                r"The median ratio would then carry that factor into the scale of the whole scene."
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 1 and the first derivation.
            Then read [Focal length from motion](../robotics/22_focal_from_motion.py), section 2.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 5. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
