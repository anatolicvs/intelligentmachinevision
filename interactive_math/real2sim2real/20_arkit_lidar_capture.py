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
def light_speed():
    """Speed of light in vacuum, m/s. Exact: the SI metre is defined by it."""
    return 299_792_458.0


@app.function
def tof_depth(t_ns):
    """Direct time of flight: the light goes to the surface and back, so d = c t / 2 (metres, t in ns)."""
    return light_speed() * np.asarray(t_ns, dtype=float) * 1e-9 / 2.0


@app.function
def tof_sigma_mm(sigma_ps):
    """Depth noise in mm for a timing jitter sigma_t in ps: sigma_d = c sigma_t / 2."""
    return light_speed() * sigma_ps * 1e-12 / 2.0 * 1000.0


@app.function
def store_depth_mm(d_m):
    """Depth in metres to the 16-bit millimetre value of the capture bundle.

    Mirrors the function write of real2sim2real/core/capture.py: round to whole millimetres; 0 for a missing,
    negative or too large depth (d >= 65.535 m).
    """
    d = np.asarray(d_m, dtype=float)
    mm = np.where(np.isfinite(d) & (d > 0) & (d < 65.535), np.round(d * 1000.0), 0)
    return mm.astype(np.uint16)


@app.function
def read_depth_m(mm):
    """16-bit millimetres back to metres (real2sim2real/core/capture.py, method Capture.depth_m)."""
    return np.asarray(mm, dtype=np.float32) / 1000.0


@app.function
def simulate_readings(d_m, sigma_ps, n, seed):
    """n LiDAR readings of a surface at d_m with Gaussian timing jitter sigma_ps, stored as 16-bit mm. Seeded."""
    rng = np.random.default_rng(seed)
    t = 2.0 * d_m / light_speed() + rng.normal(0.0, sigma_ps * 1e-12, n)
    return store_depth_mm(light_speed() * t / 2.0)


@app.function
def reading_histogram(d_m, sigma_ps, n=2000, seed=5):
    """Bars of the stored values (error in mm against the true depth) and the expected Gaussian curve."""
    stored = simulate_readings(d_m, sigma_ps, n, seed).astype(np.int64)
    values, counts = np.unique(stored, return_counts=True)
    true_mm = 1000.0 * d_m
    bars = [{"x1": float(v - 0.5 - true_mm), "x2": float(v + 0.5 - true_mm), "count": int(c)}
            for v, c in zip(values, counts)]
    s = max(tof_sigma_mm(sigma_ps), 1e-9)
    xs = np.linspace(-4.0 * s - 1.5, 4.0 * s + 1.5, 241)
    curve = [{"x": float(x), "y": float(n * math.exp(-0.5 * (x / s) ** 2) / (math.sqrt(2.0 * math.pi) * s))}
             for x in xs]
    return {"bars": bars, "curve": curve, "std_mm": float(np.std(stored - true_mm))}


@app.function
def scale_intrinsics(K, sx, sy):
    """K of the same camera after a resize by sx (width) and sy (height).

    Mirrors scale_intrinsics of real2sim2real/core/frames.py: f' = s f and c' = (c + 0.5) s - 0.5.
    """
    K2 = np.array(K, dtype=float)
    K2[0, 0] *= sx
    K2[1, 1] *= sy
    K2[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K2[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K2


@app.function
def toy_camera(width, height, hfov_deg=60.0):
    """K of a toy camera with a horizontal field of view hfov_deg, square pixels, centre in the middle."""
    f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return np.array([[f, 0.0, (width - 1) / 2.0], [0.0, f, (height - 1) / 2.0], [0.0, 0.0, 1.0]])


@app.function
def wall_row(W, w, z):
    """Back-project the middle row of a w-wide depth map of a flat wall at depth z (camera of width W).

    Three choices of K: the scaled K (as in depth_points of real2sim2real/plugins/metric.py), the scaled focal with
    the centre c s (half-pixel rule left out), and the K of the colour image. Returns u and X for each choice.
    """
    H = round(W * 3 / 4)
    K = toy_camera(W, H)
    s = w / W
    u = np.arange(w, dtype=float)
    K_right = scale_intrinsics(K, s, s)
    f_right, c_right = K_right[0, 0], K_right[0, 2]
    return {
        "u": u,
        "s": s,
        "f_image": K[0, 0],
        "c_image": K[0, 2],
        "f_depth": f_right,
        "c_depth": c_right,
        "right": (u - c_right) * z / f_right,
        "no_half": (u - K[0, 2] * s) * z / f_right,
        "image_K": (u - K[0, 2]) * z / K[0, 0],
    }


@app.function
def tilt_rms_deg(sigma_a, n, g=9.81):
    """RMS angle (deg) between the true up direction and the mean of n accelerometer readings at rest.

    Each reading is g up plus isotropic noise of std sigma_a per axis. The mean has noise sigma_a / sqrt(n) per axis;
    two axes lie across the up direction, so the RMS angle is sqrt(2) sigma_a / (g sqrt(n)) for small noise.
    """
    return math.degrees(math.sqrt(2.0) * sigma_a / (g * math.sqrt(n)))


@app.function
def simulate_tilt(sigma_a, n, trials, seed, g=9.81):
    """Tilt errors (two components, deg) of `trials` up estimates, each the mean of n noisy readings. Seeded."""
    rng = np.random.default_rng(seed)
    f = np.array([0.0, 0.0, g]) + rng.normal(0.0, sigma_a, (trials, n, 3))
    up = f.mean(axis=1)
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    return np.degrees(np.arctan2(up[:, 0], up[:, 2])), np.degrees(np.arctan2(up[:, 1], up[:, 2]))


@app.function
def accelerometer_at_rest(tilt_deg, heading_deg, g=9.81):
    """Reading of an accelerometer at rest, in its own axes, for a phone tilted about x and turned about up.

    The reading is -gravity = (0, 0, g) in the world. A turn about the vertical (heading) leaves it unchanged.
    """
    a, h = math.radians(tilt_deg), math.radians(heading_deg)
    turn = np.array([[math.cos(h), -math.sin(h), 0.0], [math.sin(h), math.cos(h), 0.0], [0.0, 0.0, 1.0]])
    tilt = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]])
    world_from_phone = turn @ tilt
    return world_from_phone.T @ np.array([0.0, 0.0, g])


@app.function
def teach_back_point():
    """Numbers of the teach-back question: 1920 x 1440 photo, f = 1500 px, depth map 256 x 192, u = 200, z = 2 m."""
    K = np.array([[1500.0, 0.0, 959.5], [0.0, 1500.0, 719.5], [0.0, 0.0, 1.0]])
    Kd = scale_intrinsics(K, 256 / 1920, 192 / 1440)
    X = (200.0 - Kd[0, 2]) * 2.0 / Kd[0, 0]
    return {"s": 256 / 1920, "f": float(Kd[0, 0]), "c": float(Kd[0, 2]), "X": float(X)}


@app.function
def measured():
    """Measured numbers of the benchmark used in this notebook. Each value names its results file and key."""
    return {
        "frames": 48,  # results/recon_synthetic.json frames
        "image": (640, 480),  # results/recon_synthetic.json image
        "steps": 7000,  # results/recon_synthetic.json steps
        "depth_weight": 0.1,  # results/recon_synthetic.json by_depth_weight key "0.1"
        "absrel_no_depth": 0.03043994967204829,  # by_depth_weight["0"].depth_absrel_mean.mean
        "absrel_no_depth_ci": 0.0004442771646888488,  # by_depth_weight["0"].depth_absrel_mean.ci95_half
        "absrel_no_depth_values": [0.030700714016954105, 0.029793078390260536,
                                   0.030466295778751373, 0.030799710502227146],  # ...["0"].depth_absrel_mean.values
        "absrel_depth": 0.01680680767943462,  # by_depth_weight["0.1"].depth_absrel_mean.mean
        "absrel_depth_ci": 0.0004784148268864511,  # by_depth_weight["0.1"].depth_absrel_mean.ci95_half
        "absrel_depth_values": [0.016610548210640747, 0.01663013470048706,
                                0.017529782994339865, 0.0164567648122708],  # ...["0.1"].depth_absrel_mean.values
        "psnr_no_depth": 35.45066365960815,  # by_depth_weight["0"].psnr_mean.mean
        "psnr_depth": 35.14744462365276,  # by_depth_weight["0.1"].psnr_mean.mean
    }


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    m = measured()
    return [
        ("How does a direct time-of-flight LiDAR get a distance?",
         f"It times light to the surface and back: d = c t / 2. One nanosecond of round trip is "
         f"{100 * tof_depth(1.0):.1f} cm."),
        ("How does the capture bundle store a depth map?",
         "As a 16-bit PNG of whole millimetres. The value 0 means no measurement, so the largest depth is 65.535 m."),
        ("Why does a depth map need its own K?",
         "Its pixels are larger than the photo pixels. Scale f by s = w / W and map c to (c + 0.5) s - 0.5."),
        ("Which way is +Y in an ARKit world with gravity alignment?",
         "Up: the vector (0, -1, 0) points along gravity. The z axis follows the camera heading at the start."),
        ("How does averaging N accelerometer samples at rest change the up error?",
         "It falls as 1 / sqrt(N): the RMS angle is sqrt(2) sigma / (g sqrt(N))."),
        ("What does dense depth buy the synthetic reconstruction?",
         f"Depth AbsRel {m['absrel_no_depth']:.4f} without the depth term and {m['absrel_depth']:.4f} with weight "
         f"{m['depth_weight']} (results/recon_synthetic.json)."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Light speed is exact",
         "In vacuum, light travels 299,792,458 m in one second: the SI metre is defined by this number."),
        ("T2", "16 bits hold 0 to 65535",
         "A 16-bit unsigned integer holds exactly the whole numbers from 0 to 65,535."),
        ("T3", "Pinhole projection",
         "A pinhole camera maps the camera point (X, Y, Z) with Z > 0 to the pixel u = fx X / Z + cx."),
        ("T4", "At rest it reads up",
         "An accelerometer reads its acceleration minus gravity. At rest that is a vector of length g that points up."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("D", "Depth from round trip time", ["T1"]),
        ("S", "Stored as whole millimetres", ["D", "T2"]),
        ("K", "Depth map needs its own K", ["T3"]),
        ("G", "Gravity fixes the up axis", ["T4"]),
        ("W", "Metric points in upright world", ["S", "K", "G"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    return [
        ("footing", "A camera has fx = 500 px and cx = 320 px. A point lies at X = 0.2 m, Z = 2 m. Which column?",
         "u = 370", ["u = 320", "u = 420", "u = 345"],
         "u = fx X / Z + cx = 500 x 0.1 + 320 = 370. The answer 420 forgets to divide by Z. "
         "If this was new, read [Cameras and frames](02_cameras_frames.py), section 1."),
        ("footing", "You halve the width and the height of a photo. What happens to the focal length in pixels?",
         "It halves", ["It stays the same", "It doubles"],
         "The focal length counts pixels, and each new pixel is twice as wide. The lens did not change, "
         "but the unit did. If this was new, read [Cameras and frames](02_cameras_frames.py), section 1."),
        ("footing", "A phone lies still on a table. Which way does its accelerometer reading point?",
         "Up, away from the table", ["Down, toward the table", "Nowhere: it reads zero"],
         "The table pushes the phone up with a force that balances its weight. The sensor reads that push per mass. "
         "If this was new, read [IMU tilt](../ballbot/05_imu_tilt.py), section 1."),
        (1, "A LiDAR pulse comes back after 20 ns. How far away is the surface?",
         "3.0 m", ["6.0 m", "1.5 m", "0.3 m"],
         "d = c t / 2 = 299,792,458 x 20e-9 / 2 = 3.0 m. The answer 6.0 m counts the way back as well."),
        (1, "A surface lies 70 m away. Which value does the 16-bit depth PNG hold?",
         "0, the value for no measurement", ["65,535, the largest value", "4,464, the value after overflow"],
         "The writer keeps only depths below 65.535 m and writes 0 for all others (core/capture.py, function write). "
         "So a far surface becomes a hole, not a wrong number."),
        (2, "A depth map is 256 px wide, the photo 1920 px. You use the photo K on the depth map. The wall?",
         "Shrinks to 13 % of its width", ["Keeps its width and place", "Grows 7.5 times wider"],
         "With the photo K each depth pixel counts as one photo pixel. So the wall spans s = 256 / 1920 = 0.13 "
         "of its true width, and it also moves sideways."),
        (2, "A 4 px wide image is halved to 2 px. Where does the centre column c = 1.5 go?",
         "0.5", ["0.75", "1.0"],
         "c' = (1.5 + 0.5) x 0.5 - 0.5 = 0.5, the middle of pixels 0 and 1. The answer 0.75 is c s: "
         "it forgets that pixel 0 is centred at 0, not at its left edge."),
        (3, "You average 4 times as many samples at rest. What happens to the up error?",
         "It halves", ["It falls to a quarter", "It stays the same"],
         "The noise of a mean falls as 1 / sqrt(N), and sqrt(4) = 2. A quarter would need 16 times the samples."),
        (3, "Gravity fixes the y axis of the ARKit world. What fixes the z axis?",
         "The camera heading at the start", ["Magnetic north", "The direction of gravity", "The first depth map"],
         "Gravity says nothing about heading: a turn about the vertical leaves the reading unchanged. ARKit takes "
         "z from the camera direction at the start of the session (Apple, ARKit, WorldAlignment.gravity)."),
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
def test_millimetre_storage_error_is_at_most_half_a_millimetre():
    # 650,001 depths from 0.1 mm to 65 m: the round trip through the PNG value loses at most 0.5 mm.
    # The reader returns float32 (core/capture.py, Capture.depth_m): its step at 65 m adds less than 1e-5 m.
    d = np.linspace(1e-4, 65.0, 650_001)
    back = read_depth_m(store_depth_mm(d)).astype(float)
    assert float(np.max(np.abs(back - d))) <= 0.0005 + 1e-5
    # The largest stored value is 65,535 (T2); 65.535 m and beyond become 0, as do NaN and negative depths.
    assert int(store_depth_mm(65.5349)) == 65535
    assert int(store_depth_mm(65.535)) == 0 and int(store_depth_mm(np.nan)) == 0 and int(store_depth_mm(-1.0)) == 0


@app.function
def test_round_trip_time_matches_a_stepped_pulse():
    # Independent route: move a pulse in steps of 1 ps to a wall and back, count the steps.
    # Each turn of direction overshoots by less than one step, so the error stays below 2 c (1 ps).
    for d in (0.3, 1.5, 4.9):
        step, x, steps, back = 1e-12, 0.0, 0, False
        while True:
            x += (-1.0 if back else 1.0) * light_speed() * step
            steps += 1
            if not back and x >= d:
                back = True
            if back and x <= 0.0:
                break
        assert abs(float(tof_depth(steps * step * 1e9)) - d) < 2.0 * light_speed() * step


@app.function
def test_depth_noise_matches_monte_carlo():
    # 200,000 seeded readings with 40 ps jitter: sigma_d = 6 mm, far above the 1 mm step. The sample std has a
    # relative standard error of about sqrt(1 / (2 * 200,000)) = 0.16 %; rounding adds 1/12 mm^2 to the variance.
    # A 2 % tolerance fails a correct formula with a probability far below 1e-12.
    stored = simulate_readings(2.0, 40.0, 200_000, seed=1).astype(float)
    expected = math.sqrt(tof_sigma_mm(40.0) ** 2 + 1.0 / 12.0)
    assert abs(float(np.std(stored - 2000.0)) / expected - 1.0) < 0.02


@app.function
def test_scaled_K_sees_the_same_ray():
    # Project seeded 3D points with the photo K, then with the scaled K. Pixel centres follow u' = (u + 0.5) s - 0.5,
    # the map of pixel edges x' = s x with x = u + 0.5. Back-projection with the scaled K returns the point.
    rng = np.random.default_rng(2)
    K = toy_camera(1920, 1440)
    s = 256 / 1920
    Kd = scale_intrinsics(K, s, s)
    P = rng.uniform([-1.0, -0.8, 0.5], [1.0, 0.8, 4.0], (500, 3))
    uv = (P @ K.T)[:, :2] / P[:, 2:]
    uvd = (P @ Kd.T)[:, :2] / P[:, 2:]
    assert np.allclose(uvd, (uv + 0.5) * s - 0.5, atol=1e-9)
    X = (uvd[:, 0] - Kd[0, 2]) * P[:, 2] / Kd[0, 0]
    assert np.allclose(X, P[:, 0], atol=1e-9)


@app.function
def test_image_centre_stays_the_centre():
    # The centre of a W-pixel row is (W - 1) / 2. After a resize to w pixels it must be (w - 1) / 2.
    for W, w in ((1920, 256), (4032, 640), (640, 1280)):
        K = np.array([[1000.0, 0.0, (W - 1) / 2], [0.0, 1000.0, (W - 1) / 2], [0.0, 0.0, 1.0]])
        assert abs(scale_intrinsics(K, w / W, w / W)[0, 2] - (w - 1) / 2) < 1e-12


@app.function
def test_tilt_error_matches_monte_carlo():
    # 20,000 seeded up estimates from 25 readings each. The RMS of 20,000 angles has a relative error near
    # 1/sqrt(2 * 20,000) = 0.5 %; a 5 % tolerance fails a correct formula with a probability far below 1e-12.
    ex, ey = simulate_tilt(0.2, 25, 20_000, seed=4)
    rms = float(np.sqrt(np.mean(ex**2 + ey**2)))
    assert abs(rms / tilt_rms_deg(0.2, 25) - 1.0) < 0.05


@app.function
def test_heading_leaves_the_reading_unchanged():
    # Gravity fixes up but not heading: a turn about the vertical gives the same reading (T4).
    for tilt in (0.0, 20.0, 75.0):
        ref = accelerometer_at_rest(tilt, 0.0)
        for heading in (30.0, 145.0, -90.0):
            assert np.allclose(accelerometer_at_rest(tilt, heading), ref, atol=1e-12)
        assert abs(float(np.linalg.norm(ref)) - 9.81) < 1e-12


@app.function
def test_measured_numbers_agree():
    # The mean and the 95 % half-width of results/recon_synthetic.json follow from the four per-seed values
    # by the rule of ci95 in experiments/recon_sweep.py: half = 1.96 s / sqrt(n).
    m = measured()
    for key in ("absrel_no_depth", "absrel_depth"):
        v = np.array(m[f"{key}_values"])
        assert abs(float(v.mean()) - m[key]) < 1e-12
        assert abs(1.96 * float(v.std(ddof=1)) / math.sqrt(len(v)) - m[f"{key}_ci"]) < 1e-12
    # The depth term lowers AbsRel by far more than both half-widths together.
    assert m["absrel_no_depth"] - m["absrel_depth"] > 10 * (m["absrel_no_depth_ci"] + m["absrel_depth_ci"])


@app.function
def test_quiz_answers():
    # The numbers of quiz_cards() and of the teach-back question.
    assert abs(500.0 * 0.2 / 2.0 + 320.0 - 370.0) < 1e-12
    assert abs(scale_intrinsics(np.diag([1000.0, 1000.0, 1.0]), 0.5, 0.5)[0, 0] - 500.0) < 1e-12
    up = accelerometer_at_rest(0.0, 0.0)
    assert up[2] > 0
    assert abs(float(tof_depth(20.0)) - 3.0) < 0.01
    assert int(store_depth_mm(70.0)) == 0
    row = wall_row(1920, 256, 1.5)
    width_ratio = float(np.ptp(row["image_K"]) / np.ptp(row["right"]))
    assert abs(width_ratio - 256 / 1920) < 1e-9 and round(100 * width_ratio) == 13
    K4 = np.array([[2.0, 0.0, 1.5], [0.0, 2.0, 1.5], [0.0, 0.0, 1.0]])
    assert abs(scale_intrinsics(K4, 0.5, 0.5)[0, 2] - 0.5) < 1e-12
    assert abs(tilt_rms_deg(0.1, 400) / tilt_rms_deg(0.1, 100) - 0.5) < 1e-12
    tb = teach_back_point()
    assert abs(tb["f"] - 200.0) < 1e-9 and abs(tb["c"] - 127.5) < 1e-9 and abs(tb["X"] - 0.725) < 1e-9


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
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, mo


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    mo.md(rf"""
    # ARKit poses and LiDAR depth: what a phone capture delivers

    Photos alone give a scene without metres and without a down direction.
    A phone with a LiDAR scanner adds three things: depth in metres, camera poses in metres, and gravity.
    This notebook opens each one. How does the phone measure it, how does the bundle store it, how does the chain read it?
    Depth also pays off later. In the synthetic benchmark, a dense depth term cuts the depth error of the reconstruction.
    AbsRel falls from {_m["absrel_no_depth"]:.4f} to {_m["absrel_depth"]:.4f}, four seeds each.
    Notebook [05](05_recon_depth_loss.py) explains that loss.

    | Where this idea lives in the repository | File |
    |---|---|
    | Capture bundle: layout, reader, writer, 16-bit depth | [`real2sim2real/core/capture.py`](../../real2sim2real/core/capture.py) |
    | Capture plugins: synthetic, bundle, Polycam, photos | [`real2sim2real/plugins/capture.py`](../../real2sim2real/plugins/capture.py) |
    | Axis conventions, `scale_intrinsics` | [`real2sim2real/core/frames.py`](../../real2sim2real/core/frames.py) |
    | Depth maps to world points, gravity and floor | [`real2sim2real/plugins/metric.py`](../../real2sim2real/plugins/metric.py) |
    | Plugin list with defaults | [`real2sim2real/plugins.yaml`](../../real2sim2real/plugins.yaml) |
    | Dense depth result | [`real2sim2real/results/recon_synthetic.json`](../../real2sim2real/results/recon_synthetic.json) |

    Notation: $c$ is the speed of light, $t$ the round-trip time, $K$ the intrinsics matrix and $s$ a resize factor.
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
    mo.md(rf"""
    ## 1. Depth from a round trip of light, stored in millimetres

    Structure from motion recovers a scene only up to one unknown scale (notebook [03](03_poses_sfm.py)).
    A LiDAR scanner measures metres directly. It sends a light pulse and times its return.
    The light covers the distance twice, and its speed is exact (T1). So the distance is half the path:
    $d = c\,t/2$. One nanosecond of round trip is {100 * tof_depth(1.0):.1f} cm.
    Apple gives the 2020 iPad Pro LiDAR a range of up to 5 m (Apple Newsroom, March 2020).
    The synthetic capture drops depths beyond 5 m for that reason
    ([`plugins/capture.py`](../../real2sim2real/plugins/capture.py), function `synthetic`).

    How does the capture store the result? The capture bundle writes each depth map as a 16-bit PNG of whole millimetres
    ([`core/capture.py`](../../real2sim2real/core/capture.py), function `write`).
    The value 0 means no measurement. By T2 the largest depth is then 65,535 mm, and the step is 1 mm.
    The reader divides by 1000 (method `Capture.depth_m`). The Polycam import reads the same format (function `polycam` of the plugin).
    """)
    return


@app.cell(hide_code=True)
def _(DATA, TangleLatex, UNCERTAINTY, mo):
    pulse = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"d &= \frac{c \cdot \note{tt}{\tangle{t}}\ \text{ns}}{2} \\[14pt]"
                r"\sigma_d &= \frac{c \cdot \note{ss}{\tangle{st}}\ \text{ps}}{2}"
                r"\end{aligned}"
            ),
            parameters={
                "t": {"value": 10.0, "min_value": 0.5, "max_value": 40.0, "step": 0.1, "digits": 1, "color": DATA},
                "st": {"value": 20.0, "min_value": 1.0, "max_value": 200.0, "step": 1.0, "digits": 0,
                       "color": UNCERTAINTY},
            },
            notes={"tt": "round-trip time of the pulse", "ss": "timing jitter of one reading"},
            theme="light",
        )
    )
    return (pulse,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, pulse):
    _v = pulse.values
    depth_now = float(tof_depth(_v["t"]))
    sigma_now = tof_sigma_mm(_v["st"])
    _hist = reading_histogram(depth_now, _v["st"])
    reading_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "stored value minus true depth (mm)" },
            y: { grid: true, label: "readings of 2,000" },
            marks: [
                Plot.rectY(bars, { x1: "x1", x2: "x2", y: "count", fill: "#147a68", fillOpacity: 0.7, inset: 0.5 }),
                Plot.line(curve, { x: "x", y: "y", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.ruleX([0], { stroke: "#222222", strokeDasharray: "4,4" }),
                Plot.ruleY([0]),
            ],
        })
        """,
        variables={"bars": _hist["bars"], "curve": _hist["curve"]},
        width=620,
        height=280,
    )
    mo.vstack(
        [
            pulse,
            reading_plot,
            mo.md(
                rf"""
                Now $d = {depth_now:.4f}$ m, stored as {int(store_depth_mm(depth_now))} mm.
                The jitter gives $\sigma_d = {sigma_now:.2f}$ mm; 2,000 seeded readings spread by {_hist["std_mm"]:.2f} mm.
                Teal bars: stored readings, one bar per millimetre. Orange: the Gaussian with $\sigma_d$. Dashed: the true depth.
                """
            ),
        ],
        gap=0.6,
    )
    return depth_now, sigma_now


@app.cell(hide_code=True)
def _(depth_now, mo, sigma_now):
    mo.md(rf"""
    **Analogy.** You shout at a cliff and count the seconds to the echo. The sound goes there and back, so you halve the time.

    **Do.** Predict first, then drag to check:

    1. Double $t$. What happens to $d$?
    2. Drag the jitter down to 1 ps. How many bars remain, and why?
    3. Drag the jitter up to 200 ps. Does the millimetre step still matter?

    **Observe.** A 1 mm step of depth needs {2 * 1e-3 / light_speed() * 1e12:.2f} ps of round-trip time.
    At the current jitter the noise is {sigma_now:.2f} mm, against a storage step of 1 mm.
    When the noise is far below 1 mm, rounding sets the error: at most 0.5 mm. The depth now is {depth_now:.3f} m.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_pulse = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_pulse])
    return (check_pulse,)


@app.cell(hide_code=True)
def _(check_pulse, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_pulse.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. A depth map has its own size, so it needs its own K

    The bundle allows depth maps of any size ([`core/capture.py`](../../real2sim2real/core/capture.py), the text at the top).
    The phone LiDAR gives 256 x 192 values, while the photo has far more pixels.
    To turn a depth pixel into a 3D point, invert the pinhole (T3): $X = (u - c_x)\,z / f_x$.
    Which $f_x$ and $c_x$? The ones of the depth map, not of the photo.
    A resize by $s$ scales the focal length: $f' = s\,f$.
    The centre needs care. OpenCV puts pixel 0 at its centre, so the left image edge sits at $-0.5$.
    A resize scales distances from that edge: $c' + 0.5 = s\,(c + 0.5)$.
    `scale_intrinsics` does exactly this ([`core/frames.py`](../../real2sim2real/core/frames.py)).
    `depth_points` calls it with $s$ = depth width / photo width ([`plugins/metric.py`](../../real2sim2real/plugins/metric.py)).

    The plot back-projects one row of a flat wall with three choices of K. The camera is a toy with a 60 degree view.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    resize = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"w &= \note{ww}{\tangle{w}}\ \text{px},\quad W = \note{WW}{\tangle{W}}\ \text{px},\quad "
                r"z = \note{zz}{\tangle{z}}\ \text{m} \\[8pt]"
                r"s &= w / W,\quad f' = s\,f \\[4pt]"
                r"c' &= (c + 0.5)\,s - 0.5 \\[4pt]"
                r"X &= (u - c')\,z \,/\, f'"
                r"\end{aligned}"
            ),
            parameters={
                "w": {"value": 256, "min_value": 64, "max_value": 1024, "step": 16, "digits": 0, "color": MODEL},
                "W": {"value": 1920, "min_value": 640, "max_value": 4032, "step": 32, "digits": 0, "color": MODEL},
                "z": {"value": 1.5, "min_value": 0.3, "max_value": 5.0, "step": 0.1, "digits": 1, "color": DATA},
            },
            notes={"ww": "depth map width (px)", "WW": "photo width (px)", "zz": "depth that the LiDAR reads"},
            theme="light",
        )
    )
    return (resize,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, resize):
    _v = resize.values
    wall = wall_row(int(_v["W"]), int(_v["w"]), _v["z"])
    _stride = max(1, len(wall["u"]) // 128)
    _rows = []
    for _name, _key in [("scaled K", "right"), ("centre c s", "no_half"), ("photo K", "image_K")]:
        _rows += [{"u": float(_u), "X": float(_x), "K": _name}
                  for _u, _x in zip(wall["u"][::_stride], wall[_key][::_stride])]
    wall_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            color: { legend: true, domain: ["scaled K", "centre c s", "photo K"],
                     range: ["#246bce", "#a23b78", "#b45b1b"] },
            x: { label: "column u of the depth map" },
            y: { grid: true, label: "back-projected X (m)" },
            marks: [
                Plot.ruleY([0]),
                Plot.line(rows, { x: "u", y: "X", stroke: "K", strokeWidth: 2 }),
            ],
        })
        """,
        variables={"rows": _rows},
        width=620,
        height=280,
    )
    shift_mm = 1000.0 * float(np.max(np.abs(wall["no_half"] - wall["right"])))
    mo.vstack(
        [
            resize,
            wall_plot,
            mo.md(
                rf"""
                $s = {wall["s"]:.4f}$, $f' = {wall["f_depth"]:.1f}$ px, $c' = {wall["c_depth"]:.2f}$ px.
                The wall spans {np.ptp(wall["right"]):.3f} m with the scaled K and {np.ptp(wall["image_K"]):.3f} m with the photo K.
                The centre $c\,s$ shifts every point by {shift_mm:.2f} mm.
                Blue: scaled K. Magenta: centre without the half-pixel rule; it lies on blue at this scale. Orange: the K of the photo.
                """
            ),
        ],
        gap=0.6,
    )
    return shift_mm, wall


@app.cell(hide_code=True)
def _(mo, shift_mm, wall):
    mo.md(rf"""
    **Analogy.** A city map at a smaller scale needs a new scale bar. The streets did not move, only the paper.

    **Do.** Predict first, then drag to check:

    1. Make $w$ equal to $W$. Which lines meet?
    2. Halve $w$. How wide is the wall with the photo K now?
    3. Drag $z$ from 0.3 to 5 m. How does the shift of the magenta line change?

    **Observe.** With the photo K the wall shrinks to {100 * wall["s"]:.1f} % of its width, the factor $s$.
    The half-pixel rule is small but systematic: {shift_mm:.2f} mm at this depth, the same sign for every point.
    It grows with $z$ and with the step from photo to depth map.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_resize = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_resize])
    return (check_resize,)


@app.cell(hide_code=True)
def _(check_resize, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_resize.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Gravity gives the world its up axis

    Poses from photos have no down direction: a turned world gives the same pixels.
    ARKit can fix one axis from gravity. With gravity alignment, the y axis is parallel to gravity, and $(0, -1, 0)$
    points down (Apple, ARKit documentation, `ARConfiguration.WorldAlignment.gravity`).
    Gravity says nothing about heading. So ARKit takes $z$ from the camera direction at the start and $x$ from the right-hand rule.
    Why does the phone know up? At rest the accelerometer reads a vector of length $g$ that points up (T4).
    Its direction is the up axis in phone axes. Noise tilts it; the mean of $N$ readings tilts it less.

    The capture bundle stores the poses beside the photos ([`core/capture.py`](../../real2sim2real/core/capture.py), the text at the top):

    | File | Content |
    |:---|:---|
    | `images/Image_000001.jpg`, ... | the photos, numbered from 1 without gaps, all of one size |
    | `cameras/per_frame_intrinsics.json` | frame count, width, height, and $f_x, f_y, c_x, c_y$ of each frame |
    | `cameras/camera_trajectory.json` | optional: one 4 x 4 `camera_from_world` per frame, OpenCV camera axes, metres |
    | `depth/Depth_000001.png`, ... | optional: 16-bit millimetres, 0 for no measurement, any size |

    `capture.polycam` imports a Polycam raw-data export. Each keyframe JSON holds $f_x, f_y, c_x, c_y$ and `t_00` to `t_23`.
    These twelve numbers are the ARKit `world_from_camera` with OpenGL camera axes
    ([`plugins/capture.py`](../../real2sim2real/plugins/capture.py), the docstring of `polycam`).
    The plugin turns the camera axes to OpenCV and inverts the pose (same function).

    The chain keeps this world. `poses.arkit` takes the trajectory as metric and +Y up
    ([`plugins/poses.py`](../../real2sim2real/plugins/poses.py), function `arkit`).
    `metric.gravity_floor` turns +Y into +Z ([`plugins/metric.py`](../../real2sim2real/plugins/metric.py), function `gravity_floor`).
    Notebook [02](02_cameras_frames.py) explains the axis conventions and the OpenGL camera of ARKit.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, mo):
    gravity = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\sigma_a &= \note{sa}{\tangle{sa}}\ \text{m/s}^2,\quad N = \note{nn}{\tangle{N}} \\[8pt]"
                r"\hat{\mathbf u} &= \bar{\mathbf f} \,/\, \lVert \bar{\mathbf f} \rVert,\quad"
                r"\bar{\mathbf f} = \tfrac{1}{N} \textstyle\sum_i \mathbf f_i \\[6pt]"
                r"\theta_{\mathrm{rms}} &= \frac{\sqrt{2}\,\sigma_a}{g\,\sqrt{N}}"
                r"\end{aligned}"
            ),
            parameters={
                "sa": {"value": 0.05, "min_value": 0.005, "max_value": 0.5, "step": 0.005, "digits": 3,
                       "color": UNCERTAINTY},
                "N": {"value": 10, "min_value": 1, "max_value": 1000, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={"sa": "noise of one reading", "nn": "readings averaged at rest"},
            theme="light",
        )
    )
    return (gravity,)


@app.cell(hide_code=True)
def _(ObservablePlot, gravity, mo):
    _sa, _n = gravity.values["sa"], int(gravity.values["N"])
    rms_now = tilt_rms_deg(_sa, _n)
    _ex, _ey = simulate_tilt(_sa, _n, 300, seed=9)
    _ring = [{"x": rms_now * math.cos(a), "y": rms_now * math.sin(a)} for a in np.linspace(0.0, 2.0 * math.pi, 121)]
    _lim = max(4.0 * rms_now, float(np.max(np.abs(np.r_[_ex, _ey]))) * 1.1)
    tilt_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            aspectRatio: 1,
            x: { domain: [-lim, lim], grid: true, label: "tilt error about x (deg)" },
            y: { domain: [-lim, lim], grid: true, label: "tilt error about y (deg)" },
            marks: [
                Plot.dot(pts, { x: "x", y: "y", fill: "#b45b1b", r: 2, fillOpacity: 0.6 }),
                Plot.line(ring, { x: "x", y: "y", stroke: "#222222", strokeWidth: 1.5, strokeDasharray: "4,4" }),
                Plot.dot([{x: 0, y: 0}], { x: "x", y: "y", fill: "#246bce", r: 4 }),
            ],
        })
        """,
        variables={"pts": [{"x": float(a), "y": float(b)} for a, b in zip(_ex, _ey)], "ring": _ring, "lim": _lim},
        width=340,
        height=340,
    )
    _sim = float(np.sqrt(np.mean(_ex**2 + _ey**2)))
    mo.vstack(
        [
            gravity,
            tilt_plot,
            mo.md(
                rf"""
                Each dot is one up estimate from {_n} readings, 300 seeded runs. Blue: the true up.
                The dashed ring has the radius $\theta_{{\mathrm{{rms}}}} = {rms_now:.4f}^\circ$; the 300 runs give {_sim:.4f}°.
                A turn of the phone about the vertical leaves every reading unchanged. So no number of readings tells the heading.
                """
            ),
        ],
        gap=0.6,
    )
    return (rms_now,)


@app.cell(hide_code=True)
def _(gravity, mo, rms_now):
    mo.md(rf"""
    **Analogy.** A plumb line shows down, but it cannot show north. You need a second clue for that.

    **Do.** Predict first, then drag to check:

    1. Multiply $N$ by 4. What happens to the ring?
    2. Double the noise per reading. How many more readings keep the ring the same?
    3. Set $N = 1$ and the largest noise. Is the up axis still good to a degree?

    **Observe.** Now $N = {int(gravity.values["N"])}$ readings give an up error of {rms_now:.4f}° RMS.
    Four times as many readings give {tilt_rms_deg(gravity.values["sa"], 4 * int(gravity.values["N"])):.4f}°, half of it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_gravity = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_gravity])
    return (check_gravity,)


@app.cell(hide_code=True)
def _(check_gravity, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_gravity.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the half-pixel rule for a resize": mo.md(r"""
            Why a rule at all? A resize scales lengths, and a length needs a fixed start.
            OpenCV puts the centre of pixel 0 at $u = 0$, so the left edge of the image is at $u = -0.5$.
            Measure from that edge: $x = u + 0.5$. A resize by $s$ maps $x$ to $s\,x$.
            So $u' + 0.5 = s\,(u + 0.5)$, and for the centre: $c' = (c + 0.5)\,s - 0.5$.
            Why does the focal length scale by $s$? It converts an angle into pixels, and each pixel grew by $1/s$.
            The test `test_scaled_K_sees_the_same_ray` projects seeded points with both K and checks the rule.
            `test_image_centre_stays_the_centre` checks that the middle of a row stays the middle.
            """),
            "Derivation: the noise of an averaged up direction": mo.md(r"""
            Why average? One reading carries noise of std $\sigma_a$ on each axis.
            The mean of $N$ independent readings has std $\sigma_a / \sqrt{N}$ on each axis.
            Why only two axes? Noise along the up axis changes the length, not the direction.
            A small sideways error $e$ tilts the vector by the angle $e/g$.
            Two sideways axes add their variances: $\theta_{\mathrm{rms}}^2 = 2\,\sigma_a^2 / (g^2 N)$.
            The test `test_tilt_error_matches_monte_carlo` checks this with 20,000 seeded estimates.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _tb = teach_back_point()
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A photo is 1920 x 1440 px with $f = 1500$ px and $c_x = 959.5$ px.
            Its depth map is 256 x 192. Depth pixel $u = 200$ reads 2 m. Where is the point: what is $X$?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(
                rf"$s = {_tb['s']:.4f}$, so $f' = {_tb['f']:.1f}$ px and $c' = (959.5 + 0.5)\,s - 0.5 = {_tb['c']:.2f}$ px. "
                rf"Then $X = (200 - {_tb['c']:.2f}) \cdot 2 / {_tb['f']:.1f} = {_tb['X']:.3f}$ m."
            )}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation of the half-pixel rule.
            Then read notebook [02](02_cameras_frames.py), section 1.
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
