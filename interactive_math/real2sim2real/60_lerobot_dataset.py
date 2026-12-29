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
def code_constants():
    """Constants of the data step, each with its source.

    hz: to_lerobot.py:25 (--fps 10) and CONTROL_HZ, robots/tidybot.py:43. image: IMAGE_SIZE, robots/tidybot.py:44.
    dims: 11 numbers of state and action (plugins/robot_tidybot.py:9-10). delta_dims: R2SDataConfig.delta_dims,
    policy/openpi_r2s.py:77. horizon: lora_config action_horizon, policy/openpi_r2s.py:97.
    g1_mask: policy/openpi_r2s.py:121. eps: openpi transforms.py:145 (pinned commit 215abfb). bins: openpi
    tokenizer.py:26 (linspace(-1, 1, 256 + 1)).
    """
    return {"hz": 10.0, "image": 224, "dims": 11, "delta_dims": 10, "horizon": 10, "g1_mask": (-3, 14, -14),
            "eps": 1e-6, "bins": 256, "float_bytes": 4}


@app.function
def measured():
    """Measured numbers of the tabletop data run.

    recorded, kept, frames, ticks_mean: Slurm job 26304797 log (expert summary line: episodes, ticks_mean;
    to_lerobot line: episodes kept, frames).
    state_* and action_*: norm_stats.json written by `openpi_r2s stats`, run of Slurm job 26304797
    (11 numbers each: base x, y, heading, arm joints 1 to 7, gripper). Actions there are already
    changes from the state for the first 10 numbers (DeltaActions runs before the statistics).
    """
    return {
        "recorded": 400, "kept": 390, "frames": 67541, "ticks_mean": 173.3925,
        "state_std": [3.3688916118990164e-06, 1.962694568646839e-06, 1.4685489077237435e-05, 0.2619682252407074,
                      0.17737817764282227, 0.19529277086257935, 0.40883344411849976, 0.22332176566123962,
                      0.4028548300266266, 0.16253092885017395, 25.618127822875977],
        "state_q01": [-1.6497887037621688e-05, -7.683303841622558e-06, -8.66376028861842e-06, -3.47122350730896,
                      -0.42889767493605613, -0.7586260814167559, -1.8487558364868164, -0.5298102200746536,
                      -1.7889816761016846, 1.4028035016059874, 0.5664567548036575],
        "state_q99": [1.9942595597967735e-06, 3.814489288197362e-06, 5.915007530711731e-06, -2.3710568325042725,
                      0.3414604334294796, -0.04764792531654238, -0.41962569307684894, 0.371976391172409,
                      -0.3242260428071022, 2.060611651134491, 56.080201843440534],
        "action_std": [3.3688911571516655e-06, 1.9626934317784617e-06, 1.4685484529763926e-05, 0.08669403940439224,
                       0.0856863409280777, 0.06879922747612, 0.19374236464500427, 0.09483269602060318,
                       0.20064958930015564, 0.06229308247566223, 56.30903625488281],
        "action_q99": [1.6451424357728687e-05, 7.641493684786834e-06, 7.691842433996685e-06, 0.19601973476409906,
                       0.34785062909126285, 0.2379546351253986, 0.3647269395351409, 0.2642561985015869,
                       0.8713434168159961, 0.2544057733535767, 119.976],
    }


@app.function
def frame_bytes(side, dims=11, float_bytes=4):
    """Raw bytes of one frame (policy/to_lerobot.py:37-42): two side x side x 3 images of uint8, state and actions."""
    return {"image": side * side * 3, "wrist_image": side * side * 3, "state": dims * float_bytes,
            "actions": dims * float_bytes}


@app.function
def dataset_size(episodes, mean_ticks, side, hz=10.0):
    """Frames, hours of robot time and raw gigabytes (1e9 bytes) of a data set: one frame per tick."""
    frames = episodes * mean_ticks
    return {"frames": frames, "hours": frames / hz / 3600.0,
            "gigabytes": frames * sum(frame_bytes(side).values()) / 1e9}


@app.function
def make_bool_mask(*runs):
    """openpi make_bool_mask (transforms.py:433): a positive run gives True values, a negative run False values."""
    out = []
    for n in runs:
        out += [n > 0] * abs(n)
    return tuple(out)


@app.function
def delta_actions(chunk, state, mask):
    """openpi DeltaActions (transforms.py:219): subtract the state from every step of the chunk where mask is True."""
    chunk = np.array(chunk, dtype=float)
    m = np.asarray(mask)
    chunk[..., : len(m)] -= np.where(m, np.asarray(state, float)[: len(m)], 0.0)
    return chunk


@app.function
def absolute_actions(chunk, state, mask):
    """openpi AbsoluteActions (transforms.py:241): add the state back where mask is True."""
    chunk = np.array(chunk, dtype=float)
    m = np.asarray(mask)
    chunk[..., : len(m)] += np.where(m, np.asarray(state, float)[: len(m)], 0.0)
    return chunk


@app.function
def sweep_spreads(amp, period, hz=10.0, horizon=10):
    """Toy arm joint q(t) = amp sin(2 pi t / period), tracked exactly. Spread (standard deviation over a period) of the
    absolute target, and of the change q(t + k / hz) - q(t) for each chunk step k = 0 .. horizon - 1.

    Closed forms: amp / sqrt(2) and sqrt(2) amp |sin(pi k / (hz period))|."""
    k = np.arange(horizon)
    delta = math.sqrt(2.0) * amp * np.abs(np.sin(math.pi * k / (hz * period)))
    return {"absolute": amp / math.sqrt(2.0), "delta": delta, "pooled": float(np.sqrt(np.mean(delta ** 2)))}


@app.function
def quantile_normalize(x, q01, q99, eps=1e-6):
    """openpi _normalize_quantile (transforms.py:141-145): (x - q01) / (q99 - q01 + eps) * 2 - 1."""
    return (x - q01) / (q99 - q01 + eps) * 2.0 - 1.0


@app.function
def quantile_unnormalize(z, q01, q99, eps=1e-6):
    """openpi _unnormalize_quantile (transforms.py:175-181): (z + 1) / 2 * (q99 - q01 + eps) + q01."""
    return (z + 1.0) / 2.0 * (q99 - q01 + eps) + q01


@app.function
def state_bin(z, bins=256):
    """The bin number of a normalized state in the pi0.5 prompt (openpi tokenizer.py:26):
    np.digitize(z, linspace(-1, 1, bins + 1)[:-1]) - 1. Below -1 gives -1; from the last edge on gives bins - 1."""
    return int(np.digitize(z, np.linspace(-1.0, 1.0, bins + 1)[:-1]) - 1)


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does one frame of our LeRobot data set hold?",
         "An exterior image, a wrist image, the 11 numbers of the state, the 11 numbers of the action, and the task text."),
        ("How long is an episode of T frames at f Hz?", "T / f seconds: one frame per control tick."),
        ("Which actions does pi0.5 learn as changes from the state, and which stay absolute?",
         "TidyBot: base and arm (10 numbers) as changes, the gripper absolute. G1: arms as changes; command and fingers absolute."),
        ("Write the quantile normalization of openpi.",
         "z = (x - q01) / (q99 - q01 + 1e-6) * 2 - 1. q01 goes to -1, q99 goes to about +1."),
        ("What goes wrong when a number never moves in the demos?",
         "q99 - q01 is near 0, so the gain 2 / (q99 - q01 + 1e-6) is huge. A tiny change at test time leaves the range."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Frames with the same features",
         "A LeRobot data set stores frames. Each frame belongs to one episode and carries the same named features."),
        ("T2", "T frames last T/f seconds",
         "At a fixed rate of f frames per second, an episode of T frames lasts T / f seconds."),
        ("T3", "A change plus the state",
         "A delta action is the target minus the current state. The state plus the delta gives the target back."),
        ("T4", "Quantiles set the scale",
         "openpi quantile normalization computes z = (x - q01) / (q99 - q01 + 1e-6) * 2 - 1 for each number."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("A", "Frames, hours and bytes", ["T1", "T2"]),
        ("B", "Arm actions as changes", ["T1", "T3"]),
        ("C", "A still number, huge gain", ["T4"]),
        ("G", "A set pi0.5 can train on", ["A", "B", "C"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation).

    `where` is "footing" (what this notebook builds on) or the number of the section that the question checks.
    Each wrong answer is the claim of one specific misconception. test_quiz_answers checks the numbers.
    """
    c, m = code_constants(), measured()
    hz = c["hz"]
    hours = m["frames"] / hz / 3600.0
    grow = sum(frame_bytes(2 * c["image"]).values()) / sum(frame_bytes(c["image"]).values())
    spread_mm = 1000 * (m["state_q99"][0] - m["state_q01"][0])
    z_mm = quantile_normalize(m["state_q01"][0] + 0.001, m["state_q01"][0], m["state_q99"][0])
    return [
        ("footing", "A data set has 100 episodes of 50 frames each. How many frames does it hold?",
         f"{100 * 50:,} frames", [f"{100 + 50} frames", "50 frames", "100 frames"],
         "Frames add up over the episodes: 100 times 50. Adding 100 and 50 mixes up episodes and frames. "
         "If this was new, read [demos to policy](12_demos_to_policy.py), section 1."),
        ("footing", f"An episode has 200 frames recorded at {hz:.0f} Hz. How long does it last?",
         f"{200 / hz:.0f} s", [f"{200 * hz:,.0f} s", f"{200 / hz / 10:.0f} s", "200 s"],
         f"T / f = 200 / {hz:.0f} = {200 / hz:.0f} s. Multiplying by the rate gives a number that grows when the robot "
         "records faster, which cannot be a duration. If this was new, read [the scripted teacher](55_scripted_expert.py), section 1."),
        ("footing", "A value lies between the 1 % point q01 and the 99 % point q99 of the data. Where does openpi put it?",
         "Between -1 and +1", ["Between 0 and 1", "Outside -1 and +1"],
         "q01 maps to -1 and q99 to about +1 (T4), so values between them land between. "
         "If this was new, read [pi0.5 knowledge insulation](../vla/03_pi05_knowledge_insulation.py), section 1."),
        (1, "You double the image side. How do the raw bytes of one frame change?",
         f"About {grow:.0f} times as many", ["About 2 times as many", "About 8 times as many", "About the same"],
         f"An image has side x side x 3 bytes, so twice the side gives 4 times the bytes. The images are almost all "
         f"of a frame: the ratio is {grow:.4f}. 8 times would hold for a cube, 2 times for a line."),
        (1, f"The tabletop run kept {m['frames']:,} frames at {hz:.0f} Hz. How much simulated robot time is that?",
         f"{hours:.1f} hours", [f"{m['frames'] / 3600:.1f} hours", f"{hours / 10:.2f} hours", f"{m['frames'] / hz / 60:.1f} hours"],
         f"{m['frames']:,} / {hz:.0f} = {m['frames'] / hz:,.0f} s, which is {hours:.2f} hours (T2). "
         f"{m['frames'] / 3600:.1f} forgets the rate: it treats each frame as one second."),
        (2, "The arm sweeps slowly through a wide range. Which numbers have the smaller spread over the data set?",
         "The changes from the state", ["The absolute targets", "Both have the same spread"],
         "Over a short chunk a slow arm moves little, so the changes stay small. The absolute target covers the "
         "whole range of the sweep. The measured statistics show it for every arm joint."),
        (2, "Training subtracts the state from the actions. What gives the absolute target back on the robot?",
         "Adding the current state again", ["Adding the previous action", "Dividing by the state", "Nothing at all"],
         "AbsoluteActions adds the same state that DeltaActions subtracted (T3). The previous action is a different "
         "number: the state is where the arm is, the action where it was told to go."),
        (3, f"The base hardly moved in the demos: q99 - q01 is {spread_mm:.4f} mm. At test time it drifts 1 mm. "
            "Where does its normalized value land?",
         "Far above +1", ["Close to 0", "At +1 exactly", "A little below +1"],
         f"The gain is 2 / (q99 - q01 + 1e-6) per metre. 1 mm gives z = {z_mm:.0f}. "
         "The range -1 to +1 holds only the values that the demos showed."),
        (3, "What does the 1e-6 in q99 - q01 + 1e-6 do?",
         "It avoids a division by zero", ["It keeps the gain small", "It moves the scale to the middle",
                                          "It rounds values into bins"],
         "With q99 = q01 the formula would divide by 0. The guard stops that, but the gain can still reach "
         f"2 / 1e-6 = {2 / c['eps']:,.0f}: it does not keep the gain small."),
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


# flow figure: begin (generated by interactive_math/real2sim2real/robot_policy_flows.py, do not edit)
@app.function
def flow_svg():
    """The tile flow picture of this notebook (shared/flow_figure.py style)."""
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 110 1210 278" width="100%" style="max-width:1210px;height:auto" role="img" aria-labelledby="r2s60-data-title r2s60-data-desc">
<title id="r2s60-data-title">From recorded episodes to a training set</title>
<desc id="r2s60-data-desc">Recorded episodes are filtered: only successes stay. Their frames become one LeRobot data set. Arm actions become changes from the state, and the statistics fix the normalization.</desc>
<defs><marker id="r2s60-data-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="#1b1b1b"/></marker></defs>
<rect y="110" width="100%" height="100%" fill="#ffffff"/>
<line x1="185.0" y1="210.0" x2="301.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s60-data-head)"/>
<line x1="425.0" y1="210.0" x2="541.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s60-data-head)"/>
<line x1="665.0" y1="210.0" x2="781.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s60-data-head)"/>
<line x1="905.0" y1="210.0" x2="1031.0" y2="210.0" stroke="#1b1b1b" stroke-width="3" marker-end="url(#r2s60-data-head)"/>
<rect x="65.0" y="150.0" width="120" height="120" fill="#db6a2a"/>
<g transform="translate(84.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><rect x="10" y="18" width="80" height="64" rx="5"/><rect x="16" y="22" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="16" y="72" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="32" y="22" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="32" y="72" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="48" y="22" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="48" y="72" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="64" y="22" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="64" y="72" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="78" y="22" width="8" height="6" rx="1" fill="#fff" stroke="none"/><rect x="78" y="72" width="8" height="6" rx="1" fill="#fff" stroke="none"/><path d="M42 38 L62 50 L42 62 Z" fill="#fff"/></g></g>
<text x="125" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Episodes</text>
<text x="125" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">npz, 10 Hz</text>
<rect x="305.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(324.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"><path d="M50 8 L86 20 V48 C86 70 70 86 50 94 C30 86 14 70 14 48 V20 Z" fill="#fff"/><path d="M34 50 L46 62 L68 38" stroke="#f2b200" stroke-width="8"/></g></g>
<text x="365" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Keep wins</text>
<text x="365" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">success only</text>
<rect x="545.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(564.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round"><ellipse cx="50" cy="22" rx="30" ry="10"/><path d="M20 22 V76 C20 90 80 90 80 76 V22"/><path d="M20 40 C20 54 80 54 80 40"/><path d="M20 58 C20 72 80 72 80 58"/></g></g>
<text x="605" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Frames</text>
<text x="605" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">LeRobot format</text>
<rect x="785.0" y="150.0" width="120" height="120" fill="#f2b200"/>
<g transform="translate(804.2 169.2) scale(0.8160)"><g fill="none" stroke="#fff" stroke-linecap="round"><path d="M12 88 C30 88 32 60 50 58 S70 30 90 28" stroke-width="3" opacity=".7"/><path d="M12 80 C28 80 28 52 46 50 S66 22 88 20" stroke-width="5" stroke-dasharray="9 7"/><circle cx="12" cy="80" r="7" fill="#fff"/><circle cx="46" cy="50" r="7" fill="#fff"/><circle cx="88" cy="20" r="7" fill="#fff"/></g></g>
<text x="845" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Delta actions</text>
<text x="845" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">change from state</text>
<rect x="1035.0" y="160.0" width="100" height="100" fill="#5ba829"/>
<g transform="translate(1051.0 176.0) scale(0.6800)"><g fill="none" stroke="#fff" stroke-linecap="round" stroke-linejoin="round"><path d="M14 10 V86 H92" stroke-width="5"/><path d="M22 22 C30 56 40 64 52 68 S76 74 88 75" stroke-width="5"/><path d="M22 78 C34 74 42 60 52 46 S72 26 88 24" stroke-width="4" stroke-dasharray="7 6"/></g></g>
<text x="1085" y="310.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="24" font-weight="400" fill="#1b1b1b" text-anchor="middle">Norm stats</text>
<text x="1085" y="338.0" font-family="Verdana, 'DejaVu Sans', Arial, sans-serif" font-size="18" font-weight="400" fill="#5b5b5b" text-anchor="middle">q01, q99</text>
</svg>
"""
# flow figure: end


@app.function
def test_frame_bytes_match_numpy_arrays():
    # The bytes of real arrays of the same shape and type as to_lerobot.py writes them.
    for side in (64, 224, 448):
        img = np.zeros((side, side, 3), dtype=np.uint8)
        vec = np.zeros(11, dtype=np.float32)
        assert sum(frame_bytes(side).values()) == 2 * img.nbytes + 2 * vec.nbytes
    size = dataset_size(390, 173.18, 224)
    assert abs(size["hours"] * 3600 * 10 - size["frames"]) < 1e-6


@app.function
def test_frames_per_kept_episode_match_the_mean_ticks():
    # One frame per tick (T1, T2): frames per kept episode against the mean ticks of all 400 episodes of the run.
    m = measured()
    assert abs(m["frames"] / m["kept"] / m["ticks_mean"] - 1.0) < 0.01


@app.function
def test_delta_then_absolute_returns_the_chunk():
    # Random chunks and states, both robots' masks: subtract, then add back. Also check what each mask leaves alone.
    rng = np.random.default_rng(60)
    for runs, dim in [((10, -1), 11), ((-3, 14, -14), 31)]:
        mask = make_bool_mask(*runs)
        assert len(mask) == dim
        chunk, state = rng.normal(size=(10, dim)), rng.normal(size=dim)
        d = delta_actions(chunk, state, mask)
        assert np.allclose(absolute_actions(d, state, mask), chunk, atol=1e-12)
        keep = ~np.asarray(mask)
        assert np.array_equal(d[:, keep], chunk[:, keep])
        assert np.allclose(d[:, ~keep], chunk[:, ~keep] - state[~keep])


@app.function
def test_sweep_spreads_against_a_time_grid():
    # The spreads of the toy sweep on a fine time grid over whole periods: np.std, no closed form.
    amp, period, hz = 0.37, 12.0, 10.0
    t = np.linspace(0.0, 10 * period, 600_001)[:-1]
    out = sweep_spreads(amp, period, hz)
    assert abs(np.std(amp * np.sin(2 * math.pi * t / period)) - out["absolute"]) < 1e-6
    for k in (0, 3, 9):
        dq = amp * np.sin(2 * math.pi * (t + k / hz) / period) - amp * np.sin(2 * math.pi * t / period)
        assert abs(np.std(dq) - out["delta"][k]) < 1e-6


@app.function
def test_quantile_roundtrip_and_ends():
    # Normalize then unnormalize returns x; q01 maps to -1 exactly; q99 maps to a little below +1.
    rng = np.random.default_rng(61)
    for _ in range(100):
        q01 = rng.normal()
        q99 = q01 + rng.uniform(1e-5, 3.0)
        x = rng.normal(q01, 2.0)
        assert abs(quantile_unnormalize(quantile_normalize(x, q01, q99), q01, q99) - x) < 1e-9
        assert quantile_normalize(q01, q01, q99) == -1.0
        assert 1.0 - 2e-6 / (q99 - q01) <= quantile_normalize(q99, q01, q99) < 1.0


@app.function
def test_state_bins_match_a_floor_rule():
    # Inside [-1, 1): bin = floor((z + 1) / 2 * 256), from the width 2 / 256 of a bin. Outside: the two end rules.
    z = np.linspace(-0.9999, 0.9999, 2001)
    expect = np.floor((z + 1.0) / 2.0 * 256).astype(int)
    assert all(state_bin(a) == b for a, b in zip(z, expect))
    assert state_bin(-1.5) == -1 and state_bin(-1.0) == 0 and state_bin(3.0) == 255


@app.function
def test_measured_spreads():
    # The ranges quoted in section 2 and the base gain of section 3, recomputed from the statistics.
    m = measured()
    s, a = m["state_std"][3:10], m["action_std"][3:10]
    assert 0.16 < min(s) < max(s) < 0.41 and 0.06 < min(a) < max(a) < 0.21
    assert all(ai < si for ai, si in zip(a, s))
    gain = 2.0 / (m["state_q99"][0] - m["state_q01"][0] + 1e-6)
    assert 1.0e5 < gain < 1.1e5
    # The last-bin threshold of the Gap check: (1 - 1/256) of the guarded band above q01.
    q01, q99 = m["state_q01"][0], m["state_q99"][0]
    last = (1.0 - 1.0 / 256) * (q99 - q01 + 1e-6)
    assert state_bin(quantile_normalize(q01 + last * (1 + 1e-9), q01, q99)) == 255
    assert state_bin(quantile_normalize(q01 + last * (1 - 1e-6), q01, q99)) == 254


@app.function
def test_quiz_answers():
    c, m = code_constants(), measured()
    assert 100 * 50 == 5000 and 200 / c["hz"] == 20.0
    assert abs(sum(frame_bytes(448).values()) / sum(frame_bytes(224).values()) - 4.0) < 0.01
    assert abs(m["frames"] / 10 / 3600 - 1.876) < 0.001
    s = sweep_spreads(0.37, 12.0)
    assert s["pooled"] < s["absolute"]
    z = quantile_normalize(m["state_q01"][0] + 0.001, m["state_q01"][0], m["state_q99"][0])
    assert z > 1.0
    assert quantile_normalize(0.0, 0.0, 0.0) == -1.0


@app.function
def test_flow_figure_is_current():
    # flow_svg() must equal a fresh render of its spec in robot_policy_flows.py (same folder).
    import importlib.util
    import pathlib
    path = pathlib.Path(__file__).resolve().parent / "robot_policy_flows.py"
    if not path.exists():
        return
    spec = importlib.util.spec_from_file_location("robot_policy_flows", path)
    flows = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flows)
    assert flows.svg("60_lerobot_dataset") == flow_svg()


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
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, STATE, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    mo.vstack(
        [
            mo.md(rf"""
            # From recorded episodes to a training set: frames, changes and a common scale

            **Analogy.** A flip book shows a short film, one page at a time.
            Each page of our data set is one moment of a robot episode. Its caption says what the robot did.

            The scripted teacher recorded {_m["recorded"]} episodes of the tabletop task in simulation.
            Before pi0.5 can learn from them, they must become one training set in the LeRobot format.
            Three steps change the numbers on the way: frames, changes instead of targets, and one common scale.
            """),
            mo.Html(flow_svg()),
            mo.md(r"""
            Read the picture from left to right. Orange is where the work starts: the episode files.
            The yellow tiles change the data. The green tile is what training reads first: the statistics.

            | Where this idea lives in the repository | File |
            |---|---|
            | Episodes to a LeRobot data set | [`real2sim2real/policy/to_lerobot.py`](../../real2sim2real/policy/to_lerobot.py) |
            | The episode file: images, state, actions | [`real2sim2real/plugins/robot_tidybot.py`](../../real2sim2real/plugins/robot_tidybot.py), lines 6 to 12 |
            | Changes from the state, the statistics | [`real2sim2real/policy/openpi_r2s.py`](../../real2sim2real/policy/openpi_r2s.py) |
            | Normalization and state bins (openpi) | [`transforms.py`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/transforms.py#L141-L145), [`tokenizer.py`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/tokenizer.py#L26) |

            | Notebooks that go deeper | Topic |
            |---|---|
            | [The scripted teacher](55_scripted_expert.py) | where the episodes come from, and why only wins count |
            | [Demos to policy](12_demos_to_policy.py) | the data set and the baselines of this stage |
            | [pi0.5 knowledge insulation](../vla/03_pi05_knowledge_insulation.py) | how pi0.5 reads the state as bins |

            Notation: $E$ episodes, $\bar T$ frames per episode, $f$ frames per second, $q_{01}$ and $q_{99}$ the 1 % and 99 % points.
            """),
        ]
    )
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
    ## 1. Frames, hours and bytes

    How big is our training set, and how much robot time does it hold?
    A LeRobot data set stores frames, and every frame carries the same features (T1).
    So we can count it frame by frame. First a new word. A **feature** is one named part of a frame,
    for example the wrist image.
    At a fixed rate, the number of frames also gives the time (T2).

    **Analogy.** A photo album where every photo has a caption.
    Count the photos, and you know the size of the album. Each photo of ours has two pictures and two short rows of numbers.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, size_widget):
    _v = size_widget.values
    _parts = frame_bytes(int(_v["N"]))
    _bars = [{"feature": _k, "bytes": _b} for _k, _b in _parts.items()]
    bytes_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 90,
            x: { type: "log", label: "bytes in one frame (log scale)", domain: [10, 1e6], grid: true },
            y: { label: null, domain: ["image", "wrist_image", "state", "actions"] },
            marks: [
                Plot.barX(bars, { x1: 10, x2: "bytes", y: "feature", fill: d => d.bytes > 1000 ? "#147a68" : "#246bce" }),
                Plot.text(bars, { x: "bytes", y: "feature", text: d => d.bytes.toLocaleString("en-US"), dx: 4, textAnchor: "start" }),
            ],
        })
        """,
        variables={"bars": _bars},
        width=620,
        height=200,
    )
    mo.vstack(
        [
            bytes_plot,
            mo.md("The four features of one frame and their raw bytes. Teal: the two camera images. "
                  "Blue: the state and the action, 11 numbers each. The axis grows by ten at each grid line."),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps:

    1. Count the kept episodes $E$.
    2. Multiply by the mean number of frames $\bar T$ of one episode.
    3. Divide the frames by the rate $f$: that is the robot time in seconds.
    4. Multiply the frames by the bytes of one frame: that is the raw size.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    _m = measured()
    size_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"F &= \note{E}{\tangle{E}} \cdot \note{T}{\tangle{T}} \\[4pt]"
                r"\text{bytes} &= F \cdot \big(2 \cdot \note{N}{\tangle{N}}^2 \cdot 3 + 2 \cdot 11 \cdot 4\big)"
                r"\end{aligned}"
            ),
            parameters={
                "E": {"value": _m["kept"], "min_value": 10, "max_value": 2000, "step": 10, "digits": 0, "color": DATA},
                "T": {"value": round(_m["frames"] / _m["kept"], 1), "min_value": 20, "max_value": 400, "step": 0.1,
                      "digits": 1, "color": MODEL},
                "N": {"value": code_constants()["image"], "min_value": 64, "max_value": 512, "step": 32, "digits": 0,
                      "color": MODEL},
            },
            notes={"E": "kept episodes", "T": "frames in one episode", "N": "image side in pixels"},
            theme="light",
        )
    )
    return (size_widget,)


@app.cell(hide_code=True)
def _(mo, size_widget):
    _v = size_widget.values
    _c = code_constants()
    size_now = dataset_size(_v["E"], _v["T"], int(_v["N"]), _c["hz"])
    mo.vstack(
        [
            size_widget,
            mo.md(
                rf"""
                $F = {size_now["frames"]:,.0f}$ frames. At $f = {_c["hz"]:.0f}$ Hz that is {size_now["frames"] / _c["hz"]:,.0f} s
                of robot time: {size_now["hours"]:.2f} hours. The raw images and numbers fill {size_now["gigabytes"]:.2f} GB.
                """
            ),
        ],
        gap=0.6,
    )
    return (size_now,)


@app.cell(hide_code=True)
def _(mo):
    _m, _c = measured(), code_constants()
    _real = dataset_size(_m["kept"], _m["frames"] / _m["kept"], _c["image"], _c["hz"])
    mo.md(rf"""
    Our code writes these frames. `to_lerobot.py` declares the four features
    ([`policy/to_lerobot.py:37`](../../real2sim2real/policy/to_lerobot.py)) and skips failed episodes (line 47).
    Then it adds one frame for each recorded tick, with the instruction as the task (lines 50 to 54).
    Both cameras render {_c["image"]} by {_c["image"]} pixels ([`robots/tidybot.py:44`](../../real2sim2real/robots/tidybot.py)).

    We measured our set of simulated episodes. The tabletop run kept {_m["kept"]} of {_m["recorded"]} episodes with {_m["frames"]:,} frames
    (Slurm job 26304797). That is {_m["frames"] / _m["kept"]:.1f} frames per kept episode and
    {_real["hours"]:.2f} hours of simulated robot time. The raw images and numbers take {_real["gigabytes"]:.1f} GB.

    **Do.** Predict first, then drag to check:

    1. Double $N$. How much bigger does the set get?
    2. Halve $\bar T$. Does the robot time halve too?
    3. Which feature would you shrink first to save space?
    """)
    return


@app.cell(hide_code=True)
def _(mo, size_now, size_widget):
    _parts = frame_bytes(int(size_widget.values["N"]))
    _share = (_parts["image"] + _parts["wrist_image"]) / sum(_parts.values())
    mo.md(rf"""
    **Observe.** The two images are {100 * _share:.3f} % of every frame.
    So the image side decides the size: {size_now["gigabytes"]:.2f} GB now.
    The robot time does not depend on $N$ at all.

    **Gap check.** These are raw bytes. LeRobot stores the images compressed, so the files on disk are smaller.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_size = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_size])
    return (check_size,)


@app.cell(hide_code=True)
def _(check_size, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_size.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _c = code_constants()
    mo.md(rf"""
    ## 2. Arm actions as changes from the state

    Each recorded action is an absolute target: the angle each joint should go to.
    The model pi0.5 predicts a **chunk**: the next {_c["horizon"]} actions at once.
    Absolute targets of a sweeping arm cover the whole sweep. The next few targets differ from the state by much less.
    So openpi can learn the change from the current state instead (T3). The model then has smaller numbers to predict.

    **Analogy.** "Move your hand a little to the left" works wherever your hand is.
    "Put your hand on the red dot" needs to know where the dot is, and where your hand starts.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, sweep_widget):
    _v = sweep_widget.values
    _c, _m = code_constants(), measured()
    _s = sweep_spreads(_v["A"], _v["P"], _c["hz"], _c["horizon"])
    _rows = [{"k": int(_k), "std": float(_d)} for _k, _d in enumerate(_s["delta"])]
    sweep_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "step k of the chunk", domain: [0, 9] },
            y: { label: "spread (rad)", grid: true, domain: [0, ymax] },
            marks: [
                Plot.ruleY([absolute], { stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.line(rows, { x: "k", y: "std", stroke: "#246bce", strokeWidth: 2 }),
                Plot.dot(rows.filter(d => d.k === now), { x: "k", y: "std", fill: "#246bce", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "absolute": _s["absolute"], "now": int(_v["k"]),
                   "ymax": 1.1 * max(_s["absolute"], float(_s["delta"].max()))},
        width=320,
        height=260,
    )
    _joints = [{"joint": f"joint {_j - 2}", "kind": _kind, "std": float(_m[_key][_j])}
               for _j in range(3, 10) for _kind, _key in (("state", "state_std"), ("change", "action_std"))]
    stats_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 60,
            x: { label: "spread in the data set (rad)", grid: true },
            y: { label: null },
            fy: { label: null },
            color: { domain: ["state", "change"], range: ["#6f5cbd", "#246bce"], legend: true },
            marks: [
                Plot.barX(joints, { x: "std", y: "kind", fy: "joint", fill: "kind" }),
            ],
        })
        """,
        variables={"joints": _joints},
        width=320,
        height=300,
    )
    mo.vstack(
        [
            mo.hstack([sweep_plot, stats_plot], justify="start", gap=1),
            mo.md("Left: a toy arm joint that sweeps back and forth. Purple line: the spread of its absolute targets. "
                  "Blue: the spread of the change from the state at each step $k$ of a chunk. "
                  "Right: the measured spreads of our data set for the seven arm joints."),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps, as openpi runs it:

    1. Take a frame and the next 10 actions: the chunk.
    2. For each masked number, subtract the current state from every action of the chunk.
    3. Train pi0.5 on these changes.
    4. On the robot, add the current state back to every predicted change.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    sweep_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\Delta_k &= q\big(t + \note{k}{\tangle{k}} / f\big) - q(t) \\[4pt]"
                r"q(t) &= \note{A}{\tangle{A}} \cdot \sin\big(2\pi t / \note{P}{\tangle{P}}\big)"
                r"\end{aligned}"
            ),
            parameters={
                "k": {"value": 5, "min_value": 0, "max_value": 9, "step": 1, "digits": 0, "color": MODEL},
                "A": {"value": 0.37, "min_value": 0.05, "max_value": 1.5, "step": 0.01, "digits": 2, "color": STATE},
                "P": {"value": 12.0, "min_value": 2.0, "max_value": 30.0, "step": 0.5, "digits": 1, "color": MODEL},
            },
            notes={"k": "step of the chunk", "A": "sweep size in radians", "P": "seconds for one sweep"},
            theme="light",
        )
    )
    return (sweep_widget,)


@app.cell(hide_code=True)
def _(mo, sweep_widget):
    _v = sweep_widget.values
    _c = code_constants()
    sweep_now = sweep_spreads(_v["A"], _v["P"], _c["hz"], _c["horizon"])
    mo.vstack(
        [
            sweep_widget,
            mo.md(
                rf"""
                The absolute targets spread by ${sweep_now["absolute"]:.3f}$ rad. The change at step $k = {int(_v["k"])}$
                spreads by ${sweep_now["delta"][int(_v["k"])]:.3f}$ rad. Over all {_c["horizon"]} steps of the chunk together:
                ${sweep_now["pooled"]:.3f}$ rad, {sweep_now["pooled"] / sweep_now["absolute"]:.2f} times the absolute spread.
                """
            ),
        ],
        gap=0.6,
    )
    return (sweep_now,)


@app.cell(hide_code=True)
def _(mo):
    _c, _m = code_constants(), measured()
    _s, _a = _m["state_std"][3:10], _m["action_std"][3:10]
    mo.md(rf"""
    Our config sets this up. `R2SDataConfig` learns the first {_c["delta_dims"]} of {_c["dims"]} numbers as changes:
    the base and the arm ([`policy/openpi_r2s.py:77`](../../real2sim2real/policy/openpi_r2s.py), lines 87 to 91).
    The gripper stays absolute. The G1 uses the mask {_c["g1_mask"]}: the walking command absolute,
    both arms as changes, the fingers absolute (line 121).
    The openpi loader builds each chunk from the next {_c["horizon"]} recorded actions
    ([`data_loader.py`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/data_loader.py#L143-L144)).
    `DeltaActions` subtracts the state, `AbsoluteActions` adds it back
    ([`transforms.py`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/transforms.py#L204-L244)).

    We measured the spreads of our set (statistics of Slurm job 26304797).
    The arm joints spread by {min(_s):.2f} to {max(_s):.2f} rad as states.
    As changes over the chunk they spread by {min(_a):.2f} to {max(_a):.2f} rad.
    Why does the gripper stay absolute? In 99 % of the frames its state stays at or below {_m["state_q99"][10]:.0f}:
    the fingers stop at the tin. The command goes up to {_m["action_q99"][10]:.0f}. It says how hard to squeeze, not where the fingers are.

    **Do.** Predict first, then drag to check:

    1. Set $k = 0$. What is the spread of the change, and why?
    2. Make the sweep slow: raise $P$. Which line moves, and which stays?
    3. Make the sweep wide: raise $A$. Do the changes still win?
    """)
    return


@app.cell(hide_code=True)
def _(mo, sweep_now):
    mo.md(rf"""
    **Observe.** The changes spread {sweep_now["pooled"] / sweep_now["absolute"]:.2f} times as much as the targets now.
    A slow sweep keeps the changes small; the absolute spread does not care about the speed.
    In the measured set every arm joint shows the same order: changes spread less than states.

    **Gap check.** The toy arm follows its target exactly. Our recorded targets also carry a gravity offset
    ([`robots/tidybot.py:349`](../../real2sim2real/robots/tidybot.py)), so the change at $k = 0$ is not zero there.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_delta = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_delta])
    return (check_delta,)


@app.cell(hide_code=True)
def _(check_delta, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_delta.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. One common scale, and a number that never moves

    Joint angles, metres and gripper commands have different sizes.
    The model pi0.5 wants all of them on one scale. The openpi code measures two points of each number over the whole set.
    1 % of the values lie below $q_{01}$, and 99 % lie below $q_{99}$.
    Then it stretches that band onto $-1$ to $+1$ (T4).
    But what if a number hardly moves in the demos? Our TidyBot base stands still in this task.

    **Analogy.** A rubber ruler marks the shortest and the tallest child of a class as -1 and +1.
    If every child is the same height, the ruler must stretch a hair into a whole metre.
    """)
    return


@app.cell(hide_code=True)
def _(ObservablePlot, mo, scale_widget):
    _v = scale_widget.values
    _m = measured()
    _q01 = _m["state_q01"][0]
    _spread = 10.0 ** _v["e"]
    _d = np.linspace(0.0, 0.1, 201)                      # drift beyond q01 in millimetres
    _rows = [{"mm": float(_x), "bin": state_bin(quantile_normalize(_q01 + _x / 1000.0, _q01, _q01 + _spread))}
             for _x in _d]
    _now = state_bin(quantile_normalize(_q01 + _v["d"] / 1000.0, _q01, _q01 + _spread))
    bin_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "base position above q01 (mm)", domain: [0, 0.1], grid: true },
            y: { label: "state bin in the prompt", domain: [-5, 260], grid: true },
            marks: [
                Plot.ruleY([0, 255], { stroke: "#999999", strokeDasharray: "4,4" }),
                Plot.line(rows, { x: "mm", y: "bin", stroke: "#246bce", strokeWidth: 2, curve: "step-after" }),
                Plot.dot([{ mm: d, bin: now }], { x: "mm", y: "bin", fill: "#222222", r: 5 }),
            ],
        })
        """,
        variables={"rows": _rows, "d": float(min(_v["d"], 0.1)), "now": _now},
        width=620,
        height=260,
    )
    mo.vstack(
        [
            bin_plot,
            mo.md("Blue: the bin that the base position gets in the pi0.5 prompt, for positions up to 0.1 mm above $q_{01}$. "
                  "The dashed lines are the first and last bin, 0 and 255. The black dot is your drift."),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rule in steps, as openpi runs it:

    1. Over the whole set, find $q_{01}$ and $q_{99}$ of each number.
    2. Subtract $q_{01}$ and divide by the band $q_{99} - q_{01}$, plus a tiny guard of $10^{-6}$.
    3. Multiply by 2 and subtract 1: the band becomes $-1$ to $+1$.
    4. For the prompt, cut $-1$ to $+1$ into 256 equal bins and write the bin number.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, mo):
    scale_widget = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"z &= \frac{x - q_{01}}{q_{99} - q_{01} + 10^{-6}} \cdot 2 - 1 \\[4pt]"
                r"x - q_{01} &= \note{d}{\tangle{d}}\,\text{mm},\quad q_{99} - q_{01} = 10^{\note{e}{\tangle{e}}}\,\text{m}"
                r"\end{aligned}"
            ),
            parameters={
                "d": {"value": 0.03, "min_value": 0.0, "max_value": 5.0, "step": 0.01, "digits": 2, "color": STATE},
                "e": {"value": -4.7, "min_value": -6.0, "max_value": 0.0, "step": 0.1, "digits": 1, "color": MODEL},
            },
            notes={"d": "how far above q01", "e": "power of ten of the band"},
            theme="light",
        )
    )
    return (scale_widget,)


@app.cell(hide_code=True)
def _(mo, scale_widget):
    _v = scale_widget.values
    _c = code_constants()
    _band = 10.0 ** _v["e"]
    z_now = quantile_normalize(_v["d"] / 1000.0, 0.0, _band, _c["eps"])
    _gain = 2.0 / (_band + _c["eps"])
    mo.vstack(
        [
            scale_widget,
            mo.md(
                rf"""
                The band is {1000 * _band:.4f} mm wide. The gain is ${_gain:,.0f}$ per metre,
                so {_v["d"]:.2f} mm becomes $z = {z_now:,.2f}$, in bin {state_bin(z_now)} of 0 to {_c["bins"] - 1}.
                """
            ),
        ],
        gap=0.6,
    )
    return (z_now,)


@app.cell(hide_code=True)
def _(mo):
    _m = measured()
    _band_mm = 1000 * (_m["state_q99"][0] - _m["state_q01"][0])
    _gain = 2.0 / (_m["state_q99"][0] - _m["state_q01"][0] + 1e-6)
    _full = 1000 * (_m["state_q99"][0] - _m["state_q01"][0] + 1e-6)
    _arm = _m["state_q99"][3] - _m["state_q01"][3]
    mo.md(rf"""
    Our run uses this scale. The pi0.5 config normalizes with quantiles
    ([`config.py`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py#L187):
    every model type except pi0). The formula sits in
    [`transforms.py`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/transforms.py#L141-L145).
    The model writes the state into its prompt as bin numbers
    ([`tokenizer.py`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/tokenizer.py#L26)).
    `openpi_r2s stats` computes $q_{{01}}$ and $q_{{99}}$ for our set ([`policy/openpi_r2s.py:178`](../../real2sim2real/policy/openpi_r2s.py)).

    We measured the bands (statistics of Slurm job 26304797). The first arm joint spans {_arm:.2f} rad: a gentle gain.
    The base x position spans {_band_mm:.4f} mm. With the guard, the gain is {_gain:,.0f} per metre.
    A drift of {_full:.4f} mm already fills the whole range from bin 0 to bin 255.

    **Do.** Predict first, then drag to check:

    1. Drag $d$ from 0 up. At what drift does the dot reach bin 255?
    2. Raise the band to $10^{{0}}$ m. How does the blue line look now?
    3. Lower the band to $10^{{-6}}$ m. Does the guard keep the gain small?
    """)
    return


@app.cell(hide_code=True)
def _(mo, z_now):
    _c, _m = code_constants(), measured()
    _last = 1000 * (1.0 - 1.0 / _c["bins"]) * (_m["state_q99"][0] - _m["state_q01"][0] + _c["eps"])
    mo.md(rf"""
    **Observe.** Now $z = {z_now:,.2f}$. Inside the band, $z$ stays between $-1$ and $+1$.
    Outside it, $z$ grows without limit, while the bin stops at {_c["bins"] - 1}.
    The guard $10^{{-6}}$ stops a division by zero, but the gain can still reach {2 / _c["eps"]:,.0f} per metre.

    **Gap check.** By its definition the band holds 98 % of the demo frames, not all of them.
    In 5 of the 390 demos the base moves a little. There its scaled action reaches 162
    ([`results/r2s2r_norm_check.json`](../../real2sim2real/results/r2s2r_norm_check.json)).
    At test time, a position {_last:.4f} mm or more above $q_{{01}}$ would land in the last bin.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_scale = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_scale])
    return (check_scale,)


@app.cell(hide_code=True)
def _(check_scale, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_scale.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: frames, time and bytes": mo.md(r"""
            Why multiply? Every kept episode adds its frames (T1), so $F = E\,\bar T$ with $\bar T$ the mean.
            Why divide by $f$? Each frame lasts $1/f$ seconds (T2), so $F$ frames last $F/f$ seconds.
            Each frame has two images of $N \cdot N \cdot 3$ bytes and two rows of 11 numbers of 4 bytes.
            The test `test_frame_bytes_match_numpy_arrays` builds arrays of these shapes and counts their bytes.
            """),
            "Derivation: the spread of a change": mo.md(r"""
            Why a sine? It is the simplest back-and-forth sweep, and its spreads have a closed form.
            For $q = A\sin(\omega t)$ with $\omega = 2\pi/P$, a change over $\tau = k/f$ seconds is
            $A\sin(\omega t + \omega\tau) - A\sin(\omega t) = 2A\cos(\omega t + \omega\tau/2)\sin(\omega\tau/2)$.
            A cosine over a whole period has the spread $1/\sqrt{2}$. So the change spreads by $\sqrt{2}\,A\,\lvert\sin(\omega\tau/2)\rvert$.
            The target itself spreads by $A/\sqrt{2}$. For short chunks $\sin(\omega\tau/2) \approx \omega\tau/2$: the change is small.
            The test `test_sweep_spreads_against_a_time_grid` measures both on a fine time grid.
            """),
            "Derivation: the ends of the scale": mo.md(r"""
            Why do $q_{01}$ and $q_{99}$ land at $-1$ and $+1$? Put $x = q_{01}$: the fraction is 0, and $0 \cdot 2 - 1 = -1$.
            Put $x = q_{99}$: the fraction is $w/(w + 10^{-6})$ with the band $w$. It is a little below 1, so $z$ is a little below $+1$.
            Solving the formula for $x$ gives the way back: $x = (z + 1)/2 \cdot (w + 10^{-6}) + q_{01}$.
            The test `test_quantile_roundtrip_and_ends` checks both ends and the way back.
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

            **Teach back.** Why does pi0.5 learn the TidyBot arm as changes but the gripper as an absolute command?
            Use T3 and the measured gripper numbers. Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            A sweeping arm moves little within one chunk, so its changes are small and similar everywhere (T3).
            The gripper is different: its state stops when the fingers meet the tin, but the command keeps pressing.
            A change from the state would mix up "where the fingers are" with "how hard to squeeze".
            So the gripper command stays absolute.
            """)}),
            mo.md(r"""
            **Gap check.** If the answer did not come, reread section 2 and the derivation "the spread of a change".
            Then read [pi0.5 knowledge insulation](../vla/03_pi05_knowledge_insulation.py).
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
