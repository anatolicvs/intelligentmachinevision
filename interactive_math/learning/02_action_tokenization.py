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
def rms(values):
    """Root mean square of an array."""
    return float(np.sqrt(np.mean(np.square(np.asarray(values, dtype=float)))))


@app.function
def bin_width(value_range, bins):
    """Distance Delta between two neighbouring decoded values: range / (bins - 1).

    RT-1 detokenize (third_party/robotics_transformer/tokenizers/action_tokenizer.py, lines 151-153)
    maps token j to low + j * (high - low) / (bins - 1).
    """
    return value_range / (bins - 1)


@app.function
def tokenize(x, value_range, bins, rule="round"):
    """Action value(s) on the clip range [-range/2, range/2] -> integer token(s) 0 .. bins - 1.

    rule "round": the nearest decoded value (BinTokenizer of vla/vla_lab/action_chunk_tokenizers.py).
    rule "floor": RT-1 action_tokenizer.py, lines 119-123 (tf.cast truncates towards zero).
    """
    low = -0.5 * value_range
    unit = (np.clip(np.asarray(x, dtype=float), low, -low) - low) / bin_width(value_range, bins)
    tokens = np.rint(unit) if rule == "round" else np.floor(unit)
    return np.clip(tokens, 0, bins - 1).astype(int)


@app.function
def detokenize(tokens, value_range, bins):
    """Token(s) -> decoded action value(s): low + token * Delta."""
    return -0.5 * value_range + np.asarray(tokens, dtype=float) * bin_width(value_range, bins)


@app.function
def rms_error_formula(delta, rule="round"):
    """RMS error for values spread evenly over the bins: Delta / sqrt(12) (round), Delta / sqrt(3) (floor)."""
    return delta / math.sqrt(12.0) if rule == "round" else delta / math.sqrt(3.0)


@app.function
def monte_carlo_errors(value_range, bins, n, seed, rule="round"):
    """Decoded minus true value for n values drawn evenly from the clip range. Seeded."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.5 * value_range, 0.5 * value_range, n)
    return detokenize(tokenize(x, value_range, bins, rule), value_range, bins) - x


@app.function
def bins_for_rms(target_rms, value_range=2.0):
    """Number of bins whose rounding error has the RMS target_rms: solve range / ((B - 1) sqrt(12)) = target."""
    return 1.0 + value_range / (math.sqrt(12.0) * max(target_rms, 1e-12))


@app.function
def cosine_basis(n_steps, k, n=None):
    """Cosine k of the DCT-II, cos(pi / N * (n + 1/2) * k), at the steps n (default 0 .. N - 1). It makes k half waves."""
    n = np.arange(n_steps) if n is None else np.asarray(n, dtype=float)
    return np.cos(np.pi / n_steps * (n + 0.5) * k)


@app.function
def dct2(x):
    """DCT-II without scale factors: X_k = sum_n x_n cos(pi / N (n + 1/2) k), k = 0 .. N - 1 (Strang 1999, DCT-2)."""
    x = np.asarray(x, dtype=float)
    n_steps = len(x)
    k = np.arange(n_steps)[:, None]
    n = np.arange(n_steps)[None, :]
    return np.cos(np.pi / n_steps * (n + 0.5) * k) @ x


@app.function
def idct2(coeffs):
    """Inverse of dct2: x_n = X_0 / N + (2 / N) sum_{k >= 1} X_k cos(pi / N (n + 1/2) k)."""
    c = np.asarray(coeffs, dtype=float)
    n_steps = len(c)
    k = np.arange(n_steps)[None, :]
    n = np.arange(n_steps)[:, None]
    weights = np.full(n_steps, 2.0 / n_steps)
    weights[0] = 1.0 / n_steps
    return np.cos(np.pi / n_steps * (n + 0.5) * k) @ (weights * c)


@app.function
def ortho_scale(n_steps):
    """Factors that make the DCT-II keep lengths: sqrt(1/N) for k = 0, sqrt(2/N) otherwise (scipy norm="ortho")."""
    scale = np.full(n_steps, math.sqrt(2.0 / n_steps))
    scale[0] = math.sqrt(1.0 / n_steps)
    return scale


@app.function
def dct_ortho(x):
    """Orthonormal DCT-II, the transform of FAST: C_k = ortho_scale_k * X_k."""
    return ortho_scale(len(x)) * dct2(x)


@app.function
def idct_ortho(c):
    """Inverse of dct_ortho."""
    c = np.asarray(c, dtype=float)
    return idct2(c / ortho_scale(len(c)))


@app.function
def wave_chunk(n_steps, f, sigma, seed=1):
    """Test chunk of section 2: x_n = cos(pi / N (n + 1/2) f) + sigma * eps_n, with seeded Gaussian eps_n."""
    rng = np.random.default_rng(seed)
    return cosine_basis(n_steps, f) + sigma * rng.standard_normal(n_steps)


@app.function
def coefficients_for_energy(x, share):
    """Smallest number of DCT coefficients, largest energy term C_k^2 first, that hold `share` of the energy sum(x^2)."""
    c2 = np.sort(dct_ortho(x) ** 2)[::-1]
    return int(np.searchsorted(np.cumsum(c2) / c2.sum(), share) + 1)


@app.function
def coefficient_noise_sd(n_steps, k, sigma):
    """Standard deviation of the noise term sigma * sum_n eps_n c_k(n) of X_k: sigma * sqrt(c_k . c_k).

    c_k . c_k is N for k = 0 and N / 2 for k >= 1 (the orthogonality of section 2).
    """
    return sigma * math.sqrt(n_steps if k == 0 else n_steps / 2.0)


@app.function
def reach_chunk(n_steps, sigma, seed=2):
    """Test chunk of section 3 on [-1, 1]: a minimum-jerk reach from -0.3 to 0.7, a small wave, and noise sigma.

    Minimum-jerk profile 10 t^3 - 15 t^4 + 6 t^5: Flash and Hogan 1985, J. Neuroscience 5(7).
    The steps sit at t = (n + 1/2) / N, so the chunk always covers the same motion. Seeded.
    """
    t = (np.arange(n_steps) + 0.5) / n_steps
    smooth = 10.0 * t**3 - 15.0 * t**4 + 6.0 * t**5
    rng = np.random.default_rng(seed)
    return -0.3 + 1.0 * smooth + 0.15 * np.sin(3.0 * np.pi * t) + sigma * rng.standard_normal(n_steps)


@app.function
def fast_round_trip(x, scale):
    """FAST without the byte-pair merges (Pertsch et al. 2025, Algorithm 1): q = round(scale * C), decode q / scale.

    The orthonormal DCT and the rounding follow the official FAST code: Hugging Face physical-intelligence/fast,
    processing_action_tokenizer.py, lines 52-53 (scipy dct norm="ortho", np.around). Returns q and the decoded chunk.
    """
    q = np.rint(scale * dct_ortho(x)).astype(int)
    return q, idct_ortho(q / scale)


@app.function
def decade_ticks(lo, hi):
    """Powers of ten between lo and hi, for the ticks of a log axis."""
    return [10.0**e for e in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1) if lo <= 10.0**e <= hi]


@app.function
def display_value(value, digits=3):
    """value for an f-string with `digits` decimals: 0.0 when it would print as -0.000."""
    return 0.0 if abs(value) < 0.5 * 10.0**-digits else float(value)


@app.function
def oxe_roll_tokens():
    """Measured bin use of action dimension 3 (the roll angle) of the UTokyo xArm data, 256 RT-style bins.

    Source: vla/figures/oxe/oxe_action_tokens.json, written by vla/tools/oxe_action_tokens.py.
    Keys "distinct_tokens_used_per_dim" and "token_runs_used_per_dim", entry 3 (entries count from 0).
    """
    return {"dim": 3, "bins": 256, "used": 38, "runs": [(0, 8), (227, 255)]}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("Why is the RMS error of rounding to bins of width Delta equal to Delta / sqrt(12)?",
         "Inside one bin the error spreads evenly over [-Delta/2, Delta/2]. Its mean square is Delta^2 / 12."),
        ("RT-1 floors instead of rounding. What does that change?",
         "The error spreads over [-Delta, 0]. The RMS error doubles to Delta / sqrt(3), and the mean error is -Delta/2."),
        ("Write the DCT-II of a chunk x_0 ... x_(N-1).",
         "X_k = sum_n x_n cos(pi/N (n + 1/2) k) for k = 0 ... N-1. Cosine k makes k half waves over the chunk."),
        ("Why does the inverse DCT give back the chunk exactly?",
         "The N cosines c_k(n) = cos(pi/N (n + 1/2) k) are orthogonal, with dot products N, N/2 or 0. They form a basis, "
         "so x_n = X_0/N + (2/N) sum_{k=1}^{N-1} X_k cos(pi/N (n + 1/2) k)."),
        ("FAST rounds s * C_k. Why is the RMS error of the chunk at most 1/(2s)?",
         "The orthonormal DCT keeps lengths, so the chunk error equals the coefficient error. "
         "Rounding moves each coefficient by at most 1/(2s)."),
        ("Why does a smooth action chunk need few FAST tokens?",
         "Its energy sits in a few low-frequency cosines. The other coefficients round to 0, and byte-pair encoding packs the zeros."),
    ]


@app.function
def test_round_rule_picks_the_nearest_decoded_value():
    # Brute force: search all B decoded values for the nearest one, and for the largest one below x (floor).
    rng = np.random.default_rng(4)
    for value_range, bins in [(2.0, 2), (2.0, 7), (2.0, 256), (6.0, 33)]:
        x = rng.uniform(-0.5 * value_range, 0.5 * value_range, 500)
        grid = detokenize(np.arange(bins), value_range, bins)
        nearest = np.argmin(np.abs(grid[None, :] - x[:, None]), axis=1)
        below = np.array([np.nonzero(grid <= xi)[0].max() for xi in x])
        assert np.array_equal(tokenize(x, value_range, bins), nearest)
        assert np.array_equal(tokenize(x, value_range, bins, "floor"), below)


@app.function
def test_rms_error_matches_a_grid_integral():
    # The error e(x) = decoded - x on a fine grid over the whole clip range, integrated with the trapezoid rule.
    # e jumps from -Delta/2 to +Delta/2, so e^2 has no jump. The rule then errs by less than 1e-11 here (measured).
    # The tolerance 1e-9 leaves a margin of 100 and still catches any wrong factor in the formula.
    for value_range, bins in [(2.0, 2), (2.0, 16), (6.0, 256)]:
        x = np.linspace(-0.5 * value_range, 0.5 * value_range, 2_000_001)
        e = detokenize(tokenize(x, value_range, bins), value_range, bins) - x
        mean_square = np.trapezoid(e**2, x) / value_range
        assert abs(math.sqrt(mean_square) / rms_error_formula(bin_width(value_range, bins)) - 1.0) < 1e-9


@app.function
def test_rms_error_matches_monte_carlo():
    # 200,000 values estimate the RMS error to about 0.1 % (one standard error, from Var(e^2) = 0.8 E[e^2]^2).
    # A 1 % tolerance is 10 standard errors: a correct tokenizer fails with a probability below 1e-20.
    for value_range, bins in [(2.0, 256), (6.28, 64)]:
        e = monte_carlo_errors(value_range, bins, 200_000, seed=11)
        assert abs(rms(e) / rms_error_formula(bin_width(value_range, bins)) - 1.0) < 0.01


@app.function
def test_floor_rule_doubles_the_rms_error():
    # Grid integrals for the floor rule of RT-1 and for the round rule on the same grid:
    # mean square Delta^2 / 3, mean error -Delta / 2, and twice the RMS error of rounding.
    # For the floor rule e^2 jumps at each bin edge, so the trapezoid rule errs by O(grid step): about 2e-6 here
    # (measured). The tolerances 1e-4 and 2e-4 leave a margin of 50.
    value_range, bins = 2.0, 16
    x = np.linspace(-1.0, 1.0, 2_000_001)
    delta = bin_width(value_range, bins)
    e_floor = detokenize(tokenize(x, value_range, bins, "floor"), value_range, bins) - x
    e_round = detokenize(tokenize(x, value_range, bins), value_range, bins) - x
    rms_floor = math.sqrt(np.trapezoid(e_floor**2, x) / value_range)
    rms_round = math.sqrt(np.trapezoid(e_round**2, x) / value_range)
    assert abs(rms_floor / rms_error_formula(delta, "floor") - 1.0) < 1e-4
    assert abs(np.trapezoid(e_floor, x) / value_range / (-0.5 * delta) - 1.0) < 1e-4
    assert abs(rms_floor / rms_round - 2.0) < 2e-4


@app.function
def test_bins_for_rms_inverts_the_formula():
    # Monte Carlo with 200,000 values (0.1 % standard error). B rounds to an integer, which moves the RMS by < 0.5 %.
    # A 3 % tolerance is more than 20 standard errors: the false-failure probability is below 1e-80.
    for target in (0.02, 0.005):
        bins = int(round(bins_for_rms(target)))
        assert abs(rms(monte_carlo_errors(2.0, bins, 200_000, seed=12)) / target - 1.0) < 0.03


@app.function
def test_dct_matches_the_fft_route():
    # Independent route (Makhoul 1980): mirror the chunk to length 2N, take the FFT, turn term k by e^{-i pi k / 2N}.
    rng = np.random.default_rng(5)
    for n_steps in (5, 13, 32):
        x = rng.standard_normal(n_steps)
        k = np.arange(n_steps)
        spectrum = np.fft.fft(np.concatenate([x, x[::-1]]))[:n_steps]
        via_fft = 0.5 * np.exp(-1j * np.pi * k / (2 * n_steps)) * spectrum
        assert np.max(np.abs(via_fft.imag)) < 1e-10
        assert np.max(np.abs(via_fft.real - dct2(x))) < 1e-10


@app.function
def test_cosines_are_orthogonal():
    # Brute force: every dot product of two cosine vectors. Expected: N for k = m = 0, N/2 for k = m >= 1, else 0.
    for n_steps in (7, 32):
        gram = np.array([[cosine_basis(n_steps, a) @ cosine_basis(n_steps, b) for b in range(n_steps)]
                         for a in range(n_steps)])
        expected = np.diag([float(n_steps)] + [n_steps / 2.0] * (n_steps - 1))
        assert np.max(np.abs(gram - expected)) < 1e-9


@app.function
def test_inverse_dct_rebuilds_the_chunk():
    rng = np.random.default_rng(6)
    for n_steps in (4, 17, 50):
        x = rng.standard_normal(n_steps)
        assert np.max(np.abs(idct2(dct2(x)) - x)) < 1e-12
        assert np.max(np.abs(idct_ortho(dct_ortho(x)) - x)) < 1e-12
        assert abs(np.sum(dct_ortho(x) ** 2) - np.sum(x**2)) < 1e-9


@app.function
def test_noise_term_has_the_predicted_spread():
    # Monte Carlo: the noise part sigma * sum_n eps_n c_k(n) of X_k for 20,000 seeded noise vectors.
    # 20,000 draws estimate a standard deviation to 0.5 % (one standard error is 1/sqrt(2n)).
    # A 3 % tolerance is 6 standard errors: the six cases fail by chance with a probability below 1e-7.
    rng = np.random.default_rng(13)
    for n_steps in (16, 50):
        eps = rng.standard_normal((20_000, n_steps))
        for k in (0, 1, 7):
            noise = 0.3 * eps @ cosine_basis(n_steps, k)
            assert abs(np.std(noise) / coefficient_noise_sd(n_steps, k, 0.3) - 1.0) < 0.03


@app.function
def test_largest_coefficients_hold_the_energy_share():
    # Keep the m largest coefficients, rebuild the chunk, and measure the lost energy in the time domain.
    for f, sigma in [(3.5, 0.0), (3.0, 0.3), (1.2, 0.0)]:
        x = wave_chunk(32, f, sigma)
        m = coefficients_for_energy(x, 0.99)
        c = dct_ortho(x)
        order = np.argsort(c**2)[::-1]
        keep = np.zeros_like(c)
        keep[order[:m]] = c[order[:m]]
        assert np.sum((idct_ortho(keep) - x) ** 2) <= 0.01 * np.sum(x**2) + 1e-12
        keep[order[m - 1]] = 0.0
        assert np.sum((idct_ortho(keep) - x) ** 2) > 0.01 * np.sum(x**2)


@app.function
def test_fast_error_is_the_same_in_both_domains():
    # The chunk error comes from the inverse DCT, the coefficient error from the integers: two separate computations.
    for n_steps, sigma, scale in [(10, 0.0, 5.0), (50, 0.0, 10.0), (50, 0.05, 10.0), (100, 0.02, 40.0)]:
        x = reach_chunk(n_steps, sigma)
        q, decoded = fast_round_trip(x, scale)
        in_time = rms(decoded - x)
        assert abs(in_time - rms(q / scale - dct_ortho(x))) < 1e-12
        assert in_time <= 0.5 / scale + 1e-12


@app.function
def test_noisy_coefficients_round_like_uniform_errors():
    # With sigma = 0.1 and s = 100, each s * C_k spreads over about 10 integer steps. The rounding error is then
    # uniform on one step 1/s, as in section 1: RMS (1/s) / sqrt(12). 200 seeded chunks of 100 coefficients give
    # 20,000 errors. Their RMS has a standard error of 0.3 % (Var(e^2) = 0.8 E[e^2]^2).
    # A 2 % tolerance is 6 standard errors: a correct tokenizer fails with a probability below 1e-8.
    scale = 100.0
    errors = []
    for seed in range(200):
        x = reach_chunk(100, 0.1, seed)
        q, _ = fast_round_trip(x, scale)
        errors.append(q / scale - dct_ortho(x))
    assert abs(rms(np.concatenate(errors)) / rms_error_formula(1.0 / scale) - 1.0) < 0.02


@app.function
def test_oxe_roll_runs_hold_the_used_bins():
    # The token runs of the results file must hold exactly the number of bins in use, inside 0 ... bins - 1.
    # Count every token of each run, and check that the runs do not overlap.
    oxe = oxe_roll_tokens()
    tokens = [t for lo, hi in oxe["runs"] for t in range(lo, hi + 1)]
    assert len(tokens) == len(set(tokens)) == oxe["used"]
    assert 0 <= min(tokens) and max(tokens) <= oxe["bins"] - 1


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # Role palette of interactive_math/curriculum.json: one color for each role, in every notebook.
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    DATA = {"light": "#147a68", "dark": "#5ed5bd"}
    WEIGHT = {"light": "#a23b78", "dark": "#f08bc2"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return DATA, MODEL, ObservablePlot, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Action tokenization: bins and the DCT

    A robot arm needs real numbers, but an autoregressive vision-language-action model (VLA) writes integer tokens.
    RT-1, RT-2 and OpenVLA write one bin token for each number.
    FAST, the tokenizer of $\pi_0$-FAST, writes few tokens for a whole chunk of numbers.
    This notebook lets you move every number of both methods and see what each method costs.

    | Where this idea lives in the repository | File |
    |---|---|
    | VLA lab, section 6, lesson B: bins against DCT tokens | [`vla/README.md`](../../vla/README.md) |
    | RT-style bins on Open X-Embodiment actions: bin width, error, bins in use | [`vla/tools/oxe_action_tokens.py`](../../vla/tools/oxe_action_tokens.py) |
    | RT-1 and RT-2 tokenize and detokenize, in NumPy (floor rule) | [`vla/vla_lab/rt_action_tokens.py`](../../vla/vla_lab/rt_action_tokens.py) |
    | `BinTokenizer` (round rule) and a FAST-style DCT tokenizer with byte-pair merges | [`vla/vla_lab/action_chunk_tokenizers.py`](../../vla/vla_lab/action_chunk_tokenizers.py) |

    Notation: $B$ is the number of bins and $\Delta$ is the bin width.
    $N$ is the length of an action chunk and $k$ is a frequency index.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Bins: one token for each number

    The tokenizer clips an action value $x$ to the range from $\text{low} = -\text{range}/2$ to $\text{high} = \text{range}/2$.
    It places $B$ decoded values on that range, $\Delta = \text{range}/(B-1)$ apart.
    This notebook rounds: the token is the index of the nearest decoded value.
    Inside one bin the error then runs evenly from $-\Delta/2$ to $+\Delta/2$.
    The root mean square (RMS) of such an error is $\Delta/\sqrt{12}$.
    RT-1 floors instead of rounding. The dashed orange curve on the right shows what flooring costs.
    Sources: RT-1 clips and floors in `third_party/robotics_transformer/tokenizers/action_tokenizer.py`, lines 119 to 123.
    Its lines 151 to 153 decode token $j$ to $\text{low} + j\,\Delta$.
    The round rule is `BinTokenizer` in `vla/vla_lab/action_chunk_tokenizers.py`, line 98.
    The error law: Bennett 1948, *Spectra of quantized signals*; Oppenheim and Schafer, *Discrete-Time Signal Processing*, 3rd ed., section 4.8.3.

    Drag the colored numbers sideways. Click a number to type a value.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, mo):
    tokens = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"\text{token} &= \operatorname{round}\big((\note{xx}{\tangle{x}} - \text{low}) / \Delta\big) \\"
                r"\Delta &= \note{rg}{\tangle{range}} / (\note{nb}{\tangle{B}} - 1),"
                r"\qquad \text{RMS error} = \Delta / \sqrt{12}"
                r"\end{aligned}"
            ),
            parameters={
                "range": {"value": 2.0, "min_value": 2.0, "max_value": 8.0, "step": 0.05, "digits": 2, "color": MODEL},
                "B": {"value": 256, "min_value": 2, "max_value": 1024, "step": 1, "digits": 0,
                      "pixels_per_step": 2, "color": MODEL},
                "x": {"value": 0.37, "min_value": -1.0, "max_value": 1.0, "step": 0.001, "digits": 3, "color": DATA},
            },
            notes={
                "xx": {"text": "the action value to encode", "side": "top"},
                "rg": {"text": "clip range: high minus low", "side": "bottom"},
                "nb": {"text": "number of bins in the vocabulary", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (tokens,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, tokens):
    _v, _v0 = tokens.values, tokens.committed_values
    _range, _bins, _x = _v["range"], int(round(_v["B"])), _v["x"]
    _n_mc = 20_000
    delta = bin_width(_range, _bins)
    _token = int(tokenize(_x, _range, _bins))
    _decoded = float(detokenize(_token, _range, _bins))
    rms_round = rms_error_formula(delta)
    rms_floor = rms_error_formula(delta, "floor")
    rms_mc = rms(monte_carlo_errors(_range, _bins, _n_mc, seed=0))
    floor_bias = float(np.mean(monte_carlo_errors(_range, _bins, _n_mc, seed=0, rule="floor")))

    # Left: the error decoded - x near x. Each bin is one tooth (z = token), so no line joins two teeth.
    _xs = np.linspace(max(-0.5 * _range, _x - 3.5 * delta), min(0.5 * _range, _x + 3.5 * delta), 701)
    _tk = tokenize(_xs, _range, _bins)
    _teeth = [{"x": float(a), "e": float(d - a), "bin": int(t)}
              for a, d, t in zip(_xs, detokenize(_tk, _range, _bins), _tk)]
    _centers = [{"c": float(c), "e": 0.0} for c in detokenize(np.unique(_tk), _range, _bins)]
    _error_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 64,
            x: { label: "action value x" },
            y: { grid: true, domain: [-1.2 * half, 1.2 * half], label: "error: decoded − x" },
            marks: [
                Plot.ruleY([half, -half], { stroke: "#444444", strokeWidth: 1.5 }),
                Plot.ruleY([level, -level], { stroke: "#b45b1b", strokeDasharray: "2,3" }),
                Plot.line(teeth, { x: "x", y: "e", z: "bin", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.dot(centers, { x: "c", y: "e", fill: "#6f5cbd", r: 3.5 }),
                Plot.ruleX([x0], { stroke: "#147a68" }),
                Plot.dot([{ x: x0, e: e0 }], { x: "x", y: "e", fill: "#147a68", r: 5 }),
            ],
        })
        """,
        variables={"teeth": _teeth, "centers": _centers, "half": delta / 2, "level": rms_round,
                   "x0": _x, "e0": _decoded - _x},
        width=500,
        height=300,
    )

    # Right: the RMS error against B on log axes, formula lines and Monte Carlo dots.
    _bs = np.geomspace(2, 1024, 200)
    _curve = [{"b": float(b), "round": rms_error_formula(bin_width(_range, b)),
               "floor": rms_error_formula(bin_width(_range, b), "floor")} for b in _bs]
    # The curve from before the drag (committed_values): drawn only while a drag of the range moves the curve.
    _before = ([{"b": float(b), "r": rms_error_formula(bin_width(_v0["range"], b))} for b in _bs]
               if _v0["range"] != _range else [])
    _mc = [{"b": int(b), "r": rms(monte_carlo_errors(_range, int(b), _n_mc, seed=1, rule=rule))}
           for b in 2 ** np.arange(1, 11) for rule in ("round", "floor")]
    _all = [row["round"] for row in _curve] + [row["floor"] for row in _curve] + [row["r"] for row in _before + _mc]
    _law_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { type: "log", base: 2, domain: [2, 1024], tickFormat: "d", label: "number of bins B" },
            y: { type: "log", ticks: yticks, tickFormat: "~g", grid: true, label: "RMS error" },
            marks: [
                Plot.line(before, { x: "b", y: "r", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.line(curve, { x: "b", y: "round", stroke: "#b45b1b", strokeWidth: 2 }),
                Plot.line(curve, { x: "b", y: "floor", stroke: "#b45b1b", strokeWidth: 1.5, strokeDasharray: "6,3" }),
                Plot.dot(mc, { x: "b", y: "r", fill: "#222222", r: 2.5 }),
                Plot.dot([now], { x: "b", y: "r", fill: "#b45b1b", stroke: "#222222", r: 6 }),
            ],
        })
        """,
        variables={"curve": _curve, "before": _before, "mc": _mc, "now": {"b": _bins, "r": rms_round},
                   "yticks": decade_ticks(min(_all), max(_all))},
        width=500,
        height=300,
    )
    mo.vstack(
        [
            tokens,
            mo.hstack([_error_plot, _law_plot], justify="start", gap=1, wrap=True),
            mo.md(
                rf"""
                $\Delta = {_range:.2f}/({_bins} - 1) = {delta:.5f}$. The value $x = {_x:.3f}$ gets token {_token}.
                Its decoded value is ${_decoded:.5f}$, so the error is ${_decoded - _x:+.5f}$.
                The RMS error is $\Delta/\sqrt{{12}} = {rms_round:.5f}$. A Monte Carlo run of {_n_mc:,} values gives ${rms_mc:.5f}$.
                Left: the error near $x$, one orange tooth for each bin. Purple dots mark the decoded values, teal marks your $x$.
                Solid dark gray lines mark $\pm\Delta/2$. Dotted orange lines mark $\pm\Delta/\sqrt{{12}}$.
                Right: the RMS error against $B$. Solid orange: rounding. Dashed orange: the floor rule of RT-1.
                Black dots are Monte Carlo runs. The large dot marks your $B$.
                While you drag the range, the dashed gray line shows the curve from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return delta, floor_bias, rms_floor, rms_mc, rms_round


@app.cell(hide_code=True)
def _(delta, floor_bias, mo, rms_floor, rms_mc):
    _oxe = oxe_roll_tokens()
    _runs = " and ".join(f"{_lo} to {_hi}" for _lo, _hi in _oxe["runs"])
    mo.md(rf"""
    **Analogy.** A ruler has a mark every $\Delta$. You write down the nearest mark, never the exact length.
    Your reading is off by at most half a mark spacing.

    **Do.** Predict first, then drag to check:

    1. Drag $x$ slowly to the right. Where does the error jump, and by how much?
    2. Halve $B$ from 256 to 128. What happens to the RMS error?
    3. Press Reset, then set the range to about 6.28, the span from $-\pi$ to $\pi$. What is the RMS error in radians?

    **Observe.** The Monte Carlo RMS error is ${rms_mc / delta:.3f}\,\Delta$.
    The formula gives $\Delta/\sqrt{{12}} = {rms_error_formula(1.0):.3f}\,\Delta$ for every $B$ and range.
    The floor rule of RT-1 has the RMS error $\Delta/\sqrt{{3}} = {rms_floor:.5f}$, twice the RMS error of rounding.
    Its mean error is $-\Delta/2 = {-delta / 2:.5f}$. The Monte Carlo run of the floor rule gives ${floor_bias:.5f}$.
    Real data can leave bins empty.
    Action dimension {_oxe["dim"]} of the UTokyo xArm data uses only {_oxe["used"]} of its {_oxe["bins"]} bins.
    Lesson B of `vla/README.md` names it a roll angle near $\pm\pi$. Its values crowd into tokens {_runs}.
    Source: `vla/figures/oxe/oxe_action_tokens.json`, written by `vla/tools/oxe_action_tokens.py`.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. The DCT: a chunk as a sum of cosines

    A robot at 50 Hz sends 50 actions per second for each joint.
    Neighbouring actions are almost equal, so each new bin token adds little information.
    The FAST paper shows that this added information approaches zero as the control rate grows.
    The discrete cosine transform (DCT) writes a chunk $x_0, \dots, x_{N-1}$ as a sum of $N$ cosines.
    Cosine $k$ makes $k$ half waves over the chunk.
    $X_k$ multiplies the chunk step by step with cosine $k$ and adds up the products.
    So $X_k$ is large when the chunk looks like cosine $k$.
    The energy $\sum_n x_n^2$ splits over the cosines: $X_0^2/N$ for $k = 0$, and $2X_k^2/N$ for the others.
    The test chunk below is a cosine with $f$ half waves, plus noise $\sigma\,\varepsilon_n$.
    Each $\varepsilon_n$ is standard normal noise with a fixed seed. A drag of $\sigma$ only scales the same noise.
    Sources: Ahmed, Natarajan and Rao 1974, *IEEE Trans. Computers*; Strang 1999, *SIAM Review*, the DCT-2.
    Pertsch et al. 2025, *FAST*, arXiv 2501.09747, section IV, for the added information.
    """)
    return


@app.cell(hide_code=True)
def _(DATA, MODEL, TangleLatex, UNCERTAINTY, mo):
    dct_formula = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x_n &= \cos\big(\tfrac{\pi}{N}(n + \tfrac12)\,\note{ff}{\tangle{f}}\big)"
                r" + \note{ss}{\tangle{sigma}}\,\varepsilon_n \\"
                r"X_k &= \sum_{n=0}^{N-1} x_n \cos\big(\tfrac{\pi}{N}(n + \tfrac12)\,k\big) \\"
                r"k &= \note{kk}{\tangle{k}}, \qquad N = \note{nn}{\tangle{N}}"
                r"\end{aligned}"
            ),
            parameters={
                "f": {"value": 2.4, "min_value": 0.0, "max_value": 15.0, "step": 0.1, "digits": 1, "color": DATA},
                "sigma": {"value": 0.0, "min_value": 0.0, "max_value": 1.0, "step": 0.01, "digits": 2,
                          "color": UNCERTAINTY},
                "k": {"value": 3, "min_value": 0, "max_value": 15, "step": 1, "digits": 0, "color": MODEL},
                "N": {"value": 32, "min_value": 16, "max_value": 64, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "ff": "half waves of the test motion",
                "ss": "noise: jitter on each action",
                "kk": "frequency index: half waves of cosine k",
                "nn": "chunk length: actions per dimension",
            },
            theme="light",
        )
    )
    return (dct_formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, dct_formula, mo):
    _v, _v0 = dct_formula.values, dct_formula.committed_values
    n_chunk, k_now = int(round(_v["N"])), int(round(_v["k"]))
    chunk = wave_chunk(n_chunk, _v["f"], _v["sigma"])
    spectrum = dct2(chunk)
    _cos = cosine_basis(n_chunk, k_now)
    _fine = np.linspace(-0.5, n_chunk - 0.5, 400)
    _rows = [{"n": n, "x": float(a), "p": float(a * c)} for n, (a, c) in enumerate(zip(chunk, _cos))]
    _wave = [{"t": float(t), "c": float(c)} for t, c in zip(_fine, cosine_basis(n_chunk, k_now, _fine))]
    _chunk_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "step n" },
            y: { grid: true, label: "value" },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleX(rows, { x: "n", y1: 0, y2: "p", stroke: "#888888", strokeWidth: 3 }),
                Plot.line(wave, { x: "t", y: "c", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.line(rows, { x: "n", y: "x", stroke: "#147a68", strokeOpacity: 0.45 }),
                Plot.dot(rows, { x: "n", y: "x", fill: "#147a68", r: 3 }),
            ],
        })
        """,
        variables={"rows": _rows, "wave": _wave},
        width=500,
        height=300,
    )
    # The spectrum from before the drag (committed_values): drawn only while a drag of N, f or sigma moves it.
    _moved = any(_v0[p] != _v[p] for p in ("N", "f", "sigma"))
    _before = dct2(wave_chunk(int(round(_v0["N"])), _v0["f"], _v0["sigma"])) if _moved else []
    _spectrum_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "frequency k" },
            y: { grid: true, label: "X_k" },
            marks: [
                Plot.ruleY([0]),
                Plot.ruleX(spec, { x: "k", y1: 0, y2: "X", stroke: "#444444", strokeWidth: 3 }),
                Plot.line(before, { x: "k", y: "X", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.ruleX(sel, { x: "k", y1: 0, y2: "X", stroke: "#6f5cbd", strokeWidth: 5 }),
                Plot.dot(sel, { x: "k", y: "X", fill: "#6f5cbd", r: 4.5 }),
            ],
        })
        """,
        variables={
            "spec": [{"k": i, "X": float(v)} for i, v in enumerate(spectrum)],
            "before": [{"k": i, "X": float(v)} for i, v in enumerate(_before)],
            "sel": [{"k": k_now, "X": float(spectrum[k_now])}],
        },
        width=500,
        height=300,
    )
    mo.vstack(
        [
            dct_formula,
            mo.hstack([_chunk_plot, _spectrum_plot], justify="start", gap=1, wrap=True),
            mo.md(
                rf"""
                Left: the chunk $x_n$ (teal), cosine $k$ (purple) and the products $x_n \cos(\dots)$ (gray bars).
                $X_{{{k_now}}}$ is the sum of the gray bars: ${display_value(spectrum[k_now]):.3f}$.
                Right: all coefficients $X_0, \dots, X_{{{n_chunk - 1}}}$, with $k$ in purple.
                While you drag, the dashed gray line shows them from before the drag.
                """
            ),
        ],
        gap=0.6,
    )
    return chunk, k_now, n_chunk, spectrum


@app.cell(hide_code=True)
def _(chunk, dct_formula, k_now, mo, n_chunk, spectrum):
    _share = 0.99
    _m = coefficients_for_energy(chunk, _share)
    _rebuild = float(np.max(np.abs(idct2(spectrum) - chunk)))
    _sd = coefficient_noise_sd(n_chunk, k_now, dct_formula.values["sigma"])
    _sd_formula = r"\sigma\sqrt{N}" if k_now == 0 else r"\sigma\sqrt{N/2}"
    _largest = (f"the largest of the {n_chunk} coefficients holds" if _m == 1
                else f"the largest {_m} of {n_chunk} coefficients hold")
    mo.md(rf"""
    **Analogy.** An audio equalizer splits a song into bass, middle and treble.
    The DCT does the same for an action chunk. A smooth arm motion is almost all bass: low $k$.

    **Do.** Predict first, then drag to check:

    1. Set $f$ equal to $k$. What is $X_k$, and what happens to the other coefficients?
    2. Keep $f = 3$ and drag $k$ to 4. What is $X_4$?
    3. Raise $\sigma$ to 0.3. How many coefficients hold {_share * 100:.0f} % of the energy now?

    **Observe.** Now $X_{{{k_now}}} = {display_value(spectrum[k_now]):.3f}$.
    The noise $\sigma\,\varepsilon_n$ adds a random term to it, with standard deviation ${_sd_formula} = {_sd:.3f}$.
    Ranked by their energy terms, {_largest} {_share * 100:.0f} % of the energy.
    The inverse DCT rebuilds the chunk to within {_rebuild:.0e}. The DCT loses nothing: it only changes the coordinates.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. FAST: round the cosine coefficients, not the actions

    FAST maps the 1st and 99th percentile of each action dimension to $-1$ and $1$.
    Then it takes the orthonormal DCT of the chunk: $C_0 = X_0/\sqrt{N}$ and $C_k = \sqrt{2/N}\,X_k$.
    FAST rounds $s \cdot C_k$ to integers $q_k$.
    A smooth chunk has many tiny $C_k$, so most $q_k$ are 0.
    Byte-pair encoding then packs the integers, and the runs of zeros, into few tokens.
    The test chunk below is a minimum-jerk reach with a small wave. Its noise $\sigma\,\varepsilon_n$ is seeded, as in section 2.
    Sources: Pertsch et al. 2025, *FAST*, arXiv 2501.09747, section V-B and Algorithm 1.
    The paper does not state the normalization of the DCT.
    The official FAST code uses the orthonormal DCT and rounds $s \cdot C_k$.
    See Hugging Face `physical-intelligence/fast`, revision `ec4d7aa7`, `processing_action_tokenizer.py`, lines 52 and 53.
    The minimum-jerk profile $10t^3 - 15t^4 + 6t^5$ is from Flash and Hogan 1985, *J. Neuroscience*.
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, TangleLatex, UNCERTAINTY, WEIGHT, mo):
    fast = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"q_k &= \operatorname{round}\big(\note{sc}{\tangle{s}} \cdot C_k\big),"
                r" \qquad C = \operatorname{DCT}_{\text{ortho}}(x) \\"
                r"x_n &= \text{reach}(n) + \note{ns}{\tangle{sigma}}\,\varepsilon_n,"
                r" \qquad N = \note{nn}{\tangle{N}} \\"
                r"\text{RMS error} &\le 1 / (2 \cdot \tangle{s})"
                r"\end{aligned}"
            ),
            parameters={
                "s": {"value": 10.0, "min_value": 1.0, "max_value": 100.0, "step": 0.5, "digits": 1, "color": WEIGHT},
                "sigma": {"value": 0.0, "min_value": 0.0, "max_value": 0.1, "step": 0.002, "digits": 3,
                          "color": UNCERTAINTY},
                "N": {"value": 50, "min_value": 10, "max_value": 100, "step": 1, "digits": 0, "color": MODEL},
            },
            notes={
                "sc": {"text": "scale: one integer step is 1/s", "side": "top"},
                "ns": {"text": "noise: jitter on each action", "side": "bottom"},
                "nn": {"text": "chunk length: actions per dimension", "side": "bottom"},
            },
            theme="light",
        )
    )
    return (fast,)


@app.cell(hide_code=True)
def _(ObservablePlot, fast, mo):
    _v, _v0 = fast.values, fast.committed_values
    n_fast, _s = int(round(_v["N"])), _v["s"]
    _x = reach_chunk(n_fast, _v["sigma"])
    _q, _decoded = fast_round_trip(_x, _s)
    _c = dct_ortho(_x)
    nonzero = int(np.count_nonzero(_q))
    rms_time = rms(_decoded - _x)
    rms_coef = rms(_q / _s - _c)
    # The decode from before the drag (committed_values): drawn only while a drag of N, sigma or s moves it.
    _moved = any(_v0[p] != _v[p] for p in ("N", "sigma", "s"))
    _decoded0 = fast_round_trip(reach_chunk(int(round(_v0["N"])), _v0["sigma"]), _v0["s"])[1] if _moved else []
    _time_plot = ObservablePlot(
        """
        Plot.plot({
            width, height,
            x: { label: "step n" },
            y: { grid: true, label: "action (normalized)" },
            marks: [
                Plot.line(before, { x: "n", y: "y", stroke: "#888888", strokeDasharray: "4,4" }),
                Plot.dot(rows, { x: "n", y: "x", fill: "#147a68", r: 2.5 }),
                Plot.line(rows, { x: "n", y: "xh", stroke: "#246bce", strokeWidth: 2 }),
            ],
        })
        """,
        variables={
            "rows": [{"n": n, "x": float(a), "xh": float(b)} for n, (a, b) in enumerate(zip(_x, _decoded))],
            "before": [{"n": n, "y": float(b)} for n, b in enumerate(_decoded0)],
        },
        width=500,
        height=300,
    )
    # Log axis from the decade below the smallest coefficient (at least 1e-6) to twice the largest coefficient or
    # threshold. The bottom stays at or below 1/(4s), so the threshold line 1/(2s) is always inside the frame.
    _bottom = min(max(10.0 ** math.floor(math.log10(max(float(np.abs(_c).min()), 1e-12))), 1e-6), 0.25 / _s)
    _mag = np.maximum(np.abs(_c), _bottom)
    _top = float(2.0 * max(_mag.max(), 0.5 / _s))
    _coefficients_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 72,
            x: { label: "frequency k" },
            y: { type: "log", domain: [bottom, top], ticks: yticks, tickFormat: "~g", grid: true, label: "|C_k|" },
            marks: [
                Plot.ruleX(dropped, { x: "k", y1: bottom, y2: "c", stroke: "#bbbbbb" }),
                Plot.dot(dropped, { x: "k", y: "c", fill: "#bbbbbb", r: 2.5 }),
                Plot.ruleX(kept, { x: "k", y1: bottom, y2: "c", stroke: "#147a68", strokeWidth: 2 }),
                Plot.dot(kept, { x: "k", y: "c", fill: "#147a68", r: 3.5 }),
                Plot.ruleY([thr], { stroke: "#a23b78", strokeDasharray: "5,3", strokeWidth: 2 }),
            ],
        })
        """,
        variables={
            "kept": [{"k": k, "c": float(m)} for k, (m, qk) in enumerate(zip(_mag, _q)) if qk != 0],
            "dropped": [{"k": k, "c": float(m)} for k, (m, qk) in enumerate(zip(_mag, _q)) if qk == 0],
            "thr": 0.5 / _s,
            "bottom": _bottom,
            "top": _top,
            "yticks": decade_ticks(_bottom, _top),
        },
        width=500,
        height=300,
    )
    mo.vstack(
        [
            fast,
            mo.hstack([_time_plot, _coefficients_plot], justify="start", gap=1, wrap=True),
            mo.md(
                rf"""
                Left: the test chunk (teal dots) and its FAST decode (blue).
                While you drag, the dashed gray line shows the decode from before the drag.
                Right: $|C_k|$ on a log axis. The magenta line is $1/(2s) = {0.5 / _s:.4f}$.
                Teal coefficients lie above it and round to non-zero integers. Gray coefficients lie below it and round to 0.
                The first integers are $q = ({", ".join(str(int(v)) for v in _q[:8])}, \dots)$.
                """
            ),
        ],
        gap=0.6,
    )
    return n_fast, nonzero, rms_coef, rms_time


@app.cell(hide_code=True)
def _(fast, mo, n_fast, nonzero, rms_coef, rms_time):
    _s = fast.values["s"]
    _even = rms_error_formula(1.0 / _s)
    mo.md(rf"""
    **Analogy.** JPEG compresses photos the same way. It rounds the DCT coefficients of small pixel blocks.
    Most high frequencies of a photo then become 0.

    **Do.** Predict first, then drag to check:

    1. Raise $s$ from 10 to 40. Do you get more or fewer non-zero integers? A larger or a smaller error?
    2. Raise the noise $\sigma$ to 0.05. How many integers are non-zero now? Does the RMS error come near $(1/s)/\sqrt{{12}}$?
    3. Press Reset, then double $N$ from 50 to 100. How many non-zero integers do you get, and how many bin tokens?

    **Observe.** Now {nonzero} of {n_fast} integers are non-zero. The RMS error is ${rms_time:.4f}$ in the chunk.
    Over the coefficients it is ${rms_coef:.4f}$: the orthonormal DCT keeps lengths. The bound is $1/(2s) = {0.5 / _s:.4f}$.
    {n_fast - nonzero} of {n_fast} coefficients lie below $1/(2s)$ and round to 0, so their error is $|C_k|$ itself.
    If each error spread evenly over one step $1/s$, section 1 would give $(1/s)/\sqrt{{12}} = {_even:.4f}$.
    The measured RMS error is {rms_time / _even:.2f} times that value.
    A bin tokenizer with the same RMS error needs about {bins_for_rms(rms_time):.0f} bins, and still {n_fast} tokens.
    FAST then packs the integers with byte-pair encoding. Lesson B in `vla/README.md` counts those tokens on xArm data.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the RMS error of one bin": mo.md(r"""
            Pick $x$ at a random place inside one bin. The error $e = \hat x - x$ then spreads evenly over $[-\Delta/2, \Delta/2]$.
            Its density is $1/\Delta$, so

            $$\mathbb{E}[e^2] = \frac{1}{\Delta}\int_{-\Delta/2}^{\Delta/2} e^2\,de
              = \frac{1}{\Delta}\cdot\frac{2}{3}\Big(\frac{\Delta}{2}\Big)^3 = \frac{\Delta^2}{12}.$$

            The square root is the RMS error $\Delta/\sqrt{12}$.
            The two end bins of the range are half bins. Their error spreads over $[-\Delta/2, 0]$ or $[0, \Delta/2]$, with the same mean square.
            $\Delta = \text{range}/(B-1)$, so doubling $B$ divides $\Delta$ and the RMS error by $(2B-1)/(B-1)$, close to 2.
            RT-1 floors, so its error spreads over $[-\Delta, 0]$. Then $\mathbb{E}[e^2] = \Delta^2/3$ and $\mathbb{E}[e] = -\Delta/2$.
            The RMS error of the floor rule is $\Delta/\sqrt{3}$, twice $\Delta/\sqrt{12}$.
            The tests `test_rms_error_matches_a_grid_integral`, `test_rms_error_matches_monte_carlo` and `test_floor_rule_doubles_the_rms_error` check this.
            """),
            "Derivation: the cosines are orthogonal, so the inverse works": mo.md(r"""
            Write $c_k(n) = \cos\big(\tfrac{\pi}{N}(n + \tfrac12)k\big)$. A product of two cosines is a sum of two cosines:
            $c_k c_m = \tfrac12\,(c_{k-m} + c_{k+m})$.
            With $\theta = \pi j/N$, the geometric sum is

            $$\sum_{n=0}^{N-1} e^{i\theta(n + 1/2)} = \frac{i\,\big(1 - (-1)^j\big)}{2\sin(\theta/2)}.$$

            This sum is purely imaginary, so $\sum_n c_j(n) = 0$ for $1 \le j \le 2N-1$. It follows that

            $$\sum_{n=0}^{N-1} c_k(n)\,c_m(n) = \begin{cases} N & k = m = 0 \\ N/2 & k = m \ge 1 \\ 0 & k \ne m. \end{cases}$$

            So with $\sigma = 0$ and $f = k$, the chunk is $c_k$, and $X_k = c_k \cdot c_k$ is $N/2$, or $N$ for $k = 0$.
            The noise adds $\sigma \sum_n \varepsilon_n c_k(n)$ to $X_k$. This term has the variance $\sigma^2\, c_k \cdot c_k$.
            The $N$ vectors $c_k$ are orthogonal and not zero, so they form a basis of $\mathbb{R}^N$.
            Write $x = \sum_k a_k c_k$ and take the dot product with $c_m$: $X_m = a_m\, c_m \cdot c_m$.
            So $a_0 = X_0/N$, and $a_m = 2X_m/N$ for $m \ge 1$:

            $$x_n = \frac{X_0}{N} + \frac{2}{N}\sum_{k=1}^{N-1} X_k\,c_k(n).$$

            Strang 1999 calls this the direct proof by inner products. He proves the orthogonality another way.
            His proof: the cosines are eigenvectors of a symmetric second-difference matrix.
            The tests `test_cosines_are_orthogonal` and `test_inverse_dct_rebuilds_the_chunk` check this.
            `test_noise_term_has_the_predicted_spread` checks the noise term with a Monte Carlo run.
            `test_dct_matches_the_fft_route` checks $X_k$ against the FFT of the mirrored chunk (Makhoul 1980).
            """),
            "Derivation: the error of FAST": mo.md(r"""
            Write the orthonormal DCT as a matrix: $C = Mx$. Row $k$ of $M$ is $c_k$ times $\sqrt{1/N}$ or $\sqrt{2/N}$.
            The orthogonality above gives $M M^\top = I$. $M$ is square, so $M^\top = M^{-1}$, and also $M^\top M = I$.
            $M$ can turn or mirror a vector, but it never changes its length.
            FAST decodes the coefficients $\hat C = q/s$ to the chunk $\hat x = M^\top \hat C$, so

            $$\lVert \hat x - x \rVert = \lVert M^\top(\hat C - C) \rVert = \lVert \hat C - C \rVert.$$

            The RMS error of the chunk therefore equals the RMS error of the coefficients.
            Rounding $s \cdot C_k$ to an integer moves $C_k$ by at most $1/(2s)$. So the RMS error is at most $1/(2s)$.
            A coefficient below $1/(2s)$ rounds to 0, so its error is $|C_k|$ itself.
            Noise spreads the coefficients over many integer steps. Each error then spreads evenly over one step $1/s$.
            The RMS error comes near $(1/s)/\sqrt{12}$, as in section 1 and Bennett 1948.
            `test_fast_error_is_the_same_in_both_domains` checks the bound for smooth and noisy chunks.
            `test_noisy_coefficients_round_like_uniform_errors` checks the even spread for noisy chunks.
            `test_largest_coefficients_hold_the_energy_share` checks the energy count of section 2 in the time domain.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _n, _sigma = 100, 0.05
    _target = rms_error_formula(bin_width(2.0, 256))
    _s = 0.5 / _target
    _x = reach_chunk(_n, 0.0)
    _q, _decoded = fast_round_trip(_x, _s)
    _q_noisy = fast_round_trip(reach_chunk(_n, _sigma), _s)[0]
    _rms10 = rms(fast_round_trip(_x, 10.0)[1] - _x)
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A joint sends the smooth reach of section 3 as one chunk of 100 actions in $[-1, 1]$.
            You want at most the RMS error of 256 bins. Which $s$ guarantees it?
            Explain to a friend why FAST then needs few integers for this reach, but many for a noisy one.
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(rf"""
            256 bins give $\Delta = 2/255$ and an RMS error of $\Delta/\sqrt{{12}} = {_target:.5f}$, with {_n} tokens: one for each action.
            Section 3 gives the bound RMS error $\le 1/(2s)$. So $s = 1/(2 \cdot {_target:.5f}) = {_s:.0f}$ guarantees the same error.
            At that $s$, only {np.count_nonzero(_q)} of the {_n} integers are non-zero, and the RMS error is even lower: ${rms(_decoded - _x):.5f}$.
            A smooth reach puts its energy into a few low-frequency cosines. The other coefficients lie below $1/(2s)$ and round to 0.
            Byte-pair encoding then packs the integers and the runs of zeros into few tokens.
            Noise spreads over all coefficients. With $M$ of the last derivation, the noise of $C = Mx$ has the covariance $\sigma^2 M M^\top = \sigma^2 I$.
            So with $\sigma = {_sigma}$, each $C_k$ carries noise with the standard deviation {_sigma}, far above $1/(2s) = {0.5 / _s:.5f}$.
            At the same $s$, {np.count_nonzero(_q_noisy)} of the {_n} integers are then non-zero: almost one for each action.
            The FAST paper uses $s = 10$ (section V-B). For this reach, that gives an RMS error of ${_rms10:.4f}$.
            Bins reach that error with only about {bins_for_rms(_rms10):.0f} bins.
            """)}),
            mo.md(r"""
            **Gap check.** If the error of 256 bins did not come, reread section 1 and the first derivation.
            If the scale or the few integers did not come, reread sections 2 and 3 and the last derivation.
            Then read FAST (Pertsch et al. 2025, arXiv 2501.09747), sections IV and V-B, and Strang 1999 on the DCT.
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
