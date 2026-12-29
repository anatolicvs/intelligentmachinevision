"""Tests of vla/vla_lab/open_loop_eval.py and of the tables of vla/tools/openpi_real_frames.py (lesson D, part 2).

No model, no GPU and no dataset: synthetic chunks only.
Run from the repository root:
  pixi run --frozen python -m pytest -q vla/tests/test_open_loop_eval.py
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

VLA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLA))
from vla_lab import open_loop_eval as ole  # noqa: E402


def load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, VLA / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---- frame sampling and baselines
def test_sample_frames_stays_inside_the_episode_and_is_evenly_spaced():
    frames = ole.sample_frames(n_frames=100, horizon=15, per_episode=8)
    assert len(frames) == 8 and frames == sorted(frames)
    assert frames[0] == 1 and frames[-1] == 85           # 1 <= t and t + 15 <= 100
    assert max(np.diff(frames)) - min(np.diff(frames)) <= 1


def test_sample_frames_handles_short_episodes():
    assert ole.sample_frames(15, 15, 8) == []            # no frame has an action before it and a full chunk after it
    assert ole.sample_frames(16, 15, 8) == [1]
    assert ole.sample_frames(18, 15, 8) == [1, 2, 3]     # fewer valid frames than requested: no duplicates
    assert ole.sample_frames(100, 15, 0) == []


def test_recorded_chunk_and_baselines():
    actions = np.arange(40 * 8, dtype=float).reshape(40, 8)
    chunk = ole.recorded_chunk(actions, 10, 15)
    assert chunk.shape == (15, 8) and np.array_equal(chunk[0], actions[10]) and np.array_equal(chunk[-1], actions[24])
    with pytest.raises(ValueError):
        ole.recorded_chunk(actions, 30, 15)
    assert not ole.baseline_zero(15, 8).any()
    repeat = ole.baseline_repeat_last(actions, 10, 15)
    assert repeat.shape == (15, 8) and np.array_equal(repeat, np.tile(actions[9], (15, 1)))
    with pytest.raises(ValueError):
        ole.baseline_repeat_last(actions, 0, 15)


def test_repeat_last_is_exact_for_a_constant_action_and_zero_is_not():
    actions = np.tile(np.array([0.3, -0.2, 0, 0, 0, 0, 0.1, 1.0]), (50, 1))
    recorded = ole.recorded_chunk(actions, 5, 15)
    assert ole.abs_error(ole.baseline_repeat_last(actions, 5, 15), recorded).max() == 0.0
    assert ole.abs_error(ole.baseline_zero(15, 8), recorded)[:, ole.GRIPPER].mean() == pytest.approx(1.0)


# ---- the wrong-instruction control
def test_wrong_instruction_is_never_the_same_text():
    texts = ["Open the drawer", "open the  drawer", "Close the drawer", "Pick up the cup", "Pick up the cup"]
    wrong = ole.wrong_instruction_index(texts)
    assert len(wrong) == len(texts)
    for i, j in enumerate(wrong):
        assert " ".join(texts[i].lower().split()) != " ".join(texts[j].lower().split())
    assert wrong[0] == 2 and wrong[1] == 2               # episode 1 has the same text as episode 0: skipped
    assert wrong[4] == 0                                 # cyclic


def test_wrong_instruction_needs_two_different_texts():
    with pytest.raises(ValueError):
        ole.wrong_instruction_index(["Open the drawer", "open the drawer"])


# ---- the idle rule of openpi
def brute_force_mask(v: np.ndarray, min_idle: int = 7, min_keep: int = 16, cut: int = 10) -> np.ndarray:
    """The same rule, written with plain loops, as an independent check."""
    n = len(v)
    idle = [False] + [bool(np.all(np.abs(v[i] - v[i - 1]) < 1e-3)) for i in range(1, n)]
    keep = [True] * n
    i = 0
    while i < n:
        if idle[i]:
            j = i
            while j < n and idle[j]:
                j += 1
            if j - i >= min_idle:
                keep[i:j] = [False] * (j - i)
            i = j
        else:
            i += 1
    out = [False] * n
    i = 0
    while i < n:
        if keep[i]:
            j = i
            while j < n and keep[j]:
                j += 1
            if j - i >= min_keep:
                for k in range(i, max(i, j - cut)):
                    out[k] = True
            i = j
        else:
            i += 1
    return np.array(out)


def test_idle_rule_on_a_hand_made_episode():
    rng = np.random.default_rng(0)
    moving = lambda n: rng.uniform(-1, 1, (n, 7))  # noqa: E731
    still = lambda n: np.zeros((n, 7))             # noqa: E731
    # 40 moving, 12 still, 12 moving (too short to keep), 9 still, 30 moving, 4 still (too short to drop), 20 moving
    v = np.concatenate([moving(40), still(12), moving(12), still(9), moving(30), still(4), moving(20)])
    mask = ole.droid_nonidle_mask(v)
    # A still run starts to count as idle at its second step: the first still step differs from the motion before it.
    assert len(v) == 127
    assert mask[:31].all() and not mask[31:73].any()      # run 0..40 (40 moving + 1 still), last 10 cut; short run dropped
    assert mask[73:117].all() and not mask[117:].any()    # one run 73..126 (the 4 still steps stay inside), last 10 cut
    assert np.array_equal(mask, brute_force_mask(v))


def test_idle_rule_matches_the_brute_force_version_on_random_episodes():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = int(rng.integers(1, 200))
        v = rng.uniform(-1, 1, (n, 7))
        for _ in range(int(rng.integers(0, 6))):          # paste still stretches
            a = int(rng.integers(0, n))
            v[a:a + int(rng.integers(1, 30))] = v[a]
        assert np.array_equal(ole.droid_nonidle_mask(v), brute_force_mask(v))
    assert ole.droid_nonidle_mask(np.zeros((0, 7))).shape == (0,)


# ---- errors
def test_abs_error_and_gripper_agreement():
    recorded = np.zeros((15, 8))
    recorded[8:, ole.GRIPPER] = 1.0
    predicted = recorded.copy()
    predicted[:, 0] = 0.25
    predicted[6:, ole.GRIPPER] = 0.9                      # closes 2 steps early
    error = ole.abs_error(predicted, recorded)
    assert error.shape == (15, 8) and error[:, 0].mean() == pytest.approx(0.25)
    assert ole.gripper_agreement(predicted, recorded) == pytest.approx(13 / 15)
    with pytest.raises(ValueError):
        ole.abs_error(predicted[:10], recorded)


def test_episode_means_groups_by_episode():
    ids, means = ole.episode_means(np.array([[1.0, 2.0], [3.0, 4.0], [10.0, 20.0]]), np.array([7, 7, 3]))
    assert ids.tolist() == [3, 7]
    assert np.allclose(means, [[10.0, 20.0], [2.0, 3.0]])


# ---- the interval over episodes
def test_bootstrap_interval_brackets_the_mean_and_keeps_the_shape():
    x = np.random.default_rng(0).normal(0.1, 0.05, (40, 8))
    ci = ole.bootstrap_ci(x, resamples=2000)
    assert ci["episodes"] == 40 and len(ci["mean"]) == 8
    assert np.allclose(ci["mean"], x.mean(axis=0))
    assert np.all(np.array(ci["low"]) < np.array(ci["mean"])) and np.all(np.array(ci["mean"]) < np.array(ci["high"]))
    one = ole.bootstrap_ci(x[:, 0], resamples=2000)
    assert isinstance(one["mean"], float) and one["low"] < one["mean"] < one["high"]
    with pytest.raises(ValueError):
        ole.bootstrap_ci(x[:1])


def test_bootstrap_interval_is_close_to_the_t_interval_and_covers_the_truth():
    from scipy import stats

    rng = np.random.default_rng(2)
    covered, ratio = 0, []
    for trial in range(300):
        x = rng.normal(0.2, 0.08, 40)
        ci = ole.bootstrap_ci(x, resamples=1000, seed=trial)
        covered += ci["low"] <= 0.2 <= ci["high"]
        half = stats.t.ppf(0.975, 39) * x.std(ddof=1) / np.sqrt(40)
        ratio.append((ci["high"] - ci["low"]) / (2 * half))
    assert 0.90 <= covered / 300 <= 0.99                  # nominal 95 %; the percentile bootstrap is a little narrow
    assert 0.90 <= float(np.mean(ratio)) <= 1.02


def test_paired_difference_finds_a_small_shift_that_the_spread_between_episodes_hides():
    rng = np.random.default_rng(3)
    base = rng.normal(0.2, 0.08, 40)                      # episodes differ a lot
    shifted = base + 0.01 + rng.normal(0, 0.005, 40)      # the control is 0.01 worse in every episode
    paired = ole.paired_difference(shifted, base, resamples=2000)
    assert paired["distinguishable"] and paired["low"] > 0 and paired["mean"] == pytest.approx(0.01, abs=0.003)
    a, b = ole.bootstrap_ci(shifted, resamples=2000), ole.bootstrap_ci(base, resamples=2000)
    assert a["low"] < b["high"]                           # the two separate intervals overlap: pairing is what finds it
    same = ole.paired_difference(base + rng.normal(0, 0.005, 40), base, resamples=2000)
    assert not same["distinguishable"]
    with pytest.raises(ValueError):
        ole.paired_difference(base, base[:10])


# ---- the tables and the figure of the tool
def synthetic_arrays(episodes: int = 12, frames: int = 5, horizon: int = 15, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = episodes * frames
    recorded = rng.uniform(-0.5, 0.5, (n, horizon, 8))
    recorded[:, :, 7] = (rng.uniform(size=(n, horizon)) > 0.5).astype(float)
    noise = lambda scale: rng.normal(0, scale, recorded.shape)  # noqa: E731
    arrays = {
        "recorded": recorded,
        "real": recorded + noise(0.02),
        "real_second_sample": recorded + noise(0.02),
        "noise_images": recorded + noise(0.20),
        "wrong_instruction": recorded + noise(0.05),
        "zero_action": np.zeros_like(recorded),
        "repeat_last_action": np.repeat(recorded[:, :1], horizon, axis=1),
    }
    rows = [{"episode": 100 + e, "frame": f, "kept_by_idle_rule": f % 2 == 0} for e in range(episodes) for f in range(frames)]
    return arrays, rows


def test_summarize_orders_the_conditions_and_reports_paired_differences():
    tool = load_tool("openpi_real_frames")
    arrays, rows = synthetic_arrays()
    result = tool.summarize(arrays, rows, horizon=15, resamples=500)
    cond = result["conditions"]
    assert result["episodes_used"] == 12 and result["frames_used"] == 60 and result["frames_kept_by_idle_rule"] == 36
    assert set(cond) == {*tool.MODEL_RUNS, *tool.BASELINES}
    assert cond["real"]["joint_mae"]["mean"] < cond["wrong_instruction"]["joint_mae"]["mean"] < cond["noise_images"]["joint_mae"]["mean"]
    # zero action: its joint error is the mean absolute recorded joint velocity
    assert cond["zero_action"]["joint_mae"]["mean"] == pytest.approx(np.abs(arrays["recorded"][:, :, :7]).mean(), rel=1e-9)
    assert len(cond["real"]["mae_per_dimension"]["mean"]) == 8 and len(cond["real"]["joint_mae_per_step"]) == 15
    assert cond["repeat_last_action"]["joint_mae_per_step"][0] == 0.0     # step 1 of that synthetic baseline is the recorded action
    assert "joint_mae_first_8_steps" in cond["real"] and "joint_mae_frames_kept_by_idle_rule" in cond["real"]
    paired = result["paired_differences"]
    assert paired["noise_images_minus_real"]["joint_mae"]["distinguishable"]
    assert paired["noise_images_minus_real"]["joint_mae"]["low"] > 0
    assert not paired["real_second_sample_minus_real"]["joint_mae"]["distinguishable"]
    assert result["prediction_distance_joint"]["real_to_noise_images"]["mean"] > result["prediction_distance_joint"]["real_to_second_sample"]["mean"]
    json.dumps(result)                                                     # every value is plain JSON


def test_a_perfect_policy_has_zero_error_and_full_gripper_agreement():
    tool = load_tool("openpi_real_frames")
    arrays, rows = synthetic_arrays(seed=1)
    arrays["real"] = arrays["recorded"].copy()
    cond = tool.summarize(arrays, rows, horizon=15, resamples=200)["conditions"]
    assert cond["real"]["joint_mae"]["mean"] == 0.0 and cond["real"]["gripper_mae"]["mean"] == 0.0
    assert cond["real"]["gripper_agreement"]["mean"] == 1.0
    assert cond["zero_action"]["gripper_agreement"]["mean"] == pytest.approx(1.0 - arrays["recorded"][:, :, 7].mean(), abs=1e-9)


def test_plot_writes_a_figure(tmp_path):
    tool = load_tool("openpi_real_frames")
    arrays, rows = synthetic_arrays()
    result = tool.summarize(arrays, rows, horizon=15, resamples=200)
    result["policy"] = {"config": "synthetic"}
    tool.plot(result, tmp_path / "figure.png")
    assert (tmp_path / "figure.png").stat().st_size > 20_000
