"""Tests of vla/tools/libero_eval_report.py and of the pure helpers of vla/tools/libero_eval_client.py (lesson E).

Run from the repository root:
  pixi run --frozen python -m pytest -q vla/tests/test_libero_eval_report.py
No GPU, no LIBERO: the episode lines are synthetic.
"""

import json
import re
import sys
from pathlib import Path

import pytest
from scipy import stats

VLA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLA))
sys.path.insert(0, str(VLA / "tools"))
import libero_eval_client as client  # noqa: E402
import libero_eval_report as report  # noqa: E402
import libero_video_sheet as video_sheet  # noqa: E402
from vla_lab import benchmark_stats as bs  # noqa: E402

OPENPI_MAIN = VLA.parent / "third_party" / "openpi" / "examples" / "libero" / "main.py"
OPENPI_README = VLA.parent / "third_party" / "openpi" / "examples" / "libero" / "README.md"


def episodes(suite, failures, trials=50, tasks=10, seed=7):
    """Synthetic episode lines: `failures` maps task_id -> number of failed trials (the first trials fail)."""
    return [client.episode_record(suite, task, f"task {task} of {suite}", trial, trial >= failures.get(task, 0),
                                  100 + trial, 5.0, seed, infer_calls=20, infer_ms_mean=80.0, error=None)
            for task in range(tasks) for trial in range(trials)]


def four_suites():
    """Spatial 494/500, Object 500/500, Goal 485/500 (task 3: 40/50), 10: 450/500 (three weak tasks)."""
    return (episodes("libero_spatial", {0: 6}) + episodes("libero_object", {})
            + episodes("libero_goal", {3: 10, 4: 5}) + episodes("libero_10", {1: 20, 2: 20, 9: 10}))


def write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


# ---------------------------------------------------------------------------------------------------------------------
# Episode files
# ---------------------------------------------------------------------------------------------------------------------


def test_client_record_has_the_keys_that_the_report_reads():
    record = client.episode_record("libero_goal", 3, "open the drawer", 7, True, 120, 4.56789, 7, error=None)
    assert tuple(record)[:8] == report.REQUIRED_KEYS
    assert record["seconds"] == 4.568 and record["success"] is True and record["error"] is None


def test_read_episodes_reads_all_files_and_skips_empty_lines(tmp_path):
    a = write(tmp_path / "episodes_a.jsonl", episodes("libero_spatial", {}, trials=2, tasks=3))
    b = tmp_path / "episodes_b.jsonl"
    b.write_text("\n" + json.dumps(client.episode_record("libero_10", 0, "t", 0, False, 520, 20.0, 7)) + "\n\n")
    assert len(report.read_episodes([a, b])) == 7


def test_one_episode_in_two_files_is_an_error(tmp_path):
    """A stopped job and its repeat must not both count: that would give more trials than start states."""
    a = write(tmp_path / "episodes_a.jsonl", episodes("libero_spatial", {}, trials=2, tasks=1))
    b = write(tmp_path / "episodes_b.jsonl", episodes("libero_spatial", {}, trials=1, tasks=1))
    with pytest.raises(ValueError, match="is also in"):
        report.read_episodes([a, b])


def test_a_line_without_a_required_key_is_an_error(tmp_path):
    record = client.episode_record("libero_spatial", 0, "t", 0, True, 100, 5.0, 7)
    del record["success"]
    with pytest.raises(ValueError, match="missing keys"):
        report.read_episodes([write(tmp_path / "episodes_a.jsonl", [record])])


# ---------------------------------------------------------------------------------------------------------------------
# Published numbers
# ---------------------------------------------------------------------------------------------------------------------


def test_published_rates_fit_500_trials_and_give_the_published_average():
    counts = {suite: report.published_successes(rate) for suite, rate in report.PUBLISHED_PERCENT.items()}
    assert counts == {"libero_spatial": 494, "libero_object": 491, "libero_goal": 490, "libero_10": 462}
    assert 100.0 * sum(counts.values()) / 2000 == pytest.approx(report.PUBLISHED_AVERAGE_PERCENT, abs=1e-9)


def test_a_rate_that_does_not_fit_the_trial_count_is_an_error():
    with pytest.raises(ValueError):
        report.published_successes(98.85, 500)  # 494.25 successes
    assert report.published_successes(98.85, 2000) == 1977


@pytest.mark.skipif(not OPENPI_README.exists(), reason="no openpi clone")
def test_published_numbers_are_the_numbers_of_the_openpi_readme():
    row = next(line for line in OPENPI_README.read_text().splitlines() if "30k (finetuned)" in line)
    numbers = [float(cell) for cell in re.findall(r"\|\s*([0-9.]+)", row)]
    assert numbers == [*(report.PUBLISHED_PERCENT[s] for s in report.SUITES), report.PUBLISHED_AVERAGE_PERCENT]


@pytest.mark.skipif(not OPENPI_MAIN.exists(), reason="no openpi clone")
def test_client_protocol_constants_are_the_constants_of_openpi_main():
    text = OPENPI_MAIN.read_text()
    limits = dict(re.findall(r'task_suite_name == "(\w+)":\s*\n\s*max_steps = (\d+)', text))
    assert {suite: int(steps) for suite, steps in limits.items()} == client.MAX_STEPS
    args = client.build_parser().parse_args(["--out", "episodes.jsonl"])
    for upstream, ours in [("resize_size", "resize_size"), ("replan_steps", "replan_steps"), ("num_steps_wait", "num_steps_wait"),
                           ("num_trials_per_task", "trials"), ("seed", "seed")]:
        assert int(re.search(rf"{upstream}: int = (\d+)", text).group(1)) == getattr(args, ours), upstream
    assert "LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]" in text and client.LIBERO_DUMMY_ACTION == [0.0] * 6 + [-1.0]
    assert "LIBERO_ENV_RESOLUTION = 256" in text and client.LIBERO_ENV_RESOLUTION == 256


# ---------------------------------------------------------------------------------------------------------------------
# Rates, intervals, verdicts
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("k,n", [(494, 500), (500, 500), (462, 500), (1937, 2000), (0, 50), (44, 50)])
def test_rate_row_is_the_wilson_interval_of_lesson_a(k, n):
    row = report.rate_row(k, n)
    ref = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    assert (row["successes"], row["trials"], row["rate_percent"]) == (k, n, round(100.0 * k / n, report.DIGITS))
    assert row["low_percent"] == pytest.approx(100.0 * ref.low, abs=1e-4)
    assert row["high_percent"] == pytest.approx(100.0 * ref.high, abs=1e-4)
    # One decimal of the stored value is one decimal of the exact value: no error from rounding two times.
    assert f"{row['low_percent']:.1f}" == f"{100.0 * ref.low:.1f}" and f"{row['high_percent']:.1f}" == f"{100.0 * ref.high:.1f}"


def test_compare_gives_the_verdict_of_lesson_a():
    same = report.compare(492, 500, 494, 500)
    assert same["verdict"] == "not distinguishable" and same["difference_points"] == pytest.approx(-0.4)
    assert same["difference_low_points"] < 0.0 < same["difference_high_points"]
    worse = report.compare(440, 500, 494, 500)
    assert worse["verdict"] == "distinguishable" and worse["difference_high_points"] < 0.0
    better = report.compare(500, 500, 462, 500)
    assert better["verdict"] == "distinguishable" and better["difference_low_points"] > 0.0
    low, high = bs.difference_interval(440, 500, 494, 500)
    assert (worse["difference_low_points"], worse["difference_high_points"]) == (round(100 * low, 4), round(100 * high, 4))


def test_report_counts_suites_tasks_and_average():
    result = report.build_report(four_suites())
    got = {suite: (row["successes"], row["trials"]) for suite, row in result["suites"].items()}
    assert got == {"libero_spatial": (494, 500), "libero_object": (500, 500), "libero_goal": (485, 500), "libero_10": (450, 500)}
    assert list(result["suites"]) == list(report.SUITES)
    assert all(row["complete"] for row in result["suites"].values()) and result["notes"] == []
    average = result["average"]
    assert (average["successes"], average["trials"]) == (1929, 2000)
    assert average["rate_percent"] == average["mean_of_suite_rates_percent"] == 96.45 and average["equal_trials"]
    assert (average["published_successes"], average["published_trials"], average["published_percent"]) == (1937, 2000, 96.85)
    # Spatial equals the published count; Object is 500 against 491; 10 is 450 against 462.
    assert result["suites"]["libero_spatial"]["difference_points"] == 0.0
    assert result["suites"]["libero_spatial"]["verdict"] == "not distinguishable"
    assert result["suites"]["libero_object"]["verdict"] == "distinguishable"
    assert result["seeds"] == [7]


def test_report_counts_the_tasks_under_90_percent():
    result = report.build_report(four_suites())
    # Under 90 %: spatial task 0 (44/50), goal task 3 (40/50), 10 tasks 1 and 2 (30/50), 10 task 9 (40/50).
    assert result["tasks_total"] == 40 and result["tasks_under_90_percent"] == 5
    assert result["suites"]["libero_10"]["tasks_under_90_percent"] == 3
    assert result["suites"]["libero_goal"]["tasks_under_90_percent"] == 1   # 45/50 is 90 %: not under
    # Surely under 90 %: 30/50 (interval up to 72.4 %) and 40/50 (up to 88.8 %). Not 44/50: its interval reaches 94.4 %.
    assert result["tasks_with_interval_under_90_percent"] == 4
    assert bs.wilson_interval(40, 50)[1] < 0.90 < bs.wilson_interval(44, 50)[1]
    assert result["tasks_at_100_percent"] == 34
    task = next(t for t in result["tasks"] if t["suite"] == "libero_10" and t["task_id"] == 1)
    assert (task["successes"], task["trials"], task["rate_percent"]) == (30, 50, 60.0)
    assert task["mean_steps_of_successes"] == pytest.approx(100 + (20 + 49) / 2)


def test_incomplete_suite_is_flagged_and_gives_no_average():
    """Never extrapolate: a suite with 9 tasks, or with unequal trials, is reported as incomplete."""
    cut = episodes("libero_spatial", {}, tasks=9) + episodes("libero_spatial", {}, trials=20)[-20:]
    result = report.build_report(cut + episodes("libero_object", {}))
    assert result["suites"]["libero_spatial"]["complete"] is False
    assert result["suites"]["libero_spatial"]["trials"] == 470
    assert result["suites"]["libero_object"]["complete"] is True
    assert result["average"] is None and len(result["notes"]) == 1
    assert "four_suites" not in result["resolution"]


def test_a_suite_without_a_published_rate_is_named_in_the_notes():
    result = report.build_report(episodes("libero_object", {}) + episodes("libero_90", {0: 1}, trials=2, tasks=3))
    assert list(result["suites"]) == ["libero_object"] and result["tasks_total"] == 13
    assert result["notes"] == ["libero_90: openpi publishes no rate for it; its tasks are in the task table only"]


def test_fewer_trials_in_one_suite_still_compare_with_the_right_counts():
    """If a suite runs with fewer trials, the comparison uses the real trial count, not 500."""
    result = report.build_report(episodes("libero_10", {0: 5}, trials=25))
    row = result["suites"]["libero_10"]
    assert (row["successes"], row["trials"], row["published_trials"], row["complete"]) == (245, 250, 500, True)
    low, high = bs.difference_interval(245, 250, 462, 500)
    assert row["difference_low_points"] == round(100 * low, 4) and row["difference_high_points"] == round(100 * high, 4)
    assert result["average"] is None and result["resolution"] == {}


def test_resolution_uses_the_exact_power_of_lesson_a():
    result = report.build_report(four_suites())
    four = result["resolution"]["four_suites"]
    assert four["trials_each"] == 2000 and four["base_percent"] == 96.85
    assert four["smallest_drop_seen_with_80_percent_power_points"] == pytest.approx(
        100 * bs.smallest_detectable_gap(0.9685, 2000), abs=1e-4)
    assert four["chance_to_see_a_1_point_drop_percent"] == pytest.approx(100 * bs.detection_power(0.9685, 0.9585, 2000), abs=1e-4)
    assert four["false_alarm_percent"] < 6.0
    one = result["resolution"]["one_suite"]
    assert one["smallest_drop_seen_with_80_percent_power_points"] > four["smallest_drop_seen_with_80_percent_power_points"]


def test_runtime_rows_read_the_run_summaries():
    runs = [{"suite": "libero_10", "job": "1", "host": "n", "gpu": "A100", "wall_seconds": 5000, "gpu_peak_total_mib": 9600,
             "gpu_peak_server_mib": 8642, "client_exit_code": 0}]
    result = report.build_report(four_suites(), runs)
    row = result["runtime"]["libero_10"]
    assert row["episodes"] == 500 and row["episode_seconds_sum"] == 2500.0 and row["policy_calls"] == 10000
    assert row["policy_call_ms_median"] == 80.0 and row["jobs"][0]["gpu_peak_server_mib"] == 8642
    assert result["runtime"]["libero_goal"]["jobs"] == []


# ---------------------------------------------------------------------------------------------------------------------
# A repeat with another seed
# ---------------------------------------------------------------------------------------------------------------------


def repeat_suites():
    """The repeat: Spatial 490/500, Object 500/500, Goal 485/500 (other tasks fail), 10: 400/500."""
    return (episodes("libero_spatial", {0: 10}, seed=8) + episodes("libero_object", {}, seed=8)
            + episodes("libero_goal", {5: 15}, seed=8) + episodes("libero_10", {1: 50, 2: 50}, seed=8))


def test_repeat_compares_two_runs_of_ours():
    again = report.repeat_rows(four_suites(), repeat_suites())
    assert again["seeds"] == [8]
    spatial = again["suites"]["libero_spatial"]
    assert (spatial["successes"], spatial["trials"], spatial["first_minus_repeat_points"]) == (490, 500, 0.8)
    assert spatial["first_against_repeat"] == "not distinguishable"
    low, high = bs.difference_interval(494, 500, 490, 500)
    assert (spatial["first_minus_repeat_low_points"], spatial["first_minus_repeat_high_points"]) == (round(100 * low, 4), round(100 * high, 4))
    assert again["suites"]["libero_goal"]["first_minus_repeat_points"] == 0.0
    long = again["suites"]["libero_10"]
    assert (long["successes"], long["first_minus_repeat_points"], long["first_against_repeat"]) == (400, 10.0, "distinguishable")
    assert long["against_published"] == "distinguishable"
    average = again["average"]
    assert (average["successes"], average["trials"], average["first_minus_repeat_points"]) == (1875, 2000, 2.7)
    assert average["first_against_repeat"] == "distinguishable"


def test_repeat_counts_changed_episodes_and_task_gaps():
    again = report.repeat_rows(four_suites(), repeat_suites())
    assert again["episodes_in_both_runs"] == 2000
    # Changed: spatial task 0 trials 6-9 (4); goal tasks 3 (10), 4 (5), 5 (15); 10 tasks 1 and 2 (30 each), 9 (10).
    assert again["episodes_with_another_result"] == 4 + 10 + 5 + 15 + 30 + 30 + 10
    # Failed two times: spatial task 0 trials 0-5 (6); 10 tasks 1 and 2 trials 0-19 (20 each).
    assert again["episodes_failed_in_both_runs"] == 6 + 20 + 20
    # Chance: 71 and 125 failures in 2,000 trials give 71 * 125 / 2000 double failures with one rate for all trials.
    assert (again["failures_first_run"], again["failures_repeat"]) == (71, 125)
    assert again["failed_in_both_expected_with_one_rate"] == pytest.approx(71 * 125 / 2000, abs=0.006)
    # With one rate for each task: spatial task 0 gives 6 * 10 / 50, the tasks 1 and 2 of libero_10 give 20 * 50 / 50 each.
    assert again["failed_in_both_expected_with_task_rates"] == pytest.approx(1.2 + 20 + 20)
    top = again["largest_task_gaps"][0]
    assert (top["suite"], top["first"], top["repeat"], top["gap_points"]) == ("libero_10", "30/50", "0/50", 60.0)
    assert len(again["largest_task_gaps"]) == 5


def test_repeat_with_one_suite_has_no_average():
    again = report.repeat_rows(four_suites(), episodes("libero_object", {2: 3}, seed=8))
    assert list(again["suites"]) == ["libero_object"] and again["average"] is None
    assert again["suites"]["libero_object"]["first_minus_repeat_points"] == 0.6
    assert again["episodes_in_both_runs"] == 500 and again["episodes_with_another_result"] == 3


# ---------------------------------------------------------------------------------------------------------------------
# Client helpers and the command line
# ---------------------------------------------------------------------------------------------------------------------


def test_parse_task_ids():
    assert client.parse_task_ids("", 10) == list(range(10))
    assert client.parse_task_ids("0-1", 10) == [0, 1]
    assert client.parse_task_ids("0,3,7-9", 10) == [0, 3, 7, 8, 9]
    for bad in ("10", "0,0", "3-11", "-1"):
        with pytest.raises(ValueError):
            client.parse_task_ids(bad, 10)


def test_video_sheet_takes_evenly_spaced_frames():
    assert video_sheet.frame_indices(300, 8) == [0, 43, 85, 128, 171, 214, 256, 299]
    assert video_sheet.frame_indices(3, 8) == [0, 1, 2]
    with pytest.raises(ValueError):
        video_sheet.frame_indices(0, 8)
    import numpy as np
    frames = [np.full((6, 5, 3), value, dtype=np.uint8) for value in range(10)]
    image = video_sheet.sheet(frames, count=4, gap=2)
    assert image.shape == (6, 4 * 5 + 3 * 2, 3)
    assert [int(image[0, x, 0]) for x in (0, 7, 14, 21)] == [0, 3, 6, 9]   # frames 0, 3, 6, 9
    assert int(image[0, 5, 0]) == 255                                       # the white gap


def test_main_writes_json_and_two_figures(tmp_path, monkeypatch, capsys):
    source, out = tmp_path / "episodes", tmp_path / "figures"
    source.mkdir()
    for suite in report.SUITES:
        write(source / f"episodes_{suite}_1.jsonl", [e for e in four_suites() if e["suite"] == suite])
    (source / "run_libero_10_1.json").write_text(json.dumps({"suite": "libero_10", "job": "1", "wall_seconds": 10}))
    monkeypatch.setattr(sys, "argv", ["libero_eval_report.py", "--episodes", str(source), "--out", str(out)])
    assert report.main() == 0
    saved = json.loads((out / "libero_eval.json").read_text())
    assert saved["average"]["successes"] == 1929 and len(saved["tasks"]) == 40 and len(saved["episode_files"]) == 4
    assert saved["runtime"]["libero_10"]["jobs"][0]["wall_seconds"] == 10
    for name in ("libero_eval_suites.png", "libero_eval_tasks.png"):
        assert (out / name).stat().st_size > 10_000
    printed = capsys.readouterr().out
    assert "1929/2000" in printed and "tasks under 90 %: 5 of 40" in printed


def test_main_with_repeat_adds_the_repeat_section(tmp_path, monkeypatch, capsys):
    source, again, out = tmp_path / "episodes", tmp_path / "episodes_seed8", tmp_path / "figures"
    source.mkdir()
    again.mkdir()
    write(source / "episodes_all_1.jsonl", four_suites())
    write(again / "episodes_all_2.jsonl", repeat_suites())
    monkeypatch.setattr(sys, "argv", ["libero_eval_report.py", "--episodes", str(source), "--out", str(out), "--repeat", str(again)])
    assert report.main() == 0
    saved = json.loads((out / "libero_eval.json").read_text())
    assert saved["repeat"]["average"]["successes"] == 1875 and saved["repeat"]["episode_files"] == ["episodes_all_2.jsonl"]
    assert saved["average"]["successes"] == 1929   # the first run is not changed by the repeat
    assert "episodes with another result: 104 of 2000" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["libero_eval_report.py", "--episodes", str(source), "--out", str(out), "--repeat", str(tmp_path / "none")])
    assert report.main() == 1


def test_main_without_episode_files_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["libero_eval_report.py", "--episodes", str(tmp_path), "--out", str(tmp_path / "o")])
    assert report.main() == 1
