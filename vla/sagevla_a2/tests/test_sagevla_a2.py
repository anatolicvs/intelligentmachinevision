"""Tests of the SageVLA-A2 lesson (ours). CPU only, no weights; run from the repository root:

    $SVLA/venv/bin/python -m pytest vla/sagevla_a2/tests -q

The schema test needs the lesson environment (upstream lerobot with our schema, install_env.sh); it skips
elsewhere. The Kaggle builder has its own tests in vla/sagevla_a2/kaggle/tests.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from vla.nemotron_vla import pins as nv
from vla.sagevla_a2 import convert, evaluate, pins, report

HERE = pathlib.Path(__file__).resolve().parents[1]


# ---- action and state units ----------------------------------------------------------------------------------
def test_action_scale_follows_the_task_formula():
    """Playground SO101 task: ctrl = a * scale + hover, scale = 12.5 * F / k (arm), 25 * F / k (gripper)."""
    f = 30 * 9.81 / 100
    want = [12.5 * f / k for k in pins.STIFFNESS[:5]] + [25.0 * f / pins.STIFFNESS[5]]
    assert np.allclose(pins.ACTION_SCALE, want)
    assert all(0.1 < s < 0.35 for s in pins.ACTION_SCALE)


def test_env_to_action_and_back_inside_the_actuator_range():
    rng = np.random.default_rng(0)
    a = rng.uniform(-1.0, 1.0, size=(200, 6)).astype(np.float32)
    target = convert.env_to_action(a)
    lo, hi = np.asarray(pins.CTRL_RANGE).T
    inside = np.all((a * pins.ACTION_SCALE + pins.HOVER > lo) & (a * pins.ACTION_SCALE + pins.HOVER < hi), axis=1)
    assert inside.mean() > 0.5
    assert np.allclose(convert.action_to_env(target[inside]), a[inside], atol=1e-5)


def test_env_to_action_clips_to_the_ctrl_range():
    big = np.full((1, 6), 50.0, np.float32)
    lo, hi = np.asarray(pins.CTRL_RANGE).T
    assert np.allclose(convert.env_to_action(big)[0], hi - np.asarray(pins.HOVER), atol=1e-6)
    assert np.allclose(convert.env_to_action(-big)[0], lo - np.asarray(pins.HOVER), atol=1e-6)


# ---- language segments -------------------------------------------------------------------------------------
def _trajectory(goal: str, n: int = 60, t_near: int = 10, t_up: int = 20) -> np.ndarray:
    obs = np.zeros((n, 24), np.float32)
    obs[:, 12:15] = 0.1
    obs[t_near:, 12:15] = 0.005
    cube = np.tile([0.25, 0.0, convert.TABLE_Z], (n, 1))
    cube[t_up:, 2] = 0.1
    obs[:, 15:18] = np.asarray(nv.SO101_GOALS[goal]) - cube
    return obs


@pytest.mark.parametrize("goal", list(nv.SO101_GOALS))
def test_segments_cut_at_reach_and_lift_and_only_the_last_names_the_goal(goal):
    seg = convert.segments(_trajectory(goal), goal)
    assert [(s["start_frame"], s["end_frame"]) for s in seg] == [(0, 10), (10, 20), (20, 60)]
    assert goal in seg[-1]["action_text"]
    assert all(g not in s["action_text"] for s in seg[:-1] for g in nv.SO101_GOALS)
    assert all(g not in s["scene_caption"] for s in seg for g in nv.SO101_GOALS)


def test_segments_of_a_failed_grasp_keep_one_reach_segment():
    obs = _trajectory("left", t_near=60, t_up=60)
    seg = convert.segments(obs, "left")
    assert [(s["start_frame"], s["end_frame"]) for s in seg] == [(0, 60)]


def test_cube_positions_invert_the_goal_offset():
    obs = _trajectory("right")
    cube = convert.cube_positions(obs, "right")
    assert np.allclose(cube[0], [0.25, 0.0, convert.TABLE_Z], atol=1e-6)


def test_state_is_joint_positions_only_no_goal_information():
    """The policy state is obs[0:6]; obs[15:18] (cube to goal) would leak the goal side."""
    src = (HERE / "policy.py").read_text()
    assert "obs[:6]" in src and "obs[15" not in src
    assert "observation.state" in (HERE / "convert.py").read_text()


# ---- evaluation plan --------------------------------------------------------------------------------------
def test_jobs_follow_the_nemotron_protocol_and_shards_cover_each_job_once():
    jobs = evaluate.jobs(["none", "text"], 20)
    assert len(jobs) == 2 * 2 * 40
    first = [j for j in jobs if j["reasoning"] == "none" and j["set"] == "train"]
    assert [j["seed"] for j in first] == [nv.SO101_EVAL_SEED + i for i in range(40)]
    assert [j["goal"] for j in first[:4]] == ["left", "right", "left", "right"]
    assert {j["instruction"] for j in jobs if j["set"] == "paraphrase"} == set(nv.SO101_PARAPHRASES.values())
    shards = [[j for k, j in enumerate(jobs) if k % 4 == s] for s in range(4)]
    assert sum(len(s) for s in shards) == len(jobs)
    keys = [(j["reasoning"], j["set"], j["episode"]) for s in shards for j in s]
    assert len(set(keys)) == len(jobs)


# ---- report -----------------------------------------------------------------------------------------------
def test_per_goal_counts_and_wilson_interval():
    recs = [{"goal": g, "success": i < 3, "nearest": g if i < 4 else "x"} for g in ("left", "right") for i in range(10)]
    out = report.per_goal(recs)
    assert out["left"]["success"] == 3 and out["all"]["success"] == 6 and out["all"]["episodes"] == 20
    assert out["all"]["nearest_is_goal"] == 8
    lo, hi = out["all"]["wilson95"]
    assert 0.1 < lo < 0.3 < hi < 0.55


def test_train_log_parser_reads_upstream_log_lines(tmp_path):
    line = (" \x1b[92m\x1b[1m00:01:00 << 00:10:00\x1b[0m | \x1b[96m\x1b[1m1.25 iters/s\x1b[0m | step:1.0K | "
            "sample:32K | episode:120 | epoch:0.43 | loss:1.234 | grdn:0.500 | lr:5.0e-05 | loss_action:0.020 | "
            "loss_fast:0.900 | loss_text:0.100 | loss_future:0.000")
    (tmp_path / "train.log").write_text("noise\n" + line + "\n" + line + "\n")
    t = report.train_log(tmp_path / "train.log", 25)
    assert t["lines"] == 2 and [r["step"] for r in t["rows"]] == [25, 50]
    assert t["rows"][0]["loss_action"] == 0.02 and t["rows"][0]["iters_per_s"] == 1.25 and t["rows"][0]["lr"] == 5e-5


# ---- robot schema (lesson environment only) ----------------------------------------------------------------
def test_schema_maps_six_joints_into_the_32_dim_layout():
    pytest.importorskip("lerobot.dataset_schemas")
    from lerobot.dataset_schemas import get_schema

    schema = get_schema(pins.ROBOT_TYPE)
    assert schema.action_mask.tolist() == [True] * 5 + [False]
    x = np.arange(1, 7, dtype=np.float32)
    padded = np.zeros(32, np.float32)
    for s0, s1, d0, d1 in schema.action_reorder:
        padded[d0:d1] = x[s0:s1]
    assert padded[:5].tolist() == [1, 2, 3, 4, 5] and padded[7] == 6 and padded[5:7].sum() == 0 and padded[8:].sum() == 0
    assert schema.image_mapping == {f"observation.images.{c}": f"observation.images.{v}" for c, v in pins.CAMERAS.items()}


# ---- report and bench helpers --------------------------------------------------------------------------------
def test_public_replaces_local_path_prefixes():
    home = str(pathlib.Path.home())
    s = {"a": [f"{pins.ROOT}/runs/main", f"{home}/logs/x.out"], "b": {"c": str(report.REPO / "vla")}, "n": 3}
    out = report.public(s)
    assert out == {"a": ["$IMV_DATA/sagevla_a2/runs/main", "~/logs/x.out"], "b": {"c": "./vla"}, "n": 3}


def test_bench_compare_gives_the_action_difference(tmp_path):
    import json

    from vla.sagevla_a2 import bench

    chunks = np.zeros((3, 50, 6), np.float32)
    for name, dtype, shift, ms in (("a", "bfloat16", 0.0, 100.0), ("b", "float16", 0.01, 150.0)):
        (tmp_path / f"{name}.json").write_text(json.dumps({"dtype": dtype, "modes": {"none": {"median_ms": ms}}}))
        np.save(tmp_path / f"{name}.none.npy", chunks + shift)
    out = bench.compare(tmp_path / "a.json", tmp_path / "b.json")
    assert out["modes"]["none"]["chunks"] == 3
    assert abs(out["modes"]["none"]["max_abs_rad"] - 0.01) < 1e-6
    assert out["modes"]["none"]["latency_ratio_b_over_a"] == 1.5


# ---- batch-size probe ----------------------------------------------------------------------------------------
def probe_run(folder: pathlib.Path, batch: int, step_s: float, peak_mib: float, status: int = 0) -> dict:
    from vla.sagevla_a2 import probe

    folder.mkdir(parents=True)
    log = [f"INFO \x1b[96m0.2 iters/s\x1b[0m | step:{k}.0 | sample:{4 * batch * k} | loss:9.0 | updt_s:"
           f"{60.0 if k == 1 else step_s - 0.01} | data_s:0.01" for k in range(1, 9)]
    (folder / "train.log").write_text("\n".join(log) + "\n")
    (folder / "gpu.csv").write_text("".join(f"2026/12/08 19:00:0{t}.000, {g}, 95, {peak_mib * (0.5 + t / 10)}, 143771\n"
                                            for t in range(6) for g in range(4)))
    return probe.summarize(folder, batch, 4, status)


def test_probe_reads_step_time_and_peak_memory(tmp_path):
    r = probe_run(tmp_path / "b8", 8, 4.0, 60000)
    assert r["steps_logged"] == 8 and r["steps_timed"] == 5          # steps 1 to 3 hold compilation
    assert r["step_s_median"] == 4.0 and r["samples_per_s"] == 8.0   # 8 x 4 GPUs / 4 s
    assert r["peak_gib"] == round(60000 / 1024, 1) and r["peak_fraction"] == round(60000 / 143771, 3)
    assert r["ok"]


def test_probe_picks_the_fastest_batch_under_the_memory_cap(tmp_path):
    from vla.sagevla_a2 import probe

    runs = [probe_run(tmp_path / "b8", 8, 4.0, 60000), probe_run(tmp_path / "b16", 16, 6.0, 90000),
            probe_run(tmp_path / "b24", 24, 8.0, 112000), probe_run(tmp_path / "b32", 32, 9.0, 125000)]
    assert [r["samples_per_s"] for r in runs] == [8.0, 10.67, 12.0, 14.22]
    assert probe.pick(runs, 0.8)["batch_per_gpu"] == 24          # b32 uses 87 % of the memory
    assert probe.pick(runs[2:], 0.7)["batch_per_gpu"] == 24      # each run over the cap: the smallest good one
    failed = probe_run(tmp_path / "b48", 48, 9.0, 140000, status=1)
    assert not failed["ok"] and failed["kind"] == "error" and probe.pick([failed], 0.8) is None
    assert runs[0]["kind"] == "ok"
