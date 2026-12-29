"""Tests of the lesson code around RLlib: probe statistics, result rows, configs, the SO-101 wrapper, the deploy
policy and its ONNX export, the metric helpers. The SO-101 tests need the MuJoCo Playground of vla/nemotron_vla.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from reinforcement_learning.rllib import algos, metrics_query, so101_env, sysmon

HERE = pathlib.Path(__file__).resolve().parent
LESSON = HERE.parent


# --- algos.py ----------------------------------------------------------------------------------------------------


def test_probe_stats_hand_values():
    rho = np.array([0.5, 1.0, 1.5, 3.0])
    s = algos.vtrace_probe_stats(np.log(rho), clip_rho=1.0, clip_pg_rho=2.0, lag=np.array([0, 2, 4, 10]))
    assert s["vtrace_rho_mean"] == pytest.approx(1.5)
    assert s["vtrace_rho_max"] == pytest.approx(3.0)
    assert s["vtrace_rho_clip_frac"] == pytest.approx(0.5)      # 1.5 and 3.0 are above rho-bar = 1
    assert s["vtrace_c_clip_frac"] == pytest.approx(0.5)        # c-bar is 1.0 in RLlib
    assert s["vtrace_pg_rho_clip_frac"] == pytest.approx(0.25)  # only 3.0 is above 2
    assert s["policy_lag_mean"] == pytest.approx(4.0)
    assert s["policy_lag_max"] == pytest.approx(10.0)
    assert set(s) == set(algos.PROBE_KEYS)


def test_probe_stats_without_lag():
    s = algos.vtrace_probe_stats(np.zeros(3), 1.0, 1.0, None)
    assert s["vtrace_rho_clip_frac"] == 0.0 and "policy_lag_mean" not in s


@pytest.mark.parametrize("algo", ["PPO", "APPO", "SAC"])
def test_mujoco_configs_validate(algo):
    pytest.importorskip("ray.rllib")
    cfg = algos.build_config(algo, "HalfCheetah-v5", seed=3, scale={"num_env_runners": 2})
    cfg.validate()
    assert cfg.num_env_runners == 2 and cfg.seed == 3
    if algo == "APPO":
        from reinforcement_learning.rllib.probe_learner import VTraceProbeAPPOLearner
        assert cfg.learner_class is VTraceProbeAPPOLearner
        assert cfg.circular_buffer_num_batches == 4 and cfg.target_network_update_freq == 1 and cfg.use_kl_loss


@pytest.mark.parametrize("algo", ["PPO", "APPO"])
def test_so101_configs_validate(algo):
    pytest.importorskip("ray.rllib")
    cfg = algos.build_config(algo, so101_env.register(), recipe="so101", scale={"num_env_runners": 2})
    cfg.validate()
    assert cfg.normalize_actions is False and cfg.clip_actions is True
    assert cfg.model_config["fcnet_hiddens"] == [512, 256, 128]  # the property returns a dict


def test_so101_sac_is_refused():
    pytest.importorskip("ray.rllib")
    with pytest.raises(ValueError):
        algos.build_config("SAC", "SO101WordGoal-v0", recipe="so101")


# --- train.py ----------------------------------------------------------------------------------------------------


def test_result_row_reads_nested_paths():
    pytest.importorskip("ray")
    from reinforcement_learning.rllib.train import result_row
    result = {"env_runners": {"num_env_steps_sampled_lifetime": 1000, "episode_return_mean": -3.5,
                              "num_env_steps_sampled_lifetime_throughput": {"throughput_since_last_reduce": 250.0}},
              "learners": {"default_policy": {"vtrace_rho_clip_frac": 0.4, "mean_kl_loss": 0.01},
                           "__all_modules__": {"num_env_steps_trained_lifetime": 4000}},
              "fault_tolerance": {"num_healthy_workers": 8, "num_remote_worker_restarts": 2},
              "time_this_iter_s": "not a number"}
    row = result_row(result)
    assert row == {"env_steps_sampled": 1000.0, "return_mean": -3.5, "sampled_per_s": 250.0,
                   "vtrace_rho_clip_frac": 0.4, "kl": 0.01, "env_steps_trained": 4000.0,
                   "healthy_env_runners": 8.0, "env_runner_restarts": 2.0}


# --- sysmon.py and metrics_query.py ------------------------------------------------------------------------------


def test_busy_fraction():
    assert sysmon.busy_fraction((100.0, 400.0), (250.0, 600.0)) == pytest.approx(0.75)
    assert sysmon.busy_fraction((1.0, 1.0), (1.0, 1.0)) == 0.0


def test_parse_prometheus_text():
    text = """# HELP ray_x a counter
# TYPE ray_x counter
ray_x{Component="core_worker",run="a b"} 3.0
ray_x{Component="raylet"} 4
ray_y 1e3
bad line
"""
    parsed = metrics_query.parse_text(text)
    assert parsed["ray_x"][0] == ({"Component": "core_worker", "run": "a b"}, 3.0)
    assert metrics_query.metric_sum(parsed, "ray_x") == 7.0
    assert metrics_query.metric_sum(parsed, "ray_x", Component="raylet") == 4.0
    assert metrics_query.metric_sum(parsed, "ray_y") == 1000.0


# --- so101_env.py and policy.py ----------------------------------------------------------------------------------


def test_obs_layout_covers_26_values_in_order():
    spans = sorted(so101_env.OBS_LAYOUT.values())
    assert spans[0][0] == 0 and spans[-1][1] == so101_env.OBS_DIM
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))


def test_make_obs_appends_goal_one_hot():
    task = np.arange(24, dtype=np.float32)
    for i, goal in enumerate(so101_env.GOALS):
        obs = so101_env.make_obs(task, goal)
        assert obs.shape == (26,) and obs.dtype == np.float32
        np.testing.assert_array_equal(obs[:24], task)
        lo, hi = so101_env.OBS_LAYOUT["goal_one_hot"]
        np.testing.assert_array_equal(obs[lo:hi], np.eye(2)[i])


def _playground():
    pytest.importorskip("mujoco_playground")
    try:
        return so101_env.SO101WordGoalEnv({"seed": 0})
    except Exception as error:  # no Playground data (Menagerie) on this machine
        pytest.skip(f"SO-101 scene not available: {error}")


@pytest.mark.slow
def test_so101_env_passes_gymnasium_checks():
    from gymnasium.utils.env_checker import check_env
    env = _playground()
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=1, options={"goal": "right", "episode_seed": 10001})
    assert info == {"goal": "right", "episode_seed": 10001}
    np.testing.assert_array_equal(obs[24:], [0.0, 1.0])
    total, done, steps = 0.0, False, 0
    while not done:
        obs, reward, terminated, truncated, info = env.step(np.zeros(so101_env.ACT_DIM, np.float32))
        total += reward
        steps += 1
        done = terminated or truncated
    assert steps <= so101_env.EPISODE_STEPS and "success" in info


def _tiny_module_and_stats():
    pytest.importorskip("ray.rllib")
    import gymnasium as gym
    from ray.rllib.algorithms.appo.torch.default_appo_torch_rl_module import DefaultAPPOTorchRLModule
    from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
    from ray.rllib.core.rl_module.rl_module import RLModuleSpec
    spec = RLModuleSpec(module_class=DefaultAPPOTorchRLModule,
                        observation_space=gym.spaces.Box(-np.inf, np.inf, (26,), np.float32),
                        action_space=gym.spaces.Box(-15.0, 15.0, (6,), np.float32),
                        model_config=DefaultModelConfig(fcnet_hiddens=[32, 16], fcnet_activation="elu",
                                                        vf_share_layers=False))
    rng = np.random.default_rng(0)
    stats = {"mean": rng.normal(0, 1, 26).astype(np.float32), "std": rng.uniform(0.1, 2, 26).astype(np.float32),
             "clip": 10.0}
    return spec.build(), stats


def test_deploy_policy_equals_filter_plus_rlmodule():
    module, stats = _tiny_module_and_stats()
    import torch
    from ray.rllib.core.columns import Columns
    from reinforcement_learning.rllib.policy import DeployPolicy
    policy = DeployPolicy(module, stats, action_limit=1e9)
    obs = np.random.default_rng(1).normal(0, 3, (64, 26)).astype(np.float32)
    # MeanStdFilter (utils/filter.py:401-406): (x - mean) / (std + 1e-8), clipped to [-10, 10].
    x = np.clip((obs - stats["mean"]) / (stats["std"] + 1e-8), -10, 10)
    with torch.no_grad():
        ref = module.forward_inference({Columns.OBS: torch.as_tensor(x)})[Columns.ACTION_DIST_INPUTS][:, :6]
        ours = policy(torch.as_tensor(obs))
    np.testing.assert_allclose(ours.numpy(), ref.numpy(), atol=1e-6)


def test_onnx_export_matches_torch(tmp_path):
    module, stats = _tiny_module_and_stats()
    ort = pytest.importorskip("onnxruntime")
    import torch
    from reinforcement_learning.rllib.export_onnx import export
    from reinforcement_learning.rllib.policy import DeployPolicy
    policy = DeployPolicy(module, stats)
    export(policy, tmp_path / "p.onnx")
    sess = ort.InferenceSession(str(tmp_path / "p.onnx"), providers=["CPUExecutionProvider"])
    obs = np.random.default_rng(2).normal(0, 3, (33, 26)).astype(np.float32)
    got = sess.run(None, {"obs": obs})[0]
    with torch.no_grad():
        ref = policy(torch.as_tensor(obs)).numpy()
    assert got.shape == (33, 6)
    np.testing.assert_allclose(got, ref, atol=1e-5)


# --- grafana/rllib_dashboard.json against the saved scrape -------------------------------------------------------


def test_dashboard_queries_use_scraped_metrics():
    dash = LESSON / "grafana" / "rllib_dashboard.json"
    scrape = LESSON / "results" / "metrics_scrape.prom"
    if not (dash.is_file() and scrape.is_file()):
        pytest.skip("dashboard or scrape not written yet")
    names = set(metrics_query.parse_text(scrape.read_text()))
    doc = json.loads(dash.read_text())
    exprs = [t["expr"] for p in doc["panels"] for t in p.get("targets", [])]
    assert exprs
    import re
    for expr in exprs:
        used = {m for m in re.findall(r"\b(ray_[a-zA-Z0-9_:]+)", expr)}
        assert used, expr
        for m in used:
            base = re.sub(r"_(bucket|sum|count)$", "", m)
            assert m in names or base in names or f"{base}_bucket" in names, f"{m} not in the scrape"


def test_gym_eval_actor_is_the_mean_of_the_saved_module(tmp_path):
    """gym_eval.make_actor reads a checkpoint folder and returns the deterministic action (here without a filter)."""
    module, _ = _tiny_module_and_stats()
    import torch
    from ray.rllib.core.columns import Columns
    from reinforcement_learning.rllib.gym_eval import make_actor
    ckpt = tmp_path / "checkpoint"
    module.save_to_path(str(ckpt / "learner_group" / "learner" / "rl_module" / "default_policy"))
    act, count = make_actor(ckpt)
    assert count is None
    obs = np.random.default_rng(3).normal(0, 1, 26).astype(np.float32)
    with torch.no_grad():
        ref = module.forward_inference({Columns.OBS: torch.as_tensor(obs)[None]})[Columns.ACTION_DIST_INPUTS][0, :6]
    np.testing.assert_allclose(act(obs), ref.numpy(), atol=1e-6)


def test_pick_checkpoint_takes_the_best_training_value_and_the_last_row_of_an_iteration(tmp_path):
    """pick_checkpoint reads metrics.jsonl only; a resumed run writes an iteration again and the last row wins."""
    from reinforcement_learning.rllib.pick_checkpoint import pick
    rows = [{"iter": 10, "so101_success": 0.5}, {"iter": 20, "so101_success": 0.9}, {"iter": 30, "so101_success": 0.4},
            {"iter": 20, "so101_success": 0.7}, {"iter": 30, "so101_success": 0.7}, {"iter": 40, "so101_success": 0.2}]
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for it in (10, 20, 30, 40):
        (tmp_path / "checkpoints" / f"iter_{it:05d}").mkdir(parents=True)
    out = pick(tmp_path)
    assert [c["iter"] for c in out["candidates"]] == [10, 20, 30, 40]
    assert out["chosen"]["iter"] == 30          # 0.7 at iterations 20 and 30 after the resume: the later one
    assert out["chosen"]["so101_success"] == pytest.approx(0.7)


def test_utilization_tells_the_nodes_of_one_run_folder_apart(tmp_path):
    """A run folder can hold the CPU samples of a 128-core training node and of a 96-core evaluation node."""
    from reinforcement_learning.rllib.report import utilization
    rows = ["time,busy_cores,busy_percent,load1", "1,100.0,78.125,1", "2,96.0,75.0,1", "3,48.0,50.0,1"]
    (tmp_path / "cpu_use.csv").write_text("\n".join(rows) + "\n")
    (tmp_path / "nvidia_smi.csv").write_text("timestamp, index, utilization.gpu [%], memory.used [MiB]\n"
                                             "t, 0, 10 %, 100 MiB\nt, 0, 20 %, 100 MiB\nt, 1, 0 %, 0 MiB\n")
    u = utilization(tmp_path)
    assert u["gpu_util_mean_percent"] == {"0": 15.0, "1": 0.0}
    assert u["cpu_busy_cores_by_node"] == {"96": {"samples": 1, "busy_cores_mean": 48.0},
                                           "128": {"samples": 2, "busy_cores_mean": 98.0}}


def test_batch_sweep_report_uses_the_phase_windows(tmp_path):
    """report_batch_sweep: GPU memory of each phase (after its first minute) and the runs started in the phase."""
    import os
    from reinforcement_learning.rllib.report import report_batch_sweep
    t0 = 1_800_000_000
    (tmp_path / "phases.jsonl").write_text(
        json.dumps({"phase": "sac_b256", "event": "start", "unix": t0}) + "\n"
        + json.dumps({"phase": "sac_b256", "event": "end", "unix": t0 + 300}) + "\n")
    import datetime
    stamp = lambda t: datetime.datetime.fromtimestamp(t).strftime("%Y/%m/%d %H:%M:%S.000")   # noqa: E731
    (tmp_path / "nvidia_smi_5s.csv").write_text(
        "timestamp, index, utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n"
        f"{stamp(t0 + 30)}, 0, 90 %, 9000 MiB, 10000 MiB\n"         # start-up minute: skipped
        f"{stamp(t0 + 120)}, 0, 50 %, 2000 MiB, 10000 MiB\n"
        f"{stamp(t0 + 180)}, 0, 70 %, 3000 MiB, 10000 MiB\n")
    run = tmp_path / "SAC_b256_s0"
    run.mkdir()
    overrides = json.dumps({"train_batch_size_per_learner": 256})
    (run / "config.json").write_text(json.dumps({"args": {"algo": "SAC", "overrides": overrides}}))
    os.utime(run / "config.json", (t0 + 10, t0 + 10))
    rows = [{"iter": i, "wall_s": 10.0 * i, "env_steps_sampled": 40.0 * i * i, "learner_update_s": 0.1}
            for i in range(1, 6)]
    (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = report_batch_sweep(tmp_path)
    ph = out["phases"][0]
    assert ph["gpus"]["0"] == {"use_mean_percent": 60.0, "memory_max_mib": 3000.0, "memory_total_mib": 10000.0,
                               "memory_max_percent": 30.0}
    assert ph["points"][0]["train_batch_size_per_learner"] == 256
    assert ph["points"][0]["sampled_per_s"] == pytest.approx((1000 - 360) / 20)   # rows 3 to 5: steps over time
    assert ph["points"][0]["trained_per_s"] is None                                 # no counter in the rows
