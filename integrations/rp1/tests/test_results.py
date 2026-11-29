"""Tests on the result files in integrations/rp1/results (ours). No simulator.

They keep the numbers of the README and of the digest honest: if a result file changes,
a wrong statement fails here. A test is skipped if its file is absent.
"""

import json
import pathlib

import pytest

import rp1_common as rc

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"


def load(name: str) -> dict:
    path = RESULTS / name
    if not path.is_file():
        pytest.skip(f"result file missing: {path}")
    return json.loads(path.read_text())


def test_dump_json_round_trip(tmp_path):
    payload = {"a": [1.123456789, 2.0, 3], "b": {"c": [[1, 2], [3, 4.5]], "d": "x", "e": []}, "n": None, "t": True}
    rc.dump_json(tmp_path / "x.json", payload)
    text = (tmp_path / "x.json").read_text()
    assert json.loads(text) == {"a": [1.12346, 2.0, 3], "b": {"c": [[1, 2], [3, 4.5]], "d": "x", "e": []}, "n": None, "t": True}
    assert '"a": [1.12346, 2.0, 3]' in text                 # a list of numbers stays on one line
    rc.dump_json(tmp_path / "y.json", {"rows": [{"k": 1, "v": [1.0, 2.0]}, {"k": 2, "v": []}], "empty": {}})
    lines = (tmp_path / "y.json").read_text().splitlines()
    assert '  {"k": 1, "v": [1.0, 2.0]},' in lines          # a flat object stays on one line
    assert json.loads("\n".join(lines)) == {"rows": [{"k": 1, "v": [1.0, 2.0]}, {"k": 2, "v": []}], "empty": {}}


def test_model_audit_file():
    report = load("model_audit.json")
    models = {(m["variant"], m["format"]): m for m in report["models"]}
    assert len(models) == 8
    for model in models.values():
        assert model["meshes"]["files_missing"] == []
        assert model["inertia_source"]["invalid"] == [] and model["inertia_compiled"]["invalid"] == []
        assert model["self_collision_default_pose"]["contacts"] == 0
        assert model["stand_test"]["fell"] is True           # deploy gains alone do not hold the robot
        assert model["stand_test_stiff"]["fell"] is False
        assert model["stand_test_stiff"]["stood_s"] == pytest.approx(20.0)
        assert model["passive_balance"]["ankle_springs_can_hold"] is False
    assert models[("24dof", "mjcf")]["summary"]["nu"] == 24
    assert models[("hand", "mjcf")]["summary"]["nu"] == 40
    comparisons = {c["variant"]: c for c in report["urdf_vs_mjcf"]}
    assert [comparisons[k]["mismatch_count"] for k in ("24dof", "28dof", "hand_fixed")] == [0, 0, 0]
    assert comparisons["hand"]["mismatch_count"] == 78


def test_policy_eval_file():
    report = load("policy_eval.json")
    results = report["results"]
    assert len(results) == 12                                # 6 policies, 2 timings
    for result in results:
        summary = result["summary"]
        assert summary["episodes"] >= 20
        assert summary["falls"] == 0
        assert summary["torque_ratio_max"] < 1.0
        assert summary["velocity_ratio_max"] < 1.0
        assert max(summary["mean_velocity_error_vx_vy_wz"][:2]) < 0.15
    deploy = [r for r in results if r["timing"]["name"] == "deploy"]
    assert all("kp" not in row for r in deploy for row in r["layout"]["action"])   # no gain values in our files
    first = next(r for r in deploy if r["robot"] == "rp1_24dof" and r["config"] == "default")
    assert first["layout"]["observation_size"] == 243


def test_mjwarp_check_file():
    report = load("mjwarp_check.json")
    assert report["all_states_finite"] is True
    assert report["qpos_max_difference_to_cpu_mujoco"] < 1e-4
    assert report["nworld"] >= 256


def test_train_proof_file():
    report = load("train_proof.json")
    reward = report["series"]["mean_reward"]
    assert report["reward_rises"] is True
    assert report["status"] == "training path verified"
    assert reward["last_tenth_mean"] > reward["first_tenth_mean"]
    assert report["checkpoints"]


import report_tables as rt  # noqa: E402


def test_t975_table():
    assert rt.t975(19) == 2.093
    assert rt.t975(30) == 2.042
    assert 1.96 < rt.t975(1000) < 1.98
    values = [rt.t975(df) for df in (1, 2, 5, 10, 19, 30, 35, 50, 100, 500, 10**6)]
    assert values == sorted(values, reverse=True)
    with pytest.raises(ValueError):
        rt.t975(0)


def _result(errors, commands=None):
    commands = commands or [[0.5, 0.0, 0.0]] * len(errors)
    return {"episodes": [{"seed": 1000 + i, "command": c, "mean_velocity": [c[0] - e, c[1], c[2]]}
                         for i, (c, e) in enumerate(zip(commands, errors))]}


def test_paired_difference_known_values():
    a, b = _result([0.3, 0.1, 0.2, 0.2]), _result([0.1, 0.1, 0.1, 0.1])
    vx = rt.paired_difference(a, b)[0]
    assert vx["n"] == 4 and vx["a_worse"] == 3
    assert vx["mean"] == pytest.approx(0.1)
    # differences 0.2, 0.0, 0.1, 0.1: sample standard deviation 0.08165, t(3) = 3.182
    assert vx["high"] - vx["mean"] == pytest.approx(3.182 * 0.0816497 / 2.0, rel=1e-4)
    assert rt.paired_difference(a, a)[0]["mean"] == 0.0


def test_paired_difference_rejects_different_commands():
    a = _result([0.1, 0.1], [[0.5, 0.0, 0.0], [0.2, 0.0, 0.0]])
    b = _result([0.1, 0.1], [[0.5, 0.0, 0.0], [0.3, 0.0, 0.0]])
    with pytest.raises(ValueError):
        rt.paired_difference(a, b)


def test_full_run_files():
    """The statements of the README and of the digest on the full run of 9,001 iterations."""
    report = load("train_full_9001.json")
    reward = report["series"]["mean_reward"]
    assert report["slurm_job"] == "26017925" and report["full_length"] is True
    assert reward["samples"] == 9001 and reward["last_tenth_mean"] > 20.0
    full = load("train_full_9001_sim2sim.json")["results"][0]
    shipped = rt.select(load("policy_eval.json"))
    proof = load("train_proof_sim2sim.json")["results"][0]
    assert full["summary"]["falls"] == 0 and full["summary"]["episodes"] == 20
    for axis in rt.paired_difference(full, shipped):
        assert axis["low"] < 0.0 < axis["high"]            # not distinguishable from the shipped policy
    vx, vy, _ = rt.paired_difference(full, proof)
    assert vx["high"] < 0.0 and vy["high"] < 0.0             # better than the proof run in vx and vy
