# SPDX-License-Identifier: Apache-2.0
"""Rules of the lesson that need no cluster: shards, merge, node configuration, manifests and result files."""
import json
import pathlib
import subprocess
import sys

import pytest
import yaml

HERE = pathlib.Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "integrations" / "ros_k8s")]

import cluster  # noqa: E402
import worker as W  # noqa: E402


def part(index, shards, episodes):
    return {"index": index, "rows": [{"seed": s, "finger_friction": f, "success": True, "failure_mode": "success", "lift_m": 0.1}
                                     for s, f in W.shard_jobs(index, shards, episodes)]}


@pytest.mark.parametrize("shards,episodes", [(50, 50), (10, 50), (7, 50), (1, 3)])
def test_shards_hold_each_episode_one_time(shards, episodes):
    jobs = [j for i in range(shards) for j in W.shard_jobs(i, shards, episodes)]
    assert len(jobs) == len(set(jobs)) == episodes * len(W.FRICTIONS)


def test_the_friction_list_is_the_list_of_the_benchmark():
    text = (REPO / "real2sim2real" / "openarm" / "benchmark.py").read_text()
    assert f"FRICTIONS = {W.FRICTIONS}" in text


def test_index_comes_from_kubernetes_or_slurm():
    assert W.shard_index(None, {"JOB_COMPLETION_INDEX": "7"}) == 7
    assert W.shard_index(None, {"SLURM_ARRAY_TASK_ID": "0"}) == 0
    assert W.shard_index(3, {"JOB_COMPLETION_INDEX": "7"}) == 3
    with pytest.raises(SystemExit):
        W.shard_index(None, {})
    with pytest.raises(ValueError):
        W.shard_jobs(5, 5, 50)


def test_merge_has_the_order_of_the_benchmark_and_refuses_gaps():
    parts = [part(i, 4, 10) for i in (2, 0, 3, 1)]
    rows = W.merge_rows(parts, 4, 10)
    assert [(r["finger_friction"], r["seed"]) for r in rows] == [(f, s) for f in W.FRICTIONS for s in range(10)]
    with pytest.raises(ValueError):
        W.merge_rows(parts[:3], 4, 10)
    with pytest.raises(ValueError):
        W.merge_rows([*parts[:3], parts[0]], 4, 10)
    short = [*parts[:3], {**parts[3], "rows": parts[3]["rows"][1:]}]
    with pytest.raises(ValueError):
        W.merge_rows(short, 4, 10)


def test_compare_counts_a_changed_episode():
    a, b = part(0, 1, 2)["rows"], part(0, 1, 2)["rows"]
    b[1] = {**b[1], "success": False, "lift_m": 0.0}
    r = W.compare(a, b)
    assert (r["episodes"], r["identical_rows"], r["same_outcome"], r["lift_difference_max_m"]) == (10, 9, 9, 0.1)


def test_a_shard_file_appears_whole(tmp_path):
    W.write_atomic(W.shard_file(tmp_path, 3), {"index": 3})
    W.write_atomic(W.shard_file(tmp_path, 3), {"index": 3})      # the second try of a shard
    assert [p.name for p in tmp_path.iterdir()] == ["shard_0003.json"]


def test_crun_wrapper_drops_only_the_terminal_group(tmp_path):
    fake = tmp_path / "crun"
    fake.write_text('#!/bin/sh\necho "$@"\n')
    script = tmp_path / "wrapper"
    script.write_text(cluster.crun_wrapper(fake))
    fake.chmod(0o755), script.chmod(0o755)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "config.json").write_text('{"options":["nosuid","mode=0620","gid=5"]}')
    out = subprocess.run([script, "create", "--bundle", str(bundle), "id"], capture_output=True, text=True, check=True).stdout
    assert json.loads((bundle / "config.json").read_text()) == {"options": ["nosuid", "mode=0620"]}
    assert out.split() == ["--cgroup-manager=disabled", "create", "--no-new-keyring", "--bundle", str(bundle), "id"]
    assert "state id" in subprocess.run([script, "state", "id"], capture_output=True, text=True, check=True).stdout


def test_kubelet_leaves_the_right_cpus_and_keeps_authentication():
    c = cluster.kubelet_config(pathlib.Path("/n"), pathlib.Path("/pki"), "172.30.0.11", "worker-1", 16, 64)
    assert c["featureGates"] == {"KubeletInUserNamespace": True}
    assert c["systemReserved"] == {"cpu": "48"}
    assert c["authentication"]["anonymous"] == {"enabled": False}


def test_manifests_agree_with_the_worker_and_the_image():
    bench, merge = (yaml.safe_load((HERE / "manifests" / f"{n}.yaml").read_text()) for n in ("benchmark", "merge"))
    spec = bench["spec"]
    box = spec["template"]["spec"]["containers"][0]
    assert spec["completionMode"] == "Indexed" and f"--shards={spec['completions']}" in box["args"]
    assert box["image"] == merge["spec"]["template"]["spec"]["containers"][0]["image"] == cluster.IMAGE
    assert box["resources"]["requests"]["cpu"] == "1"


def test_kubelet_and_control_plane_have_one_version():
    ours = (HERE / "binaries.txt").read_text()
    theirs = (REPO / "integrations" / "ros_k8s" / "binaries.txt").read_text()
    assert f"{cluster.KUBELET_VERSION}/bin/linux/amd64/kubelet" in ours
    assert f"{cluster.KUBELET_VERSION}/bin/linux/amd64/kube-apiserver" in theirs


@pytest.mark.parametrize("path", sorted((HERE / "results").glob("*.json")), ids=lambda p: p.name)
def test_every_measured_run_repeats_the_benchmark_in_git(path):
    value = json.loads(path.read_text())
    runs = value.get("runs", [value])
    runs = [r for v in runs.values() for r in v] if isinstance(runs, dict) else runs
    reference = json.loads((REPO / "real2sim2real" / "results" / "openarm_benchmark_openarm_truth.json").read_text())
    want = [t["successes"] for t in reference["table"]]
    for r in runs:
        assert r["against_reference"]["episodes"] == r["against_reference"]["same_outcome"] == 250
        if "table" in r:
            assert [t["successes"] for t in r["table"]] == want


@pytest.mark.parametrize("name", ["scale", "faults", "node_loss"])
def test_only_a_fault_costs_extra_pods(name):
    path = HERE / "results" / f"{name}.json"
    if not path.exists():
        pytest.skip("not measured yet")
    runs = json.loads(path.read_text())["runs"]
    runs = [r for v in runs.values() for r in v] if isinstance(runs, dict) else runs
    for r in runs:
        assert r["succeeded"] == 50 and r["end"] == "Complete"
        if "event" in r:
            assert r["retried_indexes"] == sorted(r["event"]["indexes"])
        else:
            assert r["pods_created"] == 50 and r["failed_pods"] == []


def test_a_dead_node_keeps_the_job_open_until_the_taint():
    path = HERE / "results" / "node_loss.json"
    if not path.exists():
        pytest.skip("not measured yet")
    for r in json.loads(path.read_text())["runs"]:
        assert r["event"]["open_20_s_after_last_shard"] and r["event"]["terminating"] == len(r["event"]["indexes"])
