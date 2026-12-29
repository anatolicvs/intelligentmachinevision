"""Tests of summarize.py on a fake run folder with known counts (ours)."""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import summarize  # noqa: E402


def fake_run(root: pathlib.Path, counts: list[int], n: int = 50) -> pathlib.Path:
    run = root / "act_pusht_123"
    for seed, k in enumerate(counts):
        bench = run / f"seed{seed}" / "benchmark"
        bench.mkdir(parents=True)
        episodes = [{"seed": 100000 + i, "success": i < k, "max_reward": 1.0 if i < k else 0.5} for i in range(n)]
        bench.joinpath("results.json").write_text(json.dumps(
            {"metadata": {"max_steps": 300}, "task_results": [{"per_episode_data": episodes}]}))
    run.joinpath("gpu.csv").write_text(
        "timestamp, index, utilization.gpu [%], memory.used [MiB], memory.total [MiB]\n"
        "t0, 0, 10 %, 100 MiB, 1000 MiB\nt1, 0, 30 %, 300 MiB, 1000 MiB\nt0, 1, 50 %, 200 MiB, 1000 MiB\n")
    return run


def test_counts_rates_and_interval(tmp_path):
    out = summarize.summarize(fake_run(tmp_path, [2, 0, 1, 1]), None)
    assert out["seeds"] == 4 and out["job"] == "123"
    assert out["pooled"]["successes"] == 4 and out["pooled"]["episodes"] == 200
    assert out["pooled"]["pc_success"] == 2.0
    # Wilson interval of 4/200 by hand: p = 0.02, z = 1.959964
    z, n, p = 1.959964, 200, 0.02
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    assert abs(out["pooled"]["wilson95"][0] - 100 * (centre - half)) < 1e-3
    assert abs(out["pooled"]["wilson95"][1] - 100 * (centre + half)) < 1e-3
    assert out["across_seeds_pc_success"]["mean"] == 2.0  # rates 4, 0, 2, 2 percent
    assert out["per_seed"]["0"]["episode_seeds"] == [100000, 100049]
    assert abs(out["mean_max_reward"] - (0.5 + 0.5 * 4 / 200)) < 1e-12


def test_gpu_peaks_and_versions(tmp_path):
    run = fake_run(tmp_path, [0, 0])
    log = tmp_path / "job.out"
    log.write_text("[physicalai] torch 2.15.0+cu132  gpu NVIDIA H200 NVL\n"
                   "[physicalai] lerobot 0.7.0 physicalai 0.4.1 physicalai-train 0.3.0\n")
    out = summarize.summarize(run, log)
    assert out["gpu"]["peak_memory_mib"] == {"0": 300.0, "1": 200.0}
    assert out["gpu"]["mean_utilization_percent"] == {"0": 20.0, "1": 50.0}
    assert out["versions"] == {"torch": "2.15.0+cu132", "gpu": "NVIDIA H200 NVL", "lerobot": "0.7.0",
                               "physicalai": "0.4.1", "physicalai_train": "0.3.0"}
