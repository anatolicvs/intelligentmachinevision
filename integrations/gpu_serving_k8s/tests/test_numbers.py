"""The counting functions against rows made by hand."""
import json
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import experiments  # noqa: E402
import gpu_cluster  # noqa: E402


def write(file: pathlib.Path, rows: list[dict]) -> pathlib.Path:
    file.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return file


def test_a_request_belongs_to_the_window_in_which_it_ended(tmp_path):
    ok = lambda t, s, server: {"kind": "request", "t": t, "ok": True, "s": s, "version": "v1", "server": server}  # noqa: E731
    a = write(tmp_path / "a.jsonl", [ok(9.9, 9, "x"), ok(9.5, .7, "x"), *[ok(10 + i / 10, .1 * (i + 1), "x") for i in range(10)]])
    b = write(tmp_path / "b.jsonl", [{"kind": "request", "t": 11, "ok": False, "s": .5, "error": "gone"}, ok(12, 9, "y")])
    r = experiments.requests([a, b], 10, 12)
    assert r == {"requests": 12, "failed": 1, "answers_per_s": 5.5, "median_s": .6, "p95_s": 1.0, "slowest_s": 1.0, "servers": 1}


def test_games_leaves_out_games_that_saw_two_versions(tmp_path):
    game = lambda won, *versions: {"kind": "game", "t": 1, "won": won, "versions": list(versions)}  # noqa: E731
    f = write(tmp_path / "a.jsonl", [game(True, "v1"), game(False, "v1"), game(True, "v1", "v2"), game(True, "v2")])
    assert experiments.games([f]) == {"v1": {"games": 2, "won": 1}, "v2": {"games": 1, "won": 1}}


def test_the_gpu_list_keeps_only_what_computing_needs():
    listing = {"devices": [{"name": "0", "containerEdits": {
        "deviceNodes": [{"path": "/dev/nvidia0"}, {"path": "/dev/dri/card1"}], "additionalGids": [39]}}],
        "containerEdits": {"mounts": [{"hostPath": "/run/nvidia-persistenced/socket"}, {"hostPath": "/usr/lib64/libcuda.so.1"}]}}
    text = json.dumps(gpu_cluster.compute_only(listing))
    assert "/dev/nvidia0" in text and "libcuda" in text
    assert "/dev/dri" not in text and "39" not in text and "persistenced" not in text


def test_an_empty_window_is_an_error_not_a_zero(tmp_path):
    with pytest.raises((ValueError, IndexError)):
        experiments.requests([write(tmp_path / "a.jsonl", [])], 0, 1)
