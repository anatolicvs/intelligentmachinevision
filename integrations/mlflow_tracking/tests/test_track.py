# SPDX-License-Identifier: Apache-2.0
"""Tests with a scratch SQLite store and event files written by TensorBoard itself. No server, no network.

    ${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python -m pytest -q integrations/mlflow_tracking/tests
"""

import json
import math
import os
import pathlib
import subprocess
import time

import mlflow
import pytest
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.plugins.text.summary_v2 import text_pb
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from integrations.mlflow_tracking import track

HERE = pathlib.Path(track.__file__).resolve().parent
START = 1_790_000_000.0


def write(folder: pathlib.Path, steps: range, text: str = "", start: float = START) -> None:
    w = EventFileWriter(str(folder), filename_suffix=f".{steps.start}")
    if text:
        w.add_event(Event(wall_time=start, step=0, summary=text_pb("hparams/text_summary", text)))
    for s in steps:
        w.add_event(Event(wall_time=start + 60 * s, step=s,
                          summary=Summary(value=[Summary.Value(tag="train/loss", simple_value=1 / (s + 1))])))
    w.close()


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    """One migrated database for the module: the migration is the slow part."""
    path = tmp_path_factory.mktemp("db") / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{path}")
    with pytest.MonkeyPatch.context() as m:      # MLflow puts artifacts into ./mlruns: keep them out of the repository
        m.chdir(path.parent)
        mlflow.MlflowClient().search_experiments()
    return path


@pytest.fixture
def client(database, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(track, "HOME", tmp_path / "home")
    monkeypatch.setattr(track, "job_states", lambda ids: {})
    return mlflow.MlflowClient()


def history(client, run: str) -> dict[int, float]:
    return {m.step: m.value for m in client.get_metric_history(run, "train/loss")}


@pytest.mark.parametrize("text", [
    '```\n{"seed": 3, "opt": {"lr": 0.1}}\n```', "{'seed': 3, 'opt': {'lr': 0.1}}", "    seed: 3\n    opt.lr: 0.1",
    "    --seed=3\n    --opt.lr=0.1", "|param|value|\n|-|-|\n|seed|3|\n|opt.lr|0.1|"])
def test_settings_formats_of_the_trainers(text):
    params = track.flat(track.parse_settings(text))
    assert params["seed"] == "3" and params["opt.lr"] == "0.1"


def test_job_id_is_not_a_seed_or_a_step_count():
    assert track.job_id("real2sim2real/pi05_r2s_tidybot_lora_relook_seed0_26359047") == "26359047"
    assert track.job_id("real2sim2real_rl/job_26348354_seed0") == "26348354"
    assert track.job_id("diffusion/lerobot07_seed100020_26245194") == "26245194"
    assert track.job_id("openpi_tiny_family/pi05_stop_only_5000") == ""


def test_run_status_from_slurm_state():
    now = time.time()
    assert track.run_status("RUNNING", now, False) == "RUNNING"
    assert track.run_status("RUNNING", now, True) == "FINISHED"
    assert track.run_status("COMPLETED", now, False) == "FINISHED"
    assert track.run_status("CANCELLED", now, False) == "KILLED"
    assert track.run_status("OUT_OF_MEMORY", now, False) == "FAILED"
    assert track.run_status("", now, False) == "RUNNING" and track.run_status("", now - 3600, False) == "FINISHED"


def test_status_shows_live_runs_only(tmp_path, monkeypatch):
    monkeypatch.setattr(track, "job_states", lambda ids: {})
    write(tmp_path / "lesson" / "live", range(0, 5), '{"steps": 10}', start=time.time() - 300)
    write(tmp_path / "lesson" / "copied_today", range(0, 5), start=time.time() - 86_400)     # new file, old points
    rows = track.status(tmp_path, "", 30)
    assert [r["run"] for r in rows] == ["lesson/live"] and rows[0]["step"] == 4 and rows[0]["total"] == 10


def test_sync_copies_every_point_and_adds_only_new_ones(client, tmp_path):
    root = tmp_path / "tb"
    write(root / "lesson_a" / "run_seed0", range(0, 30), '{"seed": 0, "steps": 60}')
    track.sync(client, root, "", "", 1)
    run = track.known_runs(client, {"lesson_a"})["lesson_a/run_seed0"]["id"]
    assert history(client, run) == pytest.approx({s: 1 / (s + 1) for s in range(30)})
    data = client.get_run(run)
    assert data.data.params == {"seed": "0", "steps": "60"} and data.info.start_time == int(START * 1000)

    write(root / "lesson_a" / "run_seed0", range(30, 60))      # the training continues in a second event file
    track.sync(client, root, "", "", 1)                        # a new process: state comes from the store
    assert list(track.known_runs(client, {"lesson_a"})) == ["lesson_a/run_seed0"]
    assert history(client, run) == pytest.approx({s: 1 / (s + 1) for s in range(60)})
    assert len(client.get_metric_history(run, "train/loss")) == 60


def test_two_syncs_at_the_same_time_make_one_run(client, tmp_path):
    root = tmp_path / "tb"
    write(root / "lesson_e" / "run", range(0, 5))
    first = track.sync(client, root, "", "", 1)
    second = track.sync(client, root, "", "", 1, known={})      # a loop that started before the first sync
    assert first["lesson_e/run"]["id"] == second["lesson_e/run"]["id"]
    assert len(history(client, first["lesson_e/run"]["id"])) == 5


def test_unchanged_and_empty_folders_are_not_written(client, tmp_path, capsys):
    root = tmp_path / "tb"
    write(root / "lesson_b" / "run", range(0, 5))
    write(root / "lesson_b" / "empty", range(0, 0))
    known = track.sync(client, root, "", "", 1)
    os.utime(next((root / "lesson_b" / "run").glob("*")), (START, START))
    known = track.sync(client, root, "", "", 1, known)         # still RUNNING in the store, so it closes the run
    track.sync(client, root, "", "", 1, known)
    assert " 1 runs written" in capsys.readouterr().out.splitlines()[0]
    assert client.get_run(known["lesson_b/run"]["id"]).info.status == "FINISHED"
    assert "lesson_b/empty" not in known


def test_other_root_needs_a_name_and_subfolders_become_child_runs(client, tmp_path):
    write(tmp_path / "logs" / "a", range(0, 3))
    write(tmp_path / "logs" / "a" / "held_out", range(0, 3))
    known = track.sync(client, tmp_path / "logs", "", "elsewhere", 1)
    assert set(known) == {"elsewhere/a", "elsewhere/a/held_out"}
    child = client.get_run(known["elsewhere/a/held_out"]["id"])
    assert child.data.tags["mlflow.parentRunId"] == known["elsewhere/a"]["id"]


def test_long_curve_is_thinned_and_keeps_earlier_points(monkeypatch):
    monkeypatch.setattr(track, "MAX_POINTS", 10)
    short, long = track.thin(list(range(21))), track.thin(list(range(41)))
    assert short == [0, 4, 8, 12, 16, 20] and long == [0, 8, 16, 24, 32, 40]
    assert track.thin(list(range(20))) == [*range(0, 20, 2), 19]
    assert set(long[:3]) <= set(short)


def test_nan_loss_stays_nan(client, tmp_path):
    folder = tmp_path / "tb" / "lesson_c" / "diverged"
    w = EventFileWriter(str(folder))
    w.add_event(Event(wall_time=START, step=1, summary=Summary(value=[Summary.Value(tag="train/loss", simple_value=math.nan)])))
    w.close()
    known = track.sync(client, tmp_path / "tb", "", "", 1)
    assert math.isnan(history(client, known["lesson_c/diverged"]["id"])[1])


def test_progress_and_remaining_time(tmp_path):
    write(tmp_path / "r", range(0, 41), '{"steps": 100}', start=time.time() - 40 * 60)
    row = track.progress("r", track.read_events(str(tmp_path / "r")))
    assert (row["step"], row["total"]) == (40, 100)
    assert row["per_min"] == pytest.approx(1, rel=1e-3) and row["eta_min"] == pytest.approx(60, rel=1e-3)


def test_new_version_only_when_the_weights_change(client):
    files = {"seed0/w.safetensors": "aa", "seed1/w.safetensors": "bb"}
    v1, new1 = track.add_version(client, "me/policy", "c1", files, path="seed0")
    v2, new2 = track.add_version(client, "me/policy", "c2", files, path="seed0")            # only the README changed
    v3, new3 = track.add_version(client, "me/policy", "c3", files | {"seed0/w.safetensors": "cc"}, path="seed0")
    assert (new1, new2, new3) == (True, False, True)
    assert (v1.version, v2.version, v3.version) == (v1.version, v1.version, type(v1.version)(int(v1.version) + 1))
    assert v3.source == "hf://me/policy@c3/seed0" and v3.tags["hub.files"] == "1"
    with pytest.raises(ValueError, match="no large file"):
        track.add_version(client, "me/policy", "c4", files, path="seed9")


def test_job_stamp_records_commit_and_changes(client, tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "a.py").write_text("x = 1\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "one"], check=True)
    (repo / "a.py").write_text("x = 2\n")
    (repo / "b.py").write_text("y = 1\n")
    env = os.environ | {"SLURM_JOB_ID": "99999999", "SLURM_JOB_NAME": 'say "hi"', "IMV_MLFLOW": str(tmp_path / "home")}
    subprocess.run(["bash", str(HERE / "job_stamp.sh"), str(repo)], check=True, env=env)
    out = tmp_path / "home" / "jobs" / "99999999"
    stamp = json.loads((out / "stamp.json").read_text())
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert (stamp["commit"], stamp["changed_files"], stamp["name"]) == (head, 2, 'say "hi"')
    patch = subprocess.run(["zcat", str(out / "changes.patch.gz")], capture_output=True, text=True).stdout
    assert "+x = 2" in patch and (out / "new_files.txt").read_text() == "b.py\n"

    write(tmp_path / "tb" / "lesson_d" / "run_99999999", range(0, 3))
    known = track.sync(client, tmp_path / "tb", "", "", 1)
    tags = client.get_run(known["lesson_d/run_99999999"]["id"]).data.tags
    assert tags["mlflow.source.git.commit"] == head and tags["code.version"] == "stamp"


def test_rerun_changes_one_setting_of_the_submit_line():
    line = "sbatch --constraint=A100|H200 --export=ALL,STAGES=recon_sweep,STEPS=7000 slurms/job.sh"
    assert track.with_settings(line, []) == line
    assert track.with_settings(line, ["STEPS=15000"]) == line.replace("STEPS=7000", "STEPS=15000")
    assert track.with_settings(line, ["SEEDS=2"]) == line.replace("STEPS=7000", "STEPS=7000,SEEDS=2")
    assert track.with_settings("sbatch slurms/job.sh", ["SEEDS=2"]) == "sbatch --export=ALL,SEEDS=2 slurms/job.sh"


def test_alias_best_moves_only_to_a_better_run(client, tmp_path, monkeypatch):
    commits = {"c1": {"w.safetensors": "aa"}, "c2": {"w.safetensors": "bb"}, "c3": {"w.safetensors": "cc"}}
    monkeypatch.setattr(track, "hub_files", lambda repo, revision="main", kind="models": (revision, commits[revision]))
    for name, commit, psnr in (("one", "c1", 30.0), ("two", "c2", 35.0), ("three", "c3", 33.0)):
        write(tmp_path / "tb" / "lesson_b" / name, range(0, 2))
        row = track.sync(client, tmp_path / "tb", name, "", 1)[f"lesson_b/{name}"]
        client.log_metric(row["id"], "test/psnr", psnr)
        track.register(client, f"lesson_b/{name}", "me/splat", commit, "", [], "", best="test/psnr")
    model = client.get_registered_model("splat")
    assert client.get_run(client.get_model_version("splat", model.aliases["best"]).run_id).info.run_name == "two"


def test_example_model_learns_the_gains_and_loads_from_the_registry(client, tmp_path, monkeypatch):
    import numpy as np

    from integrations.mlflow_tracking import example_model

    run, version = example_model.train()
    policy = mlflow.pyfunc.load_model(f"models:/{example_model.NAME}@best")
    assert policy.predict(np.eye(2)) == pytest.approx(example_model.EXPERT, abs=0.05)
    assert client.get_model_version(example_model.NAME, version).run_id == run
