"""Tests of the code of the diffusion PushT Rerun lesson (ours). Fast, no GPU, no network.

Run in the lesson environment (all tests) or in any Python with pytest (tests that need a missing package skip):
    $DPR/venv/bin/python -m pytest -q imitation_learning/diffusion_pusht_rerun/tests
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import pins  # noqa: E402
import report  # noqa: E402
import run_upstream  # noqa: E402
import stats  # noqa: E402


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def fork_file(name: str) -> str:
    """A file of the fork at the pinned commit, read from the object store of the submodule."""
    try:
        return git("-C", str(pins.FORK_DIR), "show", f"{pins.FORK_COMMIT}:{name}")
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("the submodule third_party/lerobot-rerun-train-viz is not available")


def lock_versions(text: str) -> dict[str, str]:
    return dict(re.findall(r'\[\[package\]\]\nname = "([^"]+)"\nversion = "([^"]+)"', text))


# ---------------------------------------------------------------- pins against the repository


def test_fork_commit_is_the_recorded_submodule_commit():
    try:
        line = git("-C", str(pins.REPO), "ls-tree", "HEAD", "third_party/lerobot-rerun-train-viz")
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("not inside the git repository")
    mode, kind, commit, path = line.split()
    assert (mode, kind, path) == ("160000", "commit", "third_party/lerobot-rerun-train-viz")
    assert commit == pins.FORK_COMMIT


def test_codebase_version_of_the_fork_is_the_dataset_branch():
    text = fork_file("lerobot/common/datasets/lerobot_dataset.py")
    assert text.splitlines()[38] == f'CODEBASE_VERSION = "{pins.CODEBASE_VERSION}"'  # line 39
    assert pins.DATASET["branch"] == pins.CODEBASE_VERSION


def test_uv_lock_has_the_versions_of_the_fork_poetry_lock():
    ours = lock_versions((HERE / "env" / "uv.lock").read_text())
    theirs = lock_versions(fork_file("poetry.lock"))
    shared = sorted(set(ours) & set(theirs))
    assert len(shared) > 100
    differ = {name: (ours[name], theirs[name]) for name in shared if ours[name] != theirs[name]}
    assert differ == {"rerun-sdk": (ours["rerun-sdk"], "0.16.1")}  # the one exception of env/pyproject.toml
    assert ours["rerun-sdk"].startswith("0.17.")  # pyproject.toml of the fork: >=0.17.0,<0.18.0
    assert 'rerun-sdk = ">=0.17.0,<0.18.0"' in fork_file("pyproject.toml")
    assert ours["av"] == theirs["pyav"]  # the second exception: the same PyAV release under its main name
    ours_only = set(ours) - set(theirs)
    assert ours_only <= {"av", "matplotlib", "contourpy", "cycler", "fonttools", "kiwisolver",
                         "diffusion-pusht-rerun-lesson-env"}


def test_train_overrides_are_the_readme_command_with_the_seed():
    readme = fork_file("README.md")
    block = readme.split("WANDB_MODE=offline python lerobot/scripts/train.py", 1)[1].split("```", 1)[0]
    words = block.replace("\\", " ").split()
    assert "hydra.run.dir=outputs/train/diffusion_pusht" in words
    readme_overrides = [w for w in words if not w.startswith("hydra.run.dir=")]
    ours = pins.train_overrides(smoke=False)
    assert ours[:-1] == readme_overrides
    assert ours[-1] == "seed=100000"
    assert "seed: 100000" in fork_file("lerobot/configs/policy/diffusion.yaml")


def test_smoke_and_repeat_change_only_their_keys():
    full = dict(o.split("=", 1) for o in pins.train_overrides(smoke=False))
    smoke = dict(o.split("=", 1) for o in pins.train_overrides(smoke=True))
    assert {k for k in smoke if smoke[k] != full.get(k)} == set(pins.SMOKE_OVERRIDES)
    for is_smoke, steps in ((False, "400"), (True, "40")):
        main = dict(o.split("=", 1) for o in pins.train_overrides(is_smoke))
        repeat = dict(o.split("=", 1) for o in pins.repeat_overrides(is_smoke))
        assert {k for k in repeat if repeat[k] != main[k]} == {"training.offline_steps", "training.save_freq"}
        assert repeat["training.offline_steps"] == steps
        # The repeat run ends inside the 500 warmup steps, so its learning rates equal those of the main run.
        assert int(steps) <= 500


# ---------------------------------------------------------------- the wrapper


def fake_rerun():
    rr = types.SimpleNamespace(events=[])
    rr.init = lambda application_id, **kwargs: rr.events.append(("init", application_id, kwargs))
    rr.save = lambda path, **kwargs: rr.events.append(("save", path))
    return rr


def test_patch_rerun_turns_spawn_off_and_saves(tmp_path):
    rr = fake_rerun()
    calls = run_upstream.patch_rerun(rr, tmp_path / "x.rrd")
    rr.init("lerobot", spawn=True)
    assert rr.events == [("init", "lerobot", {"spawn": False}), ("save", str(tmp_path / "x.rrd"))]
    assert calls == ["lerobot"]


def test_patch_rerun_with_the_real_sdk_writes_a_recording(tmp_path):
    if importlib.util.find_spec("rerun") is None:
        pytest.skip("rerun-sdk is not installed")
    rrd = tmp_path / "t.rrd"
    code = (f"import sys; sys.path.insert(0, {str(HERE)!r}); import run_upstream, rerun as rr\n"
            f"run_upstream.patch_rerun(rr, {str(rrd)!r})\n"
            "rr.init('lerobot', spawn=True)\n"
            "rr.set_time_seconds('step', 0); rr.log('train_info/loss', rr.Scalar(1.0))\n")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)
    assert rrd.stat().st_size > 0


def test_tap_logger_writes_numbers_and_calls_the_original(tmp_path):
    seen = []

    class Logger:
        def log_dict(self, d, step, mode="train"):
            seen.append((step, mode))

    path = tmp_path / "log.jsonl"
    run_upstream.tap_logger(Logger, path)
    Logger().log_dict({"loss": 0.5, "lr": 1e-4, "is_offline": True, "video": object()}, 7, mode="train")
    Logger().log_dict({"pc_success": 12.0}, 9, mode="eval")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == [{"mode": "train", "step": 7, "loss": 0.5, "lr": 1e-4, "is_offline": True},
                    {"mode": "eval", "step": 9, "pc_success": 12.0}]
    assert seen == [(7, "train"), (9, "eval")]


def test_make_deterministic_ignores_the_benchmark_switch_of_the_fork():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed")
    code = (f"import sys; sys.path.insert(0, {str(HERE)!r}); import run_upstream, torch\n"
            "run_upstream.make_deterministic(torch)\n"
            "torch.backends.cudnn.benchmark = True  # what train.py line 303 does\n"
            "assert torch.backends.cudnn.benchmark is False\n"
            "assert torch.are_deterministic_algorithms_enabled()\n"
            "assert torch.backends.cudnn.deterministic\n")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def test_split_argv():
    assert run_upstream.split_argv(["train", "--rrd", "a", "--", "x=1", "--y"]) == (["train", "--rrd", "a"],
                                                                                   ["x=1", "--y"])
    assert run_upstream.split_argv(["eval", "--rrd", "a"]) == (["eval", "--rrd", "a"], [])


# ---------------------------------------------------------------- statistics


def wilson_by_bisection(k: int, n: int, z: float) -> tuple[float, float]:
    """The Wilson interval from its definition: all p with |k/n - p| <= z sqrt(p (1 - p) / n)."""
    phat = k / n

    def inside(p):
        return abs(phat - p) <= z * math.sqrt(p * (1 - p) / n)

    def edge(lo, hi):  # lo inside, hi outside
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if inside(mid) else (lo, mid)
        return lo

    low = 0.0 if k == 0 else edge(phat, 0.0)
    high = 1.0 if k == n else edge(phat, 1.0)
    return low, high


@pytest.mark.parametrize("k,n", [(0, 10), (5, 10), (10, 10), (29, 50), (319, 500), (1, 2), (0, 2), (2, 2)])
def test_wilson_matches_the_definition(k, n):
    got = stats.wilson(k, n)
    want = wilson_by_bisection(k, n, stats.Z95)
    assert got == pytest.approx(want, abs=1e-9)


def test_wilson_known_values():
    assert stats.wilson(0, 10)[1] == pytest.approx(stats.Z95 ** 2 / (10 + stats.Z95 ** 2))
    low, high = stats.wilson(5, 10)
    assert (round(low, 4), round(high, 4)) == (0.2366, 0.7634)
    with pytest.raises(ValueError):
        stats.wilson(3, 2)


def test_mcnemar_exact_is_a_binomial_test():
    assert stats.mcnemar_exact(0, 5) == pytest.approx(2 / 32)
    assert stats.mcnemar_exact(3, 3) == 1.0
    want = 2 * sum(math.comb(30, i) for i in range(9)) / 2 ** 30
    assert stats.mcnemar_exact(22, 8) == pytest.approx(want)


def test_paired_table_and_mean_interval():
    a = {1: True, 2: True, 3: False, 4: False}
    b = {1: True, 2: False, 3: True, 4: False, 5: True}
    table = stats.paired(a, b)
    assert (table["seeds"], table["both"], table["only_first"], table["only_second"], table["neither"]) == (4, 1, 1, 1, 1)
    m = stats.mean_interval([1.0, 2.0, 3.0])
    assert m["mean"] == 2.0 and m["sd"] == 1.0
    assert m["high"] - m["mean"] == pytest.approx(stats.Z95 / math.sqrt(3))


# ---------------------------------------------------------------- report and data helpers


def test_repeat_check_detects_a_difference():
    rows = [{"mode": "train", "step": s, "loss": 1.0 / (s + 1), "grad_norm": 2.0, "lr": 1e-6 * s,
             "update_s": 0.1, "dataloading_s": 0.0} for s in (0, 50, 100)]
    assert report.repeat_check(rows, rows[:2])["bit_identical"] is True
    changed = [dict(r) for r in rows[:2]]
    changed[1]["loss"] += 1e-7
    result = report.repeat_check(rows, changed)
    assert result["bit_identical"] is False and result["compared_steps"] == 2
    assert result["largest_abs_difference"]["loss"] == pytest.approx(1e-7)


def test_public_path_hides_the_data_folder(tmp_path):
    assert report.public_path(pins.ROOT / "runs" / "1" / "train.rrd") == \
        "$IMV_DATA/diffusion_pusht_rerun/runs/1/train.rrd"
    assert report.public_path(tmp_path / "x.rrd") == "x.rrd"


def test_tree_digest_ignores_pycache_and_sees_changes(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "f.py").write_text("x = 1\n")
    first = pins.tree_digest(tmp_path)
    (tmp_path / "a" / "__pycache__").mkdir()
    (tmp_path / "a" / "__pycache__" / "f.pyc").write_bytes(b"\0")
    assert pins.tree_digest(tmp_path) == first
    (tmp_path / "a" / "f.py").write_text("x = 2\n")
    assert pins.tree_digest(tmp_path) != first


def test_build_data_dir_writes_the_layout_of_the_fork(tmp_path):
    if importlib.util.find_spec("datasets") is None:
        pytest.skip("datasets is not installed")
    import datasets

    import fetch

    snapshot = tmp_path / "snapshot"
    (snapshot / "data").mkdir(parents=True)
    (snapshot / "meta_data").mkdir()
    (snapshot / "videos").mkdir()
    table = datasets.Dataset.from_dict({"index": list(range(12)), "action": [[float(i), -float(i)] for i in range(12)]})
    table.to_parquet(str(snapshot / "data" / "train-00000-of-00001.parquet"))
    (snapshot / "README.md").write_text("---\nconfigs:\n- config_name: default\n  data_files:\n"
                                        "  - split: train\n    path: data/train-*\n---\n")
    # As in the Hugging Face cache: the data file is a link to a blob.
    blob = tmp_path / "blob.parquet"
    (snapshot / "data" / "train-00000-of-00001.parquet").rename(blob)
    (snapshot / "data" / "train-00000-of-00001.parquet").symlink_to(blob)
    built = fetch.build_data_dir(snapshot, tmp_path / "data", "lerobot/pusht")
    target = tmp_path / "data" / "lerobot" / "pusht"
    assert built["rows"] == 12 and built["columns"] == ["index", "action"]
    assert (target / "meta_data").resolve() == (snapshot / "meta_data").resolve()
    assert (target / "videos").resolve() == (snapshot / "videos").resolve()
    written = datasets.load_from_disk(str(target / "train"))
    assert written["action"][5] == [5.0, -5.0]
    assert fetch.table_digest({"b": {"sha256": "2"}, "a": {"sha256": "1"}}) == \
        fetch.table_digest({"a": {"sha256": "1"}, "b": {"sha256": "2"}})


# ---------------------------------------------------------------- release: requirements, notebook, model card


def test_requirements_export_has_each_version_of_uv_lock():
    ours = lock_versions((HERE / "env" / "uv.lock").read_text())
    lines = (HERE / "env" / "requirements.lock.txt").read_text().splitlines()
    exported = dict(re.match(r"([A-Za-z0-9_.\-\[\]]+)==([^ ;]+)", line).groups() for line in lines if line.strip())
    exported = {re.sub(r"\[.*\]", "", name): version for name, version in exported.items()}
    ours.pop("diffusion-pusht-rerun-lesson-env")
    assert exported == ours


def test_kaggle_notebook_is_built_from_the_current_files():
    sys.path.insert(0, str(HERE / "kaggle"))
    import build_notebook

    notebook = HERE / "kaggle" / f"{build_notebook.NAME}.ipynb"
    if not notebook.exists():
        pytest.skip("the notebook is not built yet")
    assert build_notebook.stale_files(notebook) == []
    cells = json.loads(notebook.read_text())["cells"]
    assert all(cell.get("outputs", []) == [] for cell in cells)
    sources = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    for index, source in enumerate(sources):
        if not source.startswith("%%"):
            compile(source, f"cell {index}", "exec")  # each code cell is valid Python
    assert f'"DPR_MODEL", "{pins.HF_REPO_ID}"' in "".join(sources)
    meta = build_notebook.kernel_metadata()
    assert meta["id"] == f"aytacozkan/{build_notebook.SLUG}" and meta["code_file"] == notebook.name
    assert meta["enable_gpu"] == "true" and meta["enable_internet"] == "true"
    assert len(build_notebook.TITLE) >= 5 and build_notebook.SLUG == re.sub(r"[^a-z0-9]+", "-", build_notebook.TITLE.lower())


def test_model_card_numbers_come_from_the_results(tmp_path):
    import stage_release

    results = HERE / "results"
    if not (results / "summary.json").exists() or not (results / "checkpoint.json").exists():
        pytest.skip("results/ holds no full run yet")
    summary = json.loads((results / "summary.json").read_text())
    text = stage_release.card(tmp_path, tmp_path, results)
    ours = summary["final_eval"]["ours"]
    assert text.startswith("---\nlicense: apache-2.0\n")
    assert f"value: {ours['pc_success']:.1f}" in text and stage_release.pct(ours) in text
    assert pins.FORK_COMMIT in text and pins.DATASET["revision"] in text
    record = json.loads((results / "checkpoint.json").read_text())
    assert record["files"]["model.safetensors"]["sha256"] in text


def test_stage_copy_records_sizes_and_hashes_without_paths(tmp_path):
    import hashlib

    import stage_release

    step_dir = tmp_path / "run" / "train" / "checkpoints" / "020000"
    (step_dir / "pretrained_model").mkdir(parents=True)
    for name in stage_release.FILES:
        (step_dir / "pretrained_model" / name).write_bytes(name.encode() * 3)
    (step_dir.parent / "last").symlink_to("020000")  # as in the fork: checkpoints/last links the newest step
    record = stage_release.copy(tmp_path / "run", tmp_path / "stage" / "model", tmp_path / "results")
    assert record["step"] == 20000 and record["repo_id"] == pins.HF_REPO_ID
    for name in stage_release.FILES:
        data = name.encode() * 3
        assert record["files"][name] == {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        assert (tmp_path / "stage" / "model" / name).read_bytes() == data
    saved = (tmp_path / "results" / "checkpoint.json").read_text()
    assert str(tmp_path) not in saved  # the public record holds no path
    assert (tmp_path / "stage" / "_manifests" / "model.tsv").exists()  # the internal list stays beside the folder


# ---------------------------------------------------------------- the parallel form of the job


def test_eval_shards_give_each_seed_once():
    for smoke in (False, True):
        mode = "smoke" if smoke else "full"
        shards = pins.eval_shards(smoke)
        seeds = [start + i for start, n, _ in shards for i in range(n)]
        assert seeds == list(range(pins.EVAL_START_SEED, pins.EVAL_START_SEED + pins.EVAL_EPISODES[mode]))
        assert all(batch <= n and n % batch == 0 for _, n, batch in shards)
    assert pins.eval_shards(False)[0] == (100000, 50, 50) and len(pins.eval_shards(False)) == 10


def test_extra_seed_runs_change_only_the_seed():
    for smoke in (False, True):
        main = pins.train_overrides(smoke)
        for seed in pins.EXTRA_SEEDS:
            other = pins.train_overrides(smoke, seed)
            assert [a for a, b in zip(main, other) if a != b] == [f"seed={pins.SEED}"]
            assert f"seed={seed}" in other
    assert pins.SEED not in pins.EXTRA_SEEDS and len(set(pins.EXTRA_SEEDS)) == 3


def test_merge_of_shards_keeps_each_episode_and_recomputes_the_means():
    import eval_shards

    def shard(start, successes, eval_s):
        episodes = [{"episode_ix": i, "seed": start + i, "success": ok, "max_reward": 1.0 if ok else 0.5,
                     "sum_reward": 10.0 * (i + 1)} for i, ok in enumerate(successes)]
        return {"per_episode": episodes, "aggregated": {"eval_s": eval_s}, "video_paths": [f"v{start}"]}

    merged = eval_shards.merge([shard(102, [False, True], 7.0), shard(100, [True, True], 5.0)], [8.0, 6.0])
    assert [e["seed"] for e in merged["per_episode"]] == [100, 101, 102, 103]
    assert [e["episode_ix"] for e in merged["per_episode"]] == [0, 1, 2, 3]
    assert merged["aggregated"]["pc_success"] == 75.0
    assert merged["aggregated"]["avg_max_reward"] == pytest.approx(0.875)
    assert merged["aggregated"]["eval_s"] == 8.0 and merged["aggregated"]["eval_s_sum_of_shards"] == 12.0
    with pytest.raises(ValueError):
        eval_shards.merge([shard(100, [True], 1.0), shard(102, [True], 1.0)])  # seed 101 is missing


def test_gpu_utilization_means_for_each_gpu_and_stage(tmp_path):
    lines = ["2026/12/08 10:00:00.000, 0, 90, 12000", "2026/12/08 10:00:00.000, 1, 10, 3000",
             "2026/12/08 10:00:30.000, 0, 70, 13000", "2026/12/08 10:00:30.000, 1, 30, 3500",
             "2026/12/08 10:01:00.000, 0, 0, 100", "garbage line"]
    (tmp_path / "gpu_util.csv").write_text("\n".join(lines) + "\n")
    from datetime import datetime

    end = int(datetime(2026, 12, 8, 10, 0, 30).timestamp())
    result = report.gpu_utilization(tmp_path, {"train": {"seconds": 30, "end_epoch": end}})
    assert result["job"]["0"] == {"mean_utilization_pc": 53.3, "max_memory_mib": 13000.0, "samples": 3}
    assert result["train"]["0"]["mean_utilization_pc"] == 80.0 and result["train"]["1"]["samples"] == 2


def test_run_pool_spreads_the_shards_over_the_gpus(tmp_path):
    import eval_shards

    command = [sys.executable, "-c", "import os, time; time.sleep(0.3); print(os.environ['CUDA_VISIBLE_DEVICES'])"]
    tasks = [(f"t{i}", command, tmp_path / f"t{i}.out") for i in range(6)]
    done = eval_shards.run_pool(tasks, ["1", "2", "3"], per_gpu=2)
    assert all(code == 0 for code, _ in done.values()) and len(done) == 6
    used = sorted((tmp_path / f"t{i}.out").read_text().strip() for i in range(6))
    assert used == ["1", "1", "2", "2", "3", "3"]  # each GPU got two of the six shards
