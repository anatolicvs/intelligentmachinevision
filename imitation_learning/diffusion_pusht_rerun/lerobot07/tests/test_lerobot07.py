"""Tests of the LeRobot 0.7 part of the diffusion PushT lesson (ours). Fast, no GPU, no network.

Run in the 0.7 environment (all tests) or in any Python with pytest (tests that need lerobot skip):
    CUDA_VISIBLE_DEVICES= $L07/venv/bin/python -m pytest -q imitation_learning/diffusion_pusht_rerun/lerobot07/tests
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import eval07  # noqa: E402
import fetch07  # noqa: E402
import pins07  # noqa: E402
import pool07  # noqa: E402
import report07  # noqa: E402
import run07  # noqa: E402

FORK_DIR = pins07.REPO / "third_party" / "lerobot-rerun-train-viz"
FORK_COMMIT = "4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4"


def fork_yaml(name: str) -> dict:
    """A YAML file of the fork at the pinned commit, read from the object store of the submodule."""
    yaml = pytest.importorskip("yaml")
    try:
        text = subprocess.run(["git", "-C", str(FORK_DIR), "show", f"{FORK_COMMIT}:{name}"], capture_output=True,
                              text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("the submodule third_party/lerobot-rerun-train-viz is not available")
    return yaml.safe_load(text)


def lerobot_file(relative: str) -> list[str]:
    """The lines of a file of the installed lerobot package."""
    lerobot = pytest.importorskip("lerobot")
    return (Path(lerobot.__file__).parent / relative).read_text().splitlines()


@pytest.fixture(autouse=True)
def default_length(monkeypatch):
    """A job with TRAIN_STEPS runs these tests too. They check the 20,000 steps of the lesson."""
    monkeypatch.delenv("TRAIN_STEPS", raising=False)


def parsed_config(smoke: bool = False):
    """TrainPipelineConfig of lerobot 0.7 from the flags of pins07, as lerobot-train parses them."""
    pytest.importorskip("lerobot")
    import draccus

    import lerobot.envs  # noqa: F401  (registers the environment types)
    import lerobot.policies  # noqa: F401  (registers the policy types)
    from lerobot.configs.train import TrainPipelineConfig

    return draccus.parse(TrainPipelineConfig, args=pins07.train_args(100000, "/nonexistent/out", "/nonexistent/data",
                                                                     smoke))


# ---------------------------------------------------------------- environment and pins


def test_lock_pins_lerobot_0_7_with_the_pusht_extra():
    project = (HERE / "env" / "pyproject.toml").read_text()
    assert '"lerobot[pusht,diffusion,training]==0.7.0"' in project
    lock = (HERE / "env" / "uv.lock").read_text()
    versions = dict(re.findall(r'\[\[package\]\]\nname = "([^"]+)"\nversion = "([^"]+)"', lock))
    assert versions["lerobot"] == pins07.LEROBOT_VERSION == "0.7.0"
    assert versions["gym-pusht"].startswith("0.1.")
    assert versions["torch"].startswith("2.15.")


def test_installed_lerobot_is_the_pinned_version():
    pytest.importorskip("lerobot")
    from importlib.metadata import version

    from lerobot.datasets.dataset_metadata import CODEBASE_VERSION

    assert version("lerobot") == pins07.LEROBOT_VERSION
    assert CODEBASE_VERSION == pins07.CODEBASE_VERSION == pins07.DATASET["tag"]


# The lines of lerobot 0.7.0 that the README cites: (file, line) -> text on that line.
CITED = {
    ("policies/diffusion/configuration_diffusion.py", 104): "n_obs_steps: int = 2",
    ("policies/diffusion/configuration_diffusion.py", 105): "horizon: int = 64",
    ("policies/diffusion/configuration_diffusion.py", 106): "n_action_steps: int = 32",
    ("policies/diffusion/configuration_diffusion.py", 118): "drop_n_last_frames: int = 7",
    ("policies/diffusion/configuration_diffusion.py", 125): "crop_shape: tuple[int, int] | None = None",
    ("policies/diffusion/configuration_diffusion.py", 127): 'pretrained_backbone_weights: str | None = "ResNet18',
    ("policies/diffusion/configuration_diffusion.py", 128): "use_group_norm: bool = False",
    ("policies/diffusion/configuration_diffusion.py", 130): "use_separate_rgb_encoder_per_camera: bool = True",
    ("policies/diffusion/configuration_diffusion.py", 140): "num_train_timesteps: int = 100",
    ("policies/diffusion/configuration_diffusion.py", 149): "num_inference_steps: int | None = None",
    ("policies/diffusion/configuration_diffusion.py", 159): "optimizer_lr: float = 1e-4",
    ("policies/diffusion/configuration_diffusion.py", 164): "scheduler_warmup_steps: int = 500",
    ("optim/optimizers.py", 96): "grad_clip_norm: float = 10.0",
    ("optim/factory.py", 41): "cfg.scheduler.build(optimizer, cfg.steps)",
    ("configs/default.py", 49): "use_imagenet_stats: bool = True",
    ("configs/default.py", 50): "video_backend: str = field(default_factory=get_safe_default_video_backend)",
    ("configs/default.py", 176): "use_async_envs: bool = True",
    ("configs/train.py", 65): "def _migrate_legacy_wandb_section(",
    ("configs/train.py", 146): "cudnn_deterministic: bool = False",
    ("configs/train.py", 148): "tf32: bool | None = True",
    ("configs/train.py", 151): "batch_size: int = 8",
    ("configs/train.py", 160): "steps: int = 100_000",
    ("configs/train.py", 186): "ema: EMAConfig | None = None",
    ("configs/accelerator.py", 348): 'mixed_precision: str = "no"',
    ("datasets/dataset_metadata.py", 64): 'CODEBASE_VERSION = "v3.0"',
    ("datasets/factory.py", 215): "if cfg.dataset.use_imagenet_stats:",
    ("datasets/video_utils.py", 222): "with av.open(video_path) as container:",
    ("scripts/lerobot_train.py", 363): "sampler = EpisodeAwareSampler(",
    ("scripts/lerobot_train.py", 370): "seed=cfg.seed if cfg.seed is not None else 0,",
    ("scripts/lerobot_train.py", 818): '"step_s": AverageMeter("step_s", ":.3f", reduction="max"),',
    ("utils/constants.py", 119): '"mean": [[[0.485]], [[0.456]], [[0.406]]]',
    ("scripts/lerobot_train.py", 568): "trackio_logger = TrackioLogger(cfg)",
    ("scripts/lerobot_train.py", 578): "if cfg.cudnn_deterministic:",
    ("scripts/lerobot_train.py", 580): "torch.backends.cudnn.benchmark = False",
    ("scripts/lerobot_train.py", 584): "torch.backends.cuda.matmul.allow_tf32 = cfg.tf32",
    ("scripts/lerobot_train.py", 907): "trackio_logger.log_dict(metrics_to_log, step)",
    ("scripts/lerobot_train.py", 810): '"loss": AverageMeter("loss", ":.3f", reduction="mean")',
    ("scripts/lerobot_train.py", 1019): 'trackio_logger.log_dict(metrics_to_log, step, mode="eval")',
    ("scripts/lerobot_eval.py", 584): "start_seed + (batch_ix * env.num_envs)",
    ("scripts/lerobot_eval.py", 829): "torch.backends.cudnn.benchmark = True",
    ("scripts/lerobot_eval.py", 833): "set_seed(cfg.seed)",
    ("scripts/lerobot_eval.py", 1001): 'max_rewards=[ep["max_reward"] for ep in per_episode]',
    ("common/train_utils.py", 408): "save_optimizer_state(optimizer, save_dir)",
}


@pytest.mark.parametrize("where", sorted(CITED))
def test_cited_lines_of_lerobot_0_7(where):
    relative, line = where
    assert CITED[where] in lerobot_file(relative)[line - 1]


# ---------------------------------------------------------------- the recipe against the fork


def test_recipe_flags_give_the_fork_values():
    fork = fork_yaml("lerobot/configs/policy/diffusion.yaml")
    default = fork_yaml("lerobot/configs/default.yaml")
    cfg = parsed_config()
    policy = cfg.policy
    same_name = ["n_obs_steps", "horizon", "n_action_steps", "vision_backbone", "crop_is_random",
                 "pretrained_backbone_weights", "use_group_norm", "spatial_softmax_num_keypoints", "kernel_size",
                 "n_groups", "diffusion_step_embed_dim", "use_film_scale_modulation", "noise_scheduler_type",
                 "num_train_timesteps", "beta_schedule", "beta_start", "beta_end", "prediction_type", "clip_sample",
                 "clip_sample_range", "num_inference_steps", "do_mask_loss_for_padding"]
    for key in same_name:
        assert getattr(policy, key) == fork["policy"][key], key
    assert list(policy.crop_shape) == fork["policy"]["crop_shape"]
    assert list(policy.down_dims) == fork["policy"]["down_dims"]
    training = fork["training"]
    assert cfg.batch_size == training["batch_size"]
    assert policy.optimizer_lr == training["lr"]
    assert list(policy.optimizer_betas) == training["adam_betas"]
    assert policy.optimizer_eps == training["adam_eps"]
    assert policy.optimizer_weight_decay == training["adam_weight_decay"]
    assert policy.scheduler_name == training["lr_scheduler"]
    assert policy.scheduler_warmup_steps == training["lr_warmup_steps"]
    assert policy.get_optimizer_preset().grad_clip_norm == training["grad_clip_norm"]
    assert type(policy.get_optimizer_preset()).__name__ == "AdamConfig"  # torch.optim.Adam, as train.py L75
    assert policy.drop_n_last_frames == training["drop_n_last_frames"]
    assert cfg.eval.batch_size == fork["eval"]["batch_size"]
    assert cfg.eval.n_episodes == fork["eval"]["n_episodes"]
    assert cfg.eval.use_async_envs == default["eval"]["use_async_envs"]
    assert cfg.num_workers == default["training"]["num_workers"]
    assert cfg.dataset.video_backend == default["video_backend"]
    assert cfg.accelerator.mixed_precision == "no" and default["use_amp"] is False
    assert cfg.ema is None  # diffusion.yaml lines 4 and 5 of the fork: no EMA
    # The training command of the fork part (pins.TRAIN_OVERRIDES): steps, log and evaluation interval, seed.
    assert (cfg.steps, cfg.log_freq, cfg.env_eval_freq, cfg.seed) == (20000, 50, 1500, 100000)
    assert cfg.save_freq == 20000
    assert cfg.dataset.revision == pins07.DATASET["revision"]
    assert cfg.tf32 is None and cfg.cudnn_deterministic is True


def test_the_policy_has_the_parameter_count_of_the_fork_run():
    torch = pytest.importorskip("torch")
    cfg = parsed_config()
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

    policy_cfg = cfg.policy
    policy_cfg.device = "cpu"
    policy_cfg.input_features = {"observation.image": PolicyFeature(FeatureType.VISUAL, (3, 96, 96)),
                                 "observation.state": PolicyFeature(FeatureType.STATE, (2,))}
    policy_cfg.output_features = {"action": PolicyFeature(FeatureType.ACTION, (2,))}
    torch.manual_seed(0)
    policy = DiffusionPolicy(policy_cfg)
    count = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    fork = json.loads((HERE.parent / "results" / "summary.json").read_text())
    assert count == fork["train"]["learnable_parameters"] == 262709026


def test_train_steps_changes_only_the_length(monkeypatch):
    short = pins07.train_args(100000, "OUT", "DATA")
    monkeypatch.setenv("TRAIN_STEPS", "200000")
    long = pins07.train_args(100000, "OUT", "DATA")
    changed = {b for a, b in zip(short, long) if a != b}
    assert changed == {"--steps=200000", "--save_freq=200000", "--env_eval_freq=10000"}
    assert pins07.train_args(100000, "OUT", "DATA", smoke=True).count("--steps=1000") == 1


def test_smoke_changes_only_its_keys_and_the_steps():
    full = pins07.train_args(100003, "OUT", "DATA")
    smoke = pins07.train_args(100003, "OUT", "DATA", smoke=True)
    assert len(full) == len(smoke)
    differ = {a.split("=", 1)[0] for a, b in zip(full, smoke) if a != b}
    assert differ == set(pins07.SMOKE) | {"--steps"}
    assert "--seed=100003" in full and "--output_dir=OUT" in full and "--dataset.root=DATA" in full
    assert "--num_workers=4" in full and "--num_workers=12" in pins07.train_args(100003, "OUT", "DATA", workers=12)
    assert not any(a.startswith("--num_workers") for a in pins07.RECIPE)


def test_fork_stats_are_the_override_of_the_fork():
    fork = fork_yaml("lerobot/configs/policy/diffusion.yaml")["override_dataset_stats"]
    assert fetch07.FORK_STATS["observation.state"] == {k: fork["observation.state"][k] for k in ("min", "max")}
    assert fetch07.FORK_STATS["action"] == {k: fork["action"][k] for k in ("min", "max")}
    for kind in ("mean", "std"):
        assert fetch07.FORK_STATS["observation.image"][kind] == fetch07.flat(fork["observation.image"][kind])


def test_stats_table_reports_the_largest_difference():
    stats = {"observation.image": {"mean": [[[0.5]], [[0.5]], [[0.6]]], "std": [[[0.5]]] * 3},
             "observation.state": {"min": [13.456424, 32.938293], "max": [496.14618, 510.9579]},
             "action": {"min": [12.0, 25.0], "max": [511.0, 510.0]}}
    table = fetch07.stats_table(stats)
    assert table["observation.image"]["mean"]["largest_abs_difference"] == pytest.approx(0.1)
    assert table["observation.state"]["min"]["largest_abs_difference"] == 0
    assert table["action"]["max"]["largest_abs_difference"] == 1.0


# ---------------------------------------------------------------- the wrapper of lerobot-train


def test_jsonl_logger_writes_each_call(tmp_path):
    log = tmp_path / "log.jsonl"
    logger = run07.make_logger_class(log)(cfg=None)
    logger.log_dict({"loss": 0.5, "lr": 1e-4, "steps": 50}, 50)
    logger.log_dict({"pc_success": 12.0, "overall": {"avg_max_reward": 0.7, "video_paths": ["a"]}}, 1500, mode="eval")
    logger.log_video("/x/eval_episode_0.mp4", 1500, mode="eval")
    logger.log_policy(Path("/x/checkpoints/005000"))
    logger.finish()
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert rows[0] == {"mode": "train", "step": 50, "loss": 0.5, "lr": 1e-4, "steps": 50}
    assert rows[1] == {"mode": "eval", "step": 1500, "pc_success": 12.0, "overall/avg_max_reward": 0.7}
    assert [r["mode"] for r in rows[2:]] == ["eval_video", "checkpoint", "finish"]
    assert rows[3]["checkpoint"] == "005000"


def test_logger_writes_tensorboard_events(tmp_path):
    pytest.importorskip("tensorboard")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    logger = run07.make_logger_class(tmp_path / "log.jsonl", tmp_path / "tb", ["--seed=1"])(cfg=None)
    logger.log_dict({"loss": 0.5, "lr": 1e-4, "gpu_mem_gb": 5.7, "steps": 50}, 50)
    logger.log_dict({"pc_success": 12.0, "avg_sum_reward": 40.0, "eval_s": 61.0,
                     "overall": {"avg_max_reward": 0.7}}, 1500, mode="eval")
    logger.finish()
    events = EventAccumulator(str(tmp_path / "tb"))
    events.Reload()
    tags = events.Tags()["scalars"]
    assert {"train/loss", "train/lr", "train/gpu_mem_gb", "eval/pc_success", "eval/avg_max_reward",
            "eval/avg_sum_reward", "eval/eval_s"} == set(tags)
    assert [(e.step, e.value) for e in events.Scalars("eval/pc_success")] == [(1500, 12.0)]
    assert "lerobot_train_flags" in str(events.Tags()["tensors"])


def test_tensorboard_dir(monkeypatch):
    monkeypatch.delenv("TENSORBOARD_ROOT", raising=False)
    assert run07.tensorboard_dir("diffusion_lerobot07_seed1", "/out") == Path("/out/tensorboard")
    monkeypatch.setenv("TENSORBOARD_ROOT", "/tb")
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    assert run07.tensorboard_dir("diffusion_lerobot07_seed1", "/out") == Path(
        "/tb/diffusion_pusht_rerun/diffusion_lerobot07_seed1_42")


def test_patch_logger_replaces_the_class_that_lerobot_train_imports(tmp_path):
    pytest.importorskip("lerobot")
    import lerobot.common.trackio_utils as trackio_utils

    original = trackio_utils.TrackioLogger
    try:
        run07.patch_logger(tmp_path / "log.jsonl")
        from lerobot.common.trackio_utils import TrackioLogger

        assert TrackioLogger.__name__ == "JsonlLogger"
    finally:
        trackio_utils.TrackioLogger = original


def test_spawned_workers_decode_with_one_thread(tmp_path):
    """multiprocessing spawn runs the main file of the parent as __mp_main__ (runpy.run_path) in each worker."""
    pytest.importorskip("lerobot")
    probe = ("import runpy, sys; runpy.run_path(sys.argv[1], run_name='__mp_main__'); "
             "from lerobot.datasets import video_utils; print(type(video_utils.av).__name__)")
    out = subprocess.run([sys.executable, "-c", probe, str(HERE / "run07.py")], capture_output=True, text=True,
                         check=True, cwd=tmp_path)
    assert out.stdout.strip() == "OneThreadAv"


def test_one_decoder_thread_gives_the_same_frames():
    pytest.importorskip("lerobot")
    import torch

    from lerobot.datasets import video_utils

    video = pins07.ROOT / "data" / "pusht" / fetch07.VIDEO
    if not video.exists():
        pytest.skip("the data set is not fetched (fetch07.py)")
    times = [[0.0, 0.1], [12.3, 12.4], [1000.0, 1000.1], [2564.8, 2564.9]]
    stock = [video_utils.decode_video_frames_pyav(video, ts, 1e-4) for ts in times]
    original = video_utils.av
    try:
        run07.one_decoder_thread()
        assert isinstance(video_utils.av, run07.OneThreadAv)
        one = [video_utils.decode_video_frames_pyav(video, ts, 1e-4) for ts in times]
    finally:
        video_utils.av = original
    assert all(torch.equal(a, b) for a, b in zip(stock, one))


def test_run07_needs_the_logger_flag():
    with pytest.raises(SystemExit):
        run07.main(["--log", "x.jsonl", "--", "--policy.type=diffusion"])
    assert "--trackio.enable=true" in pins07.RUNTIME


def test_skip_optimizer_state_keeps_metadata_and_skips_optimizer_file(tmp_path):
    pytest.importorskip("lerobot")
    import torch
    from lerobot.common import train_utils
    from lerobot.optim import optimizers

    cfg = parsed_config(smoke=True)
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss = model(torch.zeros(2, 4)).sum()
    loss.backward()
    optimizer.step()
    orig_train_utils = train_utils.save_optimizer_state
    orig_optimizers = optimizers.save_optimizer_state
    try:
        run07.skip_optimizer_state()
        train_utils.save_training_state(tmp_path, 1000, cfg, optimizer=optimizer)
    finally:
        train_utils.save_optimizer_state = orig_train_utils
        optimizers.save_optimizer_state = orig_optimizers
    state_dir = tmp_path / "training_state"
    assert (state_dir / "training_step.json").exists()
    assert not (state_dir / "optimizer_state.safetensors").exists()


# ---------------------------------------------------------------- evaluation shards


def test_eval_shards_give_each_seed_once():
    for smoke, total in ((False, 500), (True, 100)):
        shards = pins07.eval_shards(smoke)
        seeds = [start + i for start, n, _ in shards for i in range(n)]
        assert seeds == list(range(100000, 100000 + total))
        assert all(batch == n == 50 for _, n, batch in shards)
    shards = pins07.eval_shards(False, 125)
    assert [s[0] for s in shards] == [100000, 100125, 100250, 100375] and all(b == n == 125 for _, n, b in shards)
    assert [start + i for start, n, _ in pins07.eval_shards(False, 300) for i in range(n)] == list(range(100000, 100500))


def shard_info(start: int, successes: list[bool]) -> tuple[int, dict]:
    n = len(successes)
    metrics = {"successes": successes, "max_rewards": [0.9 if s else 0.5 for s in successes],
               "sum_rewards": [float(i) for i in range(n)], "video_paths": []}
    return start, {"per_task": [{"task_group": "PushT-v0", "task_id": 0, "metrics": metrics}],
                   "overall": {"n_episodes": n, "eval_s": 10.0 + start % 7}}


def test_merge_gives_each_episode_its_seed_and_the_means():
    merged = eval07.merge([shard_info(100002, [True, False]), shard_info(100000, [False, True])])
    assert [e["seed"] for e in merged["per_episode"]] == [100000, 100001, 100002, 100003]
    assert [e["success"] for e in merged["per_episode"]] == [False, True, True, False]
    assert merged["aggregated"]["pc_success"] == 50.0
    assert merged["aggregated"]["avg_max_reward"] == pytest.approx(0.7)


def test_merge_rejects_a_gap_and_a_second_task():
    with pytest.raises(ValueError):
        eval07.merge([shard_info(100000, [True]), shard_info(100002, [True])])
    start, info = shard_info(100000, [True])
    info["per_task"].append(info["per_task"][0])
    with pytest.raises(ValueError):
        eval07.merge([(start, info)])


def test_eval_command_is_lerobot_eval_with_the_shard_seed(tmp_path):
    command = eval07.shard_command("lerobot-eval", tmp_path, "seed100000", "/ckpt", 100050, 50, 50)
    assert command[0] == "lerobot-eval"
    assert "--seed=100050" in command and "--eval.n_episodes=50" in command and "--eval.batch_size=50" in command
    assert "--policy.path=/ckpt" in command and "--eval.use_async_envs=false" in command
    assert f"--output_dir={tmp_path / 'eval_seed100000' / 'shard_100050'}" in command


# ---------------------------------------------------------------- the pool


def test_parse_layout():
    assert pool07.parse_layout("1 2 1 2") == {"0": 1, "1": 2, "2": 1, "3": 2}
    assert pool07.parse_layout("1 1 1 1", ngpu=2) == {"0": 2, "1": 2}
    with pytest.raises(ValueError):
        pool07.parse_layout("1 0")


def test_run_pool_keeps_the_capacity_of_each_gpu(tmp_path):
    script = "import os, time; print(os.environ['CUDA_VISIBLE_DEVICES']); time.sleep(0.4)"
    tasks = [(str(i), [sys.executable, "-c", script], tmp_path / f"{i}.out") for i in range(6)]
    done = pool07.run_pool(tasks, {"0": 1, "1": 2}, poll_s=0.05)
    assert sorted(done) == [str(i) for i in range(6)]
    assert all(v["exit"] == 0 for v in done.values())
    for i, v in done.items():
        assert (tmp_path / f"{i}.out").read_text().strip() == str(v["gpu"])
    for gpu, cap in ((0, 1), (1, 2)):
        spans = [(v["start"], v["end"]) for v in done.values() if v["gpu"] == gpu]
        for t in [s for s, _ in spans]:
            assert sum(1 for s, e in spans if s <= t < e) <= cap
    assert done["0"]["gpu"] == 1 and done["1"]["gpu"] == 0  # the GPU with the most free places first


def test_train_tasks_run_run07_for_each_seed(tmp_path):
    tasks, cwd = pool07.train_tasks(tmp_path, [100000, 100001], "python", smoke=True, workers=9)
    assert [t[0] for t in tasks] == ["100000", "100001"]
    command = tasks[1][1]
    assert command[1].endswith("run07.py") and "--seed=100001" in command and "--num_workers=9" in command
    assert "--no-optimizer-state" in command
    assert command[command.index("--tensorboard-name") + 1] == "diffusion_lerobot07-pilot_seed100001"
    assert f"--output_dir={tmp_path / 'seeds' / '100001' / 'train'}" in command
    assert cwd["100001"] == tmp_path / "seeds" / "100001"
    kept, _ = pool07.train_tasks(tmp_path, [100000], "python", smoke=True, keep_optimizer_state=True)
    assert "--no-optimizer-state" not in kept[0][1]


# ---------------------------------------------------------------- statistics and report


def t_cdf(t: float, df: int, n: int = 20000) -> float:
    """CDF of Student's t by the midpoint rule on the density, an independent check of T975."""
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    h = t / n
    return 0.5 + sum(c * (1 + ((i + 0.5) * h) ** 2 / df) ** (-(df + 1) / 2) for i in range(n)) * h


@pytest.mark.parametrize("df", [1, 2, 3, 5, 7, 11, 15, 30])
def test_t975_is_the_quantile_of_student_t(df):
    assert t_cdf(report07.T975[df - 1], df) == pytest.approx(0.975, abs=2e-6)


@pytest.mark.parametrize("df, value", [(30, 2.042272), (31, 2.039513), (60, 2.000298), (120, 1.979930)])
def test_t975_above_the_table(df, value):
    assert report07.t975(df) == pytest.approx(value, abs=2e-6)


def test_seed_interval():
    out = report07.seed_interval([30.0, 40.0, 50.0, 40.0])
    assert out["mean"] == 40.0
    assert out["sd"] == pytest.approx(math.sqrt(200 / 3))
    assert out["high"] - out["mean"] == pytest.approx(3.182446 * math.sqrt(200 / 3) / 2)
    with pytest.raises(ValueError):
        report07.seed_interval([1.0])


def test_newcombe_matches_the_example_of_newcombe_1998():
    # Newcombe, Statistics in Medicine 17 (1998) 873-890, Table II: 56/70 against 48/80, method 10.
    d, low, high = report07.newcombe(56, 70, 48, 80)
    assert (d, round(low, 4), round(high, 4)) == (pytest.approx(0.2), 0.0524, 0.3339)


def test_a_seed_gives_another_start_in_gym_pusht_0_1_8():
    """gym-pusht 0.1.5 (fork part) drew the start from np.random.RandomState(seed); 0.1.6 and later use the
    generator of the environment. The same seed therefore starts another episode."""
    pytest.importorskip("gym_pusht")
    import gymnasium as gym
    import numpy as np

    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos")
    env.reset(seed=100000)
    agent = tuple(env.unwrapped.agent.position)
    env.close()
    old = np.random.RandomState(seed=100000)
    assert (old.randint(50, 450), old.randint(50, 450)) == (235, 124)
    assert agent == (113.0, 100.0)


def test_split_log_reads_the_keys_of_lerobot_train():
    rows = [{"mode": "train", "step": 50, "loss": 0.3, "grad_norm": 2.0, "lr": 1e-5, "update_s": 0.05},
            {"mode": "eval", "step": 1500, "pc_success": 4.0, "avg_sum_reward": 40.0, "eval_s": 60.0,
             "overall/avg_max_reward": 0.6, "overall/n_episodes": 50},
            {"mode": "eval", "step": 1500, "eval_loss": 0.1}, {"mode": "checkpoint", "checkpoint": "005000"}]
    train, evals = report07.split_log(rows)
    assert train == [{"step": 50, "loss": 0.3, "grad_norm": 2.0, "lr": 1e-5, "update_s": 0.05}]
    assert evals == [{"step": 1500, "pc_success": 4.0, "avg_max_reward": 0.6, "avg_sum_reward": 40.0, "n": 50,
                      "eval_s": 60.0}]


def test_gpu_and_cpu_tables(tmp_path):
    now = time.time()
    stamp = time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(now))
    (tmp_path / "gpu_util.csv").write_text(f"{stamp}.000, 0, 80, 7000, 140000\n{stamp}.000, 1, 40, 14000, 140000\n"
                                           "bad line\n")
    (tmp_path / "cpu_load.csv").write_text(f"{int(now)},12.5,40\n{int(now) + 5},13.5,60\n")
    stages = {"train": {"exit": 0, "seconds": 20, "end_epoch": int(now) + 10}}
    gpu = report07.gpu_table(tmp_path, stages)
    assert gpu["job"]["1"]["max_memory_pc"] == 10.0 and gpu["train"]["0"]["mean_utilization_pc"] == 80.0
    cpu = report07.cpu_table(tmp_path, stages)
    assert cpu["train"]["mean_busy_pc"] == 50.0 and cpu["job"]["mean_load_1min"] == 13.0


def test_throughput_per_gpu_and_node():
    def train(step_s):
        return [{"step": 50 * (i + 1), "step_s": s} for i, s in enumerate(step_s)]

    runs = {1: {"gpu": 0, "train": train([9.0, 0.1, 0.1, 0.1])},
            2: {"gpu": 1, "train": train([9.0, 0.2, 0.2, 0.2])}, 3: {"gpu": 1, "train": train([9.0, 0.2, 0.2, 0.2])}}
    record = {"capacity": {"0": 1, "1": 2}, "runs": {"1": {"start": 0, "end": 100}, "2": {"start": 0, "end": 200},
                                                     "3": {"start": 10, "end": 210}}}
    out = report07.throughput(runs, record)
    assert out["0"]["steps_per_s_gpu_at_once"] == pytest.approx(10.0)
    assert out["1"]["steps_per_s_gpu_at_once"] == pytest.approx(10.0)
    assert out["1"]["wall_steps_per_s"] == pytest.approx(400 / 210)
    assert out["node"] == {"runs": 3, "wall_s": 210, "wall_steps_per_s": pytest.approx(600 / 210)}


def test_throughput_ignores_single_row_nan():
    runs = {1: {"gpu": 0, "train": [{"step": 50, "step_s": 1.0}]},
            2: {"gpu": 0, "train": [{"step": 50, "step_s": 1.0}, {"step": 100, "step_s": 0.25}]}}
    record = {"capacity": {"0": 2}, "runs": {"1": {"start": 0, "end": 50}, "2": {"start": 0, "end": 100}}}
    out = report07.throughput(runs, record)
    assert out["0"]["steps_per_s_gpu_at_once"] == pytest.approx(8.0)


def test_figures_handles_partial_runs_and_smoke_episode_count(tmp_path):
    pytest.importorskip("matplotlib")
    runs = {
        100000: {"gpu": 0, "train": [{"step": 50, "loss": 0.8, "grad_norm": 5.0},
                                     {"step": 100, "loss": 0.2, "grad_norm": 2.0}],
                 "eval": [{"step": 500, "pc_success": 0.0}, {"step": 1000, "pc_success": 2.0}]},
        100001: {"gpu": 0, "train": [{"step": 50, "loss": 0.9, "grad_norm": 6.0}],
                 "eval": [{"step": 500, "pc_success": 0.0}]},
    }
    final = {
        "seed100000": {"n": 100, "successes": 0, "pc_success": 0.0, "wilson95_low": 3e-16, "wilson95_high": 3.7,
                       "seeds": [100000, 100099]},
        "published": {"n": 100, "successes": 64, "pc_success": 64.0, "wilson95_low": 54.2, "wilson95_high": 72.7,
                      "seeds": [100000, 100099]},
    }
    names = report07.figures(tmp_path, runs, final, {}, None)
    assert names == ["fig_training_07.png", "fig_eval_during_training_07.png", "fig_final_eval_07.png"]
    assert all((tmp_path / n).stat().st_size > 1000 for n in names)


def test_public_path_hides_the_data_folder(tmp_path):
    assert report07.public_path(pins07.ROOT / "runs" / "1") == "$IMV_DATA/diffusion_pusht_rerun/lerobot07/runs/1"
    assert report07.public_path(tmp_path / "x") == "x"


def test_published_snapshot_is_the_pinned_commit():
    path = pins07.published_snapshot()
    assert path.name == pins07.PUBLISHED["revision"]
    assert path.parent.parent.name == "models--lerobot--diffusion_pusht"
    assert pins07.LEGACY_REVISION != pins07.PUBLISHED["revision"]
