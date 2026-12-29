"""Pins and command lines of the LeRobot 0.7 part of the diffusion PushT lesson (ours).

install_env.sh, fetch07.py, eval07.py, report07.py and slurms/diffusion_pusht_lerobot07.sh read this file.
fetch07.py downloads the Hub files once and checks each pinned hash; the GPU job then runs offline.

`python pins07.py train SEED [smoke]` prints the lerobot-train flags of one training seed, one for each line.
"""

from __future__ import annotations

import os
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
LESSON = HERE.parent
REPO = HERE.parents[2]

# The data folder: environment, data set, Hugging Face cache, runs.
ROOT = pathlib.Path(os.environ.get("LEROBOT07_ROOT")
                    or pathlib.Path(os.environ.get("IMV_DATA") or pathlib.Path.home() / "imv_data")
                    / "diffusion_pusht_rerun" / "lerobot07")

LEROBOT_VERSION = "0.7.0"
# lerobot/datasets/dataset_metadata.py line 64 of lerobot 0.7.0. Without --dataset.revision, LeRobot 0.7 loads the
# Hub tag of this name. The fork of July 2024 loaded the branch v1.5.
CODEBASE_VERSION = "v3.0"

# Training data: lerobot/pusht at the commit of the tag v3.0 (Hub API, refs of lerobot/pusht, 2026-12-11).
# Format v3.0: one parquet file and one MP4 file hold all 206 episodes. fetch07.py checks each SHA-256.
DATASET = {
    "repo": "lerobot/pusht",
    "tag": "v3.0",
    "revision": "b1c3ecbae7f244acc039a3dbc255a00dad1372b9",
    "episodes": 206,
    "frames": 25650,
    "files": {
        "data/chunk-000/file-000.parquet":
            "9abc0431f12d10c33b5b37b1bf1e6e557c8ae1c8c29fb86658969e48fcbbbf01",
        "meta/episodes/chunk-000/file-000.parquet":
            "bc1226f33d3d1635ec1954f9942073709be8e106fde5f4f16b9d52edc4e0ebc4",
        "meta/info.json":
            "0b46becc21ad92b117da1e95daf44110bb21d0bde75638b4ad167c8ccd959d38",
        "meta/stats.json":
            "2a58f97df48893274c587fdf09f5cecb31fe385b1e188a82197a8972ccfb9d6d",
        "meta/tasks.parquet":
            "95535f5152771bc0a6ab0fd93d23d7c1fecd9b7a13dc117852dfdd94f5b2c711",
        "videos/observation.image/chunk-000/file-000.mp4":
            "f58d11857651dad5983c021b56a50a68a6ce19068834c1fb5cac099219fb3a78",
    },
}

# The published policy in the format of LeRobot 0.7: lerobot/diffusion_pusht, branch main ("Migrate checkpoint to
# LeRobot policy processors (#4)", 2026-11-30). Its model card: LeRobot commit 3c0a209, 200,000 steps, the
# checkpoint of step 175,000. These are other weights than the branch v1.1 of the fork part (2024).
PUBLISHED = {
    "repo": "lerobot/diffusion_pusht",
    "branch": "main",
    "revision": "046fc281b07dcb97b191aaf3d48b457347f3dabe",
    "files": ["README.md", "config.json", "train_config.json", "model.safetensors", "eval_info.json",
              "policy_preprocessor.json", "policy_preprocessor_step_3_normalizer_processor.safetensors",
              "policy_postprocessor.json", "policy_postprocessor_step_0_unnormalizer_processor.safetensors"],
    "model_size": 1050861472,
    "model_sha256": "42bddc7d0fe1ef928d708c207a2c9bb8ab7166c2d2b28d3c6abb955e18fb7594",
}
# The checkpoint of the fork part (pins.REFERENCE of the lesson): branch v1.1, Hydra format of July 2024.
LEGACY_REVISION = "859723ffc87bb0a43d8bbc41e8913deb69b5317a"

# Training seeds. 100000 is the seed of the fork run (diffusion.yaml line 7 of the fork). A job with N runs trains
# the seeds 100000 to 100000 + N - 1 (pool07.py).
FIRST_SEED = 100000
STEPS = {"full": 20000, "smoke": 1000}
# TRAIN_STEPS=200000 trains longer with the same recipe: one checkpoint at the end, an evaluation every 10,000 steps.
LONG_EVAL_FREQ = 10000

# The flags of lerobot-train that set the recipe of the fork run. Each value is the value of the fork:
# lerobot/configs/policy/diffusion.yaml (fork commit 4e3c0ef) or the training command of the fork's README.
# tests/test_lerobot07.py parses these flags with the TrainPipelineConfig of lerobot 0.7.0 and compares each
# value with diffusion.yaml of the fork.
RECIPE = [
    "--policy.type=diffusion",
    "--env.type=pusht",
    "--env.task=PushT-v0",
    "--dataset.repo_id=lerobot/pusht",
    f"--dataset.revision={DATASET['revision']}",
    "--batch_size=64",
    "--log_freq=50",
    "--env_eval_freq=1500",
    "--eval.n_episodes=50",
    "--eval.batch_size=50",
    "--eval.use_async_envs=false",
    "--policy.n_obs_steps=2",
    "--policy.horizon=16",
    "--policy.n_action_steps=8",
    "--policy.drop_n_last_frames=7",
    "--policy.vision_backbone=resnet18",
    "--policy.crop_shape=[84,84]",
    "--policy.crop_is_random=true",
    "--policy.pretrained_backbone_weights=null",
    "--policy.use_group_norm=true",
    "--policy.spatial_softmax_num_keypoints=32",
    "--policy.use_separate_rgb_encoder_per_camera=false",
    "--policy.down_dims=[512,1024,2048]",
    "--policy.kernel_size=5",
    "--policy.n_groups=8",
    "--policy.diffusion_step_embed_dim=128",
    "--policy.use_film_scale_modulation=true",
    "--policy.noise_scheduler_type=DDPM",
    "--policy.num_train_timesteps=100",
    "--policy.beta_schedule=squaredcos_cap_v2",
    "--policy.beta_start=0.0001",
    "--policy.beta_end=0.02",
    "--policy.prediction_type=epsilon",
    "--policy.clip_sample=true",
    "--policy.clip_sample_range=1.0",
    "--policy.num_inference_steps=null",
    "--policy.do_mask_loss_for_padding=false",
    "--policy.optimizer_lr=0.0001",
    "--policy.optimizer_betas=[0.95,0.999]",
    "--policy.optimizer_eps=1e-08",
    "--policy.optimizer_weight_decay=1e-06",
    "--policy.scheduler_name=cosine",
    "--policy.scheduler_warmup_steps=500",
]
# Run settings: no effect on the recipe. tf32=null keeps the PyTorch defaults, as in the fork run: TF32 in cuDNN
# convolutions, full FP32 in matrix products. cudnn_deterministic: the fork run used deterministic kernels too.
# The video decoder of the fork: video_backend pyav (lerobot/configs/default.yaml line 31 of the fork).
# num_workers (train_args): DataLoader processes that decode the frames. The sampler draws the order of the samples
# in the main process from the seed alone (lerobot_train.py lines 363-371), and the frames do not depend on the
# process that decodes them, so the number changes the speed only. The fork run used 4.
# save_freq 20000: one checkpoint at the end of a run (the fork run saved every 5,000 steps).
RUNTIME = [
    "--save_freq=20000",
    "--policy.device=cuda",
    "--policy.push_to_hub=false",
    "--dataset.video_backend=pyav",
    "--tf32=null",
    "--cudnn_deterministic=true",
    "--trackio.enable=true",
    "--job_name=diffusion_pusht",
]
# SMOKE=1: the pilot. The same command, 1,000 steps, an evaluation of 50 episodes every 500 steps. It measures the
# step time and the time of one evaluation during training, with 1 and with 2 runs on one GPU.
SMOKE = {"--save_freq": "1000", "--env_eval_freq": "500"}

# Final evaluation: the protocol of the fork part. 500 episodes, seeds 100000 to 100499, shards of 50 episodes,
# 50 environments in one batch. Each shard is one lerobot-eval process with --seed=START. The short test runs
# 2 full shards, so that it measures the GPU memory of one shard.
EVAL_START_SEED = 100000
EVAL_EPISODES = {"full": 500, "smoke": 100}
EVAL_SHARD = {"full": 50, "smoke": 50}
EVAL_RUNTIME = ["--env.type=pusht", "--policy.device=cuda", "--eval.use_async_envs=false", "--tf32=null"]


def mode(smoke: bool) -> str:
    return "smoke" if smoke else "full"


def long_steps() -> int | None:
    """The step count of a longer training, or None for the 20,000 steps of the lesson."""
    return int(os.environ["TRAIN_STEPS"]) if os.environ.get("TRAIN_STEPS") else None


def seeds(count: int) -> list[int]:
    """The training seeds of a job with COUNT runs: FIRST_SEED, FIRST_SEED + 1, ..."""
    return [FIRST_SEED + i for i in range(count)]


def train_args(seed: int, output_dir: str, dataset_root: str, smoke: bool = False, workers: int = 4) -> list[str]:
    """The lerobot-train flags of one training run."""
    args = [*RECIPE, f"--steps={STEPS[mode(smoke)]}", f"--seed={seed}", f"--output_dir={output_dir}",
            f"--dataset.root={dataset_root}", f"--num_workers={workers}", *RUNTIME]
    change = SMOKE if smoke else {}
    if not smoke and long_steps():
        change = {"--steps": long_steps(), "--save_freq": long_steps(), "--env_eval_freq": LONG_EVAL_FREQ}
    if change:
        args = [f"{a.split('=', 1)[0]}={change[a.split('=', 1)[0]]}" if a.split("=", 1)[0] in change else a
                for a in args]
    return args


def eval_shards(smoke: bool, size: int | None = None) -> list[tuple[int, int, int]]:
    """(first seed, episodes, environments in one batch) of each shard of the final evaluation. SIZE replaces the
    default shard size: a shard of SIZE episodes runs SIZE environments in one batch."""
    total, size = EVAL_EPISODES[mode(smoke)], size or EVAL_SHARD[mode(smoke)]
    return [(EVAL_START_SEED + start, min(size, total - start), min(size, total - start))
            for start in range(0, total, size)]


def eval_args(policy_path: str, output_dir: str, start: int, n: int, batch: int) -> list[str]:
    """The lerobot-eval flags of one shard."""
    return [f"--policy.path={policy_path}", f"--output_dir={output_dir}", f"--seed={start}",
            f"--eval.n_episodes={n}", f"--eval.batch_size={batch}", *EVAL_RUNTIME]


def published_snapshot() -> pathlib.Path:
    """The folder of the published policy in the Hugging Face cache of the data folder."""
    return (ROOT / "hf_home" / "hub" / ("models--" + PUBLISHED["repo"].replace("/", "--")) / "snapshots"
            / PUBLISHED["revision"])


def main(argv: list[str] | None = None) -> None:
    import sys

    argv = sys.argv[1:] if argv is None else argv
    kind, smoke = argv[0], argv[-1] == "smoke"
    if kind == "train":
        seed = int(argv[1])
        print("\n".join(train_args(seed, os.environ.get("OUT", "OUT"), os.environ.get("DATA", "DATA"), smoke)))
    elif kind == "seeds":
        print(" ".join(str(s) for s in seeds(int(argv[1]))))
    elif kind == "shards":
        print("\n".join(" ".join(map(str, shard)) for shard in eval_shards(smoke)))
    elif kind == "published":
        print(published_snapshot())
    else:
        raise SystemExit(f"unknown kind {kind}")


if __name__ == "__main__":
    main()
