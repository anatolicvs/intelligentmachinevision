"""Pins of the diffusion PushT Rerun lesson (ours): each external input with its version and its hash.

install_env.sh and fetch.py read these pins. fetch.py downloads the Hub files once and checks each hash.
The GPU job then runs offline. Change a pin only together with a new run of the whole job.
"""

from __future__ import annotations

import os
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]

# The data folder: environment, exported source, Hugging Face cache, data set, runs.
ROOT = pathlib.Path(os.environ.get("DIFFUSION_PUSHT_ROOT")
                    or pathlib.Path(os.environ.get("IMV_DATA") or pathlib.Path.home() / "imv_data")
                    / "diffusion_pusht_rerun")

# The LeRobot fork with Rerun logging (Apache-2.0): rerun-io/lerobot, branch alexander/train_viz.
# install_env.sh exports exactly this commit with `git archive`. tests/test_lesson.py checks it against `git ls-tree`.
FORK_DIR = REPO / "third_party" / "lerobot-rerun-train-viz"
FORK_URL = "https://github.com/rerun-io/lerobot"
FORK_COMMIT = "4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4"
FORK_DATE = "2024-07-12"
# tree_digest() of the folder lerobot/ of that commit (the code that the runs import). The GitHub archive of the
# commit gives the same digest (checked 2026-12-08); the Kaggle notebook downloads that archive.
FORK_LEROBOT_TREE_SHA256 = "92948145763b3c69cb8211a98d4ea032a38e3251dbf052bfedc32d9fb30ddd92"

# LeRobot data set code version of the fork: lerobot/common/datasets/lerobot_dataset.py line 39.
CODEBASE_VERSION = "v1.5"

# Training data: Hugging Face data set lerobot/pusht. The fork loads the branch v1.5 (CODEBASE_VERSION).
# We pin the commit that the branch named when we fetched it.
DATASET = {
    "repo": "lerobot/pusht",
    "branch": "v1.5",
    "revision": "c1df3abeac5765aa90727551dc559f91bb6df247",
    "frames": 25650,
    "episodes": 206,
    # fetch.py: SHA-256 of the parquet file, and fetch.table_digest() over all 222 files of the snapshot.
    "parquet_sha256": "7971c21bf4b64d470a4a5ecf53d07140ad383d39123b2bdf9ef64477082f1bba",
    "table_sha256": "548c33a81342df22d49073692740912fbdb512ddc0f2b7ad9a6d1d84dca920c4",
}

# Reference policy: Hugging Face model lerobot/diffusion_pusht, branch v1.1, in the Hydra format of the fork.
REFERENCE = {
    "repo": "lerobot/diffusion_pusht",
    "branch": "v1.1",
    "revision": "859723ffc87bb0a43d8bbc41e8913deb69b5317a",
    "files": ["README.md", "config.json", "config.yaml", "model.safetensors", "eval_info.json",
              "eval_pc_success.csv", "eval_avg_max_reward.csv", "train_loss.csv"],
    "model_size": 1050862612,
    "model_sha256": "877969d58d12af315d8c672a2328b3984071901b6f71bdf592b6f131056b520f",
    # fetch.table_digest() over the 8 files above.
    "table_sha256": "4448e4140e79fe021afc62834fb45e9e137d9144ea8f023edf4a1e94de7e67bd",
}

# The training command of the fork's README.md (lines 8 to 22), with the seed written out.
# The seed 100000 is the default of lerobot/configs/policy/diffusion.yaml line 7.
SEED = 100000
TRAIN_OVERRIDES = [
    "hydra.job.name=diffusion_pusht",
    "policy=diffusion",
    "env=pusht",
    "env.task=PushT-v0",
    "dataset_repo_id=lerobot/pusht",
    "training.offline_steps=20000",
    "training.save_freq=5000",
    "++training.log_freq=50",
    "training.eval_freq=1500",
    "eval.n_episodes=50",
    "wandb.enable=true",
    "wandb.disable_artifact=true",
    "device=cuda",
    f"seed={SEED}",
]
# SMOKE=1: the same command, short. Values that differ from TRAIN_OVERRIDES.
SMOKE_OVERRIDES = {
    "training.offline_steps": "60",
    "training.save_freq": "30",
    "++training.log_freq": "10",
    "training.eval_freq": "30",
    "eval.n_episodes": "2",
    "eval.batch_size": "2",
}
# The repeat check: a second run of the first steps. The learning rate rises linearly for 500 steps
# (lr_warmup_steps of diffusion.yaml), the same for each total length. So the losses of the first
# REPEAT_STEPS steps must be equal to those of the main run when the run is deterministic.
REPEAT_STEPS = {"full": 400, "smoke": 40}

# Final evaluation: the protocol of the reference card (README.md of the model, section "Evaluation"):
# 500 episodes, seeds 100000 to 100499 (eval_info.json of the model), 50 environments in one batch.
EVAL_EPISODES = {"full": 500, "smoke": 4}
EVAL_BATCH = {"full": 50, "smoke": 2}
EVAL_START_SEED = SEED
# The job runs the evaluation as shards: one process for each EVAL_SHARD episodes, several processes on each of
# the 4 GPUs of a node. A shard of 50 is one batch of 50 environments with the seeds START to START + 49, the
# seeds of one batch of the unsharded protocol. Each shard seeds its own random numbers with START.
EVAL_SHARD = {"full": 50, "smoke": 2}

# Training seeds of the extra runs on the GPUs that the main run leaves free (GPU 1, 2 and 3 of the node).
# They measure how much the result of 20,000 steps changes with the seed alone.
EXTRA_SEEDS = (100001, 100002, 100003)

# The future model repository of our final checkpoint (staged, not uploaded).
HF_REPO_ID = "anatolicvs/diffusion-pusht-rerun-20k"


def train_overrides(smoke: bool, seed: int = SEED) -> list[str]:
    """The Hydra overrides of the main training run, or of the run with another training seed."""
    base = [f"seed={seed}" if item.startswith("seed=") else item for item in TRAIN_OVERRIDES]
    if not smoke:
        return base
    out = []
    for item in base:
        key = item.split("=", 1)[0]
        out.append(f"{key}={SMOKE_OVERRIDES[key]}" if key in SMOKE_OVERRIDES else item)
    out += [f"{key}={value}" for key, value in SMOKE_OVERRIDES.items()
            if key not in {item.split("=", 1)[0] for item in TRAIN_OVERRIDES}]
    return out


def repeat_overrides(smoke: bool) -> list[str]:
    """The Hydra overrides of the repeat run: the main run, cut after REPEAT_STEPS steps."""
    steps = str(REPEAT_STEPS["smoke" if smoke else "full"])
    out = []
    for item in train_overrides(smoke):
        key = item.split("=", 1)[0]
        if key in ("training.offline_steps", "training.save_freq"):
            item = f"{key}={steps}"
        out.append(item)
    return out


def eval_shards(smoke: bool) -> list[tuple[int, int, int]]:
    """(first seed, episodes, environments in one batch) of each shard of the final evaluation."""
    mode = "smoke" if smoke else "full"
    total, size = EVAL_EPISODES[mode], EVAL_SHARD[mode]
    return [(EVAL_START_SEED + start, min(size, total - start), min(EVAL_BATCH[mode], size))
            for start in range(0, total, size)]


def tree_digest(folder: str | os.PathLike) -> str:
    """SHA-256 over the sorted relative paths and the SHA-256 of each file of a folder. Folders named
    __pycache__ do not count, so a run that compiles the code does not change the digest."""
    import hashlib

    folder = pathlib.Path(folder)
    total = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        total.update(path.relative_to(folder).as_posix().encode() + b"\0")
        total.update(hashlib.sha256(path.read_bytes()).hexdigest().encode() + b"\n")
    return total.hexdigest()


def main(argv: list[str] | None = None) -> None:
    """For the Slurm script: `python pins.py train|repeat [smoke]` prints one override for each line;
    `python pins.py seed SEED [smoke]` prints the overrides of a run with another training seed;
    `python pins.py seeds` prints EXTRA_SEEDS; `python pins.py shards [smoke]` prints one shard for each line."""
    import sys

    argv = sys.argv[1:] if argv is None else argv
    kind, smoke = argv[0], argv[-1] == "smoke"
    mode = "smoke" if smoke else "full"
    if kind == "train":
        print("\n".join(train_overrides(smoke)))
    elif kind == "repeat":
        print("\n".join(repeat_overrides(smoke)))
    elif kind == "seed":
        print("\n".join(train_overrides(smoke, int(argv[1]))))
    elif kind == "seeds":
        print(" ".join(str(seed) for seed in EXTRA_SEEDS))
    elif kind == "shards":
        print("\n".join(" ".join(map(str, shard)) for shard in eval_shards(smoke)))
    elif kind == "eval":
        print(EVAL_EPISODES[mode], EVAL_BATCH[mode], EVAL_START_SEED)
    elif kind == "reference":
        print(f"models--{REFERENCE['repo'].replace('/', '--')}/snapshots/{REFERENCE['revision']}")
    else:
        raise SystemExit(f"unknown kind {kind}")


if __name__ == "__main__":
    main()
