# Load our diffusion policy for PushT and run 10 episodes with the LeRobot code of the training (rerun-io/lerobot,
# commit 4e3c0ef). Run it in a Python 3.10 environment with the versions of env/requirements.lock.txt, and put the
# folder that holds the fork's package `lerobot` on PYTHONPATH. A local folder in DPR_MODEL replaces the download.
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download
from lerobot.common.envs.factory import make_env
from lerobot.common.policies.factory import make_policy
from lerobot.common.utils.utils import init_hydra_config, set_global_seed
from lerobot.scripts.eval import eval_policy

REPO = os.environ.get("DPR_MODEL", "anatolicvs/diffusion-pusht-rerun-20k")
folder = Path(REPO) if Path(REPO).is_dir() else Path(snapshot_download(REPO))

# config.yaml is the full Hydra configuration of the training run. The overrides set the evaluation only.
cfg = init_hydra_config(str(folder / "config.yaml"), ["eval.n_episodes=10", "eval.batch_size=10", "device=cuda"])
set_global_seed(cfg.seed)
env = make_env(cfg)  # 10 PushT environments of gym-pusht in one batch
policy = make_policy(hydra_cfg=cfg, pretrained_policy_name_or_path=str(folder))

# Seeds 100000 to 100009: the first 10 seeds of our 500-episode evaluation.
info = eval_policy(env, policy, cfg.eval.n_episodes, start_seed=cfg.seed)
env.close()
print(json.dumps(info["aggregated"]))
