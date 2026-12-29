# SPDX-License-Identifier: Apache-2.0
"""One pod of the Job `passes`: 50 games with one setting. Kubernetes gives each pod its number.

    JOB_COMPLETION_INDEX=3 python games.py /models/v2 OUT_DIR 100 20 10 5
"""
import json
import os
import pathlib
import subprocess
import sys

GAMES, SHARDS = 50, 10                  # 10 pods x 50 games for each setting
FIRST = 100000                          # start position of the first game, the same for every setting

if __name__ == "__main__":
    model, out, settings = sys.argv[1], pathlib.Path(sys.argv[2]), [int(n) for n in sys.argv[3:]]
    setting, shard = divmod(int(os.environ["JOB_COMPLETION_INDEX"]), SHARDS)
    passes, first = settings[setting], FIRST + shard * GAMES
    sampler = ["--policy.noise_scheduler_type=DDIM", f"--policy.num_inference_steps={passes}"] if passes < 100 else []
    folder = pathlib.Path("/tmp/games")
    subprocess.run(["lerobot-eval", f"--policy.path={model}", f"--output_dir={folder}", f"--seed={first}", "--env.type=pusht",
                    f"--eval.n_episodes={GAMES}", f"--eval.batch_size={GAMES}", "--eval.use_async_envs=false",
                    "--policy.device=cuda", *sampler], check=True)
    won = json.loads((folder / "eval_info.json").read_text())["per_task"][0]["metrics"]["successes"]
    row = {"passes": passes, "first_game": first, "won": [bool(w) for w in won]}
    (out / f"games-{passes}-{first}.json").write_text(json.dumps(row) + "\n")
