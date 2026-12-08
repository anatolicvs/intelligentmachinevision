#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
#SBATCH --job-name=asimov_1_lesson
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# imv-gpu: default
#
# Asimov 1 lesson (integrations/asimov_1/README.md). Submit from the repository root:
#
#   tools/submit.sh slurms/asimov_1_lesson.sh                                   # all stages
#   tools/submit.sh --export=ALL,STAGES="env train eval" slurms/asimov_1_lesson.sh
#   tools/submit.sh --export=ALL,STAGES=lesson slurms/asimov_1_lesson.sh
#
# Stages (variable STAGES, default "lesson env train eval"):
#   lesson  experiments E1 to E8, figures, MuJoCo images (MUJOCO_GL=egl) and the tests. Pixi environment pora.
#           Writes integrations/asimov_1/results/*.json and figures/*.png.
#   env     builds the mjlab environment $IMV_DATA/asimov_1/venv with uv when it is missing (mjlab 1.6.1).
#   train   a short PPO run of the task Mjlab-Velocity-Flat-Asimov-1 (integrations/asimov_1/mjlab_task.py).
#           Run folder: $IMV_DATA/asimov_1/runs/JOB/asimov_1_velocity/DATE/.
#   eval    the last checkpoint on six fixed commands, and the training log.
#           Writes integrations/asimov_1/results/train.json.
# Variables:
#   NUM_ENVS        parallel robots, default 4096
#   MAX_ITERATIONS  PPO iterations, default 3000
#   SEED            default 42
#   RUN_DIR         eval only: a run folder of an earlier job (default: the run of this job).
#                   train.json then names both jobs: slurm_job (evaluation) and train_job.
# Needs: the pixi environment pora, the submodule third_party/asimov-1, a GPU with compute capability 8.0 or higher
# for the train and eval stages.

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
source "$REPO/tools/env.sh"
cd "$REPO"
STAGES=${STAGES:-lesson env train eval}
NUM_ENVS=${NUM_ENVS:-4096}
MAX_ITERATIONS=${MAX_ITERATIONS:-3000}
SEED=${SEED:-42}
JOB=${SLURM_JOB_ID:-local}
DATA=$IMV_DATA/asimov_1
VENV=$DATA/venv
RUN_ROOT=$DATA/runs/$JOB
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MUJOCO_GL=egl WANDB_MODE=disabled
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export UV_CACHE_DIR=$DATA/uv_cache UV_PYTHON_INSTALL_DIR=$DATA/python WARP_CACHE_PATH=$DATA/warp_cache
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_asimov_1
HOST_LABEL=$(pixi run --frozen -e pora python tools/public_export.py pseudonym "$(hostname)" 2>/dev/null | awk 'END {print $NF}') || true
HOST_LABEL=${HOST_LABEL:-node}
RUN="pixi run --frozen -e pora python"
has() { [[ " $STAGES " == *" $1 "* ]]; }
echo "[asimov_1] job $JOB on $HOST_LABEL, stages: $STAGES"

if has lesson; then
  echo "[asimov_1] lesson: experiments"
  SECONDS=0
  $RUN -m integrations.asimov_1.experiments --job "$JOB" --host "$HOST_LABEL"
  echo "[asimov_1] lesson: figures and images"
  $RUN -m integrations.asimov_1.figures
  $RUN -m integrations.asimov_1.demo
  echo "[asimov_1] lesson: tests"
  $RUN -m pytest -q -p no:cacheprovider integrations/asimov_1
  echo "[asimov_1] lesson: $SECONDS s"
fi

if has env && [[ ! -x $VENV/bin/python ]]; then
  echo "[asimov_1] env: uv environment with mjlab 1.6.1"
  pixi exec uv venv --python 3.12 --managed-python "$VENV"
  pixi exec uv pip install --python "$VENV/bin/python" "mjlab==1.6.1" pytest
fi

if has train; then
  "$VENV/bin/python" - <<'PREFLIGHT_PY'
import torch
torch.ones(4, device="cuda").sum().item()
print(f"[asimov_1] torch {torch.__version__}, gpu {torch.cuda.get_device_name(0)}")
PREFLIGHT_PY
  echo "[asimov_1] train: $NUM_ENVS robots, $MAX_ITERATIONS iterations, seed $SEED"
  mkdir -p "$RUN_ROOT"
  SECONDS=0
  PYTHONPATH=$REPO "$VENV/bin/python" -m integrations.asimov_1.train_asimov Mjlab-Velocity-Flat-Asimov-1 \
    --env.scene.num-envs "$NUM_ENVS" --agent.max-iterations "$MAX_ITERATIONS" --agent.seed "$SEED" \
    --agent.logger tensorboard --log-root "$RUN_ROOT"
  echo "[asimov_1] train: $SECONDS s"
fi

if has eval; then
  RUN_DIR=${RUN_DIR:-$(ls -d "$RUN_ROOT"/asimov_1_velocity/*/ | tail -n 1)}
  echo "[asimov_1] eval: $RUN_DIR"
  OUT=integrations/asimov_1/results/train.json
  PYTHONPATH=$REPO "$VENV/bin/python" -m integrations.asimov_1.eval_asimov --run "$RUN_DIR" --out "$OUT"
  # Record the run: job, host pseudonym, settings. Paths start with $IMV_DATA.
  PYTHONPATH=$REPO "$VENV/bin/python" - "$OUT" "$JOB" "$HOST_LABEL" "$NUM_ENVS" "$MAX_ITERATIONS" "$SEED" \
    "${RUN_DIR/#$IMV_DATA/\$IMV_DATA}" <<'RECORD_PY'
import json, sys
out, job, host, envs, iters, seed, run = sys.argv[1:]
d = json.load(open(out))
train_job = run.split("/runs/")[1].split("/")[0] if "/runs/" in run else job  # the job that trained the run
d.update(slurm_job=job, train_job=train_job, host=host, num_envs=int(envs), max_iterations=int(iters), seed=int(seed),
         run_dir=run)
json.dump(d, open(out, "w"), indent=1)
open(out, "a").write("\n")
RECORD_PY
fi
echo "[asimov_1] done"
