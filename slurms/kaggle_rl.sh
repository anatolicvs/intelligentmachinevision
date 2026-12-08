#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
#SBATCH --job-name=kaggle_rl
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Public notebooks of reinforcement_learning/kaggle/ (README.md there), headless on a CPU node:
#   1. run one notebook top to bottom in an empty folder, as Kaggle runs it
#   2. write the comparison of its numbers with the numbers of the repository
# Submit from the repository root. Set the variables in your shell, sbatch passes them on:
#
#   tools/submit.sh slurms/kaggle_rl.sh                                   # offline RL, all 175 runs
#   NOTEBOOK=ppo_so100_clip_and_kl_lab tools/submit.sh slurms/kaggle_rl.sh             # quick mode
#   NOTEBOOK=ppo_so100_clip_and_kl_lab MODE=full GRIDS=clip_2m tools/submit.sh slurms/kaggle_rl.sh
#
# Variables:
#   NOTEBOOK  offline_rl_fqi_cql_gridworld (default) or ppo_so100_clip_and_kl_lab
#   MODE      full or quick. Default: the default of the notebook.
#   GRIDS     PPO notebook only: names of the grids, with commas. Default: the default of the notebook.
#   WORKERS   parallel processes. Default SLURM_CPUS_PER_TASK (24).
#   RUNS      folder for the run. Default $IMV_DATA/kaggle_rl/runs
#   JUPYTER   the jupyter command of another Python environment, for example one with the package versions
#             of the Kaggle image. Default: jupyter of the pixi default environment.
# Outputs: $RUNS/<NOTEBOOK>_<MODE>_<job>/{<NOTEBOOK>.run.ipynb, results/, proof.json}
# Needs: the pixi default environment, and internet for the PPO notebook (it downloads the course code).
# A PPO run repeats the rows of the repository only on the CPU type of the repository runs.
# Give the constraint of your cluster on the command line, for example: tools/submit.sh --constraint=NAME ...

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
source "$REPO/tools/env.sh"
NOTEBOOK=${NOTEBOOK:-offline_rl_fqi_cql_gridworld}
MODE=${MODE:-default}
WORKERS=${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}
RUNS=${RUNS:-$IMV_DATA/kaggle_rl/runs}
JUPYTER=${JUPYTER:-pixi run --manifest-path "$REPO/pixi.toml" --frozen jupyter}
JOB=${SLURM_JOB_ID:-local}
KAGGLE=$REPO/reinforcement_learning/kaggle
RUN_DIR=$RUNS/${NOTEBOOK}_${MODE}_$JOB
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_kaggle_rl_$JOB
export TMPDIR=${TMPDIR:-/tmp}/kaggle_rl_$JOB
export RL_KAGGLE_WORKERS=$WORKERS
[[ $MODE != default ]] && export RL_KAGGLE_MODE=$MODE
[[ -n ${GRIDS:-} ]] && export RL_KAGGLE_GRIDS=$GRIDS
mkdir -p "$RUN_DIR" "$TMPDIR"
cd "$REPO"

echo "[kaggle_rl] job $JOB, notebook $NOTEBOOK, mode $MODE, grids ${GRIDS:-default}, workers $WORKERS"
pixi run --frozen python "$KAGGLE/build_notebooks.py" --check
cp "$KAGGLE/$NOTEBOOK.ipynb" "$RUN_DIR/"
SECONDS=0
(
  cd "$RUN_DIR"
  env -u PYTHONPATH $JUPYTER nbconvert --to notebook --execute \
    "$NOTEBOOK.ipynb" --output "$NOTEBOOK.run.ipynb" --ExecutePreprocessor.timeout=-1
)
echo "[kaggle_rl] notebook: $SECONDS s"
pixi run --frozen python "$KAGGLE/collect_proof.py" "$RUN_DIR" --seconds "$SECONDS" --out "$RUN_DIR/proof.json"
rm -rf "$TMPDIR"
echo "[kaggle_rl] done: $RUN_DIR/proof.json"
