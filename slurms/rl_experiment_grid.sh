#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --job-name=rl_grid
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#
# Run one experiment of an ExperimentGrid per Slurm array task.
# The launcher writes the grid manifest and submits this script for you:
#
#   cd reinforcement_learning
#   python -m experiments.run ppo --exp_name ppo_so100_clip \
#       --clip_ratio 0.1 0.2 0.3 --seed 0 10 20 --backend slurm
#
# By hand, from the repository root (N experiments = array indices 0..N-1):
#
#   tools/submit.sh --array=0-8 --export=ALL,MANIFEST=/abs/path/grid.json slurms/rl_experiment_grid.sh
#   tools/submit.sh --array=0-8%3 ...           # at most 3 tasks at the same time
#   tools/submit.sh --partition="$IMV_GPU_PARTITION" --constraint="${IMV_GPU_CONSTRAINT:?set it in your site file}" ...   # a GPU thunk
#
# The GPU example reads the GPU values of your site file: run "source tools/env.sh" in your shell first.
# The launcher calls plain sbatch. It adds IMV_CPU_PARTITION and IMV_LOGS when they are set in your shell;
# without them Slurm takes its default partition. Give other options with --sbatch_args, for example "-p cpu".
#
# Variables:
#   MANIFEST    absolute path of the grid file <data_dir>/_grids/<time>-<grid>.json.
#               Required. experiments/run_utils.py:write_manifest() writes it.
#   TASK_INDEX  experiment index. Default: $SLURM_ARRAY_TASK_ID.
#
# CPUs: --cpu N of the launcher becomes --cpus-per-task=N, and N torch threads.
# Spinning Up starts N MPI processes for --cpu N instead. Here an array gives the
# parallelism: each experiment is one task, and the tasks run at the same time.
# Logs: rl_grid_<array job id>_<task index>.out in $IMV_LOGS (default logs/ in the submit directory).
# tools/submit.sh names them rl_grid_<job id>.out.
# Output: the output_dir of each experiment in the manifest, with config.json,
# progress.txt and pyt_save/model.pt.

set +u   # module and pixi hooks read unset variables

# Under sbatch, $0 is a copy in the Slurm spool directory. Thus use the
# submit directory.
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source "$REPO/tools/env.sh"
[[ -f pixi.toml && -d reinforcement_learning/experiments ]] || {
    echo "[rl_grid] $PWD is not this repository. Submit from the repository root." >&2
    exit 2; }

MANIFEST=${MANIFEST:-}
TASK_INDEX=${TASK_INDEX:-${SLURM_ARRAY_TASK_ID:-}}
[[ -n $MANIFEST && -f $MANIFEST ]] || {
    echo "[rl_grid] MANIFEST='$MANIFEST' is not a file. Give --export=ALL,MANIFEST=/abs/path.json" >&2
    exit 2; }
[[ $TASK_INDEX =~ ^[0-9]+$ ]] || {
    echo "[rl_grid] no task index. Submit with --array=0-N, or set TASK_INDEX." >&2
    exit 2; }

command -v pixi >/dev/null 2>&1 || {
    echo "[rl_grid] pixi not found. Install it (https://pixi.sh) or load it in your site file (tools/site.example.sh)." >&2
    exit 2; }
HOOK=$(pixi shell-hook --frozen --no-install) || {   # activate, never re-solve
    echo "[rl_grid] pixi shell-hook failed in $PWD" >&2
    exit 2; }
eval "$HOOK"

set -u

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}
export MUJOCO_GL=${MUJOCO_GL:-egl}       # no display on a compute node
export SDL_VIDEODRIVER=${SDL_VIDEODRIVER:-dummy}

echo "[rl_grid] array=${SLURM_ARRAY_JOB_ID:-none} task=$TASK_INDEX node=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-?}"
echo "[rl_grid] manifest=$MANIFEST"
cd reinforcement_learning || exit 1
python -m experiments.run_entrypoint "$MANIFEST" "$TASK_INDEX"
