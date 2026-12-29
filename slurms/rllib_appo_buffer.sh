#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --job-name=rllib_appo_buffer
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# RLlib lesson: the APPO circular buffer and the target-network period (reinforcement_learning/rllib/README.md,
# section 13). APPO on InvertedPendulum-v5 with the same env-step budget and three buffer settings, SEEDS each:
#   lesson    N = 4,  K = 2,  freq 1   (algos.py)
#   default   N = 8,  K = 2,  freq 2   (the RLlib defaults, appo.py:116-117 and appo.py:124)
#   example   N = 16, K = 10, freq 2   (examples/algorithms/appo/pendulum_appo.py:28-30)
#   reuse     N = 4,  K = 10, freq 1   (the lesson buffer, but each batch used up to 10 times)
#   ppo       PPO with the lesson recipe (algos.py), as a reference
# APPO runs: batch 1024. All runs: 4 env runners, the learner in the driver (CPU), all at the same time on one Ray
# cluster.
# Submit from the repository root (a CPU partition; no GPU):
#   sbatch slurms/rllib_appo_buffer.sh
# Settings: NAMES ("lesson default example reuse ppo"), SEEDS ("0 1 2 3 4"), STEPS (400000),
#           RUN (default $RLLIB_ROOT/runs/appo_buffer_JOBID; finished runs in RUN are skipped).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO" || exit 1
source reinforcement_learning/rllib/ray_cluster.sh
RUN=${RUN:-$RLLIB_ROOT/runs/appo_buffer_${SLURM_JOB_ID:-manual}}
export RLLIB_RUN=$RUN
NAMES=${NAMES:-lesson default example reuse ppo}
SEEDS=${SEEDS:-0 1 2 3 4}
STEPS=${STEPS:-400000}

rllib_setup "$RUN" || exit 1
rllib_monitor "$RUN"
declare -A SETTINGS=(
    [lesson]='{"circular_buffer_num_batches": 4, "circular_buffer_iterations_per_batch": 2, "target_network_update_freq": 1}'
    [default]='{"circular_buffer_num_batches": 8, "circular_buffer_iterations_per_batch": 2, "target_network_update_freq": 2}'
    [example]='{"circular_buffer_num_batches": 16, "circular_buffer_iterations_per_batch": 10, "target_network_update_freq": 2}'
    [reuse]='{"circular_buffer_num_batches": 4, "circular_buffer_iterations_per_batch": 10, "target_network_update_freq": 1}'
    [ppo]='{}'
)
rllib_log "run $RUN: InvertedPendulum-v5, $STEPS env steps, seeds $SEEDS, settings $NAMES"
pids=()
for name in $NAMES; do
    algo=APPO
    [[ $name == ppo ]] && algo=PPO
    for s in $SEEDS; do
        out=$RUN/${name}_s$s
        [[ -f $out/summary.json ]] && continue
        "$RLLIB_PY" -m reinforcement_learning.rllib.train --algo "$algo" --env InvertedPendulum-v5 --seed "$s" \
            --max-env-steps "$STEPS" --max-minutes 40 --env-runners 4 --learners 0 --eval-episodes 0 \
            --overrides "${SETTINGS[$name]}" --out "$out" --ray-address auto --auto-resume >> "$out.log" 2>&1 &
        pids+=($!)
    done
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
rllib_log "done (status $status)"
exit $status
