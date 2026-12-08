#!/bin/bash
#SBATCH --time=0-01:30:00
#SBATCH --nodes=1
#SBATCH --exclusive
# imv-gpu: default  # the whole node: SO-101 points use 4 learners on 4 GPUs, SAC points put 2 runs on each GPU
#SBATCH --job-name=rllib_batch_sweep
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# RLlib lesson, GPU memory against batch size (reinforcement_learning/rllib/README.md, section 13.11).
# The owner's rule: raise the batch size, or run more processes on each GPU, until 60 to 80 % of the GPU memory is
# in use, as long as the throughput still rises. This job measures memory and throughput for each batch size:
#   so101  APPO (2 learners, 1 GPU each, batch 8192 x K per learner) and PPO (2 learners, 1 GPU each, batch
#          32768 x K2 and minibatch 8192 x K2) on SO101WordGoal-v0 at the same time, MINUTES each, for each pair
#          (K, K2) of SO101_SCALES
#   sac    SAC on HalfCheetah-v5, 8 runs at the same time, 2 on each GPU (0.5 GPU each), batch B, MINUTES each,
#          for each B of SAC_BATCHES
# GPU memory: nvidia-smi every 5 s (nvidia_smi_5s.csv); the phase times: phases.jsonl.
# Submit from the repository root:
#   tools/submit.sh slurms/rllib_batch_sweep.sh
# Settings: PHASES ("so101 sac"), MINUTES (6), SO101_SCALES ("1:1 4:2 16:4"), SAC_BATCHES ("256 4096 65536"),
#           RUN (default $RLLIB_ROOT/runs/batch_sweep_JOBID; finished points in RUN are skipped).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
source reinforcement_learning/rllib/ray_cluster.sh
RUN=${RUN:-$RLLIB_ROOT/runs/batch_sweep_${SLURM_JOB_ID:-manual}}
export RLLIB_RUN=$RUN
PHASES=${PHASES:-so101 sac}
MINUTES=${MINUTES:-6}
SO101_SCALES=${SO101_SCALES:-1:1 4:2 16:4}
SAC_BATCHES=${SAC_BATCHES:-256 4096 65536}
has() { [[ " $PHASES " == *" $1 "* ]]; }

rllib_setup "$RUN" || exit 1
rllib_monitor "$RUN"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv -l 5 \
    >> "$RUN/nvidia_smi_5s.csv" &
_RLLIB_PIDS+=($!)
NCPU=$(rllib_ncpu)
NRUN=$(( (NCPU - 4 - 6) / 2 ))
phase() { echo "{\"phase\": \"$1\", \"event\": \"$2\", \"unix\": $(date +%s)}" >> "$RUN/phases.jsonl"; }

point() {  # NAME ALGO ENV OVERRIDES ARGS...
    local name=$1 algo=$2 env=$3 ov=$4
    shift 4
    [[ -f $RUN/$name/summary.json ]] && return 0
    "$RLLIB_PY" -m reinforcement_learning.rllib.train --algo "$algo" --env "$env" --seed 0 --max-env-steps 1e12 \
        --max-minutes "$MINUTES" --eval-episodes 0 --checkpoint-every-min 1000 --overrides "$ov" --out "$RUN/$name" \
        --ray-address auto "$@" >> "$RUN/$name.log" 2>&1
}

if has so101; then
    for pair in $SO101_SCALES; do
        k=${pair%%:*}
        k2=${pair##*:}
        phase "so101_x$k" start
        rllib_log "so101: APPO batch $((8192 * k)), PPO batch $((32768 * k2)) per learner, $NRUN env runners each"
        point "APPO_so101_x$k" APPO SO101WordGoal-v0 "{\"train_batch_size_per_learner\": $((8192 * k))}" \
            --env-runners "$NRUN" --learners 2 --gpus-per-learner 1 &
        p1=$!
        point "PPO_so101_x$k2" PPO SO101WordGoal-v0 \
            "{\"train_batch_size_per_learner\": $((32768 * k2)), \"minibatch_size\": $((8192 * k2))}" \
            --env-runners "$NRUN" --learners 2 --gpus-per-learner 1 &
        p2=$!
        wait "$p1" "$p2"
        phase "so101_x$k" end
    done
fi

if has sac; then
    for b in $SAC_BATCHES; do
        ov="{\"train_batch_size_per_learner\": $b, \"num_steps_sampled_before_learning_starts\": 2000}"
        phase "sac_b$b" start
        rllib_log "sac: batch $b, 8 runs, 2 on each GPU"
        pids=()
        for s in 0 1 2 3 4 5 6 7; do
            [[ -f $RUN/SAC_b${b}_s$s/summary.json ]] && continue
            "$RLLIB_PY" -m reinforcement_learning.rllib.train --algo SAC --env HalfCheetah-v5 --seed "$s" \
                --max-env-steps 1e12 --max-minutes "$MINUTES" --eval-episodes 0 --checkpoint-every-min 1000 \
                --env-runners 1 --learners 1 --gpus-per-learner 0.5 --out "$RUN/SAC_b${b}_s$s" --ray-address auto \
                --overrides "$ov" >> "$RUN/SAC_b${b}_s$s.log" 2>&1 &
            pids+=($!)
        done
        for p in "${pids[@]}"; do wait "$p"; done
        phase "sac_b$b" end
    done
fi
rllib_log "done"
