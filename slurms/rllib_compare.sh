#!/bin/bash
#SBATCH --time=0-08:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
# imv-gpu: default  # the whole node: SAC learners on 3 GPUs, the 6 PPO and APPO learners share the 4th
#SBATCH --job-name=rllib_compare
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# RLlib lesson, experiment (a): PPO, APPO and SAC on a gymnasium MuJoCo task, 3 seeds each, all 9 runs at the same
# time on one Ray cluster (reinforcement_learning/rllib/README.md, section 8). Submit from the repository root:
#
#   tools/submit.sh slurms/rllib_compare.sh
#   tools/submit.sh --export=ALL,SMOKE=1 slurms/rllib_compare.sh      # 1 seed, a few thousand steps
#
# Settings: ENV_ID (HalfCheetah-v5), SEEDS ("0 1 2"), EXTRA_SEEDS (PPO and APPO only, after the first wave,
#           default none), ONPOLICY_STEPS (5000000), SAC_STEPS (1000000), SAC_MINUTES (360),
#           RUN (default $RLLIB_ROOT/runs/compare_JOBID).
# Each driver is one Ray job on the shared cluster. Output: one folder for each run in RUN (train.py).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
cd "$REPO" || exit 1
source reinforcement_learning/rllib/ray_cluster.sh
RUN=${RUN:-$RLLIB_ROOT/runs/compare_${SLURM_JOB_ID:-manual}}
export RLLIB_RUN=$RUN
ENV_ID=${ENV_ID:-HalfCheetah-v5}
SEEDS=${SEEDS:-0 1 2}
ONPOLICY_STEPS=${ONPOLICY_STEPS:-5000000}
SAC_STEPS=${SAC_STEPS:-1000000}
SAC_MINUTES=${SAC_MINUTES:-360}
if [[ ${SMOKE:-0} == 1 ]]; then SEEDS=0; ONPOLICY_STEPS=40000; SAC_STEPS=12000; fi

rllib_setup "$RUN" || exit 1
rllib_monitor "$RUN"
NCPU=$(rllib_ncpu)
NGPU=$(nvidia-smi -L | wc -l)
read -ra seeds <<< "$SEEDS"
NS=${#seeds[@]}
(( NGPU > NS )) || { echo "[rllib] need more GPUs than seeds: $NGPU GPUs, $NS seeds" >&2; exit 1; }
# CPU plan: each SAC run uses 1 env runner, 1 learner and 1 evaluation runner; each PPO and APPO run uses 1 learner,
# 1 evaluation runner and N env runners. 4 cores stay free for the drivers and Ray itself.
NRUN=$(( (NCPU - 3 * NS - 4) / (2 * NS) - 2 ))
GPU_FRAC=$(python3 -c "print(min(1.0, int(100 * ($NGPU - $NS) / (2 * $NS)) / 100))")  # Ray: a share >1 must be whole
rllib_log "run $RUN: $ENV_ID seeds $SEEDS; SAC 1 GPU each; PPO/APPO $NRUN env runners and $GPU_FRAC GPU each"

drive() {  # ALGO SEED STEPS MINUTES [train.py options]
    local algo=$1 seed=$2 steps=$3 minutes=$4
    shift 4
    [[ -f $RUN/${algo}_s$seed/summary.json ]] && return 0     # done before a requeue
    "$RLLIB_PY" -m reinforcement_learning.rllib.train --algo "$algo" --env "$ENV_ID" --seed "$seed" \
        --max-env-steps "$steps" --max-minutes "$minutes" --out "$RUN/${algo}_s$seed" --ray-address auto \
        --auto-resume "$@" >> "$RUN/${algo}_s$seed.log" 2>&1
}

pids=()
for s in "${seeds[@]}"; do
    drive SAC "$s" "$SAC_STEPS" "$SAC_MINUTES" --env-runners 1 --gpus-per-learner 1 &
    pids+=($!)
done
# Start PPO and APPO only after the SAC learners hold their GPUs: Ray then packs the fractional GPU requests of
# PPO and APPO onto the free GPU.
"$RLLIB_PY" - "$((NGPU - NS))" <<'PY'
import sys, time, ray
ray.init(address="auto", logging_level="ERROR")
free = float(sys.argv[1])
for _ in range(180):
    if ray.available_resources().get("GPU", 0.0) <= free + 1e-6:
        break
    time.sleep(5)
print(f"[rllib] GPUs free for PPO and APPO: {ray.available_resources().get('GPU', 0.0)}")
PY
onpolicy_wave() {  # SEEDS...: PPO and APPO for each seed at the same time; returns when all have ended
    local wave=() s algo st=0
    for s in "$@"; do
        for algo in PPO APPO; do
            drive "$algo" "$s" "$ONPOLICY_STEPS" 240 --env-runners "$NRUN" --gpus-per-learner "$GPU_FRAC" &
            wave+=($!)
        done
    done
    for p in "${wave[@]}"; do wait "$p" || st=1; done
    return $st
}
status=0
onpolicy_wave "${seeds[@]}" || status=1
# SAC needs hours; PPO and APPO need minutes. More PPO and APPO seeds use the free cores and the free GPU share
# while SAC runs (the rule: one job uses the whole node).
read -ra extra <<< "${EXTRA_SEEDS:-}"
if (( ${#extra[@]} )); then
    rllib_log "more PPO and APPO seeds while SAC runs: ${extra[*]}"
    onpolicy_wave "${extra[@]}" || status=1
fi
for p in "${pids[@]}"; do wait "$p" || status=1; done
rllib_log "all drivers ended, status $status"
for f in "$RUN"/*/summary.json; do echo "$f: $(head -c 300 "$f" | tr -d '\n')"; done
exit $status
