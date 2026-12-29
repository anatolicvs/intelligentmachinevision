#!/bin/bash
#SBATCH --time=0-10:00:00
#SBATCH --nodes=1
#SBATCH --job-name=urdf2vla_gr00t_train
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#
# GPU job (one whole node, every GPU): fine-tune GR00T N1.7 on a urdf2vla dataset (vla/urdf2vla/README.md, level 3).
# The steps are in vla/urdf2vla/gr00t_track/train.sh: memory probe (all GPUs, one candidate batch at a time), training with
# torch.distributed, release_check of each checkpoint. Needs vla/urdf2vla/gr00t_track/install_env.sh first.
#
#   sbatch slurms/urdf2vla_gr00t_train.sh
#   sbatch --export=ALL,RUN=franka_b64,PER_GPU_BATCH=64 slurms/urdf2vla_gr00t_train.sh
#   sbatch --export=ALL,RUN=franka_b64,RELEASE_ONLY=1 slurms/urdf2vla_gr00t_train.sh   (checks only)
#
# Logs: the run folder gets train.log and nvidia_smi.csv (every 30 s). Stall watchdog: the job stops when train.log
# does not grow for STALL_MIN minutes (default 20).
set -uo pipefail
export REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
D=${URDF2VLA_DATA:-$IMV_DATA/urdf2vla}
export RUN=${RUN:-franka_${SLURM_JOB_ID:-local}}
OUT=$D/runs/$RUN
STALL_MIN=${STALL_MIN:-20}
mkdir -p "$OUT"
tag="[urdf2vla_gr00t_train]"
echo "$tag job ${SLURM_JOB_ID:-local} on $(hostname -s), run $OUT"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw --format=csv -l 30 \
    > "$OUT/nvidia_smi${RELEASE_ONLY:+_release}.csv" &
smi=$!
LOG=$OUT/train.log
[[ ${RELEASE_ONLY:-0} == 1 ]] && LOG=$OUT/release.log   # keep the training log
# bash reads a script while it runs: run a copy, so that an edit of the repository file cannot break this job
cp "$REPO/vla/urdf2vla/gr00t_track/train.sh" "$OUT/train_${SLURM_JOB_ID:-local}.sh"
setsid bash "$OUT/train_${SLURM_JOB_ID:-local}.sh" > "$LOG" 2>&1 &
pid=$!
last=0
stalled=0
while kill -0 "$pid" 2>/dev/null; do
    sleep 60
    size=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
    if ((size == last)); then stalled=$((stalled + 1)); else stalled=0; last=$size; fi
    if ((stalled >= STALL_MIN)); then
        echo "$tag no new log line for $STALL_MIN min: stop the run" >&2
        kill -TERM -- -"$pid" 2>/dev/null
        sleep 30
        kill -KILL -- -"$pid" 2>/dev/null
        break
    fi
done
wait "$pid"
status=$?
kill "$smi" 2>/dev/null
tail -n 30 "$LOG"
echo "$tag exit status $status"
exit $status
