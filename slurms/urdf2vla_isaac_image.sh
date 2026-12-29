#!/bin/bash
#SBATCH --time=0-08:00:00
#SBATCH --nodes=1
#SBATCH --job-name=urdf2vla_isaac_image
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# CPU job: build the Isaac Lab Arena image of the urdf2vla lesson (vla/urdf2vla/README.md, section "Isaac Sim track")
# from the Isaac Sim 6.2.0 image, without root. All steps are in vla/urdf2vla/isaac/build_image.sh.
# Submit from the repository root, after the Isaac Sim image exists (slurms/physical_ai_isaacsim_pull.sh):
#
#   sbatch slurms/urdf2vla_isaac_image.sh
#   sbatch --export=ALL,STEPS="client pack" slurms/urdf2vla_isaac_image.sh   # only some steps again
#
# Stall watchdog: the job stops when the build log does not grow for STALL_MIN minutes (default 40).
set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
D=${URDF2VLA_DATA:-$IMV_DATA/urdf2vla}
STALL_MIN=${STALL_MIN:-40}
mkdir -p "$D/logs"
LOG=$D/logs/image_build_${SLURM_JOB_ID:-local}.log
echo "[urdf2vla_isaac_image] job ${SLURM_JOB_ID:-local}, $(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc) cores, log $LOG"
# bash reads a script while it runs: run a copy, so that an edit of the repository file cannot break this job
cp "$REPO/vla/urdf2vla/isaac/build_image.sh" "$D/logs/build_image_${SLURM_JOB_ID:-local}.sh"
REPO=$REPO setsid bash "$D/logs/build_image_${SLURM_JOB_ID:-local}.sh" > "$LOG" 2>&1 &
pid=$!
last=0
stalled=0
while kill -0 "$pid" 2>/dev/null; do
    sleep 60
    size=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
    if (( size == last )); then stalled=$((stalled + 1)); else stalled=0; last=$size; fi
    if (( stalled >= STALL_MIN )); then
        echo "[urdf2vla_isaac_image] no new log line for $STALL_MIN min: stop the build" >&2
        kill -TERM -- -"$pid"; sleep 10; kill -KILL -- -"$pid"
        break
    fi
done
wait "$pid"
status=$?
tail -n 40 "$LOG"
echo "[urdf2vla_isaac_image] exit status $status"
exit $status
