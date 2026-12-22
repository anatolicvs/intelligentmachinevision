#!/bin/bash
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
#SBATCH --job-name=stereo_vo
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The Stereo_VO integration (integrations/stereo_vo/README.md) on one CPU node: twin_vo needs no GPU.
# Submit from the repository root:
#
#   bash integrations/stereo_vo/install_env.sh && bash integrations/stereo_vo/build.sh   # once
#   tools/submit.sh slurms/stereo_vo.sh
#   tools/submit.sh --export=ALL,STAGES="numpy eval" slurms/stereo_vo.sh               # some stages only
#
# Stages (STAGES, default "views twin ros numpy f1000 eval"):
#   views   KITTI-layout views of the cuVSLAM sequence folders (sequences.py): links, calib.yaml, poses.txt
#   twin    twin_vo kitti_runner with and without bundle adjustment, one process per core (run_twin_vo.py)
#   ros     twin_vo as ROS 2 nodes: kitti_reader + stereo_vo_node at ROS_FPS (run_ros.py), three cores per run
#   numpy   the own NumPy stereo VO with and without the window (run_numpy_vo.py), one process per core;
#           room loops: seeds 0 and 1 of each condition (run_numpy_vo.py --room-seeds)
#   f1000   the own NumPy VO with the window and max_stereo_factors = 1000 instead of 150 (drone set only)
#   eval    integrations/stereo_vo/results/stereo_vo_{drone,room}.json (evaluate.py)
#
# Variables:
#   SETS     sequence sets. Default "drone room"
#   OUT      work folder. Default $STEREO_VO_WS/runs/<job id>
#   ROS_FPS  playback rate of kitti_reader: a number or "native". Default 10 (the upstream default)
#   PRIOR    an earlier job folder whose finished stages this job reuses (links), for example for "eval" only
#   FORCE    1: let "eval" overwrite results files that another job folder wrote
# Outputs: OUT/{twin_vo,ros,numpy_vo}/<set>/, OUT/cpu.log (load every 30 s), results/*.json in the repository.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
# shellcheck source=integrations/stereo_vo/env.sh
source "$REPO/integrations/stereo_vo/env.sh"
JOB=${SLURM_JOB_ID:-local}
SETS=${SETS:-drone room}
STAGES=${STAGES:-views twin ros numpy f1000 eval}
ROS_FPS=${ROS_FPS:-10}
OUT=${OUT:-$STEREO_VO_WS/runs/$JOB}
SRC=$IMV_DATA/cuvslam
mkdir -p "$OUT" || exit 1
# Count all cores: GNU nproc obeys OMP_NUM_THREADS.
NCPU=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
echo "[stereo_vo] job $JOB on $(hostname -s), $NCPU cores, stages: $STAGES, sets: $SETS"
( while true; do echo "$(date +%T) $(cut -d' ' -f1-3 /proc/loadavg)"; sleep 30; done ) > "$OUT/cpu.log" &
LOAD=$!
trap 'kill $LOAD 2>/dev/null' EXIT
T0=$(date +%s)
RC=0
if [[ -n ${PRIOR:-} ]]; then
  for sub in twin_vo ros numpy_vo numpy_vo_f1000; do
    [[ -d $PRIOR/$sub && ! -e $OUT/$sub ]] && ln -s "$PRIOR/$sub" "$OUT/$sub"
  done
fi

for set in $SETS; do
  if [[ " $STAGES " == *" views "* ]]; then
    python -m integrations.stereo_vo.sequences --src "$SRC/$set" --out "$STEREO_VO_WS/seq/$set" || RC=1
  fi
  if [[ " $STAGES " == *" twin "* ]]; then
    echo "[stereo_vo] twin_vo $set $(date +%T)"
    python -m integrations.stereo_vo.run_twin_vo --views "$STEREO_VO_WS/seq/$set"/*/ --modes ba pnp \
      --out "$OUT/twin_vo/$set" --workers "$NCPU" || RC=1
  fi
  if [[ " $STAGES " == *" ros "* ]]; then
    echo "[stereo_vo] ros $set at $ROS_FPS fps $(date +%T)"
    python -m integrations.stereo_vo.run_ros --views "$STEREO_VO_WS/seq/$set"/*/ --fps "$ROS_FPS" \
      --out "$OUT/ros/$set" --workers $(( NCPU / 3 > 40 ? 40 : NCPU / 3 )) || RC=1
  fi
  if [[ " $STAGES " == *" numpy "* ]]; then
    echo "[stereo_vo] numpy_vo $set $(date +%T)"
    python -m integrations.stereo_vo.run_numpy_vo --seq "$SRC/$set"/*/ --modes ba pnp \
      --out "$OUT/numpy_vo/$set" --workers "$NCPU" || RC=1
  fi
  if [[ " $STAGES " == *" f1000 "* && $set == drone ]]; then
    echo "[stereo_vo] numpy_vo max_stereo_factors=1000 $set $(date +%T)"
    python -m integrations.stereo_vo.run_numpy_vo --seq "$SRC/$set"/*/ --modes ba --set max_stereo_factors=1000 \
      --out "$OUT/numpy_vo_f1000/$set" --workers "$NCPU" || RC=1
  fi
done

if [[ " $STAGES " == *" eval "* ]]; then
  for set in $SETS; do
    python -m integrations.stereo_vo.evaluate --job "$OUT" --set "$set" --src "$SRC/$set" \
      --cuvslam "integrations/cuvslam/results/cuvslam_$set.json" \
      --out "integrations/stereo_vo/results/stereo_vo_$set.json" ${FORCE:+--force} || RC=1
  done
fi
echo "[stereo_vo] exit $RC after $(( $(date +%s) - T0 )) s"
exit $RC
