#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --partition=maxcpu
#SBATCH --job-name=plain_slam
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# plain_slam_ros2 (Naoki Akai): LiDAR-inertial odometry, SLAM with loop closure and localization, headless.
# The job builds the ROS 2 nodes with colcon, makes a simulated run with ground truth (MuJoCo ray casting,
# IMU from the true motion, MCAP bag), plays it into the nodes and measures the errors. CPU only.
# Lesson: integrations/plain_slam/README.md. Digest: third_party/_digests/plain_slam_ros2.md.
# Submit from the repository root:
#
#   sbatch slurms/plain_slam.sh
#   sbatch --export=ALL,QUICK=1 slurms/plain_slam.sh                 # smoke test: 13 s bag, 2 seeds, 3 minutes
#   sbatch --export=ALL,STEPS="figures rerun",OUT=/data/dust/group/it/crystalsfirst/aytac/plain_slam_ws/runs/26016999 slurms/plain_slam.sh
#   sbatch --partition=allcpu slurms/plain_slam.sh                   # when maxcpu is full
#
# Variables:
#   QUICK          1 runs the smoke test. Default 0.
#   STEPS          steps to run. Default "build test study figures rerun".
#   WORKERS        runs at the same time in the step "study". Default 10. Each run has its own ROS domain.
#   SEEDS          seeds of the sensor noise. Default "0 1 2 3 4".
#   OUT            directory of this study. Default $PLAIN_SLAM_WS/runs/JOBID.
#   KEEP_BAGS      1 keeps the bags of the study (16 GB). Default 0: the job removes them at the end.
#   PLAIN_SLAM_WS  colcon workspace and data root. Default /data/dust/group/it/crystalsfirst/aytac/plain_slam_ws.
#   VENV           uv venv with rerun-sdk 0.44.0 for the step "rerun".
#                  Default /data/dust/group/it/crystalsfirst/aytac/rerun_env/venv (install: slurms/object_map_rerun.sh).
#
# Steps:
#   build    colcon build of third_party/plain_slam_ros2 in $PLAIN_SLAM_WS (skipped if the commit is built)
#   test     pytest integrations/plain_slam/tests
#   study    46 bags (19 GB), 5 serial runs, 105 pool runs (LIO ablations, SLAM), 1 mapping run, 5 localization runs: 23 minutes
#   figures  integrations/plain_slam/figures/*.png from $OUT
#   rerun    one Rerun recording of the map and the trajectories
# Outputs:
#   integrations/plain_slam/figures/plain_slam_results.json and 0*.png   (QUICK=1: figures/quick/)
#   $OUT/runs/NAME/{run.json, run.npz, lio_3d_node.log, slam_3d_node.log, lio_3d_params.yaml, slam_3d_params.yaml}
#   $PLAIN_SLAM_WS/recordings/plain_slam_JOBID.rrd
# ROS: each run sets ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST and its own ROS_DOMAIN_ID.
#   The first domain comes from the job id: 1 + 11 * (JOBID mod 9). Worker k uses the first domain + k.
#   A run stops with exit code 3 if other nodes answer on its domain; the study then takes another domain.

set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
WS=${PLAIN_SLAM_WS:-/data/dust/group/it/crystalsfirst/aytac/plain_slam_ws}
QUICK=${QUICK:-0}
STEPS=${STEPS:-build test study figures rerun}
WORKERS=${WORKERS:-10}
SEEDS=${SEEDS:-0 1 2 3 4}
KEEP_BAGS=${KEEP_BAGS:-0}
JOB=${SLURM_JOB_ID:-local}
OUT=${OUT:-$WS/runs/$JOB}
VENV=${VENV:-/data/dust/group/it/crystalsfirst/aytac/rerun_env/venv}
INT=integrations/plain_slam
if [[ "$QUICK" == "1" ]]; then FIG=$INT/figures/quick; else FIG=$INT/figures; fi

export PLAIN_SLAM_WS=$WS
export PYTHONDONTWRITEBYTECODE=1                 # no __pycache__ in the repository
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_plain_slam
export OMP_NUM_THREADS=1
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
DOMAIN_BASE=$(( 1 + 11 * (${SLURM_JOB_ID:-0} % 9) ))
export ROS_DOMAIN_ID=$DOMAIN_BASE
export ROS_LOG_DIR=/data/dust/user/oezkanay/logs/ros
# The SLAM node writes and reads two files for each keyframe. /dev/shm is local memory, not a network disk.
export PLAIN_SLAM_SCRATCH=/dev/shm/plain_slam_$JOB
mkdir -p "$PLAIN_SLAM_SCRATCH" "$OUT" "$ROS_LOG_DIR" "$WS/recordings"
trap 'rm -rf "/dev/shm/plain_slam_${JOB:?}"' EXIT

source /etc/profile.d/modules.sh
module load maxwell pixi
cd "$REPO"
[[ -d $INT ]] || { echo "[plain_slam] $REPO is not the repository root." >&2; exit 2; }
ROS=(pixi run --frozen -e ros)
has() { [[ " $STEPS " == *" $1 "* ]]; }
echo "[plain_slam] host $(hostname), job $JOB, cpu $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs), $(nproc --all) cores"
echo "[plain_slam] steps '$STEPS', quick $QUICK, workers $WORKERS, seeds '$SEEDS', ROS domains from $DOMAIN_BASE, out $OUT"

if has build; then
    echo "[plain_slam] step build"
    JOBS=${SLURM_CPUS_PER_TASK:-8} "${ROS[@]}" bash $INT/build_ws.sh
fi

if has test; then
    echo "[plain_slam] step test"
    "${ROS[@]}" python -m pytest -q -p no:cacheprovider -W ignore::DeprecationWarning $INT/tests
fi

if has study; then
    echo "[plain_slam] step study"
    ARGS=(--out "$OUT" --workers "$WORKERS" --domain-base "$DOMAIN_BASE" --results "$FIG/plain_slam_results.json" --seeds $SEEDS)
    [[ "$QUICK" == "1" ]] && ARGS+=(--quick)
    [[ "$KEEP_BAGS" == "1" ]] && ARGS+=(--keep-bags)
    "${ROS[@]}" python -u -m integrations.plain_slam.experiments "${ARGS[@]}"
fi

if has figures; then
    echo "[plain_slam] step figures"
    "${ROS[@]}" python -m integrations.plain_slam.plots --runs "$OUT" --results "$FIG/plain_slam_results.json" --out "$FIG"
fi

if has rerun; then
    echo "[plain_slam] step rerun"
    if [[ -x $VENV/bin/python ]]; then
        RRD=$WS/recordings/plain_slam_$JOB.rrd
        "$VENV/bin/python" -m integrations.plain_slam.to_rerun --runs "$OUT" --out "$RRD"
        echo "[plain_slam] view: $VENV/bin/rerun $RRD"
    else
        echo "[plain_slam] step rerun skipped: $VENV/bin/python is missing (install note: slurms/object_map_rerun.sh)"
    fi
fi
echo "[plain_slam] done"
