#!/bin/bash
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
# imv-gpu: default  # the 17.0.1 wheel needs compute capability 8.0 or newer (V100: "invalid device symbol")
#SBATCH --job-name=cuvslam
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The cuVSLAM lesson (integrations/cuvslam/README.md). Submit from the repository root:
#
#   bash integrations/cuvslam/setup.sh                                   # once, on any node
#   tools/submit.sh slurms/cuvslam.sh
#   tools/submit.sh --export=ALL,STAGES="track eval" slurms/cuvslam.sh   # some stages only
#
# Stages (STAGES, default "render track eval"):
#   smoke   all five modes on OUT/smoke/rich10 (render.py --duration 10), to check the install on a GPU
#   euroc   stereo, stereo-inertial and SLAM on the EuRoC sequences EUROC (euroc.py; fetch them first, see the README)
#   render  the room sequences of render.py (each condition, SEEDS seeds) and the stereo copies of the ViPE drone
#           flights (drone_stereo.py), on the cores with EGL; a finished folder is skipped
#   track   every sequence in every mode (track.py): WORKERS processes on each GPU, inside the container (py.sh)
#   eval    integrations/cuvslam/results/*.json and the tables (evaluate.py), the figure (plots.py)
#
# Variables:
#   DRONE_PY  Python with MuJoCo for the renders. Default $IMV_DATA/drone_mujoco/venv/bin/python
#   PLOT_PY   Python with matplotlib for the figure. Default .pixi/envs/pora/bin/python
#   OUT       data folder. Default $IMV_DATA/cuvslam
#   VIDEOS    ViPE drone videos (slurms/vipe_drone.sh). Default $IMV_DATA/vipe_drone/videos
#   SEEDS     room sequences for each condition. Default 20
#   WORKERS   tracker processes on each GPU. Default 16 (the work is bound by PNG decoding on the cores)
#   EUROC     EuRoC sequences in $IMV_DATA/datasets/euroc. Default "MH_01_easy V1_01_easy"
# Outputs: OUT/room/<condition>-s<seed>/, OUT/drone/<video>/, OUT/jobs/<job id>/{runs_*.jsonl, nvidia_smi.csv}.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source "$REPO/tools/env.sh"

DRONE_PY=${DRONE_PY:-$IMV_DATA/drone_mujoco/venv/bin/python}
PLOT_PY=${PLOT_PY:-$REPO/.pixi/envs/pora/bin/python}
OUT=${OUT:-$IMV_DATA/cuvslam}
VIDEOS=${VIDEOS:-$IMV_DATA/vipe_drone/videos}
SEEDS=${SEEDS:-20}
WORKERS=${WORKERS:-16}
EUROC=${EUROC:-MH_01_easy V1_01_easy}
STAGES=${STAGES:-render track eval}
JOB=${SLURM_JOB_ID:-local}
J=$OUT/jobs/$JOB
mkdir -p "$J" "$OUT/room" "$OUT/drone" || exit 1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MUJOCO_GL=egl
NCPU=$(nproc)
NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((NGPU - 1)))
echo "[cuvslam] job $JOB, $NGPU GPUs, $NCPU cores, stages: $STAGES"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | tee "$J/gpu.txt"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv -l 5 > "$J/nvidia_smi.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT
host_py() { env -u PYTHONPATH PYTHONPATH="$REPO" "$DRONE_PY" "$@"; }
T0=$(date +%s)
RC=0

if [[ " $STAGES " == *" smoke "* ]]; then
  [[ -f $OUT/smoke/rich10/meta.json ]] || host_py -m integrations.cuvslam.render --out "$OUT/smoke/rich10" --condition rich --duration 10
  integrations/cuvslam/py.sh -m integrations.cuvslam.track --seq "$OUT/smoke/rich10" \
    --modes mono stereo inertial slam imu --out "$J/runs_smoke.jsonl" --workers-per-gpu 1 || RC=1
  cat "$J/runs_smoke.jsonl"
fi

if [[ " $STAGES " == *" euroc "* ]]; then
  # shellcheck disable=SC2086  # EUROC is a list of sequence names
  integrations/cuvslam/py.sh -m integrations.cuvslam.euroc track --data "$IMV_DATA/datasets/euroc" \
    --out "$J/runs_euroc.jsonl" $EUROC || RC=1
fi

if [[ " $STAGES " == *" render "* ]]; then
  echo "[cuvslam] render room $(date +%T)"
  host_py -m integrations.cuvslam.render --all --seeds "$SEEDS" --out "$OUT/room" --workers "$NCPU" || RC=1
  echo "[cuvslam] render drone $(date +%T)"
  host_py -m integrations.cuvslam.drone_stereo --videos "$VIDEOS" --out "$OUT/drone" --workers "$NCPU" || RC=1
  echo "[cuvslam] render done after $(( $(date +%s) - T0 )) s"
fi

if [[ " $STAGES " == *" track "* ]]; then
  echo "[cuvslam] track room $(date +%T)"
  integrations/cuvslam/py.sh -m integrations.cuvslam.track --seq "$OUT"/room/*/ \
    --modes mono stereo inertial slam imu --out "$J/runs_room.jsonl" --workers-per-gpu "$WORKERS" || RC=1
  echo "[cuvslam] track drone $(date +%T)"
  integrations/cuvslam/py.sh -m integrations.cuvslam.track --seq "$OUT"/drone/*/ \
    --modes mono stereo slam --out "$J/runs_drone.jsonl" --workers-per-gpu "$WORKERS" || RC=1
  echo "[cuvslam] track done after $(( $(date +%s) - T0 )) s"
fi

if [[ " $STAGES " == *" eval "* ]]; then
  # EuRoC rows: this job's euroc stage, else the newest earlier one.
  EUROC_RUNS=$J/runs_euroc.jsonl
  [[ -f $EUROC_RUNS ]] || EUROC_RUNS=$(ls -t "$OUT"/jobs/*/runs_euroc.jsonl 2>/dev/null | head -1)
  host_py -m integrations.cuvslam.evaluate --runs "$J" --vipe integrations/vipe/results/drone_vipe_videos.json \
    ${EUROC_RUNS:+--euroc "$EUROC_RUNS"} --out integrations/cuvslam/results || RC=1
  env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH="$REPO" "$PLOT_PY" -m integrations.cuvslam.plots --data "$OUT" \
    --results integrations/cuvslam/results --out integrations/cuvslam/figures/cuvslam_results.png || RC=1
fi
echo "[cuvslam] exit $RC after $(( $(date +%s) - T0 )) s"
exit $RC
