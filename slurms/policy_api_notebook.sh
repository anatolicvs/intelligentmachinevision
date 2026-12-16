#!/bin/bash
#SBATCH --time=0-01:30:00
#SBATCH --nodes=1
# imv-gpu: default  # the full notebook serves one replica on each GPU of the node
#SBATCH --job-name=policy_api_notebook
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Policy API project: execute a notebook of the project top to bottom with nbclient and keep its outputs.
# Guide: integrations/policy_api/README.md. Submit from the repository root:
#
#   tools/submit.sh --test-only slurms/policy_api_notebook.sh
#   tools/submit.sh slurms/policy_api_notebook.sh                                  # demo.ipynb on the site default GPU
#   tools/submit.sh --export=ALL,NOTEBOOK=kaggle slurms/policy_api_notebook.sh     # kaggle/demo_kaggle.ipynb on GPU 0
#   tools/submit.sh --constraint=L40S --export=ALL,NOTEBOOK=kaggle,KEEP=0 slurms/policy_api_notebook.sh
#   tools/submit.sh --export=ALL,FRAMES=1 slurms/policy_api_notebook.sh            # figures with the video frames
#
# Each run adds its GPU and its numbers to integrations/policy_api/results/gpu_runs/. The third command above does
# only that: it measures another GPU type and leaves the stored notebook as it is.
#
# Variables:
#   NOTEBOOK  demo (default): all sections. kaggle: sections 1 to 7 on one GPU.
#   KEEP      1 (default): the executed notebook is stored in the repository. 0: it goes to the run folder only.
#   FRAMES    0 (default): the figures show boxes on a gray canvas, and the stored notebook holds no pixel of the
#             videos (they carry no license). 1: the figures show the frames; with KEEP=1 the executed notebook
#             goes beside the stored one as <name>_with_frames.ipynb. Git ignores that file.
#   ONLINE    1: Hugging Face downloads are allowed (a run with an empty POLICY_API_ROOT). Default 0.
#   TENSORBOARD_ROOT  event files go to $TENSORBOARD_ROOT/policy_api/<run>_<job>. Default $IMV_DATA/tensorboard.
#   Runtime and folders: integrations/policy_api/job_env.sh (POLICY_API_ROOT, RUNTIME, OMP_THREADS).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
cd "$REPO" || exit 1
RUNTIME=${RUNTIME:-venv}     # the notebook needs OpenCV, PEFT and a Jupyter kernel: the uv environment has them
source integrations/policy_api/job_env.sh
check_runtime || exit 1
NOTEBOOK=${NOTEBOOK:-demo}
KEEP=${KEEP:-1}
FRAMES=${FRAMES:-0}
case $NOTEBOOK in
  demo) NB=integrations/policy_api/demo.ipynb ;;
  kaggle) NB=integrations/policy_api/kaggle/demo_kaggle.ipynb; export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} ;;
  *) echo "NOTEBOOK must be demo or kaggle" >&2; exit 2 ;;
esac
OUT=$ROOT/runs/notebook_$JOB
mkdir -p "$OUT" || exit 1
PY_ENV+=(SHOW_FRAMES="$FRAMES")
STORE=
if [[ $KEEP == 1 ]]; then
  if [[ $FRAMES == 1 ]]; then STORE=${NB%.ipynb}_with_frames.ipynb; else STORE=$NB; fi
  mkdir -p "$(dirname "$STORE")" || exit 1
fi
if [[ ${ONLINE:-0} == 1 ]]; then PY_ENV+=(HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0); fi
step() { echo "[policy_api_notebook] $(date +%H:%M:%S) $*"; }
step "job $JOB notebook $NB runtime $RUNTIME frames $FRAMES store ${STORE:-no} gpus: $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | xargs)"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw \
    --format=csv,noheader,nounits -l 1 > "$OUT/gpu.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT

# The kernel runs in the folder of the notebook. The full notebook starts and stops its own Ray cluster (section 8),
# with the Ray token of the job (job_env.sh). A failed run writes its cells to the run folder and keeps the stored
# notebook.
pyrun - "$NB" "$OUT/$(basename "$NB")" "$STORE" <<'PY'
import pathlib, sys, time
import nbformat
from nbclient import NotebookClient

src, out, store = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
nb = nbformat.read(src, as_version=4)
t0 = time.time()
try:
    NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(src.parent)}}).execute()
except Exception:
    nbformat.write(nb, out)
    print(f"[policy_api_notebook] failed after {time.time() - t0:.0f} s; cells with outputs: {out}")
    raise
nbformat.write(nb, out)
if store:
    nbformat.write(nb, store)
print(f"[policy_api_notebook] {src} executed in {time.time() - t0:.0f} s; copy: {out}")
PY
rc=$?
step "done rc=$rc"
exit $rc
