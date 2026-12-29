#!/bin/bash
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=recosplat_kaggle
#SBATCH --ntasks-per-node=1
#
# Run the complete Kaggle notebook before the upload, two times: as a normal user, and with USER=root LOGNAME=root
# (Kaggle runs as root). A T4 has no flash attention in bfloat16, so RECOSPLAT_NO_FLASH=1 (the default here) makes any
# GPU compute the attention in float32 as on a T4. MEMORY_GB limits the GPU memory of the model to that of a T4. With
# two or more GPUs the runs go in parallel; GPUS="1" puts both on GPU 1, one after the other.
#
#   sbatch perception/recosplat/kaggle/proof_job.sh
#   python perception/recosplat/kaggle/build_kaggle.py --collect PROOF/user PROOF/root
#
# Each run starts in an empty folder, installs its environment and downloads the weights from the Hugging Face Hub,
# as on Kaggle.
set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
NOTEBOOK=$REPO/perception/recosplat/kaggle/notebooks/recosplat-online-gaussian-splatting.ipynb
PROOF=${PROOF:-${RECOSPLAT_ROOT:-$IMV_DATA/recosplat}/kaggle_proof/${SLURM_JOB_ID:-local}}
LOCAL=${LOCAL:-/dev/shm/recosplat_nb_${USER}_${SLURM_JOB_ID:-local}}
KERNEL_PY=${KERNEL_PY:-$IMV_DATA/kaggle_rl/venv_py313/bin/python}  # a Python with jupyter nbconvert and ipykernel
MEMORY_GB=${MEMORY_GB:-14.5}
NGPU=$(nvidia-smi -L | wc -l)
read -ra GPUS <<< "${GPUS:-$(seq -s ' ' 0 $((NGPU - 1)))}"
export RECOSPLAT_NO_FLASH=${RECOSPLAT_NO_FLASH:-1}
mkdir -p "$PROOF" "$LOCAL" || exit 1
trap 'rm -rf "$LOCAL"' EXIT
unset PYTHONPATH VIRTUAL_ENV UV_CACHE_DIR

one_run() {
  local name=$1 gpu=$2 dir=$LOCAL/$1 extra=() t0=$SECONDS rc
  mkdir -p "$dir" "$PROOF/$name" && cp "$NOTEBOOK" "$dir/run.ipynb" || return 1
  if [[ $name == root ]]; then extra=(USER=root LOGNAME=root); else extra=(); fi
  (cd "$dir" && env "${extra[@]}" CUDA_VISIBLE_DEVICES="$gpu" RECO_NB_WORK="$dir/work" RECO_NB_MEMORY_GB="$MEMORY_GB" \
    "$KERNEL_PY" -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output done.ipynb \
    run.ipynb > nbconvert.log 2>&1)
  rc=$?
  cp -r "$dir"/{done.ipynb,nbconvert.log,recosplat_out} "$PROOF/$name/" 2> /dev/null
  echo "[proof] $name: exit $rc after $((SECONDS - t0)) s, $(du -sh "$dir/work" | cut -f1) in the work folder"
  return $rc
}

rc=0
if [[ ${#GPUS[@]} -ge 2 ]]; then
  pids=()
  for k in 0 1; do one_run "$([[ $k == 0 ]] && echo user || echo root)" "${GPUS[$k]}" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
else
  for name in user root; do one_run "$name" "${GPUS[0]}" || rc=1; done
fi
exit $rc
