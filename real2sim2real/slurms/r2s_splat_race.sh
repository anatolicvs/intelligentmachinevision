#!/bin/bash
#SBATCH --time=0-01:00:00
#SBATCH --nodes=1
# GPU: bfloat16 and 48 GB; one method per GPU
#SBATCH --job-name=r2s_race
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# One phone video, many ways to a splat (real2sim2real/experiments/splat_race.py):
#
#   sbatch --export=ALL,SCENE=FOLDER,RACE=FOLDER real2sim2real/slurms/r2s_splat_race.sh
#
# Install once: integrations/anysplat/install_env.sh, perception/recosplat/install_env.sh, perception/rememsplat/install_env.sh,
# real2sim2real/envs/nerfstudio.sh, real2sim2real/envs/demo.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
: "${SCENE:?set SCENE to a scene folder}" "${RACE:?set RACE to the output folder}"
export PYTHONPATH=$PWD PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MKL_THREADING_LAYER=GNU
N=$(nvidia-smi -L | wc -l); k=0; PIDS=()
[[ -f $RACE/photos.npz ]] || "$IMV_DATA/real2sim2real/envs/demo/bin/python" -m real2sim2real.experiments.splat_race photos "$SCENE" "$RACE"
run() {  # run ENVIRONMENT METHOD on the next GPU
  CUDA_VISIBLE_DEVICES=$((k % N)) HF_HOME=$IMV_DATA/$1/hf_home TORCH_HOME=$IMV_DATA/$1/torch_home \
    "$IMV_DATA/$1/venv/bin/python" -W ignore -m real2sim2real.experiments.splat_race "$2" "$RACE" > "$RACE/$2.log" 2>&1
}
batch() { for p in "${PIDS[@]}"; do wait "$p" || FAILED=1; done; PIDS=(); }
FAILED=0
[[ -d $IMV_DATA/nerfstudio/torch_home ]] || ln -s "$IMV_DATA/real2sim2real/torch_home" "$IMV_DATA/nerfstudio/torch_home"  # LPIPS weights
for job in "anysplat gsplat" "anysplat anysplat" "recosplat recosplat" "rememsplat rememsplat" "recosplat recosplat_own_poses" \
  "nerfstudio splatfacto" "nerfstudio splatfacto_poses"; do
  run $job & PIDS+=($!); k=$((k + 1))
  if (( k % N == 0 )); then batch; fi
done
batch
tail -qn 3 "$RACE"/*.log
k=0; run anysplat score && grep psnr "$RACE/score.log"
echo "[race] done, failed: $FAILED"; exit $FAILED
