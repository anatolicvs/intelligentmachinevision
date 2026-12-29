#!/bin/bash
#SBATCH --time=0-00:20:00
#SBATCH --nodes=1
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=r2s_speed
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# How long does the robot wait for its policy on this GPU type, and what does the GPU do meanwhile (Nsight Systems)?
# Start it once for each GPU type:
#
#   sbatch --constraint=GPU_TYPE --export=ALL,CKPT=CHECKPOINT/STEP,OUT=FOLDER real2sim2real/slurms/r2s_policy_speed.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
: "${CKPT:?set CKPT to a checkpoint of the student}" "${OUT:?set OUT to the output folder}"
export OPENPI_ROOT=${OPENPI_ROOT:-$IMV_DATA/openpi} CUDA_VISIBLE_DEVICES=0 PYTHONNOUSERSITE=1 PYTHONPATH=$PWD
export HF_HOME=$OPENPI_ROOT/hf_home OPENPI_DATA_HOME=$OPENPI_ROOT/cache/openpi_data XDG_CACHE_HOME=$OPENPI_ROOT/cache/xdg MPLBACKEND=agg
mkdir -p "$OUT"
name=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0 | tr ' ' '_')
run=("$OPENPI_ROOT/venv/bin/python" -m real2sim2real.experiments.policy_speed --checkpoint "$CKPT")
[[ -s $OUT/$name.json ]] || "${run[@]}" --out "$OUT/$name.json"
export TMPDIR=$(mktemp -d /tmp/imv_nsys.XXXX); trap 'rm -rf "$TMPDIR"' EXIT
for nsys in $(ls -d /opt/nvidia/nsight-systems/*/bin/nsys | sort -V) $(command -v nsys); do     # some versions crash together with JAX
  "$nsys" profile --trace=cuda,nvtx --export=sqlite --force-overwrite=true -o "$TMPDIR/run" "${run[@]}" --answers 30 --out "$OUT/$name.profiled.json" || true
  if python3 -m real2sim2real.tools.nsight "$TMPDIR/run.sqlite" --range answer > "$TMPDIR/run.json"; then
    cp "$TMPDIR/run.json" "$OUT/$name.nsight.json"; cat "$TMPDIR/run.json"; exit 0
  fi
done
echo "no installed Nsight Systems could read this GPU"
