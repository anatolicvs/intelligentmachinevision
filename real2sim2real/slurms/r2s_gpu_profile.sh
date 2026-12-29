#!/bin/bash
#SBATCH --time=0-01:30:00
#SBATCH --nodes=1
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=r2s_profile
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# What does the GPU do in two stages of this folder? NVIDIA Nsight Systems watches each stage three times.
#
#   splat    train the 3D Gaussians of the synthetic tabletop with gsplat, then draw the hidden views
#   policy   30 answers of the pi0.5 policy. Needs CKPT, a checkpoint folder (real2sim2real/docs/hub.md)
#
# Start it once for each GPU type. Then one command makes the table and the MLflow runs:
#
#   sbatch --constraint=GPU_TYPE --export=ALL,CKPT=CHECKPOINT/STEP real2sim2real/slurms/r2s_gpu_profile.sh
#   $IMV_DATA/real2sim2real/envs/gsplat/bin/python -m real2sim2real.experiments.gpu_profile
#
# Install once: bash real2sim2real/envs/core.sh && bash real2sim2real/envs/gsplat.sh. The policy also needs openpi.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real}
JOB=${SLURM_JOB_ID:-local}
WORK=$ROOT/gpu_profile/$JOB                    # the large Nsight files stay here
OUT=real2sim2real/results/gpu_profile/$JOB     # the small summaries go to git
mkdir -p "$WORK" "$OUT"
export TMPDIR=$(mktemp -d /tmp/r2s_profile.XXXX)   # Nsight Systems keeps its session here: a folder of this machine, not a shared one
trap 'rm -rf "$TMPDIR"' EXIT
export CUDA_VISIBLE_DEVICES=0 R2S_GPUS=1 PYTHONPATH=$PWD PYTHONNOUSERSITE=1 MUJOCO_GL=egl TENSORBOARD_ROOT=$WORK/tensorboard
export OPENPI_ROOT=${OPENPI_ROOT:-$IMV_DATA/openpi}
export HF_HOME=$OPENPI_ROOT/hf_home OPENPI_DATA_HOME=$OPENPI_ROOT/cache/openpi_data XDG_CACHE_HOME=$OPENPI_ROOT/cache/xdg
VERSIONS=$(ls /opt/nvidia/nsight-systems/*/bin/nsys 2> /dev/null | sort -V; command -v nsys || true)
[[ -n $VERSIONS ]] || { echo "Install NVIDIA Nsight Systems: https://developer.nvidia.com/nsight-systems" >&2; exit 2; }

watch() {   # watch NAME [--range NVTX_NAME] -- COMMAND ...: three runs under Nsight Systems, one summary for each
  local name=$1 range=() nsys; shift
  while [[ $1 != -- ]]; do range+=("$1"); shift; done; shift
  for k in 1 2 3; do
    for nsys in $VERSIONS; do      # a version of Nsight Systems can crash with one version of PyTorch or JAX: take the next
      "$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite --force-overwrite=true \
        -o "$WORK/${name}_$k" "${@//REPEAT/$k}" || continue
      python3 -m real2sim2real.tools.nsight "$WORK/${name}_$k.sqlite" "${range[@]}" > "$WORK/${name}_$k.json" || continue
      "$nsys" --version > "$OUT/${name}_nsight.txt"; VERSIONS=$nsys; break
    done
    [[ -s $WORK/${name}_$k.json ]] || { echo "No installed Nsight Systems can read this GPU." >&2; exit 1; }
    cp "$WORK/${name}_$k.json" "$WORK/${name}_$k.result.json" "$OUT/"
  done
}

"$ROOT/envs/gsplat/bin/python" - "$(git rev-parse HEAD)" > "$OUT/machine.json" <<'PY'
import json, subprocess, sys, gsplat, torch
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader", "-i", "0"],
                     capture_output=True, text=True).stdout.strip().split(", ")
print(json.dumps({"gpu": gpu[0], "driver": gpu[1], "memory": gpu[2], "cuda": torch.version.cuda, "torch": torch.__version__,
                  "gsplat": gsplat.__version__, "commit": sys.argv[1]}))
PY
SPLAT=("$ROOT/envs/core/bin/python" -m real2sim2real.experiments.recon_sweep --seeds 1 --depth-weights 0)
watch splat -- "${SPLAT[@]}" --steps 7000 --root "$WORK/splat_REPEAT" --out "$WORK/splat_REPEAT.result.json"
if [[ -n ${CKPT:-} ]]; then
  watch policy --range answer -- "$OPENPI_ROOT/venv/bin/python" -m real2sim2real.experiments.policy_speed \
    --checkpoint "$CKPT" --answers 30 --out "$WORK/policy_REPEAT.result.json"
fi
# Nsight Compute reads the counters of the GPU for the kernel that draws the Gaussians: 5 calls after the first 200.
NCU=$(command -v ncu || ls /usr/local/cuda-*/bin/ncu 2> /dev/null | sort -V | tail -1)
"${NCU:-ncu}" --target-processes all --kernel-name regex:rasterize_to_pixels --launch-skip 200 --launch-count 5 \
  --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed \
  -f -o "$WORK/splat_kernel" "${SPLAT[@]}" --steps 300 --root "$WORK/splat_kernel" --out "$WORK/splat_kernel.result.json" \
  && "$NCU" --import "$WORK/splat_kernel.ncu-rep" --csv --page raw | python3 -m real2sim2real.tools.nsight --kernels > "$OUT/splat_kernel.json" \
  || echo "[r2s_profile] Nsight Compute cannot read the counters of this GPU"
echo "[r2s_profile] done: $OUT"
