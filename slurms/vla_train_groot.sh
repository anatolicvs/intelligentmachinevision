#!/bin/bash
#SBATCH --time=0-08:00:00
#SBATCH --nodes=1
# imv-gpu: default  # compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=vla_train
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# GPU-first VLA training on one GPU node (L40S 48 GB / A100 80 GB / H100 80 GB / H200 141 GB).
# Supports TWO training engines cleanly behind one Slurm script:
#   ENGINE=vla_lab  (default) Trains our GPU PyTorch FlowMatchingVLA & ActionChunkingVLA
#                   (vla/tutorials/05_train_vla_flow_matching_vs_act.py) + offline release_check.
#                   Works immediately on any A100/L40S/H100/H200 (no .sif required).
#   ENGINE=gr00t    Fine-tunes NVIDIA Isaac GR00T N1.7 (3B, frozen Cosmos-Reason2-2B VLM +
#                   tuned projector & diffusion action head) inside Singularity
#                   (urdf2vla_gr00t.sif), verifying >=44 GB VRAM and >=75 GB free disk
#                   (each GR00T checkpoint is ~24 GB), then runs offline release_check.
#
# Submit from the repository root:
#   tools/submit.sh --export=ALL,ENGINE=vla_lab,EPOCHS=60 slurms/vla_train_groot.sh
#   tools/submit.sh --constraint="${IMV_GPU_CONSTRAINT_80GB:?set it in your site file}" --export=ALL,ENGINE=gr00t,PROJECT=$HOME/vla_projects/franka,DATASET=demos,MAX_STEPS=10000 slurms/vla_train_groot.sh
#
# ENGINE=gr00t needs a GPU with 44 GB or more. The second example selects the GPU class 80gb of your site file:
# run "source tools/env.sh" in your shell first.
#
# Variables:
#   ENGINE       vla_lab (default) or gr00t
#   PROJECT      urdf2vla project directory (for ENGINE=gr00t, default: $HOME/vla_projects/franka)
#   DATASET      dataset name under PROJECT/datasets/ (default: demos)
#   MAX_STEPS    GR00T fine-tune steps (default: 10000; ~2.7 h on L40S, ~42 GB VRAM)
#   BATCH_SIZE   GR00T global batch size (default: 32)
#   SAVE_LIMIT   GR00T checkpoints kept (default: 2 -> needs ~72 GB free disk)
#   EPOCHS       vla_lab training epochs (default: 60)
#   DEMOS_PATH   HDF5/NPZ demo file for ENGINE=vla_lab (default: vla/outputs/tutorial03/demos.hdf5)
#   OUT_ROOT     output root for ENGINE=vla_lab (default: $HOME/vla_runs/train)

set +u

REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source "$REPO/tools/env.sh"
[[ -f pixi.toml && -d vla && -d third_party/urdf2vla ]] || {
    echo "[vla_train] $PWD is not this repository. Submit from the repository root." >&2
    exit 2
}

ENGINE=${ENGINE:-vla_lab}
PROJECT=${PROJECT:-$HOME/vla_projects/franka}
DATASET=${DATASET:-demos}
MAX_STEPS=${MAX_STEPS:-10000}
BATCH_SIZE=${BATCH_SIZE:-32}
SAVE_LIMIT=${SAVE_LIMIT:-2}
EPOCHS=${EPOCHS:-60}
DEMOS_PATH=${DEMOS_PATH:-vla/outputs/tutorial03/demos.hdf5}
OUT_ROOT=${OUT_ROOT:-$HOME/vla_runs/train}
RUN_DIR="$OUT_ROOT/${ENGINE}_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}"

PG_PY="$PWD/third_party/mujoco_playground/.venv/bin/python"
PY=$([[ -x "$PG_PY" ]] && echo "$PG_PY" || echo "python")

set -u
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-16}}
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export MPLCONFIGDIR="/tmp/mpl_${USER}_${SLURM_JOB_ID:-local}"
mkdir -p "$RUN_DIR" "$MPLCONFIGDIR" "$HF_HOME"

echo "[vla_train] engine=$ENGINE node=$(hostname -f) gpu=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -1)"

if [[ "$ENGINE" == "gr00t" ]]; then
    # Verify >= 44 GB GPU VRAM and >= (SAVE_LIMIT + 1) * 24 GB free disk before launching GR00T N1.7
    VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0)
    if (( VRAM_MB < 43000 )); then
        echo "[vla_train] ERROR: GR00T N1.7 fine-tuning requires >=44 GB VRAM (found ${VRAM_MB} MiB)." >&2
        echo "[vla_train] Submit to a GPU with 44 GB or more, for example the GPU class 80gb of your site file:" >&2
        echo "[vla_train]   tools/submit.sh --constraint=\"\${IMV_GPU_CONSTRAINT_80GB:?set it in your site file}\" --export=ALL,ENGINE=gr00t,... slurms/vla_train_groot.sh" >&2
        exit 2
    fi
    FREE_GB=$(df -BG --output=avail "$PROJECT" 2>/dev/null | tail -1 | tr -dc '0-9' || echo 0)
    NEED_GB=$(( (SAVE_LIMIT + 1) * 24 ))
    echo "[vla_train] GPU VRAM=${VRAM_MB} MiB (OK >= 44 GB)  free_disk=${FREE_GB} GB (needed >= ${NEED_GB} GB)"
    if (( FREE_GB < NEED_GB )); then
        echo "[vla_train] WARNING: low disk space (${FREE_GB} GB < ${NEED_GB} GB for 24 GB checkpoints)." >&2
    fi
    echo "[vla_train] Launching GR00T N1.7 fine-tune inside Singularity (urdf2vla_gr00t.sif)..."
    "$PY" vla/tools/singularity_urdf2vla.py train_vla \
        --project "$PROJECT" \
        --dataset "$DATASET" \
        --max-steps "$MAX_STEPS" \
        --batch-size "$BATCH_SIZE" \
        --save-total-limit "$SAVE_LIMIT"
    echo "[vla_train] GR00T training + offline release_check finished."
    echo "  Next: tools/submit.sh --export=ALL,MODE=eval,PROJECT=$PROJECT,MODEL=training/$(basename "$PROJECT")_${DATASET}/checkpoints/checkpoint-${MAX_STEPS} slurms/vla_eval_view.sh"
elif [[ "$ENGINE" == "vla_lab" ]]; then
    "$PY" - <<'PREFLIGHT_PY' || exit 2
import sys, torch
if torch.cuda.is_available():
    try:
        torch.ones(4, device="cuda").sum().item()
        print(f"[vla_train] torch {torch.__version__}  gpu={torch.cuda.get_device_name(0)}")
    except Exception as exc:
        sys.stderr.write(f"[vla_train] GPU {torch.cuda.get_device_name(0)} unsupported by torch ({type(exc).__name__}). Avoid V100.\n")
        raise SystemExit(1)
PREFLIGHT_PY
    "$PY" vla/tutorials/05_train_vla_flow_matching_vs_act.py \
        --demos "$DEMOS_PATH" \
        --epochs "$EPOCHS" \
        --device cuda \
        --out "$RUN_DIR" \
        --test
    echo "[vla_train] vla_lab checkpoints & release_check saved in $RUN_DIR"
else
    echo "[vla_train] Unknown ENGINE='$ENGINE'. Use vla_lab or gr00t." >&2
    exit 2
fi
