#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
# GPU: RT cores for rendering (L40S, RTX 6000, A6000)
#SBATCH --job-name=vla_pipeline
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Run the VLA lab (vla/README.md) on one GPU node.
#
# Modes (MODE=...):
#   tutorials  (default) The six tutorials of vla/ in order: URDF, physics checks, demonstrations, LeRobot data set,
#              training, closed-loop evaluation. Then the Rerun recordings. It needs no container.
#   urdf2vla   Phases 1 to 3a of third_party/urdf2vla in the Singularity images urdf2vla_arena.sif and
#              urdf2vla_gr00t.sif. It needs a GPU with RT cores (L40S, RTX 6000, A6000).
#
# Submit from the repository root:
#   sbatch slurms/vla_pipeline.sh
#   sbatch --partition="$IMV_GPU_PARTITION" --constraint="${IMV_GPU_CONSTRAINT:?set it in your shell}" --export=ALL,MODE=tutorials,NUM_DEMOS=40,EPOCHS=50 slurms/vla_pipeline.sh
#   sbatch --export=ALL,MODE=urdf2vla,PROJECT=projects/franka,NUM_DEMOS=50 slurms/vla_pipeline.sh
#
# The second example runs on a GPU with compute capability 8.0 or higher.
#
# Variables:
#   MODE       tutorials (default) or urdf2vla
#   PROJECT    urdf2vla project dir when MODE=urdf2vla (default: $HOME/vla_projects/franka)
#   EXAMPLE    urdf2vla example project.yaml (default: third_party/urdf2vla/examples/franka/project.yaml)
#   NUM_DEMOS  scripted demonstrations to collect (default: 24 for tutorials, 50 for urdf2vla)
#   EPOCHS     training epochs for Tutorial 05 when MODE=tutorials (default: 40)
#   OUT_ROOT   output root for MODE=tutorials (default: $HOME/vla_runs)

set +u

REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
[[ -f pixi.toml && -d vla && -d third_party/urdf2vla ]] || {
    echo "[vla_pipeline] $PWD is not this repository. Submit from the repository root." >&2
    exit 2
}

MODE=${MODE:-tutorials}
NUM_DEMOS=${NUM_DEMOS:-$([[ "$MODE" == "urdf2vla" ]] && echo 50 || echo 24)}
EPOCHS=${EPOCHS:-40}
OUT_ROOT=${OUT_ROOT:-$HOME/vla_runs}
RUN_DIR="$OUT_ROOT/${SLURM_JOB_NAME:-vla_pipeline}_${MODE}_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}"
PROJECT=${PROJECT:-$HOME/vla_projects/franka}
EXAMPLE=${EXAMPLE:-third_party/urdf2vla/examples/franka/project.yaml}

PG_PY="$PWD/third_party/mujoco_playground/.venv/bin/python"
if [[ -x "$PG_PY" ]]; then
    PY="$PG_PY"
else
    HOOK=$(pixi shell-hook --frozen --no-install) || { echo "[vla_pipeline] pixi shell-hook failed" >&2; exit 2; }
    eval "$HOOK"
    PY="python"
fi

set -u
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-16}}
export MPLCONFIGDIR="/tmp/mpl_${USER}_${SLURM_JOB_ID:-local}"
mkdir -p "$RUN_DIR" "$MPLCONFIGDIR"

echo "[vla_pipeline] mode=$MODE node=$(hostname -f) gpu=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -1)"

# Stop now if this PyTorch build has no kernels for the GPU (the cu130 wheels do not support the V100).
"$PY" - <<'PREFLIGHT_PY' || exit 2
import sys, torch
if torch.cuda.is_available():
    try:
        torch.ones(4, device="cuda").sum().item()
        gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[vla_pipeline] torch {torch.__version__}  gpu={torch.cuda.get_device_name(0)} ({gb:.1f} GB)")
    except Exception as exc:
        sys.stderr.write(f"[vla_pipeline] GPU {torch.cuda.get_device_name(0)} failed CUDA kernel check ({type(exc).__name__}). Avoid V100!\n")
        raise SystemExit(1)
else:
    print(f"[vla_pipeline] torch {torch.__version__}  device=cpu")
PREFLIGHT_PY

if [[ "$MODE" == "tutorials" ]]; then
    "$PY" vla/tutorials/01_urdf_anatomy_and_reach.py --out "$RUN_DIR/tutorial01" --test
    "$PY" vla/tutorials/02_control_ik_splines_and_checks.py --out "$RUN_DIR/tutorial02" --test
    "$PY" vla/tutorials/03_scripted_collection_and_gates.py --num-demos "$NUM_DEMOS" --out "$RUN_DIR/tutorial03" --test
    "$PY" vla/tutorials/04_groot_dataset_and_tail_padding.py --demos "$RUN_DIR/tutorial03/demos.hdf5" --out "$RUN_DIR/tutorial04" --test
    "$PY" vla/tutorials/05_train_vla_flow_matching_vs_act.py --demos "$RUN_DIR/tutorial03/demos.hdf5" --epochs "$EPOCHS" --device auto --out "$RUN_DIR/tutorial05" --test
    "$PY" vla/tutorials/06_closed_loop_vla_eval_and_bridge.py --ckpt "$RUN_DIR/tutorial05/vla_flow_matching.pt" --demos "$RUN_DIR/tutorial03/demos.hdf5" --device auto --out "$RUN_DIR/tutorial06" --test
    if [[ -x "$PG_PY" ]]; then
        "$PG_PY" vla/tools/export_rerun.py "$RUN_DIR" || true
    fi
    echo "[vla_pipeline] tutorials done in $RUN_DIR. View on macOS:"
    echo "  sbatch --partition=\"\$IMV_CPU_PARTITION\" --constraint=\"\" --export=ALL,MODE=rerun,RUN_DIR=$RUN_DIR slurms/vla_eval_view.sh"
elif [[ "$MODE" == "urdf2vla" ]]; then
    WRAP=("$PY" vla/tools/singularity_urdf2vla.py)
    if [[ ! -f "$PROJECT/project.yaml" ]]; then
        "${WRAP[@]}" init "$PROJECT" --from "$EXAMPLE"
    fi
    for step in inspect_robot configure_robot configure_task configure_camera import_robot launch_sim configure_vla_interface setup_teleoperation; do
        echo "[vla_pipeline] === urdf2vla $step ==="
        "${WRAP[@]}" "$step" --project "$PROJECT"
    done
    "${WRAP[@]}" collect_dataset --project "$PROJECT" --device scripted --num-demos "$NUM_DEMOS" --dataset demos
    "${WRAP[@]}" convert_dataset --project "$PROJECT" --dataset demos --force
    echo "[vla_pipeline] urdf2vla Phases 1-3a complete in $PROJECT."
    echo "  Next (GR00T N1.7 fine-tune on >=44 GB GPU):"
    echo "  sbatch --export=ALL,ENGINE=gr00t,PROJECT=$PROJECT,DATASET=demos slurms/vla_train_groot.sh"
else
    echo "[vla_pipeline] Unknown MODE='$MODE'. Use tutorials or urdf2vla." >&2
    exit 2
fi
