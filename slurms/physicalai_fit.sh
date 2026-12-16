#!/bin/bash
#SBATCH --time=0-10:00:00
#SBATCH --nodes=1
# imv-gpu: default  # compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=physicalai_fit
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Train an imitation-learning policy with physical-ai-studio (LeRobot 0.7,
# Lightning) for several seeds, run the benchmark for each seed and export the
# policy of the first seed. Each seed is one process; the processes share the
# GPUs of the node round robin. Submit from the repository root.
#
#   tools/submit.sh slurms/physicalai_fit.sh
#   tools/submit.sh --export=ALL,SEEDS=0,MAX_STEPS=300,BENCH_EPISODES=3 slurms/physicalai_fit.sh
#   tools/submit.sh --export=ALL,CONFIG=configs/physicalai/smolvla/pusht/default.yaml slurms/physicalai_fit.sh
#
# Variables:
#   CONFIG          training config, relative to third_party/physical-ai-studio/library.
#                   Default configs/physicalai/act/pusht/default.yaml (ACT on lerobot/pusht).
#   SEEDS           seeds, one training run each. Default 0 to 15: four runs on each GPU of a 4-GPU node.
#   POLICY          policy class for benchmark and export. Default physicalai.policies.ACT.
#   BENCH_CONFIG    benchmark config. Default configs/benchmark/pusht.yaml. "none" skips it.
#   BENCH_EPISODES  benchmark episodes. Default 50 (the Diffusion Policy protocol).
#   MAX_STEPS       optimizer steps. Default: the value in CONFIG (70000 for ACT).
#   EXPORT_BACKEND  onnx, openvino or torch. Default onnx. "none" skips the export.
#   CKPT_EVERY      optimizer steps between checkpoints. Default 2000. Lightning
#                   saves only at the end of an epoch (about 800 steps for
#                   lerobot/pusht), so a run shorter than one epoch writes none.
#   VIDEO_BACKEND   LeRobot video decoder. Default pyav: it has its own FFmpeg.
#                   torchcodec needs the shared libraries of a system FFmpeg.
#   OUT_ROOT        parent of the run directories. Default $HOME/physicalai_runs
#   EXTRA_ARGS      more `physicalai fit` options, added last
#
# Install one time on a login node (needs internet), from the repository root:
#   source tools/env.sh                    # pixi from your site file
#   cd third_party/physical-ai-studio/library
#   pixi exec uv sync --extra cu132 --extra loggers --frozen --managed-python --python 3.12
# Fill the caches one time on a login node (dataset and ResNet-18 weights):
#   .venv/bin/python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; LeRobotDataset('lerobot/pusht')"
#   .venv/bin/python -c "import torchvision; torchvision.models.resnet18(weights='IMAGENET1K_V1')"
#
# Output: $OUT_ROOT/<job name>_<job id>/seed<N>/ with lightning_logs/ (checkpoints,
# TensorBoard) and benchmark/ (JSON, CSV, videos of failures); export/ for the
# first seed; gpu.csv (nvidia-smi every 60 s).

set +u

REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
source "$REPO/tools/env.sh"
LIB=$PWD/third_party/physical-ai-studio/library
[[ -x $LIB/.venv/bin/physicalai ]] || {
    echo "[physicalai] $LIB/.venv is missing. Run the install block in this file." >&2
    exit 2; }

CONFIG=${CONFIG:-configs/physicalai/act/pusht/default.yaml}
SEEDS=${SEEDS:-$(seq -s " " 0 15)}
POLICY=${POLICY:-physicalai.policies.ACT}
BENCH_CONFIG=${BENCH_CONFIG:-configs/benchmark/pusht.yaml}
BENCH_EPISODES=${BENCH_EPISODES:-50}
MAX_STEPS=${MAX_STEPS:-}
EXPORT_BACKEND=${EXPORT_BACKEND:-onnx}
EXTRA_ARGS=${EXTRA_ARGS:-}
VIDEO_BACKEND=${VIDEO_BACKEND:-pyav}
CKPT_EVERY=${CKPT_EVERY:-2000}
OUT_ROOT=${OUT_ROOT:-$HOME/physicalai_runs}
RUN_ROOT=$OUT_ROOT/${SLURM_JOB_NAME:-physicalai_fit}_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}
read -r -a EXTRA <<< "$EXTRA_ARGS"
STEPS=()
[[ -n $MAX_STEPS ]] && STEPS=(--trainer.max_steps "$MAX_STEPS")

set -u

[[ -f $LIB/$CONFIG ]] || { echo "[physicalai] no config $LIB/$CONFIG" >&2; exit 2; }
mkdir -p "$RUN_ROOT"

# A compute node has no display. LeRobot asks the Hugging Face Hub for the
# dataset version at start, also when the dataset is in the local cache:
# HF_HUB_OFFLINE=1 stopped Slurm 25766012 ("Cannot reach ... offline mode").
# Thus the Hub stays reachable; set HF_HUB_OFFLINE=1 yourself to forbid it.
export SDL_VIDEODRIVER=${SDL_VIDEODRIVER:-dummy}
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PATH=$LIB/.venv/bin:$PATH

python - <<'PREFLIGHT_PY' || exit 2
import sys, torch
try:
    torch.ones(4, device="cuda").sum().item()
except Exception as exc:
    sys.stderr.write(f"[physicalai] this node cannot run torch {torch.__version__}: {type(exc).__name__}\n")
    raise SystemExit(1)
print(f"[physicalai] torch {torch.__version__}  gpu {torch.cuda.get_device_name(0)}")
PREFLIGHT_PY

cd "$LIB" || exit 1
NGPU=$(nvidia-smi -L | wc -l)
python -c "import importlib.metadata as m; print('[physicalai] lerobot', m.version('lerobot'), 'physicalai', m.version('physicalai'), 'physicalai-train', m.version('physicalai-train'))"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv -l 60 > "$RUN_ROOT/gpu.csv" &
SMI=$!

# physicalai fit has no seed option: this launcher seeds Python, NumPy, torch and
# the data-loader workers, then runs the CLI.
seeded() {  # seeded SEED ARGS...
    python -c 'import sys, lightning
lightning.seed_everything(int(sys.argv[1]), workers=True)
from physicalai.cli.main import main
sys.argv = ["physicalai", *sys.argv[2:]]
sys.exit(main())' "$@"
}

one_seed() {  # one_seed SEED GPU FIRST
    local seed=$1 dir=$RUN_ROOT/seed$1 ckpt
    mkdir -p "$dir"
    export CUDA_VISIBLE_DEVICES=$2
    echo "[physicalai] seed $seed on GPU $2: fit config=$CONFIG run=$dir"
    seeded "$seed" fit --config "$CONFIG" \
        --trainer.default_root_dir "$dir" \
        --data.init_args.video_backend "$VIDEO_BACKEND" \
        --trainer.callbacks "[{\"class_path\": \"lightning.pytorch.callbacks.ModelCheckpoint\", \"init_args\": {\"save_last\": true, \"every_n_train_steps\": $CKPT_EVERY}}]" \
        "${STEPS[@]}" "${EXTRA[@]}" > "$dir/fit.log" 2>&1 || { echo "[physicalai] seed $seed: fit failed, see $dir/fit.log" >&2; return 1; }
    ckpt=$(ls -t "$dir"/lightning_logs/version_*/checkpoints/last.ckpt 2>/dev/null | head -1)
    [[ -n $ckpt ]] || ckpt=$(ls -t "$dir"/lightning_logs/version_*/checkpoints/*.ckpt 2>/dev/null | head -1)
    [[ -n $ckpt ]] || { echo "[physicalai] seed $seed: no checkpoint in $dir" >&2; return 1; }
    echo "[physicalai] seed $seed: checkpoint $ckpt"
    if [[ $BENCH_CONFIG != none ]]; then
        physicalai benchmark --config "$BENCH_CONFIG" \
            --policy "$POLICY" --ckpt_path "$ckpt" \
            --benchmark.num_episodes "$BENCH_EPISODES" \
            --benchmark.video_dir "$dir/benchmark/videos" \
            --output_dir "$dir/benchmark" > "$dir/benchmark.log" 2>&1 \
            || echo "[physicalai] seed $seed: benchmark failed, see $dir/benchmark.log" >&2
    fi
    if [[ $3 == 1 && $EXPORT_BACKEND != none ]]; then
        physicalai export --policy "$POLICY" --ckpt_path "$ckpt" \
            --backend "$EXPORT_BACKEND" --output_dir "$dir/export" > "$dir/export.log" 2>&1 \
            || echo "[physicalai] seed $seed: export failed, see $dir/export.log" >&2
    fi
    echo "[physicalai] seed $seed: done"
}

i=0
for seed in $SEEDS; do
    one_seed "$seed" $((i % NGPU)) $((i == 0 ? 1 : 0)) &
    i=$((i + 1))
done
FAIL=0
for job in $(jobs -p); do
    [[ $job == "$SMI" ]] && continue
    wait "$job" || FAIL=1
done
kill "$SMI" 2>/dev/null
echo "[physicalai] done: $RUN_ROOT (failures: $FAIL)"
exit $FAIL
