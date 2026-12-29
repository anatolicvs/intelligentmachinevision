#!/bin/bash
#SBATCH --time=0-00:30:00
#SBATCH --nodes=1
# GPU: LoRA with 8 clips per forward pass; 40 GB is enough for MICRO="2 4"
#SBATCH --job-name=torch_profile
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# torch.profiler on two training loops of this repository (shared/torch_profile.py). Submit from the repository root:
#
#   LABELS=$IMV_DATA/policy_api/runs/RUN/teacher.jsonl sbatch slurms/torch_profile.sh
#
# Four short runs, one on each GPU (they share the GPUs when the node has fewer):
#   lora_mbA, lora_mbB  policy_api LoRA fine-tune with A and B clips per forward pass (MICRO); the update is the same
#   keypoints      drone keypoint network, 300 steps
#   keypoints_off  the same run without the profiler, for the cost of the profiler
#
# Needs the environments of integrations/policy_api/ and integrations/drone_mujoco/perception/, and their data.
# Settings: LABELS (teacher labels, required), MICRO (default "4 8"), OUT (default $IMV_DATA/torch_profile/JOB).
set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO" || exit 1
: "${LABELS:?set LABELS to the teacher.jsonl of a policy_api run}"
read -r MA MB <<< "${MICRO:-4 8}"
OUT=${OUT:-$IMV_DATA/torch_profile/${SLURM_JOB_ID:-manual}}
mkdir -p "$OUT" || exit 1
OUT=$(readlink -f "$OUT"); LABELS=$(readlink -f "$LABELS")
export TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
source integrations/policy_api/job_env.sh
check_runtime || exit 1
P=$IMV_DATA/drone_mujoco/perception
N=$(nvidia-smi -L | wc -l)
nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader | tee "$OUT/gpus.txt"

lora() {  # lora GPU NAME [options]
  local gpu=$1 name=$2; shift 2
  CUDA_VISIBLE_DEVICES=$((gpu % N)) pyrun -m integrations.policy_api.finetune --labels "$LABELS" --epochs 2 \
    --parity 0 --profile --run-name "profile_$name" --out "$OUT/$name" "$@" > "$OUT/$name.log" 2>&1
}
keypoints() {  # keypoints GPU NAME [options]
  local gpu=$1 name=$2; shift 2
  env -u PYTHONPATH PYTHONNOUSERSITE=1 TORCH_HOME="$P/torch_home" MUJOCO_GL=egl OMP_NUM_THREADS=8 \
    CUDA_VISIBLE_DEVICES=$((gpu % N)) "$P/venv/bin/python" -m integrations.drone_mujoco.perception.train_keypoints \
    bench --data "$P/data" --steps 300 "$@" > "$OUT/$name.log" 2>&1
}
names=("lora_mb$MA" "lora_mb$MB" keypoints keypoints_off); pids=()
lora 0 "lora_mb$MA" --micro-batch "$MA" & pids+=($!)
lora 1 "lora_mb$MB" --micro-batch "$MB" & pids+=($!)
keypoints 2 keypoints --profile "$OUT/keypoints/profile" & pids+=($!)
keypoints 3 keypoints_off & pids+=($!)
ok=1
for i in "${!pids[@]}"; do
  wait "${pids[$i]}" || { ok=0; echo "FAILED ${names[$i]}"; tail -n 30 "$OUT/${names[$i]}.log"; }
done
grep -h '^BENCH' "$OUT"/keypoints*.log
for f in "$OUT"/*/profile/summary_rank0.json; do
  echo "== $f"
  python3 shared/torch_profile.py "${f%summary_rank0.json}trace_rank0.json.gz" || ok=0
done
echo "done: $OUT ok=$ok"
(( ok ))
