#!/bin/bash
#SBATCH --time=0-01:30:00
#SBATCH --nodes=1
# imv-gpu: default  # compute capability 8.0 or higher (A100, L40S, H100, H200)
#SBATCH --job-name=cosmos3_infer
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Cosmos 3 (third_party/_digests/cosmos-framework.md), steps a and c: the environment check on a GPU node,
# then inference with Cosmos3-Edge (the smallest base model, public, 9.18 GB) on one robot clip.
#   1. integrations/cosmos3/env_check.py: the checks of docs/setup.md:271-305 and the attention packages,
#   2. one run of cosmos_framework.scripts.inference for each mode in MODES, on the Bridge sample of the
#      upstream examples (inputs/omni/action_*_robot.json): 17 frames, 640 x 480, 16 actions of 10 numbers,
#   3. integrations/cosmos3/infer_report.py: time for each sample, peak GPU memory, action error, video error,
#      one picture for each mode.
# Submit from the repository root:
#
#   tools/submit.sh slurms/cosmos3_infer.sh
#   tools/submit.sh --export=ALL,MODES="forward_dynamics" slurms/cosmos3_infer.sh        # one mode
#   tools/submit.sh --export=ALL,CHECKPOINT=Cosmos3-Nano \
#       --constraint="${IMV_GPU_CONSTRAINT_80GB:?set it in your site file}" slurms/cosmos3_infer.sh
#
# The last example selects the GPU class 80gb of your site file: run "source tools/env.sh" in your shell first.
# When the variable is empty, the shell stops the command. An empty --constraint would allow a V100.
# Never V100: torch 2.10.0+cu130 has no kernels for it, and the attention code needs compute capability 75
# (third_party/cosmos-framework/cosmos_framework/model/attention/backends.py:133-135). Keep the GPU class default.
# This script does not use pixi. It uses the environment of integrations/cosmos3/install_env.sh.
#
# Install one time (login node or any node with internet):
#   bash integrations/cosmos3/install_env.sh
#   source integrations/cosmos3/env.sh
#   $COSMOS_PY integrations/cosmos3/fetch_assets.py edge wan_vae       # 9.18 GB + 2.82 GB, no token
#   bash integrations/cosmos3/fetch_inputs.sh                          # 3 small files of the upstream examples
#
# Variables:
#   COSMOS_ROOT  Default $IMV_DATA/cosmos
#   CHECKPOINT   Default Cosmos3-Edge. A registered name or a local directory.
#   MODES        Default "forward_dynamics inverse_dynamics policy reasoner"
#   EXTRA_ARGS   more arguments for cosmos_framework.scripts.inference. Default empty.
#   WARMUP       generations before the timed ones (the first one compiles the model). Default 1
#   ITERATIONS   timed generations for each sample. Default 2
#   RUN_TIMEOUT  seconds for one mode. Default 1500. `timeout` stops a stalled run, so the job ends itself.
# Outputs: $COSMOS_ROOT/outputs/infer_<job>/{env_check.json,<mode>/,gpu_<mode>.csv,report.json,report.md,*.png}
#          integrations/cosmos3/results/infer_<job>.json (copy of report.json) when the report step passes
#
# --no-guardrails: the guardrail model nvidia/Cosmos-Guardrail1 is gated. Without a token and accepted terms
# the download fails. Every other file here is public.
# HF_HUB_OFFLINE=1: the job uses the files that fetch_assets.py put into $HF_HOME and downloads nothing.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
CHECKPOINT=${CHECKPOINT:-Cosmos3-Edge}
MODES=${MODES:-"forward_dynamics inverse_dynamics policy reasoner"}
EXTRA_ARGS=${EXTRA_ARGS:-}
WARMUP=${WARMUP:-1}
ITERATIONS=${ITERATIONS:-2}
RUN_TIMEOUT=${RUN_TIMEOUT:-1500}
JOB=${SLURM_JOB_ID:-local}
# shellcheck source=integrations/cosmos3/env.sh
source "$REPO/integrations/cosmos3/env.sh"
OUT=$COSMOS_ROOT/outputs/infer_$JOB
ASSETS=$COSMOS_ROOT/inputs/assets
mkdir -p "$OUT/inputs"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export UV_OFFLINE=${UV_OFFLINE:-1}     # the framework calls `uv run ... hf download` for each checkpoint; uv must not use the network
export TORCHINDUCTOR_CACHE_DIR=$COSMOS_ROOT/cache/torchinductor_$JOB
export TRITON_CACHE_DIR=$COSMOS_ROOT/cache/triton_$JOB

declare -A INPUT_OF=(
    [forward_dynamics]=action_forward_dynamics_robot
    [inverse_dynamics]=action_inverse_dynamics_robot
    [policy]=action_policy_robot
)

echo "[cosmos3_infer] host $(hostname), job $JOB, checkpoint $CHECKPOINT, modes: $MODES"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "[cosmos3_infer] cosmos-framework commit $(git -C "$COSMOS_REPO" rev-parse HEAD), $(ldd --version | head -1)"
cd "$OUT" || exit 1

# Step 1: environment check.
"$COSMOS_PY" "$REPO/integrations/cosmos3/env_check.py" --video "$ASSETS/bridge_20260501_0.mp4" --json "$OUT/env_check.json"
echo "[cosmos3_infer] env_check exit code $?"

# Step 2: one inference run for each mode.
for MODE in $MODES; do
    if [[ "$MODE" == "reasoner" ]]; then
        "$COSMOS_PY" -I "$REPO/integrations/cosmos3/infer_inputs.py" --upstream "$COSMOS_REPO/inputs/reasoner" \
            --assets "$ASSETS" --out "$OUT/inputs" reasoner_image || continue
        INPUT=$OUT/inputs/reasoner_image.json
    else
        "$COSMOS_PY" -I "$REPO/integrations/cosmos3/infer_inputs.py" --upstream "$COSMOS_REPO/inputs/omni" \
            --assets "$ASSETS" --out "$OUT/inputs" "${INPUT_OF[$MODE]}" || continue
        INPUT=$OUT/inputs/${INPUT_OF[$MODE]}.json
    fi
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > "$OUT/gpu_$MODE.csv" &
    SAMPLER=$!
    START=$(date +%s)
    # shellcheck disable=SC2086
    timeout --kill-after=30 "$RUN_TIMEOUT" "$COSMOS_PY" -m cosmos_framework.scripts.inference \
        --parallelism-preset=latency -i "$INPUT" -o "$OUT/$MODE" --checkpoint-path "$CHECKPOINT" --seed=0 \
        --no-guardrails --benchmark --warmup "$WARMUP" --num-iterations "$ITERATIONS" $EXTRA_ARGS \
        > "$OUT/$MODE.log" 2>&1
    CODE=$?
    kill "$SAMPLER" 2>/dev/null
    echo "[cosmos3_infer] $MODE: exit code $CODE, $(( $(date +%s) - START )) s wall, peak $(sort -n "$OUT/gpu_$MODE.csv" | tail -1) MiB"
    echo "$CODE $(( $(date +%s) - START ))" > "$OUT/$MODE.exit"
    [[ $CODE -ne 0 ]] && tail -25 "$OUT/$MODE.log"
done

# Step 3: report.
"$COSMOS_PY" "$REPO/integrations/cosmos3/infer_report.py" --run "$OUT" --assets "$ASSETS" --job "$JOB" \
    --copy "$REPO/integrations/cosmos3/results/infer_$JOB.json"
REPORT=$?
echo "[cosmos3_infer] report exit code $REPORT"
rm -rf "${TORCHINDUCTOR_CACHE_DIR:?}" "${TRITON_CACHE_DIR:?}"
echo "[cosmos3_infer] submodule: $(git -C "$COSMOS_REPO" status --porcelain --ignored | wc -l) changed, new or ignored files (must be 0)"
echo "[cosmos3_infer] done: $OUT"
exit $REPORT
