#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --job-name=training_agent
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#
# The searches of agents/training_agent/README.md on all GPUs of one node. Submit from the repository root:
#
#   sbatch slurms/training_agent.sh                            # experiment 1, then random, tpe and agent, 8 searches each
#   sbatch slurms/training_agent.sh agent --repeats 1          # one search of the agent
#   sbatch slurms/training_agent.sh exchange.py                # only this experiment
#
# RUN=NAME goes on with an earlier run: trainings that have a result do not run again.
# The language model needs a GPU with 80 GB or more. It shares GPU 0 with the trainings.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
export TRAINING_AGENT_HOME=${TRAINING_AGENT_HOME:-$IMV_DATA/training_agent} TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
export PATH=$TRAINING_AGENT_HOME/venv/bin:$PATH PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 VLLM_NO_USAGE_STATS=1
luck=$(($# == 0))
(($#)) || set -- random tpe agent --repeats 8
out=$TRAINING_AGENT_HOME/runs/${RUN:-job_${SLURM_JOB_ID:-local}}
mkdir -p "$out"
nvidia-smi --query-gpu=index,name,driver_version --format=csv > "$out/gpus.csv"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv -l 5 > "$out/gpu_use.csv" &
trap 'kill $(jobs -p) 2>/dev/null; echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true' EXIT

if [[ " $* " == *" agent"* ]]; then
  CUDA_VISIBLE_DEVICES=0 vllm serve "$TRAINING_AGENT_HOME/models/Qwen3.8-27B" --served-model-name agent --host 127.0.0.1 --port 8000 \
    --max-model-len 65536 --max-num-seqs 32 --gpu-memory-utilization 0.6 --reasoning-parser qwen3 > "$out/llm.log" 2>&1 &
  llm=$!
  until curl -fs -o /dev/null http://127.0.0.1:8000/health; do kill -0 $llm || { tail -n 30 "$out/llm.log" >&2; exit 1; }; sleep 3; done
  echo "language model ready after $SECONDS s"
fi

# With MPS, the trainings of one GPU compute at the same time. Without it, they take turns.
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_${SLURM_JOB_ID:-local} CUDA_MPS_LOG_DIRECTORY=$out/mps
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d
gpus=$(nvidia-smi -L | wc -l)
if [[ $1 == *.py ]]; then
  python "agents/training_agent/$1" --out "$out" --gpus "$gpus" --on-each "${ON_EACH:-6}"
  exit
fi
((luck == 0)) || python agents/training_agent/luck.py --out "$out" --gpus "$gpus" --on-each 4
python agents/training_agent/search.py "$@" --out "$out" --gpus "$gpus" --on-each "${ON_EACH:-6}"
echo "searches done after $SECONDS s"
