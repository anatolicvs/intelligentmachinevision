#!/bin/bash
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --job-name=gpu_serving_k8s
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# GPU: compute capability 8.0 or higher (A100, L40S, H100, H200)
#
# Every measurement of integrations/gpu_serving_k8s/README.md on all GPUs of one node. Submit from the repository root:
#
#   sbatch slurms/gpu_serving_k8s.sh                       # everything, about 1 hour with 4 GPUs
#   sbatch slurms/gpu_serving_k8s.sh serve scale update    # chosen experiments on Kubernetes
#   sbatch slurms/gpu_serving_k8s.sh engines profile       # one server without Kubernetes
#
# RESULTS is the folder of the result files. Default: the runs folder. For the files in git:
#   RESULTS=$PWD/integrations/gpu_serving_k8s/results sbatch slurms/gpu_serving_k8s.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
export RUN=${RUN:-job_${SLURM_JOB_ID:-local}} IMAGE_STORE=${IMAGE_STORE:-/dev/shm/gpu_serving_images_${SLURM_JOB_ID:-local}}
trap '[[ ! -d $IMAGE_STORE ]] || { chmod -R u+w "$IMAGE_STORE"; rm -rf "$IMAGE_STORE"; }' EXIT
here=integrations/gpu_serving_k8s
(($#)) || set -- engines profile serve passes gather scale update fault

while (($#)); do
  case $1 in
    engines) bash $here/engines.sh; shift ;;
    profile) bash $here/profile.sh pytorch; bash $here/profile.sh tensorrt; shift ;;
    serve) shift; bash $here/serve.sh "$@"; break ;;          # one cluster for all experiments that follow
    *) echo "use: engines, profile, or serve EXPERIMENT ..." >&2; exit 2 ;;
  esac
done
