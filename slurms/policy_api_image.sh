#!/bin/bash
#SBATCH --time=0-03:00:00
#SBATCH --nodes=1
#SBATCH --job-name=policy_api_image
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Policy API project: pull the vLLM release image and install the overlay of the project. CPU only, needs internet.
# Guide: integrations/policy_api/README.md. Submit from the repository root:
#
#   sbatch slurms/policy_api_image.sh
#
# Variables:
#   VLLM_TAG         tag of docker://vllm/vllm-openai. Default v0.35.0-x86_64.
#   VLLM_IMAGE       the image file. Default $IMV_DATA/containers/vllm-openai-$VLLM_TAG.sif.
#   POLICY_API_ROOT  data folder. Default $IMV_DATA/policy_api. The overlay goes to $POLICY_API_ROOT/overlay.
#   LOCK             1: solve env/overlay.in again against the image (needs internet). Default 0: use the lock.
#
# Steps: 1 singularity pull (skipped if the image exists), 2 list the packages of the image into
# integrations/policy_api/env/image_freeze.txt, 3 install_overlay.sh: the packages that the image lacks
# (Ray Serve, PEFT, PyAV, TensorBoard, nbclient, pytest) from integrations/policy_api/env/overlay.lock.txt. The
# new overlay replaces the old one only after its imports pass. LOCK=1 solves env/overlay.in again first.

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd "$REPO" || exit 1
VLLM_TAG=${VLLM_TAG:-v0.35.0-x86_64}
VLLM_IMAGE=${VLLM_IMAGE:-$IMV_DATA/containers/vllm-openai-$VLLM_TAG.sif}
export SINGULARITY_CACHEDIR=${SINGULARITY_CACHEDIR:-$IMV_DATA/containers/cache}
export SINGULARITY_TMPDIR=${SINGULARITY_TMPDIR:-$IMV_DATA/containers/tmp}
mkdir -p "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR" "$(dirname "$VLLM_IMAGE")" || exit 1

echo "[policy_api_image] job ${SLURM_JOB_ID:-manual} image $VLLM_IMAGE"
if [[ ! -f $VLLM_IMAGE ]]; then
  t0=$SECONDS
  singularity pull "$VLLM_IMAGE" "docker://vllm/vllm-openai:$VLLM_TAG" || exit 1
  echo "[policy_api_image] pulled in $(( SECONDS - t0 )) s"
fi
ls -l "$VLLM_IMAGE"
LOCK_ARG=(); [[ ${LOCK:-0} == 1 ]] && LOCK_ARG=(--lock)
VLLM_IMAGE=$VLLM_IMAGE bash integrations/policy_api/install_overlay.sh "${LOCK_ARG[@]}" || exit 1
echo "[policy_api_image] done"
