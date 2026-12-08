#!/bin/bash
#SBATCH --time=0-06:00:00
#SBATCH --nodes=1
#SBATCH --job-name=compvla_convert
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# CompVLA: convert the raw demonstrations into LeRobot v3.0 data sets with the official code. CPU only.
# Guide: integrations/compvla/README.md. Digest: third_party/_digests/compvla.md.
# Submit from the repository root:
#
#   tools/submit.sh slurms/compvla_convert.sh
#   tools/submit.sh --export=ALL,TASKS=Dispense,SPLITS=heldout slurms/compvla_convert.sh
#
# Variables: TASKS, SPLITS, TRAIN_EPISODES, PARALLEL, FORCE, COMPVLA_HOME. See integrations/compvla/convert.sh.
# Steps: 1 convert, 2 write integrations/compvla/results/datasets.json.
#
# Install one time on a node with internet:
#   bash integrations/compvla/install_env.sh
#   Unzip the four files of the release into $IMV_DATA/compvla/raw_data/ (link: third_party/CompVLA/README.md:55).

set -uo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel) || exit 1
source "$REPO/tools/env.sh"
export COMPVLA_HOME=${COMPVLA_HOME:-$IMV_DATA/compvla}
cd "$REPO" || exit 1
echo "[compvla_convert] host $(hostname), job ${SLURM_JOB_ID:-local}, $(nproc) CPUs"
bash integrations/compvla/convert.sh
RC=$?
"$COMPVLA_HOME/venv/bin/python" integrations/compvla/dataset_report.py
REPORT_RC=$?
echo "[compvla_convert] convert exit code $RC, report exit code $REPORT_RC"
[[ $RC == 0 && $REPORT_RC == 0 ]]
