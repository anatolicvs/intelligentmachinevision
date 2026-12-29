#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
#SBATCH --job-name=isaac_build_sif
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Build the Singularity images of the Lime lab with isaac-sim/singularity/build_containers.sh.
# Submit from the repository root.
#
# The build downloads all packages. If your compute nodes have no internet access, run it on a node that has:
#   bash isaac-sim/singularity/build_containers.sh all
#
# "singularity build --fakeroot" needs a subordinate user id range for your account (/etc/subuid).
#
#   sbatch slurms/isaac_build_sif.sh
#   sbatch --export=ALL,TARGET=ros slurms/isaac_build_sif.sh
#   sbatch --export=ALL,TARGET=isaac slurms/isaac_build_sif.sh
#
# Variables:
#   TARGET   ros, isaac, or all (default: all)
#   SIF_DIR  output directory (default: $HOME/containers)

set -euo pipefail

REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
cd "$REPO"
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
[[ -f isaac-sim/singularity/build_containers.sh ]] || {
    echo "[isaac_build_sif] $PWD has no isaac-sim/singularity/build_containers.sh. Submit from this repository." >&2
    exit 2
}

TARGET=${TARGET:-all}
export SIF_DIR=${SIF_DIR:-$HOME/containers}
export SINGULARITY_CACHEDIR=${SINGULARITY_CACHEDIR:-$HOME/scache}
export SINGULARITY_TMPDIR=${SINGULARITY_TMPDIR:-$HOME/stmp}
export APPTAINER_CACHEDIR="$SINGULARITY_CACHEDIR"
export APPTAINER_TMPDIR="$SINGULARITY_TMPDIR"

echo "[isaac_build_sif] target=$TARGET node=$(hostname -f) out=$SIF_DIR"
bash isaac-sim/singularity/build_containers.sh "$TARGET"
