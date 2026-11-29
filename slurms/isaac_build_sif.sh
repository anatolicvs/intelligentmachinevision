#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
#SBATCH --partition=maxcpu
#SBATCH --job-name=isaac_build_sif
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# Build the Singularity (.sif) containers for TurtleBot3 Lime x Isaac Sim 6.2
# (replaces Docker on DESY Maxwell). Submit from the repository root.
#
# NOTE: Building pulls Ubuntu/ROS/Isaac Sim wheels from Docker Hub and
# pypi.nvidia.com. If compute nodes on your partition have no internet access,
# run the exact same command interactively on a login/gateway node with internet:
#   bash isaac-sim/singularity/build_containers.sh all
#
#   sbatch slurms/isaac_build_sif.sh
#   sbatch --export=ALL,TARGET=ros slurms/isaac_build_sif.sh
#   sbatch --export=ALL,TARGET=isaac slurms/isaac_build_sif.sh
#
# Variables:
#   TARGET   ros, isaac, or all (default: all)
#   SIF_DIR  output directory (default: /data/dust/user/oezkanay/containers)

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")/..}" || exit 1
[[ -f isaac-sim/singularity/build_containers.sh ]] || {
    echo "[isaac_build_sif] $PWD is not the repository root. Submit from the root." >&2
    exit 2
}

TARGET=${TARGET:-all}
export SIF_DIR=${SIF_DIR:-/data/dust/user/oezkanay/containers}
export SINGULARITY_CACHEDIR=${SINGULARITY_CACHEDIR:-/data/dust/user/oezkanay/scache}
export SINGULARITY_TMPDIR=${SINGULARITY_TMPDIR:-/data/dust/user/oezkanay/stmp}
export APPTAINER_CACHEDIR="$SINGULARITY_CACHEDIR"
export APPTAINER_TMPDIR="$SINGULARITY_TMPDIR"

echo "[isaac_build_sif] target=$TARGET node=$(hostname -f) out=$SIF_DIR"
bash isaac-sim/singularity/build_containers.sh "$TARGET"
