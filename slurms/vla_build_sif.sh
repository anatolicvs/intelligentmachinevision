#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
#SBATCH --partition=maxcpu
#SBATCH --job-name=vla_build_sif
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/data/dust/user/oezkanay/logs/%x_%j.out
#SBATCH --error=/data/dust/user/oezkanay/logs/%x_%j.err
#
# Build the Singularity (.sif) containers for urdf2vla (Isaac Lab Arena 3.0 /
# Isaac Sim 6.2 + NVIDIA Isaac GR00T N1.7) on DESY Maxwell (replaces Docker).
# Submit from the repository root.
#
# NOTE: Building pulls NGC base images and GitHub/PyPI packages (~64 GB total).
# If compute nodes have no outbound internet, run the same script on a gateway/
# login node with internet and >= 120 GB scratch:
#   bash vla/singularity/build_containers.sh all
#
# Examples:
#   sbatch slurms/vla_build_sif.sh
#   sbatch --export=ALL,TARGET=groot slurms/vla_build_sif.sh
#   sbatch --export=ALL,TARGET=arena slurms/vla_build_sif.sh
#
# Variables:
#   TARGET   arena, groot, or all (default: all)
#   SIF_DIR  output directory (default: /data/dust/user/oezkanay/containers)

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")/..}" || exit 1
[[ -f vla/singularity/build_containers.sh ]] || {
    echo "[vla_build_sif] $PWD is not the repository root. Submit from the root." >&2
    exit 2
}

TARGET=${TARGET:-all}
export SIF_DIR=${SIF_DIR:-/data/dust/user/oezkanay/containers}
export SINGULARITY_CACHEDIR=${SINGULARITY_CACHEDIR:-/data/dust/user/oezkanay/scache}
export SINGULARITY_TMPDIR=${SINGULARITY_TMPDIR:-/data/dust/user/oezkanay/stmp}
export APPTAINER_CACHEDIR="$SINGULARITY_CACHEDIR"
export APPTAINER_TMPDIR="$SINGULARITY_TMPDIR"

echo "[vla_build_sif] target=$TARGET node=$(hostname -f) out=$SIF_DIR"
bash vla/singularity/build_containers.sh "$TARGET"
