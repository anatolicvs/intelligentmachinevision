#!/usr/bin/env bash
# Build the Singularity images from the two .def files of this folder into $SIF_DIR (default ~/containers).
#
# Usage (from the repository root, on a node with internet access):
#   bash isaac-sim/singularity/build_containers.sh ros     # ros2_jazzy_lime.sif
#   bash isaac-sim/singularity/build_containers.sh isaac   # isaac_sim_62.sif
#   bash isaac-sim/singularity/build_containers.sh all
#
# As a Slurm job:
#   sbatch --export=ALL,TARGET=all slurms/isaac_build_sif.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIF_DIR="${SIF_DIR:-$HOME/containers}"
TARGET="${1:-all}"

export SINGULARITY_CACHEDIR="${SINGULARITY_CACHEDIR:-$HOME/scache}"
export SINGULARITY_TMPDIR="${SINGULARITY_TMPDIR:-$HOME/stmp}"
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-$SINGULARITY_CACHEDIR}"
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-$SINGULARITY_TMPDIR}"
mkdir -p "$SIF_DIR" "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR"

command -v singularity >/dev/null 2>&1 || {
    echo "[build_sif] singularity not found on PATH." >&2
    exit 2
}
echo "[build_sif] $(singularity --version)  SIF_DIR=$SIF_DIR  TMP=$SINGULARITY_TMPDIR"

build_one() {
    local name=$1 def_file=$2
    local out_sif="$SIF_DIR/${name}.sif"
    echo "[build_sif] building $out_sif from $def_file ..."
    singularity build --fakeroot --force "$out_sif" "$def_file"
    ls -lh "$out_sif"
}

case "$TARGET" in
    ros)
        build_one ros2_jazzy_lime "$SCRIPT_DIR/ros2_jazzy_lime.def"
        ;;
    isaac)
        build_one isaac_sim_62 "$SCRIPT_DIR/isaac_sim_62.def"
        ;;
    all)
        build_one ros2_jazzy_lime "$SCRIPT_DIR/ros2_jazzy_lime.def"
        build_one isaac_sim_62 "$SCRIPT_DIR/isaac_sim_62.def"
        ;;
    *)
        echo "[build_sif] Unknown target '$TARGET'. Use ros, isaac, or all." >&2
        exit 2
        ;;
esac
echo "[build_sif] done."
