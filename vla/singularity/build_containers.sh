#!/usr/bin/env bash
# Build Singularity (.sif) containers for urdf2vla (Isaac Lab Arena 3.0 + GR00T N1.7)
# on DESY Maxwell (replaces third_party/urdf2vla/docker/build.sh).
#
# Usage (from repository root, on a node with internet access & >= 120 GB scratch):
#   bash vla/singularity/build_containers.sh groot     # ~26 GB, GR00T N1.7 conversion/training/serving
#   bash vla/singularity/build_containers.sh arena     # ~38 GB, Isaac Sim 6.2 + Isaac Lab Arena 3.0
#   bash vla/singularity/build_containers.sh all
#
# Or submit via Slurm:
#   sbatch --export=ALL,TARGET=all slurms/vla_build_sif.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIF_DIR="${SIF_DIR:-/data/dust/user/oezkanay/containers}"
TARGET="${1:-all}"

export SINGULARITY_CACHEDIR="${SINGULARITY_CACHEDIR:-/data/dust/user/oezkanay/scache}"
export SINGULARITY_TMPDIR="${SINGULARITY_TMPDIR:-/data/dust/user/oezkanay/stmp}"
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-$SINGULARITY_CACHEDIR}"
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-$SINGULARITY_TMPDIR}"
mkdir -p "$SIF_DIR" "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR"

command -v singularity >/dev/null 2>&1 || {
    echo "[vla/build_sif] singularity not found on PATH." >&2
    exit 2
}
echo "[vla/build_sif] $(singularity --version)  SIF_DIR=$SIF_DIR  TMP=$SINGULARITY_TMPDIR"

build_one() {
    local name=$1 def_file=$2
    local out_sif="$SIF_DIR/${name}.sif"
    echo "[vla/build_sif] building $out_sif from $def_file ..."
    singularity build --fakeroot --force "$out_sif" "$def_file"
    ls -lh "$out_sif"
}

case "$TARGET" in
    arena|sim)
        build_one urdf2vla_arena "$SCRIPT_DIR/urdf2vla_arena.def"
        ;;
    groot|gr00t)
        build_one urdf2vla_gr00t "$SCRIPT_DIR/urdf2vla_gr00t.def"
        ;;
    all)
        build_one urdf2vla_gr00t "$SCRIPT_DIR/urdf2vla_gr00t.def"
        build_one urdf2vla_arena "$SCRIPT_DIR/urdf2vla_arena.def"
        ;;
    *)
        echo "[vla/build_sif] Unknown target '$TARGET'. Use arena, groot, or all." >&2
        exit 2
        ;;
esac
echo "[vla/build_sif] done."
