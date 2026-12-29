#!/usr/bin/env bash
# Build the image of Containerfile once and write it in two formats, without root:
#
#   bash integrations/pipeline_k8s/build_image.sh
#
#   $PIPELINE_K8S_HOME/r2s-bench.tar   for containerd: `ctr images import`
#   $PIPELINE_K8S_HOME/r2s-bench.sif       for Apptainer or Singularity, made from the same archive
#
# It needs Podman and Apptainer (or Singularity). An account without a range of sub user IDs can own files of one
# user only. So the build ignores other owners and squashes all layers into one: every file belongs to root.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
# shellcheck source=/dev/null
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
home=${PIPELINE_K8S_HOME:-$IMV_DATA/k8s_demo}
tag=localhost/r2s-bench:1
sif_tool=$(command -v apptainer || command -v singularity)
work=$(mktemp -d "/dev/shm/r2s_image.XXXXXX")
mkdir -p "$home" "$work/tmp"
# The state folder and cgroupfs: Podman then needs no login session, for example inside a Slurm job.
export XDG_RUNTIME_DIR=$work/state; mkdir -p -m 700 "$XDG_RUNTIME_DIR"
pod() { TMPDIR=$work/tmp podman --cgroup-manager cgroupfs --root "$work/store" --runroot "$work/run" --storage-driver overlay \
  --storage-opt overlay.ignore_chown_errors=true "$@"; }
cleanup() { pod unshare rm -rf "$work/store" 2>/dev/null || true; chmod -R u+w "$work" 2>/dev/null || true; rm -rf "$work"; }
trap cleanup EXIT

pod build --quiet --squash-all --network host -f "$here/Containerfile" -t "$tag" "$repo"
# The container that holds the network of a pod. Upstream it runs as user 65535; here only root exists.
printf 'FROM registry.k8s.io/pause:3.10.1\nUSER 0:0\n' | pod build --quiet --squash-all -t localhost/pause:root -
rm -f "$home/r2s-bench.tar" "$home/pause.tar"
pod save --quiet --format docker-archive -o "$home/pause.tar" localhost/pause:root
pod save --quiet --format docker-archive -o "$home/r2s-bench.tar" "$tag"
APPTAINER_TMPDIR=$work/tmp SINGULARITY_TMPDIR=$work/tmp "$sif_tool" build --force "$home/r2s-bench.sif" \
  "docker-archive:$home/r2s-bench.tar"
sha256sum "$home/r2s-bench.tar" "$home/r2s-bench.sif" | tee "$home/image.sha256"
