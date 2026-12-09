#!/bin/bash
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
#SBATCH --job-name=physical_ai_isaacsim_pull
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Pull the official Isaac Sim image from NGC as a Singularity image (stretch item S2 of physical_ai/). It is a pull:
# no build, no fakeroot. Then the job inspects the image and does not start Isaac Sim.
# README: physical_ai/stretch/s2_isaac_sim_image/README.md.
#
# The NGC page of the image says that pulling and using the container accepts the NVIDIA Isaac Sim Additional
# Software and Materials License. So the pull also stops unless YOU give ACCEPT_EULA=Y. Submit from the repository
# root:
#
#   tools/submit.sh --export=ALL,CHECK=1 slurms/physical_ai_isaacsim_pull.sh          # network and disk only
#   tools/submit.sh --export=ALL,ACCEPT_EULA=Y slurms/physical_ai_isaacsim_pull.sh    # pull and inspect 6.2.0
#   tools/submit.sh --export=ALL,ACCEPT_EULA=Y,TAG=6.2.0.1 slurms/physical_ai_isaacsim_pull.sh
#
# Variables:
#   ACCEPT_EULA  Y: you accept the license above. Without it, only CHECK=1 runs.
#   CHECK        1: read the manifest of the tag from nvcr.io (metadata only) and show the free disk space, then stop.
#   TAG          a tag of nvcr.io/nvidia/isaac-sim. Default 6.2.0.
#   DIGEST       the amd64 manifest digest to pull. Default: the digest that results/image_meta.json gives for TAG.
#   OUT          the image file. Default: $IMV_DATA/containers/isaac-sim_$TAG.sif
#   KEEP_CACHE   1: keep the layer cache in $IMV_DATA/containers/cache. Default 0: clean it after a good pull.
# The compressed layers of 6.2.0 hold 10.65 GB (results/image_meta.json). The job needs internet access to nvcr.io.

set -euo pipefail
REPO=$(git -C "${SLURM_SUBMIT_DIR:-$PWD}" rev-parse --show-toplevel)
source "$REPO/tools/env.sh"
HERE=$REPO/physical_ai/stretch/s2_isaac_sim_image
CHECK=${CHECK:-0}
TAG=${TAG:-6.2.0}
KEEP_CACHE=${KEEP_CACHE:-0}
C=$IMV_DATA/containers
OUT=${OUT:-$C/isaac-sim_$TAG.sif}
LICENSE_URL=https://www.nvidia.com/en-us/agreements/enterprise-software/
LICENSE_URL+=isaac-sim-additional-software-and-materials-license/
tag="[isaacsim_pull]"

if [[ "$CHECK" != "1" && "${ACCEPT_EULA:-}" != "Y" ]]; then
    echo "$tag The NGC page says: pulling and using the image accepts the NVIDIA Isaac Sim license:" >&2
    echo "$tag $LICENSE_URL" >&2
    echo "$tag Read it. To accept it, submit again with --export=ALL,ACCEPT_EULA=Y. This script never sets it." >&2
    exit 3
fi

if [[ -z "${DIGEST:-}" ]]; then
    DIGEST=$(pixi run --frozen -e pora python -c 'import json, sys
tags = json.load(open(sys.argv[1]))["tags"]
print(tags.get(sys.argv[2], {}).get("amd64_manifest_digest", ""))' "$HERE/results/image_meta.json" "$TAG" 2>/dev/null) \
        || DIGEST=""
fi
if [[ -z "$DIGEST" ]]; then
    echo "$tag results/image_meta.json has no digest for tag $TAG. Run inspect_meta.py --tags $TAG first." >&2
    exit 2
fi
echo "$tag job ${SLURM_JOB_ID:-local}, tag $TAG, digest $DIGEST, $(singularity --version)"
mkdir -p "$C"
df -h "$C" | tail -n 1 | awk '{print "[isaacsim_pull] free space in $IMV_DATA/containers: " $4}'

# Metadata only: a token for anonymous pulls and the manifest of the digest (no layer).
token=$(curl -s --max-time 60 "https://nvcr.io/proxy_auth?scope=repository:nvidia/isaac-sim:pull" \
        | sed -E 's/.*"token":"([^"]+)".*/\1/') || token=""
accept="application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json"
code=$(curl -s --max-time 60 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $token" \
       -H "Accept: $accept" "https://nvcr.io/v2/nvidia/isaac-sim/manifests/$DIGEST" || true)
echo "$tag nvcr.io manifest request: HTTP $code (200: this node reaches the registry)"
if [[ "$CHECK" == "1" ]]; then
    [[ "$code" == "200" ]] && exit 0
    exit 4
fi
if [[ "$code" != "200" ]]; then
    echo "$tag no registry access from this node: run the job where nvcr.io answers" >&2
    exit 4
fi

export SINGULARITY_CACHEDIR=${SINGULARITY_CACHEDIR:-$C/cache}
export SINGULARITY_TMPDIR=${SINGULARITY_TMPDIR:-$C/tmp}
export APPTAINER_CACHEDIR=$SINGULARITY_CACHEDIR APPTAINER_TMPDIR=$SINGULARITY_TMPDIR
mkdir -p "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR"
if [[ -f "$OUT" ]]; then
    echo "$tag $OUT exists: no pull"
else
    start=$(date +%s)
    singularity pull "$OUT" "docker://nvcr.io/nvidia/isaac-sim@$DIGEST"
    echo "$tag pull took $(( $(date +%s) - start )) s"
fi
# The image keeps /isaac-sim as root:root with mode 750: Docker runs it as the image user isaac-sim, but Singularity
# runs it as the caller, who then cannot read /isaac-sim ("Permission denied"). Repair without root or fakeroot:
# unpack to a sandbox (the files then belong to the caller), open read and execute for all, pack a new SIF.
if ! singularity exec --cleanenv "$OUT" test -r /isaac-sim/python.sh; then
    SBX=$SINGULARITY_TMPDIR/isaac-sim_${TAG}_sandbox
    start=$(date +%s)
    [[ -d "$SBX" ]] && { chmod -R u+w "$SBX"; rm -rf "$SBX"; }
    singularity build --sandbox "$SBX" "$OUT"
    chmod -R u+w,a+rX "$SBX"
    singularity build "$OUT.readable" "$SBX"
    mv "$OUT.readable" "$OUT"
    rm -rf "$SBX"
    echo "$tag made /isaac-sim readable in $(( $(date +%s) - start )) s"
fi
singularity exec --cleanenv "$OUT" test -r /isaac-sim/python.sh || { echo "$tag /isaac-sim still unreadable" >&2; exit 5; }
ls -l "$OUT"
sha256sum "$OUT"

# Inspect the image. Nothing here starts Isaac Sim, Kit or its Python.
echo "$tag labels, environment and run script of the image:"
singularity inspect --labels "$OUT"
singularity inspect --environment "$OUT"
singularity inspect --runscript "$OUT"
singularity exec --cleanenv "$OUT" sh -c '
. /etc/os-release; echo "[isaacsim_pull] os: $PRETTY_NAME"
echo "[isaacsim_pull] glibc: $(ldd --version | head -n 1)"
echo "[isaacsim_pull] launchers in /isaac-sim:"; ls -l /isaac-sim/*.sh
for f in /isaac-sim/VERSION /isaac-sim/kit/VERSION; do [ -f "$f" ] && echo "[isaacsim_pull] $f: $(cat "$f")"; done
echo "[isaacsim_pull] EULA gate (lines that name ACCEPT_EULA):"
grep -n ACCEPT_EULA /isaac-sim/license.sh /isaac-sim/runheadless.sh /isaac-sim/runapp.sh /isaac-sim/python.sh || true
echo "[isaacsim_pull] python launcher (lines that pick the interpreter):"
grep -n -E "python_exe=|setup_python_env|vulkan_check" /isaac-sim/python.sh || true
ls -l /isaac-sim/kit/python/bin/ | grep -E "python3" || true
echo "[isaacsim_pull] Vulkan and EGL files:"; ls -l /etc/vulkan/icd.d /usr/share/glvnd/egl_vendor.d
echo "[isaacsim_pull] privacy files:"; find /isaac-sim -maxdepth 3 -name "privacy.toml" 2>/dev/null
'
if [[ "$KEEP_CACHE" != "1" ]]; then
    singularity cache clean --force
fi
echo "$tag done"
