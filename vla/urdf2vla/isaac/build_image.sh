#!/usr/bin/env bash
# Build the Isaac Lab Arena image of urdf2vla as a Singularity image, without root and without fakeroot.
#
# Upstream builds a Docker image with docker/build.sh: the Isaac Lab Arena Dockerfile at Arena commit b9e37c5 on top of
# nvcr.io/nvidia/isaac-sim:6.2.0. This script does the same steps in a sandbox folder that belongs to you:
#   1. unpack the Isaac Sim 6.2.0 image to a sandbox folder (the files then belong to you)
#   2. copy the Arena checkout (with Isaac Lab v3.0.0 and Isaac-GR00T) to /workspaces/isaaclab_arena in the sandbox
#   3. run the install steps of the Arena Dockerfile with "singularity exec --writable" (uv venv, uv sync, repoint)
#   4. pack the sandbox to a new read-only image
# apt-get needs root, so a pixi tool environment gives git, git-lfs, cmake, ffmpeg and uv (TOOLENV below).
#
# Usage (from the repository root, on a machine with internet and about 80 GB of free disk):
#   bash vla/urdf2vla/isaac/build_image.sh
#   sbatch slurms/urdf2vla_isaac_image.sh          # the same as a CPU job
# Variables:
#   URDF2VLA_DATA  work folder. Default $IMV_DATA/urdf2vla
#   BASE_SIF       the Isaac Sim 6.2.0 image. Default $IMV_DATA/containers/isaac-sim_6.2.0.sif
#   OUT_SIF        the result. Default $IMV_DATA/containers/urdf2vla_arena_b9e37c5.sif
#   KEEP_SANDBOX   1: keep the sandbox folder after packing (about 40 GB). Default 1 (later steps reuse it)
#   STEPS          which steps to run. Default "checkout sandbox copy venv lab repoint arena client pack"
# The Isaac Sim image is under the NVIDIA Isaac Sim Additional Software and Materials License. You need to accept it
# before you pull the base image (slurms/physical_ai_isaacsim_pull.sh). This script does not start Isaac Sim.
set -euo pipefail
REPO=${REPO:-$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)}
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
D=${URDF2VLA_DATA:-$IMV_DATA/urdf2vla}
BASE_SIF=${BASE_SIF:-$IMV_DATA/containers/isaac-sim_6.2.0.sif}
OUT_SIF=${OUT_SIF:-$IMV_DATA/containers/urdf2vla_arena_b9e37c5.sif}
KEEP_SANDBOX=${KEEP_SANDBOX:-1}
STEPS=${STEPS:-checkout sandbox copy venv lab repoint arena client pack}
ARENA_COMMIT=b9e37c549df8985701c49b24ea454d403496bc9f   # third_party/urdf2vla docker/build.sh (ARENA_COMMIT)
ARENA=$D/external/IsaacLab-Arena
SBX=$D/sandbox_arena
TOOLENV=$D/toolenv
WS=/workspaces/isaaclab_arena            # the WORKDIR of the Arena Dockerfile
LAB=$WS/submodules/IsaacLab
VENV=/opt/isaaclab-venv                   # the VIRTUAL_ENV of the Arena Dockerfile
tag="[urdf2vla_image]"
export SINGULARITY_TMPDIR=${SINGULARITY_TMPDIR:-$IMV_DATA/containers/tmp}
export SINGULARITY_CACHEDIR=${SINGULARITY_CACHEDIR:-$IMV_DATA/containers/cache}
mkdir -p "$D/logs" "$D/uv_cache" "$SINGULARITY_TMPDIR" "$SINGULARITY_CACHEDIR"
has() { [[ " $STEPS " == *" $1 "* ]]; }
t0=$(date +%s)
echo "$tag $(date -Is) steps: $STEPS"

# The tool environment: git, git-lfs, cmake, ffmpeg, compilers and uv from conda-forge. Its binaries carry their own
# libraries, so they also run inside the container.
if [[ ! -x $TOOLENV/.pixi/envs/default/bin/git ]]; then
    mkdir -p "$TOOLENV"
    cp "$REPO/vla/urdf2vla/isaac/toolenv.pixi.toml" "$TOOLENV/pixi.toml"
    (cd "$TOOLENV" && PIXI_CACHE_DIR=$D/pixi_cache pixi install)
fi
TOOLBIN=$TOOLENV/.pixi/envs/default/bin
export PATH=$TOOLBIN:$PATH

if has checkout; then
    if [[ ! -d $ARENA/.git ]]; then
        "$TOOLBIN/git" clone --filter=blob:none https://github.com/isaac-sim/IsaacLab-Arena.git "$ARENA"
    fi
    "$TOOLBIN/git" -C "$ARENA" checkout --quiet --detach "$ARENA_COMMIT"
    "$TOOLBIN/git" -c "url.https://github.com/.insteadOf=git@github.com:" -C "$ARENA" submodule update --init --filter=blob:none
    # Git LFS holds only docs images and test data of Arena (git lfs ls-files): the image does not need them.
    "$TOOLBIN/git" -C "$ARENA" submodule status
fi

if has sandbox && [[ ! -d $SBX/isaac-sim ]]; then
    s=$(date +%s)
    singularity build --sandbox "$SBX" "$BASE_SIF"
    chmod -R u+w,a+rX "$SBX"
    echo "$tag sandbox unpacked in $(( $(date +%s) - s )) s: $(du -sh "$SBX" | cut -f1)"
fi

if has copy; then
    # The Dockerfile hides the Vulkan files of the base image when both folders exist (install_system_deps.sh).
    if [[ -e $SBX/usr/share/vulkan && -e $SBX/etc/vulkan ]]; then mv "$SBX/usr/share/vulkan" "$SBX/usr/share/vulkan_hidden"; fi
    mkdir -p "$SBX$WS" "$SBX/opt"
    # The source tree without git metadata (the Dockerfile COPY steps). Editable installs point here.
    rsync -a --delete --exclude .git --exclude '*.pyc' "$ARENA/" "$SBX$WS/"
    ln -sfn /isaac-sim/ "$SBX$LAB/_isaac_sim"
    # Only the lock of Arena, as in the Dockerfile (singularity binds the host /tmp, so the copy goes to $D)
    mkdir -p "$D/arena_project"
    cp "$ARENA/pyproject.toml" "$ARENA/uv.lock" "$D/arena_project/"
    echo "$tag copied $ARENA to $WS: $(du -sh "$SBX$WS" | cut -f1)"
fi

# Run one shell command inside the writable sandbox with the tool environment on PATH (after the image's own tools).
in_sbx() {
    singularity exec --writable --cleanenv --home "$D/build_home" --bind "$D:$D" \
        --env "PATH=$LAB:$VENV/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$TOOLBIN" \
        --env "VIRTUAL_ENV=$VENV" --env "UV_PROJECT_ENVIRONMENT=$VENV" --env "UV_PYTHON_PREFERENCE=only-system" \
        --env "UV_HTTP_RETRIES=12" --env "UV_CACHE_DIR=$D/uv_cache" --env "UV_LINK_MODE=copy" \
        --env "ISAACLAB_PATH=$LAB" --env "WORKDIR=$WS" --env "TERM=xterm" \
        --env "GIT_LFS_SKIP_SMUDGE=1" --env "CMAKE_POLICY_VERSION_MINIMUM=3.5" \
        --env "CC=x86_64-conda-linux-gnu-gcc" --env "CXX=x86_64-conda-linux-gnu-g++" \
        "$SBX" bash -c "set -euo pipefail; $1"
}
mkdir -p "$D/build_home"
# With --writable, singularity cannot create a bind destination: make the data folder inside the sandbox first.
[[ -d $SBX ]] && mkdir -p "$SBX$D/build_home"
IMAGE_EXTRAS="--extra rsl-rl --extra rerun --extra mimic --extra teleop --extra test --extra tetrahedralization --extra ov"

if has venv && [[ ! -x $SBX$VENV/bin/python ]]; then
    [[ -f $SBX$VENV/pyvenv.cfg ]] || in_sbx "uv venv --seed --python /isaac-sim/kit/python/bin/python3 $VENV"
fi
if has lab; then
    s=$(date +%s)
    # install_isaaclab.sh "dependencies", then "workspace" (the apt step of tools/install_deps.py needs root: skipped)
    in_sbx "cd $LAB && uv sync --frozen --inexact $IMAGE_EXTRAS --no-install-package imageio-ffmpeg --no-install-local"
    in_sbx "cd $LAB && uv sync --frozen --inexact $IMAGE_EXTRAS --no-install-package imageio-ffmpeg"
    echo "$tag Isaac Lab synced in $(( $(date +%s) - s )) s"
fi
if has repoint; then
    # Sim 6.2 bundles torch for CUDA 12.8; Lab 3.0 locks torch for CUDA 13.0. Point the bundle at the venv copy.
    in_sbx "isaaclab.sh -p -c 'from isaaclab.cli.commands.install import _repoint_prebundle_packages; _repoint_prebundle_packages()'"
fi
if has arena; then
    s=$(date +%s)
    in_sbx "uv sync --project $D/arena_project --frozen --inexact --no-default-groups --group openpi --extra dev --no-install-project"
    echo "$tag Arena dependencies synced in $(( $(date +%s) - s )) s"
fi
if has client; then
    # install_gr00t_policy_client.sh, then the editable Arena install of the "dev" stage, then the extras of urdf2vla's
    # own Dockerfile (h5py, pydantic, pyyaml)
    in_sbx "uv pip install --no-deps av==18.0.0 msgpack==1.1.0 msgpack-numpy==0.4.8 pyzmq==27.0.1"
    in_sbx "$VENV/bin/python -m pip install --no-deps --ignore-requires-python --editable $WS/submodules/Isaac-GR00T/"
    in_sbx "uv pip install --no-deps --no-build-isolation --editable $WS"
    in_sbx "uv pip install h5py pydantic pyyaml"
    in_sbx "$VENV/bin/python - <<'EOF'
import importlib.metadata as md
for name in ['isaaclab', 'isaaclab_arena', 'torch', 'h5py', 'pydantic', 'gr00t', 'numpy']:
    try:
        print('[urdf2vla_image] version', name, md.version(name))
    except md.PackageNotFoundError:
        print('[urdf2vla_image] version', name, 'MISSING')
EOF"
    in_sbx "uv pip freeze" > "$D/logs/arena_venv_freeze.txt"
    echo "$tag venv: $(du -sh "$SBX$VENV" | cut -f1), freeze: $D/logs/arena_venv_freeze.txt"
fi
if has pack; then
    s=$(date +%s)
    singularity build --force "$OUT_SIF.tmp" "$SBX"
    mv "$OUT_SIF.tmp" "$OUT_SIF"
    echo "$tag packed $OUT_SIF in $(( $(date +%s) - s )) s"
    ls -l "$OUT_SIF"
    if [[ "$KEEP_SANDBOX" != "1" ]]; then chmod -R u+w "$SBX"; rm -rf "$SBX"; fi
fi
echo "$tag done in $(( $(date +%s) - t0 )) s"
