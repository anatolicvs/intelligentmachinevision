#!/usr/bin/env bash
# Install the two Ray overlay environments of the RL post-training lesson (ours).
#
# The Nemotron-VLA lesson has two pinned environments (vla/nemotron_vla/install_env.sh):
#   $NVLA/venv                   the policy side: torch 2.10, RADIO, the upstream NemotronVLA
#   $NVLA/playground_src/.venv   the simulator side: MuJoCo Playground, SO101PickCube in CPU MuJoCo
# One process cannot hold both. This script makes one small overlay for each. An overlay is a new venv on the
# same Python 3.12 interpreter that sees the packages of its base venv through a .pth file and adds Ray and
# prometheus_client. The base venvs do not change. The two overlays hold the same Ray version, so one Ray
# cluster can start workers in both (runtime_env "py_executable").
#
#   $RL/venv_policy   base $NVLA/venv                  lock env/overlay_policy.lock.txt
#   $RL/venv_sim      base $NVLA/playground_src/.venv  lock env/overlay_sim.lock.txt
#
# RL = ${RL_POST_TRAINING_ROOT:-$NVLA/rl_post_training}, NVLA = ${NEMOTRON_VLA_ROOT:-$IMV_DATA/nemotron_vla}.
# Run from the repository root on a node with internet, after vla/nemotron_vla/install_env.sh:
#   bash vla/rl_post_training/install_env.sh           # install from the lock files
#   bash vla/rl_post_training/install_env.sh --lock    # first solve the lock files again (constraints: base venvs)
set -uo pipefail

REPO=$(git rev-parse --show-toplevel) || exit 1
cd "$REPO" || exit 1
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
NVLA=${NEMOTRON_VLA_ROOT:-$IMV_DATA/nemotron_vla}
RL=${RL_POST_TRAINING_ROOT:-$NVLA/rl_post_training}
HERE=vla/rl_post_training
RELOCK=0
[[ ${1:-} == --lock || ${LOCK:-0} == 1 ]] && RELOCK=1
mkdir -p "$RL/logs" || exit 1
export UV_CACHE_DIR=${UV_CACHE_DIR:-$IMV_DATA/uv_cache}
UV=(env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv)

for pair in "policy $NVLA/venv" "sim $NVLA/playground_src/.venv"; do
    set -- $pair
    name=$1 base=$2
    [[ -x $base/bin/python ]] || { echo "[install] $base is missing: run vla/nemotron_vla/install_env.sh" >&2; exit 1; }
    overlay=$RL/venv_$name
    lock=$HERE/env/overlay_$name.lock.txt
    site=$("$base/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') || exit 1
    if [[ $RELOCK == 1 || ! -f $lock ]]; then
        # Constraints: the exact versions of the base venv (named packages only; a local project has no version).
        "${UV[@]}" pip freeze --python "$base/bin/python" | grep -E '^[A-Za-z0-9_.-]+==' > "$RL/logs/base_$name.txt" \
            || exit 1
        "${UV[@]}" pip compile --quiet --python-version 3.12 --generate-hashes --no-header --no-annotate \
            --constraint "$RL/logs/base_$name.txt" "$HERE/env/overlay.in" -o "$lock" || exit 1
        echo "[install] solved $lock"
    fi
    echo "[install] $name overlay -> $overlay (base $base)"
    [[ -x $overlay/bin/python ]] || "${UV[@]}" venv --quiet --python "$base/bin/python" "$overlay" || exit 1
    osite=$("$overlay/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') || exit 1
    # addsitedir appends the base folder after the overlay folder and also runs the .pth files of the base.
    echo "import site; site.addsitedir('$site')" > "$osite/_imv_base_venv.pth"
    "${UV[@]}" pip sync --quiet --python "$overlay/bin/python" --require-hashes "$lock" \
        > "$RL/logs/install_$name.log" 2>&1 || { tail -20 "$RL/logs/install_$name.log" >&2; exit 1; }
    "$overlay/bin/python" -c 'import ray, prometheus_client, torch, sys
print("[install]", sys.executable, "python", sys.version.split()[0], "ray", ray.__version__, "torch", torch.__version__)' \
        || exit 1
done
echo "[install] done"
