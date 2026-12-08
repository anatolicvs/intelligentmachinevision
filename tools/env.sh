# Shared environment for the bash scripts of this repository.
# Use from a script:  source "$REPO/tools/env.sh"
#
# 1. Loads your optional site file with cluster settings (modules, Slurm partitions, data folder).
#    Path: $IMV_SITE, default ~/.config/imv/site.sh. Template: tools/site.example.sh.
# 2. Sets IMV_DATA, the folder for large data: datasets, checkpoints, Python environments. Default ~/imv_data.
# 3. Warns when pixi is not on PATH.
IMV_SITE=${IMV_SITE:-$HOME/.config/imv/site.sh}
if [[ -f "$IMV_SITE" ]]; then
  # shellcheck source=/dev/null
  source "$IMV_SITE"
fi
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
if ! command -v pixi >/dev/null 2>&1; then
  echo "[env] pixi is not on PATH. Install it (https://pixi.sh) or load it in $IMV_SITE." >&2
fi
