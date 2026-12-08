#!/usr/bin/env bash
# Submit a Slurm script of this repository with the partition, constraint and log folder of your site file.
#
# Usage, from the repository root:
#   tools/submit.sh [sbatch options] slurms/NAME.sh [script arguments]
#   tools/submit.sh slurms/mobile_robotics.sh
#   tools/submit.sh --export=ALL,SHEETS="10 11" slurms/mobile_robotics.sh
#
# A GPU script carries one marker line, "# imv-gpu: CLASS", with CLASS default, rtx (RT cores for rendering) or 80gb
# (80 GB of GPU memory). This wrapper then adds IMV_GPU_PARTITION_<CLASS> and IMV_GPU_CONSTRAINT_<CLASS> (fallback:
# IMV_GPU_PARTITION and IMV_GPU_CONSTRAINT) and IMV_GPU_GRES. Other scripts get IMV_CPU_PARTITION.
# Logs go to IMV_LOGS (default logs/). An unset value adds nothing. Settings: tools/site.example.sh.
# Plain sbatch works too: give your own options, for example "sbatch -p gpu --gres=gpu:1 slurms/NAME.sh".
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=tools/env.sh
source "$here/env.sh"

opts=()
script=""
while (($#)); do
  if [[ $1 == *.sh && -f $1 ]]; then
    script=$1
    shift
    break
  fi
  opts+=("$1")
  shift
done
if [[ -z $script ]]; then
  echo "usage: tools/submit.sh [sbatch options] SCRIPT.sh [script arguments]" >&2
  exit 2
fi

extra=()
gpu_class=$(sed -nE 's/^# imv-gpu:[[:space:]]*([a-z0-9]+).*/\1/p' "$script" | head -n 1)
if [[ -n $gpu_class ]]; then
  class=${gpu_class^^}
  part_var=IMV_GPU_PARTITION_$class
  con_var=IMV_GPU_CONSTRAINT_$class
  part=${!part_var:-${IMV_GPU_PARTITION:-}}
  con=${!con_var:-${IMV_GPU_CONSTRAINT:-}}
  if [[ -n $part ]]; then extra+=("--partition=$part"); fi
  if [[ -n $con ]]; then extra+=("--constraint=$con"); fi
  if [[ -n ${IMV_GPU_GRES:-} ]]; then extra+=("--gres=$IMV_GPU_GRES"); fi
else
  if [[ -n ${IMV_CPU_PARTITION:-} ]]; then extra+=("--partition=$IMV_CPU_PARTITION"); fi
fi
logs=${IMV_LOGS:-logs}
mkdir -p "$logs"
extra+=("--output=$logs/%x_%j.out" "--error=$logs/%x_%j.err")

# Later options win, so options given on the command line override the site values.
exec sbatch "${extra[@]}" "${opts[@]+"${opts[@]}"}" "$script" "$@"
