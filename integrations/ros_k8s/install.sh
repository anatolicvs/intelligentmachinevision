#!/usr/bin/env bash
# Download the pinned Kubernetes, etcd and CoreDNS binaries of binaries.txt (about 420 MB) and check their SHA-256.
#
#   bash integrations/ros_k8s/install.sh            # download what is missing
#   bash integrations/ros_k8s/install.sh --check    # only compare the files that exist with install.lock
#
# Target: $ROS_K8S_HOME/bin, default $IMV_DATA/ros_k8s/bin. Nothing is installed into the system and no root is needed.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
# shellcheck source=/dev/null
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
home=${ROS_K8S_HOME:-$IMV_DATA/ros_k8s}
bin=$home/bin
lock=$bin/install.lock     # name, SHA-256 of the pinned download, SHA-256 of the installed file
mkdir -p "$bin/crds"
touch "$lock"

if [[ $(uname -sm) != "Linux x86_64" ]]; then
  echo "[install] binaries.txt pins the linux/amd64 builds; this machine is $(uname -sm)." >&2
  exit 1
fi

installed_ok() {  # NAME DOWNLOAD_SHA: the file is there, comes from this pin, and is unchanged
  local want
  want=$(awk -v n="$1" -v s="$2" '$1 == n && $2 == s {print $3}' "$lock")
  [[ -n $want && -f $bin/$1 && $(sha256sum "$bin/$1" | cut -d' ' -f1) == "$want" ]]
}

status=0
while read -r name sha member url; do
  [[ -z $name || $name == \#* ]] && continue
  if installed_ok "$name" "$sha"; then
    echo "[install] $name ok"
    continue
  fi
  if [[ ${1:-} == --check ]]; then
    echo "[install] $name is missing or changed" >&2
    status=1
    continue
  fi
  tmp=$(mktemp -d "$bin/.download.XXXXXX")
  trap 'rm -rf "$tmp"' EXIT
  echo "[install] $name <- $url"
  curl --fail --silent --show-error --location --retry 3 --output "$tmp/file" "$url"
  echo "$sha  $tmp/file" | sha256sum --check --quiet
  if [[ $member != - ]]; then
    tar -xzf "$tmp/file" -C "$tmp" --no-same-owner -- "$member"
    mv "$tmp/$member" "$tmp/file"
  fi
  [[ $name == crds/* ]] || chmod 755 "$tmp/file"
  mv "$tmp/file" "$bin/$name"
  rm -rf "$tmp"
  awk -v n="$name" '$1 != n' "$lock" > "$lock.new"
  echo "$name $sha $(sha256sum "$bin/$name" | cut -d' ' -f1)" >> "$lock.new"
  mv "$lock.new" "$lock"
done < "$here/binaries.txt"
du -sh "$bin" | awk '{print "[install] size of the folder: " $1}'
exit $status
