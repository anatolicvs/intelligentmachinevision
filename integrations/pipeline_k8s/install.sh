#!/usr/bin/env bash
# Download the pinned kubelet, containerd, crun and CNI plugins of binaries.txt and check their SHA-256.
#
#   bash integrations/pipeline_k8s/install.sh
#
# Target: $PIPELINE_K8S_HOME/bin, default $IMV_DATA/k8s_demo/bin. No root, nothing goes into the system.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
# shellcheck source=/dev/null
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
[[ $(uname -sm) == "Linux x86_64" ]] || { echo "binaries.txt pins the linux/amd64 builds" >&2; exit 1; }
bin=${PIPELINE_K8S_HOME:-$IMV_DATA/k8s_demo}/bin
mkdir -p "$bin/cni"
tmp=$(mktemp -d "$bin/.download.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
while read -r name sha member url; do
  [[ -z $name || $name == \#* ]] && continue
  [[ -f $tmp/$sha ]] || curl --fail --silent --show-error --location --retry 3 --output "$tmp/$sha" "$url"
  echo "$sha  $tmp/$sha" | sha256sum --check --quiet
  if [[ $member == - ]]; then
    cp "$tmp/$sha" "$tmp/file"
  else
    tar -xzf "$tmp/$sha" -O -- "$member" > "$tmp/file"
  fi
  chmod 755 "$tmp/file"
  mv "$tmp/file" "$bin/$name"
  echo "[install] $name"
done < "$here/binaries.txt"
