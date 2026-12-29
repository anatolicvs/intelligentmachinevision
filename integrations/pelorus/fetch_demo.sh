#!/usr/bin/env bash
# Download the six demo bags of the Pelorus page (about 460 MB) and check their SHA-256.
# They come from the public page https://pelorus.steado.tech/demo/. Licenses: GrandTour MIT,
# Oxford Spires CC BY-NC-SA 4.0, HeLiPR not stated (see third_party/pelorus/web/demo/README.md).
# They stay in $PELORUS_HOME/demo; this repository does not redistribute them.
set -euo pipefail
home="${PELORUS_HOME:-${IMV_DATA:-$HOME/imv_data}/pelorus}"
mkdir -p "$home/demo"
cd "$home/demo"
while read -r sum file; do
  [[ -f "$file" ]] || curl -fsSL -o "$file" "https://pelorus.steado.tech/demo/$file"
  echo "$sum  $file" | sha256sum -c --quiet || { echo "hash mismatch: $file" >&2; exit 1; }
done <<'LIST'
f69dab3ce19b832b895995068d302657ccd5fc377cd5fdd24fbf433609f36737 grand_tour_eth1_30s.mcap
f1d0ec326c593cf0fda021575b522612a1364ca0746873107c7a43c6f3a67204 grand_tour_sbb1_30s.mcap
3bfdb3a935347c97bca55fb64f3c609efafb8fcd45b5d121449f823b26de1bfd grand_tour_snow1_30s.mcap
5d618a385466de6fdf0cdeb463acfbe1da6d860bbb012b1808b5017ddd9b0f8b helipr_bridge02_20s.mcap
1181b0d2fe89dd972c509b917161a099dc01270e3c4c29b13a24108a3d1ce479 helipr_town02_20s.mcap
f7eb9cfb64d3b719b6cd46bab804547a67e147d84de470eb8a9bc147136d3ede keble_college_02_30s.mcap
LIST
echo "Demo bags OK in $home/demo"
