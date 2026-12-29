#!/usr/bin/env bash
# Print the recorded versions of one environment. The scripts in this folder give them to uv as constraints (-c), so an
# environment that you build today gets the same packages as ours.
#
#   bash real2sim2real/envs/pins.sh seg      # the lines "name==version" of seg.pins.txt
#
# UPDATE=1 bash real2sim2real/envs/seg.sh    takes the newest packages that seg.in allows, and records them
[[ ${UPDATE:-0} == 1 ]] || grep -E '^[A-Za-z0-9._-]+==' "$(dirname "$0")/$1.pins.txt" 2> /dev/null || true
