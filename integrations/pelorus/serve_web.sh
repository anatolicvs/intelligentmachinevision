#!/usr/bin/env bash
# One command for the Pelorus browser demo: build if missing, fetch the demo bags, serve.
#
#   integrations/pelorus/serve_web.sh [PORT]      default port 8000
#
# Then open the printed URL in Chrome, Edge or Firefox. Odometry runs in the tab (WebAssembly).
# On a remote machine, forward the port first: ssh -L 8000:localhost:8000 HOST
# Pick a demo, or drop your own ROS 2 MCAP bag (PointCloud2 + Imu) on the page.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
home="${PELORUS_HOME:-${IMV_DATA:-$HOME/imv_data}/pelorus}"
"$here/build_web.sh"
"$here/fetch_demo.sh"
for bag in "$home"/demo/*.mcap; do ln -sf "$bag" "$home/site/demo/"; done
exec python3 "$here/serve.py" "$home/site" "${1:-8000}"
