#!/usr/bin/env bash
# Forward the viewer ports of a cluster compute node over SSH. Run this script on your own computer.
#
# Usage:
#   ./macos_tunnel.sh <compute_node> [mode] [login_host]
#
# Examples:
#   ./macos_tunnel.sh gpu-node-1 rerun
#   ./macos_tunnel.sh gpu-node-1 all login.example.org
#
# Settings come from the environment, or from the file $IMV_SITE (default ~/.config/imv/site.sh) that you can write:
#   CLUSTER_LOGIN   the login host (the third argument overrides it)
#   CLUSTER_DOMAIN  the domain that a short node name gets (gpu-node-1 -> gpu-node-1.$CLUSTER_DOMAIN)
#   CLUSTER_USER    your user name on the cluster (optional; else ssh uses its default or ~/.ssh/config)
#
# Modes:
#   rerun        port 9100: http://localhost:9100 (Rerun web viewer)
#   novnc        port 6080: http://localhost:6080/vnc.html (RViz2). The password is in the log of the job.
#   foxglove     port 8765: ws://localhost:8765 (Foxglove)
#   tensorboard  port 6006: http://localhost:6006 (training curves)
#   all          all ports above (default)
#
# The WebRTC stream of Isaac Sim is not in this list: its video uses UDP, and ssh -L forwards only TCP.

IMV_SITE="${IMV_SITE:-$HOME/.config/imv/site.sh}"
if [[ -f "$IMV_SITE" ]]; then
    # shellcheck source=/dev/null
    source "$IMV_SITE"
fi
set -euo pipefail

NODE="${1:-}"
MODE="${2:-all}"

if [[ -z "$NODE" ]]; then
    echo "Usage: $0 <compute-node-fqdn-or-name> [rerun|novnc|foxglove|tensorboard|all] [login_host]" >&2
    exit 2
fi
LOGIN_HOST="${3:-${CLUSTER_LOGIN:?set CLUSTER_LOGIN in your shell, or give the login host as the third argument}}"
[[ "$NODE" == *.* ]] || NODE="${NODE}${CLUSTER_DOMAIN:+.$CLUSTER_DOMAIN}"

FORWARDS=()
case "$MODE" in
    rerun)
        FORWARDS=(-L "9100:${NODE}:9100")
        echo "[macOS] Open in browser: http://localhost:9100"
        ;;
    novnc)
        FORWARDS=(-L "6080:${NODE}:6080")
        echo "[macOS] Open in browser: http://localhost:6080/vnc.html (password: see the log of the job)"
        ;;
    foxglove)
        FORWARDS=(-L "8765:${NODE}:8765")
        echo "[macOS] Open Foxglove Studio -> Open Connection -> ws://localhost:8765"
        ;;
    tensorboard)
        FORWARDS=(-L "6006:${NODE}:6006")
        echo "[macOS] Open in browser: http://localhost:6006"
        ;;
    all)
        FORWARDS=(
            -L "9100:${NODE}:9100"
            -L "6080:${NODE}:6080"
            -L "8765:${NODE}:8765"
            -L "6006:${NODE}:6006"
        )
        echo "[macOS] Forwarding all remote views from ${NODE} via ${LOGIN_HOST}:"
        echo "  Rerun 3D Web Viewer : http://localhost:9100"
        echo "  noVNC (RViz2)       : http://localhost:6080/vnc.html (password: see the log of the job)"
        echo "  Foxglove Studio     : ws://localhost:8765"
        echo "  TensorBoard         : http://localhost:6006"
        ;;
    *)
        echo "Unknown mode '$MODE'." >&2
        exit 2
        ;;
esac

echo "[macOS] Starting SSH tunnel (Ctrl-C to close)..."
exec ssh -N -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes "${FORWARDS[@]}" "${CLUSTER_USER:+$CLUSTER_USER@}${LOGIN_HOST}"
