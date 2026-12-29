#!/usr/bin/env bash
# Forward the viewer ports of a cluster compute node over SSH. Run this script on your own computer.
#
# Usage:
#   ./vla_tunnel.sh <compute_node> [mode] [login_host]
#
# Examples:
#   ./vla_tunnel.sh gpu-node-1 rerun
#   ./vla_tunnel.sh gpu-node-1 viser
#   ./vla_tunnel.sh gpu-node-1 all login.example.org
#
# Settings come from the environment, or from the file $IMV_SITE (default ~/.config/imv/site.sh) that you can write:
#   CLUSTER_LOGIN   login host (the third argument overrides it)
#   CLUSTER_DOMAIN  domain for a short node name (optional)
#   CLUSTER_USER    user name on the cluster (optional; else ssh uses its default or ~/.ssh/config)
#
# Modes:
#   rerun        port 9100: http://localhost:9100 (Rerun recordings)
#   viser        port 8080: http://localhost:8080 ("urdf2vla view": robot, TCP and cameras in 3D)
#   tensorboard  port 6006: http://localhost:6006 (training curves)
#   all          all ports above (default)
#
# The viewer on the node must listen on the network address of the node, not only on 127.0.0.1.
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
    echo "Usage: $0 <compute-node-fqdn-or-name> [rerun|viser|tensorboard|all] [login_host]" >&2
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
    viser)
        FORWARDS=(-L "8080:${NODE}:8080")
        echo "[macOS] Open in browser: http://localhost:8080 (urdf2vla view)"
        ;;
    tensorboard)
        FORWARDS=(-L "6006:${NODE}:6006")
        echo "[macOS] Open in browser: http://localhost:6006"
        ;;
    all)
        FORWARDS=(
            -L "9100:${NODE}:9100"
            -L "8080:${NODE}:8080"
            -L "6006:${NODE}:6006"
        )
        echo "[macOS] Forwarding from ${NODE} via ${LOGIN_HOST}:"
        echo "  Rerun         : http://localhost:9100"
        echo "  urdf2vla view : http://localhost:8080"
        echo "  TensorBoard   : http://localhost:6006"
        ;;
    *)
        echo "Unknown mode '$MODE'. Use rerun, viser, tensorboard, or all." >&2
        exit 2
        ;;
esac

echo "[macOS] Starting SSH tunnel (Ctrl-C to close)..."
exec ssh -N -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes "${FORWARDS[@]}" "${CLUSTER_USER:+$CLUSTER_USER@}${LOGIN_HOST}"
