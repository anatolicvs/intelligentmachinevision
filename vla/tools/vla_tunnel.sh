#!/usr/bin/env bash
# Run this script ON YOUR MACBOOK (macOS) to open SSH port forwards to a cluster
# compute node running VLA Rerun recordings, Viser (urdf2vla view), TensorBoard,
# or Isaac Sim WebRTC LiveStream.
#
# Usage on macOS:
#   ./vla_tunnel.sh <compute_node> [mode] [login_host]
#
# Settings come from the environment or from your site file ($IMV_SITE, default ~/.config/imv/site.sh;
# template: tools/site.example.sh). A copy of this script outside the repository reads the same file:
#   CLUSTER_LOGIN   login host (the third argument overrides it)
#   CLUSTER_DOMAIN  domain for a short node name (optional)
#   CLUSTER_USER    user name on the cluster (optional; default: ~/.ssh/config or your local user)
#
# Examples:
#   ./vla_tunnel.sh gpu-node-1 rerun
#   ./vla_tunnel.sh gpu-node-1 viser
#   ./vla_tunnel.sh gpu-node-1 webrtc
#   ./vla_tunnel.sh gpu-node-1 all
#
# Modes:
#   rerun        port 9100 -> http://localhost:9100 (Rerun interactive 3D VLA recordings)
#   viser        port 8080 -> http://localhost:8080 (urdf2vla view 3D URDF / TCP / camera editor)
#   tensorboard  port 6006 -> http://localhost:6006 (GR00T / ACT / Flow-Matching training curves)
#   webrtc       ports 8211 + 49100 -> Isaac Sim 6.2 / Isaac Lab Arena WebRTC Streaming Client
#   all          forwards all ports above at once

IMV_SITE="${IMV_SITE:-$HOME/.config/imv/site.sh}"
if [[ -f "$IMV_SITE" ]]; then
    # shellcheck source=/dev/null
    source "$IMV_SITE"
fi
set -euo pipefail

NODE="${1:-}"
MODE="${2:-all}"

if [[ -z "$NODE" ]]; then
    echo "Usage: $0 <compute-node-fqdn-or-name> [rerun|viser|tensorboard|webrtc|all] [login_host]" >&2
    exit 2
fi
LOGIN_HOST="${3:-${CLUSTER_LOGIN:?set CLUSTER_LOGIN in your site file, or give the login host as the third argument}}"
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
    webrtc)
        FORWARDS=(-L "8211:${NODE}:8211" -L "49100:${NODE}:49100")
        echo "[macOS] Open NVIDIA Isaac Sim WebRTC Streaming Client -> server: 127.0.0.1"
        ;;
    all)
        FORWARDS=(
            -L "9100:${NODE}:9100"
            -L "8080:${NODE}:8080"
            -L "6006:${NODE}:6006"
            -L "8211:${NODE}:8211"
            -L "49100:${NODE}:49100"
        )
        echo "[macOS] Forwarding all VLA remote views from ${NODE} via ${LOGIN_HOST}:"
        echo "  Rerun 3D Web Viewer : http://localhost:9100"
        echo "  urdf2vla view Viser : http://localhost:8080"
        echo "  TensorBoard         : http://localhost:6006"
        echo "  Isaac Sim WebRTC    : 127.0.0.1 (ports 8211, 49100)"
        ;;
    *)
        echo "Unknown mode '$MODE'. Use rerun, viser, tensorboard, webrtc, or all." >&2
        exit 2
        ;;
esac

echo "[macOS] Starting SSH tunnel (Ctrl-C to close)..."
exec ssh -N -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes "${FORWARDS[@]}" "${CLUSTER_USER:+$CLUSTER_USER@}${LOGIN_HOST}"
