#!/usr/bin/env bash
# Run this script ON YOUR MACBOOK (macOS) to open SSH port forwards to a Maxwell
# compute node running VLA Rerun recordings, Viser (urdf2vla view), TensorBoard,
# or Isaac Sim WebRTC LiveStream.
#
# Usage on macOS:
#   ./vla_tunnel.sh <compute_node> [mode] [login_host]
#
# Examples:
#   ./vla_tunnel.sh max-wng045 rerun
#   ./vla_tunnel.sh max-wng045 viser
#   ./vla_tunnel.sh max-wng045 webrtc
#   ./vla_tunnel.sh max-wng045 all
#
# Modes:
#   rerun        port 9100 -> http://localhost:9100 (Rerun interactive 3D VLA recordings)
#   viser        port 8080 -> http://localhost:8080 (urdf2vla view 3D URDF / TCP / camera editor)
#   tensorboard  port 6006 -> http://localhost:6006 (GR00T / ACT / Flow-Matching training curves)
#   webrtc       ports 8211 + 49100 -> Isaac Sim 6.2 / Isaac Lab Arena WebRTC Streaming Client
#   all          forwards all ports above at once
set -euo pipefail

NODE="${1:-}"
MODE="${2:-all}"
LOGIN_HOST="${3:-${MAXWELL_LOGIN:-max-wng022.desy.de}}"
USER_NAME="${MAXWELL_USER:-oezkanay}"

if [[ -z "$NODE" ]]; then
    echo "Usage: $0 <compute-node-fqdn-or-name> [rerun|viser|tensorboard|webrtc|all] [login_host]" >&2
    exit 2
fi
[[ "$NODE" == *.* ]] || NODE="${NODE}.desy.de"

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
exec ssh -N -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes "${FORWARDS[@]}" "${USER_NAME}@${LOGIN_HOST}"
