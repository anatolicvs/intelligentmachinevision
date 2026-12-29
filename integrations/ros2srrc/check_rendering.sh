#!/bin/bash
# Probe: does a Gz Harmonic camera sensor give images on a node without a display? (ours)
#
#   bash integrations/ros2srrc/check_rendering.sh                 # all variants
#   bash integrations/ros2srrc/check_rendering.sh egl xvfb-mesa   # only these variants
#
# Variants (each starts `gz sim -s -r` on worlds/camera_probe.sdf and waits for one camera image):
#   egl        --headless-rendering, no DISPLAY. EGL vendors: those that the conda libglvnd finds
#   egl-mesa   --headless-rendering, no DISPLAY, EGL vendor files of the operating system
#              (__EGL_VENDOR_LIBRARY_DIRS=/usr/share/glvnd/egl_vendor.d): system Mesa, software or GPU
#   xvfb-mesa  Xvfb display, GLX of the system Mesa (__GLX_VENDOR_LIBRARY_NAME=mesa), software rendering
# For a variant with images, the script also bridges the topic to ROS 2 (ros_gz_image image_bridge,
# the node of upstream moveit2.launch.py:299-305) and reads one sensor_msgs/Image.
#
# Variables:
#   OUT    output directory. Default $IMV_LOGS/ros2srrc/render_JOB (IMV_LOGS default: logs/ of the repository)
#   WAIT   seconds to wait for the first image. Default 60
# Output: one line `[srrc_render] VARIANT: PASS ...` or `[srrc_render] VARIANT: FAIL ...` for each variant.
# Exit status: 0 = one or more variants gave images. 1 = no variant gave an image. 2 = setup error.

set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
source "$HERE/env.sh" || exit 2
WORLD=$HERE/worlds/camera_probe.sdf
OUT=${OUT:-${IMV_LOGS:-$REPO/logs}/ros2srrc/render_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}
WAIT=${WAIT:-60}
mkdir -p "$OUT"
VARIANTS=("$@"); [[ ${#VARIANTS[@]} == 0 ]] && VARIANTS=(egl egl-mesa xvfb-mesa)
gpu=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)
echo "[srrc_render] host $(hostname), job ${SLURM_JOB_ID:-local}, GPUs seen by nvidia-smi: ${gpu:-0}, DISPLAY '${DISPLAY:-}'"
echo "[srrc_render] output $OUT"

SERVER=""; XVFB=""; BRIDGE=""
stop_all() {
    for pid in $BRIDGE $SERVER $XVFB; do kill -INT -- "-$pid" 2>/dev/null; done
    sleep 2
    for pid in $BRIDGE $SERVER $XVFB; do kill -KILL -- "-$pid" 2>/dev/null; done
    wait 2>/dev/null
    SERVER=""; XVFB=""; BRIDGE=""
}
trap stop_all EXIT

any=0
for variant in "${VARIANTS[@]}"; do
    log=$OUT/$variant.log
    export GZ_PARTITION=srrc_render_${variant}_${SLURM_JOB_ID:-$$}
    unset DISPLAY __EGL_VENDOR_LIBRARY_DIRS __GLX_VENDOR_LIBRARY_NAME LIBGL_ALWAYS_SOFTWARE LIBGL_DRIVERS_PATH
    flags=(-s -r -v 3)
    case $variant in
        egl)       flags+=(--headless-rendering) ;;
        egl-mesa)  flags+=(--headless-rendering)
                   export __EGL_VENDOR_LIBRARY_DIRS=/usr/share/glvnd/egl_vendor.d ;;
        xvfb-mesa) display=:$(( 200 + RANDOM % 700 ))
                   setsid /usr/bin/Xvfb "$display" -screen 0 1280x1024x24 > "$OUT/$variant.xvfb.log" 2>&1 &
                   XVFB=$!
                   sleep 2
                   export DISPLAY=$display __GLX_VENDOR_LIBRARY_NAME=mesa LIBGL_ALWAYS_SOFTWARE=1
                   export LIBGL_DRIVERS_PATH=/usr/lib64/dri ;;
        *) echo "[srrc_render] unknown variant $variant" >&2; exit 2 ;;
    esac
    touch "$OUT/.start_$variant"
    setsid gz sim "${flags[@]}" "$WORLD" > "$log" 2>&1 &
    SERVER=$!
    # `gz topic -e -n 1` ends after one message. An image of 160 x 120 x 3 bytes prints more than 57600 characters.
    bytes=$(timeout "$WAIT" gz topic -e -t /camera/image_raw -n 1 2>/dev/null | wc -c)
    alive=no; kill -0 "$SERVER" 2>/dev/null && alive=yes
    reason=$(grep -m1 -E 'OGRE EXCEPTION|Unable to|Failed to|failed to|EGL|\[Err\]|Segmentation|terminate called|libGL error' "$log" \
             | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-200)
    # Ogre writes the selected device to $HOME/.gz/rendering/ogre2.log. Keep one copy for each variant.
    renderer="not in the Ogre log"
    if [[ -f $HOME/.gz/rendering/ogre2.log && $HOME/.gz/rendering/ogre2.log -nt $OUT/.start_$variant ]]; then
        cp "$HOME/.gz/rendering/ogre2.log" "$OUT/$variant.ogre2.log"
        found=$(grep -m1 'GL_RENDERER = ' "$OUT/$variant.ogre2.log" | sed 's/.*GL_RENDERER = //')
        version=$(grep -m1 'GL_VERSION = ' "$OUT/$variant.ogre2.log" | sed 's/.*GL_VERSION = //')
        [[ -n $found ]] && renderer="$found, OpenGL $version"
    fi
    if (( bytes > 57600 )); then
        setsid ros2 run ros_gz_image image_bridge /camera/image_raw > "$OUT/$variant.bridge.log" 2>&1 &
        BRIDGE=$!
        ros_image=$(timeout 30 python - <<'PY' 2>/dev/null
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
rclpy.init()
node = Node("srrc_render_probe")
box = {}
node.create_subscription(Image, "/camera/image_raw", lambda msg: box.setdefault("msg", msg), 5)
while "msg" not in box:
    rclpy.spin_once(node, timeout_sec=0.2)
msg = box["msg"]
data = bytes(msg.data)
pixels = len(data) // 3
red, green, blue = (sum(data[c::3]) / pixels for c in range(3))
center = (msg.height // 2) * msg.step + (msg.width // 2) * 3
print(f"{msg.width}x{msg.height} {msg.encoding}, mean RGB {red:.0f} {green:.0f} {blue:.0f}, "
      f"center pixel {tuple(data[center:center + 3])}")
PY
)
        echo "[srrc_render] $variant: PASS renderer: $renderer; ROS 2 image: ${ros_image:-none in 30 s}"
        any=1
    else
        echo "[srrc_render] $variant: FAIL no image in $WAIT s (server alive: $alive, renderer: $renderer)." \
             "First error line: ${reason:-none in the log}"
    fi
    stop_all
done
echo "[srrc_render] logs: $OUT"
[[ $any == 1 ]] && exit 0
exit 1
