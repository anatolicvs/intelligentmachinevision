#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run the three ROS 2 nodes of this folder and two discovery servers in the official image ros:jazzy.
# The kind path of README.md uses this image; the lab itself uses the pixi environment instead.
#
#   bash integrations/ros_k8s/image_check.sh                 # writes results/image_check.json
#   bash integrations/ros_k8s/image_check.sh OUT.json
#
# Docker when it is there. Otherwise Apptainer or Singularity, without root, inside a user namespace.
# The image (about 0.9 GB unpacked) goes to a temporary folder in /dev/shm and is deleted at the end.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
out=$(realpath -m "${1:-$here/results/image_check.json}")
image=ros:jazzy
base=/dev/shm
[[ -d $base && -w $base ]] || base=${TMPDIR:-/tmp}
work=$(mktemp -d "$base/ros_k8s_image.XXXXXX")
trap 'chmod -R u+w "$work" 2>/dev/null; rm -rf "$work"' EXIT
mkdir -p "$work/log"

# The same start as in the manifests: start.sh checks the names, then runs the node.
cat > "$work/check.sh" <<'EOF'
export ROS_DISTRO=jazzy ROS_DOMAIN_ID=77 RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROBOT_LOG_DIR=/out/log
(source /opt/ros/jazzy/setup.bash
 timeout 25 fastdds discovery -i 0 -p 11811 > /out/log/server-0.txt 2>&1 &
 timeout 25 fastdds discovery -i 1 -p 11812 > /out/log/server-1.txt 2>&1 &
 wait) &
sleep 2
export ROS_DISCOVERY_SERVER="localhost:11811;localhost:11812"
port=18080
for role in camera perception decision; do
  POD_NAME=$role HEALTH_PORT=$port timeout 20 bash /app/start.sh "${role}_node.py" > "/out/log/$role.txt" 2>&1 &
  port=$((port + 1))
done
sleep 14
python3 - <<'PY'
import glob, json, subprocess, urllib.error, urllib.request

def readyz(port):
    try:
        r = urllib.request.urlopen(f"http://127.0.0.1:{port}/readyz", timeout=3)
        return {"status": r.status, "body": r.read().decode().strip()}
    except urllib.error.HTTPError as e:
        return {"status": e.code, "body": e.read().decode().strip()}
    except OSError as e:
        return {"status": None, "body": str(e)}

def version(pkg):
    p = subprocess.run(["dpkg-query", "-W", "-f", "${Version}", pkg], capture_output=True, text=True)
    return p.stdout.strip() or "not installed"

os_name = next(x.split("=", 1)[1].strip().strip('"') for x in open("/etc/os-release") if x.startswith("PRETTY_NAME="))
result = {"os": os_name,
          "packages": {p: version(p) for p in ("ros-jazzy-ros-base", "ros-jazzy-fastrtps", "ros-jazzy-rclpy",
                                               "python3-numpy")},
          "readyz": {role: readyz(18080 + i) for i, role in enumerate(("camera", "perception", "decision"))}}
json.dump(result, open("/out/partial.json", "w"))
PY
wait
EOF

if command -v docker > /dev/null && docker info > /dev/null 2>&1; then
  docker pull --quiet "$image" > /dev/null
  ref=$(docker image inspect --format '{{index .RepoDigests 0}}' "$image")
  docker run --rm -v "$here/nodes:/app:ro" -v "$work:/out" "$image" bash /out/check.sh
else
  tool=$(command -v apptainer || command -v singularity || true)
  if [[ -z $tool ]]; then
    echo "[image_check] needs Docker, Apptainer or Singularity" >&2
    exit 1
  fi
  export APPTAINER_CACHEDIR=$work/cache SINGULARITY_CACHEDIR=$work/cache APPTAINER_TMPDIR=$work/tmp SINGULARITY_TMPDIR=$work/tmp
  mkdir -p "$work/cache" "$work/tmp"
  ref="docker://$image, pulled $(date -u +%Y-%m-%d)"
  "$tool" -q pull --disable-cache "$work/ros.sif" "docker://$image"
  # In a user namespace the tool needs no setuid helper. The network namespace keeps the ports private.
  unshare --user --map-root-user --net sh -c "
    ip link set lo up &&
    $tool -q build --sandbox '$work/root' '$work/ros.sif' &&
    rm '$work/ros.sif' &&
    $tool -q exec --cleanenv --contain --writable-tmpfs -B '$here/nodes:/app:ro' -B '$work:/out' '$work/root' bash /out/check.sh"
fi

python3 - "$work" "$out" "$ref" "$image" <<'PY'
import json, pathlib, sys
work, out, ref, image = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4]
r = json.loads((work / "partial.json").read_text())
decision = list((work / "log").glob("decision-*.jsonl"))
r["targets"] = sum(line.count('"event": "target"') for f in decision for line in f.read_text().splitlines())
r = {"image": image, "reference": ref, **r}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(r, indent=1) + "\n")
print(json.dumps(r, indent=1))
PY
