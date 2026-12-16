#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Start one node of the robot: /app/start.sh camera_node.py
#
# Fast DDS reads the names of the discovery servers one time, at the start of the process. A name that does not
# resolve at that moment leaves the node alone for ever, and the process looks healthy. So check the names first and
# end with an error: then Kubernetes sees the problem and tries again.
for entry in ${ROS_DISCOVERY_SERVER//;/ } ${ROS_STATIC_PEERS//;/ }; do
  host=${entry%%:*}
  if [[ -z $SKIP_NAME_CHECK ]] && ! timeout 5 getent hosts "$host" > /dev/null; then
    echo "the name $host does not resolve" >&2
    exit 1
  fi
done
source "/opt/ros/$ROS_DISTRO/setup.bash"
exec python3 "/app/$1"
