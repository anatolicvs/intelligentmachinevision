# Podman without root, for install.sh and box.sh. Defines `pod` and $store. $store/cdi holds the list of the GPUs.
store=${IMAGE_STORE:-/dev/shm/gpu_serving_images_$(id -u)}      # Podman cannot keep its layers on a network disk
mkdir -p "$store/tmp" "$store/cdi"
# Podman keeps its state in the login folder /run/user/ID. That folder disappears when the last login on a node ends,
# also while a job runs. A folder of its own stays.
export XDG_RUNTIME_DIR=$store/state; mkdir -p -m 700 "$XDG_RUNTIME_DIR"
# One user ID is enough: the build gives every file of an image to root.
pod() { TMPDIR=$store/tmp podman --log-level error --cgroup-manager cgroupfs --cdi-spec-dir "$store/cdi" --root "$store/store" --runroot "$store/run" \
  --storage-driver overlay --storage-opt overlay.ignore_chown_errors=true "$@"; }
