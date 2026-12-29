#!/usr/bin/env bash
# Get everything that the cluster needs. No root, nothing goes into the system. Run it again after a change of a .py file.
#
#   bash integrations/gpu_serving_k8s/install.sh
#
# Target: $GPU_SERVING_HOME, default $IMV_DATA/gpu_serving_k8s. It needs Podman, 40 GB of free memory in /dev/shm and
# 12 GB on the disk.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
# shellcheck source=/dev/null
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
home=${GPU_SERVING_HOME:-$IMV_DATA/gpu_serving_k8s}
toolkit=nvcr.io/nvidia/k8s/container-toolkit:v1.20.3
plugin=nvcr.io/nvidia/k8s-device-plugin:v0.20.2
mkdir -p "$home/bin"
# shellcheck source=/dev/null
source "$here/podman.sh"

echo "[install] 1/5 Kubernetes"
bash "$repo/integrations/ros_k8s/install.sh"
bash "$repo/integrations/pipeline_k8s/install.sh"
[[ -f ${PIPELINE_K8S_HOME:-$IMV_DATA/k8s_demo}/pause.tar ]] || bash "$repo/integrations/pipeline_k8s/build_image.sh"

echo "[install] 2/5 the tools of NVIDIA that give a container its GPU"
box=$(pod create --quiet "$toolkit" none)
for file in nvidia-ctk nvidia-cdi-hook nvidia-container-runtime; do
  pod cp "$box:/artifacts/rpm/usr/bin/$file" "$home/bin/$file"
done
pod rm "$box" > /dev/null

echo "[install] 3/5 the device plugin of NVIDIA"
printf 'FROM %s\nUSER 0:0\n' "$plugin" | pod build --quiet --squash-all -t localhost/k8s-device-plugin:v0.20.2 - > /dev/null
rm -f "$home/device-plugin.tar"
pod save --quiet --format docker-archive -o "$home/device-plugin.tar" localhost/k8s-device-plugin:v0.20.2

echo "[install] 4/5 the image with the policy server (10 minutes for the first time)"
# Two steps: the programs change seldom, the code of this folder changes often.
programs=localhost/policy-programs:$(sha256sum "$here/requirements.txt" "$here/Containerfile" | sha256sum | cut -c1-12)
pod image exists "$programs" || pod build --quiet --squash-all --network host --target programs -t "$programs" "$here" > /dev/null
pod build --quiet --build-arg PROGRAMS="$programs" -t localhost/policy:1 "$here" > /dev/null
pod run --rm --network none localhost/policy:1 python -m unittest -q test_server
rm -f "$home/policy.tar"
pod save --quiet --format docker-archive -o "$home/policy.tar" localhost/policy:1
ls -lh "$home"/*.tar

echo "[install] 5/5 both versions of the policy from Hugging Face (2 GB)"
for version in v1 v2; do
  mkdir -p "$home/models/$version"
  for file in config.json model.safetensors policy_preprocessor.json policy_preprocessor_step_3_normalizer_processor.safetensors \
              policy_postprocessor.json policy_postprocessor_step_0_unnormalizer_processor.safetensors; do
    [[ -f $home/models/$version/$file ]] && continue
    curl -sSfL --retry 3 -o "$home/models/$version/$file.part" "https://huggingface.co/anatolicvs/diffusion-pusht/resolve/$version/$file"
    mv "$home/models/$version/$file.part" "$home/models/$version/$file"
  done
done
