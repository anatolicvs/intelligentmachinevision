#!/usr/bin/env bash
# Install the overlay of integrations/policy_api (ours) for the vLLM release image.
#
#   VLLM_IMAGE=/path/vllm-openai-v0.35.0-x86_64.sif bash integrations/policy_api/install_overlay.sh          # from the lock
#   VLLM_IMAGE=/path/vllm-openai-v0.35.0-x86_64.sif bash integrations/policy_api/install_overlay.sh --lock   # solve again
#
# The image holds vLLM, PyTorch and transformers. The project also needs Ray Serve, PEFT, PyAV and the notebook
# tools. This script lists the image's packages (env/image_freeze.txt), solves env/overlay.in with those
# versions as constraints (env/overlay.lock.txt), and installs only the packages that the image lacks into
# $POLICY_API_ROOT/overlay. Jobs put that folder on PYTHONPATH, so no package of the image changes.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
# shellcheck source=/dev/null
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
: "${VLLM_IMAGE:?set VLLM_IMAGE to the .sif file}"
root=${POLICY_API_ROOT:-$IMV_DATA/policy_api}
overlay=$root/overlay
mkdir -p "$root"
root_real=$(readlink -f "$root")     # the container needs its own bind when this folder is outside $IMV_DATA
export UV_CACHE_DIR=${UV_CACHE_DIR:-$IMV_DATA/uv_cache}
UV=(env -u PYTHONPATH PYTHONNOUSERSITE=1 pixi exec uv)
run() { singularity exec --cleanenv --env PYTHONNOUSERSITE=1 --bind "$IMV_DATA" --bind "$root_real" --bind "$repo" "$VLLM_IMAGE" "$@"; }

pyver=$(run python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
run python3 -c '
import importlib.metadata as m
seen = {}
for d in m.distributions():
    n = d.metadata["Name"]
    if n and n.lower() not in seen:
        seen[n.lower()] = f"{n}=={d.version}"
print("\n".join(sorted(seen.values(), key=str.lower)))' > "$here/env/image_freeze.txt"
echo "[overlay] image python $pyver, $(wc -l < "$here/env/image_freeze.txt") packages"
# Constraints for the solver: the image's versions. Local tags go (torch==2.14.0+cu132 -> torch==2.14.0), since
# an index has no local versions. The CUDA wheels (nvidia-*, cuda-*, triton) and packages that exist only with a local
# tag stay out: the image pins them differently from the index, and the overlay never installs them anyway.
python3 - "$here/env/image_freeze.txt" > "$root/overlay_constraints.txt" <<'PY'
import sys
for l in open(sys.argv[1]):
    name, ver = l.strip().split("==")
    low = name.lower()
    if low.startswith(("nvidia-", "cuda-", "triton", "flashinfer-jit-cache")) or low in ("python-apt", "deep-ep", "deep_ep"):
        continue
    if "+" in ver and not low.startswith("torch"):
        continue
    print(f"{name}=={ver.split('+')[0]}")
PY
if [[ ${1:-} == --lock || ! -f $here/env/overlay.lock.txt ]]; then
  "${UV[@]}" pip compile --quiet --python-version "$pyver" --python-platform x86_64-manylinux_2_34 --no-header \
      --no-annotate -c "$root/overlay_constraints.txt" "$here/env/overlay.in" -o "$here/env/overlay.lock.txt"
  echo "[overlay] solved env/overlay.lock.txt"
fi
# The overlay gets only the packages that the image lacks by name. A package of the image always wins.
python3 - "$here/env/image_freeze.txt" "$here/env/overlay.lock.txt" > "$root/overlay_missing.txt" <<'PY'
import re, sys
norm = lambda s: re.sub(r"[-_.]+", "-", s.lower())
have = {norm(l.split("==")[0]) for l in open(sys.argv[1]) if "==" in l}
for l in open(sys.argv[2]):
    l = l.strip()
    if "==" in l and not l.startswith("#"):
        name = re.sub(r"\[.*\]", "", l.split("==")[0])
        if norm(name) not in have:
            print(l)
PY
echo "[overlay] missing: $(tr '\n' ' ' < "$root/overlay_missing.txt")"
# Build next to the live overlay and swap at the end, so a running job keeps a complete overlay.
new=$overlay.new.$$
rm -rf "$new"
"${UV[@]}" pip install --quiet --target "$new" --no-deps --python-version "$pyver" \
    --python-platform x86_64-manylinux_2_34 -r "$root/overlay_missing.txt"
run env PYTHONPATH="$new" python3 -c '
import vllm, ray, ray.serve, torch, transformers, peft, av, nbclient
print("[overlay] vllm", vllm.__version__, "ray", ray.__version__, "torch", torch.__version__,
      "transformers", transformers.__version__, "peft", peft.__version__, "av", av.__version__)'
rm -rf "$overlay.prev"
[[ -d $overlay ]] && mv "$overlay" "$overlay.prev"
mv "$new" "$overlay"
echo "[overlay] installed $overlay"
