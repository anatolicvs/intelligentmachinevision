"""Facts about the Isaac Sim image on NGC, read without a pull (stretch item S2, ours). Standard library only.

It reads JSON documents only: the NGC catalog entry, the image index, the amd64 manifest and the image config of
each tag. It downloads no layer. It also compares the base layer with a public Ubuntu image on Docker Hub, and,
with --base-sif, reads the OS release and the glibc version inside that Ubuntu image.

    pixi run --frozen -e pora python physical_ai/stretch/s2_isaac_sim_image/inspect_meta.py \
        --base-sif "$IMV_DATA/containers/ubuntu_noble-20251013.sif"

Output: results/image_meta.json next to this file. It holds no absolute path.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import re
import subprocess
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
NGC_API = "https://api.ngc.nvidia.com/v2/repos/nvidia/isaac-sim"
REGISTRY = "https://nvcr.io"
REPO = "nvidia/isaac-sim"
HUB = "https://hub.docker.com/v2/repositories/library/ubuntu/tags"
ACCEPT = ", ".join([
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
])
AGENT = {"User-Agent": "imv-inspect-meta/1.0"}


def fetch(url: str, token: str | None = None, accept: str | None = None) -> bytes:
    headers = dict(AGENT)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if accept:
        headers["Accept"] = accept
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
        return response.read()


def catalog() -> dict:
    """The NGC catalog entry: tags, guest pull, and the license statement of the description (as booleans)."""
    entry = json.loads(fetch(NGC_API))
    text = entry.get("description", "")
    license_section = text.split("## License", 1)[1] if "## License" in text else ""
    return {
        "latest_tag": entry.get("latestTag"),
        "tags": entry.get("tags", []),
        "can_guest_pull": entry.get("canGuestPull"),
        "updated": entry.get("updatedDate"),
        "license_url": next(iter(re.findall(r"\((https://www\.nvidia\.com/[^)]*license[^)]*)\)", license_section)),
                            None),
        "license_section_names_pulling": "pulling" in license_section.lower(),
        "license_section_names_using": "using" in license_section.lower(),
        "run_flag_accept_eula_documented": "ACCEPT_EULA=Y" in text,
        "run_flag_privacy_consent_documented": "PRIVACY_CONSENT=Y" in text,
    }


def tag_facts(tag: str) -> dict:
    """Index, amd64 manifest and config of one tag."""
    token = json.loads(fetch(f"{REGISTRY}/proxy_auth?scope=repository:{REPO}:pull"))["token"]
    raw = fetch(f"{REGISTRY}/v2/{REPO}/manifests/{tag}", token, ACCEPT)
    index = json.loads(raw)
    platforms = {m["platform"]["architecture"]: m["digest"] for m in index.get("manifests", [])}
    digest = platforms["amd64"]
    manifest = json.loads(fetch(f"{REGISTRY}/v2/{REPO}/manifests/{digest}", token, ACCEPT))
    config_digest = manifest["config"]["digest"]
    config = json.loads(fetch(f"{REGISTRY}/v2/{REPO}/blobs/{config_digest}", token))
    c = config.get("config", {})
    sizes = [layer["size"] for layer in manifest["layers"]]
    adds = [h["created_by"] for h in config.get("history", []) if "ADD file:" in h.get("created_by", "")]
    env = dict(e.split("=", 1) for e in c.get("Env", []))
    return {
        "index_digest": "sha256:" + hashlib.sha256(raw).hexdigest(),
        "platforms": sorted(platforms),
        "amd64_manifest_digest": digest,
        "config_digest": config_digest,
        "created": config.get("created"),
        "layers": len(sizes),
        "compressed_bytes": sum(sizes),
        "largest_layer_bytes": max(sizes),
        "base_layer_digest": manifest["layers"][0]["digest"],
        "base_layer_bytes": sizes[0],
        "base_add_file": re.findall(r"ADD file:([0-9a-f]+)", adds[0])[0] if adds else None,
        "entrypoint": c.get("Entrypoint"),
        "cmd": c.get("Cmd"),
        "user": c.get("User"),
        "workdir": c.get("WorkingDir"),
        "labels": c.get("Labels"),
        "env": env,
        "env_names_with_eula": sorted(k for k in env if "EULA" in k.upper()),
        "healthcheck_start_period_s": (c.get("Healthcheck") or {}).get("StartPeriod", 0) / 1e9,
    }


def hub_base(tag: str, add_file: str, layer_digest: str) -> dict:
    """The amd64 base layer of ubuntu:<tag> on Docker Hub, compared with the Isaac Sim base layer."""
    images = json.loads(fetch(f"{HUB}/{tag}/images"))
    amd = [im for im in images if im.get("architecture") == "amd64"][0]
    first = next(layer for layer in amd["layers"] if layer.get("digest"))   # skip the empty ARG and LABEL steps
    return {
        "docker_hub_tag": f"ubuntu:{tag}",
        "amd64_digest": amd.get("digest"),
        "layer_digest": first.get("digest"),
        "layer_bytes": first.get("size"),
        "same_layer_digest": first.get("digest") == layer_digest,
        "same_add_file": add_file is not None and add_file in first.get("instruction", ""),
    }


def base_inside(sif: pathlib.Path) -> dict:
    """OS release and glibc inside the Ubuntu image (singularity exec; the image is public, no license gate)."""
    cmd = ["singularity", "exec", "--cleanenv", str(sif), "sh", "-c",
           ". /etc/os-release; echo \"$PRETTY_NAME\"; ldd --version | head -n 1"]
    lines = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=300).stdout.splitlines()
    glibc = re.findall(r"(\d+\.\d+)\s*$", lines[1])
    return {"sif": sif.name, "os": lines[0], "ldd": lines[1], "glibc": glibc[0] if glibc else None}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tags", nargs="+", default=["6.2.0", "6.2.0.1"])
    p.add_argument("--base-tag", default="noble-20251013", help="Docker Hub ubuntu tag to compare")
    p.add_argument("--base-sif", type=pathlib.Path, default=None, help="Singularity image of that Ubuntu tag")
    p.add_argument("--out", type=pathlib.Path, default=HERE / "results" / "image_meta.json")
    args = p.parse_args()

    record = {"read_on": datetime.date.today().isoformat(), "repository": f"nvcr.io/{REPO}",
              "catalog": catalog(), "tags": {t: tag_facts(t) for t in args.tags}}
    first = record["tags"][args.tags[0]]
    record["base"] = hub_base(args.base_tag, first["base_add_file"], first["base_layer_digest"])
    record["base"]["same_in_all_tags"] = len({t["base_layer_digest"] for t in record["tags"].values()}) == 1
    if args.base_sif:
        record["base"]["inside"] = base_inside(args.base_sif)
    record["host_glibc"] = os.confstr("CS_GNU_LIBC_VERSION").split()[-1]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {args.out.relative_to(HERE)}")


if __name__ == "__main__":
    main()
