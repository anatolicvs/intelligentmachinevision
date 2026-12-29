"""Check access to the two gated Hub repositories and the local files before a GPU run.

    python -m vla.flux3_action.preflight            # Hub access and local files
    python -m vla.flux3_action.preflight --offline  # local files only (jobs without internet)

Exit status: 0 ready; 3 a gated repository is closed for this token; 4 local files missing or wrong;
5 no token. The token comes from HF_TOKEN at run time and is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from vla.flux3_action import pins

# One small file of each repository at the pinned revision. The base revision has no root config.json.
PROBES = {
    pins.DROID_REPO: (pins.DROID_REVISION, "config.json"),
    pins.BASE_REPO: (pins.BASE_REVISION, "text_encoder/config.json"),
}


def hub_access() -> dict[str, str]:
    """``{repo: "open" | "closed (HTTP 403)" | ...}`` from one metadata request per repository."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    out = {}
    for repo, (rev, filename) in PROBES.items():
        try:
            get_hf_file_metadata(hf_hub_url(repo, filename, revision=rev))
            out[repo] = "open"
        except GatedRepoError:
            out[repo] = "closed (HTTP 403: accept the license on the Hub with this account)"
        except RepositoryNotFoundError:
            out[repo] = "not found (HTTP 401/404: check the token)"
        except HfHubHTTPError as e:
            out[repo] = f"error ({type(e).__name__})"
    return out


def local_files() -> dict[str, bool]:
    need = {f"droid/{v}": pins.HUB_DIR / s["subfolder"] / "model.safetensors" for v, s in pins.VARIANTS.items()}
    need["base/video_vae"] = pins.BASE_DIR / "video_vae.safetensors"
    need["base/text_encoder"] = pins.BASE_DIR / "text_encoder" / "model.safetensors.index.json"
    return {k: p.exists() for k, p in need.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="skip the Hub requests")
    ap.add_argument("--require", nargs="*", default=None,
                    help="local items that must exist (default: all); for example droid/root base/video_vae")
    args = ap.parse_args(argv)
    report: dict = {}
    status = 0
    if not args.offline:
        if not os.environ.get("HF_TOKEN"):
            print("[preflight] HF_TOKEN is not set: source the token file before this call", file=sys.stderr)
            return 5
        report["hub"] = hub_access()
        closed = [r for r, s in report["hub"].items() if s != "open"]
        for repo in closed:
            print(f"[preflight] {repo} is still closed for this token: {report['hub'][repo]}", file=sys.stderr)
        if closed:
            status = 3
    report["local"] = local_files()
    need = args.require if args.require is not None else list(report["local"])
    missing = [k for k in need if not report["local"].get(k, False)]
    if missing and status == 0:
        print(f"[preflight] local files missing: {missing}; run python -m vla.flux3_action.fetch", file=sys.stderr)
        status = 4
    print(json.dumps(report, indent=1))
    print("[preflight] ready" if status == 0 else f"[preflight] stop (exit {status})")
    return status


if __name__ == "__main__":
    sys.exit(main())
