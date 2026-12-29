"""Access gate of the GR00T track: check (and optionally download) the Hugging Face models before any GPU work.

GR00T N1.7 loads its vision-language backbone nvidia/Cosmos-Reason2-2B by name (`model_name` in the config.json of
nvidia/GR00T-N1.7-3B). That repository is gated: each account must accept its terms on the model page. A fine-tune or
an evaluation without that access fails late, after the GPU job has started. This module fails early, with the page
to open, and never accepts any terms itself.

    python -m vla.urdf2vla.gr00t_access              # check only; exit 0 when all models answer, 4 when one does not
    python -m vla.urdf2vla.gr00t_access --download   # check, then download into HF_HOME

The token comes from the environment (HF_TOKEN); the module never prints or writes it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The models of the GR00T track. Revisions: the commits that this lesson used (results/gr00t_access.json).
MODELS: dict[str, str] = {
    "nvidia/GR00T-N1.7-3B": "base model of the fine-tune for two arms (upstream train.py DEFAULT_BASE_MODEL)",
    "nvidia/GR00T-N1.7-DROID": "base model for one arm (upstream train.py SINGLE_ARM_BASE_MODEL)",
    "nvidia/Cosmos-Reason2-2B": "vision-language backbone that GR00T N1.7 loads by name (config.json model_name)",
    "umegan/urdf2vla-franka-gr00t-n1.7": "the Franka checkpoint that upstream trained (19/20 in upstream docs/models.md)",
}


@dataclass
class Access:
    repo: str
    purpose: str
    ok: bool = False
    http: int | None = None
    gated: str | bool | None = None
    license: str | None = None
    sha: str | None = None
    size_gb: float | None = None
    message: str = ""
    files: list[str] = field(default_factory=list)


def explain(repo: str, http: int | None, gated) -> str:
    """The text for one failed check: what happened and what the owner of the account can do."""
    page = f"https://huggingface.co/{repo}"
    if http in (401, 403) or (gated and http != 200):
        return (
            f"{repo}: HTTP {http}. The repository is gated ({gated}). Open {page} with the account of your token, "
            "read the terms and accept them if you agree. This lesson never accepts terms for you."
        )
    if http == 404:
        return f"{repo}: HTTP 404. The name is wrong, or the repository is private for your token."
    if http is None:
        return f"{repo}: no answer from the Hub (network?)."
    return f"{repo}: HTTP {http}."


def check(repo: str, purpose: str, token: str | None) -> Access:
    """Ask the Hub for the model card and for config.json. Both must answer with HTTP 200."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    a = Access(repo=repo, purpose=purpose)
    api = HfApi(token=token)
    try:
        info = api.model_info(repo, files_metadata=True)
        a.gated = info.gated
        card = info.card_data.to_dict() if info.card_data else {}
        a.license = card.get("license_name") or card.get("license")
        a.sha = info.sha
        a.size_gb = round(sum((s.size or 0) for s in info.siblings or []) / 1e9, 2)
        a.files = sorted(s.rfilename for s in info.siblings or [])
    except RepositoryNotFoundError:
        a.http = 404
        a.message = explain(repo, 404, None)
        return a
    except HfHubHTTPError as e:
        a.http = getattr(e.response, "status_code", None)
        a.message = explain(repo, a.http, a.gated)
        return a
    try:
        hf_hub_download(repo, "config.json", token=token)
        a.http, a.ok = 200, True
    except GatedRepoError as e:
        a.http = getattr(e.response, "status_code", 403)
        a.message = explain(repo, a.http, a.gated)
    except HfHubHTTPError as e:
        a.http = getattr(e.response, "status_code", None)
        a.message = explain(repo, a.http, a.gated)
    return a


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--download", action="store_true", help="download every model into HF_HOME after the check")
    p.add_argument("--out", default=str(HERE / "results" / "gr00t_access.json"))
    args = p.parse_args(argv)
    token = os.environ.get("HF_TOKEN")
    rows = [check(repo, why, token) for repo, why in MODELS.items()]
    for r in rows:
        state = "ok" if r.ok else "NO ACCESS"
        print(f"[gr00t_access] {r.repo}: {state} (gated={r.gated}, license={r.license}, {r.size_gb} GB, sha {r.sha})")
        if not r.ok:
            print(f"[gr00t_access]   {r.message}", file=sys.stderr)
    ok = all(r.ok for r in rows)
    paths = {}
    if ok and args.download:
        from huggingface_hub import snapshot_download

        for r in rows:
            paths[r.repo] = snapshot_download(r.repo, revision=r.sha, token=token)
            print(f"[gr00t_access] downloaded {r.repo}@{r.sha[:7]}")
    out = {
        "kind": "urdf2vla_gr00t_access",
        "all_ok": ok,
        "models": [{k: v for k, v in asdict(r).items() if k != "files"} | {"n_files": len(r.files)} for r in rows],
        "downloaded": sorted(paths),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
