"""Make local copies of the upstream example inputs, so a Slurm job downloads nothing (ours).

Plain words: an input file of cosmos-framework is a JSON file. It names a model mode, a prompt, and
the media files as URLs. This tool replaces each URL by the local copy of the same file.
It stops if a local copy is missing, so a job never downloads without notice.

    python -I integrations/cosmos3/infer_inputs.py --upstream third_party/cosmos-framework/inputs/omni \
        --assets /data/dust/group/it/crystalsfirst/aytac/cosmos/inputs/action --out OUT_DIR \
        action_forward_dynamics_robot action_inverse_dynamics_robot action_policy_robot

Standard library only. The upstream files are not changed.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

PATH_KEYS = ("vision_path", "action_path")
EXTRA_PATH_KEYS = ("golden_action_path",)


def is_url(value: object) -> bool:
    return isinstance(value, str) and value.startswith(("http://", "https://"))


def local_copy(url: str, assets: Path) -> Path:
    """The local file with the base name of the URL. An error if it does not exist."""
    path = assets / Path(urlparse(url).path).name
    if not path.is_file():
        raise FileNotFoundError(f"no local copy of {url}: expected {path}")
    return path.resolve()


def localize(sample: dict, assets: Path) -> dict:
    """Return a copy of one input sample with local paths in place of URLs."""
    result = copy.deepcopy(sample)
    for key in PATH_KEYS:
        if is_url(result.get(key)):
            result[key] = str(local_copy(result[key], assets))
    extra = result.get("extra")
    if isinstance(extra, dict):
        for key in EXTRA_PATH_KEYS:
            if is_url(extra.get(key)):
                extra[key] = str(local_copy(extra[key], assets))
    return result


def remaining_urls(sample: dict) -> list[str]:
    """Every URL that is still in a sample, at any depth."""
    found: list[str] = []

    def walk(value: object) -> None:
        if is_url(value):
            found.append(value)  # type: ignore[arg-type]
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(sample)
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="+", help="names of upstream input files, without .json")
    parser.add_argument("--upstream", type=Path, required=True, help="directory inputs/omni of cosmos-framework")
    parser.add_argument("--assets", type=Path, required=True, help="directory with the local media files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=JSON", help="override one field, for example num_steps=10")
    args = parser.parse_args(argv)

    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        overrides[key] = json.loads(value)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        sample = localize(json.loads((args.upstream / f"{name}.json").read_text()), args.assets)
        sample.update(overrides)
        left = remaining_urls(sample)
        if left:
            print(f"[infer_inputs] {name}: URL without a local copy: {left}", file=sys.stderr)
            return 1
        target = args.out / f"{name}.json"
        target.write_text(json.dumps(sample, indent=2) + "\n")
        print(f"[infer_inputs] {target}: mode {sample.get('model_mode')}, domain {sample.get('domain_name')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
