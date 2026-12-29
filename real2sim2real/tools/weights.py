"""Find trained weights: on this computer, else in their public repository on the Hugging Face Hub, else name the training script.

    python -m real2sim2real.tools.weights PATH      # prints PATH; one line before it says which of the three happened

PATH is a file or folder below $IMV_DATA, for example $IMV_DATA/openpi/r2s/checkpoints/pi05_r2s_tidybot_lora/main_seed0/9999.
Each repository holds backup.json: the folder that it copies, and the size and SHA-256 of every file. A fetched file with
another SHA-256 stops the program. No training starts from here: the last case only names the script.
"""
import fnmatch
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

DATA = Path(os.environ.get("IMV_DATA", Path.home() / "imv_data"))
PUBLISHED = {   # start of the path below $IMV_DATA -> (public repository, script that trains these weights)
    "openpi/r2s/checkpoints/pi05_r2s_tidybot_lora/main_seed": ("anatolicvs/pi05-r2s-tidybot-tabletop-lora", "real2sim2real/slurms/r2s_pi05.sh"),
    "openpi/r2s/checkpoints/pi05_r2s_tidybot_lora/relook_seed": ("anatolicvs/pi05-r2s-tidybot-relook-lora", "real2sim2real/slurms/r2s_pi05.sh"),
    "openpi/r2s/checkpoints/pi05_r2s_tidybot_lora/phone_": ("anatolicvs/pi05-r2s-tidybot-phone-table-lora", "real2sim2real/slurms/r2s_pi05.sh"),
    "openpi/r2s/checkpoints/pi05_r2s_g1_lora/main_seed": ("anatolicvs/pi05-r2s-g1-tabletop-lora", "real2sim2real/slurms/r2s_pi05.sh"),
    "real2sim2real/g1_loco": ("anatolicvs/g1-dex3-walking-policy", "real2sim2real/slurms/r2s_g1_loco.sh"),
    "hf_staging/r2s-synthetic-tabletop-splat": ("anatolicvs/r2s-synthetic-tabletop-splat", "real2sim2real/slurms/real2sim2real.sh"),
}


def find(path) -> Path:
    path = Path(path)
    if path.exists():
        print(f"[weights] on this computer: {path}", file=sys.stderr)
        return path
    known = [v for start, v in PUBLISHED.items() if fnmatch.fnmatch(path.as_posix(), f"{DATA.as_posix()}/{start}*")]
    if not known:
        sys.exit(f"[weights] {path} is not on this computer, and this folder publishes no weights for that path.")
    repo, script = known[0]
    commit = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/revision/main", timeout=60))["sha"]
    backup = json.load(urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/{commit}/backup.json", timeout=60))
    source = Path(backup["source"].replace("$IMV_DATA", str(DATA)))
    inside = path.relative_to(source).as_posix()
    files = {name: f for name, f in backup["files"].items() if name == inside or name.startswith(inside + "/")}
    if not files:
        sys.exit(f"[weights] {path} is not on this computer and not in {repo}. This script trains it: {script}")
    for name, want in files.items():
        target, sha = source / name, hashlib.sha256()
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/{commit}/{name}", timeout=600) as r, open(f"{target}.part", "wb") as f:
            while block := r.read(1 << 24):
                f.write(block)
                sha.update(block)
        if sha.hexdigest() != want["sha256"]:
            sys.exit(f"[weights] {name} of {repo} has another SHA-256 than backup.json says.")
        os.replace(f"{target}.part", target)
    size = sum(f["size"] for f in files.values()) / 1e9
    print(f"[weights] fetched from the Hub: {repo} at {commit[:12]}, {len(files)} file{'s' * (len(files) != 1)}, {size:.1f} GB, each SHA-256 equal to backup.json", file=sys.stderr)
    return path


if __name__ == "__main__":
    print(find(sys.argv[1]))
