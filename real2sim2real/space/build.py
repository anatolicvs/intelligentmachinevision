"""Build the static page of the Space, check it, and push it to the Hugging Face Hub.

    python -m real2sim2real.space.build --out DIR             # build and check only
    python -m real2sim2real.space.build --out DIR --push ID   # then upload to the Space ID
    python -m real2sim2real.space.build --out DIR --no-build --push ID   # upload the page that is already in DIR

playground.sh has one short command for each step.

The page needs no server: MuJoCo WebAssembly and three.js come from npm at pinned versions with checked hashes.
Every number in facts.json is read from real2sim2real/results/.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
import multiprocessing as mp
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
REPO = PKG.parent
LAYOUTS = 30
NPM = {   # package: version, sha512 of the npm registry, files that the page needs
    "@mujoco/mujoco": ("4.0.1", "vLuwD6biiyo2D2LG1fwpwJUfWSDZhBIr6aUd3AuPJR8P7FAIeSHgofGC+0XgIpZ0vYi0EOyju+Kv7zPJepX7wA==",
                       ["mujoco.js", "mujoco.wasm"]),
    "three": ("0.188.0", "GaivmqgAanchd5Jcw3qV2BY6HwWjkJsYDIuG7MHFNAiVFqrJJjgUtZR+wfCNNIfoWb7pFGcI5nywzfeyvCamYg==",
              ["build/three.module.js", "build/three.core.js", "examples/jsm/controls/OrbitControls.js", "LICENSE"]),
}
GITHUB = "https://github.com/anatolicvs/intelligentmachinevision"
HUB = "https://huggingface.co"


def _load(name: str) -> dict:
    return json.loads((PKG / "results" / name).read_text())


def facts() -> dict:
    """All numbers and texts of the app that come from the result files."""
    tidy, g1 = _load("space_tidybot.json")["table"], _load("g1_expert_tabletop_r2s.json")
    truth, video = _load("openarm_benchmark_openarm_truth.json"), _load("openarm_benchmark_video_synthetic.json")
    run, pi = _load("openarm_video_synthetic.json"), _load("r2s_summary.json")["pi05"]
    held, own, slip = tidy[0], video["table"][0], tidy[3]

    def row(name, k, n):
        return {"name": name, "successes": int(k), "episodes": int(n)}

    table, true = 100 * run["table_height_m"], 100 * run["truth"]["table_height_m"]
    policies = {"g1_main": "Unitree G1: put the red tin on the disk", "tidybot_main": "TidyBot: put the red tin on the disk",
                "g1_mip360hold": "Unitree G1: take a candle off a kitchen counter and hold it",
                "tidybot_mip360hold": "TidyBot: take a candle off a kitchen counter and hold it"}
    return {
        "headline": [
            {"value": f"{held['successes']} of {held['episodes']}",
             "text": "new layouts solved by the scripted TidyBot in the scene above, by finger friction alone"},
            {"value": f"{own['successes']} of {own['episodes']}",
             "text": "OpenArm picks in a scene that the pipeline rebuilt from a video"},
            {"value": f"{slip['successes']} of {slip['episodes']}",
             "text": f"layouts solved with slippery fingers (friction {slip['finger_friction']}), as physics demands"},
        ],
        "experts": [row("TidyBot: put the red tin on the disk", held["successes"], held["episodes"]),
                    row("Unitree G1: walk, grasp, carry and place", g1["heldout_seeds"]["successes"],
                        g1["heldout_seeds"]["episodes"]),
                    row("OpenArm: lift the red tin", truth["table"][0]["successes"], truth["table"][0]["episodes"]),
                    row("OpenArm: same task, scene rebuilt from a video", own["successes"], own["episodes"])],
        "friction": [row(str(t["finger_friction"]).replace("upstream 1.0", "1.0 (the robot's own)"), t["successes"], t["episodes"])
                     for t in video["table"]],
        "policies": [row(text, *pi[key]["pooled"]) for key, text in policies.items()],
        "video_scene": (
            "<h3>What the pipeline does with this video</h3><ol><li>It finds where the camera was for each frame.</li>"
            "<li>It adds real units and the up direction with a depth network.</li>"
            "<li>It cuts out each object by its name, for example &quot;red tin&quot;.</li>"
            "<li>It gives each object a closed shape, a mass and a friction.</li>"
            "<li>It places a robot at the table and lets it pick.</li></ol>"
            f"<p>The table came out {table:.1f} cm high. The true height is {true:.0f} cm. We know it because this test video "
            "is rendered. The third scene in the list above is the result.</p>"),
        "links": "<table><tbody>" + "".join(f"<tr><td>{what}</td><td>{where}</td></tr>" for what, where in (
            ("Pipeline, robots and tests", _a(f"{GITHUB}/tree/main/real2sim2real", "real2sim2real on GitHub")),
            ("Check against faked grasps", _a(f"{GITHUB}/blob/main/real2sim2real/core/audit.py", "core/audit.py")),
            ("From a phone video to OpenArm, step by step", _a(f"{GITHUB}/tree/main/real2sim2real/openarm", "openarm")),
            ("TidyBot and G1 scene with episodes", _a(f"{HUB}/datasets/anatolicvs/r2s-tabletop-scene", "r2s-tabletop-scene")),
            ("OpenArm scenes", _a(f"{HUB}/datasets/anatolicvs/openarm-r2s-scenes", "openarm-r2s-scenes")),
            ("Trained policies", ", ".join((_a(f"{HUB}/anatolicvs/pi05-r2s-tidybot-tabletop-lora", "TidyBot"),
                                            _a(f"{HUB}/anatolicvs/pi05-r2s-g1-tabletop-lora", "Unitree G1"),
                                            _a(f"{HUB}/anatolicvs/g1-dex3-walking-policy", "G1 walking")))))) + (
            "</tbody></table><p>All results are from simulation; none come from a physical robot. The scanned objects on the "
            "TidyBot table come from R2S2R by the InSpatio Team (CC BY 4.0). We added collision parts, masses and friction. "
            "The robot models come from MuJoCo Menagerie and Enactic.</p>"),
    }


def _a(url: str, text: str) -> str:
    return f'<a href="{url}">{text}</a>'


def vendor(out: Path) -> None:
    """The two npm packages, refused if the archive does not match its pinned hash."""
    out.mkdir()
    for name, (version, sha, files) in NPM.items():
        url = f"https://registry.npmjs.org/{name}/-/{name.split('/')[-1]}-{version}.tgz"
        data = urllib.request.urlopen(url, timeout=60).read()
        if base64.b64encode(hashlib.sha512(data).digest()).decode() != sha:
            raise ValueError(f"{name} {version}: the hash of the archive is wrong")
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            for f in files:
                blob = tar.extractfile(f"package/{f}").read()
                dest = out / ("three_LICENSE.txt" if f == "LICENSE" else f.split("/")[-1])
                if f.endswith(".wasm"):
                    dest, blob = out / (dest.name + ".gz"), gzip.compress(blob, 9, mtime=0)
                dest.write_bytes(blob)


def _pack(args) -> dict:
    from . import web_data
    name, out = args
    web_data.pack(name, Path(out), LAYOUTS)
    size = sum(p.stat().st_size for p in Path(out).iterdir())
    return {"name": name, "folder": Path(out).name, "mb": round(size / 1e6)}


def build(out: Path) -> Path:
    from . import runner as R
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(HERE / "web", out)
    shutil.copy2(HERE / "card.md", out / "README.md")
    shutil.copy2(REPO / "LICENSE", out / "LICENSE")
    shutil.copy2(PKG / "assets" / "chain.png", out / "chain.png")
    shutil.copy2(input_video(), out / "input.mp4")
    vendor(out / "vendor")
    for s in R.SCENES.values():
        R.scene_dir(s)                      # download once, before the workers start
    with mp.get_context("spawn").Pool(len(R.SCENES)) as pool:
        scenes = pool.map(_pack, [(n, str(out / s.key)) for n, s in R.SCENES.items()], chunksize=1)
    (out / "facts.json").write_text(json.dumps({**facts(), "scenes": scenes}, indent=1) + "\n")
    return out


def input_video() -> Path:
    from . import runner as R
    scene = list(R.SCENES.values())[-1]
    local = os.environ.get("R2S_SPACE_DATA")
    if local:
        return Path(local) / "openarm-r2s-scenes" / "video" / "tabletop_synthetic.mp4"
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(scene.repo, "video/tabletop_synthetic.mp4", repo_type="dataset", revision=scene.revision))


def leaks(out: Path) -> list:
    """The leak rules of tools/hf_backup.py over every text file of the folder."""
    sys.path.insert(0, str(REPO / "tools"))
    import hf_backup
    rules = hf_backup.load_leak_rules()
    found = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.suffix in {".js", ".mjs", ".html", ".css", ".md", ".json", ".txt", ""}:
            found += rules.findings(str(p.relative_to(out)), p.read_text(encoding="utf-8"))
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--push", metavar="SPACE_ID")
    ap.add_argument("--no-build", action="store_true", help="use the page that is already in --out")
    a = ap.parse_args()
    out = a.out if a.no_build else build(a.out)
    found = leaks(out)
    if found:
        print("leak rules refuse the folder:", found[:5])
        return 1
    print(f"{out}: {sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) / 1e6:.1f} MB, no leak found")
    if a.push:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.push, repo_type="space", space_sdk="static", exist_ok=True)
        info = api.upload_folder(repo_id=a.push, repo_type="space", folder_path=out, delete_patterns="*",
                                 commit_message="Update the playground")
        print(info.oid, f"{HUB}/spaces/{a.push}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
