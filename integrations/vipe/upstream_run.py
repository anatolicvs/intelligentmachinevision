"""Run the real ViPE on one sample video in several settings. Needs the upstream environment and a GPU.

    $PY -m integrations.vipe.upstream_run --vipe-src SRC --out RUN prefetch     # login node: weights only
    $PY -m integrations.vipe.upstream_run --vipe-src SRC --out RUN all          # GPU job: every setting
    $PY -m integrations.vipe.upstream_run --vipe-src SRC --out RUN one NAME     # GPU job: one setting

SRC is a copy of the pinned upstream commit with run.py and the installed package. slurms/vipe_upstream.sh calls
this file. Each setting writes the upstream output folders (pose/, intrinsics/, vipe/, depth/) into RUN/NAME and
a small RUN/NAME/run.json with the wall time and the exit code.

Every weight file of these settings has a permissive license: GeoCalib (Apache-2.0), Grounding DINO
(Apache-2.0), BERT (Apache-2.0), SAM ViT-B (Apache-2.0), DeAOT (BSD-3-Clause), DROID-SLAM (BSD-3-Clause),
MoGe-2 ViT-L (MIT), Video Depth Anything Small (Apache-2.0), Prior Depth Anything small (Apache-2.0).
The default dense-depth setting of ViPE needs UniDepth-L and Depth Anything V2 Base. Their weights carry
CC BY-NC 4.0. This file does not download them. The setting "dense" therefore changes two things against
the default, and says so in its run.json (the same holds for "dense_robotmask"):
  - the metric model of the depth alignment is MoGe-2, not UniDepth-L;
  - Prior Depth Anything runs with its small models, not the base models (patched at run time, the
    submodule stays unchanged).
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

VIDEO = "assets/examples/DynamicRobot.mp4"
DEFAULT_PHRASES = ["person", "animal", "vehicle", "ball", "balloon", "gun", "pet", "car", "bus"]

POSE_ONLY = ["pipeline=pose_only", "pipeline.output.save_slam_map=true"]
SETTINGS: dict[str, dict] = {
    "base": {"video": "forward", "overrides": POSE_ONLY},
    "nomask": {"video": "forward", "overrides": POSE_ONLY + ["pipeline.init.instance=null"]},
    "robotmask": {
        "video": "forward",
        "overrides": POSE_ONLY + ["pipeline.init.instance.phrases=[" + ",".join(DEFAULT_PHRASES + ["robot", "box"]) + "]"],
    },
    "noprior": {"video": "forward", "overrides": POSE_ONLY + ["pipeline.slam.keyframe_depth=null"]},
    "fixedK": {"video": "forward", "overrides": POSE_ONLY + ["pipeline.slam.optimize_intrinsics=false"]},
    "base_rev": {"video": "reversed", "overrides": POSE_ONLY},
    "nomask_rev": {"video": "reversed", "overrides": POSE_ONLY + ["pipeline.init.instance=null"]},
    "robotmask_rev": {
        "video": "reversed",
        "overrides": POSE_ONLY + ["pipeline.init.instance.phrases=[" + ",".join(DEFAULT_PHRASES + ["robot", "box"]) + "]"],
    },
    "dense": {
        "video": "forward",
        "small_priorda": True,
        "overrides": [
            "pipeline=default",
            "pipeline.slam.keyframe_depth=moge2-l",
            "pipeline.post.depth_align_model=adaptive_moge2-l_svda",
            "pipeline.output.save_artifacts=true",
            "pipeline.output.save_slam_map=true",
            "pipeline.output.save_viz=false",
        ],
    },
    "dense_robotmask": {
        "video": "forward",
        "small_priorda": True,
        "overrides": [
            "pipeline=default",
            "pipeline.init.instance.phrases=[" + ",".join(DEFAULT_PHRASES + ["robot", "box"]) + "]",
            "pipeline.slam.keyframe_depth=moge2-l",
            "pipeline.post.depth_align_model=adaptive_moge2-l_svda",
            "pipeline.output.save_artifacts=true",
            "pipeline.output.save_slam_map=true",
            "pipeline.output.save_viz=false",
        ],
    },
}


def reversed_video(src: Path, dst: Path) -> None:
    """Write the frames of src in reverse order, same frame rate (for the shuttle test of the paper)."""
    import imageio.v2 as imageio

    reader = imageio.get_reader(src, "ffmpeg")
    fps = reader.get_meta_data().get("fps", 24)
    frames = [frame for frame in reader]
    reader.close()
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(dst, "ffmpeg", fps=fps, codec="libx264", quality=9, macro_block_size=8)
    for frame in frames[::-1]:
        writer.append_data(frame)
    writer.close()


def prefetch() -> None:
    """Download the permissive weights into TORCH_HOME and HF_HOME, at the paths that the upstream code reads."""
    import gdown
    import torch
    from huggingface_hub import hf_hub_download

    hub = Path(torch.hub.get_dir())
    files = {
        hub / "droid_slam" / "droid.pth": ("gdown", "1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh"),
        hub / "aot" / "R50_DeAOTL_PRE_YTB_DAV.pth": ("gdown", "1QoChMkTVxdYZ_eBlZhK2acq9KMQZccPJ"),
        hub / "sam" / "sam_vit_b_01ec64.pth": ("url", "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"),
    }
    for path, (kind, key) in files.items():
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "gdown":
            gdown.download(id=key, output=str(path))
        else:
            torch.hub.download_url_to_file(key, str(path))
    torch.hub.load_state_dict_from_url(
        "https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar",
        str(hub / "geocalib"),
        map_location="cpu",
        file_name="pinhole.tar",
    )
    for url in (
        "https://huggingface.co/ShilongLiu/GroundingDINO/resolve/main/groundingdino_swint_ogc.pth",
        "https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth",
    ):
        torch.hub.load_state_dict_from_url(url, map_location="cpu")
    hf_hub_download(repo_id="Ruicheng/moge-2-vitl", filename="model.pt")
    for name in ("depth_anything_v2_vits.pth", "prior_depth_anything_vits.pth"):
        hf_hub_download(repo_id="Rain729/Prior-Depth-Anything", filename=name)
    from transformers import AutoTokenizer, BertModel

    AutoTokenizer.from_pretrained("bert-base-uncased")
    BertModel.from_pretrained("bert-base-uncased")


def _patch_small_priorda() -> None:
    from vipe.priors.depth import priorda
    from vipe.priors.depth.priorda.priorda import PriorDepthAnything

    def small_init(self) -> None:
        super(priorda.PriorDAModel, self).__init__()
        self.model = PriorDepthAnything(device="cuda", frozen_model_size="vits", conditioned_model_size="vits")

    priorda.PriorDAModel.__init__ = small_init


def run_setting(src: Path, out: Path, name: str) -> dict:
    """Run one setting in a child process, so that each setting starts with a clean GPU and clean caches."""
    spec = SETTINGS[name]
    video = src / VIDEO if spec["video"] == "forward" else out / "inputs" / "DynamicRobot_rev.mp4"
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    args = [f"streams.base_path={video}", f"pipeline.output.path={folder}"] + spec["overrides"]
    cmd = [sys.executable, "-m", "integrations.vipe.upstream_run", "--vipe-src", str(src), "--out", str(out), "child", name, *args]
    start = time.time()
    with open(folder / "run.log", "w") as log:
        code = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    record = {
        "name": name,
        "video": spec["video"],
        "overrides": spec["overrides"],
        "small_priorda": bool(spec.get("small_priorda", False)),
        "slurm_job": os.environ.get("SLURM_JOB_ID", "local"),
        "exit_code": code,
        "seconds": round(time.time() - start, 1),
    }
    (folder / "run.json").write_text(json.dumps(record, indent=2))
    return record


def child(src: Path, name: str, hydra_args: list[str]) -> None:
    if SETTINGS[name].get("small_priorda"):
        _patch_small_priorda()
    sys.argv = [str(src / "run.py"), *hydra_args]
    runpy.run_path(str(src / "run.py"), run_name="__main__")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vipe-src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("command", choices=["prefetch", "all", "one", "child"])
    parser.add_argument("rest", nargs=argparse.REMAINDER)
    a = parser.parse_args(argv)
    if a.command == "prefetch":
        prefetch()
        return 0
    if a.command == "child":
        child(a.vipe_src, a.rest[0], a.rest[1:])
        return 0
    a.out.mkdir(parents=True, exist_ok=True)
    rev = a.out / "inputs" / "DynamicRobot_rev.mp4"
    if not rev.exists():
        reversed_video(a.vipe_src / VIDEO, rev)
    names = list(SETTINGS) if a.command == "all" else a.rest
    records = [run_setting(a.vipe_src, a.out, n) for n in names]
    for r in records:
        print(f"{r['name']:>14}: exit {r['exit_code']}, {r['seconds']} s", flush=True)
    return 0 if all(r["exit_code"] == 0 for r in records) else 1


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.exit(main())
