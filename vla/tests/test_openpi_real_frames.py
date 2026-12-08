"""Tests of the two fetch tools of lesson D: vla/tools/openpi_real_frames.py and vla/tools/openpi_fetch_ffmpeg.py.

The first group needs nothing but the standard library. The second group reads the downloaded DROID sample and the
openpi environment; pytest skips it where they are missing (for example in the default pixi environment).
Run from the repository root:
  pixi run --frozen python -m pytest -q vla/tests/test_openpi_real_frames.py                                  # first group
  $IMV_DATA/openpi/venv/bin/python -m pytest -q -p no:cacheprovider vla/tests/test_openpi_real_frames.py
"""

import importlib.util
import io
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pytest

VLA = Path(__file__).resolve().parents[1]
SAMPLE = Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser() / "openpi" / "droid_sample"


def load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, VLA / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


real = load_tool("openpi_real_frames")
ffmpeg = load_tool("openpi_fetch_ffmpeg")


# ---- group 1: no data, no network
def test_episode_paths_follow_the_lerobot_v21_layout():
    paths = real.episode_paths(1012)
    assert paths["data"] == "data/chunk-001/episode_001012.parquet"
    assert paths["exterior"] == "videos/chunk-001/observation.images.exterior_1_left/episode_001012.mp4"
    assert paths["wrist"] == "videos/chunk-001/observation.images.wrist_left/episode_001012.mp4"
    assert len(real.CANDIDATES) == 84 and real.CANDIDATES[0] == 0 and real.CANDIDATES[-1] == 996


def test_select_reason_names_why_an_episode_is_left_out():
    good = {"instruction": "Open the drawer", "successful": True, "frames": 120}
    assert real.select_reason(good, 60) is None
    assert real.select_reason({**good, "instruction": ""}, 60) == "no instruction"
    assert real.select_reason({**good, "successful": False}, 60) == "not marked successful"
    assert real.select_reason({**good, "frames": 59}, 60) == "fewer than 60 frames"


def test_file_hashes_are_sha256_and_the_git_blob_sha1(tmp_path):
    path = tmp_path / "x.txt"
    path.write_bytes(b"hello\n")
    sha256, sha1 = real.file_hashes(path)
    assert sha256 == "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"
    assert sha1 == "ce013625030ba8dba906f756967f9e9ca394464a"   # `git hash-object` of a file with the text "hello"


def member(name: str, kind: bytes = tarfile.REGTYPE, link: str = "") -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type, info.linkname = kind, link
    return info


def test_only_ffmpeg_libraries_and_the_license_leave_the_archive():
    top = "ffmpeg-n7.1.5-linux64-lgpl-shared-7.1"
    assert ffmpeg.wanted(member(f"{top}/lib/libavutil.so.59.39.100")) == "libavutil.so.59.39.100"
    assert ffmpeg.wanted(member(f"{top}/lib/libavutil.so.59", tarfile.SYMTYPE, "libavutil.so.59.39.100")) == "libavutil.so.59"
    assert ffmpeg.wanted(member(f"{top}/LICENSE.txt")) == "LICENSE.txt"
    for bad in (member(f"{top}/bin/ffmpeg"), member(f"{top}/lib/pkgconfig/libavutil.pc"), member(f"{top}/lib/libx264.so.164"),
                member(f"{top}/lib/libavutil.so.59", tarfile.SYMTYPE, "/etc/passwd"),
                member(f"{top}/lib/libavutil.so.59", tarfile.SYMTYPE, "../../outside/libavutil.so.59"),
                member(f"{top}/lib/../../libavutil.so.59"), member("../lib/libavutil.so.59"),
                member(f"{top}/lib/libavutil.so.59", tarfile.DIRTYPE), member(f"{top}/include/libavutil/avutil.h")):
        assert ffmpeg.wanted(bad) is None, bad.name


def test_unpack_writes_only_into_the_target_directory(tmp_path):
    top = "build"
    archive = tmp_path / "build.tar.xz"
    with tarfile.open(archive, "w:xz") as tar:
        def add(name: str, data: bytes = b"\x7fELF"):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        soname = {"libavutil": "59", "libavcodec": "61", "libavformat": "61", "libavdevice": "61", "libavfilter": "10",
                  "libswscale": "8", "libswresample": "5"}
        for lib, major in soname.items():
            add(f"{top}/lib/{lib}.so.{major}.1.100")
            tar.addfile(member(f"{top}/lib/{lib}.so.{major}", tarfile.SYMTYPE, f"{lib}.so.{major}.1.100"))
        add(f"{top}/LICENSE.txt", b"LGPL")
        add(f"{top}/bin/ffmpeg")
        add("../escaped.txt", b"no")
        tar.addfile(member(f"{top}/lib/libavutil.so", tarfile.SYMTYPE, "/etc/passwd"))
    lib = tmp_path / "target" / "lib"
    assert ffmpeg.missing(lib) == list(ffmpeg.NEEDED_FFMPEG_7)
    names = ffmpeg.unpack(archive, lib)
    assert len(names) == 15 and "LICENSE.txt" in names and ffmpeg.missing(lib) == []
    assert sorted(p.name for p in lib.iterdir()) == names
    assert not (tmp_path / "escaped.txt").exists() and not (tmp_path / "target" / "escaped.txt").exists()
    assert (lib / "libavutil.so.59").is_symlink() and (lib / "libavutil.so.59").resolve().parent == lib.resolve()
    assert ffmpeg.unpack(archive, lib) == names                 # a second run replaces the files


# ---- group 2: the openpi environment and the downloaded sample
def needed(path: Path) -> list[str]:
    out = subprocess.run(["readelf", "-d", str(path)], capture_output=True, text=True, check=True).stdout
    return [line.split("[")[1].split("]")[0] for line in out.splitlines() if "(NEEDED)" in line]


def test_torchcodec_asks_for_the_names_that_the_tool_provides():
    spec = importlib.util.find_spec("torchcodec")               # finds the package without loading FFmpeg
    if spec is None or shutil.which("readelf") is None:
        pytest.skip("needs torchcodec (openpi environment) and readelf")
    decoder = Path(spec.origin).parent / "libtorchcodec_decoder7.so"
    asked = [n for n in needed(decoder) if n.startswith(("libav", "libsw"))]
    assert sorted(asked) == sorted(ffmpeg.NEEDED_FFMPEG_7)
    majors = sorted(int(p.stem[-1]) for p in decoder.parent.glob("libtorchcodec_decoder*.so"))
    assert majors == [4, 5, 6, 7]                                # torchcodec 0.4.0: FFmpeg 4 to 7, nothing newer


def test_the_installed_ffmpeg_libraries_need_only_the_system_and_each_other():
    lib = Path(ffmpeg.ROOT) / "lib"
    if ffmpeg.missing(lib) or shutil.which("readelf") is None:
        pytest.skip("needs the FFmpeg directory of openpi_fetch_ffmpeg.py and readelf")
    system = {"libc.so.6", "libm.so.6", "libdl.so.2", "libpthread.so.0", "librt.so.1", "libmvec.so.1", "libgcc_s.so.1",
              "ld-linux-x86-64.so.2"}
    for name in ffmpeg.NEEDED_FFMPEG_7:
        other = set(needed(lib / name)) - system - set(ffmpeg.NEEDED_FFMPEG_7)
        assert not other, f"{name} needs {other}"
    assert all(ffmpeg.LIBRARY.match(p.name) or p.name == "LICENSE.txt" for p in lib.iterdir())   # FFmpeg libraries only


@pytest.fixture(scope="module")
def manifest():
    pytest.importorskip("pyarrow")
    path = SAMPLE / "_fetch_manifest.json"
    if not path.exists():
        pytest.skip("needs the DROID sample: openpi_real_frames.py --fetch")
    return json.loads(path.read_text())


def test_sample_has_enough_episodes_with_an_instruction(manifest):
    assert manifest["repo_id"] == real.REPO_ID and manifest["revision"] == real.REVISION
    assert len(manifest["episodes"]) >= 20
    assert all(e["instruction"] and e["frames"] >= 60 for e in manifest["episodes"])
    assert manifest["bytes"] < 20e9
    assert all((SAMPLE / relative).stat().st_size == info["size"] for relative, info in manifest["files"].items())


def test_the_action_of_the_policy_is_joint_velocity_and_the_dataset_action_column_is_not(manifest):
    episode = real.read_episode(SAMPLE, manifest["episodes"][0]["episode"])
    assert episode["actions"].shape == (episode["frames"], 8)
    assert episode["joint_position"].shape == (episode["frames"], 7) and episode["gripper_position"].shape == (episode["frames"],)
    # The 8-value column `action` of this dataset is [joint position, gripper position]: not what pi05_droid predicts.
    assert np.abs(episode["dataset_action_column"][:, :7] - episode["joint_position_action"]).max() == 0.0
    assert np.abs(episode["dataset_action_column"][:, :7] - episode["actions"][:, :7]).max() > 0.5
    assert np.abs(episode["actions"][:, :7]).max() <= 1.0 + 1e-6     # joint velocity commands lie in -1..1
    assert 0.0 <= episode["actions"][:, 7].min() and episode["actions"][:, 7].max() <= 1.0 + 1e-6
    # The velocity command points where the joints go: positive correlation with the next change of the joint angles.
    step = np.diff(episode["joint_position"], axis=0)
    corr = [np.corrcoef(step[:, j], episode["actions"][:-1, j])[0, 1] for j in range(7)]
    assert min(corr) > 0.3 and np.median(corr) > 0.8


def test_each_video_has_one_frame_for_each_row(manifest):
    pytest.importorskip("av")
    first = manifest["episodes"][0]
    paths = real.episode_paths(first["episode"])
    for key in ("exterior", "wrist"):
        frames, count = real.decode_frames(SAMPLE / paths[key], [0, first["frames"] - 1])
        assert count == first["frames"] and sorted(frames) == [0, first["frames"] - 1]
        assert frames[0].shape == (180, 320, 3) and frames[0].dtype == np.uint8 and frames[0].std() > 5.0
