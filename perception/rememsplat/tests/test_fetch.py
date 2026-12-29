"""The range reader against a zip file in memory. No network."""

import io
import zipfile

import numpy as np
import pytest

from perception.rememsplat import fetch as F


@pytest.fixture()
def archive():
    rng = np.random.default_rng(0)
    files = {f"env/Data_easy/P000/image_lcam_front/{i:06d}_lcam_front.png": rng.bytes(5000 + i) for i in range(9)}
    files["env/Data_easy/P010/image_lcam_front/000000_lcam_front.png"] = b"other"
    files["env/Data_easy/P000/pose_lcam_front.txt"] = b"1 2 3 0 0 0 1\n" * 900
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, (name, data) in enumerate(files.items()):
            z.writestr(name, data, zipfile.ZIP_DEFLATED if k % 2 else zipfile.ZIP_STORED)
    raw = buf.getvalue()
    return raw, files, lambda a, b: raw[a:min(b, len(raw))]


def test_directory_and_members(archive):
    raw, files, read = archive
    with zipfile.ZipFile(io.BufferedReader(F.RemoteFile(read, len(raw), block=777))) as z:
        infos = {i.filename: i for i in z.infolist()}
    assert set(infos) == set(files)
    for name, data in files.items():
        assert F.member(read, infos[name]) == data


def test_a_changed_byte_is_found(archive):
    raw, files, _ = archive
    name = next(iter(files))
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        info = z.getinfo(name)
    bad = bytearray(raw)
    bad[info.header_offset + 2000] ^= 1
    with pytest.raises(OSError, match="CRC"):
        F.member(lambda a, b: bytes(bad[a:b]), info)


def test_wanted_pictures(archive):
    names = list(archive[1])
    got, pose = F.wanted(names, "env/Data_easy/P000", 2, 3)
    assert [int(g.split("/")[-1][:6]) for g in got] == [0, 4, 8]
    assert pose == "P000/pose_lcam_front.txt"
    with pytest.raises(FileNotFoundError):
        F.wanted(names, "env/Data_easy/P001", 2, 3)


@pytest.mark.parametrize("n", [768, 820, 843, 895, 907, 1065, 1078, 1155, 1247, 1360, 1492, 1648, 1718, 1783, 1798,
                               2100, 2375, 2686, 2714, 2723, 2825])
def test_even_sample_is_the_upstream_sample(n):
    assert F.even_sample(n, 768) == np.linspace(0, n - 1, 768).round().astype(int).tolist()
    assert F.even_sample(n, 0) == list(range(n))
