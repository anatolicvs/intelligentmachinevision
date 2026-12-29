"""The float32 rows of the report pair the two attention kernels scene by scene."""

import json

import pytest

from perception.recosplat import report as R


def row(seed, psnr, rot, mode="unposed_calibrated"):
    return {"path": "room", "texture": "natural", "n_views": 64, "mode": mode, "seed": seed, "gpu": "G",
            "rot_err_deg": rot, "known_psnr": psnr, "refined_psnr": psnr + 1.0, "depth_absrel": 0.1}


def test_float32_rows_pair_each_scene(tmp_path):
    flash = [row(0, 28.0, 0.5), row(1, 27.0, 0.4), row(2, 26.0, 0.6)]
    f32 = [row(2, 25.0, 0.9), row(0, 26.0, 1.2), row(1, 26.5, 0.4), row(3, 20.0, 9.0)]  # seed 3 has no partner
    for kernel, rows in (("flash", flash), ("float32", f32)):
        (tmp_path / "float32" / kernel).mkdir(parents=True)
        (tmp_path / "float32" / kernel / "rows_0.json").write_text(json.dumps(rows))
    (r,) = R.float32_rows(tmp_path)
    assert (r["family"], r["n_views"], r["mode"]) == ("room", 64, "unposed_calibrated")
    d = r["known_psnr"]["float32_minus_flash"]
    assert d["n"] == 3 and d["mean"] == pytest.approx((-2.0 - 0.5 - 1.0) / 3)
    assert r["known_psnr"]["flash"]["mean"] == pytest.approx(27.0)
    assert r["seed0"]["float32"]["rot_err_deg"] == 1.2 and r["seed0"]["flash"]["known_psnr"] == 28.0
