"""Tests of the Space: the packed scenes give the same outcomes as the lesson code, natively and in WebAssembly.

They need the two public scene folders (downloaded at a pinned revision) and, for the browser physics, node."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")
from real2sim2real.space import build as B  # noqa: E402
from real2sim2real.space import runner as R  # noqa: E402
from real2sim2real.space import web_data as D  # noqa: E402

TIDY, TRUTH, VIDEO = R.SCENES


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    """Four layouts of the exact OpenArm scene."""
    try:
        R.scene_dir(R.SCENES[TRUTH])
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"scene data not available: {type(error).__name__}")
    out = tmp_path_factory.mktemp("page")
    return out, D.pack(TRUTH, out / "openarm", 4)


def test_replay_gives_the_outcome_of_the_script(packed):
    _, p = packed
    assert [D.replay(p["model"], p["rule"], r, 1.0) for r in p["runs"]] == [r["script_success"] for r in p["runs"]]


def test_slippery_fingers_never_lift(packed):
    _, p = packed
    assert not any(D.replay(p["model"], p["rule"], r, 0.02) for r in p["runs"])


def test_webassembly_agrees_with_native_mujoco(packed):
    out, p = packed
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    if not (out / "vendor").exists():
        B.vendor(out / "vendor")
    shutil.copy2(B.HERE / "web" / "sim.js", out / "sim.js")
    run = subprocess.run(["node", str(B.HERE / "web" / "parity.mjs"), str(out), "openarm", "1.0", "0.02"],
                         capture_output=True, text=True, check=True)
    got = json.loads(run.stdout.splitlines()[-1])["outcomes"]
    for friction, outcomes in got.items():
        assert outcomes == [D.replay(p["model"], p["rule"], r, float(friction)) for r in p["runs"]]


def test_physics_model_keeps_mass_and_contacts():
    folder = R.scene_dir(R.SCENES[TRUTH])
    xml = folder / json.loads((folder / "task.json").read_text())["scene_xml"]
    small, full = D.physics_model(xml), mujoco.MjModel.from_xml_path(str(xml))
    assert small.ngeom == sum(bool(a or b) for a, b in zip(full.geom_contype, full.geom_conaffinity))
    assert abs(small.body_mass - full.body_mass).max() == 0 and abs(small.body_inertia - full.body_inertia).max() == 0


def test_pads_keep_the_friction_of_the_model():
    R.simulate(TIDY, 0, R.SCENES[TIDY].friction)
    m = R.ENVS[TIDY].m
    assert tuple(m.geom_friction[[m.geom(R.T.PREFIX + p).id for p in R.T.PADS], 0]) == pytest.approx(R.PAD_OWN)


def test_facts_come_from_the_result_files():
    f = B.facts()
    table = json.loads((Path(B.PKG) / "results" / "openarm_benchmark_video_synthetic.json").read_text())["table"]
    assert [r["successes"] for r in f["friction"]] == [t["successes"] for t in table]
    assert all(0 <= r["successes"] <= r["episodes"] for k in ("experts", "friction", "policies") for r in f[k])


def test_wilson_matches_the_benchmark():
    t = json.loads((Path(B.PKG) / "results" / "openarm_benchmark_openarm_truth.json").read_text())["table"][0]
    assert R.wilson(t["successes"], t["episodes"]) == pytest.approx(t["wilson95"], abs=1e-3)
