"""R2S2R products: conversion, placement on the table, and the chain to a settled scene with distractors."""
import json
import os

import numpy as np
import pytest

from real2sim2real.core import audit as A
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle
from real2sim2real.core.registry import PluginSpec
from real2sim2real.plugins import objects_r2s2r as R

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = R.library_root()
TWO = ("obj_000022", "obj_000584")  # a beverage can and a mug with a handle
TRUTH_OBJECTS = {"tea_tin", "mug", "box", "block"}


def _spec(name, stage, fn, **defaults):
    return PluginSpec(name=name, stage=stage, env="core", entry=f"real2sim2real.plugins.objects_r2s2r:{fn}",
                      defaults=defaults)


ASSETS = _spec("assets.r2s2r", "assets", "add_distractors", base="assets.truth", n=4, seed=0)
PHYSICS = _spec("physics.r2s2r", "physics", "physics_library")
CURATE = _spec("curate.r2s2r", "curate", "curate_library")


def _segment_dist(p, a, b):
    t = np.clip(np.dot(p - a, b - a) / max(np.dot(b - a, b - a), 1e-18), 0, 1)
    return float(np.linalg.norm(p - (a + t * (b - a))))


def _poly_dist(P, Q):
    """Euclidean distance of two convex polygons that do not intersect: a vertex-to-edge minimum."""
    d = np.inf
    for X, Y in ((P, Q), (Q, P)):
        for p in X:
            for a, b in zip(Y, np.roll(Y, -1, 0)):
                d = min(d, _segment_dist(p, a, b))
    return d


def _rot(P, yaw, xy):
    c, s = np.cos(yaw), np.sin(yaw)
    return P @ np.array([[c, s], [-s, c]]) + xy


# -- no download needed -------------------------------------------------------------------------
def test_selection_and_friction_mapping():
    assert len(R.SELECTION) >= 30
    assert len({c for c, _ in R.SELECTION.values()}) >= 8
    mus = [R.mujoco_friction(s)[0] for s in np.linspace(0.28, 1.0, 50)]  # catalog range of static friction
    assert min(mus) >= 0.6 and max(mus) <= 0.9 and np.all(np.diff(mus) >= 0)
    assert R.mujoco_friction(0.7)[0] == pytest.approx(0.7)


def test_placement_never_overlaps_and_stays_on_table():
    region = np.array([[-0.45, -0.35], [0.45, -0.35], [0.45, 0.35], [-0.45, 0.35]])
    square = np.array([[-0.03, -0.03], [0.03, -0.03], [0.03, 0.03], [-0.03, 0.03]])
    obstacles = [square + [0.1, -0.05], square * 1.5 + [-0.15, 0.1]]
    for seed in range(12):
        rng = np.random.default_rng(seed)
        fps = []
        for _ in range(6):
            hx, hy = rng.uniform(0.02, 0.06, 2)
            fps.append(np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]))
        poses = R.place(fps, region, obstacles, rng, margin=0.03, edge_margin=0.05)
        polys = [_rot(fp, yaw, (x, y)) for fp, (x, y, yaw) in zip(fps, poses)]
        for i, P in enumerate(polys):
            assert R.inside_margin(P, region) >= 0.05 - 1e-9
            assert (np.abs(P) <= [0.40 + 1e-9, 0.30 + 1e-9]).all()
            for Q in polys[i + 1:] + obstacles:
                assert R.polygon_gap(P, Q) >= 0.03 - 1e-9
                assert _poly_dist(P, Q) >= 0.03 - 1e-9
    with pytest.raises(RuntimeError, match="no free place"):
        R.place([square * 20], region, [], np.random.default_rng(0), max_tries=50)


# -- conversion of two real packages -------------------------------------------------------------
def _catalog():
    p = ROOT / "manifest.json"
    return {o["id"]: o for o in json.loads(p.read_text())["objects"]} if p.exists() else {}


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    pytest.importorskip("pxr", reason="convert needs usd-core")
    cat = _catalog()
    if not all(i in cat and (ROOT / "packages" / i / "model.usdc").exists() for i in TWO):
        pytest.skip(f"R2S2R packages not downloaded under {ROOT}")
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    out = tmp_path_factory.mktemp("r2s2r")
    metas = {oid: {"id": oid, "category": cat[oid]["category"], "label": cat[oid]["label"], **cat[oid]["catalog"]}
             for oid in TWO}
    with ProcessPoolExecutor(len(TWO), mp_context=mp.get_context("spawn")) as ex:  # CoACD: about 45 s for the mug
        objs = dict(zip(TWO, ex.map(R.convert, [ROOT / "packages" / i for i in TWO], [out / i for i in TWO],
                                    [metas[i] for i in TWO])))
    return {oid: (objs[oid], out / oid, cat[oid]["catalog"]) for oid in TWO}


def test_conversion_units_origin_and_physics(converted):
    import trimesh
    from PIL import Image
    for oid, (obj, d, cat) in converted.items():
        vis = trimesh.load(d / obj["mesh"], force="mesh", process=False)
        size = np.array([cat["size_x_mm"], cat["size_y_mm"], cat["size_z_mm"]]) / 1000
        assert np.allclose(np.sort(vis.extents[:2]), np.sort(size[:2]), atol=0.002), (oid, vis.extents, size)
        assert abs(vis.extents[2] - size[2]) < 0.002, (oid, vis.extents, size)  # +Z up, metres
        parts = [trimesh.load(d / c, force="mesh") for c in obj["collision"]]
        lo = min(vis.bounds[0, 2], *(p.bounds[0, 2] for p in parts))
        assert abs(lo) < 1e-6 and vis.bounds[0, 2] < 0.002  # origin on the bottom
        assert np.allclose(vis.bounds[:, :2].mean(0), 0, atol=1e-6)  # origin at the centre of the footprint
        assert vis.visual.uv is not None and len(vis.visual.uv) == len(vis.vertices)
        assert Image.open(d / obj["texture"]).size == (obj["conversion"]["atlas_px"],) * 2
        ph = obj["physics"]
        assert ph["mass_kg"] == pytest.approx(cat["mass_kg"]) and 0.6 <= ph["friction"][0] <= 0.9
        assert 0.1 < obj["volume_m3"] / np.prod(size) < 1.05  # a mug is a thin wall


def test_coacd_parts_are_convex(converted):
    import trimesh
    for oid, (obj, d, _) in converted.items():
        assert 1 <= len(obj["collision"]) <= R.COACD_MAX_PARTS
        vol = 0.0
        for c in obj["collision"]:
            p = trimesh.load(d / c, force="mesh")
            assert p.is_watertight and p.volume > 0
            assert p.volume / p.convex_hull.volume > 0.999, (oid, c)
            vol += p.volume
        assert vol == pytest.approx(obj["volume_m3"], rel=1e-6)


# -- the chain on the synthetic tabletop ---------------------------------------------------------
def _fake_library(root):
    """Four textured primitives in the library layout, for machines without the download."""
    import trimesh
    from PIL import Image
    shapes = {"fake_box": trimesh.creation.box(extents=[0.06, 0.04, 0.08]),
              "fake_can": trimesh.creation.cylinder(radius=0.033, height=0.12, sections=32),
              "fake_cup": trimesh.creation.cylinder(radius=0.04, height=0.07, sections=32),
              "fake_tin": trimesh.creation.box(extents=[0.07, 0.07, 0.04])}
    for oid, m in shapes.items():
        m.apply_translation([0, 0, -m.bounds[0, 2]])
        d = root / oid
        (d / "objects").mkdir(parents=True)
        (d / "collision").mkdir()
        R.write_obj(d / "objects" / f"{oid}.obj", m.vertices, m.faces, np.full((len(m.vertices), 2), 0.5))
        Image.fromarray(np.full((8, 8, 3), 200, np.uint8)).save(d / "objects" / f"{oid}.png")
        R.write_obj(d / "collision" / f"{oid}_00.obj", m.vertices, m.faces)
        (d / "object.json").write_text(json.dumps({
            "id": oid, "label": oid[5:], "category": oid[5:], "mesh": f"objects/{oid}.obj",
            "texture": f"objects/{oid}.png", "collision": [f"collision/{oid}_00.obj"], "volume_m3": m.volume,
            "rgba": [0.8, 0.8, 0.8, 1], "physics": {"mass_kg": 0.2, "mass_source": "test", "friction": [0.7, 0.005, 0.0001],
                                                     "friction_source": "test"}, "source": {"dataset": "test"}}))
    return root


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    lib = ROOT / "library"
    if len(list(lib.glob("*/object.json"))) < 4:
        lib = _fake_library(tmp_path_factory.mktemp("lib"))
    b = SceneBundle(tmp_path_factory.mktemp("r2s") / "tabletop").create()
    dispatch.run(b, "capture.synthetic", {"n_frames": 16, "width": 320, "height": 240})
    for p in ("poses.arkit", "metric.gravity_floor", "assets.truth"):
        dispatch.run(b, p)
    dispatch.run(b, ASSETS, {"n": 4, "seed": 0, "library": str(lib)})
    dispatch.run(b, PHYSICS, {"base": "physics.truth"})
    dispatch.run(b, CURATE, {"base": "curate.truth"})
    dispatch.run(b, "export.mujoco_urdf")
    inst = json.loads((b.stage_dir("assets") / "instances.json").read_text())
    new = [o for o in inst["objects"] if o.get("source") == "objects.r2s2r"]
    return b, lib, inst, new


def test_chain_settles_with_distractors(chain):
    b, _, _, new = chain
    assert len(new) == 4
    rep = json.loads((b.stage_dir("export") / "sim_report.json").read_text())
    assert {r["body"] for r in rep["bodies"]} == TRUTH_OBJECTS | {o["id"] for o in new}
    assert rep["all_stable"], rep["bodies"]


def test_chain_roles_masses_textures_audit(chain):
    import mujoco
    b, _, _, new = chain
    cat = _catalog()
    cur = {r["id"]: r for r in json.loads((b.stage_dir("curate") / "sim_curation.json").read_text())["objects"]}
    assert cur["tea_tin"]["task_role"] == "target" and cur["table"]["sim_role"] == "Support"
    m = mujoco.MjModel.from_xml_path(str(b.stage_dir("export") / "simulation_mujoco" / "scene.xml"))
    for o in new:
        assert o["task_hint"]["task_role"] == "distractor"
        assert cur[o["id"]]["sim_role"] == "Movable" and cur[o["id"]]["task_role"] == "distractor"
        assert m.body_mass[m.body(o["id"]).id] == pytest.approx(o["physics"]["mass_kg"], rel=1e-6)
        if o["r2s2r"].get("object_id") in cat:  # real products: the catalog mass
            assert o["physics"]["mass_kg"] == pytest.approx(cat[o["r2s2r"]["object_id"]]["catalog"]["mass_kg"])
        assert m.geom_friction[m.geom(f"{o['id']}_c00").id, 0] == pytest.approx(o["physics"]["friction"][0])
    assert m.ntex >= 4 and m.nmat >= 4
    assert A.audit_model(m, sorted(TRUTH_OBJECTS | {o["id"] for o in new})).ok
    lay = json.loads((b.stage_dir("export") / "simulation_urdf" / "scene_layout.json").read_text())
    assert {o["id"] for o in new} <= {o["id"] for o in lay["objects"]}


def test_distractors_on_table_without_overlap(chain):
    import trimesh
    b, _, inst, new = chain
    adir = b.stage_dir("assets")
    table = next(o for o in inst["objects"] if o["id"] == "table")
    assert table["kind"] == "support"
    rect = np.array([[-0.45, -0.35], [0.45, -0.35], [0.45, 0.35], [-0.45, 0.35]])  # fixtures/tabletop.py
    polys = {}
    for o in inst["objects"]:
        if o is table:
            continue
        V = np.concatenate([trimesh.load(adir / f, force="mesh").vertices for f in (o["mesh"], *o["collision"])])
        W = V @ R._quat_matrix(o["quaternion_wxyz"]).T + o["position"]
        polys[o["id"]] = R._hull2d(W[:, :2])
    for o in new:
        assert abs(o["position"][2] - 0.74) < 0.001  # bottom on the table top
        assert R.inside_margin(polys[o["id"]], rect) >= 0.05 - 1e-6
        for k, Q in polys.items():
            if k != o["id"]:
                assert _poly_dist(polys[o["id"]], Q) >= 0.03 - 1e-6, (o["id"], k)


def test_curate_geometric_reads_new_ids(chain, tmp_path):
    from real2sim2real.plugins.segment_assets import curate_geometric
    b, _, _, new = chain
    curate_geometric(b.root, tmp_path, {"target": "tea tin", "max_movable_m3": 0.05})
    cur = {r["id"]: r for r in json.loads((tmp_path / "sim_curation.json").read_text())["objects"]}
    assert cur["table"]["sim_role"] == "Support" and cur["tea_tin"]["task_role"] == "target"
    assert all(cur[o["id"]]["sim_role"] == "Movable" and cur[o["id"]]["task_role"] == "distractor" for o in new)
