"""Tests of lesson 15 (ours). They run against solution.py, or against exercise.py with PAI_TARGET=exercise.

Oracles: label counts by np.bincount, voxel centers built without a matrix (helpers.voxel_centers), trimesh
(watertight, winding, volume, Euler number), pxr (extent from the schema plugins, the world box, the transform),
Newton (add_usd and a dropped sphere), closed forms (chord lengths, the chord of a sphere, the cone-beam
projection) and a Warp kernel in float32 (helpers.drr_warp). The solution may use none of them ([forbid]).
"""

import math

import numpy as np
import pytest

from physical_ai import course

helpers = course.sibling(__file__, "helpers")
EPS32 = float(np.finfo(np.float32).eps)


@pytest.fixture(scope="module")
def ph():
    return helpers.phantom()


def group_mask(mod, ph, name):
    g = mod.group_labels(ph["labels"], helpers.GROUPS)
    return g["map"] == 1 + g["names"].index(name)


def affine_of(mod, ph):
    return mod.affine(ph["spacing"], ph["origin"], ph["direction"])


# ---------------------------------------------------------------- Ex 1: labels to groups, indices to millimetres
def test_ex1_group_counts_are_sums_of_member_labels(mod, ph):
    out = mod.group_labels(ph["labels"], helpers.GROUPS)
    per_label = np.bincount(ph["labels"].ravel().astype(np.int64), minlength=256)
    assert out["names"] == list(helpers.GROUPS)
    for g, (name, members) in enumerate(helpers.GROUPS.items(), start=1):
        expected = int(per_label[list(members)].sum())
        assert out["counts"][name] == expected
        assert int((out["map"] == g).sum()) == expected
    assert out["map"].shape == ph["labels"].shape
    assert int((out["map"] == 0).sum()) == int(per_label[0] + per_label[helpers.STRAY_LABEL])


def test_ex1_reports_missing_and_unexpected_labels(mod, ph):
    out = mod.group_labels(ph["labels"], helpers.GROUPS)
    assert out["unexpected"] == [helpers.STRAY_LABEL]
    assert out["missing"]["Liver"] == [1]
    assert out["missing"]["Kidney"] == []
    assert out["missing"]["Veins"] == [v for v in helpers.GROUPS["Veins"] if v not in (6, 7)]
    assert out["missing"]["Spine"] == [v for v in helpers.GROUPS["Spine"] if v not in range(33, 38)]


@pytest.mark.parametrize("mirror", [False, True])
def test_ex1_affine_maps_voxel_centers(mod, mirror):
    ph = helpers.phantom(mirror=mirror)
    A = affine_of(mod, ph)
    shape = ph["labels"].shape
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), axis=-1).reshape(-1, 3)
    mapped = idx @ A[:3, :3].T + A[:3, 3]
    expected = helpers.voxel_centers(shape, ph["spacing"], ph["origin"], ph["direction"]).reshape(-1, 3)
    assert np.allclose(mapped, expected, atol=1e-12)
    assert np.allclose(A[3], [0, 0, 0, 1])
    assert np.sign(np.linalg.det(A[:3, :3])) == (-1 if mirror else 1)
    oblique = helpers.patient_to_table()[:3, :3] @ ph["direction"]          # index axes not along x, y, z
    spacing, origin = (1.2, 0.8, 1.5), (3.0, -2.0, 5.0)
    A = mod.affine(spacing, origin, oblique)
    expected = helpers.voxel_centers((4, 3, 5), spacing, origin, oblique).reshape(-1, 3)
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in (4, 3, 5)], indexing="ij"), axis=-1).reshape(-1, 3)
    assert np.allclose(idx @ A[:3, :3].T + A[:3, 3], expected, atol=1e-12)    # spacing scales the columns


def test_ex1_the_label_table_of_the_page(mod):
    """Facts test: the converter page lists 17 groups with 101 label values; the conversion page says 140 labels."""
    values = [v for members in helpers.GROUPS.values() for v in members]
    assert len(helpers.GROUPS) == 17
    assert len(values) == len(set(values)) == 101
    assert helpers.PAGE_LABEL_COUNT - len(values) == 39


# ---------------------------------------------------------------- Ex 2: voxels to a closed surface in metres
def test_ex2_meshes_are_closed_and_outward(mod, ph):
    import trimesh
    A = affine_of(mod, ph)
    for name, components in (("Spine", 5), ("Kidney", 2), ("Veins", 1)):
        v, f = mod.mask_to_mesh(group_mask(mod, ph, name), A)
        tm = trimesh.Trimesh(v, f, process=False)
        topo = mod.mesh_topology(f)
        assert tm.is_watertight and tm.is_winding_consistent and topo["closed"] and topo["oriented"]
        assert len(tm.split(only_watertight=False)) == components
        assert topo["euler"] == tm.euler_number == 2 * components            # each part is a closed sphere
        assert topo["vertices"] == len(np.unique(f)) and topo["faces"] == len(f)
        assert mod.mesh_volume(v, f) == pytest.approx(tm.volume, rel=1e-12)
        assert tm.volume > 0.0                                                 # outward
    hull_v, hull_f = mod.mask_to_mesh(ph["labels"] != 0, A)
    assert mod.mesh_topology(hull_f)["euler"] == 2


def test_ex2_a_mirrored_affine_keeps_the_volume(mod, ph):
    """k from the head to the feet: the determinant is -1, the same body, the same positive volume."""
    mirrored = helpers.phantom(mirror=True)
    v1, f1 = mod.mask_to_mesh(ph["labels"] != 0, affine_of(mod, ph))
    v2, f2 = mod.mask_to_mesh(mirrored["labels"] != 0, affine_of(mod, mirrored))
    vol1, vol2 = mod.mesh_volume(v1, f1), mod.mesh_volume(v2, f2)
    assert vol1 > 0.0 and vol2 > 0.0
    assert vol2 == pytest.approx(vol1, rel=1e-9)
    assert np.allclose(np.sort(v1[:, 2]), np.sort(v2[:, 2]), atol=1e-12)    # the same points, in metres


def test_ex2_vertices_lie_between_inside_and_outside_voxels(mod, ph):
    """Marching cubes at 0.5 on a 0/1 mask: each vertex is the midpoint of an edge between two voxel centers."""
    A = affine_of(mod, ph)
    mask = group_mask(mod, ph, "Kidney")
    v, _ = mod.mask_to_mesh(mask, A)
    idx = (v * 1e3 - A[:3, 3]) @ np.linalg.inv(A[:3, :3]).T                # back to index space
    frac = np.abs(idx - np.round(idx))
    half = np.isclose(frac, 0.5, atol=1e-6)
    assert np.all(half.sum(axis=1) == 1) and np.all(np.isclose(frac[~half], 0.0, atol=1e-6))
    lo = np.floor(idx).astype(int)
    hi = np.where(half, lo + 1, np.round(idx).astype(int))
    lo = np.where(half, lo, np.round(idx).astype(int))
    inside = lambda q: mask[q[:, 0], q[:, 1], q[:, 2]]                      # noqa: E731
    assert np.all(inside(lo) != inside(hi))                                  # one end inside, one outside


def test_ex2_volume_error_falls_with_the_voxel_size(mod):
    """Ellipsoid 10 x 8 x 20 mm: the error of the mesh volume falls by 40 % or more for each halving of the voxel."""
    exact = 4.0 / 3.0 * math.pi * 5.0 * 4.0 * 10.0 * 1e-9
    errors = []
    for h in (2.0, 1.0, 0.5):
        mask, A = helpers.ellipsoid_mask(h)
        v, f = mod.mask_to_mesh(mask, A)
        errors.append(abs(mod.mesh_volume(v, f) - exact) / exact)
    assert errors[1] < 0.6 * errors[0] and errors[2] < 0.6 * errors[1]       # measured ratios 0.31 and 0.37


# ---------------------------------------------------------------- Ex 3: a USD stage in metres
@pytest.fixture
def box_parts():
    """Two parts that do not depend on Ex 2: a box 40 x 30 x 20 mm and an icosphere of radius 5 mm (trimesh)."""
    import trimesh
    box = trimesh.creation.box(extents=(0.04, 0.03, 0.02))
    ball = trimesh.creation.icosphere(subdivisions=2, radius=0.005)
    ball.apply_translation((0.0, 0.0, 0.02))
    return {"Body": (np.asarray(box.vertices), np.asarray(box.faces)),
            "Kidney": (np.asarray(ball.vertices), np.asarray(ball.faces))}


def test_ex3_the_stage_reads_back_in_metres(mod, tmp_path, box_parts):
    path = tmp_path / "phantom.usda"
    T = helpers.patient_to_table()
    mod.write_usd(box_parts, path, T)
    st = helpers.read_stage(path)
    assert st["meters_per_unit"] == 1.0 and st["up_axis"] == "Z" and st["default_prim"] == "/Phantom"
    assert set(st["meshes"]) == set(box_parts)
    for name, (v, f) in box_parts.items():
        got = st["meshes"][name]
        assert np.allclose(got["points"], v, atol=1e-7) and np.array_equal(got["faces"], f)
        assert np.all(got["counts"] == 3)
        assert np.allclose(got["extent"], got["computed_extent"], atol=1e-9)    # pxr's own extent of the points
        assert np.allclose(got["to_world"], T.T, atol=1e-12)
        world = v @ T[:3, :3].T + T[:3, 3]
        assert np.allclose(got["world_min"], world.min(0), atol=1e-6)
        assert np.allclose(got["world_max"], world.max(0), atol=1e-6)
        assert got["labels"] == [name.lower()]
        assert got["collision"] == (name == "Body")


def test_ex3_newton_rests_a_sphere_on_the_body(mod, tmp_path, ph):
    """Newton reads our stage: a sphere of radius 4 mm dropped on the belly rests on the mesh surface."""
    v, f = mod.mask_to_mesh(ph["labels"] != 0, affine_of(mod, ph))
    path = tmp_path / "body.usda"
    T = helpers.patient_to_table()
    mod.write_usd({"Body": (v, f)}, path, T)
    world = v @ T[:3, :3].T + T[:3, 3]
    top = world[np.abs(world[:, 0]) < 0.005, 2].max()             # the belly near the middle of the body
    out = helpers.newton_drop(path, (0.0, 0.0, top + 0.01), radius=0.004)
    assert out["shapes"] == 1 and not out["warnings"]
    assert out["rest_z"] == pytest.approx(top + 0.004, abs=1e-4)       # one tenth of a voxel; measured 1.1e-5 m


def test_ex3_a_millimetre_stage_misleads_newton(mod, tmp_path, box_parts):
    """Source pitfall: a stage in millimetres is valid USD, but Newton reads its numbers as metres (with a warning)."""
    from pxr import UsdGeom
    v, f = box_parts["Body"]
    metres, millimetres = tmp_path / "m.usda", tmp_path / "mm.usda"
    mod.write_usd({"Body": (v, f)}, metres, np.eye(4))
    mod.write_usd({"Body": (v * 1e3, f)}, millimetres, np.eye(4))
    from pxr import Usd
    stage = Usd.Stage.Open(str(millimetres))
    UsdGeom.SetStageMetersPerUnit(stage, 0.001)
    stage.Save()
    a, b = helpers.read_stage(metres), helpers.read_stage(millimetres)
    size_m = a["meshes"]["Body"]["world_max"] - a["meshes"]["Body"]["world_min"]
    size_mm = b["meshes"]["Body"]["world_max"] - b["meshes"]["Body"]["world_min"]
    assert np.allclose(size_mm * b["meters_per_unit"], size_m, rtol=1e-6)    # a USD-aware reader scales correctly
    n_m = helpers.newton_drop(metres, (0.0, 0.0, 0.05), seconds=0.01)
    n_mm = helpers.newton_drop(millimetres, (0.0, 0.0, 50.0), seconds=0.01)
    assert not n_m["warnings"] and n_mm["warnings"]
    assert n_mm["max_vertex"] == pytest.approx(1000.0 * n_m["max_vertex"], rel=1e-6)


# ---------------------------------------------------------------- Ex 4 (extension): an X-ray image is a line integral
def test_ext_hu_to_mu(mod):
    mu = mod.hu_to_mu(np.array([-1000.0, -1200.0, 0.0, 1000.0]), mu_water=0.02)
    assert np.allclose(mu, [0.0, 0.0, 0.02, 0.04], atol=1e-15)


def oriented_box_chord(source, points, A, lo_idx, hi_idx):
    """Closed form: length of each segment source -> point inside the index box [lo, hi] (slab test in world mm)."""
    axes = A[:3, :3] / np.linalg.norm(A[:3, :3], axis=0)
    lo_w = np.asarray(lo_idx, float) * np.linalg.norm(A[:3, :3], axis=0)
    hi_w = np.asarray(hi_idx, float) * np.linalg.norm(A[:3, :3], axis=0)
    o = (source - A[:3, 3]) @ axes
    d = (points - source) @ axes
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo_w - o) / d, (hi_w - o) / d
    t_in = np.clip(np.max(np.minimum(t1, t2), axis=1), 0.0, 1.0)
    t_out = np.clip(np.min(np.maximum(t1, t2), axis=1), 0.0, 1.0)
    return np.maximum(t_out - t_in, 0.0) * np.linalg.norm(points - source, axis=1)


@pytest.mark.parametrize("mirror", [False, True])
def test_ext_chord_through_a_box_of_voxels(mod, mirror):
    """mu0 inside voxels [10, 30) x [8, 20) x [5, 25) of a rotated, scaled, perhaps mirrored grid: I = mu0 * chord."""
    rot = helpers.patient_to_table()[:3, :3]                       # any rotation; here the one of the table
    direction = rot @ np.diag([1.0, 1.0, -1.0 if mirror else 1.0])
    spacing, shape = np.array([1.2, 0.8, 1.5]), np.array([40, 30, 30])
    origin = -(direction @ np.diag(spacing)) @ ((shape - 1) / 2.0)   # the grid center sits at the isocenter
    A = mod.affine(spacing, origin, direction)
    mu = np.zeros(tuple(shape))
    mu[10:30, 8:20, 5:25] = 0.03
    geo = helpers.detector(n=24, pixel_mm=3.0)
    img = mod.drr(mu, A, geo)
    pts = helpers.pixel_centers(geo).reshape(-1, 3)
    chord = oriented_box_chord(geo["source"], pts, A, (9.5, 7.5, 4.5), (29.5, 19.5, 24.5))
    assert (chord > 0).sum() > 50
    assert np.allclose(img.ravel(), 0.03 * chord, rtol=1e-9, atol=1e-12)
    full = mod.drr(np.ones((40, 30, 30)), A, geo).ravel()           # mu = 1: the path length inside the grid
    assert np.allclose(full, oriented_box_chord(geo["source"], pts, A, (-0.5,) * 3, (39.5, 29.5, 29.5)), rtol=1e-9)


def ball_volume(spacing: float, r: float = 12.0):
    n = int(math.ceil(2 * r / spacing)) + 4
    ax = (np.arange(n) - (n - 1) / 2) * spacing
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    A = np.eye(4)
    A[:3, :3] *= spacing
    A[:3, 3] = ax[0]
    return ((x ** 2 + y ** 2 + z ** 2) <= r * r).astype(float) * 0.02, A


def test_ext_a_voxel_ball_converges_to_the_sphere_chord(mod):
    """Closed form: a ray at distance b from the center of a ball of radius r has I = mu * 2 sqrt(r^2 - b^2)."""
    geo, r = helpers.detector(n=32, pixel_mm=1.5), 12.0
    pts = helpers.pixel_centers(geo).reshape(-1, 3)
    d = pts - geo["source"]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    b = np.linalg.norm(np.cross(-geo["source"], d), axis=1)
    sel = b < 0.8 * r
    exact = 0.02 * 2.0 * np.sqrt(r * r - b[sel] ** 2)
    errors = []
    for spacing in (2.0, 1.0, 0.5):
        mu, A = ball_volume(spacing, r)
        errors.append(np.max(np.abs(mod.drr(mu, A, geo).ravel()[sel] - exact) / exact))
    assert errors[1] < 0.6 * errors[0] and errors[2] < 0.6 * errors[1]       # measured 0.222, 0.055, 0.024


def test_ext_the_image_of_a_point_moves_by_the_magnification(mod):
    """A small ball at the isocenter, then moved by (6, 0, -4) mm: its image moves by SID / SOD times as much."""
    geo = helpers.detector()
    spacing, n = 0.5, 120
    ax = (np.arange(n) - (n - 1) / 2) * spacing
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    A = np.eye(4)
    A[:3, :3] *= spacing
    A[:3, 3] = ax[0]
    rows, cols = np.mgrid[0:geo["n"], 0:geo["n"]]
    centers = []
    for c in ((0.0, 0.0, 0.0), (6.0, 0.0, -4.0)):
        img = mod.drr((((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) <= 9.0).astype(float), A, geo)
        centers.append(np.array([(img * cols).sum(), (img * rows).sum()]) / img.sum())
        assert np.allclose(centers[-1], helpers.project_point(geo, c), atol=1e-3)
    m = geo["sid"] / geo["sod"]
    assert np.allclose(centers[1] - centers[0], np.array([m * 6.0, m * 4.0]) / geo["pixel_mm"], atol=1e-3)


def test_ext_warp_kernel_equals_the_exact_walk(mod, ph):
    """The Warp kernel (float32, one thread per ray) against our float64 walk on the phantom."""
    mu = mod.hu_to_mu(ph["hu"])
    geo = helpers.detector()
    ours = mod.drr(mu, affine_of(mod, ph), geo)
    warp = helpers.drr_warp(mu, affine_of(mod, ph), geo, "cpu")["image"]
    assert np.max(np.abs(warp - ours)) <= 64 * EPS32 * ours.max()           # measured 13 eps32 * max


@pytest.mark.gpu
def test_gpu_drr_equals_the_cpu_image(mod, ph):
    mu = mod.hu_to_mu(ph["hu"])
    geo = helpers.detector(n=256, pixel_mm=0.4)
    A = affine_of(mod, ph)
    gpu = helpers.drr_warp(mu, A, geo, "cuda:0")["image"]
    cpu = helpers.drr_warp(mu, A, geo, "cpu")["image"]
    ours = mod.drr(mu, A, geo)
    assert np.max(np.abs(gpu - cpu)) <= 64 * EPS32 * cpu.max()
    assert np.max(np.abs(gpu - ours)) <= 64 * EPS32 * ours.max()
