"""The OpenReal2Sim lesson: our functions against the truth, and against the functions of the pinned submodule."""
import json
import os

import numpy as np
import pytest
import trimesh

from real2sim2real.core import dispatch, placement as P
from real2sim2real.core.bundle import SceneBundle
from real2sim2real.core.geometry import rotation_angle_deg
from real2sim2real.openreal2sim import motion as M
from real2sim2real.openreal2sim import upstream as U

os.environ.setdefault("MUJOCO_GL", "egl")
UP = np.array([0.0, 0.0, 1.0])
K = np.array([[300.0, 0, 80], [0, 300.0, 60], [0, 0, 1]])
needs_upstream = pytest.mark.skipif(not U.available(), reason="git submodule update --init third_party/OpenReal2Sim")


def remote():
    """A bar with one red end: the outline does not tell the ends apart, the colour does."""
    a = trimesh.creation.box([0.10, 0.04, 0.02]).apply_translation([-0.03, 0, 0.01])
    b = trimesh.creation.box([0.06, 0.04, 0.02]).apply_translation([0.05, 0, 0.01])
    m = trimesh.util.concatenate([a, b])
    return np.asarray(m.vertices), np.asarray(m.faces), np.repeat([[60.0, 60, 70], [200, 40, 30]], 12, 0)


def view_from(eye, V, F, C, target=(0, 0, 0)):
    from real2sim2real.core import frames as Fr
    T = np.linalg.inv(Fr.look_at_opencv(np.array(eye, float), np.array(target, float)))
    rgb, d = P.rasterize(P.move(T, V), F, C, K, 160, 120)
    return P.View(rgb, d, d > 0, K, T)


# -- placement ---------------------------------------------------------------------------------
def test_rasterizer_depth_matches_ray_casting():
    V = P.move(P.shift([0.01, -0.02, 0.5]), P.move(P.about(P.turn([1, 2, 3], 40), np.zeros(3)), remote()[0]))
    _, F, C = remote()
    _, d = P.rasterize(V, F, C, K, 160, 120)
    v, u = np.nonzero(d)
    dirs = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(len(u))], 1)
    first = np.full(len(u), np.inf)
    for a, b, c in V[F]:  # solve t * dir = a + p (b - a) + q (c - a) for each ray
        for i, r in enumerate(dirs):
            A = np.stack([r, a - b, a - c], 1)
            if abs(np.linalg.det(A)) > 1e-14:
                t, p, q = np.linalg.solve(A, a)
                if t > 0 and min(p, q) >= 0 and p + q <= 1:
                    first[i] = min(first[i], t)
    hit = np.isfinite(first)  # rays through an edge can miss
    assert hit.mean() > 0.98 and np.abs(first[hit] - d[v, u][hit]).max() < 1e-6


def test_colour_decides_what_the_outline_cannot():
    V, F, C = remote()
    views = [view_from(e, V, F, C) for e in ([0.0, -0.4, 0.35], [0.25, -0.35, 0.3])]
    turned = P.move(P.about(P.turn(UP, 180), P.box_centre(V)), V)
    name, T, costs = P.choose_twin(P.Scorer(turned, F, C, views), UP)
    assert name == "yaw180" and costs["yaw180"] < 0.1 < 0.5 < costs["seed"]
    assert np.abs(P.move(T, turned) - V).max() < 1e-9  # the box centre is the right pivot
    flat = P.Scorer(turned, F, C, views, weights={"silhouette": 1.0, "colour": 0.0, "depth": 0.0})
    assert abs(flat(np.eye(4)) - flat(T)) < 1e-6  # the outline alone sees no difference


def test_per_channel_colour_is_blind_to_the_hue_of_a_plain_face():
    m = np.ones((20, 20), bool)
    shade = np.linspace(0.6, 1.0, 20)[None, :, None]
    photo = P.View(np.array([180.0, 60, 60]) * shade * np.ones((20, 1, 1)), np.ones((20, 20)), m, K, np.eye(4))
    cost = {(name, pc): P.score_render(np.ones((20, 20, 3)) * rgb, np.ones((20, 20)), photo, 1.0, per_channel=pc)[1]["colour"]
            for name, rgb in (("red", [180.0, 60, 60]), ("blue", [60.0, 60, 180])) for pc in (True, False)}
    assert cost["red", True] == cost["blue", True] == 0.5
    assert cost["red", False] < 0.1 < 0.5 < cost["blue", False]


def test_refinement_improves_and_respects_the_cap():
    V, F, C = remote()
    views = [view_from(e, V, F, C) for e in ([0.0, -0.4, 0.35], [0.3, 0.3, 0.3])]
    off = P.shift([0.008, -0.005, 0.004]) @ P.about(P.turn([0, 0.3, 1], 9), V.mean(0))
    sc = P.Scorer(P.move(off, V), F, C, views)
    T, cost = P.refine(sc, np.eye(4))
    assert cost < 0.5 * sc()
    assert np.linalg.norm(P.move(T @ off, V) - V, axis=1).max() < 0.006
    T2, _ = P.refine(sc, np.eye(4), max_deg=2.0)
    assert rotation_angle_deg(T2[:3, :3]) <= 2.0


@pytest.mark.parametrize("tilt,lift", [(0, 0.004), (12, 0.0), (20, -0.03), (30, 0.004)])
def test_rest_puts_a_tilted_object_flat(tilt, lift):
    V = remote()[0]
    W = P.move(P.shift([0, 0, 0.74]) @ P.about(P.turn([1, 0.4, 0], tilt), V.mean(0)), V)
    W[:, 2] += 0.74 + lift - W[:, 2].min()
    T, rep = P.rest_on_plane(W, 0.74)
    out = P.move(T, W)
    assert rep["action"] == "rested" and abs(rep["turn_deg"] - tilt) < 1e-6
    assert abs(out[:, 2].min() - 0.74) < 1e-9 and np.isclose(np.ptp(out[:, 2]), 0.02)


def test_a_stacked_object_stays():
    V = remote()[0] + [0, 0, 0.74 + 0.06]
    T, rep = P.rest_on_plane(V, 0.74)
    assert rep["action"] == "left" and np.array_equal(T, np.eye(4))


def test_the_box_rule_fails_on_a_wedge_and_the_hull_rule_does_not():
    prism = trimesh.creation.extrude_triangulation([[0, 0], [0.06, 0], [0.10, 0.07]], [[0, 1, 2]], 0.05)
    V = P.move(P.about(P.turn([1, 0, 0], 90), np.zeros(3)), np.asarray(prism.vertices))  # an obtuse wedge on its 6 cm side
    V[:, 2] -= V[:, 2].min()
    assert P.rest_on_plane(V, 0.0)[1]["turn_deg"] < 1e-6
    assert P.rest_on_plane(V, 0.0, support="box")[1]["turn_deg"] > 20


def test_still_frames_stop_when_the_object_moves():
    m = np.zeros((10, 40, 40), bool)
    for i in range(10):
        x = 10 if i < 6 else 10 + 4 * (i - 5)
        m[i, 10:20, x:x + 10] = True
    assert P.still_frames(m, 3) == [0, 2, 5]


@needs_upstream
def test_scores_and_resting_agree_with_upstream():
    up = U.pose_search()
    V, F, C = remote()
    view = view_from([0.1, -0.4, 0.3], V, F, C)
    rng = np.random.default_rng(0)
    for _ in range(5):
        T = P.shift(rng.normal(0, 0.01, 3)) @ P.about(P.turn(rng.normal(size=3), 15), V.mean(0))
        c, d = P.rasterize(P.move(view.T_cw @ T, V), F, C, K, 160, 120)
        theirs = up.score_render(c, d, view.rgb, view.depth, view.mask, 0.05, P.WEIGHTS)
        ours = P.score_render(c, d, view, 0.05, per_channel=True)
        assert ours[0] == pytest.approx(theirs[0], abs=1e-9)
        W = P.move(T, V)
        mesh = trimesh.Trimesh(W, F, process=False)
        height = float(W[:, 2].min()) - 0.001
        Tu, _ = up.rest_on_plane(mesh, np.array([0, 0, height]), UP)
        To, _ = P.rest_on_plane(W, height, support="box")
        assert np.abs(P.move(Tu, W) - P.move(To, W)).max() < 1e-6


# -- motion ------------------------------------------------------------------------------------
def test_layout_scale_fills_the_same_mask():
    K2 = np.array([[420.0, 0, 79.5], [0, 420.0, 59.5], [0, 0, 1]])
    rng = np.random.default_rng(1)
    true = rng.uniform(-0.05, 0.05, (200, 3)) * [1, 1, 0.02] + [0.06, 0.03, 0.8]
    # The generator saw the same picture with another camera: same pixels, depth 1.7 instead of 0.8.
    c = true.mean(0)
    px = K @ (c / c[2])
    centre = 1.7 * np.linalg.solve(K2, px)
    theirs = centre + (true - c) * (1.7 / c[2]) * (300.0 / 420.0)
    ours = M.place_from_layout(theirs, K2, K, c[2] / 1.7)
    assert np.abs(ours - true).max() < 1e-9


def test_hybrid_keeps_rotation_and_repairs_translation():
    x0, n = np.array([0.4, 0.1, 0.8]), 20
    truth = np.stack([P.shift([0.01 * i, 0, 0.005 * i]) @ P.about(P.turn(UP, 3 * i), x0) for i in range(n)])
    centres = (truth @ np.r_[x0, 1])[:, :3]
    drift = np.stack([P.shift([0, 0.004 * i, 0]) for i in range(n)]) @ truth
    H = M.hybrid_trajectory(drift, centres)
    assert np.abs(H - truth).max() < 1e-9
    assert np.abs(M.simple_trajectory(centres)[-1][:3, :3] - np.eye(3)).max() == 0


def test_camera_motion_is_removed():
    rng = np.random.default_rng(2)
    W = P.shift([0, 0, 1.4]) @ P.about(P.turn([1, 0, 0], -120), np.zeros(3))
    cams = np.stack([P.shift(0.01 * i * np.array([1, 0.5, 0])) @ P.about(P.turn([0, 1, 0], i), np.zeros(3)) for i in range(10)])
    x = np.r_[rng.uniform(-0.2, 0.2, 3) + [0, 0, 0.8], 1]          # a point that never moves
    # As seen by a pipeline that takes camera t for camera 0:
    in_cam = np.linalg.inv(cams) @ cams[0] @ np.linalg.inv(W) @ x
    D = np.stack([P.shift((W @ c)[:3] - x[:3]) for c in in_cam])
    seen = np.linalg.norm((D @ x)[:, :3] - x[:3], axis=1)
    fixed = np.linalg.norm((M.compensate_camera(D, W, cams) @ x)[:, :3] - x[:3], axis=1)
    assert seen[-1] > 0.05 and fixed.max() < 1e-9


def test_contact_pixel_inside_and_outside():
    m = np.zeros((40, 40), bool)
    m[10:30, 10:30] = True
    assert np.allclose(M.contact_pixel(np.array([[15.0, 15], [17, 15], [2, 2]]), m), [16, 15])
    x, y = M.contact_pixel(np.array([[5.0, 20]]), m)
    assert (x, y) == (12, 20)  # two pixels inside the edge, not on it


def test_hand_follows_the_object_rigidly():
    obj, hand = P.shift([0.4, 0, 0.8]), P.shift([0.4, 0, 0.9]) @ P.about(P.turn([1, 0, 0], 180), np.zeros(3))
    goals = np.stack([P.shift([0, 0.1, 0.05]) @ P.about(P.turn(UP, a), obj[:3, 3]) @ obj for a in (0, 30)])
    h = M.hand_goals(goals, obj, hand)
    assert np.allclose(np.linalg.inv(goals) @ h, np.linalg.inv(obj) @ hand)


def test_lift_check_needs_up_not_down():
    a, b = np.eye(4), P.shift([0, 0, 0.12])
    assert M.lift_check(a, b, a, P.shift([0, 0, 0.11]))["ok"]
    assert not M.lift_check(a, b, a, a)["ok"]
    assert not M.lift_check(a, P.shift([0, 0, -0.12]), a, P.shift([0, 0, -0.12]))["ok"]
    assert not M.lift_check(a, b, a, P.shift([0.03, 0, 0.12]))["no_slip"]


def test_base_ring_leaves_the_view_free():
    obj, cam = np.array([0.0, 0, 0.75]), np.array([0.0, -1.2, 1.4])
    B = M.base_ring(obj, cam)
    assert len(B) > 0 and (B[:, 1] <= 1e-9).all() and (np.abs(B[:, 0]) > 0.08).all()


def lift_over(n=41, wobble=0.004):
    """A path 20 cm along x with a 15 cm arch; y leaves by 3 cm and comes back to `wobble`."""
    t = np.linspace(0, 1, n)
    P3 = np.stack([0.2 * t, 0.03 * np.sin(np.pi * t) + wobble * t, 0.15 * np.sin(np.pi * t)], 1)
    return np.stack([P.shift(p) for p in P3])


def test_retarget_hits_both_ends():
    D, x0 = lift_over(), np.array([0.3, -0.1, 0.78])
    s, e = P.shift([0.04, -0.02, 0]), P.shift([0.0, 0.1, 0]) @ P.about(P.turn(UP, 25), x0)
    N = M.retarget(D, s, e, x0)
    ends = (N @ np.r_[x0, 1])[[0, -1], :3]
    assert np.allclose(ends[0], x0 + [0.04, -0.02, 0])
    assert np.allclose(ends[1], (e @ D[-1] @ np.r_[x0, 1])[:3])
    assert np.allclose(M.retarget(D, np.eye(4), np.eye(4), x0), D)


@needs_upstream
def test_upstream_retarget_equals_ours_on_a_straight_path_and_blows_up_on_a_return():
    up = U.retargeter()
    t = np.linspace(0, 1, 21)
    straight = np.stack([P.shift([0.2 * a, 0.1 * a, 0.05 * a]) for a in t])
    s, e = P.shift([0.03, 0, 0]), P.shift([0, 0.05, 0])
    a = up.compute_new_traj(s, e, straight)
    assert np.abs(a - M.retarget(straight, s, e, np.zeros(3))).max() < 1e-6
    D = lift_over()
    e = P.shift([0, 0.10, 0])
    theirs = up.compute_new_traj(np.eye(4), e, D)[:, 1, 3]
    ours = M.retarget(D, np.eye(4), e, np.zeros(3))[:, 1, 3]
    assert theirs.max() > 0.5 and ours.max() < 0.12  # y goal 0.104 m


def upstream_demo(tmp_path, turn_deg=0.0):
    """Run upstream demo_motion_process on a cup that a hand moves 30 cm onto a plate, and turns on the way."""
    sim, scene, mot = (tmp_path / "outputs/k" / n for n in ("simulation", "scene", "motion"))
    rec = tmp_path / "outputs/k/reconstruction"
    for d in (sim, scene, mot, rec):
        d.mkdir(parents=True)
    n, objs = 12, {}
    for oid, name, x, move_x in ((1, "cup", 0.0, 0.3), (2, "plate", 0.3, 0.0)):
        trimesh.creation.box([0.06, 0.06, 0.06]).apply_translation([x, 0, 0.03]).export(sim / f"{name}.glb")
        s = [min(i / 7, 1) for i in range(n)]
        D = np.stack([P.shift([move_x * a, 0, 0]) @ P.about(P.turn(UP, turn_deg * a * (oid == 1)), np.zeros(3)) for a in s])
        objs[str(oid)] = {"oid": oid, "name": name, "optimized": str(sim / f"{name}.glb")}
        for k in ("fdpose_trajs", "simple_trajs", "hybrid_trajs"):
            np.save(rec / f"{oid}_{k}.npy", D)
            objs[str(oid)][k] = str(rec / f"{oid}_{k}.npy")
    js = {"objects": objs, "camera": {"camera_opencv_to_world": np.eye(4).tolist()}, "task_desc": [],
          "scene_mesh": {"optimized": str(sim / "plate.glb")}}
    (sim / "scene.json").write_text(json.dumps(js))
    m = np.ones((4, 4), bool)
    hands = [m if 2 <= i <= 8 else None for i in range(n)]
    sd = {"extrinsics": np.repeat(np.eye(4)[None], n, 0), "height": 4, "width": 4, "n_frames": n, "info": {},
          "mask": {i: {1: {"mask": m}, 2: {"mask": m}} for i in range(n)}, "motion": {"hand_masks": hands, "has_hand": True}}
    up = U.motion(tmp_path)
    up.demo_motion_process(["k"], {"k": sd}, {"k": {"manipulated_oid": "1", "traj_key": None, "num_frames": 7}})
    return up, sim, json.loads((sim / "scene.json").read_text())


@needs_upstream
def test_upstream_task_type_never_finds_the_target(tmp_path):
    """demo_motion_process compares JSON keys (text) with isinstance(oid, int): a cup on a plate is no target."""
    up, sim, out = upstream_demo(tmp_path)
    end = trimesh.load(sim / "1_cup_end.glb", force="mesh").bounds
    plate = trimesh.load(sim / "plate.glb", force="mesh").bounds
    assert up.determine_stacking_bbox(end, plate)                       # the cup ends on the plate
    assert out["end_related"] == [] and out["task_type"] == "simple_pick_place"  # and yet no target


@needs_upstream
def test_upstream_turn_limit_compares_radians_with_180(tmp_path):
    """A turn of 270 degrees is over the limit of 180, but its sum is 4.7 radians."""
    assert upstream_demo(tmp_path, turn_deg=270)[2]["traj_key"] == "fdpose_trajs_recomputed"
    assert M.choose_trajectory(np.radians(270), 0.0, 0.0) == "simple"


@needs_upstream
def test_upstream_gravity_alignment_misses_the_opposite_direction():
    from real2sim2real.core.geometry import gravity_alignment
    up = U.functions("reconstruction/steps/scenario_construction.py", ["gravity_alignment"],
                     {"np": np, "transforms3d": U.TRANSFORMS3D})
    down = np.array([0.0, 0.0, -1.0])
    assert np.allclose(up.gravity_alignment(down)[0][:3, :3] @ down, down)  # still points down
    assert np.allclose(gravity_alignment(down) @ down, UP)


# -- the plugin --------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tilted(tmp_path_factory):
    from real2sim2real.openreal2sim.experiments import disturb
    b = SceneBundle(tmp_path_factory.mktemp("rest") / "scene").create()
    dispatch.run(b, "capture.synthetic", {"n_frames": 10, "width": 160, "height": 120})
    dispatch.run(b, "assets.truth")
    truth = json.loads((b.stage_dir("assets") / "instances.json").read_text())
    disturb(b, np.random.default_rng(3), tilt_deg=15, height_m=0.02)
    return b, truth


def test_plugin_makes_a_disturbed_scene_stable(tilted):
    b, truth = tilted
    settled = {}
    for assets in ("assets.disturbed", "assets.rest"):
        if assets == "assets.rest":
            r = dispatch.run(b, assets, {"base": "assets.disturbed"})
            assert r["objects"] == r["rested"] == 4
        b.select("assets", assets)
        for p in ("physics.truth", "curate.truth", "export.mujoco_urdf"):
            dispatch.run(b, p, {"settle_seconds": 2.0} if p.startswith("export") else None)
        settled[assets] = json.loads((b.stage_dir("export") / "sim_report.json").read_text())["all_stable"]
    assert settled == {"assets.disturbed": False, "assets.rest": True}
    inst = json.loads((b.stage_dir("assets", "assets.rest") / "instances.json").read_text())
    for o, t in zip(inst["objects"], truth["objects"]):
        assert abs(o["position"][2] - t["position"][2]) < 0.002, o["id"]


def test_plugin_drops_a_free_object_and_keeps_a_stack(tilted):
    b, truth = tilted
    d = b.root / "assets" / "assets.stacked"
    import shutil
    shutil.copytree(b.stage_dir("assets", "assets.truth"), d)
    inst = json.loads((d / "instances.json").read_text())
    small = [o for o in inst["objects"] if o["id"] != "table"]
    lower, upper, free = small[:3]
    top = trimesh.load(d / lower["mesh"], force="mesh").bounds[1, 2] + lower["position"][2]
    half = -trimesh.load(d / upper["mesh"], force="mesh").bounds[0, 2]
    upper["position"] = [*lower["position"][:2], top + half]
    free["position"][2] += 0.04
    (d / "instances.json").write_text(json.dumps(inst))
    dispatch.run(b, "assets.rest", {"base": "assets.stacked"}, select=False)
    rep = json.loads((b.stage_dir("assets", "assets.rest") / "rest_report.json").read_text())
    act = {r["id"]: r["action"] for r in rep["objects"]}
    assert act[upper["id"]] == "left" and act[free["id"]] == "rested"


def test_plugin_twins_path_runs_from_the_photos(tmp_path):
    """Photos, metric depth and masks reach the scorer: a shifted object fits better after the plugin.

    An object that fills fewer than 50 mask pixels in every photo is skipped by the search."""
    from real2sim2real.plugins.assets_rest import _pose, _set_pose
    b = SceneBundle(tmp_path / "s").create()
    dispatch.run(b, "capture.synthetic", {"n_frames": 10, "width": 160, "height": 120})
    for p in ("poses.arkit", "metric.gravity_floor", "segment.truth", "assets.truth"):
        dispatch.run(b, p)
    d = b.stage_dir("assets", "assets.truth")
    inst = json.loads((d / "instances.json").read_text())
    for o in inst["objects"]:
        if o["id"] != "table":
            _set_pose(o, P.shift([0.01, 0, 0]) @ _pose(o))
    (d / "instances.json").write_text(json.dumps(inst))
    dispatch.run(b, "assets.rest", {"base": "assets.truth", "twins": True, "n_views": 2})
    rows = json.loads((b.stage_dir("assets", "assets.rest") / "rest_report.json").read_text())["objects"]
    seen = [r for r in rows if "views" in r]
    assert len(seen) >= 2 and all(r["refined_cost"] < r["costs"]["seed"] for r in seen)


def test_a_wide_object_is_no_support_when_the_table_is_marked(tmp_path):
    from real2sim2real.plugins.assets_rest import _supports
    rows = []
    for name, size in (("table", 1.0), ("toy", 0.4)):
        trimesh.creation.box([size, size, 0.1]).export(tmp_path / f"{name}.obj")
        rows.append({"id": name, "collision": [f"{name}.obj"], "position": [0, 0, 0]})
    assert [r["id"] for r in _supports({"objects": rows}, tmp_path, None, 0.3)] == ["table", "toy"]
    rows[0]["kind"] = "support"
    assert [r["id"] for r in _supports({"objects": rows}, tmp_path, None, 0.3)] == ["table"]
