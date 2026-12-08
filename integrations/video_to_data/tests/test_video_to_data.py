"""Tests of the lesson. Run from the repository root:

    pixi run --frozen -e pai python -m pytest integrations/video_to_data/tests -q

Three tests compare the lesson with code of the submodule third_party/video_to_data. They skip when the
submodule or the package that the upstream code needs (torch, Warp) is not there.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from integrations.video_to_data import demo, ground, pipeline, reconstruct, retarget, scene, segment, wrench
from integrations.video_to_data.geometry import kabsch, keypoint_error, nearest_on_box, quat_to_mat, rotation_angle

HERE = Path(__file__).resolve().parents[1]
SUBMODULE = HERE.parents[1] / "third_party" / "video_to_data" / "robotic_grounding"


def upstream_functions(relative: str, names: tuple[str, ...], namespace: dict) -> dict:
    """Take single functions out of an upstream file. The files import Isaac Lab at the top, so an import fails."""
    path = SUBMODULE / relative
    if not path.exists():
        pytest.skip("the submodule third_party/video_to_data is not checked out")
    tree = ast.parse(path.read_text())
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(body) == len(names)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102
    return namespace


@pytest.fixture(scope="module")
def video():
    return demo.load_video()


@pytest.fixture(scope="module")
def truth():
    return demo.load_truth()


@pytest.fixture(scope="module")
def chain(video):
    return pipeline.run(video)


@pytest.fixture(scope="module")
def sim():
    return ground.RobotSim()


# ------------------------------------------------------------------------------------------------ stage 0


def test_demo_files(video, truth):
    assert video["rgb"].shape == (57, scene.IMAGE_HEIGHT, scene.IMAGE_WIDTH, 3)
    assert video["depth"].shape == video["rgb"].shape[:3]
    assert truth["box_pos"].shape == (113, 3)
    assert truth["box_pos"][:, 2].max() - truth["box_pos"][0, 2] > 0.09  # the box goes up
    assert abs(truth["box_pos"][-1, 1] - 0.15) < 0.005  # and 15 cm to the side


def test_demo_runs_again_without_renderer(truth):
    again, no_video = demo.run_demo(render=False)
    assert no_video is None
    assert np.abs(again["box_pos"] - truth["box_pos"]).max() < 0.003  # MuJoCo versions differ a little


# ------------------------------------------------------------------------------------------------ stage 1


def test_fill_gaps_bridges_14_frames_and_not_15():
    mask = np.ones(100, dtype=bool)
    mask[20:34] = False
    mask[60:75] = False
    filled = segment.fill_gaps(mask, 15)
    assert filled[20:34].all() and not filled[60:75].any()


def test_fill_gaps_keeps_breaks_at_the_ends():
    mask = np.array([False, False, True, True, False, False])
    assert np.array_equal(segment.fill_gaps(mask, 15), mask)


def test_segment_rules_equal_upstream():
    up = upstream_functions("scripts/segment_to_atomic.py", ("detect_contact", "fill_gaps"), {"np": np})
    rng = np.random.default_rng(0)
    for _ in range(200):
        tips = rng.uniform(0.0, 0.06, (int(rng.integers(5, 120)), 5))
        mask = segment.detect_contact(tips, 0.02)
        assert np.array_equal(mask, up["detect_contact"](tips, 0.02))
        gap = int(rng.integers(0, 20))
        assert np.array_equal(segment.fill_gaps(mask, gap), up["fill_gaps"](mask, gap))


def test_clip_holds_the_true_contact(chain, truth):
    true_contact = truth["contact_force"].max(axis=1) > 0
    assert len(chain["clips"]) == 1
    first, last = chain["clips"][0]
    assert first <= np.flatnonzero(true_contact)[0] and last > np.flatnonzero(true_contact)[-1]
    assert segment.interval_iou(chain["demo_contact"], true_contact) > 0.95


# ------------------------------------------------------------------------------------------------ stage 2


def test_backproject_is_the_inverse_of_project(video):
    point = np.array([0.03, -0.02, 0.6])
    u, v = reconstruct.project(point, video["K"])
    assert np.allclose(reconstruct.backproject(u, v, point[2], video["K"]), point)


def test_keypoints_without_noise(video, truth):
    result = reconstruct.reconstruct(video, depth_sigma=0.0)
    error = np.linalg.norm(result["keypoints"] - truth["keypoints"][video["frame_index"]], axis=-1)
    assert np.nanmax(error) < 0.004
    assert np.nanmean(error) < 0.001


def test_box_pose_without_noise(video, truth):
    result = reconstruct.reconstruct(video, depth_sigma=0.0)
    frames = video["frame_index"]
    assert np.linalg.norm(result["box_pos"] - truth["box_pos"][frames], axis=1).max() < 0.002
    angles = [rotation_angle(r, quat_to_mat(q)) for r, q in zip(result["box_rot"], truth["box_quat"][frames])]
    assert np.degrees(max(angles)) < 1.5


def test_hand_model_fills_the_hidden_finger(video, truth):
    raw = reconstruct.reconstruct(video, depth_sigma=0.0)
    middle = raw["names"].index("middle")
    assert raw["visible"][:, middle].mean() < 0.5  # the index finger hides the middle finger most of the time
    filled = reconstruct.fill_hidden(raw)
    assert np.isfinite(filled["keypoints"]).all()
    error = np.linalg.norm(filled["keypoints"][:, middle] - truth["keypoints"][video["frame_index"], middle], axis=1)
    assert error.max() < 0.004


def test_kabsch_finds_pose_and_scale():
    rng = np.random.default_rng(1)
    shape = rng.normal(size=(6, 3))
    rot = quat_to_mat([0.9, 0.1, -0.3, 0.2])
    seen = 0.27 * shape @ rot.T + [0.1, -0.2, 0.5]
    r, t, s = kabsch(shape, seen, with_scale=True)
    assert np.allclose(r, rot) and np.allclose(t, [0.1, -0.2, 0.5]) and abs(s - 0.27) < 1e-9


def test_shift_along_the_ray_removes_a_depth_error():
    points = np.array([[0.02, 0.01, 0.60], [-0.01, 0.03, 0.62], [0.0, -0.02, 0.61]])
    ray = points.mean(axis=0) / np.linalg.norm(points.mean(axis=0))
    moved, shift = reconstruct.align_along_ray(points + 0.05 * ray, points[:, 2])
    assert abs(shift + 0.05) < 1e-9 and np.allclose(moved, points)


# ------------------------------------------------------------------------------------------------ stage 3


def test_retarget_reaches_the_fingertips(chain):
    result = chain["retarget"]
    assert max(result["residual"][k].max() for k in ("tip_pad_l", "tip_pad_r")) < 0.002
    assert result["iterations"].max() <= retarget.MAX_ITERATIONS
    assert (chain["q_ref"] >= scene.GRIPPER_LOWER - 1e-9).all() and (chain["q_ref"] <= scene.GRIPPER_UPPER + 1e-9).all()


def test_retargeted_pads_do_not_touch_the_box(chain):
    kin = retarget.GripperKinematics()
    step = int(np.flatnonzero(chain["demo_contact"])[30])
    points = kin.forward(chain["q_ref"][step])
    local = chain["box_rot"][step].T @ (points["tip_pad_r"] - chain["box_pos"][step])
    assert nearest_on_box(local, scene.BOX_HALF)[2] > 0.005  # the pad is more than 5 mm away from the box


def test_jacobian_agrees_with_finite_differences():
    kin = retarget.GripperKinematics()
    q = np.array([0.02, 0.05, 0.1, 0.3, 0.01, 0.02])
    base = kin.forward(q)["tip_pad_r"]
    jac = kin.jacobian("tip_pad_r")
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = 1e-6
        numeric = (kin.forward(q + dq)["tip_pad_r"] - base) / 1e-6
        assert np.allclose(numeric, jac[:, i], atol=1e-5)
        kin.forward(q)


# ------------------------------------------------------------------------------------------------ stage 4

PINCH = (np.array([[0.0, -0.03, 0.01], [0.018, 0.03, 0.01], [-0.018, 0.03, 0.01]]),
         np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, -1.0, 0.0]]))
TWO_POINTS = (np.array([[0.0, -0.03, 0.0], [0.0, 0.03, 0.0]]), np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]))


def test_cone_edges_are_unit_forces_inside_the_cone():
    normal = np.array([0.2, -0.5, 0.84])
    normal /= np.linalg.norm(normal)
    edges = wrench.cone_edges(normal, mu=0.3, edges=8)
    assert edges.shape == (9, 3) and np.allclose(np.linalg.norm(edges, axis=1), 1.0)
    assert np.allclose(edges[-1], normal)
    tangent = np.linalg.norm(edges - (edges @ normal)[:, None] * normal, axis=1)
    assert np.allclose(tangent[:-1] / (edges[:-1] @ normal), 0.3)  # on the rim: side force = mu * normal force


def test_support_is_the_largest_projection_and_never_negative():
    directions = wrench.sample_directions(64)
    w = wrench.wrench_matrix(*PINCH, radius=scene.BOX_RADIUS)
    assert w.shape == (6, 3 * 9)
    fingerprint = wrench.support(directions, *PINCH, scene.BOX_RADIUS)
    assert np.allclose(fingerprint, np.maximum((directions @ w).max(axis=1), 0.0)) and (fingerprint >= 0).all()


def test_no_contact_gives_an_empty_fingerprint():
    directions = wrench.sample_directions(32)
    assert not wrench.support(directions, np.zeros((4, 3)), np.zeros((4, 3)), 0.1).any()


def test_rewards_for_equal_and_for_missing_contacts():
    directions = wrench.sample_directions()
    demo_print = wrench.support(directions, *PINCH, scene.BOX_RADIUS)
    nothing = np.zeros_like(demo_print)
    assert wrench.cws_reward(demo_print, demo_print) == pytest.approx(1.0)
    assert wrench.cws_reward_report(demo_print, demo_print) == pytest.approx(1.0)
    assert wrench.cws_reward(demo_print, nothing) == 0.0 and wrench.missed_contact(demo_print, nothing) == 1.0
    assert wrench.unintended_contact(nothing, demo_print) > 1.0 and wrench.unintended_contact(demo_print, demo_print) == 0.0


def test_reward_does_not_need_the_same_number_of_contacts():
    directions = wrench.sample_directions()
    demo_print = wrench.support(directions, *PINCH, scene.BOX_RADIUS)
    two = wrench.support(directions, *TWO_POINTS, scene.BOX_RADIUS)
    assert wrench.cws_reward(demo_print, two) > 0.9


def test_reward_sees_the_corner_and_the_location_reward_does_not():
    directions = wrench.sample_directions()
    demo_print = wrench.support(directions, *TWO_POINTS, scene.BOX_RADIUS)
    thumb = (TWO_POINTS[0][0], TWO_POINTS[1][0])
    before = (np.array([thumb[0], [0.029, 0.03, 0.0]]), np.array([thumb[1], [0.0, -1.0, 0.0]]))
    after = (np.array([thumb[0], [0.03, 0.029, 0.0]]), np.array([thumb[1], [-1.0, 0.0, 0.0]]))
    reward = [wrench.cws_reward(demo_print, wrench.support(directions, *c, scene.BOX_RADIUS)) for c in (before, after)]
    place = [wrench.location_reward(TWO_POINTS[0], c[0]) for c in (before, after)]
    assert reward[0] - reward[1] > 0.2  # 1.4 mm along the surface, around the corner
    assert abs(place[0] - place[1]) < 0.03


def test_force_closure_number():
    assert wrench.epsilon_exact(*TWO_POINTS, scene.BOX_RADIUS) == 0.0  # two points cannot stop a spin about their line
    exact = wrench.epsilon_exact(*PINCH, scene.BOX_RADIUS)
    assert exact > 0.005
    sampled = [wrench.epsilon_sampled(wrench.support(wrench.sample_directions(n), *PINCH, scene.BOX_RADIUS)) for n in (64, 4096)]
    assert sampled[0] >= sampled[1] >= exact  # the sampled number is an upper bound


def test_fingerprint_agrees_with_the_torch_copy_of_upstream():
    torch = pytest.importorskip("torch")
    names = ("compute_tangent_basis", "compute_friction_cone_edges", "compute_wrench_space", "compute_wrench_space_support_function")
    up = upstream_functions("source/robotic_grounding/robotic_grounding/tasks/v2d/mdp/utils.py", names, {"torch": torch, "np": np})
    rng = np.random.default_rng(3)
    directions = wrench.sample_directions(256)
    angles = torch.linspace(0.0, 2.0 * np.pi, wrench.NUM_EDGES + 1, dtype=torch.float64)[:-1]
    worst = 0.0
    for mu in (0.1, 0.5):
        points = rng.uniform(-0.05, 0.05, (20, 6, 3))
        normals = rng.normal(size=(20, 6, 3))
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        normals[:, 4:] = 0.0  # two empty slots
        space = up["compute_wrench_space"](torch.tensor(points), torch.tensor(normals), torch.cos(angles).view(1, -1, 1),
                                           torch.sin(angles).view(1, -1, 1), 0.07, mu)
        theirs = up["compute_wrench_space_support_function"](space, torch.tensor(directions)).numpy()
        ours = np.stack([wrench.support(directions, p, n, 0.07, mu) for p, n in zip(points, normals)])
        worst = max(worst, float(np.abs(theirs - ours).max()))
    # The torch copy (Isaac Lab side) and the Warp copy (FlashCHORD side) build the same cone edges.
    print(f"largest difference to the torch copy: {worst:.2e}")
    assert worst < 1e-9


def test_live_oracle_against_the_warp_kernels(tmp_path):
    pytest.importorskip("warp")
    pytest.importorskip("flash_chord")
    from integrations.video_to_data import upstream_oracle

    if not upstream_oracle.SEQUENCE.exists():
        pytest.skip("the submodule third_party/video_to_data is not checked out")
    assert upstream_oracle.main(["--device", "cpu", "--out", str(tmp_path / "oracle.json")]) == 0
    result = json.loads((tmp_path / "oracle.json").read_text())
    assert result["fingerprint"]["max_abs_difference"] < 1e-5 and result["fingerprint"]["active_flags_equal"]
    assert max(v["max_abs_difference"] for v in result["reward_terms"].values()) < 1e-5


# ------------------------------------------------------------------------------------------------ stage 5


def test_retargeted_motion_alone_fails_and_a_squeeze_solves(chain, sim, truth):
    args = (chain["q_ref"], chain["box_pos"], chain["box_rot"], chain["prints"], chain["directions"])
    alone = ground.summarize(sim.rollout(*args, None, 0.0))
    assert not alone["solved"] and alone["keypoint_error_cm"] > 5.0 and alone["max_normal_force_n"] < 0.5
    roll = sim.rollout(*args, ground.squeeze(0.012), 0.0)
    fixed = ground.summarize(roll)
    assert fixed["solved"] and fixed["keypoint_error_cm"] < 1.0 and fixed["cws_in_contact"] > 0.8
    true_rot = quat_to_mat(truth["box_quat"][-1])
    assert keypoint_error(roll["box_pos"][-1], roll["box_rot"][-1], truth["box_pos"][-1], true_rot) < 0.01


def test_helper_moves_the_box_without_a_grip(chain, sim):
    args = (chain["q_ref"], chain["box_pos"], chain["box_rot"], chain["prints"], chain["directions"])
    helped = ground.summarize(sim.rollout(*args, None, 1.0))
    assert helped["solved"] and helped["object_reward"] > 0.85  # the object term is content
    assert helped["cws_in_contact"] < 0.3 and helped["missed"] > 0.3  # the contact terms are not


def test_helper_wrench_is_zero_at_scale_zero(chain, sim):
    sim.rollout(chain["q_ref"][:3], chain["box_pos"][:3], chain["box_rot"][:3], None, None, None, 0.0)
    assert not sim._voc_wrench(chain["box_pos"][2] + 0.1, chain["box_rot"][2], 0.0).any()
    lifted = sim._voc_wrench(chain["box_pos"][2] + [0.0, 0.0, 0.1], chain["box_rot"][2], 1.0)
    assert lifted[2] > 4.0  # spring 50 N/m times 0.1 m, plus the weight of the box


def test_helper_alone_carries_the_box_along_the_reference(chain, sim):
    far_away = np.tile(np.array([0.2, -0.2, 0.3, 0.0, 0.0, 0.0]), (len(chain["q_ref"]), 1))  # the gripper stays away
    roll = sim.rollout(far_away, chain["box_pos"], chain["box_rot"], None, None, None, 1.0)
    assert roll["keypoint_error"].max() < 0.03 and roll["rot_error_deg"].max() < 5.0
    assert roll["normal_force"].max() == 0.0


def test_best_residual_takes_the_first_of_equal_candidates():
    rows = [{"squeeze_mm": 0.0, "r": 1.0}, {"squeeze_mm": 2.0, "r": 1.0}, {"squeeze_mm": 4.0, "r": 0.5}]
    assert ground.best_residual(rows, "r")["squeeze_mm"] == 0.0


# ------------------------------------------------------------------------------------------------ stage 6


def test_export_writes_a_dataset_that_reads_back(chain, sim, tmp_path):
    pytest.importorskip("pyarrow")
    from integrations.video_to_data import export

    roll = sim.rollout(chain["q_ref"], chain["box_pos"], chain["box_rot"], None, None, ground.squeeze(0.012), 0.0)
    info = export.write_episode(roll, tmp_path)
    back = export.read_episode(tmp_path)
    assert info["codebase_version"] == "v3.0" and back["rows"] == len(chain["q_ref"])
    assert back["state"].shape == (113, 13) and back["action"].shape == (113, 6)
    assert np.allclose(back["action"], roll["command"], atol=1e-6)
    assert np.allclose(np.diff(back["timestamp"]), 0.05, atol=1e-6)
    for name in ("meta/info.json", "meta/stats.json", "meta/tasks.jsonl", "meta/episodes/chunk-000/file-000.parquet"):
        assert (tmp_path / name).exists()


# ------------------------------------------------------------------------------------------------ result files


def test_result_files_hold_the_claims_of_the_readme():
    results = json.loads((HERE / "results" / "results.json").read_text())
    g = results["ground"]
    assert not g["open_loop_no_helper"]["solved"] and g["open_loop_full_helper"]["solved"]
    assert g["squeeze_12mm_no_helper"]["solved"]
    assert all(v["solved_open_loop"] == 0 and v["solved_reward_with_contact"] == 3 for v in results["noise"].values())
    oracle = json.loads((HERE / "results" / "upstream_oracle.json").read_text())
    assert oracle["fingerprint"]["max_abs_difference"] < 1e-5
