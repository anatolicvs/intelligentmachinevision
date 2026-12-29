"""Tests of lesson 08 (ours). They run against solution.py, or against exercise.py with PAI_TARGET=exercise.

Oracles: SciPy (the normal distribution, Kolmogorov-Smirnov, Pearson), Monte Carlo with binomial error bars, the
projected corners of a box (lesson 07 project() and a Delaunay hull), scenes built so that the answer is exact,
scikit-learn (average_precision_score) and Ultralytics (compute_ap). The solution may use none of them ([forbid]).
"""

import math

import numpy as np
import pytest

from physical_ai import course

helpers = course.sibling(__file__, "helpers")
L07, H07 = helpers.L07, helpers.H07
Shape, Camera = H07.Shape, H07.Camera


# ---------------------------------------------------------------- Ex 1: check the randomizer before you render
def test_ex1_a_normal_light_is_negative_43_percent_of_the_time(mod, rng):
    from scipy.stats import norm
    dist = helpers.PAGE_RANDOMIZER["light_intensity"]
    out = mod.audit(dist)
    p = norm.cdf(-dist["mean"] / dist["std"])
    assert out["negative_share"] == pytest.approx(p, abs=1e-12)
    assert round(out["negative_share"], 4) == 0.4338
    n = 200_000
    share = np.mean(rng.normal(dist["mean"], dist["std"], n) < 0.0)
    assert abs(share - p) < 3.0 * math.sqrt(p * (1.0 - p) / n)               # three binomial standard errors
    assert out["mean"] == dist["mean"] and out["std"] == dist["std"] and not out["constant"]


def test_ex1_visible_share_and_a_constant_uniform(mod):
    assert mod.audit(helpers.PAGE_RANDOMIZER["light_visible"])["mean"] == pytest.approx(0.25, abs=1e-15)
    scale = mod.audit(helpers.PAGE_RANDOMIZER["object_scale"])
    assert scale["constant"] and scale["std"] == 0.0 and scale["mean"] == pytest.approx(0.01)
    yaw = mod.audit(helpers.PAGE_RANDOMIZER["object_yaw_deg"])
    assert yaw["std"] == pytest.approx(360.0 / math.sqrt(12.0)) and yaw["negative_share"] == 0.0
    assert mod.audit({"kind": "uniform", "low": -1.0, "high": 3.0})["negative_share"] == pytest.approx(0.25)


def test_ex1_exposure_stops_are_not_uniform_in_brightness(mod, rng):
    out = mod.exposure_factor(-4.0, 3.0)
    assert out["darker_share"] == pytest.approx(4.0 / 7.0, abs=1e-15)
    assert out["median"] == pytest.approx(2.0 ** -0.5, abs=1e-15)
    assert out["mean"] == pytest.approx((8.0 - 1.0 / 16.0) / (7.0 * math.log(2.0)), rel=1e-12)
    factor = 2.0 ** rng.uniform(-4.0, 3.0, 400_000)
    assert abs(factor.mean() - out["mean"]) < 3.0 * factor.std() / math.sqrt(len(factor))
    assert abs(np.mean(factor < 1.0) - out["darker_share"]) < 3.0 * math.sqrt(4 * 3 / 49 / len(factor))
    assert (out["min"], out["max"]) == (1.0 / 16.0, 8.0)


def test_ex1_one_draw_per_call_couples_the_environments(mod, rng):
    """Both variants have uniform marginals (Kolmogorov-Smirnov); only one draw per env gives independent envs."""
    from scipy.stats import kstest, pearsonr
    n = 4000
    per_env = mod.reset_draws(rng, n, 2, -0.02, 0.02, per_env=True)
    per_call = mod.reset_draws(rng, n, 2, -0.02, 0.02, per_env=False)
    assert per_env.shape == per_call.shape == (n, 2)
    for draws in (per_env, per_call):
        for column in draws.T:
            assert kstest(column, "uniform", args=(-0.02, 0.04)).pvalue > 1e-3
    assert pearsonr(per_env[:, 0], per_env[:, 1]).pvalue > 1e-3              # no evidence against independence
    assert np.array_equal(per_call[:, 0], per_call[:, 1])                    # one value for all envs


# ---------------------------------------------------------------- Ex 2: labels come from the ID image
def test_ex2_label_image(mod):
    ids = np.array([[-1, 0, 1], [2, 2, -1]])
    table = np.array([1, 3, 2])
    assert np.array_equal(mod.label_image(ids, table), [[0, 1, 3], [2, 2, 0]])


def test_ex2_the_box_of_a_box_is_the_hull_of_its_corners(mod, rng):
    """A convex object alone: its mask is the set of pixel centers inside the hull of its projected corners."""
    from scipy.spatial import Delaunay
    for _ in range(6):
        half = rng.uniform(0.15, 0.4, 3)
        shape = Shape("box", (rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), half[2]), tuple(half),
                      H07.rot_z(rng.uniform(0, 2 * math.pi)))
        angle = rng.uniform(0, 2 * math.pi)
        cam = helpers.camera((3.5 * math.cos(angle), 3.5 * math.sin(angle), rng.uniform(1.0, 2.5)), width=160,
                             height=120)
        ids = L07.render([shape], cam)["ids"]
        K = L07.intrinsics(cam.focal_length, cam.horizontal_aperture, cam.vertical_aperture, cam.width, cam.height)
        corners = L07.project((helpers.box_corners(shape) - cam.pos) @ cam.rot, K)
        u, v = np.meshgrid(np.arange(cam.width) + 0.5, np.arange(cam.height) + 0.5)
        inside = Delaunay(corners).find_simplex(np.stack([u.ravel(), v.ravel()], 1)) >= 0
        rows, cols = np.nonzero(inside.reshape(ids.shape))
        expected = (int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1)
        assert mod.boxes_from_ids(ids) == {0: expected}


def test_ex2_a_wall_half_hidden_is_half_occluded(mod):
    """Built so that the answer is exact: a near board covers every wall pixel left of the image center."""
    cam = Camera(24.0, 36.0, 27.0, 64, 48)                                    # identity pose: looks along -Z
    wall = Shape("box", (0.0, 0.0, -5.0), (2.0, 2.0, 0.1))
    board = Shape("box", (-1.0, 0.0, -3.0), (1.0, 2.0, 0.1))                 # x from -2 to 0: the left half
    scene = [board, wall]
    ids = L07.render(scene, cam)["ids"]
    solo = helpers.solo_counts(scene, cam, [0, 1])
    wide = helpers.wide_counts(scene, cam, [0, 1], margin=16)
    out = mod.visibility(ids, solo, wide)
    assert out[1]["occlusion"] == pytest.approx(0.5, abs=1e-15)
    assert out[0]["occlusion"] == pytest.approx(0.0, abs=1e-15)


def test_ex2_a_box_on_the_image_border_is_half_truncated(mod):
    """A thin board whose image is centered on the left border: half of its pixels lie outside the image."""
    cam = Camera(24.0, 36.0, 27.0, 64, 48)
    fx = 64 * 24.0 / 36.0
    board = Shape("box", (-32.0 * 5.0 / fx, 0.0, -5.0), (10.25 * 5.0 / fx, 8.25 * 5.0 / fx, 1e-4))
    ids = L07.render([board], cam)["ids"]
    out = mod.visibility(ids, helpers.solo_counts([board], cam, [0]), helpers.wide_counts([board], cam, [0], 32))
    assert out[0]["truncation"] == pytest.approx(0.5, abs=1e-15)
    assert out[0]["occlusion"] == pytest.approx(0.0, abs=1e-15)
    assert mod.boxes_from_ids(ids)[0][0] == 0                                  # the box starts at the border


def test_ex2_kitti_round_trip(mod):
    rows = [{"type": "crate", "truncation": 0.0, "occlusion": 0.05, "box": (10.0, 20.25, 55.5, 80.0)},
            {"type": "ball", "truncation": 0.4567, "occlusion": 0.3, "box": (0.0, 1.0, 2.0, 3.0)},
            {"type": "crate", "truncation": 0.0, "occlusion": 0.9, "box": (100.123, 7.0, 140.0, 99.99)}]
    text = mod.to_kitti(rows)
    lines = text.splitlines()
    assert text.endswith("\n") and len(lines) == 3 and all(len(line.split()) == 15 for line in lines)
    assert all(line.split()[8:] == ["0.00"] * 7 for line in lines)
    back = mod.from_kitti(text)
    assert [b["type"] for b in back] == ["crate", "ball", "crate"]
    assert [b["occluded"] for b in back] == [0, 1, 2]
    assert [b["truncated"] for b in back] == [0.0, 0.46, 0.0]
    assert back[2]["box"] == (100.12, 7.0, 140.0, 99.99)
    assert mod.to_kitti([{**b, "truncation": b["truncated"], "occlusion": [0.0, 0.3, 0.9][i]}
                         for i, b in enumerate(back)]) == text


# ---------------------------------------------------------------- Ex 3: AP is an area, not an accuracy
def test_ex3_iou_closed_forms(mod):
    a = np.array([[0, 0, 2, 2], [0, 0, 2, 2], [0, 0, 2, 2], [0, 0, 2, 2]], float)
    b = np.array([[0, 0, 2, 2], [1, 0, 3, 2], [2, 0, 4, 2], [5, 5, 6, 6]], float)
    out = mod.iou(a, b)
    assert out.shape == (4, 4)
    assert np.allclose(np.diag(out), [1.0, 1.0 / 3.0, 0.0, 0.0], atol=1e-15)
    assert np.allclose(mod.iou(b, a), out.T, atol=1e-15)


def test_ex3_match_takes_each_object_once(mod):
    gt = np.array([[0, 0, 10, 10], [20, 0, 30, 10]], float)
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [20, 0, 30, 10], [50, 50, 60, 60]], float)
    scores = np.array([0.9, 0.95, 0.5, 0.8])
    tp = mod.match(boxes, scores, gt, 0.5)
    assert tp.tolist() == [False, True, True, False]       # the higher score takes the first object first
    assert mod.match(boxes, scores, gt, 0.9).tolist() == [True, False, True, False]   # IoU 9/11 < 0.9


def test_ex3_step_sum_equals_scikit_learn(mod, rng):
    """With every object found once, scikit-learn sees the same list (ties included)."""
    from sklearn.metrics import average_precision_score
    for n in (5, 40, 300):
        scores = np.round(rng.uniform(size=n), 1 if n == 40 else 6)          # n = 40: many equal scores
        is_tp = rng.uniform(size=n) < 0.6
        is_tp[0] = True
        ours = mod.average_precision(scores, is_tp, int(is_tp.sum()))
        assert ours == pytest.approx(average_precision_score(is_tp, scores), abs=1e-12)


def test_ex3_missed_objects_lower_the_ap_in_proportion(mod, rng):
    """Recall divides by every object: AP(n_gt) = AP(found) * found / n_gt, exactly."""
    scores = rng.uniform(size=50)
    is_tp = rng.uniform(size=50) < 0.7
    found = int(is_tp.sum())
    full = mod.average_precision(scores, is_tp, found)
    assert mod.average_precision(scores, is_tp, 2 * found) == pytest.approx(full / 2.0, abs=1e-15)
    recall, precision = mod.pr_curve(scores, is_tp, 2 * found)
    assert recall[-1] == pytest.approx(0.5) and np.all(np.diff(recall) >= 0.0)


def test_ex3_every_detection_right_is_not_ap_one(mod):
    """Source pitfall: 5 detections, all correct, 10 objects. Precision is 1 at every threshold; AP is 0.5."""
    recall, precision = mod.pr_curve(np.linspace(0.9, 0.5, 5), np.ones(5, bool), 10)
    assert np.all(precision == 1.0)
    assert mod.average_precision(np.linspace(0.9, 0.5, 5), np.ones(5, bool), 10) == pytest.approx(0.5)
    tie_r, tie_p = mod.pr_curve(np.array([0.7, 0.7]), np.array([True, False]), 1)
    assert tie_r.tolist() == [1.0] and tie_p.tolist() == [0.5]               # equal scores: one threshold


# ---------------------------------------------------------------- Ex 4 (extension): other forms of AP, mAP over IoU
def test_ext_coco_form_closed_form(mod):
    """Precision 1 up to recall 0.5: the envelope is 1 at the 51 recalls 0.00 ... 0.50 and 0 at the other 50."""
    recall = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    assert mod.ap_forms(recall, np.ones(5), "coco") == pytest.approx(51.0 / 101.0, abs=1e-15)
    assert mod.ap_forms(recall, np.ones(5), "envelope") == pytest.approx(0.5, abs=1e-15)


def test_ext_trapezoid_form_equals_ultralytics(mod, rng):
    from ultralytics.utils.metrics import compute_ap
    for n in (3, 30, 200):
        is_tp = rng.uniform(size=n) < 0.5
        n_gt = int(is_tp.sum()) + int(rng.integers(0, 5))
        recall = np.cumsum(is_tp) / max(n_gt, 1)
        precision = np.cumsum(is_tp) / np.arange(1, n + 1)
        assert mod.ap_forms(recall, precision, "trapezoid") == pytest.approx(compute_ap(recall, precision)[0],
                                                                             abs=1e-6)


def test_ext_the_envelope_never_lowers_the_ap(mod, rng):
    for _ in range(20):
        scores = rng.uniform(size=60)
        is_tp = rng.uniform(size=60) < 0.5
        recall, precision = mod.pr_curve(scores, is_tp, int(is_tp.sum()) + 3)
        step = mod.average_precision(scores, is_tp, int(is_tp.sum()) + 3)
        assert mod.ap_forms(recall, precision, "envelope") >= step - 1e-15
    falling = np.array([1.0, 0.9, 0.8, 0.6])
    r = np.array([0.1, 0.2, 0.3, 0.4])
    assert mod.ap_forms(r, falling, "envelope") == pytest.approx(float(np.sum(np.diff(np.r_[0, r]) * falling)))


def test_ext_ap_falls_when_the_iou_threshold_rises(mod, rng):
    images = []
    for _ in range(30):
        gt = [{"box": tuple(np.r_[xy, xy + rng.uniform(20, 80, 2)]), "occlusion": rng.uniform(0, 0.6)}
              for xy in rng.uniform(0, 200, (4, 2))]
        det = helpers.detector(gt, rng, 320, 240)
        images.append({"boxes": np.array([d["box"] for d in det]).reshape(-1, 4),
                       "scores": np.array([d["score"] for d in det]), "gt": np.array([g["box"] for g in gt])})
    out = mod.map_over_iou(images)
    values = [out["ap"][k] for k in sorted(out["ap"])]
    assert len(values) == 10 and np.all(np.diff(values) <= 1e-15)
    assert out["mean"] == pytest.approx(np.mean(values))
    n_gt = sum(len(im["gt"]) for im in images)
    tps = np.concatenate([mod.match(im["boxes"], im["scores"], im["gt"], 0.5) for im in images])
    scores = np.concatenate([im["scores"] for im in images])
    assert out["ap"][0.5] == pytest.approx(mod.average_precision(scores, tps, n_gt), abs=1e-15)
