"""Tests of vla/sketch_lab. The upstream SketchVLM code is the oracle where the submodule is present.

Run from the repository root:  pixi run --frozen -e pora python -m pytest -q vla/sketch_lab
"""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from vla.sketch_lab import demo, sketch as sk  # noqa: E402

UPSTREAM = ROOT / "third_party" / "sketchvlm"

# The output example of the paper (arXiv 2604.22875, appendix "SketchVLM Output Example"), VPCT, no grid.
PAPER_EXAMPLE = """<s1><points>'x500y100','x500y270','x500y270','x350y400'</points><t_values>0.00,0.50,0.50,1.00</t_values><id>path_1</id></s1>
<s2><points>'x350y400','x325y470','x300y540'</points><t_values>0.00,0.50,1.00</t_values><id>drop_1</id></s2>
<s3><points>'x300y540','x390y470','x500y670'</points><t_values>0.00,0.50,1.00</t_values><id>path_2</id></s3>
<s4><points>'x500y670','x570y690','x640y710'</points><t_values>0.00,0.50,1.00</t_values><id>path_bounce</id></s4>
<s5><points>'x640y710','x700y850','x730y950'</points><t_values>0.00,0.60,1.00</t_values><id>drop_2</id></s5>
<final_answer>3</final_answer>"""


def upstream(module, *extra):
    """Imports a module of the upstream repository, or skips the test."""
    if not (UPSTREAM / "utils.py").exists():
        pytest.skip("submodule third_party/sketchvlm is not present")
    for folder in (UPSTREAM, *[UPSTREAM / e for e in extra]):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    try:
        return importlib.import_module(module)
    except ImportError as error:
        pytest.skip(f"upstream module {module} needs a package that is missing: {error.name}")


# ----------------------------------------------------------------------------------------------- grid

def test_token_and_center_are_inverse():
    grid = sk.Grid(512.0, 384.0, 50, 30)
    tokens = np.array([(1, 1), (50, 30), (7, 12), (25, 1)])
    assert np.array_equal(grid.token(grid.center(tokens)), tokens)
    assert np.allclose(grid.center([1, 1]), [0.5 * 10.24, 384.0 - 0.5 * 12.8])   # the bottom-left cell


def test_token_clips_pixels_outside_the_image():
    grid = sk.Grid(100.0, 100.0, 10, 10)
    assert grid.token([-5.0, 250.0]).tolist() == [1, 1]
    assert grid.token([100.0, 0.0]).tolist() == [10, 10]


def test_floor_equals_a_monte_carlo_estimate():
    grid = sk.Grid(512.0, 512.0, 26, 26)
    points = np.random.default_rng(1).uniform(0.0, 512.0, size=(200_000, 2))
    measured = np.sqrt(np.mean(np.sum((grid.center(grid.token(points)) - points) ** 2, axis=1)))
    assert measured == pytest.approx(grid.floor_rms(), rel=0.01)
    assert grid.floor_rms() == pytest.approx((512.0 / 26) / np.sqrt(6.0))


def test_grid_centers_equal_upstream():
    utils = upstream("utils")
    cell, cols, rows = 20, 26, 18
    _image, positions = utils.create_grid_image(res_x=cols, res_y=rows, cell_size=cell, header_size=cell)
    grid = sk.Grid(cols * cell, rows * cell, cols, rows)
    tokens = np.array([(gx, gy) for gx in range(1, cols + 1) for gy in range(1, rows + 1)])
    theirs = np.array([positions[f"x{gx}y{gy}"] for gx, gy in tokens], dtype=float) - [cell, 0]   # minus the label column
    assert len(positions) == cols * rows
    assert np.abs(grid.center(tokens) - theirs).max() < 1.0      # upstream cuts the centers to whole pixels


# ----------------------------------------------------------------------------------------------- parser

def test_parser_reads_the_paper_example():
    strokes, answer = sk.parse_strokes(PAPER_EXAMPLE)
    assert answer == "3"
    assert [len(s["points"]) for s in strokes] == [4, 3, 3, 3, 3]
    assert strokes[0]["points"].tolist() == [[500, 100], [500, 270], [500, 270], [350, 400]]
    assert strokes[4]["t"].tolist() == [0.0, 0.6, 1.0]
    assert [s["id"] for s in strokes] == ["path_1", "drop_1", "path_2", "path_bounce", "drop_2"]


def test_parser_repairs_t_values_and_reads_text():
    text = ("<s1><points>'x1y1','x2y2','x3y3'</points><t_values>0.0,1.0</t_values></s1>"
            "<s2><points></points></s2>"
            "<s3><points>'x8y22'</points><t_values>0.00</t_values><text size=\"4.0\" color=\"black\">'1'</text><id>count_1</id></s3>")
    strokes, answer = sk.parse_strokes(text)
    assert answer is None and len(strokes) == 2                 # the stroke without a point is dropped
    assert strokes[0]["t"].tolist() == [0.0, 0.5, 1.0]
    assert strokes[1]["text"] == "1" and strokes[1]["id"] == "count_1"


def test_parser_equals_upstream():
    utils = upstream("utils")
    ours, _ = sk.parse_strokes(PAPER_EXAMPLE)
    blocks = list(utils.iter_stroke_blocks(PAPER_EXAMPLE))
    assert len(blocks) == len(ours)
    for block, stroke in zip(blocks, ours):
        tokens, t_values = utils.parse_points_and_tvals(block, 1000)
        assert tokens == [f"x{a}y{b}" for a, b in stroke["points"]]
        assert np.allclose(t_values, stroke["t"])


# ----------------------------------------------------------------------------------------------- curve

@pytest.mark.parametrize("n", [2, 3, 4])
def test_fit_passes_through_up_to_four_points(n):
    rng = np.random.default_rng(n)
    points, t = rng.uniform(0, 100, size=(n, 2)), np.linspace(0.0, 1.0, n)
    assert np.allclose(sk.bezier_eval(sk.bezier_fit(points, t), t), points)


def test_fit_is_the_least_squares_solution():
    rng = np.random.default_rng(0)
    points, t = rng.uniform(0, 100, size=(9, 2)), np.linspace(0.0, 1.0, 9)
    control = sk.bezier_fit(points, t)
    residual = sk.bezier_eval(control, t) - points
    assert np.abs(sk.bernstein(t, 3).T @ residual).max() < 1e-9      # the normal equations hold
    assert np.linalg.norm(residual) > 1.0                             # 9 random points are not on one cubic curve


def test_fit_equals_upstream():
    utils = upstream("utils")
    rng = np.random.default_rng(3)
    for n in (2, 3, 4, 6, 9, 12):
        points, t = rng.uniform(0, 400, size=(n, 2)), np.sort(rng.uniform(0, 1, size=n))
        t[0], t[-1] = 0.0, 1.0
        theirs = utils.estimate_bezier_control_points([list(p) for p in points], list(t))
        ours = sk.bezier_fit_split(points, t)
        assert len(theirs) == len(ours)
        for a, b in zip(theirs, ours):
            assert np.allclose(np.asarray(a, dtype=float), b, atol=1e-8)


def test_split_rule_needs_seven_points_and_a_bad_fit():
    truth = demo.true_path()
    for n, pieces in ((4, 1), (6, 1), (7, 2), (13, 2)):
        points = sk.resample(truth, n=n)
        assert len(sk.bezier_fit_split(points, np.linspace(0.0, 1.0, n))) == pieces
    line = np.stack([np.linspace(0, 100, 9), np.linspace(0, 50, 9)], axis=1)
    assert len(sk.bezier_fit_split(line, np.linspace(0.0, 1.0, 9))) == 1     # a good fit stays one curve


# ----------------------------------------------------------------------------------------------- path, actions, metric

def test_resample_gives_equal_steps():
    path = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 0.0], [3.0, 4.0]])           # one repeated point
    out = sk.resample(path, n=8)
    assert np.allclose(np.linalg.norm(np.diff(out, axis=0), axis=1), 1.0)
    assert np.allclose(out[[0, -1]], path[[0, -1]])
    assert len(sk.resample(path, step=0.3)) == 25                               # ceil(7 / 0.3) + 1


def test_chunks_reproduce_the_path():
    path_px = demo.true_path()
    chunks, mask, way = sk.path_to_chunks(path_px, 0.001, speed=0.10, dt=0.05, horizon=16)
    assert chunks.shape[1:] == (16, 2) and mask.shape == chunks.shape[:2]
    assert np.all(chunks[~mask] == 0.0) and mask.sum() == len(way) - 1
    assert np.linalg.norm(chunks[mask], axis=1).max() <= 0.10 * 0.05 + 1e-12    # no step is longer than speed * dt
    driven = sk.rollout(way[0], chunks, mask)
    assert np.allclose(driven, way, atol=1e-12)
    assert np.allclose(driven[-1], path_px[-1] * 0.001)


def test_path_distance_on_known_cases():
    a = np.stack([np.linspace(0, 10, 101), np.zeros(101)], axis=1)
    assert sk.path_distance(a, a) == (0.0, 0.0)
    mean, rms = sk.path_distance(a + [0.0, 3.0], a)
    assert mean == pytest.approx(3.0) and rms == pytest.approx(3.0)


def test_path_distance_equals_upstream():
    compare_lines = upstream("compare_lines", "analysis/line_visualizations")
    rng = np.random.default_rng(5)
    a, b = rng.uniform(0, 512, size=(80, 2)), rng.uniform(0, 512, size=(120, 2))
    their_mean, their_mean_square = compare_lines.compute_average_min_distance(a, b)
    mean, rms = sk.path_distance(a, b)
    assert mean == pytest.approx(their_mean) and rms**2 == pytest.approx(their_mean_square)


def test_ideal_sketch_round_trip():
    grid, truth = sk.Grid(512.0, 512.0, 50, 50), demo.true_path()
    strokes, _ = sk.parse_strokes(sk.ideal_sketch(truth, grid, points_per_stroke=4, n_strokes=3))
    assert [len(s["points"]) for s in strokes] == [4, 4, 4]
    assert np.array_equal(strokes[0]["points"][-1], strokes[1]["points"][0])    # strokes share their end points
    named = grid.center(np.concatenate([s["points"] for s in strokes]))
    asked = sk.resample(truth, n=10)[[0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9]]
    assert np.abs(named - asked).max() <= 0.5 * 10.24 + 1e-9                     # each point is inside its cell


# ----------------------------------------------------------------------------------------------- experiments

@pytest.fixture(scope="module")
def results():
    return demo.run()[0]


def test_results_file_is_current(results):
    stored = json.loads((Path(demo.__file__).parent / "results.json").read_text())
    for new, old in zip(results["grid"], stored["grid"]):
        assert new == pytest.approx(old, rel=1e-9)
    for new, old in zip(results["fit"], stored["fit"]):
        assert new == pytest.approx(old, rel=1e-9)
    assert results["actions"]["sketch_text"] == stored["actions"]["sketch_text"]
    assert results["actions"]["control_steps"] == stored["actions"]["control_steps"]


def test_e1_point_error_is_the_grid_floor(results):
    for row in results["grid"]:
        assert row["point_rms_px"] == pytest.approx(row["floor_rms_px"], rel=0.05)
    errors = [r["path_error_mean_px"] for r in results["grid"]]
    assert errors == sorted(errors, reverse=True)                               # a finer grid gives a better path


def test_e2_one_cubic_curve_is_not_enough(results):
    rows = {r["points"]: r for r in results["fit"]}
    assert rows[4]["one_cubic_px"] == pytest.approx(rows[4]["strokes_of_4_px"])
    for n in (7, 10, 13):
        assert rows[n]["one_cubic_px"] > 10.0
        assert rows[n]["split_rule_px"] < 0.25 * rows[n]["one_cubic_px"]
        assert rows[n]["strokes_of_4_px"] <= rows[n]["split_rule_px"] + 1e-9


def test_e3_robot_follows_the_sketch(results):
    act = results["actions"]
    assert act["chunks"] * 16 >= act["control_steps"] > (act["chunks"] - 1) * 16
    assert act["motion_seconds"] == pytest.approx(act["control_steps"] * 0.05)
    assert act["driven_error_max_mm"] < 10.24 / np.sqrt(2.0) + 1.0              # within half a cell diagonal, plus the fit error
    assert act["numbers_ratio"] > 5.0
