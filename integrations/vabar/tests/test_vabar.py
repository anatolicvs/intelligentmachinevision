"""Tests of the VABAR lesson.

Run from the repository root:

    pixi run --frozen -e pora python -m pytest integrations/vabar -q

The tests marked `needs_upstream` read plain files of the submodule third_party/VABAR.
They skip when the submodule is not checked out. No test needs the upstream environment
or a GPU.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from integrations.vabar import goal, paper_data, report, scoring, upstream
from integrations.vabar.feedback import choose_edit, failure_sources, improve, run_cell, summary
from integrations.vabar.sampler import (LEVELS, MAX_DRAWS, TOOL_HALF, TRAY_HALF, Instance, Level, Tool, corners,
                                        episode_seed, gap, nearest_gap, overlap, sample_instance)
from integrations.vabar.taskdoc import TaskDoc, conjuncts, hold_seconds, parse, parse_all, to_text, tokenize, typed_list
from integrations.vabar.world import (STAGES, Cell, Policy, attempt, diagnose_event, diagnose_record, draw_noise,
                                      run_episode, true_cause, with_edit)

HERE = Path(__file__).resolve().parents[1]
needs_upstream = pytest.mark.skipif(not upstream.available(), reason="third_party/VABAR is not checked out")

DOC = """
; a comment with a ) and a "quote
(define (problem HANG-ONE)
  (:domain tool_hanging)
  (:language hang the wrench on the hook)
  (:staging
    (:scene bench)
    (:embodiment yam (:work-arm left))
    (:episodes (:count 1) (:seed 7) (:sampler fixed))
    (:max-steps 6200))
  (:objects wrench_1 wrench_2 - wrench  pad - mat)
  (:fixtures hook_1 - pegboard_hook)
  (:regions (bin_region (:target bin) (:ranges ((-0.18 -0.23 0.18 0.23)))))
  (:init)
  (:goal
    (And
      (hold-for 1.0 (And (encloses wrench_1.ring hook_1.shank) (<= (speed wrench_1) 0.15)))
      (hold-for 1.0 (And (encloses wrench_2.ring hook_1.shank) (> (hands-clear wrench_2) 0.21)))))
  (:reward (fraction))
  (:artifacts (:routine "routine:Hang") (:graph gt "graphs/gt") (:graph gap "graphs/gap"))
  (:provenance (:note "text with y=0; and (a parenthesis"))
  (:instance-layout (:seed 7) (:object-xform wrench_1 0.01 -0.02 0.009 0.0 0.0 0.0 1.0))
)
"""


# ---------------------------------------------------------------- the task document
def test_tokenizer_keeps_strings_and_drops_comments():
    tokens = tokenize('(a "b ; (c" d) ; e )')
    assert tokens == ["(", "a", '"b ; (c"', "d", ")"]


def test_parse_gives_nested_lists_and_rejects_bad_text():
    assert parse("(a (b c) d)") == ["a", ["b", "c"], "d"]
    with pytest.raises(ValueError):
        parse("(a (b)")
    with pytest.raises(ValueError):
        parse("(a))")


def test_typed_list():
    assert typed_list(["a", "b", "-", "kind", "c", "-", "other"]) == {"a": "kind", "b": "kind", "c": "other"}


def test_document_fields_follow_the_tuple():
    doc = TaskDoc.from_text(DOC)
    assert doc.name == "HANG-ONE" and doc.domain == "tool_hanging"
    assert doc.objects == {"wrench_1": "wrench", "wrench_2": "wrench", "pad": "mat"}
    assert doc.fixtures == {"hook_1": "pegboard_hook"}
    assert doc.episodes == {"count": "1", "seed": "7", "sampler": "fixed"}
    assert doc.max_steps == 6200 and doc.reward == "(fraction)" and doc.routine == "routine:Hang"
    assert doc.graphs == ["gt", "gap"]
    assert doc.layout == {"wrench_1": [0.01, -0.02, 0.009, 0.0, 0.0, 0.0, 1.0]} and doc.layout_seed == 7
    assert doc.regions["bin_region"] == {"target": "bin", "ranges": [[-0.18, -0.23, 0.18, 0.23]]}
    view = doc.tuple_view()
    assert set(view) == {"E", "R", "A", "O", "p_O", "S"} and view["R"] == "yam" and view["p_O"]["seed"] == "7"


def test_goal_parts():
    doc = TaskDoc.from_text(DOC)
    assert len(doc.groups) == 2  # one part for each tool
    assert len(doc.subgoals) == 4  # each comparison is one leaf
    assert hold_seconds(doc.goal) == 1.0
    assert to_text(doc.subgoals[1]) == "(<= (speed wrench_1) 0.15)"
    assert conjuncts(["In", "a", "b"]) == [["In", "a", "b"]]


def test_reader_counts_a_surplus_parenthesis():
    text = DOC.replace("(:instance-layout", ")\n(:instance-layout")
    forms, surplus = parse_all(text)
    assert surplus == 1 and len(forms) == 2
    doc = TaskDoc.from_text(text)
    assert doc.surplus_parens == 1 and doc.layout_seed == 7  # the block after the end still counts


# ---------------------------------------------------------------- the sampler
def test_overlap_and_gap_of_rectangles():
    a = corners((0.0, 0.0), (1.0, 0.5), 0.0)
    assert overlap(a, corners((1.5, 0.0), (1.0, 0.5), 0.0))
    assert not overlap(a, corners((2.5, 0.0), (1.0, 0.5), 0.0))
    assert gap(a, corners((2.5, 0.0), (1.0, 0.5), 0.0)) == pytest.approx(0.5)
    assert gap(a, corners((0.2, 0.1), (1.0, 0.5), 0.3)) == 0.0
    # a diamond that points at the side of the rectangle: the nearest points are a corner and an edge
    assert gap(a, corners((2.0, 0.0), (0.5, 0.5), np.pi / 4)) == pytest.approx(2.0 - 1.0 - np.sqrt(0.5))


def test_a_rotation_can_separate_two_rectangles():
    long_a = corners((0.0, 0.0), (1.0, 0.1), 0.0)
    assert overlap(long_a, corners((0.0, 0.5), (1.0, 0.1), np.pi / 2))  # a cross
    assert not overlap(long_a, corners((0.0, 0.5), (1.0, 0.1), 0.0))  # two parallel bars


def test_seed_rule_and_reproducibility():
    assert episode_seed(10, 3) == 13
    first = sample_instance(2, 0, 5)
    assert first.key() == sample_instance(2, 0, 5).key()
    assert first.key() == sample_instance(2, 5, 0).key()  # only seed + episode counts, as upstream
    assert first.key() != sample_instance(2, 0, 6).key()
    assert first.level == "L2" and sample_instance(1, 0, 5).level == "L1"


@pytest.mark.parametrize("level", [1, 2])
def test_each_instance_is_admissible(level):
    spec, half = LEVELS[level], np.array(TRAY_HALF)
    for episode in range(40):
        inst = sample_instance(level, 3, episode)
        assert spec.count[0] <= len(inst.targets) <= spec.count[1]
        assert spec.distractors[0] <= len(inst.tools) - len(inst.targets) <= spec.distractors[1]
        shapes = [corners(t.xy, TOOL_HALF, t.yaw) for t in inst.tools]
        for shape in shapes:  # robot feasibility: on the tray
            assert np.all(np.abs(shape) <= half + 1e-12)
        for i, a in enumerate(shapes):  # physical feasibility: the clearance holds
            for b in shapes[i + 1:]:
                assert gap(a, b) >= spec.clearance - 1e-9
        assert inst.draws >= len(inst.tools)


def test_level_two_is_harder_to_sample_and_denser():
    one = [sample_instance(1, 0, e) for e in range(30)]
    two = [sample_instance(2, 0, e) for e in range(30)]
    assert sum(i.draws for i in two) / sum(len(i.tools) for i in two) > sum(i.draws for i in one) / sum(len(i.tools) for i in one)
    assert np.median([g for i in two for g in nearest_gap(i)]) < np.median([g for i in one for g in nearest_gap(i)])


def test_sampler_stops_when_no_admissible_pose_exists():
    crowded = Level("LX", count=(400, 400), distractors=(0, 0), clearance=0.02, yaw=0.1, region=1.0)
    with pytest.raises(RuntimeError, match=str(MAX_DRAWS)):
        sample_instance(crowded, 0, 0)


# ---------------------------------------------------------------- the scores
def test_wilson_interval():
    low, high = scoring.wilson(14, 30)
    assert low == pytest.approx(0.3023, abs=2e-4) and high == pytest.approx(0.6386, abs=2e-4)
    assert scoring.wilson(0, 30)[0] == 0.0 and scoring.wilson(30, 30)[1] == 1.0
    assert scoring.wilson(3, 3)[0] < scoring.wilson(27, 32)[0]  # 3 of 3 says less than 27 of 32
    wide, narrow = scoring.wilson(5, 10), scoring.wilson(50, 100)
    assert wide[1] - wide[0] > narrow[1] - narrow[0]


def test_fisher_exact():
    assert scoring.fisher_exact(3, 4, 1, 4) == pytest.approx(0.4857, abs=1e-4)  # the classic 2 x 2 table
    assert scoring.fisher_exact(3, 30, 3, 30) == pytest.approx(1.0)
    assert scoring.fisher_exact(21, 30, 0, 30) == scoring.fisher_exact(0, 30, 21, 30) < 1e-6


def test_the_two_units_of_a_trial():
    episodes = [{"done": 7, "total": 8, "time_s": 50.0}, {"done": 6, "total": 8, "time_s": 40.0},
                {"done": 4, "total": 4, "time_s": 30.0}, {"done": 2, "total": 2, "time_s": 10.0}]
    r = scoring.rates(episodes)
    assert (r["objects_done"], r["objects"]) == (19, 22) and r["object_rate"] == pytest.approx(19 / 22)
    assert (r["instances_solved"], r["instances"]) == (2, 4) and r["instance_rate"] == 0.5
    assert scoring.median_cycle_time(episodes) == 20.0  # only the two solved episodes count
    assert scoring.median_cycle_time(episodes[:2]) is None


def test_counts_that_fit_a_printed_rate():
    assert scoring.counts_for(86.7, 30) == [26]
    assert scoring.counts_for(47.1, 30) == [] and scoring.counts_for(47.1, 140) == [66]
    assert scoring.counts_for(87.0, 30) == [] and scoring.counts_for(87.0, 30, 0) == [26]


def test_spearman():
    assert scoring.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert scoring.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert abs(scoring.spearman([1, 2, 3, 4], [2, 1, 4, 3])) < 1.0


# ---------------------------------------------------------------- the success condition
def test_leaves_and_fraction():
    leaves = [["<=", ["speed", "w"], "0.15"], [">", ["hands-clear", "w"], "0.21"], ["encloses", "a", "b"]]
    assert goal.leaf_true(leaves[0], 0.15) and not goal.leaf_true(leaves[0], 0.16)
    assert not goal.leaf_true(leaves[1], 0.21) and goal.leaf_true(leaves[1], 0.22)
    assert goal.fraction(leaves, [0.1, 0.1, True]) == pytest.approx(2 / 3)


def test_hold_needs_an_unbroken_run():
    t = np.arange(0.0, 3.0, 0.5)  # 0, 0.5, ..., 2.5
    assert goal.first_hold(t, [1, 1, 1, 0, 1, 1], 1.0) == 1.0
    assert goal.first_hold(t, [1, 1, 0, 1, 1, 0], 1.0) is None  # each run is too short
    assert goal.first_hold(t, [0, 0, 1, 1, 1, 1], 1.0) == 2.0
    assert goal.speed([0.0, 1.0, 2.0], [[0, 0, 0], [3, 4, 0], [3, 4, 0]]).tolist() == [0.0, 5.0, 0.0]


# ---------------------------------------------------------------- the workcell and its records
def lone(yaw=0.0):
    return Tool("tool_0", 0.0, 0.0, yaw, True)


QUIET = Cell(look_sigma=0.0, slip=0.0, place_sigma=0.0, place_sigma_slow=0.0)


def test_a_lone_tool_in_a_quiet_cell_reaches_the_box():
    noise = draw_noise(np.random.default_rng(0))
    step = attempt(lone(), [], Policy(), QUIET, noise, fill=0)
    assert step.posted and step.contacts == [] and step.err_across == 0.0
    assert step.time_s == pytest.approx(QUIET.t_look + QUIET.t_grasp + QUIET.t_place)


def test_the_same_random_numbers_give_the_same_attempt():
    inst = sample_instance(2, 0, 4)
    tool, others = inst.targets[0], [t for t in inst.tools if t.name != inst.targets[0].name]
    noise = draw_noise(np.random.default_rng(1))
    a, b = attempt(tool, others, Policy(), Cell(), noise, 0), attempt(tool, others, Policy(), Cell(), noise, 0)
    assert (a.event, a.s_hat, a.a, a.contacts, a.time_s) == (b.event, b.s_hat, b.a, b.contacts, b.time_s)


def test_perfect_stages_always_reach_the_box():
    cell, rng = Cell(), np.random.default_rng(2)
    for episode in range(20):
        inst = sample_instance(2, 0, episode)
        tool, others = inst.targets[0], [t for t in inst.tools if t.name != inst.targets[0].name]
        assert attempt(tool, others, Policy(), cell, draw_noise(rng), fill=5, ideal=STAGES).posted


def test_a_neighbor_in_the_jaws_is_a_grasp_failure_with_a_contact():
    tool = lone()
    neighbor = Tool("distractor_0", 0.0, 0.035, 0.0, False)  # parallel, 11 mm free: inside the jaws
    step = attempt(tool, [neighbor], Policy(), replace(QUIET, confusion=0.0), draw_noise(np.random.default_rng(0)), 0)
    assert step.event == "grasp_failed" and step.contacts == ["distractor_0"]
    assert diagnose_event(step) == "grasp" and diagnose_record(step, QUIET) == "grasp"


def test_a_confused_look_hides_behind_a_grasp_message():
    tool = lone()
    neighbor = Tool("distractor_0", 0.0, 0.10, 0.0, False)  # 76 mm free: not in the jaws
    cell = replace(QUIET, confusion=1.0, occlusion_range=0.50)  # each look mixes the two tools
    noise = draw_noise(np.random.default_rng(0))
    step = attempt(tool, [neighbor], Policy(), cell, noise, 0)
    assert step.event == "grasp_failed" and step.contacts == []
    assert abs(step.err_across) > cell.jaw_tol
    assert diagnose_event(step) == "grasp"  # what the program reports
    assert diagnose_record(step, cell) == "perception"  # what the record shows
    assert true_cause(tool, [neighbor], Policy(), cell, noise, 0) == "perception"  # what the replay proves


def test_true_cause_names_a_stage_that_repairs_the_attempt():
    cell, rng, seen = Cell(), np.random.default_rng(3), set()
    for episode in range(60):
        inst = sample_instance(2, 1, episode)
        tool, others = inst.targets[0], [t for t in inst.tools if t.name != inst.targets[0].name]
        noise = draw_noise(rng)
        if attempt(tool, others, Policy(), cell, noise, 4).posted:
            continue
        cause = true_cause(tool, others, Policy(), cell, noise, 4)
        seen.add(cause)
        if cause != "several":
            assert attempt(tool, others, Policy(), cell, noise, 4, ideal=(cause,)).posted
            earlier = STAGES[: STAGES.index(cause)]
            assert not any(attempt(tool, others, Policy(), cell, noise, 4, ideal=(s,)).posted for s in earlier)
    assert len(seen - {"several"}) >= 3  # the model has more than one way to fail


def test_a_blocked_slot_stops_the_episode():
    cell = replace(QUIET, jam=(1.0,), confusion=0.0)  # the first tool blocks the slot
    inst = Instance("L1", 0, 0, (Tool("tool_0", -0.1, 0.0, 0.0, True), Tool("tool_1", 0.1, 0.0, 0.0, True)), 2)
    episode = run_episode(inst, Policy(), cell, np.random.default_rng(0))
    assert [s.event for s in episode["steps"]] == ["blocked", "not_attempted"]
    assert episode["aborted"] and episode["done"] == 0 and episode["total"] == 2
    pushed = run_episode(inst, Policy(unjam=True), replace(cell, unjam=1.0), np.random.default_rng(0))
    assert pushed["done"] == 2 and not pushed["aborted"]
    assert pushed["time_s"] == pytest.approx(episode["steps"][0].time_s * 2 + 2 * cell.t_unjam)


def test_edits_change_one_parameter_and_run_out():
    policy = Policy()
    assert with_edit(policy, "perception").looks == 3 and with_edit(policy, "motion").slow_place
    assert with_edit(policy, "jam").unjam and with_edit(policy, "grasp").check_clearance
    assert with_edit(Policy(check_clearance=True), "grasp").regrasp == 1
    full = Policy(looks=3, check_clearance=True, regrasp=1, slow_place=True, unjam=True)
    assert all(with_edit(full, stage) is None for stage in STAGES)
    assert "looks=3" in full.label() and "regrasp=1" in full.label()


def test_each_edit_lowers_its_own_failure_source():
    cell = Cell()

    def sources(policy):
        counts = {s: 0 for s in STAGES}
        for episode in run_cell(policy, 2, 5, 150, cell, with_truth=True):
            for cause in episode["causes"]:
                if cause in counts:
                    counts[cause] += 1
        return counts

    base = sources(Policy())
    assert sources(Policy(looks=3))["perception"] < base["perception"]
    assert sources(Policy(check_clearance=True))["grasp"] < base["grasp"]
    assert sources(Policy(slow_place=True))["motion"] < base["motion"]


# ---------------------------------------------------------------- the feedback loop
def test_loop_is_repeatable_and_starts_equal_for_each_editor():
    rows = {editor: improve(editor, 2, rounds=2, n=10) for editor in ("record", "event", "blind")}
    assert all(len(r) == 3 for r in rows.values())
    assert len({r[0]["object_rate"] for r in rows.values()}) == 1  # the same program on the same instances
    assert rows["record"] == improve("record", 2, rounds=2, n=10)
    assert rows["blind"][0]["edit"].endswith("by chance")
    assert rows["record"][2]["edit"] == ""  # no edit after the last round


def test_editors_read_different_things():
    cell = Cell()
    episodes = run_cell(Policy(), 2, 9, 60, cell)
    by_message = failure_sources(episodes, diagnose_event, cell)
    by_record = failure_sources(episodes, diagnose_record, cell)
    assert sum(by_message.values()) == sum(by_record.values())  # the same failures, other names
    assert by_message["perception"] == 0 and by_record["perception"] > 0
    assert by_record["grasp"] + by_record["perception"] == by_message["grasp"]
    rng = np.random.default_rng(0)
    assert choose_edit(Policy(), episodes, "event", cell, rng)[0] == Policy(check_clearance=True)
    done = Policy(looks=3, check_clearance=True, regrasp=1, slow_place=True, unjam=True)
    assert choose_edit(done, episodes, "record", cell, rng) == (done, "no edit left")
    assert summary(episodes)["objects"] == sum(e["total"] for e in episodes)


# ---------------------------------------------------------------- the published numbers
def test_tables_are_complete():
    for system, table in paper_data.TABLE_RESULTS.items():
        assert tuple(table) == paper_data.CELLS, system
    assert tuple(paper_data.TABLE_FAILURES) == paper_data.CELLS
    for cell, row in paper_data.TABLE_FAILURES.items():
        if row:
            assert abs(sum(row) - 100.0) <= 0.11, cell
    for table in paper_data.FIGURE3.values():
        assert len(table) == 8 and all(0 <= a <= 100 and 0 <= b <= 100 for a, b in table.values())


def test_the_claim_11_of_12():
    t = paper_data.TABLE_RESULTS
    higher = [c for c in paper_data.CELLS if t["gap"][c][0] > t["claude_code"][c][0]]
    assert len(higher) == 11 and t["gap"]["tool_hanging/L2"][0] == t["claude_code"]["tool_hanging/L2"][0]
    assert all(t["human_newton"][c][0] > t["gap"][c][0] for c in paper_data.CELLS)


# ---------------------------------------------------------------- the files of the submodule
@needs_upstream
def test_benchmark_has_12_cells_of_30_instances():
    cells = upstream.cells()
    assert tuple(cells) == paper_data.CELLS
    assert all(len(cell["instances"]) == paper_data.INSTANCES for cell in cells.values())


@needs_upstream
def test_cell_documents_and_their_counts():
    counts = {key: sum(len(d.objects) for d in upstream.documents(key)) for key in ("syringe_packing/L1", "syringe_packing/L2", "tool_sorting/L1")}
    assert counts == {"syringe_packing/L1": 60, "syringe_packing/L2": paper_data.SWEEP_SYRINGES, "tool_sorting/L1": 140}
    hanging = upstream.documents("tool_hanging/L2")
    assert all(len(d.groups) == 2 and len(d.subgoals) == 8 and hold_seconds(d.goal) == 1.0 for d in hanging)
    assert all(d.reward == "(fraction)" for d in hanging)


@needs_upstream
def test_frozen_document_and_manifest_hold_the_same_pose():
    cell = upstream.cells()["tool_hanging/L1"]
    for inst, doc in zip(cell["instances"], upstream.documents("tool_hanging/L1")):
        assert doc.layout == {k: list(v) for k, v in inst["initial"]["object_xforms"].items()}
        assert doc.layout_seed == inst["episode"]


@needs_upstream
def test_plain_numpy_repeats_the_upstream_level_one_draws():
    rows = upstream.tool_hanging_rows("easy")
    assert len(rows) == 100
    for row in rows:
        (pose,) = row["overrides"]["object_xforms"].values()
        drawn = np.random.default_rng(episode_seed(0, row["source_episode"])).uniform(-0.02, 0.02, size=2)
        assert np.allclose(drawn, pose[:2], atol=1e-12)  # tasks/tool_hanging/layouts.py, sample_level1_layout


@needs_upstream
def test_upstream_bounds_hold_in_the_frozen_draws():
    for level, bound in (("easy", 0.02), ("medium", 0.05)):
        by_object = {}
        for row in upstream.tool_hanging_rows(level):
            for name, pose in row["overrides"]["object_xforms"].items():
                if not name.startswith("distractor_"):
                    by_object.setdefault((row["name"], name), []).append(pose[:2])
        spans = np.array([np.ptp(np.array(v), axis=0) for v in by_object.values()])
        assert spans.max() <= 2 * bound and spans.max() > 1.9 * bound


@needs_upstream
def test_rectangle_functions_agree_with_upstream():
    ns = upstream.load_functions("tasks/tool_hanging/layouts.py", ("_corners", "_overlap"), ("_FOOTPRINTS",), {"np": np})
    rng = np.random.default_rng(0)
    agree = hits = 0
    for _ in range(600):
        pa, pb = rng.uniform(-0.2, 0.2, size=(2, 2))
        ya, yb = rng.uniform(-np.pi, np.pi, size=2)
        theirs_a, theirs_b = ns["_corners"](pa, "wrench", ya), ns["_corners"](pb, "pliers", yb)
        ours_a = corners(pa, ns["_FOOTPRINTS"]["wrench"], ya, 0.01)
        ours_b = corners(pb, ns["_FOOTPRINTS"]["pliers"], yb, 0.01)
        assert np.allclose(theirs_a, ours_a) and np.allclose(theirs_b, ours_b)
        agree += overlap(ours_a, ours_b) == ns["_overlap"](theirs_a, theirs_b)
        hits += overlap(ours_a, ours_b)
    assert agree == 600 and 100 < hits < 500  # both answers occur often


@needs_upstream
def test_wilson_agrees_with_the_upstream_runner():
    found = sorted(upstream.ROOT.glob(".venv/lib/python*/site-packages/robosimstudio_bench/run/summary.py"))
    if not found:
        pytest.skip("the upstream environment is not installed")
    import math

    ns = upstream.load_functions(found[0], ("wilson_interval",), (), {"math": math})
    for trials in (1, 3, 30, 176):
        for successes in range(0, trials + 1, max(1, trials // 7)):
            assert scoring.wilson(successes, trials) == pytest.approx(ns["wilson_interval"](successes, trials), abs=1e-12)


@needs_upstream
def test_published_table_matches_the_upstream_document():
    lines = (upstream.ROOT / "docs" / "benchmark.md").read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("| Task | Level | GaP (Human"))
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in lines[start + 2: start + 14]]

    def pair(text):
        a, b = (x.strip() for x in text.split("·")) if "·" in text else (text, "—")
        return (None if a == "—" else float(a), None if b == "—" else float(b))

    for cell, row in zip(paper_data.CELLS, rows):
        assert pair(row[2]) == paper_data.TABLE_RESULTS["human_newton"][cell], cell
        assert pair(row[4]) == paper_data.TABLE_RESULTS["human_ila"][cell], cell
        assert pair(row[5]) == paper_data.TABLE_RESULTS["claude_code"][cell], cell
        assert pair(row[6]) == paper_data.TABLE_RESULTS["gap"][cell], cell
        low, _, high = row[3].partition("–")
        assert (int(low), int(high or low)) == paper_data.RELEASE_RANGE[cell], cell


# ---------------------------------------------------------------- the results files
def test_results_file_is_complete():
    results = json.loads((HERE / "results" / "vabar_results.json").read_text())
    assert {"E1", "E3", "E4", "E5", "E6", "E7"} <= set(results)
    assert results["E1"]["L1"]["same_seed_same_instances"] == 30 and results["E1"]["L2"]["other_seed_same_instances"] == 0
    assert results["E7"]["pairs"]["gap_over_claude_code"]["higher"] == 11
    assert results["cell_constants"] == {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(Cell()).items()}


def test_upstream_run_agrees_with_our_reading_of_the_goal():
    path = HERE / "results" / "upstream_routine.json"
    if not path.exists() or not upstream.available():
        pytest.skip("no results of slurms/vabar_routine.sh, or no submodule")
    cell = json.loads(path.read_text())["routine"]["tool_hanging/L1"]
    docs = {(i["task"], i["episode"]): d for i, d in zip(upstream.cells()["tool_hanging/L1"]["instances"], upstream.documents("tool_hanging/L1"))}
    checked = 0
    for episode in cell["episodes"]:
        if episode["close_kind"] == "error":
            continue
        leaves = docs[(episode["task"], episode["episode"])].subgoals
        values = goal.upstream_values(episode["goal"], 0, len(leaves))
        for index, (leaf, value) in enumerate(zip(leaves, values)):
            if leaf[0] in goal.COMPARE and value is not None:
                assert goal.leaf_true(leaf, value) == episode["goal"][f"goal.0.{index}"], (episode["task"], to_text(leaf), value)
                checked += 1
        # a leaf with no single measured value (an "Or" of two rings) takes the truth that upstream wrote
        measured = [episode["goal"][f"goal.0.{i}"] if v is None or leaf[0] not in goal.COMPARE else v
                    for i, (leaf, v) in enumerate(zip(leaves, values))]
        assert goal.fraction(leaves, measured) == pytest.approx(episode["reward"])
    assert checked >= 80


def test_collector_counts_one_record_for_each_instance_after_a_second_run(tmp_path):
    """A job that the scheduler starts again appends a second record for each instance. The newest record counts."""
    from integrations.vabar import upstream_runs

    run = tmp_path / "cell" / "fake_task_routine"
    run.mkdir(parents=True)
    record = {"task": "fake/task", "episode_id": 0, "episode_length": 100, "reward": 0.0, "metrics": {}}
    lines = [dict(record, success=False, wall_s=1.0), dict(record, success=True, wall_s=2.0)]
    (run / "episode_results.jsonl").write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    cell = upstream_runs.read_routine(tmp_path / "cell", "tool_hanging/L1")
    assert cell["instances"] == 1 and cell["solved"] == 1
    assert cell["episodes"][0]["wall_s"] == 2.0
    assert cell["earlier_records"] == 1


def test_readme_tables_follow_the_results():
    in_readme = report.blocks((HERE / "README.md").read_text())
    made = report.tables()
    assert set(in_readme) == set(made)
    for name, text in made.items():
        assert in_readme[name] == text, f"table {name}: run python -m integrations.vabar.report --write"
