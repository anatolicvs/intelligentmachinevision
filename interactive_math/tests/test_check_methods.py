"""Tests of the teaching-method checks of interactive_math/check.py (flag --methods).

Run from the repository root:

    python -m pytest -q -p no:cacheprovider interactive_math/tests

The tests write small notebook files with a stand-in for the marimo app, so they need only the standard
library and pytest. The cardprose test also needs the writing-ste100 linter (check.LINT); without it, it skips.
"""

import importlib.util
import pathlib
import sys

import pytest

APP = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("im_check", APP / "check.py")
check = importlib.util.module_from_spec(spec)
sys.modules["im_check"] = check
spec.loader.exec_module(check)

DEFAULT = ["script", "lint", "tests", "structure", "labels", "prose", "learning", "signs"]
METHODS = ["predict", "notes", "sure", "practice", "cues", "cardprose"]

# A notebook in the layout of the methods, with a stand-in for marimo: app.function and app.cell return the function.
GOOD = '''
class _App:
    def function(self, f):
        return f

    def cell(self, f=None, **_options):
        return f if f else (lambda g: g)


app = _App()


@app.function
def given_truths():
    return [("T1", "Odds: ratio of two chances", "The odds of x are P(x) / P(not x).")]


@app.function
def idea_map():
    return [("A", "Each reading multiplies the odds", ["T1"]), ("B", "Log odds add", ["A"])]


@app.function
def quiz_cards():
    return [
        ("footing", "What are the odds of a chance of 0.2?", "0.25", ["0.2", "4"], "0.2 / 0.8 = 0.25."),
        ("predict 1", "A reading doubles the odds of 1. What are the new odds?", "2", ["1.5", "3"], "Section 1 shows it."),
        (1, "Odds 3 meet a ratio of 2. What are the odds now?", "6", ["5", "1.5"], "3 times 2 is 6."),
        ("predict 2", "Two readings each double the odds. By what do the log odds grow?", "2 log 2",
         ["log 4 squared", "log 2"], "Section 2 shows it."),
        (2, "Log odds 0 meet two steps of 0.7. Where do they land?", "1.4", ["0.7", "0.49"], "0.7 plus 0.7 is 1.4."),
    ]


@app.function
def misconception_cards():
    return [
        ("What are the odds of a chance of 0.2?", "0.2", "This takes the chance for the odds."),
        ("What are the odds of a chance of 0.2?", "4", "This turns the ratio upside down."),
        ("A reading doubles the odds of 1. What are the new odds?", "1.5", "This adds half instead of doubling."),
        ("A reading doubles the odds of 1. What are the new odds?", "3", "This adds the ratio to the odds."),
        ("Odds 3 meet a ratio of 2. What are the odds now?", "5", "This adds the ratio to the odds."),
        ("Odds 3 meet a ratio of 2. What are the odds now?", "1.5", "This divides by the ratio."),
        ("Two readings each double the odds. By what do the log odds grow?", "log 4 squared", "This squares twice."),
        ("Two readings each double the odds. By what do the log odds grow?", "log 2", "This counts one reading."),
        ("Log odds 0 meet two steps of 0.7. Where do they land?", "0.7", "This counts one step."),
        ("Log odds 0 meet two steps of 0.7. Where do they land?", "0.49", "This multiplies the steps."),
    ]


@app.function
def quiz_group(where):
    return [(c[1], [c[2], *c[3]]) for c in quiz_cards() if c[0] == where]


@app.function
def quiz_feedback(where, values):
    notes = {(q, o): n for q, o, n in misconception_cards()}
    out = []
    for card, value in zip([c for c in quiz_cards() if c[0] == where], values):
        note = notes.get((card[1], value), "") if value not in (None, card[2]) else ""
        out.append(("title", f"{note} The answer: {card[2]}. {card[4]}"))
    return out


@app.function
def confidence_levels():
    return ("I do not know", "A guess", "Fairly sure", "Sure")


@app.function
def answer_summary(groups):
    out = {"right": 0, "wrong": 0, "open": 0, "gap": 0, "confident_errors": [], "lucky": [], "reread": []}
    for where, chosen, sure in groups:
        cards = [c for c in quiz_cards() if c[0] == where]
        for k, (card, value, level) in enumerate(zip(cards, chosen, sure), start=1):
            if value is None:
                out["open"] += 1
            elif value == card[2]:
                out["right"] += 1
            else:
                out["wrong"] += 1
                out["confident_errors"] += [(where, k)] if level in confidence_levels()[2:] else []
                out["reread"] += [] if where in out["reread"] else [where]
    return out


@app.function
def summary_markdown(summary):
    return f"Right: {summary['right']}"


@app.function
def practice_cards():
    return [
        ("recall", ["A"], "A sensor doubles the odds of rain each time it beeps. It beeps twice. Odds were 1.",
         ("Reread the beeps.", "Think of repeated factors.", "Each beep multiplies."), "1 times 2 times 2 is 4."),
        ("discrimination", ["B"], "Two scores add 0.7 each to a running total from 0. Is that a sum or a product?",
         ("Look at the word add.", "Sums or products.", "Steps add."), "A sum: 1.4."),
    ]


@app.function
def cue_cards():
    return [
        ("A", "What does one reading do to the odds?", "It multiplies them by the likelihood ratio."),
        ("B", "Why do occupancy grids store log odds?", "A product of ratios becomes a sum: one addition per reading."),
    ]


@app.function
def recall_cards():
    return [(q, a) for _, q, a in cue_cards()]


@app.function
def test_practice_answers():
    assert 1 * 2 * 2 == 4


@app.cell(hide_code=True)
def _(mo):
    footing_quiz = [quiz_group("footing")]
    predict_1 = [quiz_group("predict 1")]
    return footing_quiz, predict_1


@app.cell(hide_code=True)
def _(mo):
    check_1 = [quiz_group(1)]
    predict_2 = [quiz_group("predict 2")]
    check_2 = [quiz_group(2)]
    return check_1, check_2, predict_2


@app.cell(hide_code=True)
def _(check_1, check_2, footing_quiz, mo, sure_1, sure_2, sure_footing):
    _s = answer_summary([("footing", footing_quiz, sure_footing), (1, check_1, sure_1), (2, check_2, sure_2)])
    mo.md(summary_markdown(_s))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({p[2]: p[4] for p in practice_cards()})
    return
'''


def notebook(tmp_path, *replacements, name="nb.py"):
    """Write GOOD with each (old, new) replacement applied; each old text must occur."""
    text = GOOD
    for old, new in replacements:
        assert old in text, old
        text = text.replace(old, new)
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def run(fn, path):
    return fn(path)


def test_the_default_run_keeps_its_eight_checks_and_the_flag_adds_six():
    assert [n for n, _ in check.selected_checks()] == DEFAULT
    assert [n for n, _ in check.selected_checks(drag=True, wasm=True)] == DEFAULT + ["drag", "wasm"]
    assert [n for n, _ in check.selected_checks(methods=True)] == DEFAULT + METHODS
    assert [n for n, _ in check.METHOD_CHECKS] == METHODS


@pytest.mark.parametrize("name", [n for n in METHODS if n != "cardprose"])
def test_each_method_check_passes_on_a_good_notebook(tmp_path, name):
    result = dict(check.METHOD_CHECKS)[name](notebook(tmp_path))
    assert result["ok"], result["detail"]


@pytest.mark.skipif(not check.LINT.exists(), reason="the writing-ste100 linter is not installed")
def test_cardprose_passes_short_cards_and_flags_a_long_sentence(tmp_path):
    assert check.check_cardprose(notebook(tmp_path))["ok"]
    long = " ".join(["word"] * 24) + "."
    bad = notebook(tmp_path, ('"This counts one step."', f'"{long}"'), name="long.py")
    result = check.check_cardprose(bad)
    assert not result["ok"] and "1 long" in result["detail"]


def test_a_section_without_a_prediction_fails(tmp_path):
    path = notebook(tmp_path, ('("predict 2",', '("predicted 2",'))
    result = check.check_predict(path)
    assert not result["ok"] and "section 2: no prediction card" in result["detail"]


def test_a_prediction_shown_after_its_check_fails(tmp_path):
    path = notebook(tmp_path, ('    predict_2 = [quiz_group("predict 2")]\n    check_2 = [quiz_group(2)]',
                               '    check_2 = [quiz_group(2)]\n    predict_2 = [quiz_group("predict 2")]'))
    result = check.check_predict(path)
    assert not result["ok"] and "after the check" in result["detail"]


def test_a_section_check_that_no_cell_shows_fails(tmp_path):
    path = notebook(tmp_path, ("    check_2 = [quiz_group(2)]\n", ""))
    result = check.check_predict(path)
    assert not result["ok"] and "no cell shows quiz_group(2)" in result["detail"]


def test_a_wrong_option_without_a_note_fails(tmp_path):
    path = notebook(tmp_path, ('        ("Log odds 0 meet two steps of 0.7. Where do they land?", "0.49", "This multiplies the steps."),\n', ""))
    result = check.check_notes(path)
    assert not result["ok"] and "no note for '0.49'" in result["detail"]


def test_feedback_that_hides_the_note_fails(tmp_path):
    path = notebook(tmp_path, ('out.append(("title", f"{note} The answer', 'out.append(("title", f"The answer'))
    result = check.check_notes(path)
    assert not result["ok"] and "does not show the note" in result["detail"]


def test_the_summary_must_read_every_quiz_group(tmp_path):
    path = notebook(tmp_path, (', (2, check_2, sure_2)])', '])'))
    result = check.check_sure(path)
    assert not result["ok"] and "answer_summary() reads" in result["detail"]


def test_a_summary_that_misses_confident_errors_fails(tmp_path):
    path = notebook(tmp_path, ('if level in confidence_levels()[2:] else []', 'if False else []'))
    result = check.check_sure(path)
    assert not result["ok"] and "sorts a test visit wrongly" in result["detail"]


def test_a_practice_statement_that_names_its_target_fails(tmp_path):
    path = notebook(tmp_path, ("Two scores add 0.7 each", "Log odds add 0.7 each"))
    result = check.check_practice(path)
    assert not result["ok"] and "names its target B" in result["detail"]


def test_practice_needs_two_modes_three_hints_and_its_test(tmp_path):
    path = notebook(tmp_path, ('("discrimination", ["B"]', '("recall", ["B"]'),
                    ('("Look at the word add.", "Sums or products.", "Steps add.")', '("Look at the word add.",)'),
                    ("def test_practice_answers", "def check_practice_answers"))
    detail = check.check_practice(path)["detail"]
    assert "at least 2 modes" in detail and "3 hints" in detail and "test_practice_answers" in detail


def test_cues_flag_unknown_targets_yes_no_questions_leaks_and_uncovered_nodes(tmp_path):
    path = notebook(tmp_path,
                    ('("A", "What does one reading do to the odds?"', '("Z", "Does one reading change the odds?"'),
                    ('"Why do occupancy grids store log odds?"',
                     '"A product of ratios becomes a sum: one addition per reading. Why store log odds?"'))
    detail = check.check_cues(path)["detail"]
    assert "target Z" in detail and "yes/no" in detail and "contains its answer" in detail
    assert "map nodes without a cue: ['A']" in detail


def test_recall_cards_must_come_from_the_cues(tmp_path):
    path = notebook(tmp_path, ("return [(q, a) for _, q, a in cue_cards()]", 'return [("Q?", "A.")]'))
    result = check.check_cues(path)
    assert not result["ok"] and "recall_cards() must be" in result["detail"]


def test_a_notebook_without_the_methods_fails_each_method_check():
    kalman = APP / "robotics" / "06_kalman_1d.py"
    results = {name: fn(kalman) for name, fn in check.METHOD_CHECKS if name != "cardprose"}
    assert not any(r["ok"] for r in results.values()), results


def test_wrong_options_may_be_a_dict_of_notes(tmp_path):
    # The pilots keep each note beside its option: wrong answers as {option: note}, misconception_cards() derived.
    path = notebook(tmp_path,
                    ('["0.2", "4"], "0.2 / 0.8 = 0.25."', '{"0.2": "This takes the chance for the odds.", '
                     '"4": "This turns the ratio upside down."}, "0.2 / 0.8 = 0.25."'),
                    ('["5", "1.5"], "3 times 2 is 6."', '{"5": "This adds the ratio to the odds.", '
                     '"1.5": "This divides by the ratio."}, "3 times 2 is 6."'))
    for name in ("notes", "sure", "cardprose"):
        if name == "cardprose" and not check.LINT.exists():
            continue
        result = dict(check.METHOD_CHECKS)[name](path)
        assert result["ok"], (name, result["detail"])
