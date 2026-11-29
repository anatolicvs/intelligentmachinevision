# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.3",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import datetime as dt
    import json
    import pathlib

    DECK = pathlib.Path(__file__).resolve().parent / "deck.json"
    STATE = pathlib.Path.home() / ".interactive_math" / "recall_state.json"
    INTERVALS = {1: 1, 2: 2, 3: 4, 4: 8, 5: 16}      # Leitner box -> days until the next review


@app.function
def schedule(entry, knew, today):
    """One review of one card. A known card moves up one box; a missed card goes back to box 1.

    entry: {"box": int, "due": "YYYY-MM-DD"} or None for a new card. Returns the new entry.
    """
    box = 1 if entry is None else int(entry["box"])
    box = min(box + 1, max(INTERVALS)) if knew else 1
    return {"box": box, "due": (today + dt.timedelta(days=INTERVALS[box])).isoformat()}


@app.function
def due_cards(cards, state, today):
    """New cards and cards whose due date is today or earlier, the lowest box first."""
    def key(card):
        entry = state.get(card["id"])
        return (0 if entry is None else int(entry["box"]), card["notebook"])
    due = [c for c in cards if c["id"] not in state or dt.date.fromisoformat(state[c["id"]]["due"]) <= today]
    return sorted(due, key=key)


@app.function
def load_state(path=STATE):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@app.function
def save_state(state, path=STATE):
    """Write the review state outside the repository. Returns False where no file system exists (browser export)."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, indent=1), encoding="utf-8")
        return True
    except OSError:
        return False


@app.function
def test_known_card_moves_up_and_waits_longer():
    today = dt.date(2026, 1, 1)
    first = schedule(None, True, today)
    second = schedule(first, True, today)
    assert (first["box"], second["box"]) == (2, 3)
    assert dt.date.fromisoformat(second["due"]) - today == dt.timedelta(days=INTERVALS[3])


@app.function
def test_missed_card_goes_back_to_box_one():
    today = dt.date(2026, 1, 1)
    assert schedule({"box": 5, "due": "2026-01-01"}, False, today) == {"box": 1, "due": "2026-01-02"}


@app.function
def test_top_box_stays_top():
    assert schedule({"box": 5, "due": "2026-01-01"}, True, dt.date(2026, 1, 1))["box"] == 5


@app.function
def test_due_cards_selects_new_and_late_cards():
    cards = [{"id": "a", "notebook": "x"}, {"id": "b", "notebook": "x"}, {"id": "c", "notebook": "x"}]
    state = {"b": {"box": 2, "due": "2026-01-10"}, "c": {"box": 3, "due": "2025-12-31"}}
    assert [c["id"] for c in due_cards(cards, state, dt.date(2026, 1, 1))] == ["a", "c"]


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Recall

    Each card asks one question from an interactive_math notebook. Answer it from memory, then open the answer.
    A known card comes back after 2, 4, 8 and 16 days. A missed card comes back tomorrow.
    This app stores your progress in `~/.interactive_math/recall_state.json`, outside the repository.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    get_state, set_state = mo.state(load_state())
    get_index, set_index = mo.state(0)
    return get_index, get_state, set_index, set_state


@app.cell(hide_code=True)
def _(get_state, mo):
    _cards = json.loads(DECK.read_text(encoding="utf-8"))["cards"] if DECK.is_file() else []
    today = dt.date.today()
    due = due_cards(_cards, get_state(), today)
    mo.md(f"**{len(due)}** cards are due today, of **{len(_cards)}** cards in the deck.")
    return due, today


@app.cell(hide_code=True)
def _(due, get_index, get_state, mo, set_index, set_state, today):
    def _answer(knew):
        card = due[get_index() % len(due)]
        state = dict(get_state())
        state[card["id"]] = schedule(state.get(card["id"]), knew, today)
        save_state(state)
        set_state(state)
        set_index(0)

    if not due:
        _view = mo.md("No card is due. Come back tomorrow.")
    else:
        _card = due[get_index() % len(due)]
        _view = mo.vstack([
            mo.md(f"*{_card['title']}*  \n### {_card['front']}"),
            mo.accordion({"Answer": mo.md(_card["back"])}),
            mo.hstack([
                mo.ui.button(label="I knew it", on_click=lambda _: _answer(True)),
                mo.ui.button(label="I did not know it", on_click=lambda _: _answer(False)),
            ], justify="start", gap=1),
            mo.md(f"Notebook: `{_card['notebook']}`"),
        ], gap=0.8)
    _view
    return


if __name__ == "__main__":
    app.run()
