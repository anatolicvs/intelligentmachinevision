"""The search without a GPU and without a language model."""
import json
import pathlib
import random
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import search  # noqa: E402
import searchers  # noqa: E402
from recipe import SETTINGS, check, draw  # noqa: E402

GOOD = draw(random.Random(1))


@pytest.mark.parametrize("change", [{"lr": 1}, {"width": 300}, {"depth": 2.5}, {"batch": True}, {"horizon": 4, "execute": 5}, {"extra": 1}])
def test_a_wrong_recipe_does_not_start(change):
    assert check(GOOD) == "" and check({**GOOD, **change})


def result(recipe: dict) -> dict:
    """A stand-in for a training: more noise in the training wins more games."""
    return {"recipe": recipe, "won": round(1000 * recipe["noise"]), "covered": 0.5, "loss": 0.1, "games": 100}


@pytest.mark.parametrize("kind", ["random", "tpe"])
def test_searchers_propose_allowed_recipes_and_choose_the_best(kind):
    s, history = searchers.SEARCHERS[kind](0), []
    for left in (2, 1, 0):
        plans = s.propose(history, 6, left)
        assert [check(p["recipe"]) for p in plans] == [""] * 6
        history += [result(p["recipe"]) for p in plans]
    assert history[s.choose(history)["number"]]["won"] == max(h["won"] for h in history)


def test_tpe_learns_from_the_results():
    s, history = searchers.Tpe(0), []
    for left in range(9, -1, -1):
        history += [result(p["recipe"]) for p in s.propose(history, 6, left)]
    mean = lambda rows: sum(h["won"] for h in rows) / len(rows)  # noqa: E731
    assert mean(history[-12:]) > mean(history[:12]) + 15


def test_the_agent_hears_why_a_recipe_was_refused(monkeypatch):
    asked = []

    def answer(self, question, schema):
        asked.append(question)
        bad = {**GOOD, "lr": 5} if len(asked) == 1 else GOOD
        return {"notes": "try more noise", "plans": [{"why": "a", "recipe": GOOD}, {"why": "b", "recipe": bad}]}

    monkeypatch.setattr(searchers.Agent, "ask", answer)
    agent = searchers.Agent(0)
    assert len(agent.propose([], 2, 3)) == 2
    assert "lr=5 is outside" in asked[1] and agent.refused == ["lr=5 is outside 1e-05 to 0.01"]
    agent.propose([result(GOOD)], 2, 2)
    assert "try more noise" in asked[-1] and str(GOOD["lr"]) in asked[-1]


def test_a_second_call_goes_on_where_the_first_one_stopped(tmp_path, monkeypatch):
    runs = []

    def fake(command, **_):
        folder = pathlib.Path(next(c for c in command if str(c).startswith("--out="))[6:])
        runs.append(folder.name)
        folder.joinpath("result.json").write_text(json.dumps(result(json.loads(command[2]))))

    monkeypatch.delenv("TENSORBOARD_ROOT", raising=False)
    monkeypatch.setattr(search.subprocess, "run", fake)
    first = search.search("random", 0, search.Trainings(tmp_path, 1, 2, 1))
    assert len(runs) == search.ROUNDS * search.AT_ONCE + len(search.FINAL_SEEDS) and len(first["trials"]) == 24
    (tmp_path / "random-0.json").unlink()
    (tmp_path / "random-0" / "05" / "result.json").unlink()
    again = search.search("random", 0, search.Trainings(tmp_path, 1, 2, 1))
    assert runs[-1] == "05" and again["trials"] == first["trials"]
    count = len(runs)
    search.Trainings(tmp_path, 1, 2, 1).run("random-0/05", GOOD, 5)         # another recipe under the same name
    assert len(runs) == count + 1


def test_the_prompt_names_every_setting():
    assert all(f"- {name}:" in searchers.settings_text() for name in SETTINGS)


def test_the_agent_gives_numbers_before_texts(monkeypatch):
    """A text that hits its limit goes on in the next field. One search chose training 10, because its reason ended with "noise is ~"."""
    asked = []

    def fake(_, question, schema):
        asked.append(schema)
        return {"plans": [{"recipe": GOOD, "why": ""}], "notes": "", "number": 0}

    monkeypatch.setattr(searchers.Agent, "ask", fake)
    agent = searchers.Agent(0)
    agent.propose([], 1, 0)
    agent.choose([{"recipe": GOOD, **result(GOOD)}])
    plans, choice = asked
    assert list(plans["properties"]) == ["plans", "notes"] and list(plans["properties"]["plans"]["items"]["properties"]) == ["recipe", "why"]
    assert list(choice["properties"]) == ["number", "why"]
