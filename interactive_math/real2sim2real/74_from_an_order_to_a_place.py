# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.23.3",
#     "wigglystuff==0.6.2",
#     "numpy",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import heapq
    import json
    import math
    import re

    import numpy as np


@app.function
def toy_numbers():
    """The numbers of the toy robot on this page. We chose them, and no real robot uses them.

    half: half the width of the robot, in m. margin: extra room in m. price, fade: the price near an obstacle, 1 + price * e^(-side room / fade).
    gap: least distance between the middles of two things, in m. tick: seconds between two commands to the arm.
    """
    return {"half": 0.29, "margin": 0.03, "price": 30, "fade": 0.1, "gap": 0.17, "tick": 0.1}


@app.function
def plates():
    """The two table tops of the toy: middle and half size in m, and the direction to the left of the robot in front of it."""
    return {
        "counter": {"middle": (0.97, -4.5), "half": (0.19, 0.78), "left": (0, -1)},
        "table": {"middle": (-2.77, -5.1), "half": (0.38, 0.30), "left": (-1, 0)},
    }


@app.function
def first_places():
    """Where the seven things stand at the start: name -> (plate, x, y) in m."""
    return {
        "red can": ("counter", 1.0, -4.5), "white mug": ("counter", 1.0, -4.2),
        "drinking glass": ("counter", 1.0, -4.8), "blue paper cup": ("counter", 1.0, -3.9),
        "purple bottle": ("table", -2.92, -5.16), "green pear": ("table", -2.79, -5.32), "pink box": ("table", -3.05, -5.32),
    }


@app.function
def read_form(said, places):
    """The checks on an answer of the language model. Returns (steps, sentence, names that are not on the list).

    said: the text of the language model. places: name -> (plate, x, y). A step is (thing, plate, wish).
    """
    try:
        answer = json.loads(re.search(r"\{.*\}", said, re.S)[0])
        wanted = [(str(s["take"]), str(s.get("put"))) for s in answer.get("steps", [])]
    except (TypeError, ValueError, KeyError, AttributeError):
        return [], "I did not understand this.", []
    now, steps, unknown = {name: p[0] for name, p in places.items()}, [], []
    for thing, put in wanted:
        if thing not in now:
            unknown.append(str(thing))
            continue
        near = max((name for name in now if name in put and name != thing), key=len, default=None)
        side = next((w for w in ("left of", "right of") if w in put), "next to")
        wish = f"{side} {near}" if near else next((w for w in ("corner", "middle") if w in put), "anywhere")
        plate = now[near] if near else next((p for p in ("counter", "table") if p in put), None)
        if not plate:
            plate = now[thing] if wish != "anywhere" else "table" if now[thing] == "counter" else "counter"
        if wish != "anywhere" or plate != now[thing]:
            steps.append((thing, plate, wish))
            now[thing] = plate
    return steps, "This is done already." if wanted and not steps and not unknown else str(answer.get("say", "")), unknown


@app.function
def plate_points(plate):
    """Points on a table top, 2 cm apart and at least 5 cm from its edge. It does not ask if an arm reaches them."""
    (x, y), (dx, dy) = plates()[plate]["middle"], plates()[plate]["half"]
    gx, gy = np.meshgrid(np.arange(x - dx + 0.06, x + dx - 0.05, 0.02), np.arange(y - dy + 0.06, y + dy - 0.05, 0.02))
    return np.c_[gx.ravel(), gy.ravel()]


@app.function
def free_place(thing, plate, wish, places):
    """The free point that is nearest to the wish: (plate, x, y) in m, or None if there is no room."""
    gap, (mx, my), (dx, dy) = toy_numbers()["gap"], plates()[plate]["middle"], plates()[plate]["half"]
    near = max((name for name in places if name != thing and name in wish), key=len, default=None)
    if near:
        plate, *spot = places[near]
        side = ("left" in wish) - ("right" in wish)
        perfect = np.array([np.add(spot, gap * k * np.array(plates()[plate]["left"])) for k in ([side] if side else [-1, 1])])
    elif "corner" in wish:
        perfect = np.array([[mx + i * dx, my + j * dy] for i in (-1, 1) for j in (-1, 1)])
    else:
        perfect = np.array([[mx, my]])
    others = np.array([p[1:] for name, p in places.items() if name != thing and p[0] == plate]).reshape(-1, 2)
    points = plate_points(plate)
    points = points[(np.linalg.norm(points[:, None] - others, axis=2) > gap).all(1)]
    if not len(points):
        return None
    now = places[thing][1:] if places[thing][0] == plate else perfect[0]
    miss = np.linalg.norm(points[:, None] - perfect, axis=2).min(1)
    best = int((miss + 0.02 * np.linalg.norm(points - now, axis=1)).argmin())
    if miss[best] > 0.3 and wish != "anywhere":
        return None
    return plate, float(points[best, 0]), float(points[best, 1])


@app.function
def answers():
    """Orders, and an answer in the form for each. We wrote these answers by hand; no model gave them."""
    return {
        "put the cup next to the glass": '{"steps": [{"take": "blue paper cup", "put": "next to drinking glass"}], "say": "I will put the blue paper cup next to the drinking glass."}',
        "take the soda away": '{"steps": [{"take": "red can", "put": "not said"}], "say": "I will take the red can away."}',
        "put the bread on the table": '{"steps": [], "say": "I do not see any bread."}',
        "the same order, but the model invents a thing": '{"steps": [{"take": "bread", "put": "on the table"}], "say": "I will put the bread on the table."}',
        "put the can on the counter": '{"steps": [{"take": "red can", "put": "on the counter"}], "say": "I will put the red can on the counter."}',
        "the model forgets the form": "Sure, I will take care of it!",
        "the model means the wrong thing": '{"steps": [{"take": "white mug", "put": "next to drinking glass"}], "say": "I will put the white mug next to the drinking glass."}',
    }


@app.function
def sight_distance(height, angle):
    """How far ahead the line of sight meets a plane that lies `height` below the camera. angle: degrees below the horizon."""
    return height / math.tan(math.radians(angle))


@app.function
def room():
    """The toy room of section 3 in m: size, one island (x0, y0, x1, y1), start and goal, and the size of a map cell."""
    return {"size": (4.5, 3.0), "island": (1.75, 0.95, 2.75, 1.75), "start": (0.675, 0.675), "goal": (3.825, 0.675), "cell": 0.05}


@app.function
def cell_middles():
    """x and y of the middle of each map cell, in m."""
    (w, h), c = room()["size"], room()["cell"]
    return np.meshgrid((np.arange(round(w / c)) + 0.5) * c, (np.arange(round(h / c)) + 0.5) * c)


@app.function
def distance_to_furniture(x, y):
    """Distance from a point to the island or to the nearest wall, in m."""
    (w, h), (x0, y0, x1, y1) = room()["size"], room()["island"]
    island = np.hypot(np.maximum(np.maximum(x0 - x, x - x1), 0), np.maximum(np.maximum(y0 - y, y - y1), 0))
    return np.minimum(island, np.minimum(np.minimum(x, w - x), np.minimum(y, h - y)))


@app.function
def price_map(width, price):
    """The price of each cell for the middle of a robot of this width: 1 in the open, more near furniture, infinite where it does not fit."""
    q, side = toy_numbers(), distance_to_furniture(*cell_middles()) - width / 2
    return np.where(side > q["margin"], 1 + price * np.exp(-side / q["fade"]), np.inf)


@app.function
def cheapest_path(prices):
    """Dijkstra from the start to the goal of the toy room. Returns (cells as (row, column), total price), or (None, inf).

    A step costs its length in m times the mean price of its two cells.
    """
    c = room()["cell"]
    start, goal = ((int(p[1] / c), int(p[0] / c)) for p in (room()["start"], room()["goal"]))
    p, (rows, columns) = prices.tolist(), prices.shape
    moves = [(i, j, c * math.hypot(i, j) / 2) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
    best, before, done, heap = {start: 0.0}, {}, set(), [(0.0, start)]
    while heap:
        cost, here = heapq.heappop(heap)
        if here == goal:
            path = [goal]
            while path[-1] != start:
                path.append(before[path[-1]])
            return np.array(path[::-1]), cost
        if here in done:
            continue
        done.add(here)
        for i, j, half_step in moves:
            v, u = here[0] + i, here[1] + j
            if 0 <= v < rows and 0 <= u < columns and p[v][u] < math.inf:
                new = cost + half_step * (p[here[0]][here[1]] + p[v][u])
                if new < best.get((v, u), math.inf):
                    best[v, u], before[v, u] = new, here
                    heapq.heappush(heap, (new, (v, u)))
    return None, math.inf


@app.function
def drive(width, price):
    """The way through the toy room: its points in m, its length in m, the least room at the side of the robot in cm, its price, and which way it takes."""
    path, cost = cheapest_path(price_map(width, price))
    if path is None:
        return None
    points = (path[:, ::-1] + 0.5) * room()["cell"]
    side = float(distance_to_furniture(*points.T).min() - width / 2)
    long_way = points[:, 1].max() > room()["island"][3]
    return {"points": points, "metres": float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()), "side_cm": 100 * side, "price": cost, "way": "long way" if long_way else "short way"}


@app.function
def recall_cards():
    """Questions for spaced recall. interactive_math/recall/build_deck.py collects them."""
    return [
        ("What does the language model write, and what does code do with it?",
         "It fills a form: which thing, which place in words, and a sentence for the person. Code checks the names and turns the words into metres."),
        ("Which mistake of the language model can no check of the form find?",
         "A step that is possible but not meant, for example the mug instead of the cup."),
        ("A camera looks down at the angle a below the horizon. The assumed height is wrong by e. How far off is the place?",
         "e divided by tan a, along the line of sight. A flat view makes the same height error worse."),
        ("Why can a planner treat a wide robot as a single point?",
         "It first grows all furniture by half the robot's width plus a margin. Where the point fits, the robot fits."),
        ("What does the price near furniture change that the margin does not?",
         "The margin forbids cells. The price makes near cells expensive, so the path keeps more distance where there is room."),
    ]


@app.function
def given_truths():
    """Facts this notebook takes as given: (id, map label, statement). Each one holds without exceptions."""
    return [
        ("T1", "Code compares names exactly",
         "The code accepts a thing only if its name stands on the list, letter by letter."),
        ("T2", "Pixel gives a line of sight",
         "A pixel, with the place and the direction of the camera, fixes one straight line in the room."),
        ("T3", "Tangent in a right triangle",
         "In a right triangle the tangent of an angle is the opposite side divided by the adjacent side."),
        ("T4", "Dijkstra finds the cheapest path",
         "Dijkstra's algorithm finds a path with the lowest total price if no step has a negative price."),
    ]


@app.function
def idea_map():
    """The dependency map: (id, label, parents). Parents come first; the node that nothing needs is the goal."""
    return [
        ("F", "Words become a checked form", ["T1"]),
        ("S", "A pixel becomes a place", ["F", "T2", "T3"]),
        ("M", "A place becomes a path", ["S", "T4"]),
        ("G", "Who decides what", ["F", "M"]),
    ]


@app.function
def quiz_cards():
    """Quiz questions: (where, question, right answer, wrong answers, explanation)."""
    return [
        ("footing", "You know the pixel of a cup and where the camera is. What do you know about the cup?",
         "The line on which it lies", ["Its exact place in the room", "Its distance from the camera"],
         "The distance is missing (T2). If this was new, read [Rays and depth](../perception/02_rays_and_depth.py), section 1."),
        ("footing", "A path has two steps of 1 m. The prices are 1 and 5 per metre. What does the path cost?",
         "6", ["2", "5"],
         "Each step costs its length times its price, and the costs add up: 1 + 5 = 6. If this was new, read [Dijkstra, A* and weighted A*](../robotics/13_path_planning.py)."),
        (1, "The language model answers with a thing that is not on the list. What does the code do?",
         "It drops this step", ["It takes the most similar thing", "It asks the model again"],
         "The name must match the list exactly (T1). Choosing the meant thing is the job of the language model."),
        (1, "The person means the cup, and the model writes the mug. Who notices?",
         "Only the person", ["The code that checks the form", "The search for a free place"],
         "The mug is on the list and can be moved. So every check passes. But the robot says aloud what it will do."),
        (2, "The camera looks 45 degrees down. The assumed table is 3 cm too low. How far off is the place?",
         "3 cm", ["0 cm", "6 cm"],
         "tan 45 degrees is 1, so the error along the table equals the error of the height (T3)."),
        (2, "The same height error, but the camera looks from a flatter angle. What happens to the error along the table?",
         "It grows", ["It shrinks", "It stays the same"],
         "The tangent of a smaller angle is smaller, and the height error is divided by it."),
        (3, "A robot is 58 cm wide and wants 3 cm of room on each side. Which gap is just too narrow?",
         "64 cm", ["70 cm", "80 cm"],
         "58 + 3 + 3 = 64 cm. The middle of the robot must stay more than 32 cm away from both sides."),
        (3, "You raise the price near furniture. The robot now takes a longer way. Why?",
         "The gap became more expensive", ["The gap became too narrow", "The search made a mistake"],
         "The robot still fits. But the metres in the gap now cost more than the extra metres of the long way (T4)."),
    ]


@app.function
def quiz_options(card):
    """The options of a quiz card in a fixed mixed order: the right answer is not always first."""
    _, question, right, wrongs, _ = card
    options = [right, *wrongs]
    order = np.random.default_rng(sum(map(ord, question))).permutation(len(options))
    return [options[i] for i in order]


@app.function
def quiz_group(where):
    """(numbered question, options) for the quiz cards of `where`, in order."""
    cards = [c for c in quiz_cards() if c[0] == where]
    return [(f"{k}. {c[1]}", quiz_options(c)) for k, c in enumerate(cards, start=1)]


@app.function
def quiz_feedback(where, values):
    """(title, text) for each quiz question of `where`, given the chosen options (None: no answer yet)."""
    cards = [c for c in quiz_cards() if c[0] == where]
    out = []
    for k, (card, value) in enumerate(zip(cards, values), start=1):
        right, why = card[2], card[4]
        if value is None:
            out.append((f"Question {k}: answer first, then open", f"The answer: {right}. {why}"))
        elif value == right:
            out.append((f"Question {k}: right", why))
        else:
            out.append((f"Question {k}: not this one", f"The answer: {right}. {why}"))
    return out


@app.function
def map_mermaid():
    """The dependency map as Mermaid code: the given truths on top, the goal at the bottom."""
    lines = ["graph TD"]
    lines += [f'    {tid}(["{tid}: {label}"])' for tid, label, _ in given_truths()]
    for nid, label, parents in idea_map():
        lines.append(f'    {nid}["{label}"]')
        lines += [f"    {p} --> {nid}" for p in parents]
    return "\n".join(lines)


@app.function
def test_the_form():
    places, by_order = first_places(), answers()
    assert read_form(by_order["put the cup next to the glass"], places)[0] == [("blue paper cup", "counter", "next to drinking glass")]
    assert read_form(by_order["take the soda away"], places)[0] == [("red can", "table", "anywhere")]
    assert read_form(by_order["put the bread on the table"], places) == ([], "I do not see any bread.", [])
    assert read_form(by_order["the same order, but the model invents a thing"], places)[::2] == ([], ["bread"])
    assert read_form(by_order["put the can on the counter"], places)[:2] == ([], "This is done already.")
    assert read_form(by_order["the model means the wrong thing"], places)[0] == [("white mug", "counter", "next to drinking glass")]
    for text in (by_order["the model forgets the form"], "", "{", "[1, 2]", '{"steps": 3}', '{"steps": [5]}', '{"steps": [{"put": "x"}]}'):
        assert read_form(text, places)[:2] == ([], "I did not understand this.")
    assert read_form('{"steps": [{"take": ["red can"], "put": 5}]}', places)[0] == []
    # A name or a number that the code does not know in "put" is no error: the detail is lost, and the thing goes to the other table top.
    for put in ("next to the toaster", "1.05, -4.80"):
        assert read_form(json.dumps({"steps": [{"take": "blue paper cup", "put": put}]}), places)[0] == [("blue paper cup", "table", "anywhere")]


@app.function
def test_free_place_against_a_search_over_all_points():
    places = first_places()
    for thing in places:
        for plate in plates():
            for wish in ("anywhere", "corner", "middle", "next to drinking glass", "left of green pear", "right of red can"):
                if thing in wish:
                    continue
                found = free_place(thing, plate, wish, places)
                target = next((places[n] for n in places if n in wish), None)
                on = target[0] if target else plate
                others = [p[1:] for n, p in places.items() if n != thing and p[0] == on]
                free = [q for q in plate_points(on) if all(math.dist(q, o) > 0.17 for o in others)]
                if found is None:
                    assert wish != "anywhere"
                    continue
                assert found[0] == on and min(math.dist(found[1:], q) for q in free) < 1e-12
                if target and "next" in wish:  # both sides are perfect: no free point is clearly nearer to one of them
                    side = np.array(plates()[on]["left"]) * 0.17
                    def miss(q):
                        return min(math.dist(q, np.add(target[1:], side)), math.dist(q, np.subtract(target[1:], side)))
                    assert miss(found[1:]) <= min(map(miss, free)) + 0.03


@app.function
def test_sight_distance_against_a_ray():
    # Second way: walk along the direction of the ray until it has dropped by the height.
    for height, angle in ((24.0, 40), (10.0, 20), (60.0, 80)):
        direction = np.array([math.cos(math.radians(angle)), -math.sin(math.radians(angle))])
        assert abs((-height / direction[1] * direction)[0] - sight_distance(height, angle)) < 1e-9
        assert abs(sight_distance(height + 3, angle) - sight_distance(height, angle) - sight_distance(3, angle)) < 1e-9


@app.function
def test_cheapest_path_against_sweeps_over_the_map():
    # Second way without a heap: lower every cell by its best neighbour until nothing changes.
    c = room()["cell"]
    for width, price in ((0.58, 0), (0.58, 10), (0.58, 30), (1.0, 60)):
        p = price_map(width, price)
        big = np.pad(p, 1, constant_values=np.inf)
        cost = np.full(big.shape, np.inf)
        cost[int(room()["start"][1] / c) + 1, int(room()["start"][0] / c) + 1] = 0.0
        while True:
            old = cost.copy()
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    if i or j:
                        cost = np.minimum(cost, np.roll(cost, (i, j), (0, 1)) + c * math.hypot(i, j) / 2 * (big + np.roll(big, (i, j), (0, 1))))
            if np.array_equal(old, cost):
                break
        assert abs(cost[int(room()["goal"][1] / c) + 1, int(room()["goal"][0] / c) + 1] - cheapest_path(p)[1]) < 1e-9


@app.function
def test_distance_to_furniture_against_points_on_the_edges():
    (w, h), (x0, y0, x1, y1), t = room()["size"], room()["island"], np.linspace(0, 1, 2001)
    edges = [np.c_[a + (c - a) * t, b + (d - b) * t] for a, b, c, d in
             ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0), (0, 0, w, 0), (w, 0, w, h), (w, h, 0, h), (0, h, 0, 0))]
    points = np.concatenate(edges)
    for x, y in ((0.7, 0.6), (2.2, 0.4), (3.1, 2.0), (4.4, 2.9), (1.6, 1.3)):
        assert abs(np.min(np.hypot(points[:, 0] - x, points[:, 1] - y)) - distance_to_furniture(x, y)) < 1e-3


@app.function
def test_when_the_gaps_close():
    # The short way is 95 cm wide, the long way 125 cm. With 3 cm on each side they close at 89 and 119 cm.
    assert drive(0.88, 0)["way"] == "short way" and drive(0.90, 0)["way"] == "long way"
    assert drive(1.18, 0)["way"] == "long way" and drive(1.20, 0) is None and drive(1.20, 60) is None


@app.function
def test_numbers_that_the_text_quotes():
    q = toy_numbers()
    assert round(sight_distance(24, 40), 1) == 28.6 and round(sight_distance(5.75, 40), 1) == 6.9
    assert abs(sight_distance(3, 45) - 3) < 1e-9
    assert round(2 * 100 * q["half"]) == 58 and round(200 * (q["half"] + q["margin"])) == 64
    assert round(100 * math.sqrt(2) * q["half"]) == 41 and round(1 / q["tick"]) == 10
    assert drive(0.58, 10)["way"] == "short way" and drive(0.58, 30)["way"] == "long way"
    assert round(1 + 30 * math.exp(-0.185 / 0.1), 1) == 5.7


@app.function
def test_learning_design():
    seen = {t[0] for t in given_truths()}
    for nid, _, parents in idea_map():
        assert parents and all(p in seen for p in parents)
        seen.add(nid)
    for card in quiz_cards():
        options = quiz_options(card)
        assert card[2] in options and len(options) == 1 + len(card[3])
    assert sum(len(quiz_group(w)) for w in {c[0] for c in quiz_cards()}) == len(quiz_cards())


@app.cell
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    # One color for each role, the same in every chapter (AUTHORING.md).
    STATE = {"light": "#246bce", "dark": "#75a7ff"}
    UNCERTAINTY = {"light": "#b45b1b", "dark": "#ffad66"}
    WEIGHT = {"light": "#a23b78", "dark": "#ff93cc"}
    MODEL = {"light": "#6f5cbd", "dark": "#b9a8ff"}
    return MODEL, ObservablePlot, STATE, TangleLatex, UNCERTAINTY, WEIGHT, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # From a typed order to a place in metres

    A person types: "put the cup next to the glass". The wheels and the arm of a robot need metres and angles.
    A language model can read the sentence. But it does not move the arm.
    Between the sentence and the motors stand three small programs. Each one does a job that we can check.

    | Step | Who does it | What comes out |
    |:---|:---|:---|
    | 1. Words to a form | a language model, then plain code | a thing, a table top, a free point |
    | 2. Pixel to a place | a line of sight and a plane | where the thing stands, in metres |
    | 3. Place to a path | a map with prices | a way for the wheels |

    | Related code in the repository | File |
    |:---|:---|
    | A name becomes a box and a mask in a photo | [`segment_florence_sam2.py`](../../real2sim2real/plugins/segment_florence_sam2.py) |
    | A path on a map with furniture that is made larger | [sheet 11 of the mobile robotics lessons](../../mobile_robotics/sheet11_planning/README.md) |

    This page builds each program as a small toy. No robot moves here, and no language model runs.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    footing_quiz = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group("footing")])
    mo.vstack(
        [
            mo.md(r"""
            ## Before you start

            These questions check what this notebook builds on. Pick an answer, then open its line below.
            A wrong answer names the notebook to read first.
            """),
            *footing_quiz,
        ]
    )
    return (footing_quiz,)


@app.cell(hide_code=True)
def _(footing_quiz, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback("footing", footing_quiz.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## What this notebook takes as given

            These facts hold without exceptions. Every idea below rests on them.
            """),
            mo.md("| Id | Fact |\n|---|:---|\n" + "\n".join(f"| {t} | {s} |" for t, _, s in given_truths())),
            mo.mermaid(map_mermaid()),
            mo.md(r"""
            Read the map from the top. An arrow means: the upper box is needed for the lower box.
            The bottom box is the goal of this notebook.
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _tick = toy_numbers()["tick"]
    mo.md(rf"""
    ## 1. The language model fills a form

    Say the language model drives the arm, and one answer takes a second.
    The arm wants a new command every {_tick} seconds, so {round(1 / _tick)} commands would pass without an answer.
    And the model does not know any metres. Its question only says "red can on the table, white mug on the counter".

    So it gets a job that fits: understand the person. It must fill a form in the format JSON:

    - `take`: the name of a thing, exactly as on our list,
    - `put`: the new place in words, for example "next to drinking glass" or "in the corner",
    - `say`: one sentence for the person.

    The rest is plain code. It compares the names with its list (T1), and it finds a free point.
    Every other thing must be more than {100 * toy_numbers()["gap"]:.0f} cm away from this point, because the open hand needs room.
    We wrote the answers below by hand, one for each case.
    Predict before you choose: which of them does the code stop?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    order = mo.ui.dropdown(options=list(answers()), value="put the cup next to the glass", label="Order or case")
    return (order,)


@app.cell(hide_code=True)
def _(mo, order):
    form = mo.ui.text_area(value=answers()[order.value], label="Answer of the model. Edit it, then click outside the box:", rows=3, full_width=True)
    return (form,)


@app.cell(hide_code=True)
def _(ObservablePlot, form, mo, order):
    _places = first_places()
    _steps, _say, _unknown = read_form(form.value, _places)
    _lines, _plate, _new, _old = [], "counter", None, None
    for _thing, _to, _wish in _steps:
        _spot = free_place(_thing, _to, _wish, _places)
        if _spot is None:
            _lines.append(f"| {_thing} | {_to}, {_wish} | There is no room for the {_thing}. |")
            continue
        _old, _new, _plate = _places[_thing], _spot, _spot[0]
        _places[_thing] = _spot
        _lines.append(f"| {_thing} | {_to}, {_wish} | x = {_spot[1]:.2f} m, y = {_spot[2]:.2f} m |")
    _lines += [f"| {u[:40].replace('|', '/')} | | dropped: this name is not on the list |" for u in _unknown]
    if not _lines:
        _lines = ["| no step | | the robot does not move |"]
    (_mx, _my), (_dx, _dy) = plates()[_plate]["middle"], plates()[_plate]["half"]
    _lx, _ly = plates()[_plate]["left"]

    def _seen(p):
        # The view of the robot in front of the plate: cm to the right and cm ahead, from the middle.
        a, b = 100 * (p[1] - _mx), 100 * (p[2] - _my)
        return -(a * _lx + b * _ly), a * _ly - b * _lx

    _corner = _seen((None, _mx + _dx, _my + _dy))
    _dots = [{"x": _seen(p)[0], "y": _seen(p)[1], "name": n, "what": "new place" if _new and p == _new else "other things"}
             for n, p in _places.items() if p[0] == _plate]
    _dots += [{"x": _seen(_old)[0], "y": _seen(_old)[1], "name": "", "what": "old place"}] if _old and _old[0] == _plate else []
    for _k, _dot in enumerate(sorted((d for d in _dots if d["name"]), key=lambda d: d["x"])):
        _dot["label"] = _dot["y"] + (7 if _k % 2 else -7)
    form_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginTop: 20, marginRight: 20,
            x: { label: "to the right of the middle, cm", domain: [-85, 85] }, y: { label: "ahead, cm", domain: [-36, 36] },
            color: { legend: true, domain: ["other things", "old place", "new place"], range: ["#147a68", "#b9c4cf", "#246bce"] },
            marks: [
                Plot.rect([{}], { x1: -w, x2: w, y1: -h, y2: h, fill: "#f0ebe2", stroke: "#8a8173" }),
                Plot.dot(dots, { x: "x", y: "y", r: 11, fill: "what", fillOpacity: 0.85 }),
                Plot.text(dots.filter(d => d.name), { x: "x", y: "label", text: "name", fill: "#191919" }),
            ],
        })
        """,
        variables={"dots": _dots, "w": abs(_corner[0]), "h": abs(_corner[1])},
        width=640,
        height=330,
    )
    _table = "\n".join(f"            {line}" for line in _lines)
    mo.vstack(
        [
            order,
            form,
            mo.md(rf"""
            | Thing | What the code reads | What the code makes of it |
            |:---|:---|:---|
{_table}

            The robot says: "{_say}" The picture shows the {_plate} as the robot sees it.
            """),
            form_plot,
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _cup = free_place("blue paper cup", "counter", "next to drinking glass", first_places())
    mo.md(rf"""
    **Analogy.** In a restaurant you tell the waiter what you want. The waiter writes a slip, and the kitchen cooks only what is on the menu.
    The waiter understands people. The kitchen knows what is possible.

    **Do.** Predict first, then check:

    1. Go through all seven cases. In which ones does the robot not move?
    2. Take the first case and write "toaster" instead of "drinking glass". Is this refused?
    3. Write a place in metres into `put`, for example "1.05, -4.80". What happens?

    **Observe.** The first order becomes the point x = {_cup[1]:.2f} m, y = {_cup[2]:.2f} m. No language model wrote these numbers.
    In four cases the robot does not move. There is no bread, a thing is invented, a thing is there already, or the form is missing.

    Two things slip through. An unknown word in `put` is no error for the code. It loses the detail and takes the cup to the other table top.
    And the last case is a wrong thing in a right form. Every check passes, and the robot fetches the mug.
    The sentence in `say` helps here. If the robot says it before it moves, the person can notice the mistake.

    One check is missing on this page: it does not ask if an arm reaches the point.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    More can go wrong after the form. Each case can end in a sentence for the person:

    | What the code finds out | What the robot can say |
    |:---|:---|
    | no picture shows the thing | "I cannot find the ..." |
    | the best free point is more than 30 cm from the wish | "There is no room for the ..." |
    | no path fits between the furniture | "The furniture leaves no way." |

    The robot [SayCan](https://arxiv.org/abs/2204.01691) (Ahn et al., 2022) works in a similar way.
    A language model proposes the next step, and learned value functions say if it can work now.
    With them, 84 % of its plans for 101 orders were good. Without them it was 67 %.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_form = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(1)])
    mo.vstack([mo.md("Check section 1 before you go on. Answer, then open the line below."), *check_form])
    return (check_form,)


@app.cell(hide_code=True)
def _(check_form, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(1, check_form.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(rf"""
    ## 2. From a pixel to a place

    "Next to the glass" needs the place of the glass in metres. The robot has only a picture from the camera in its hand.
    A network draws a box around the glass. See [A phrase becomes a box](23_florence2_grounding.py).
    The middle of the box is a pixel, and a pixel is a line of sight (T2). Where on this line is the glass?

    The robot knows how high the counter is. So it follows the line down to a known height.
    The line drops with the angle $\alpha$ below the horizon, and the camera is $h$ above that height.
    The height is the opposite side of the angle, and the way ahead is the adjacent side (T3): $x = h / \tan\alpha$.

    Now the height is wrong by $e$. Then the line ends too early or too late, by $\Delta x = e / \tan\alpha$.
    This happens if the program forgets that the middle of a can lies above the counter.
    Take a can of 11.5 cm. Its middle is 5.75 cm up.
    Predict before you drag: the camera looks 40 degrees down. How far off is the place with $e = 5.75$ cm?
    """)
    return


@app.cell(hide_code=True)
def _(MODEL, STATE, TangleLatex, UNCERTAINTY, mo):
    sight = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"\begin{aligned}"
                r"x &= \frac{h}{\tan\alpha},\qquad \Delta x = \frac{e}{\tan\alpha} \\[10pt]"
                r"h &= \note{hh}{\tangle{h}}\ \text{cm},\qquad \alpha = \note{aa}{\tangle{a}}^{\circ},\qquad e = \note{ee}{\tangle{e}}\ \text{cm}"
                r"\end{aligned}"
            ),
            parameters={
                "h": {"value": 24, "min_value": 10, "max_value": 60, "step": 1, "digits": 0, "color": STATE},
                "a": {"value": 40, "min_value": 20, "max_value": 80, "step": 1, "digits": 0, "color": MODEL},
                "e": {"value": 5.75, "min_value": -6.0, "max_value": 12.0, "step": 0.25, "digits": 2, "color": UNCERTAINTY},
            },
            notes={"hh": "camera above the point", "aa": "view angle", "ee": "height error"},
            theme="light",
        )
    )
    return (sight,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, sight):
    _h, _a, _e = sight.values["h"], sight.values["a"], sight.values["e"]
    _x, _dx = sight_distance(_h, _a), sight_distance(_e, _a)
    _far = max(60.0, 1.12 * max(_x, _x + _dx))
    sight_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 50, marginBottom: 40, marginTop: 20, marginRight: 20,
            x: { label: "way ahead of the camera, cm", domain: [-3, far] }, y: { label: "height, cm", domain: [-14, 64], grid: true },
            color: { legend: true, domain: ["true place", "computed place"], range: ["#147a68", "#b45b1b"] },
            marks: [
                Plot.ruleY([0], { stroke: "#147a68", strokeWidth: 2 }),
                Plot.ruleY([-e], { stroke: "#b45b1b", strokeWidth: 2, strokeDasharray: "6,4" }),
                Plot.line(ray, { x: "x", y: "y", stroke: "#6f5cbd", strokeWidth: 2 }),
                Plot.dot([{ x: 0, y: h }], { x: "x", y: "y", r: 8, fill: "#191919" }),
                Plot.text([{ x: 0, y: h }], { x: "x", y: "y", text: () => "camera", dx: 14, dy: -6, textAnchor: "start", fill: "#191919" }),
                Plot.dot(places, { x: "x", y: "y", r: 7, fill: "what" }),
            ],
        })
        """,
        variables={"ray": [{"x": 0, "y": _h}, {"x": max(_x, _x + _dx), "y": min(0.0, -_e)}], "h": _h, "e": _e, "far": _far,
                   "places": [{"x": _x, "y": 0, "what": "true place"}, {"x": _x + _dx, "y": -_e, "what": "computed place"}]},
        width=640,
        height=300,
    )
    _others = " | ".join(f"{sight_distance(_e, g):.1f} cm" for g in (20, 40, 60, 80))
    mo.vstack(
        [
            sight,
            sight_plot,
            mo.md(rf"""
            Green: the height at which the thing really is. Dashed orange: the height that the program uses.
            The true place is {_x:.1f} cm ahead. The program is off by **{_dx:.1f} cm**.

            | View angle | 20° | 40° | 60° | 80° |
            |:---|:---:|:---:|:---:|:---:|
            | Error for your $e$ | {_others} |
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(rf"""
    **Analogy.** The evening sun shines past a post. If the ground lies a little lower, the shadow ends much farther away.
    At noon the same step in the ground hardly matters.

    **Do.** Predict first, then drag to check:

    1. Keep $e = 5.75$ and drag $\alpha$ from 20 to 80 degrees. Where should the camera look from?
    2. Drag $h$. Does a higher camera change the error?
    3. Set $\alpha = 45$. What is special there?

    **Observe.** At 40 degrees the way ahead is $24 / \tan 40° = {sight_distance(24, 40):.1f}$ cm, and the error is $5.75 / \tan 40° = {sight_distance(5.75, 40):.1f}$ cm.
    The hand would reach behind the can. At 80 degrees the error is only {sight_distance(5.75, 80):.1f} cm.
    The height of the camera does not appear in the error at all. At 45 degrees both errors are equal.

    So a program should follow the line to half the height of the thing, not to the table top. For that it must know how high the thing is.

    The toy knows exactly where its camera is. A real robot must measure that, and this adds an error of its own.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_sight = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(2)])
    mo.vstack([mo.md("Check section 2 before you go on. Answer, then open the line below."), *check_sight])
    return (check_sight,)


@app.cell(hide_code=True)
def _(check_sight, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(2, check_sight.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    _q = toy_numbers()
    mo.md(rf"""
    ## 3. From a place to a path

    The robot knows where to go. On the shortest way it would hit the counter. Its map tells for each cell how far the next furniture is.

    A path is a line, but the robot has a width. Take {200 * _q["half"]:.0f} cm. There is a trick: make the robot a point, and the furniture larger.
    Grow all furniture by half the width $b$, plus a margin of {100 * _q["margin"]:.0f} cm. Where the point fits, the robot fits.

    Then each cell gets a price $p$ for one metre. With $r$, the room between furniture and the side of the robot, this page uses

    $$p = 1 + 30\,e^{{-r / 10\,\text{{cm}}}}.$$

    In the open the price is 1. In the middle of a gap of 95 cm, this width leaves $r = 18.5$ cm. There one metre costs 5.7.
    A search then finds the path with the lowest sum (T4). [Dijkstra, A* and weighted A*](../robotics/13_path_planning.py) shows how it works.

    Below is a toy room with an island. The short way has a gap of 95 cm, the long way one of 125 cm.
    Predict before you drag. Which way does the robot take at first? At which width does the short way close?
    """)
    return


@app.cell(hide_code=True)
def _(STATE, TangleLatex, WEIGHT, mo):
    robot = mo.ui.anywidget(
        TangleLatex(
            latex=(
                r"p = 1 + \note{ff}{\tangle{f}}\; e^{-r / 10\,\text{cm}},\qquad b = \note{bb}{\tangle{b}}\ \text{cm}"
            ),
            parameters={
                "f": {"value": 30, "min_value": 0, "max_value": 60, "step": 2, "digits": 0, "color": WEIGHT},
                "b": {"value": 58, "min_value": 40, "max_value": 124, "step": 2, "digits": 0, "color": STATE},
            },
            notes={"ff": "price at the furniture", "bb": "width of the robot"},
            theme="light",
        )
    )
    return (robot,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, robot):
    _f, _b = robot.values["f"], robot.values["b"]
    _way, _short = drive(_b / 100, _f), drive(_b / 100, 0)
    _blocked, _c = ~np.isfinite(price_map(_b / 100, 0)), room()["cell"]
    _strips = []
    for _v, _line in enumerate(_blocked):
        _edges = np.flatnonzero(np.diff(np.r_[0, _line.astype(int), 0]))
        _strips += [{"x1": a * _c, "x2": z * _c, "y1": _v * _c, "y2": (_v + 1) * _c} for a, z in zip(_edges[::2].tolist(), _edges[1::2].tolist())]
    _lines, _rings = [], []
    if _way:
        _lines = [{"x": float(x), "y": float(y), "what": w} for w, d in (("shortest path that fits", _short), ("cheapest path", _way)) for x, y in d["points"]]
        _turn = np.linspace(0, 2 * np.pi, 33)
        for _k in np.linspace(0, len(_way["points"]) - 1, 7).astype(int):
            _x, _y = _way["points"][_k]
            _rings += [{"x": float(_x + _b / 200 * np.cos(t)), "y": float(_y + _b / 200 * np.sin(t)), "k": int(_k)} for t in _turn]
    _x0, _y0, _x1, _y1 = room()["island"]
    room_plot = ObservablePlot(
        """
        Plot.plot({
            width, height, marginLeft: 45, marginBottom: 40, marginTop: 28, marginRight: 25,
            x: { label: "metres", domain: [0, 4.5] }, y: { label: "metres", domain: [0, 3], ticks: 6 },
            color: { legend: true, domain: ["cheapest path", "shortest path that fits"], range: ["#246bce", "#b45b1b"] },
            marks: [
                Plot.rect(strips, { x1: "x1", x2: "x2", y1: "y1", y2: "y2", fill: "#f3ddcb", stroke: "#f3ddcb", strokeWidth: 0.7 }),
                Plot.rect([island], { x1: "x0", x2: "x1", y1: "y0", y2: "y1", fill: "#8a8173" }),
                Plot.text([island], { x: d => (d.x0 + d.x1) / 2, y: d => (d.y0 + d.y1) / 2, text: () => "island", fill: "white", fontSize: 14 }),
                Plot.line(rings, { x: "x", y: "y", z: "k", stroke: "#246bce", strokeOpacity: 0.45, strokeWidth: 1 }),
                Plot.line(lines.filter(d => d.what != "cheapest path"), { x: "x", y: "y", stroke: "what", strokeWidth: 2, strokeDasharray: "6,4" }),
                Plot.line(lines.filter(d => d.what == "cheapest path"), { x: "x", y: "y", stroke: "what", strokeWidth: 3 }),
                Plot.dot(ends, { x: "x", y: "y", r: 6, fill: "#147a68" }),
                Plot.text(ends, { x: "x", y: "y", text: "name", dy: 17, fill: "#191919" }),
                Plot.frame({ stroke: "#8a8173", strokeWidth: 3 }),
            ],
        })
        """,
        variables={"strips": _strips, "island": {"x0": _x0, "y0": _y0, "x1": _x1, "y1": _y1}, "lines": _lines, "rings": _rings,
                   "ends": [{"x": room()[k][0], "y": room()[k][1], "name": k} for k in ("start", "goal")]},
        width=640,
        height=448,
    )
    _fit = "open" if _b + 6 < 95 else "closed"
    if _way:
        _text = f"The robot takes the **{_way['way']}**: {_way['metres']:.1f} m, price {_way['price']:.1f}. Its sides stay at least {_way['side_cm']:.0f} cm away from the furniture."
    else:
        _text = "The furniture leaves **no way** for this robot. The search ends without a path, and the robot must say so."
    mo.vstack(
        [
            robot,
            room_plot,
            mo.md(rf"""
            The middle of the robot must not enter the light orange area. The circles show how much room the robot needs.
            It needs {_b:.0f} + 3 + 3 = {_b + 6:.0f} cm, so the short way of 95 cm is {_fit}. {_text}
            """),
        ],
        gap=0.6,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    _zero, _ten, _thirty = (drive(0.58, f) for f in (0, 10, 30))
    mo.md(rf"""
    **Analogy.** You walk through a room full of vases. You could squeeze past them, but you pay for what you break.
    The narrower the gap, the more you prefer the way around.

    **Do.** Predict first, then drag to check:

    1. Drag the price to 0. How close does the robot pass?
    2. Set the price to 10. What does the robot do differently in the gap?
    3. Set the price to 0 again and make the robot wider. When does the short way close, and when the long one?

    **Observe.** At price 0 the path is {_zero["metres"]:.1f} m long, and the sides pass the furniture with {_zero["side_cm"]:.0f} cm of room.
    At price 10 the robot keeps to the middle of the gap, with {_ten["side_cm"]:.0f} cm on each side.
    With the price 30 it drives {_thirty["metres"]:.1f} m. Now the gap costs more than the way around.
    The short way closes at a width of 90 cm and the long one at 120 cm. Then the search finds nothing.

    The margin and the price do different jobs. The margin forbids a collision. The price asks for more room where there is some.
    The right price is a choice: how many metres is a calm distance worth?

    The circles in the picture fit a round robot. A square one has corners, and they are farther from its middle than its sides.
    With sides of 58 cm a corner is {100 * math.sqrt(2) * toy_numbers()["half"]:.0f} cm away. So a square robot needs more room to turn.
    To write the search yourself, take [sheet 11 of the mobile robotics lessons](../../mobile_robotics/sheet11_planning/README.md). It also grows the obstacles of a map.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    check_path = mo.ui.array([mo.ui.radio(options=o, label=q) for q, o in quiz_group(3)])
    mo.vstack([mo.md("Check section 3 before you go on. Answer, then open the line below."), *check_path])
    return (check_path,)


@app.cell(hide_code=True)
def _(check_path, mo):
    mo.accordion({_t: mo.md(_b) for _t, _b in quiz_feedback(3, check_path.value)})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion(
        {
            "Derivation: the error of the place": mo.md(r"""
            The camera is $h$ above the true height. The line of sight drops $\tan\alpha$ cm for each cm ahead (T3).
            It has dropped by $h$ after $x = h/\tan\alpha$. The program uses a height that lies $e$ lower. So it stops after

            $$x' = \frac{h + e}{\tan\alpha} = x + \frac{e}{\tan\alpha}.$$

            The first part cancels in the difference. So the error does not depend on $h$.
            With $e = 5.75$ cm and $\alpha = 40°$ it is $5.75 / 0.839 = 6.9$ cm.
            `test_sight_distance_against_a_ray` walks along the line of sight and gets the same places.
            """),
            "Derivation: when a gap closes": mo.md(r"""
            A robot of width $b$ stands with its middle at the distance $d$ from the furniture. Its side has the room $r = d - b/2$.
            The rule asks for $r > 3$ cm. In a gap of width $g$, the best place is the middle, with $d = g/2$. So the gap is open for

            $$\frac{g}{2} - \frac{b}{2} > 3\ \text{cm},\qquad b < g - 6\ \text{cm}.$$

            For $g = 95$ cm this is $b < 89$ cm. The numbers go in steps of 2 cm, so 88 fits and 90 does not.
            `test_when_the_gaps_close` checks both gaps with the search.
            """),
        }
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md(r"""
            ## 4. Teach back

            **Teach back.** A colleague wants to connect a language model to the motors: "It understands everything, so it can also drive."
            Name two reasons against it. What should the model do instead, and what stays with plain code?
            Answer aloud before you open the answer.
            """),
            mo.accordion({"Answer": mo.md(r"""
            If one answer takes a second, the arm misses ten commands. And the model gets no metres to work with.
            A filled form is also easier to check than a stream of motions.
            So the model should turn the sentence into a thing and a place in words.
            Plain code checks the names, finds a free point, follows the line of sight and searches the path.
            The person still has to listen to the answer, because a wrong order in a right form passes every check.
            """)}),
            mo.md(r"""
            **Gap check.** If the checks were unclear, reread section 1. If the margin and the price blur, reread section 3.
            How a map of free cells comes out of noisy distances is the topic of [Occupancy grid mapping](../robotics/09_occupancy_grid.py).
            How the arm finds the joint angles for a point is in [Hand to a point](52_hand_to_point_ik.py).
            """),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack(
        [
            mo.md("## 5. Recall\n\nAnswer each question from memory, then open it. The recall deck repeats these questions on later days."),
            mo.accordion({q: mo.md(a) for q, a in recall_cards()}),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
