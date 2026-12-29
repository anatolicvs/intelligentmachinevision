# SPDX-License-Identifier: Apache-2.0
"""Answer schema, parser, box helpers and planner."""

import itertools
import json

import pytest

from integrations.policy_api import pins, schema

GOOD = {"phase": "scoop", "pile": [100, 500, 400, 900], "dump": None, "bucket": [300, 600, 380, 700],
        "machine": [250, 400, 600, 900]}


def test_parse_accepts_good_answer():
    assert schema.parse(json.dumps(GOOD), "wheel_loader") == GOOD


@pytest.mark.parametrize("change,reason", [
    ({"phase": "dig"}, "phase"),                      # an excavator phase for a loader
    ({"pile": [1, 2, 3]}, "four integers"),
    ({"pile": [1, 2, 3, 1001]}, "outside"),
    ({"pile": [1, 2, 3, True]}, "four integers"),
    ({"pile": [1.5, 2, 3, 4]}, "four integers"),
    ({"extra": 1}, "keys"),
])
def test_parse_rejects(change, reason):
    bad = {**GOOD, **change}
    with pytest.raises(schema.ParseError, match=reason):
        schema.parse(json.dumps(bad), "wheel_loader")


def test_parse_rejects_missing_key_and_non_json():
    bad = dict(GOOD)
    del bad["bucket"]
    with pytest.raises(schema.ParseError, match="keys"):
        schema.parse(json.dumps(bad), "wheel_loader")
    with pytest.raises(schema.ParseError, match="no JSON"):
        schema.parse("{phase: scoop", "wheel_loader")


def test_json_schema_agrees_with_parse():
    jsonschema = pytest.importorskip("jsonschema")
    s = schema.json_schema("wheel_loader")
    jsonschema.validate(GOOD, s)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**GOOD, "pile": [1, 2, 3, 2000]}, s)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**GOOD, "phase": "dig"}, s)
    assert set(s["required"]) == {"phase", *pins.OBJECTS}


def raster_iou(a, b):
    """Brute force: count unit cells of an integer grid."""
    a, b = schema.normalize_box(a), schema.normalize_box(b)
    ca = {(x, y) for x in range(a[0], a[2]) for y in range(a[1], a[3])}
    cb = {(x, y) for x in range(b[0], b[2]) for y in range(b[1], b[3])}
    return len(ca & cb) / len(ca | cb) if ca | cb else 0.0


@pytest.mark.parametrize("a,b", list(itertools.product(
    [[0, 0, 10, 10], [5, 5, 15, 12], [10, 0, 0, 10], [20, 20, 30, 30]],
    [[0, 0, 10, 10], [2, 3, 8, 30], [9, 9, 11, 11]])))
def test_iou_matches_raster_count(a, b):
    assert schema.iou(a, b) == pytest.approx(raster_iou(a, b))


def test_pixel_round_trip():
    b = [128, 72, 640, 360]
    rel = schema.from_pixels(b, 1280, 720)
    assert rel == [100, 100, 500, 500]
    assert schema.to_pixels(rel, 1280, 720) == pytest.approx(b)


def test_plan_follows_cycle_and_uses_bottom_center():
    t = schema.plan(GOOD, "wheel_loader")            # after scoop the loader goes to the truck
    assert t == {"object": "dump", "point": None}     # the answer has no truck box
    t = schema.plan({**GOOD, "phase": "return"}, "wheel_loader")
    assert t == {"object": "pile", "point": [250.0, 900.0]}
    for m, phases in pins.PHASES.items():
        assert set(schema.NEXT_OBJECT[m]) == set(phases)


def test_prompt_lists_every_phase():
    for m, phases in pins.PHASES.items():
        text = schema.system_prompt(m)
        assert all(f"- {p}:" in text for p in phases)
        assert len([c for c in schema.messages(m, 2)[1]["content"] if c["type"] == "image"]) == 2


def test_bulldozer_schema_and_planner():
    ans = {"phase": "push", "pile": [100, 500, 400, 800], "dump": [600, 200, 900, 400],
           "bucket": [350, 550, 500, 750], "machine": [250, 350, 620, 780]}
    assert schema.parse(json.dumps(ans), "bulldozer") == ans
    assert schema.plan(ans, "bulldozer") == {"object": "dump", "point": [750.0, 400.0]}
    assert schema.plan({**ans, "phase": "reverse"}, "bulldozer") == {"object": "pile", "point": [250.0, 800.0]}
    assert "front blade of the bulldozer" in schema.system_prompt("bulldozer")
