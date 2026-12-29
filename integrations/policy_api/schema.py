# SPDX-License-Identifier: Apache-2.0
"""The answer of the policy model: JSON schema, prompt, parser, box helpers and the work-cycle planner.

An answer for one clip (two frames, CLIP_GAP_S apart) is one JSON object:

    {"phase": "scoop", "pile": [x1, y1, x2, y2], "dump": [...] or null, "bucket": [...], "machine": [...]}

Boxes are integers in 0..1000, relative to the width and height of the newer frame (0, 0 = top left).
vLLM guarantees the shape with guided decoding (the schema below); `parse` checks it again on the client side.
The planner turns an answer into the next target: an image point and, with geometry.py, a ground point.
"""

from __future__ import annotations

import json

from integrations.policy_api import pins

DESCRIPTIONS = {
    "wheel_loader": {
        "machine": "a wheel loader that loads an articulated dump truck from a material pile",
        "dump": "the dump truck",
        "phases": {
            "approach_pile": "drives forward to the pile with an empty bucket held low",
            "scoop": "the bucket is in the pile: it digs in, curls and lifts the material",
            "reverse": "backs away from the pile with a full bucket",
            "approach_truck": "drives to the truck with a full bucket and raises the boom",
            "dump": "the bucket is over the truck bed and tips the material into it",
            "return": "backs away from the truck with an empty bucket and turns back toward the pile",
        },
    },
    "excavator": {
        "machine": "a mini excavator that moves soil from a source pile to a second pile",
        "dump": "the second pile, where the excavator drops the soil",
        "tool": "the bucket of the machine",
        "phases": {
            "dig": "the bucket is in the source pile and fills",
            "swing_loaded": "the upper body turns from the source pile to the second pile with a full bucket",
            "dump": "the bucket is over the second pile and opens",
            "swing_back": "the upper body turns back to the source pile with an empty bucket",
        },
    },
    "bulldozer": {
        "machine": "a tracked bulldozer that pushes dumped soil piles to fill a lowland area alongside dump trucks",
        "dump": "the dump truck or lowland fill edge",
        "tool": "the front blade of the bulldozer",
        "phases": {
            "approach_pile": "moves forward to align the blade behind a soil pile",
            "push": "pushes a full load of soil forward with the blade lowered",
            "spread": "levels or tips soil over the lowland fill edge at the end of the push",
            "reverse": "backs away from the fill edge to line up for the next soil pile",
        },
    },
}

# The planner: after each phase, the object that the machine goes to next.
NEXT_OBJECT = {
    "wheel_loader": {"approach_pile": "pile", "scoop": "dump", "reverse": "dump", "approach_truck": "dump",
                     "dump": "pile", "return": "pile"},
    "excavator": {"dig": "dump", "swing_loaded": "dump", "dump": "pile", "swing_back": "pile"},
    "bulldozer": {"approach_pile": "pile", "push": "dump", "spread": "dump", "reverse": "pile"},
}


def json_schema(machine: str) -> dict:
    box = {"anyOf": [{"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": pins.COORD_MAX},
                      "minItems": 4, "maxItems": 4}, {"type": "null"}]}
    props = {"phase": {"type": "string", "enum": list(pins.PHASES[machine])}}
    props.update({k: box for k in pins.OBJECTS})
    return {"type": "object", "properties": props, "required": ["phase", *pins.OBJECTS],
            "additionalProperties": False}


def system_prompt(machine: str) -> str:
    d = DESCRIPTIONS[machine]
    phases = "\n".join(f"- {k}: {v}" for k, v in d["phases"].items())
    return (
        f"You watch {d['machine']} on a work site from a camera.\n"
        "You get two frames of one camera: frame 1 is one second older than frame 2.\n"
        "Answer for frame 2. Use frame 1 only to see the motion.\n"
        f"Work-cycle phases:\n{phases}\n"
        "Objects: pile = the material pile that the machine takes from; "
        f"dump = {d['dump']}; bucket = {d.get('tool', 'the bucket of the machine')}; machine = the whole machine.\n"
        "Give each box as [x1, y1, x2, y2] in integers from 0 to 1000, relative to the width and the height "
        "of frame 2, with (0, 0) at the top left. Give null for an object that frame 2 does not show.\n"
        "Answer with one JSON object with the keys phase, pile, dump, bucket, machine."
    )


USER_TEXT = "Frame 1, then frame 2. What is the phase, and where are the objects in frame 2?"


def messages(machine: str, n_images: int = 2) -> list[dict]:
    """Chat messages with image placeholders, for processor.apply_chat_template."""
    content = [{"type": "image"} for _ in range(n_images)] + [{"type": "text", "text": USER_TEXT}]
    return [{"role": "system", "content": [{"type": "text", "text": system_prompt(machine)}]},
            {"role": "user", "content": content}]


class ParseError(ValueError):
    pass


def parse(text: str, machine: str) -> dict:
    """Check an answer against the schema. Returns the dict; raises ParseError with the reason."""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise ParseError(f"no JSON: {e}") from e
    if not isinstance(obj, dict):
        raise ParseError("not an object")
    keys = {"phase", *pins.OBJECTS}
    if set(obj) != keys:
        raise ParseError(f"keys {sorted(obj)} differ from {sorted(keys)}")
    if obj["phase"] not in pins.PHASES[machine]:
        raise ParseError(f"phase {obj['phase']!r} is not a phase of {machine}")
    for k in pins.OBJECTS:
        b = obj[k]
        if b is None:
            continue
        if not (isinstance(b, list) and len(b) == 4 and all(isinstance(v, int) and not isinstance(v, bool)
                                                            for v in b)):
            raise ParseError(f"{k}: not four integers")
        if not all(0 <= v <= pins.COORD_MAX for v in b):
            raise ParseError(f"{k}: value outside 0..{pins.COORD_MAX}")
    return obj


def normalize_box(b):
    """Sort the corners, so that x1 <= x2 and y1 <= y2. A model can give them in the wrong order."""
    if b is None:
        return None
    x1, y1, x2, y2 = b
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def to_pixels(b, width: int, height: int):
    if b is None:
        return None
    s = pins.COORD_MAX
    return [b[0] * width / s, b[1] * height / s, b[2] * width / s, b[3] * height / s]


def from_pixels(b, width: int, height: int):
    if b is None:
        return None
    s = pins.COORD_MAX
    return [round(b[0] * s / width), round(b[1] * s / height), round(b[2] * s / width), round(b[3] * s / height)]


def iou(a, b) -> float:
    """Intersection over union of two boxes [x1, y1, x2, y2]. 0 for an empty union."""
    a, b = normalize_box(a), normalize_box(b)
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def plan(answer: dict, machine: str) -> dict:
    """The next target of an answer: the object, and the bottom center of its box (0..1000 units).

    The bottom center of a box is where the object meets the ground in an upright view, so geometry.py can
    map it to the ground plane. The point is None when the answer has no box for that object.
    """
    obj = NEXT_OBJECT[machine][answer["phase"]]
    b = normalize_box(answer.get(obj))
    point = None if b is None else [(b[0] + b[2]) / 2.0, float(b[3])]
    return {"object": obj, "point": point}
