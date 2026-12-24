# SPDX-License-Identifier: Apache-2.0
"""Reads the 241 released REAL-Bench episodes and draws training tasks with the same structure."""
from __future__ import annotations

import dataclasses
import os
import pathlib
import random
from collections import Counter

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
UPSTREAM = pathlib.Path(os.environ.get("REAL_ROOT", ROOT / "third_party" / "REAL"))
FAMILIES = ("FDP", "FODP", "FDO", "SUL")


@dataclasses.dataclass(frozen=True)
class Item:
    name: str       # unique in the scene, for example "<id>_on_bed_1_at_verify_task_100"
    oid: str        # asset id; two items can share it
    category: str
    caption: str
    place: str      # receptacle at the start


@dataclasses.dataclass(frozen=True)
class Task:
    tid: str
    family: str
    instruction: str
    receptacles: tuple[tuple[str, str, bool], ...]   # name, room, has a door (closed at the start)
    items: tuple[Item, ...]
    src: str
    dest: str
    target: str     # name of the item to move
    purpose: str = ""   # SUL: the vague word of the instruction, for example "fruit"

    @property
    def vague(self) -> bool:
        return bool(self.purpose)

    @property
    def target_item(self) -> Item:
        return next(i for i in self.items if i.name == self.target)

    def initial_graph(self) -> dict:
        """The world graph: receptacle -> content (and door). Same layout as upstream."""
        graph = {}
        for name, _, door in self.receptacles:
            graph[name] = {"content": [i.name for i in self.items if i.place == name]}
            if door:
                graph[name]["door"] = False
        return graph

    def goal_graph(self) -> dict:
        """The goal as the upstream server builds it: only the target moves (mcp_server_demo.py)."""
        graph = self.initial_graph()
        graph[self.src]["content"].remove(self.target)
        graph[self.dest]["content"].append(self.target)
        return graph


def kind(receptacle: str) -> str:
    """'bed_2' -> 'bed'. The agent knows this from the list of receptacles."""
    return receptacle.rsplit("_", 1)[0]


def load_raw(root: pathlib.Path = UPSTREAM) -> list[tuple[str, dict]]:
    """(family, YAML document) for each released episode."""
    files = sorted((root / "benchmark" / "tasks").glob("*/*.yaml"))
    if not files:
        raise FileNotFoundError(f"no tasks below {root}; run: git submodule update --init third_party/REAL")
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    return [(f.parent.name, yaml.load(f.read_text(encoding="utf-8"), Loader=loader)) for f in files]


def parse(family: str, doc: dict) -> Task:
    ep = doc["episodes"][0]
    items = tuple(Item(name, p["original_id"], doc["objects"][name]["category"],
                       doc["objects"][name].get("detailed_caption") or "", p["furniture"])
                  for name, p in ep["placements"].items())
    target = next(i.name for i in items if i.oid == ep["target_object_id"] and i.place == ep["src"])
    rooms = tuple((r, v["room"], "door" in v) for r, v in ep["initial_world_graph"].items())
    return Task(ep["benchmark_task_id"], family, ep["benchmark_instruction"], rooms, items,
                ep["src"], ep["dest"], target, ep.get("purpose", "") if family == "SUL" else "")


def load_tasks(root: pathlib.Path = UPSTREAM) -> list[Task]:
    return [parse(f, d) for f, d in load_raw(root)]


def survey(tasks: list[Task]) -> dict:
    """Counts for each family: what makes it hard."""
    out = {}
    for fam in FAMILIES:
        group = [t for t in tasks if t.family == fam]
        at_src = [[i for i in t.items if i.place == t.src] for t in group]
        out[fam] = {
            "tasks": len(group),
            "receptacles": sum(len(t.receptacles) for t in group) / len(group),
            "objects": sum(len(t.items) for t in group) / len(group),
            "objects at the source": sum(map(len, at_src)) / len(group),
            "same-category rival at the source": sum(
                Counter(i.category for i in c)[t.target_item.category] > 1 for t, c in zip(group, at_src)),
            "vague instruction": sum(t.vague for t in group),
            "door on source or destination": sum(
                any(d for n, _, d in t.receptacles if n in (t.src, t.dest)) for t in group),
        }
    return out


# Training tasks. The layout is the one of the released scene; the objects are abstract tokens.
LAYOUT = (("table_1", "dining room"), ("couch_2", "living room"), ("table_2", "living room"),
          ("desk_1", "study room"), ("cabinet_6", "study room"), ("cabinet_7", "washing room"),
          ("bed_1", "bedroom/0"), ("cabinet_8", "bedroom/0"), ("desk_2", "bedroom/0"),
          ("cabinet_9", "bedroom/1"), ("bed_2", "bedroom/1"), ("cabinet_10", "bedroom/1"),
          ("sink_0", "kitchen"), ("sink_1", "washing room"))
DOORS = (("electriccooker_0", "kitchen"), ("washingmachine_1", "washing room"))


def draw_task(rng: random.Random, family: str | None = None) -> Task:
    """A new task of one family. No benchmark episode is used."""
    family = family or rng.choice(FAMILIES)
    names = [n for n, _ in LAYOUT]
    rooms = [(n, r, False) for n, r in LAYOUT]
    src, dest = rng.sample(names, 2)
    if family == "FDO":
        rooms += [(n, r, True) for n, r in DOORS]
        door = rng.choice(DOORS)[0]
        src, dest = (src, door) if rng.random() < 0.8 else (door, dest)
    uid = f"{rng.getrandbits(40):010x}"
    items = [Item(f"t_{uid}", f"t_{uid}", "thing", "", src)]
    rivals = [n for n in names if kind(n) == kind(src) and n != src]
    if family in ("FDP", "FDO") and rivals:       # the same object on a similar receptacle
        items += [Item(f"t_{uid}_{r}", f"t_{uid}", "thing", "", r) for r in rivals]
    elif family == "FODP":                        # other objects of the same category, same place
        items += [Item(f"d{k}_{uid}", f"d{k}_{uid}", "thing", "", src) for k in range(2)]
        items += [Item(f"d2_{uid}", f"d2_{uid}", "thing", "", r) for r in rivals[:1]]
    elif family == "SUL":                         # other categories that fit the same vague word
        items += [Item(f"d{k}_{uid}", f"d{k}_{uid}", f"thing{k}", "", src) for k in range(2)]
    rng.shuffle(items)
    return Task(f"train/{uid}", family, "", tuple(rooms), tuple(items), src, dest, f"t_{uid}",
                "vague word" if family == "SUL" else "")
