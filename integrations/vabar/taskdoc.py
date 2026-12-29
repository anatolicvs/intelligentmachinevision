"""Read a VABAR task document and name its parts.

A task document is a text in Lisp form (an extension of BDDL). It states one task
instance: the objects, where they start, and the condition that counts as success.
This module reads such a text with no dependency, so the lesson can open the frozen
documents of the benchmark on any computer.

Source of the format: the documents below third_party/VABAR/benchmark and
third_party/VABAR/tasks, for example
benchmark/tool_hanging/easy/tasks/toolhanging-easy-hangwrench-001.task.
"""

from dataclasses import dataclass, field
from pathlib import Path


def tokenize(text):
    """Splits the text into "(", ")", words and quoted strings. A ";" starts a comment."""
    tokens, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c == ";":
            while i < n and text[i] != "\n":
                i += 1
        elif c in "()":
            tokens.append(c)
            i += 1
        elif c == '"':
            j = text.index('"', i + 1)
            tokens.append(text[i : j + 1])
            i = j + 1
        elif c.isspace():
            i += 1
        else:
            j = i
            while j < n and not text[j].isspace() and text[j] not in '();"':
                j += 1
            tokens.append(text[i:j])
            i = j
    return tokens


def parse_all(text):
    """Returns (forms, surplus): each top-level form as nested lists, and the count of ")" with no "(".

    Words stay strings. A strict reader stops at a ")" with no "(". Some frozen
    documents of the benchmark have one: the layout block stands after the end of the
    `define` form. So this reader counts such a ")" and continues.
    """
    stack, current, surplus = [], [], 0
    for token in tokenize(text):
        if token == "(":
            stack.append(current)
            current = []
        elif token == ")":
            if not stack:
                surplus += 1
                continue
            done, current = current, stack.pop()
            current.append(done)
        else:
            current.append(token)
    if stack:
        raise ValueError("a '(' has no ')'")
    return current, surplus


def parse(text):
    """Returns the nested lists of a text that holds exactly one well-formed form."""
    forms, surplus = parse_all(text)
    if surplus:
        raise ValueError("a ')' has no '('")
    if len(forms) != 1:
        raise ValueError(f"expected one form, found {len(forms)}")
    return forms[0]


def typed_list(items):
    """BDDL typed list: "a b - kind c - other" gives {"a": "kind", "b": "kind", "c": "other"}."""
    out, names, i = {}, [], 0
    while i < len(items):
        if items[i] == "-":
            for name in names:
                out[name] = items[i + 1]
            names, i = [], i + 2
        else:
            names.append(items[i])
            i += 1
    for name in names:
        out[name] = "object"
    return out


def _blocks(form):
    """The blocks of a form by their head word: {":goal": [...], ":objects": [...]}."""
    return {item[0]: item[1:] for item in form if isinstance(item, list) and item and isinstance(item[0], str)}


def _number(word):
    try:
        return float(word)
    except (TypeError, ValueError):
        return None


TIME_WRAPPERS = ("hold-for",)  # (hold-for SECONDS CONDITION): the condition must stay true that long


def conjuncts(goal):
    """The sub-goals of a goal: the parts that an "And" joins, through each "hold-for".

    Each sub-goal is one unit that the robot can reach or miss. For a task with
    independent objects, the benchmark counts each sub-goal as one trial.
    """
    if not isinstance(goal, list) or not goal:
        return [goal]
    head = str(goal[0]).lower()
    if head == "and":
        return [leaf for part in goal[1:] for leaf in conjuncts(part)]
    if head in TIME_WRAPPERS:
        return conjuncts(goal[2])
    return [goal]


def hold_seconds(goal):
    """The longest hold time that the goal asks for, in seconds. 0 without a hold clause."""
    if not isinstance(goal, list) or not goal:
        return 0.0
    here = _number(goal[1]) or 0.0 if str(goal[0]).lower() in TIME_WRAPPERS else 0.0
    return max([here] + [hold_seconds(part) for part in goal[1:]])


def to_text(form):
    """Writes a form back as one line of text."""
    return "(" + " ".join(to_text(x) if isinstance(x, list) else x for x in form) + ")" if isinstance(form, list) else form


@dataclass
class TaskDoc:
    """One task instance, as its document states it.

    The fields follow the tuple of the paper, T = (E, R, A, O, p_O, S):
    `staging` holds the frames and the robot (E, R), `objects` and `fixtures` are the
    assets of this instance (from A), `layout` is the drawn configuration (one point
    of O), `episodes` names the seed and the sampler (p_O), and `goal` is S.
    """

    name: str
    domain: str = ""
    language: str = ""
    staging: dict = field(default_factory=dict)
    episodes: dict = field(default_factory=dict)
    objects: dict = field(default_factory=dict)
    fixtures: dict = field(default_factory=dict)
    regions: dict = field(default_factory=dict)
    init: list = field(default_factory=list)
    goal: list = field(default_factory=list)
    reward: str = ""
    routine: str = ""
    graphs: list = field(default_factory=list)
    layout: dict = field(default_factory=dict)
    layout_seed: int | None = None
    surplus_parens: int = 0  # count of ")" with no "(" in the file; 0 for a well-formed document

    @classmethod
    def from_text(cls, text):
        forms, surplus = parse_all(text)
        form = forms[0] if forms else []
        if len(form) < 2 or form[0] != "define" or form[1][0] != "problem":
            raise ValueError("not a task document: it does not start with (define (problem ...))")
        blocks = _blocks(form[2:] + forms[1:])  # a block after the end of `define` counts too
        staging = _blocks(blocks.get(":staging", []))
        episodes = {k.lstrip(":"): v[0] for k, v in _blocks(staging.get(":episodes", [])).items() if v}
        regions = {}
        for region in blocks.get(":regions", []):
            parts = _blocks(region[1:])
            ranges = [[float(x) for x in r] for r in parts.get(":ranges", [[]])[0]]
            regions[region[0]] = {"target": parts.get(":target", [""])[0], "ranges": ranges}
        artifacts = blocks.get(":artifacts", [])
        layout_block = blocks.get(":instance-layout", [])
        layout = {x[1]: [float(v) for v in x[2:]] for x in layout_block if x[0] in (":object-xform", ":static-xform")}
        seed = _blocks(layout_block).get(":seed")
        goal = blocks.get(":goal", [[]])
        return cls(
            name=form[1][1],
            domain=blocks.get(":domain", [""])[0],
            language=" ".join(blocks.get(":language", [])),
            staging={k.lstrip(":"): v for k, v in staging.items()},
            episodes=episodes,
            objects=typed_list(blocks.get(":objects", [])),
            fixtures=typed_list(blocks.get(":fixtures", [])),
            regions=regions,
            init=blocks.get(":init", []),
            goal=goal[0] if goal else [],
            reward=to_text(blocks[":reward"][0]) if blocks.get(":reward") else "",
            routine=next((a[1].strip('"') for a in artifacts if a[0] == ":routine"), ""),
            graphs=[a[1] for a in artifacts if a[0] == ":graph"],
            layout=layout,
            layout_seed=int(seed[0]) if seed else None,
            surplus_parens=surplus,
        )

    @classmethod
    def from_file(cls, path):
        return cls.from_text(Path(path).read_text(encoding="utf-8"))

    @property
    def subgoals(self):
        return conjuncts(self.goal)

    @property
    def groups(self):
        """The parts that the top "And" of the goal joins. For a hanging task: one part for each tool."""
        goal = self.goal
        if isinstance(goal, list) and goal and str(goal[0]).lower() == "and":
            return goal[1:]
        return [goal]

    @property
    def max_steps(self):
        value = self.staging.get("max-steps")
        return int(value[0]) if value else None

    def tuple_view(self):
        """The six parts of the task class, as far as one document shows them."""
        robot = self.staging.get("embodiment") or self.staging.get("profile") or ["not in this document"]
        return {
            "E": to_text(self.staging.get("scene", self.staging.get("export", ["not in this document"]))[0]),
            "R": to_text(robot[0]),
            "A": sorted(set(self.objects.values()) | set(self.fixtures.values())),
            "O": f"{len(self.objects)} objects, {len(self.fixtures)} fixtures, {len(self.layout)} drawn poses",
            "p_O": {"seed": self.episodes.get("seed"), "sampler": self.episodes.get("sampler"), "layout_seed": self.layout_seed},
            "S": to_text(self.goal),
        }
