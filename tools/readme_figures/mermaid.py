# SPDX-License-Identifier: Apache-2.0
"""Read Mermaid blocks of a Markdown file and draft a tile figure for each.

The draft is a starting point, not a result: shorten each name to 1 to 3 words, move the details to
the muted line, pick the kind, the icon and the GPU badge, then check the picture. The parser knows
the flowchart syntax that the documents of this repository use: node shapes, chains, `&`, edge labels,
dotted and thick links, subgraphs. Sequence and state diagrams come back as a list of their arrows.
"""
from __future__ import annotations

import dataclasses
import re

FENCE_OPEN = re.compile(r"^(\s*)(`{3,}|~{3,})\s*mermaid\b")


@dataclasses.dataclass
class Block:
    start: int          # line index of the opening fence (0-based)
    end: int            # line index of the closing fence
    indent: str
    text: str

    @property
    def kind(self) -> str:
        for line in self.text.splitlines():
            s = line.strip()
            if s and not s.startswith("%%"):
                return s.split()[0]
        return "?"


def blocks(markdown: str) -> list[Block]:
    """The Mermaid blocks of a Markdown text, in order."""
    lines = markdown.split("\n")
    out, i = [], 0
    while i < len(lines):
        m = FENCE_OPEN.match(lines[i])
        if m:
            fence = m.group(2)
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith(fence[0] * 3):
                j += 1
            out.append(Block(i, j, m.group(1), "\n".join(lines[i + 1:j])))
            i = j + 1
        else:
            i += 1
    return out


def replace_block(markdown: str, index: int, new_text: str) -> str:
    """The Markdown text with Mermaid block `index` (fences included) replaced by `new_text`."""
    b = blocks(markdown)[index]
    lines = markdown.split("\n")
    return "\n".join(lines[:b.start] + new_text.split("\n") + lines[b.end + 1:])


# -- flowchart parser ---------------------------------------------------------------------------

@dataclasses.dataclass
class Node:
    id: str
    text: str = ""
    shape: str = "rect"     # rect, round, stadium, cylinder, circle, diamond, hexagon, other


@dataclasses.dataclass
class Link:
    src: str
    dst: str
    label: str = ""
    style: str = "solid"    # solid, dotted, thick, invisible
    arrow: bool = True


@dataclasses.dataclass
class Sub:
    id: str
    title: str
    members: list[str]
    parent: str | None


@dataclasses.dataclass
class Graph:
    direction: str = "LR"
    nodes: dict = dataclasses.field(default_factory=dict)
    links: list = dataclasses.field(default_factory=list)
    subs: list = dataclasses.field(default_factory=list)


SHAPES = [  # opener, closer, shape; longest openers first
    ("(((", ")))", "circle"), ("([", "])", "stadium"), ("[(", ")]", "cylinder"), ("[[", "]]", "rect"),
    ("((", "))", "circle"), ("{{", "}}", "hexagon"), ("[/", "/]", "other"), ("[\\", "\\]", "other"),
    ("[/", "\\]", "other"), ("[\\", "/]", "other"), ("{", "}", "diamond"), ("(", ")", "round"),
    ("[", "]", "rect"), (">", "]", "other"),
]
ID_RE = re.compile(r"[A-Za-z0-9_][\w.\-]*")
LINK_RES = [
    (re.compile(r"\s*<?--\s+(?P<t>[^>|]*?)\s+-->\s*"), "solid"),
    (re.compile(r"\s*<?==\s+(?P<t>[^>|]*?)\s+==>\s*"), "thick"),
    (re.compile(r"\s*<?-\.\s*(?P<t>[^>|]*?)\s*\.->\s*"), "dotted"),
    (re.compile(r"\s*<?-\.+->(?:\|(?P<t>[^|]*)\|)?\s*"), "dotted"),
    (re.compile(r"\s*<?-\.+-(?:\|(?P<t>[^|]*)\|)?\s*"), "dotted-noarrow"),
    (re.compile(r"\s*<?={2,}>(?:\|(?P<t>[^|]*)\|)?\s*"), "thick"),
    (re.compile(r"\s*<?-{2,}>(?:\|(?P<t>[^|]*)\|)?\s*"), "solid"),
    (re.compile(r"\s*<?--[ox](?:\|(?P<t>[^|]*)\|)?\s*"), "solid"),
    (re.compile(r"\s*~~~\s*"), "invisible"),
    (re.compile(r"\s*={3,}(?:\|(?P<t>[^|]*)\|)?\s*"), "thick-noarrow"),
    (re.compile(r"\s*-{3,}(?:\|(?P<t>[^|]*)\|)?\s*"), "solid-noarrow"),
]


def clean(text: str) -> str:
    """Mermaid label text as plain text: quotes off, <br> as a newline, markdown and entities simplified."""
    t = text.strip()
    if len(t) >= 2 and t[0] == t[-1] == '"':
        t = t[1:-1]
    if t.startswith("`") and t.endswith("`"):
        t = t[1:-1]
    t = re.sub(r"<br\s*/?>", "\n", t, flags=re.I)
    t = re.sub(r"</?(?:b|i|em|strong|code|sub|sup|small)>", "", t, flags=re.I)
    t = t.replace("#quot;", '"').replace("#35;", "#").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    t = re.sub(r"#(\d+);", lambda m: chr(int(m.group(1))), t)
    t = t.replace("**", "").replace("`", "")
    return "\n".join(part.strip() for part in t.split("\n") if part.strip())


def _scan_shape(s: str, i: int) -> tuple[str, str, int] | None:
    for op, cl, shape in SHAPES:
        if s.startswith(op, i):
            j = i + len(op)
            if j < len(s) and s[j] == '"':
                k = s.find('"', j + 1)
                if k < 0:
                    return None
                end = s.find(cl, k + 1)
            else:
                end = s.find(cl, j)
            if end < 0:
                continue
            return clean(s[j:end]), shape, end + len(cl)
    return None


def _scan_nodes(s: str, i: int, g: Graph) -> tuple[list[str], int]:
    ids = []
    while True:
        while i < len(s) and s[i] in " \t":
            i += 1
        m = ID_RE.match(s, i)
        if not m:
            break
        nid = m.group(0)
        i = m.end()
        # an id may not swallow the start of a link such as "A--x" or "A-.->"
        while nid.endswith(("-", ".")) and len(nid) > 1:
            nid, i = nid[:-1], i - 1
        shape = _scan_shape(s, i)
        node = g.nodes.setdefault(nid, Node(nid, nid))
        if shape:
            node.text, node.shape, i = shape
        if s.startswith(":::", i):
            m2 = re.compile(r":::[\w-]+").match(s, i)
            i = m2.end()
        ids.append(nid)
        j = i
        while j < len(s) and s[j] in " \t":
            j += 1
        if j < len(s) and s[j] == "&":
            i = j + 1
            continue
        break
    return ids, i


def parse_flowchart(text: str) -> Graph:
    g = Graph()
    stack: list[Sub] = []
    for raw in text.splitlines():
        line = raw.split("%%")[0].rstrip().rstrip(";")
        s = line.strip()
        if not s:
            continue
        head = s.split()[0]
        if head in ("flowchart", "graph"):
            parts = s.split()
            g.direction = parts[1] if len(parts) > 1 else "TB"
            continue
        if head in ("classDef", "class", "style", "linkStyle", "click", "direction", "accTitle", "accDescr"):
            continue
        if head == "subgraph":
            rest = s[len("subgraph"):].strip()
            m = re.match(r'([\w.\-]+)\s*\[(.*)\]\s*$', rest)
            if m:
                sid, title = m.group(1), clean(m.group(2))
            elif rest.startswith('"'):
                sid = title = clean(rest)
            else:
                sid, title = (rest.split()[0] if rest else f"sub{len(g.subs)}"), clean(rest)
            sub = Sub(sid, title, [], stack[-1].id if stack else None)
            g.subs.append(sub)
            stack.append(sub)
            continue
        if head == "end" and s == "end":
            if stack:
                stack.pop()
            continue
        # a statement: nodes (link nodes)*
        i = 0
        left, i = _scan_nodes(s, i, g)
        for nid in left:
            for sub in stack:
                if nid not in sub.members:
                    sub.members.append(nid)
        while i < len(s):
            for rx, style in LINK_RES:
                m = rx.match(s, i)
                if m:
                    break
            else:
                break
            label = clean(m.groupdict().get("t") or "")
            i = m.end()
            right, i = _scan_nodes(s, i, g)
            arrow = not style.endswith("noarrow") and style != "invisible"
            for a in left:
                for b in right:
                    g.links.append(Link(a, b, label, style.replace("-noarrow", ""), arrow))
            for nid in right:
                for sub in stack:
                    if nid not in sub.members:
                        sub.members.append(nid)
            left = right
    # a subgraph id used as a link end: keep it as a node only if it has no members
    for sub in g.subs:
        if sub.id in g.nodes and sub.members:
            del g.nodes[sub.id]
            for ln in g.links:
                if ln.src == sub.id:
                    ln.src = sub.members[-1]
                if ln.dst == sub.id:
                    ln.dst = sub.members[0]
    return g


def parse_arrows(text: str) -> list[tuple[str, str, str]]:
    """Sequence and state diagrams: (from, to, message) for each arrow, in order."""
    out = []
    for raw in text.splitlines():
        s = raw.strip()
        m = re.match(r"(.+?)\s*(-{1,2}>>|-{1,2}>|-{1,2}x|-{1,2}\))\s*(.+?)\s*:\s*(.*)$", s)
        if m:
            out.append((m.group(1), m.group(3), m.group(4)))
            continue
        m = re.match(r"(.+?)\s*-->\s*(.+?)(?:\s*:\s*(.*))?$", s)
        if m:
            out.append((m.group(1), m.group(2), m.group(3) or ""))
    return out


# -- analysis and draft -------------------------------------------------------------------------

def back_edges(g: Graph) -> set[int]:
    """Indices of links that close a cycle, found by depth-first search in definition order."""
    adj: dict[str, list[tuple[str, int]]] = {n: [] for n in g.nodes}
    for k, ln in enumerate(g.links):
        if ln.style != "invisible" and ln.src in adj and ln.dst in adj:
            adj[ln.src].append((ln.dst, k))
    state: dict[str, int] = {}
    back: set[int] = set()

    def dfs(u: str) -> None:
        state[u] = 1
        for v, k in adj[u]:
            if state.get(v) == 1:
                back.add(k)
            elif v not in state:
                dfs(v)
        state[u] = 2

    indeg = {n: 0 for n in g.nodes}
    for ln in g.links:
        if ln.dst in indeg:
            indeg[ln.dst] += 1
    for n in [n for n in g.nodes if indeg[n] == 0] + list(g.nodes):
        if n not in state:
            dfs(n)
    return back


def layers(g: Graph, skip: set[int]) -> dict[str, int]:
    """Longest-path layer of each node, with the back edges left out."""
    lay = {n: 0 for n in g.nodes}
    for _ in range(len(g.nodes)):
        changed = False
        for k, ln in enumerate(g.links):
            if k in skip or ln.style == "invisible" or ln.src not in lay or ln.dst not in lay or ln.src == ln.dst:
                continue
            if lay[ln.dst] < lay[ln.src] + 1:
                lay[ln.dst] = lay[ln.src] + 1
                changed = True
        if not changed:
            break
    return lay


def stats(text: str) -> dict:
    g = parse_flowchart(text)
    back = back_edges(g)
    lay = layers(g, back)
    width = {}
    for n, l in lay.items():
        width[l] = width.get(l, 0) + 1
    real = [ln for ln in g.links if ln.style != "invisible"]
    chain = all(v <= 1 for v in _deg_without(g, back).values())
    return {"nodes": len(g.nodes), "links": len(real), "back": len(back), "subs": len(g.subs),
            "layers": (max(lay.values()) + 1) if lay else 0, "max_width": max(width.values()) if width else 0,
            "chain": chain, "self": sum(1 for ln in real if ln.src == ln.dst),
            "labels": sum(1 for ln in real if ln.label), "dir": g.direction}


def _deg_without(g: Graph, skip: set[int]) -> dict:
    deg: dict[str, int] = {}
    for k, ln in enumerate(g.links):
        if k in skip or ln.style == "invisible" or ln.src == ln.dst:
            continue
        deg["o" + ln.src] = deg.get("o" + ln.src, 0) + 1
        deg["i" + ln.dst] = deg.get("i" + ln.dst, 0) + 1
    return deg


KIND_HINTS = [  # (regex on the text, kind, icon)
    (r"\b(gpu|cuda|train|fine-tune|finetune|lora|ppo|sac|dqn)\b", "step", "network"),
    (r"\.(json|jsonl|csv|npz|h5|hdf5|parquet|rrd|mcap|pt|ckpt|onnx|safetensors|zip|usd|usda|usdz|xml|png)\b|"
     r"\b(results?|dataset|data|episodes|checkpoint|weights|log|table|file|files|recording|cache)\b",
     "data", "database"),
    (r"\b(test|tests|check|verify|assert|guard|gate|safety|audit)\b", "guard", "shield"),
    (r"\b(robot|arm|so-101|so101|humanoid|g1|go1|real arm)\b", "step", "arm"),
    (r"\b(camera|image|images|photo|video|frame|frames|rgb|depth)\b", "step", "camera"),
    (r"\b(read|paper|chapter|book|course|lesson|docs?)\b", "input", "book"),
    (r"\b(plot|figure|metric|score|eval|evaluate|success|tensorboard|chart|report)\b", "step", "chart"),
    (r"\b(server|serve|http|api|client|socket|grpc|ros 2|topic)\b", "step", "plug"),
    (r"\b(sim|simulator|mujoco|isaac|physics)\b", "step", "cube_check"),
    (r"\.(py|sh)\b|\b(script|slurm|job|command|cli)\b", "step", "terminal"),
]


def _guess(text: str, shape: str) -> tuple[str, str]:
    low = text.lower()
    if shape == "diamond":
        return "guard", "question"
    if shape == "cylinder":
        return "data", "database"
    for rx, kind, icon in KIND_HINTS:
        if re.search(rx, low):
            return kind, icon
    return "step", "gear"


def _py(s: str) -> str:
    return repr(s).replace("\\n", "\\n")


def draft(text: str, slug: str = "SLUG", doc: str = "DOC.md") -> str:
    """Python source of a draft Entry for one flowchart block."""
    g = parse_flowchart(text)
    back = back_edges(g)
    st = stats(text)
    lay = layers(g, back)
    order = list(g.nodes)
    keys = {n: re.sub(r"\W", "_", n).lower() for n in order}
    lines = [f"# draft of a Mermaid flowchart: {st}"]

    def stage(n: str, col=None, rowi=None) -> str:
        node = g.nodes[n]
        parts = node.text.split("\n") if node.text else [n]
        label = parts[0]
        sub = ", ".join(parts[1:])
        if not sub and ": " in label and len(label.split(": ")[0]) <= 28:
            label, sub = label.split(": ", 1)
        kind, icon = _guess(node.text, node.shape)
        if lay.get(n, 0) == 0 and kind == "step":
            kind = "input"
        pos = "" if col is None else f", col={col}, row={rowi}"
        return f"        S({keys[n]!r}, {_py(label)}, {kind!r}, {icon!r}, {_py(sub)}{pos}),"

    simple = st["chain"] and st["back"] <= 1 and st["nodes"] <= 7 and st["self"] == 0 and \
        len(g.subs) <= 1 and not any(ln.label for k, ln in enumerate(g.links) if k not in back)
    if simple:
        seq = sorted(order, key=lambda n: (lay[n], order.index(n)))
        lines.append("    row(")
        lines.append(f"        {slug!r}, 'TITLE', 'DESC',")
        lines += [stage(n) for n in seq]
        if g.subs and g.subs[0].members:
            mem = [m for m in seq if m in g.subs[0].members]
            lines.append(f"        group=({keys[mem[0]]!r}, {keys[mem[-1]]!r}, {_py(g.subs[0].title)}),")
        if back:
            ln = g.links[next(iter(back))]
            lines.append(f"        feedback=({keys[ln.src]!r}, {keys[ln.dst]!r}, {_py(ln.label or 'LABEL')}),")
        lines.append("    ),")
    else:
        # grid: column = layer, row = order within the layer (barycenter of the parents)
        cols: dict[int, list[str]] = {}
        for n in order:
            cols.setdefault(lay[n], []).append(n)
        rowpos: dict[str, float] = {}
        for c in sorted(cols):
            members = cols[c]
            def bary(n):
                ps = [rowpos[ln.src] for ln in g.links if ln.dst == n and ln.src in rowpos]
                return sum(ps) / len(ps) if ps else order.index(n) * 0.01
            members.sort(key=bary)
            used: set[int] = set()
            for n in members:
                want = round(bary(n)) if any(ln.dst == n and ln.src in rowpos for ln in g.links) else 0
                r = want
                while r in used:
                    r += 1
                used.add(r)
                rowpos[n] = r
        lines.append("    grid(")
        lines.append(f"        {slug!r}, 'TITLE', 'DESC',")
        lines.append("        (")
        for n in sorted(order, key=lambda n: (rowpos[n], lay[n])):
            lines.append("    " + stage(n, lay[n], int(rowpos[n])))
        lines.append("        ),")
        lines.append("        (")
        for k, ln in enumerate(g.links):
            if ln.style == "invisible" or ln.src not in keys or ln.dst not in keys:
                continue
            extra = ""
            if ln.label:
                extra += f", {_py(ln.label)}"
            if ln.style == "dotted" or k in back:
                extra += ", dashed=True"
            note = "  # back edge: route it" if k in back else ("  # self loop: put it in the sub line" if ln.src == ln.dst else "")
            lines.append(f"            E({keys[ln.src]!r}, {keys[ln.dst]!r}{extra}),{note}")
        lines.append("        ),")
        if g.subs:
            lines.append("        (")
            for sub in g.subs:
                mem = " ".join(keys[m] for m in sub.members if m in keys)
                lines.append(f"            G({mem!r}, {_py(sub.title)}),")
            lines.append("        ),")
        lines.append("    ),")
    body = "\n".join(lines)
    return (f"Entry(\n    {doc!r},\n{body}\n    caption='CAPTION',\n),")
