#!/usr/bin/env python3
"""Check the annotated formulas of this repository, and convert old math syntax (ours).

The standard is in tools/formula_style.md. One formula card has these parts:

  1. One to three short sentences before the formula. They say what the formula does.
  2. A ```math block with the formula. Its key parts are in \\textcolor{ROLE COLOR}{...}.
  3. Directly after it, a ```math legend block. Its first line is `% legend`. Then
     \\begin{aligned} part &\\quad \\textbf{name}\\text{: what it does} ... \\end{aligned},
     each entry in the color of its part.
  4. Optional: one sentence with a link to the matching notebook in interactive_math/.

Usage (from the repository root):
  python3 tools/formula_check.py check FILE.md [FILE.md ...]               # standard + notes_check rules
  python3 tools/formula_check.py check --before SNAPSHOT_DIR FILE.md       # also compare with the old file
  python3 tools/formula_check.py stats FILE.md [...] [--json OUT.json]    # coverage numbers
  python3 tools/formula_check.py convert FILE.md [...]                    # rewrite $...$ and $$...$$ in place

SNAPSHOT_DIR holds copies of the old files at their repository paths (cp --parents).

Finding codes (E = error, W = warning):
  F01 E  \\textcolor with a color outside the role palette
  F02 E  a \\color{...} switch: write \\textcolor{color}{...}
  F03 E  an annotated formula has no legend block directly after it
  F04 E  a legend block has no annotated formula directly before it
  F05 E  the colors of a formula and of its legend differ
  F06 E  a legend entry is malformed
  F07 E  a legend has more than 6 entries
  F08 E  a meta label such as "Plain words" (user rule of 2026-11-29)
  F09 E  a display formula of the old file is missing or changed (needs --before)
  F10 W  an inline formula of the old file is missing or changed (needs --before)
  F11 E  a relative link of the old file is missing (needs --before)
  F12 E  the STE linter finds more long sentences than in the old file (needs --before)
  F13 W  a display formula without annotation
  F14 W  the prose is more than 10 % shorter than in the old file (needs --before)
  F15 W  a link to a notebook that interactive_math/curriculum.json plans, but that does not exist yet
  F16 W  a legend job has more than 8 words (a math piece counts as one word)
  F17 W  the legend entries do not follow the order of the colored parts in the formula
  Mxx, Pxx, Lxx, Txx, Xxx: findings of tools/notes_check.py (math syntax, parse, links, tables, code spans)

Exit status: 0 = no error, 1 = one or more errors, 2 = usage error.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import re
import subprocess
import sys

TOOLS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import notes_check  # noqa: E402  (same directory)

# Role palette. Same hues as the TangleLatex colors of interactive_math/curriculum.json ("palette"),
# with the lightness moved so that one color reads on GitHub light (#ffffff) and dark (#0d1117):
# contrast about 4.3 on both.
PALETTE = {
    "#3078db": "state",         # estimated quantity, mean, position, value, policy parameter
    "#bd601c": "uncertainty",   # variance, covariance, noise, error
    "#168874": "data",          # measurement, observation, reward, sample, target
    "#c05192": "weight",        # gain, learning rate, step size, probability, temperature
    "#7d6cc4": "model",         # discount, horizon, matrix entry, length, threshold, clip range, constant
}
MAX_LEGEND = 6
MAX_JOB_WORDS = 8
REPO = TOOLS.parent
CURRICULUM = REPO / "interactive_math" / "curriculum.json"
STE_LINT = pathlib.Path.home() / ".agents/skills/writing-ste100/scripts/ste_lint.py"
META_WORDS = (r"plain words|plain language|plain-language|in one sentence|everyday words|"
              r"in simple terms|simply put|in a nutshell|put simply")
META = re.compile(r"(?i)\b(" + META_WORDS + r")\b")
META_LABEL = re.compile(r"(?i)^\s*(\*\*|_|\|\s*|#+\s*)?(" + META_WORDS + r")(\*\*|_)?\s*([:.|]|$)")
TEXTCOLOR = re.compile(r"\\textcolor\s*\{\s*([^{}]*?)\s*\}")
COLOR_SWITCH = re.compile(r"\\color\s*\{")
# Codes of notes_check that must be 0 after an edit (math syntax and parse) ...
MATH_CODES = ("M01", "M02", "M03", "M04", "M05", "M06", "M07", "M08", "P01", "P02")
# ... and codes that must not grow (they can exist before, for reasons outside the math).
KEEP_CODES = ("L01", "T01", "X01", "X02")

UNICODE_TEX = {
    "\u2212": "-", "\u00b7": r"\cdot ", "\u00d7": r"\times ", "\u2264": r"\le ", "\u2265": r"\ge ",
    "\u2248": r"\approx ", "\u2192": r"\to ", "\u2190": r"\leftarrow ", "\u21d2": r"\Rightarrow ",
    "\u2208": r"\in ", "\u221e": r"\infty ", "\u2211": r"\sum ", "\u220f": r"\prod ", "\u222b": r"\int ",
    "\u221a": r"\sqrt ", "\u2202": r"\partial ", "\u2207": r"\nabla ", "\u00b1": r"\pm ", "\u221d": r"\propto ",
    "\u2260": r"\ne ", "\u2032": "'", "\u2016": r"\Vert ", "\u223c": r"\sim ", "\u2026": r"\dots ",
    "\u22c5": r"\cdot ", "\u2218": r"\circ ", "\u2297": r"\otimes ", "\u2295": r"\oplus ", "\u22a4": r"\top ",
    "\u2225": r"\Vert ", "\u2245": r"\cong ", "\u2261": r"\equiv ", "\u2200": r"\forall ", "\u2203": r"\exists ",
    "\u2229": r"\cap ", "\u222a": r"\cup ", "\u2282": r"\subset ", "\u2286": r"\subseteq ", "\u2205": r"\emptyset ",
    "\u00b0": r"^\circ ", "\u00b2": "^2", "\u00b3": "^3", "\u00b9": "^1", "\u2070": "^0", "\u207b\u00b9": "^{-1}",
}
GREEK = {
    "\u03b1": "alpha", "\u03b2": "beta", "\u03b3": "gamma", "\u03b4": "delta", "\u03b5": "epsilon",
    "\u03b6": "zeta", "\u03b7": "eta", "\u03b8": "theta", "\u03b9": "iota", "\u03ba": "kappa", "\u03bb": "lambda",
    "\u03bc": "mu", "\u03bd": "nu", "\u03be": "xi", "\u03c0": "pi", "\u03c1": "rho", "\u03c3": "sigma",
    "\u03c4": "tau", "\u03c5": "upsilon", "\u03c6": "phi", "\u03c7": "chi", "\u03c8": "psi", "\u03c9": "omega",
    "\u0393": "Gamma", "\u0394": "Delta", "\u0398": "Theta", "\u039b": "Lambda", "\u039e": "Xi", "\u03a0": "Pi",
    "\u03a3": "Sigma", "\u03a6": "Phi", "\u03a8": "Psi", "\u03a9": "Omega", "\u03d5": "phi", "\u03f5": "epsilon",
}
for _g, _name in GREEK.items():
    UNICODE_TEX[_g] = "\\" + _name + " "


# ---------------------------------------------------------------------------------------------
# TeX helpers


def read_group(s: str, i: int) -> tuple[str, int]:
    """Read a TeX argument at s[i]: a {...} group (balanced, with escapes) or one token. Returns (inner, end)."""
    n = len(s)
    while i < n and s[i] in " \t\n":
        i += 1
    if i >= n:
        return "", i
    if s[i] == "{":
        depth, j = 0, i
        while j < n:
            c = s[j]
            if c == "\\":
                j += 2
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return s[i + 1:j], j + 1
            j += 1
        return s[i + 1:], n
    if s[i] == "\\":
        m = re.match(r"\\([A-Za-z]+|.)", s[i:])
        return m.group(0), i + len(m.group(0))
    return s[i], i + 1


def strip_annotations(s: str) -> str:
    r"""Remove \textcolor{c}{X} -> X, \underbrace{X}_{L} -> X and \overbrace{X}^{L} -> X (nested too)."""
    out, i, n = [], 0, len(s)
    while i < n:
        if s.startswith("\\textcolor", i) and not s[i + 10:i + 11].isalpha():
            _, j = read_group(s, i + 10)
            body, j = read_group(s, j)
            out.append(strip_annotations(body))
            i = j
            continue
        for macro, mark in (("\\underbrace", "_"), ("\\overbrace", "^")):
            if s.startswith(macro, i) and not s[i + len(macro):i + len(macro) + 1].isalpha():
                body, j = read_group(s, i + len(macro))
                k = j
                while k < n and s[k] in " \t\n":
                    k += 1
                if k < n and s[k] == mark:
                    _, j = read_group(s, k + 1)
                out.append(strip_annotations(body))
                i = j
                break
        else:
            if s[i] == "\\" and i + 1 < n:
                out.append(s[i:i + 2])
                i += 2
            else:
                out.append(s[i])
                i += 1
    return "".join(out)


def unicode_to_tex(s: str) -> str:
    for u in sorted(UNICODE_TEX, key=len, reverse=True):
        s = s.replace(u, UNICODE_TEX[u])
    return s


def norm(tex: str) -> str:
    """A canonical form for comparing two versions of one formula. Annotations and spacing do not count."""
    s = strip_annotations(tex)
    s = re.sub(r"(?<!\\)%[^\n]*", "", s)
    s = unicode_to_tex(s)
    s = re.sub(r"\\(lt)(?![A-Za-z])", "<", s)
    s = re.sub(r"\\(gt)(?![A-Za-z])", ">", s)
    s = re.sub(r"\\(vert|mid|lvert|rvert)(?![A-Za-z])", "|", s)
    s = re.sub(r"\\(Vert|lVert|rVert)(?![A-Za-z])|\\\|", r"\\Vert", s)
    s = re.sub(r"\\leq(?![A-Za-z])", r"\\le", s)
    s = re.sub(r"\\geq(?![A-Za-z])", r"\\ge", s)
    s = re.sub(r"\\neq(?![A-Za-z])", r"\\ne", s)
    s = re.sub(r"\\sim(?![A-Za-z])", "~", s)
    s = re.sub(r"\\(displaystyle|textstyle)(?![A-Za-z])", "", s)
    s = re.sub(r"\\(quad|qquad)(?![A-Za-z])", "", s)
    s = s.replace("\\\\", "\x01")              # keep the line break \\ out of the next rule
    s = re.sub(r"\\[,;:! ]", "", s)
    s = re.sub(r"\s+", "", s).replace("\x01", "\\\\")
    return s.rstrip(".,;")


# ---------------------------------------------------------------------------------------------
# Markdown scanning


def blocks(lines: list[str]) -> list[dict]:
    """Fenced blocks: dict(start, end, info, body, legend). start and end are 1-based fence lines."""
    out, fence = [], None
    for idx, line in enumerate(lines):
        body = re.sub(r"^(\s*>)*\s*", "", line)
        if fence is None:
            m = re.match(r"^(`{3,}|~{3,})\s*([^`]*)$", body)
            if m:
                fence = {"char": m.group(1)[0], "len": len(m.group(1)), "info": m.group(2).strip().lower(),
                         "start": idx + 1, "body": []}
            continue
        m = re.match(r"^(`{3,}|~{3,})\s*$", body)
        if m and m.group(1)[0] == fence["char"] and len(m.group(1)) >= fence["len"]:
            fence["end"] = idx + 1
            first = next((b.strip() for b in fence["body"] if b.strip()), "")
            fence["legend"] = fence["info"] == "math" and first == "% legend"
            out.append(fence)
            fence = None
        else:
            fence["body"].append(line)
    return out


def code_line_set(blks: list[dict]) -> set[int]:
    s = set()
    for b in blks:
        s.update(range(b["start"], b["end"] + 1))
    return s


INLINE_BT = re.compile(r"\$`([^`]+)`\$")
CODE_SPAN = re.compile(r"(`+)(.+?)\1")
INLINE_DOLLAR = re.compile(r"(?<![\\$])\$(?![$\s])((?:\\\$|[^$])+?)(?<![\s\\])\$(?![$\d])")


def extract_math(text: str) -> list[dict]:
    """All math of a markdown text, old syntax ($...$, $$...$$) and new syntax ($`...`$, ```math)."""
    lines = text.split("\n")
    blks = blocks(lines)
    in_code = code_line_set(blks)
    out = []
    for b in blks:
        if b["info"] == "math":
            out.append({"kind": "legend" if b["legend"] else "display", "line": b["start"],
                        "tex": "\n".join(b["body"]), "old": False})
    prose = []
    in_comment = False
    for no, line in enumerate(lines, 1):
        if no in in_code:
            prose.append((no, ""))
            continue
        if "<!--" in line and "-->" not in line:
            in_comment = True
        if in_comment:
            if "-->" in line:
                in_comment = False
            prose.append((no, ""))
            continue
        prose.append((no, line))
    joined = "\n".join(p[1] for p in prose)
    starts = [0]
    for _, l in prose:
        starts.append(starts[-1] + len(l) + 1)

    def line_of(pos: int) -> int:
        lo, hi = 0, len(starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if starts[mid] <= pos:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1

    masked = list(joined)

    def mask(a: int, b: int) -> None:
        for k in range(a, b):
            if masked[k] != "\n":
                masked[k] = "\0"

    table_rows = {no for no, l in prose if l.lstrip().startswith("|")}

    def unescape(tex: str, no: int) -> str:
        return tex.replace("\\|", "|") if no in table_rows else tex

    for m in INLINE_BT.finditer(joined):
        no = line_of(m.start())
        out.append({"kind": "inline", "line": no, "tex": unescape(m.group(1), no), "old": False})
        mask(m.start(), m.end())
    tmp = "".join(masked)
    for m in CODE_SPAN.finditer(tmp):
        if "\n" not in m.group(0):
            mask(m.start(), m.end())
    tmp = "".join(masked)
    for m in re.finditer(r"\$\$(.+?)\$\$", tmp, flags=re.S):
        out.append({"kind": "display", "line": line_of(m.start()), "tex": joined[m.start() + 2:m.end() - 2], "old": True})
        mask(m.start(), m.end())
    tmp = "".join(masked)
    for no, line in enumerate(tmp.split("\n"), 1):
        for m in INLINE_DOLLAR.finditer(line):
            out.append({"kind": "inline", "line": no, "tex": unescape(m.group(1), no), "old": True})
    return out


def prose_text(text: str) -> str:
    """The text outside code, math and HTML comments (for the label check and the length check)."""
    lines = text.split("\n")
    in_code = code_line_set(blocks(lines))
    keep = []
    for no, line in enumerate(lines, 1):
        if no in in_code:
            continue
        line = INLINE_BT.sub(" ", line)
        line = CODE_SPAN.sub(" ", line)
        line = re.sub(r"\$\$.*?\$\$", " ", line)
        line = INLINE_DOLLAR.sub(" ", line)
        keep.append(line)
    text = "\n".join(keep)
    return re.sub(r"<!--.*?-->", " ", text, flags=re.S)


def links(text: str) -> list[str]:
    targets = []
    for m in notes_check.LINK.finditer(prose_text(text)):
        t = m.group(3)
        if not re.match(r"^(https?:|mailto:|#)", t):
            targets.append(t)
    return targets


# ---------------------------------------------------------------------------------------------
# Legend checks


def legend_entries(body: str) -> list[str] | None:
    s = "\n".join(l for l in body.split("\n") if l.strip() != "% legend")
    m = re.search(r"\\begin\{aligned\}(.*)\\end\{aligned\}", s, flags=re.S)
    if not m:
        return None
    parts = re.split(r"\\\\", m.group(1))
    return [p.strip() for p in parts if p.strip()]


def check_entry(entry: str) -> tuple[str | None, str | None]:
    """Returns (color, problem). An entry is: \\textcolor{C}{part} & \\quad \\textcolor{C}{...\\text{...}...}."""
    amps = [i for i, c in enumerate(entry) if c == "&" and (i == 0 or entry[i - 1] != "\\")]
    if len(amps) != 1:
        return None, "an entry needs exactly one `&` between the part and its text"
    left, right = entry[:amps[0]].strip(), entry[amps[0] + 1:].strip()
    m = re.match(r"^\\textcolor\s*\{\s*([^{}]*?)\s*\}", left)
    if not m:
        return None, "the part (left of `&`) must be \\textcolor{color}{part}"
    color = m.group(1).lower()
    _, end = read_group(left, m.end())
    if left[end:].strip():
        return color, "the part (left of `&`) must be one \\textcolor{color}{part} and nothing else"
    colors = [c.lower() for c in TEXTCOLOR.findall(right)]
    if not colors or any(c != color for c in colors):
        return color, f"the text (right of `&`) must be in the color of its part ({color})"
    if "\\text" not in right:
        return color, "the text (right of `&`) needs \\text{...} or \\textbf{...}"
    return color, None


def job_words(entry: str) -> int | None:
    """Words of the job of a legend entry: the part after \\textbf{name}. A math piece counts as one word."""
    amps = [i for i, c in enumerate(entry) if c == "&" and (i == 0 or entry[i - 1] != "\\")]
    if len(amps) != 1:
        return None
    right = entry[amps[0] + 1:]
    m = re.search(r"\\textbf\s*\{", right)
    if not m:
        return None
    _, i = read_group(right, m.end() - 1)
    # The name can go on in math, as in \textbf{third row of }M\text{: job}: the job starts at the colon.
    colon = re.search(r"\\text\s*\{\s*:", right[i:])
    if colon:
        i += colon.start()
    words, math, n = 0, "", len(right)
    while i < n:
        t = re.match(r"\\text\s*\{", right[i:])
        if t:
            if math.strip(" {}~,;:.\\"):
                words += 1
            math = ""
            inner, i = read_group(right, i + t.end() - 1)
            words += len([w for w in re.split(r"\s+", inner.replace(":", " ")) if w.strip(" ,.;()")])
        else:
            math += right[i]
            i += 1
    if math.strip(" {}~,;:.\\"):
        words += 1
    return words


def colored_parts(tex: str) -> list[str]:
    """The outermost \\textcolor{C}{X} parts of a formula, in text order, normalized."""
    out, i = [], 0
    while True:
        m = TEXTCOLOR.search(tex, i)
        if not m:
            return out
        inner, end = read_group(tex, m.end())
        out.append(norm(strip_annotations(inner)))
        i = end


TRANSPOSE = re.compile(r"\^\{\\top\}|\^\\top|\\top|\^\{T\}|\^T(?![A-Za-z])")


def part_rank(parts: list[str], q: str | None) -> int | None:
    """Index of the first formula part that a legend part names. A legend can name C for the part C^T."""
    if q is None:
        return None
    for k, p in enumerate(parts):
        if q in (p, TRANSPOSE.sub("", p)):
            return k
    return None


def legend_part(entry: str) -> str | None:
    m = re.match(r"^\s*\\textcolor\s*\{[^{}]*\}", entry)
    if not m:
        return None
    inner, _ = read_group(entry, m.end())
    return norm(strip_annotations(inner))


# ---------------------------------------------------------------------------------------------
# The check


def ste_long(text: str) -> int | None:
    if not STE_LINT.exists():
        return None
    p = subprocess.run([sys.executable, str(STE_LINT), "-"], input=text, capture_output=True, text=True)
    m = re.search(r"(\d+) long", p.stderr + p.stdout)
    return int(m.group(1)) if m else None


def planned_notebooks() -> set[pathlib.Path]:
    try:
        data = json.loads(CURRICULUM.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    return {(REPO / n["path"]).resolve() for n in data.get("notebooks", []) if n.get("path")}


def notes_findings(path: pathlib.Path, text: str, parse: bool) -> list[tuple[int, str, str, str]]:
    """Findings of notes_check for `text`. Links resolve from the directory of `path`."""
    doc = notes_check.scan(str(path), text)
    notes_check.anchors_of(doc)
    notes_check.check_links(doc, {}, None, part=True)
    if parse:
        notes_check.parse_math([doc], require=False)
    return doc.findings


def check_file(path: pathlib.Path, before: pathlib.Path | None, parse: bool = True) -> list[tuple]:
    """Returns a list of (line, code, level, message)."""
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    out = []
    blks = blocks(lines)
    math_blocks = [b for b in blks if b["info"] == "math"]
    nonblank = [i + 1 for i, l in enumerate(lines) if l.strip()]

    def next_nonblank(after: int) -> int | None:
        for no in nonblank:
            if no > after:
                return no
        return None

    def prev_nonblank(before_no: int) -> int | None:
        for no in reversed(nonblank):
            if no < before_no:
                return no
        return None

    by_start = {b["start"]: b for b in math_blocks}
    by_end = {b["end"]: b for b in math_blocks}
    for m in extract_math(text):
        for c in TEXTCOLOR.findall(m["tex"]):
            if c.lower() not in PALETTE:
                out.append((m["line"], "F01", "E", f"color `{c}` is not a role color: use one of "
                            + ", ".join(f"{k} ({v})" for k, v in PALETTE.items())))
        if COLOR_SWITCH.search(m["tex"]):
            out.append((m["line"], "F02", "E", "`\\color{...}` switch: write `\\textcolor{color}{...}`"))
    for b in math_blocks:
        body = "\n".join(b["body"])
        if b["legend"]:
            prev = prev_nonblank(b["start"])
            owner = by_end.get(prev)
            if owner is None or owner["legend"] or not TEXTCOLOR.search("\n".join(owner["body"])):
                out.append((b["start"], "F04", "E", "a legend block needs an annotated ```math block directly before it"))
                owner = None
            entries = legend_entries(body)
            if entries is None:
                out.append((b["start"], "F06", "E", "a legend is `% legend`, then \\begin{aligned} ... \\end{aligned}"))
                continue
            if len(entries) > MAX_LEGEND:
                out.append((b["start"], "F07", "E", f"{len(entries)} legend entries: keep at most {MAX_LEGEND}"))
            colors = set()
            for e in entries:
                color, problem = check_entry(e)
                if problem:
                    out.append((b["start"], "F06", "E", f"legend entry `{e[:60]}`: {problem}"))
                if color:
                    colors.add(color)
                nwords = job_words(e) if not problem else None
                if nwords is not None and nwords > MAX_JOB_WORDS:
                    out.append((b["start"], "F16", "W", f"legend job has {nwords} words (keep {MAX_JOB_WORDS} or fewer): "
                                f"`{e[:70]}`"))
            if owner is not None:
                parts = colored_parts("\n".join(owner["body"]))
                ranks = [r for r in (part_rank(parts, legend_part(e)) for e in entries) if r is not None]
                if ranks != sorted(ranks):
                    out.append((b["start"], "F17", "W", "the legend entries do not follow the order of the colored parts in the formula"))
            if owner is not None:
                fcolors = {c.lower() for c in TEXTCOLOR.findall("\n".join(owner["body"]))}
                if fcolors != colors:
                    out.append((b["start"], "F05", "E", f"formula colors {sorted(fcolors)} and legend colors "
                                f"{sorted(colors)} differ: give each colored part one legend entry"))
        else:
            if TEXTCOLOR.search(body):
                nxt = next_nonblank(b["end"])
                leg = by_start.get(nxt)
                if leg is None or not leg["legend"]:
                    out.append((b["start"], "F03", "E", "an annotated formula needs a legend block directly after it"))
            else:
                first = body.strip().split("\n")[0][:70]
                out.append((b["start"], "F13", "W", f"display formula without annotation: {first}"))
    meta_new = META.findall(prose_text(text))
    if before is not None:
        old_text = before.read_text(encoding="utf-8")
        if len(meta_new) > len(META.findall(prose_text(old_text))):
            out.append((0, "F08", "E", "a new meta label (" + ", ".join(sorted(set(meta_new))) + "): remove it"))
        old_m, new_m = extract_math(old_text), extract_math(text)
        new_display = collections.Counter(norm(m["tex"]) for m in new_m if m["kind"] == "display")
        new_any = collections.Counter(norm(m["tex"]) for m in new_m if m["kind"] in ("display", "inline"))
        for m in old_m:
            key = norm(m["tex"])
            if not key:
                continue
            if m["kind"] == "display":
                if new_display[key] > 0:
                    new_display[key] -= 1
                    new_any[key] -= 1
                else:
                    out.append((m["line"], "F09", "E", "display formula of the old file is missing or changed "
                                "(old line): " + m["tex"].strip().replace("\n", " ")[:90]))
        for m in old_m:
            key = norm(m["tex"])
            if m["kind"] != "inline" or not key:
                continue
            if new_any[key] > 0:
                new_any[key] -= 1
            elif not any(key in k for k, v in new_any.items() if v > 0):
                out.append((m["line"], "F10", "W", "inline formula of the old file is missing or changed "
                            "(old line): " + m["tex"][:90]))
        missing = collections.Counter(links(old_text)) - collections.Counter(links(text))
        for t in missing:
            out.append((0, "F11", "E", f"relative link `{t}` of the old file is missing"))
        old_long, new_long = ste_long(old_text), ste_long(text)
        if old_long is not None and new_long is not None and new_long > old_long:
            out.append((0, "F12", "E", f"the STE linter finds {new_long} long sentences, the old file {old_long}: "
                        f"run {STE_LINT} {path}"))
        old_len = len(re.sub(r"\s+", " ", prose_text(old_text)))
        new_len = len(re.sub(r"\s+", " ", prose_text(text)))
        if old_len and new_len < 0.9 * old_len:
            out.append((0, "F14", "W", f"the prose is {100 * (1 - new_len / old_len):.0f} % shorter than before"))
        old_find = collections.Counter(f[1] for f in notes_findings(path, old_text, parse=False) if f[2] == "E")
    else:
        for line in prose_text(text).split("\n"):
            if META_LABEL.match(line):
                out.append((0, "F08", "E", f"meta label: {line.strip()[:60]}"))
        old_find = collections.Counter()
    new_find = notes_findings(path, text, parse=parse)
    counts = collections.Counter(f[1] for f in new_find if f[2] == "E")
    planned = planned_notebooks()
    for no, code, level, msg in new_find:
        if level != "E":
            continue
        if code == "L01":
            m = re.search(r"link target `([^`]+)` does not exist", msg)
            if m and (path.resolve().parent / m.group(1)).resolve() in planned:
                out.append((no, "F15", "W", f"link to the planned notebook `{m.group(1)}`: it does not exist yet"))
                counts["L01"] -= 1
                continue
        if code in MATH_CODES:
            out.append((no, code, "E", msg))
        elif code in KEEP_CODES and counts[code] > old_find.get(code, 0):
            out.append((no, code, "E", msg + f" ({counts[code]} now, {old_find.get(code, 0)} before)"))
    return sorted(out, key=lambda f: (f[0], f[1]))


def file_stats(path: pathlib.Path, parse: bool) -> dict:
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    mb = [b for b in blocks(lines) if b["info"] == "math"]
    formulas = [b for b in mb if not b["legend"]]
    annotated = [b for b in formulas if TEXTCOLOR.search("\n".join(b["body"]))]
    allm = extract_math(text)
    dollar_display = sum(1 for m in allm if m["kind"] == "display" and m["old"])
    old_inline = sum(1 for m in allm if m["kind"] == "inline" and m["old"])
    find = notes_findings(path, text, parse=parse)
    codes = collections.Counter(f[1] for f in find if f[2] == "E")
    return {"file": str(path), "display": len(formulas) + dollar_display, "annotated": len(annotated),
            "legends": sum(1 for b in mb if b["legend"]), "dollar_display": dollar_display,
            "inline": sum(1 for m in allm if m["kind"] == "inline"), "dollar_inline": old_inline,
            "math_errors": sum(v for k, v in codes.items() if k in MATH_CODES), "codes": dict(codes)}


# ---------------------------------------------------------------------------------------------
# Converter: $...$ -> $`...`$ and $$...$$ -> ```math


def fix_inline_tex(tex: str, in_table: bool) -> str:
    t = tex.strip()
    if in_table:
        t = t.replace("\\|", r"\vert ")
    t = unicode_to_tex(t)
    t = re.sub(r"(?<!\\)<", r"\\lt ", t)
    t = re.sub(r"(?<!\\)>", r"\\gt ", t)
    t = re.sub(r"(?<![\\])\|", r"\\vert ", t)
    t = re.sub(r"(?<!\\)~", r"\\sim ", t)
    t = re.sub(r" +", " ", t).strip()
    t = re.sub(r"\\(lt|gt|vert|sim) (?=[^A-Za-z]|$)", r"\\\1", t)
    return t


def fix_display_lines(tex: str) -> list[str]:
    t = unicode_to_tex(tex).strip("\n")
    rows = [r.rstrip() for r in t.split("\n")]
    out = []
    carry = False
    for r in rows:
        if carry:
            r = "\\\\ " + r.lstrip()
            carry = False
        if r.endswith("\\\\"):
            r = r[:-2].rstrip()
            carry = True
        if r.strip():
            out.append(r)
    if carry:
        out.append("\\\\")
    return out or [""]


def convert_text(text: str) -> tuple[str, dict]:
    lines = text.split("\n")
    blks = blocks(lines)
    in_code = code_line_set(blks)
    out: list[str] = []
    stats = {"display": 0, "inline": 0, "left": 0}
    i, n = 0, len(lines)
    in_comment = False

    def emit_block(rows: list[str]) -> None:
        while out and out[-1].strip() == "" and len(out) > 1 and out[-2].strip() == "":
            out.pop()
        if out and out[-1].strip():
            out.append("")
        out.extend(["```math", *rows, "```", ""])
        stats["display"] += 1

    def emit_text(line: str) -> None:
        if out and out[-1] == "" and not line.strip():
            return
        out.append(line)

    def convert_inline(line: str) -> str:
        masked = list(line)
        for m in INLINE_BT.finditer(line):
            for k in range(m.start(), m.end()):
                masked[k] = "\0"
        tmp = "".join(masked)
        for m in CODE_SPAN.finditer(tmp):
            for k in range(m.start(), m.end()):
                masked[k] = "\0"
        tmp = "".join(masked)
        pieces, last = [], 0
        in_table = line.lstrip().startswith("|")
        for m in INLINE_DOLLAR.finditer(tmp):
            tex = line[m.start(1):m.end(1)]
            if "`" in tex:
                stats["left"] += 1
                continue
            pieces.append(line[last:m.start()])
            pieces.append("$`" + fix_inline_tex(tex, in_table) + "`$")
            last = m.end()
            stats["inline"] += 1
        pieces.append(line[last:])
        return "".join(pieces)

    while i < n:
        line = lines[i]
        no = i + 1
        if no in in_code:
            out.append(line)
            i += 1
            continue
        if "<!--" in line and "-->" not in line:
            in_comment = True
        if in_comment:
            if "-->" in line:
                in_comment = False
            out.append(line)
            i += 1
            continue
        masked = INLINE_BT.sub(lambda m: "\0" * len(m.group(0)), line)
        masked = CODE_SPAN.sub(lambda m: "\0" * len(m.group(0)), masked)
        pos = masked.find("$$")
        if pos == -1:
            emit_text(convert_inline(line))
            i += 1
            continue
        end = masked.find("$$", pos + 2)
        if end != -1:
            before_txt, tex, after_txt = line[:pos], line[pos + 2:end], line[end + 2:]
            i += 1
        else:
            j, buf, close = i + 1, [line[pos + 2:]], None
            while j < n and (j + 1) not in in_code:
                k = lines[j].find("$$")
                if k != -1:
                    buf.append(lines[j][:k])
                    close = (j, k)
                    break
                buf.append(lines[j])
                j += 1
            if close is None:
                emit_text(convert_inline(line))
                stats["left"] += 1
                i += 1
                continue
            before_txt, tex, after_txt = line[:pos], "\n".join(buf), lines[close[0]][close[1] + 2:]
            i = close[0] + 1
        if before_txt.strip():
            emit_text(convert_inline(before_txt.rstrip()))
        emit_block(fix_display_lines(tex))
        if after_txt.strip():
            emit_text(convert_inline(after_txt.strip()))
    text2 = "\n".join(out)
    text2 = re.sub(r"\n{3,}", "\n\n", text2)
    if text.endswith("\n") and not text2.endswith("\n"):
        text2 += "\n"
    return text2, stats


def same_math(old: str, new: str) -> tuple[bool, list[str]]:
    a = collections.Counter(norm(m["tex"]) for m in extract_math(old) if m["kind"] != "legend")
    b = collections.Counter(norm(m["tex"]) for m in extract_math(new) if m["kind"] != "legend")
    diff = list((a - b).elements())[:5] + ["+" + x for x in list((b - a).elements())[:5]]
    return a == b, diff


# ---------------------------------------------------------------------------------------------
# Commands


def cmd_check(args) -> int:
    errors = warnings = 0
    results = {}
    for f in args.files:
        path = pathlib.Path(f)
        before = None
        if args.before:
            # abspath, not resolve: a folder of the repository can be a symbolic link to a place outside it
            rel = os.path.relpath(os.path.abspath(path), os.path.abspath(args.repo))
            cand = pathlib.Path(args.before) / rel
            before = cand if cand.exists() else None
            if before is None:
                print(f"{f}: no old copy under {args.before}: the comparison checks are skipped", file=sys.stderr)
        found = check_file(path, before, parse=not args.no_parse)
        results[f] = [{"line": a, "code": b, "level": c, "message": d} for a, b, c, d in found]
        for no, code, level, msg in found:
            if level == "E":
                errors += 1
            else:
                warnings += 1
                if args.quiet_warnings:
                    continue
            print(f"{f}:{no}: [{code}] {msg}")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(results, indent=1))
    print(f"{len(args.files)} file(s): {errors} error(s), {warnings} warning(s)", file=sys.stderr)
    return 1 if errors else 0


def cmd_stats(args) -> int:
    rows = [file_stats(pathlib.Path(f), parse=not args.no_parse) for f in args.files]
    keys = ("display", "annotated", "legends", "dollar_display", "inline", "dollar_inline", "math_errors")
    print("  ".join(f"{k:>9}" for k in keys) + "  file")
    for r in rows:
        print("  ".join(f"{r[k]:>9}" for k in keys) + "  " + r["file"])
    tot = {k: sum(r[k] for r in rows) for k in keys}
    print("  ".join(f"{tot[k]:>9}" for k in keys) + "  TOTAL")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps({"files": rows, "total": tot}, indent=1))
    return 0


def cmd_convert(args) -> int:
    status = 0
    for f in args.files:
        p = pathlib.Path(f)
        old = p.read_text(encoding="utf-8")
        new, st = convert_text(old)
        ok, diff = same_math(old, new)
        if not ok:
            print(f"{f}: NOT converted, the math would change: {diff}", file=sys.stderr)
            status = 1
            continue
        if new != old and not args.dry_run:
            p.write_text(new, encoding="utf-8")
        print(f"{f}: {st['display']} display, {st['inline']} inline converted, {st['left']} left for a person")
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="check the formula standard and the math rules")
    c.add_argument("files", nargs="+")
    c.add_argument("--before", default=None, help="directory with the old copies at their repository paths")
    c.add_argument("--repo", default=".", help="repository root (default: the current directory)")
    c.add_argument("--json", default=None)
    c.add_argument("--no-parse", action="store_true", help="do not run KaTeX and MathJax")
    c.add_argument("--quiet-warnings", action="store_true")
    c.set_defaults(func=cmd_check)
    s = sub.add_parser("stats", help="count formulas, annotations, legends and math errors")
    s.add_argument("files", nargs="+")
    s.add_argument("--json", default=None)
    s.add_argument("--no-parse", action="store_true")
    s.set_defaults(func=cmd_stats)
    v = sub.add_parser("convert", help="rewrite $...$ as $`...`$ and $$...$$ as ```math blocks, in place")
    v.add_argument("files", nargs="+")
    v.add_argument("--dry-run", action="store_true")
    v.set_defaults(func=cmd_convert)
    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
