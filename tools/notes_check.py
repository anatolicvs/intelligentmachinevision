#!/usr/bin/env python3
"""Check that a markdown note renders its math on GitHub and in the VS Code preview.

Usage (from the repository root):
  python3 tools/notes_check.py check sim/research_notes/*.md
  python3 tools/notes_check.py check --profile part FILE.md     # no title and no contents block needed
  python3 tools/notes_check.py check --base sim/research_notes FILE.md   # resolve links from this directory
  python3 tools/notes_check.py toc sim/research_notes/*.md      # write the contents block again
  python3 tools/notes_check.py slugs FILE.md                    # print the anchor of each heading

Why these rules exist. GitHub runs Markdown first and MathJax second. Markdown changes `_`, `*`,
`\\{` and `\\,` inside `$...$` before MathJax sees them. Only two forms reach MathJax unchanged, and the
VS Code preview (KaTeX) accepts the same two forms:

  inline math    $`x_t`$            a dollar, a code span, a dollar, on one line
  display math   ```math ... ```    a fenced block that starts in column 0

Finding codes (E = error, W = warning):
  M01 E  a dollar sign that is not a math delimiter (write USD for money)
  M02 E  the character next to an inline math delimiter stops the VS Code preview
  M03 E  inline math contains a character that Markdown, a table or GitHub changes
  M04 E  math in a heading, in bold or italic text, in link text or after an HTML tag
  M05 E  a display math block that is indented, quoted, unclosed, empty or badly spaced
  M06 E  old math syntax ($$ ... $$)
  M07 E  a line break (\\\\) outside an environment, or a line that ends with a backslash
  M08 E  a macro that GitHub does not render (\\colorbox, \\fcolorbox, \\definecolor, \\bbox, \\require, ...)
  P01 E  KaTeX cannot parse the expression (VS Code preview)
  P02 E  MathJax cannot parse the expression (GitHub)
  H01 E  a heading contains code, a link, emphasis or a character that changes the anchor
  H02 E  two headings give the same anchor
  L01 E  a relative link or an anchor does not exist
  L02 E  an absolute local path (use a path relative to the note)
  T01 E  a table row has a different number of cells than its header
  S01 E  note profile: the title or the contents block is missing or not up to date
  X01 E  a code span does not close on its line
  X02 E  a footnote (the VS Code preview does not render it)
  W01 W  a code span looks like a formula
  W02 W  a Greek letter or a math symbol in plain text
  W03 W  a long text line (more than 220 characters)
  W04 W  the parse check did not run (KaTeX or MathJax not found)

Exit status: 0 = no error, 1 = one or more errors, 2 = usage error.
"""

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys

TOC_START = "<!-- toc:start -->"
TOC_END = "<!-- toc:end -->"
MATH_MASK = "\ue000"
CODE_MASK = "\ue001"

PREV_OK = set(" \t([\"'")
NEXT_OK = set(" \t.,;:!?)]\"'-")
HEADING_OK = re.compile(r"^[A-Za-z0-9 _\-.,:;()/'\"!?&+=]+$")
GREEK_OR_MATH = re.compile(
    "[\u0370-\u03ff\u2200-\u22ff\u2190-\u2191\u21d0-\u21d4\u0300-\u036f\u2016\u1d40\u00b7\u221a]"
)
PSEUDO_MATH = re.compile(
    r"(_\{|\^\{|\^[A-Za-z0-9(*-]|\\[A-Za-z]{2,}|\b(sum|prod|int|max|min|argmax|argmin)_"
    r"|\bgrad\b|\bnabla\b|\bE_|\bE\[|\|\||<-|<=|>=|~ |\b[a-zA-Z]'\B|\(s, ?a\)"
    r"|\b(pi|theta|phi|mu|sigma|gamma|lambda|alpha|beta|tau|eta|epsilon|delta)(_|\^|'|\())"
)
CODE_LIKE = re.compile(r"(\.(py|md|json|yaml|yml|toml|xml|pdf|sh|txt|csv|pkl|pt|npz|hdf5|mp4)\b|^[\w./-]+/[\w./*-]+$|^--?[\w-]+)")
LINK = re.compile(r"(!?)\[([^\]\n]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
TABLE_DELIM = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
ABS_PATH = re.compile(r"(?<![\w.])/(data|home|Users|tmp)/[\w./-]+")
# KaTeX and MathJax both parse these, but GitHub blocks them or lacks their extension (bbox, html, require).
GITHUB_BLOCKED = re.compile(r"\\(colorbox|fcolorbox|definecolor|bbox|require|href|class|cssId|style)(?![A-Za-z])")


def check_github_macros(doc, no, tex):
    for m in GITHUB_BLOCKED.finditer(tex):
        hint = "use \\textcolor{color}{...}" if "color" in m.group(1) else "remove it"
        doc.add(no, "M08", f"GitHub does not render `\\{m.group(1)}`: {hint}")


class Doc:
    """The parts of one markdown file that the checks need."""

    def __init__(self, path, text):
        self.path = path
        self.lines = text.split("\n")
        self.findings = []      # (line, code, level, message)
        self.headings = []      # (line, level, text)
        self.math = []          # dict(line, tex, display)
        self.links = []         # (line, text, target)
        self.anchors = set()

    def add(self, line, code, message, level="E"):
        self.findings.append((line, code, level, message))


def split_inline(line):
    """Returns (masked, spans). spans = list of (kind, start, end, content); kind is 'code' or 'math'.

    `masked` has the length of `line`. Code and math characters are replaced, so that a later
    regular expression for emphasis or links cannot match inside them.
    """
    spans, problems = [], []
    out = list(line)
    i, n = 0, len(line)
    while i < n:
        c = line[i]
        if c == "\\" and i + 1 < n and line[i + 1] != "`":
            i += 2
            continue
        if c == "$":
            if i + 1 < n and line[i + 1] == "`" and not (i + 2 < n and line[i + 2] == "`"):
                close = line.find("`", i + 2)
                if close != -1 and close + 1 < n and line[close + 1] == "$":
                    spans.append(("math", i, close + 2, line[i + 2:close]))
                    for k in range(i, close + 2):
                        out[k] = MATH_MASK
                    i = close + 2
                    continue
            problems.append(("dollar", i))
            i += 1
            continue
        if c == "`":
            j = i
            while j < n and line[j] == "`":
                j += 1
            ticks = j - i
            k, close = j, -1
            while k < n:
                if line[k] == "`":
                    m = k
                    while m < n and line[m] == "`":
                        m += 1
                    if m - k == ticks:
                        close = k
                        break
                    k = m
                else:
                    k += 1
            if close == -1:
                problems.append(("unclosed", i))
                i = j
                continue
            spans.append(("code", i, close + ticks, line[j:close]))
            for k in range(i, close + ticks):
                out[k] = CODE_MASK
            i = close + ticks
            continue
        i += 1
    return "".join(out), spans, problems


def plain_heading(text):
    return re.sub(r"\s+#+\s*$", "", text).strip()


def slug_github(text):
    s = text.strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")


def slug_vscode(text):
    s = re.sub(r"\s+", "-", text.strip().lower())
    s = re.sub(r"[\]\[!/'\"#$%&()*+,.:;<=>?@\\^{|}~`]", "", s)
    return re.sub(r"^-+|-+$", "", s)


def check_inline_math(doc, no, line, masked, start, end, tex, is_heading):
    prev = line[start - 1] if start > 0 else None
    nxt = line[end] if end < len(line) else None
    if prev is not None and prev not in PREV_OK:
        if prev in "*_~":
            doc.add(no, "M04", f"math directly after `{prev}`: do not put math in bold or italic text")
        else:
            doc.add(no, "M02", f"put a space or `(` before the math; found `{prev}` before $`{tex}`$")
    if nxt is not None and nxt not in NEXT_OK:
        if nxt in "*_~":
            doc.add(no, "M04", f"math directly before `{nxt}`: do not put math in bold or italic text")
        else:
            doc.add(no, "M02", f"put a space or punctuation after the math; found `{nxt}` after $`{tex}`$")
    if not tex.strip():
        doc.add(no, "M03", "empty inline math")
    if tex != tex.strip():
        doc.add(no, "M03", f"remove the space at the start or the end of $`{tex}`$")
    for ch, fix in (("|", r"\mid, \vert or \lVert ... \rVert"), ("<", r"\lt or \le"),
                    (">", r"\gt or \ge"), ("&", "a display block"), ("$", "USD"), ("~", r"\sim")):
        if ch in tex:
            doc.add(no, "M03", f"`{ch}` in inline math $`{tex}`$: write {fix}")
    if re.search(r"[^\x20-\x7e]", tex):
        doc.add(no, "M03", f"non-ASCII character in inline math $`{tex}`$: write the LaTeX command")
    if "\\\\" in tex:
        doc.add(no, "M07", f"line break in inline math $`{tex}`$: use a display block")
    if is_heading:
        doc.add(no, "M04", "math in a heading: move it to the text below the heading")
    if re.search(r"<[A-Za-z][^>]*>", masked[:start]):
        doc.add(no, "M04", "math after an HTML tag on the same line does not render in VS Code")
    check_github_macros(doc, no, tex)
    doc.math.append({"line": no, "tex": tex, "display": False})


def check_emphasis_and_links(doc, no, line, masked):
    patterns = (
        r"\*\*(?=\S)(.+?)(?<=\S)\*\*",
        r"(?<![*\w\\])\*(?![*\s])(.+?)(?<![*\s\\])\*(?![*\w])",
        r"(?<![\w\\])__(?=\S)(.+?)(?<=\S)__(?!\w)",
        r"(?<![\w\\_])_(?![_\s])(.+?)(?<![_\s\\])_(?![\w_])",
    )
    for pat in patterns:
        for m in re.finditer(pat, masked):
            if MATH_MASK in m.group(1):
                doc.add(no, "M04", "math inside bold or italic text does not render on GitHub: move it outside")
                break
    for m in LINK.finditer(masked):
        if MATH_MASK in m.group(2):
            doc.add(no, "M04", "math inside link text does not render on GitHub")
        target = line[m.start(3):m.end(3)]
        doc.links.append((no, m.group(2), target))


def scan(path, text):
    doc = Doc(path, text)
    lines = doc.lines
    fence = None                 # (char, length, info, start line, is_math, raw_ok)
    math_lines = []
    in_comment = False
    details_depth = 0
    table_cells = None
    prev_blank = True
    frontmatter = bool(lines) and lines[0].strip() == "---"
    for idx, line in enumerate(lines):
        no = idx + 1
        if frontmatter:
            if idx > 0 and line.strip() == "---":
                frontmatter = False
            continue
        body = re.sub(r"^(\s*>)*\s*", "", line)
        if fence is None:
            m = re.match(r"^(`{3,}|~{3,})\s*([^`]*)$", body)
            if m and not in_comment:
                info = m.group(2).strip().lower()
                is_math = info == "math"
                if is_math:
                    if line.rstrip() != "```math":
                        doc.add(no, "M05", "a display math block must start in column 0 with exactly ```math "
                                           "(not in a list, not in a quote)")
                    if not prev_blank:
                        doc.add(no, "M05", "put an empty line before the display math block")
                    if details_depth > 0:
                        doc.add(no, "M05", "display math inside <details> does not render on GitHub")
                fence = (m.group(1)[0], len(m.group(1)), info, no, is_math)
                math_lines = []
                table_cells = None
                prev_blank = False
                continue
        else:
            m = re.match(r"^(`{3,}|~{3,})\s*$", body)
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= fence[1]:
                if fence[4]:
                    finish_display(doc, fence[3], no, math_lines, line, lines, idx)
                fence = None
                prev_blank = False
                continue
            if fence[4]:
                math_lines.append((no, line))
            continue
        if "<!--" in line and "-->" not in line:
            in_comment = True
        if in_comment:
            if "-->" in line:
                in_comment = False
            prev_blank = False
            continue
        if not line.strip():
            prev_blank = True
            table_cells = None
            continue
        prev_blank = False
        if re.match(r"^\s*<details\b", line):
            details_depth += 1
        if re.match(r"^\s*</details>", line):
            details_depth = max(0, details_depth - 1)
        for m in re.finditer(r"<a\s+(?:id|name)=\"([^\"]+)\"", line):
            doc.anchors.add(m.group(1))
        masked, spans, problems = split_inline(line)
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if re.search(r"\[\^[^\]\s]+\]", masked):
            doc.add(no, "X02", "footnote syntax `[^n]`: write the text in the sentence or in a table")
        for kind, pos in problems:
            if kind == "unclosed":
                doc.add(no, "X01", "a code span does not close on this line")
            elif line[pos:pos + 2] == "$$" or (pos > 0 and line[pos - 1] == "$"):
                if line[pos:pos + 2] == "$$":
                    doc.add(no, "M06", "old math syntax `$$`: use a ```math block in column 0")
            elif re.match(r"\$\d", line[pos:]):
                doc.add(no, "M01", "money with a dollar sign: write `USD 20` (a `$` starts math)")
            else:
                doc.add(no, "M01", "a `$` that is not a math delimiter: inline math is $`x`$ (dollar, backtick)")
        for kind, start, end, content in spans:
            if kind == "math":
                check_inline_math(doc, no, line, masked, start, end, content, bool(heading))
            else:
                if PSEUDO_MATH.search(content) and not CODE_LIKE.search(content):
                    doc.add(no, "W01", f"code span looks like a formula: `{content[:60]}`", "W")
                if ABS_PATH.search(content):
                    doc.add(no, "L02", f"absolute local path `{content[:80]}`: write a path relative to the note")
        check_emphasis_and_links(doc, no, line, masked)
        text_only = masked.replace(MATH_MASK, " ").replace(CODE_MASK, " ")
        if ABS_PATH.search(text_only):
            doc.add(no, "L02", "absolute local path in the text: write a path relative to the note")
        g = GREEK_OR_MATH.search(text_only)
        if g:
            doc.add(no, "W02", f"math symbol `{g.group(0)}` in plain text: write it as math or as a word", "W")
        if heading:
            htext = plain_heading(heading.group(2))
            doc.headings.append((no, len(heading.group(1)), htext))
            if "`" in htext or "*" in htext or "](" in htext or not HEADING_OK.match(htext):
                doc.add(no, "H01", "a heading takes plain ASCII text only (letters, digits, spaces and . , : ; ( ) / - ' ? & +)")
            elif slug_github(htext) != slug_vscode(htext):
                doc.add(no, "H01", f"GitHub and VS Code give different anchors: "
                                   f"{slug_github(htext)} / {slug_vscode(htext)}")
            table_cells = None
            continue
        if "|" in line:
            cells = len(re.findall(r"(?<!\\)\|", line.strip().strip("|"))) + 1
            if table_cells is None:
                nxt = lines[idx + 1] if idx + 1 < len(lines) else ""
                if TABLE_DELIM.match(nxt) and "|" in nxt:
                    table_cells = cells
            elif cells != table_cells:
                doc.add(no, "T01", f"table row has {cells} cells, the header has {table_cells} "
                                   f"(a `|` in a cell must be `\\|`)")
        else:
            table_cells = None
            if len(line) > 220 and "http" not in line and not line.lstrip().startswith(("|", "<")):
                doc.add(no, "W03", f"text line has {len(line)} characters: break it after a sentence", "W")
    if fence is not None:
        code = "M05" if fence[4] else "X01"
        doc.add(fence[3], code, "this fenced block does not close")
    return doc


def finish_display(doc, start, end, math_lines, close_line, lines, close_idx):
    if close_line.rstrip() != "```":
        doc.add(end, "M05", "close the display math block with ``` in column 0")
    nxt = lines[close_idx + 1] if close_idx + 1 < len(lines) else ""
    if nxt.strip():
        doc.add(end, "M05", "put an empty line after the display math block")
    tex = "\n".join(l for _, l in math_lines)
    if not tex.strip():
        doc.add(start, "M05", "empty display math block")
        return
    depth = 0
    for no, l in math_lines:
        if l.rstrip().endswith("\\"):
            doc.add(no, "M07", "a math line must not end with a backslash: put `\\\\` at the start of the next line")
        if re.search(r"[^\x20-\x7e\t]", l):
            doc.add(no, "M03", "non-ASCII character in display math: write the LaTeX command")
        if "$" in l:
            doc.add(no, "M03", "`$` in display math")
        for tok in re.finditer(r"\\begin\{|\\end\{|\\\\", l):
            if tok.group(0) == "\\begin{":
                depth += 1
            elif tok.group(0) == "\\end{":
                depth -= 1
            elif depth <= 0:
                doc.add(no, "M07", "`\\\\` outside an environment gives no line break on GitHub: "
                                   "use \\begin{aligned} ... \\end{aligned}")
        check_github_macros(doc, no, l)
    doc.math.append({"line": start, "tex": tex, "display": True})


def anchors_of(doc):
    seen, out = {}, []
    for no, level, text in doc.headings:
        slug = slug_github(text)
        if slug in seen:
            doc.add(no, "H02", f"heading anchor `{slug}` exists already (line {seen[slug]}): change one heading")
        else:
            seen[slug] = no
        out.append((no, level, text, slug))
    return out


def build_toc(doc, depth=3):
    rows = []
    for no, level, text, slug in anchors_of(doc):
        if 2 <= level <= depth and text != "Contents":
            rows.append("  " * (level - 2) + f"- [{text}](#{slug})")
    return [TOC_START, ""] + rows + ["", TOC_END]


def toc_block(lines):
    try:
        a = lines.index(TOC_START)
        b = lines.index(TOC_END)
    except ValueError:
        return None
    return (a, b) if a < b else None


def check_links(doc, cache, base_dir=None, part=False):
    own = {slug_github(t) for _, _, t in doc.headings} | doc.anchors
    # Resolve links along the path as written, not along symbolic links: a folder of the
    # repository (sim/) can be a symbolic link to a place outside it, but GitHub sees a plain folder.
    base = pathlib.Path(os.path.abspath(base_dir if base_dir else os.path.dirname(os.path.abspath(doc.path))))
    for no, _text, target in doc.links:
        if re.match(r"^(https?:|mailto:)", target):
            continue
        if target.startswith("/"):
            doc.add(no, "L02", f"absolute link target `{target}`: write a path relative to the note")
            continue
        path_part, _, frag = target.partition("#")
        if not path_part:
            if frag and frag not in own and not part:
                doc.add(no, "L01", f"anchor `#{frag}` does not exist in this file")
            continue
        dest = pathlib.Path(os.path.normpath(base / path_part))
        if not dest.exists():
            doc.add(no, "L01", f"link target `{path_part}` does not exist")
            continue
        if frag and dest.suffix == ".md":
            if dest not in cache:
                other = scan(str(dest), dest.read_text(encoding="utf-8"))
                cache[dest] = {slug_github(t) for _, _, t in other.headings} | other.anchors
            if frag not in cache[dest]:
                doc.add(no, "L01", f"anchor `#{frag}` does not exist in `{path_part}`")


def parse_math(docs, require):
    items = []
    for di, doc in enumerate(docs):
        for mi, m in enumerate(doc.math):
            items.append({"id": f"{di}:{mi}", "tex": m["tex"], "display": m["display"]})
    if not items:
        return None
    helper = pathlib.Path(__file__).resolve().with_name("notes_mathparse.cjs")
    try:
        proc = subprocess.run(["node", str(helper)], input=json.dumps(items), capture_output=True,
                              text=True, timeout=600, check=True)
        data = json.loads(proc.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as err:
        level = "E" if require else "W"
        docs[0].add(0, "W04", f"the parse check did not run: {str(err)[:200]}", level)
        return None
    for name, engine in data["engines"].items():
        if engine is None:
            docs[0].add(0, "W04", f"{name} not found: set NOTES_NODE_PATH to a node_modules directory",
                        "E" if require else "W")
    for res in data["results"]:
        di, mi = (int(x) for x in res["id"].split(":"))
        m = docs[di].math[mi]
        short = m["tex"].replace("\n", " ")[:70]
        for engine, code in (("katex", "P01"), ("mathjax", "P02")):
            err = res[engine]
            if err and err != "skipped":
                docs[di].add(m["line"], code, f"{engine}: {err} | math: {short}")
    return data["engines"]


def cmd_check(args):
    docs, cache = [], {}
    for path in args.files:
        try:
            text = pathlib.Path(path).read_text(encoding="utf-8")
        except OSError as err:
            print(f"{path}: cannot read: {err}", file=sys.stderr)
            return 2
        doc = scan(path, text)
        anchors_of(doc)
        check_links(doc, cache, args.base, args.profile == "part")
        if args.profile == "note" and pathlib.Path(path).name != "README.md":
            h1 = [h for h in doc.headings if h[1] == 1]
            if len(h1) != 1 or not doc.lines or not doc.lines[0].startswith("# "):
                doc.add(1, "S01", "a note starts with one `# Title` line and has no other level-1 heading")
            block = toc_block(doc.lines)
            if block is None:
                doc.add(1, "S01", f"contents block missing: add `{TOC_START}` and `{TOC_END}` lines")
            elif doc.lines[block[0]:block[1] + 1] != build_toc(doc):
                doc.add(block[0] + 1, "S01", "contents block is not up to date: run `notes_check.py toc`")
        docs.append(doc)
    engines = None if args.no_parse else parse_math(docs, args.require_parse)
    errors = warnings = 0
    for doc in docs:
        for no, code, level, msg in sorted(doc.findings):
            if level == "W":
                warnings += 1
                if args.quiet_warnings:
                    continue
            else:
                errors += 1
            print(f"{doc.path}:{no}: [{code}] {msg}")
    n_inline = sum(1 for d in docs for m in d.math if not m["display"])
    n_display = sum(1 for d in docs for m in d.math if m["display"])
    eng = ", ".join(v for v in (engines or {}).values() if v) or "no parser"
    print(f"{len(docs)} file(s), {n_inline} inline math, {n_display} display math, parsed with {eng}: "
          f"{errors} error(s), {warnings} warning(s)", file=sys.stderr)
    return 1 if errors else 0


def cmd_toc(args):
    status = 0
    for path in args.files:
        p = pathlib.Path(path)
        doc = scan(path, p.read_text(encoding="utf-8"))
        block = toc_block(doc.lines)
        if block is None:
            print(f"{path}: no `{TOC_START}` / `{TOC_END}` lines", file=sys.stderr)
            status = 1
            continue
        new = doc.lines[:block[0]] + build_toc(doc) + doc.lines[block[1] + 1:]
        if new != doc.lines:
            p.write_text("\n".join(new), encoding="utf-8")
            print(f"{path}: contents block written again")
    return status


def cmd_slugs(args):
    for path in args.files:
        doc = scan(path, pathlib.Path(path).read_text(encoding="utf-8"))
        for no, level, text, slug in anchors_of(doc):
            print(f"{path}:{no}: {'#' * level} {text}  ->  #{slug}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="lint the math, the headings, the links and the tables")
    c.add_argument("files", nargs="+")
    c.add_argument("--profile", choices=("note", "part"), default="note")
    c.add_argument("--base", default=None, help="directory that relative links start from (default: the file's directory)")
    c.add_argument("--no-parse", action="store_true", help="do not run KaTeX and MathJax")
    c.add_argument("--require-parse", action="store_true", help="a parser that is not found is an error")
    c.add_argument("--quiet-warnings", action="store_true", help="count the warnings but do not print them")
    c.set_defaults(func=cmd_check)
    t = sub.add_parser("toc", help="write the contents block between the toc markers")
    t.add_argument("files", nargs="+")
    t.set_defaults(func=cmd_toc)
    s = sub.add_parser("slugs", help="print the anchor of each heading")
    s.add_argument("files", nargs="+")
    s.set_defaults(func=cmd_slugs)
    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
