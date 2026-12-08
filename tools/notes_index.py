#!/usr/bin/env python3
"""Build the index tables of sim/research_notes/README.md from the notes.

Usage (from the repository root):
  python3 tools/notes_index.py            # write the tables into README.md
  python3 tools/notes_index.py --check    # exit status 1 if README.md is not up to date

Each note starts with a one-line block quote below its title: the question that the note answers.
Each note has a header table (Topic, Read this when, Search words) and the tables `### Words`,
`### Abbreviations` below `## Words and symbols`. This script reads these tables from every note.
It writes three tables between the marker lines of README.md:

  <!-- index:notes:start --> ... <!-- index:notes:end -->     one row for each note
  <!-- index:terms:start --> ... <!-- index:terms:end -->     each term, with the notes that explain it
  <!-- index:abbr:start -->  ... <!-- index:abbr:end -->      each abbreviation, with its full form
"""

import argparse
import pathlib
import re
import sys

NOTES_DIR = pathlib.Path(__file__).resolve().parents[1] / "sim" / "research_notes"
README = NOTES_DIR / "README.md"


def cells(row):
    """Returns the cells of a markdown table row. A `\\|` stays inside its cell."""
    parts = re.split(r"(?<!\\)\|", row.strip().strip("|"))
    return [p.strip() for p in parts]


def tables_below(lines, heading_pattern):
    """Returns the rows (lists of cells) of the first table below the first matching heading."""
    start = next((i for i, l in enumerate(lines) if re.match(heading_pattern, l)), None)
    if start is None:
        return []
    rows = []
    for l in lines[start + 1:]:
        if l.startswith("#"):
            break
        if l.lstrip().startswith("|"):
            rows.append(cells(l))
        elif rows:
            break
    return [r for r in rows[2:] if r and r[0]] if len(rows) > 2 else []


def plain(text):
    """Removes bold marks and link syntax, keeps the link text."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return text.replace("**", "").strip()


def first_link(text):
    m = re.search(r"\]\(([^)]+)\)", text)
    return m.group(1) if m else ""


def read_note(path):
    lines = path.read_text(encoding="utf-8").split("\n")
    title = next((l[2:].strip() for l in lines if l.startswith("# ")), path.stem)
    sentence = ""
    for l in lines[:40]:
        # The first block-quote line. Older notes started it with the label "**In one sentence.**".
        m = re.match(r"^>\s*(?:\*\*In one sentence\.\*\*\s*)?(\S.*)$", l)
        if m:
            sentence = m.group(1).strip()
            break
    header = {}
    for l in lines[:60]:
        if l.lstrip().startswith("|"):
            c = cells(l)
            if len(c) >= 2:
                header[plain(c[0]).lower()] = c[1]
    words = []
    for r in tables_below(lines, r"^### Words\s*$"):
        where = first_link(r[2]) if len(r) > 2 else ""
        words.append((plain(r[0]), where))
    abbr = [(plain(r[0]), plain(r[1]) if len(r) > 1 else "") for r in tables_below(lines, r"^### Abbreviations\s*$")]
    return {"file": path.name, "title": title, "sentence": sentence, "when": header.get("read this when", ""),
            "search": header.get("search words", ""), "words": words, "abbr": abbr}


def short_name(file_name):
    stem = file_name[:-3]
    m = re.match(r"^(\d\d)_", stem)
    if m:
        return "note " + m.group(1)
    m = re.match(r"^lecture_(L\d+)_", stem)
    if m:
        return m.group(1)
    return stem.split("_")[1] if "_" in stem else stem


def build(notes):
    rows = ["| Note | Question it answers | Read this when |", "|---|---|---|"]
    for n in notes:
        # A cell copied from a note can link to a section of that note: point the link into the note file.
        sentence = n["sentence"].replace("](#", f"]({n['file']}#")
        when = n["when"].replace("](#", f"]({n['file']}#")
        rows.append(f"| [{n['title']}]({n['file']}) | {sentence} | {when} |")
    terms = {}
    for n in notes:
        for term, where in n["words"]:
            link = f"[{short_name(n['file'])}]({n['file']}{where if where.startswith('#') else ''})"
            terms.setdefault(term.lower(), (term, []))[1].append(link)
    trows = ["| Term | Explained in |", "|---|---|"]
    for key in sorted(terms):
        term, links = terms[key]
        trows.append(f"| {term} | {', '.join(links)} |")
    def same_meaning_key(full):
        """Equal for spelling variants: case, hyphens, slashes, British and American spelling."""
        k = full.lower()
        for brit, us in (("isation", "ization"), ("ise", "ize"), ("behaviour", "behavior"), ("colour", "color")):
            k = k.replace(brit, us)
        return re.sub(r"[^a-z0-9]", "", k)

    abbrs = {}
    for n in notes:
        for a, full in n["abbr"]:
            entry = abbrs.setdefault(a, {"full": [], "keys": set(), "notes": []})
            if full and same_meaning_key(full) not in entry["keys"]:
                entry["keys"].add(same_meaning_key(full))
                entry["full"].append(full)
            entry["notes"].append(f"[{short_name(n['file'])}]({n['file']})")
    arows = ["| Abbreviation | Full form | Used in |", "|---|---|---|"]
    for a in sorted(abbrs, key=str.lower):
        arows.append(f"| {a} | {' / '.join(abbrs[a]['full'])} | {', '.join(abbrs[a]['notes'])} |")
    return {"notes": rows, "terms": trows, "abbr": arows}


def replace_block(lines, name, block):
    start, end = f"<!-- index:{name}:start -->", f"<!-- index:{name}:end -->"
    try:
        a, b = lines.index(start), lines.index(end)
    except ValueError:
        sys.exit(f"{README}: marker lines for `{name}` are missing")
    return lines[:a + 1] + [""] + block + [""] + lines[b:]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="do not write; exit status 1 if README.md would change")
    args = parser.parse_args()
    notes = [read_note(p) for p in sorted(NOTES_DIR.glob("*.md")) if p.name != "README.md"]
    blocks = build(notes)
    old = README.read_text(encoding="utf-8").split("\n")
    new = old
    for name in ("notes", "terms", "abbr"):
        new = replace_block(new, name, blocks[name])
    if args.check:
        sys.exit(0 if new == old else 1)
    if new != old:
        README.write_text("\n".join(new), encoding="utf-8")
    n_terms, n_abbr = len(blocks["terms"]) - 2, len(blocks["abbr"]) - 2
    print(f"{README.name}: {len(notes)} notes, {n_terms} terms, {n_abbr} abbreviations")


if __name__ == "__main__":
    main()
