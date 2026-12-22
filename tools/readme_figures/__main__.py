# SPDX-License-Identifier: Apache-2.0
"""Build, check and place the flow charts of the Markdown documents.

Run from the repository root:

    python -m tools.readme_figures all                 # write every SVG and PNG
    python -m tools.readme_figures all --area guides   # one area (or --slug SLUG ...)
    python -m tools.readme_figures --check             # SVG files current, PNG present, linked, clean layout
    python -m tools.readme_figures lint --slug SLUG    # layout problems of one figure
    python -m tools.readme_figures draft FILE.md       # a draft Entry for each Mermaid block of a file
    python -m tools.readme_figures embed SLUG --block N   # put figure SLUG in place of Mermaid block N
    python -m tools.readme_figures mermaid [PATH ...]  # Mermaid blocks left in the Markdown files
    python -m tools.readme_figures list

The PNG needs `rsvg-convert` (librsvg). The layout check measures text with Pillow and DejaVu Sans.
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.readme_figures import lint, mermaid, registry  # noqa: E402
from tools.readme_figures.core import PNG_SCALE, Entry, display_width, snippet  # noqa: E402
from tools.readme_figures.render import render  # noqa: E402


def _select(found: dict, areas: list[str] | None, slugs: list[str] | None) -> list[tuple[str, Entry]]:
    out = []
    for area, entries in found.items():
        if areas and area not in areas:
            continue
        for e in entries:
            if slugs and e.slug not in slugs:
                continue
            out.append((area, e))
    if slugs:
        missing = set(slugs) - {e.slug for _, e in out}
        if missing:
            raise SystemExit(f"unknown slug: {', '.join(sorted(missing))}")
    return out


def write(e: Entry, png: bool = True) -> bool:
    """Write the SVG (and the PNG when the SVG changed or the PNG is missing). True if a file changed."""
    svg_text = render(e.fig, e.loops)
    svg, pngp = e.base.with_suffix(".svg"), e.base.with_suffix(".png")
    svg.parent.mkdir(parents=True, exist_ok=True)
    changed = not svg.exists() or svg.read_text(encoding="utf-8") != svg_text
    if changed:
        svg.write_text(svg_text, encoding="utf-8")
    if png and (changed or not pngp.exists()):
        tool = shutil.which("rsvg-convert")
        if tool is None:
            raise SystemExit("rsvg-convert not found: install librsvg, or use --no-png")
        subprocess.run([tool, "-z", str(PNG_SCALE), "-o", str(pngp), str(svg)], check=True)
        changed = True
    return changed


def check(selected) -> list[str]:
    probs = []
    for area, e in selected:
        svg_text = render(e.fig, e.loops)
        svg, pngp = e.base.with_suffix(".svg"), e.base.with_suffix(".png")
        rel = svg.relative_to(ROOT)
        if not svg.exists():
            probs.append(f"{e.slug}: {rel} missing")
        elif svg.read_text(encoding="utf-8") != svg_text:
            probs.append(f"{e.slug}: {rel} differs from a fresh render (run: python -m tools.readme_figures all --slug {e.slug})")
        if not pngp.exists():
            probs.append(f"{e.slug}: {pngp.relative_to(ROOT)} missing")
        doc = ROOT / e.doc
        if not doc.exists():
            probs.append(f"{e.slug}: document {e.doc} missing")
        elif e.rel_png() not in doc.read_text(encoding="utf-8") and e.rel_png().replace(".png", ".svg") not in doc.read_text(encoding="utf-8"):
            probs.append(f"{e.slug}: {e.doc} does not show {e.rel_png()}")
        else:
            import re
            want = display_width(svg_text)
            for m in re.finditer(r'<img src="' + re.escape(e.rel_png()) + r'"[^>]*?width="(\d+)"', doc.read_text(encoding="utf-8")):
                if int(m.group(1)) != want:
                    probs.append(f"{e.slug}: {e.doc} shows it {m.group(1)} px wide, the registry rule gives {want} px")
        for p in lint.check(svg_text) + lint.check_spec(e.fig, e.loops):
            probs.append(f"{e.slug}: {p}")
        for field in (e.fig.title, e.fig.desc, e.caption):
            if "\u2014" in field:
                probs.append(f"{e.slug}: em dash in the text")
    return probs


def embed(e: Entry, block: int) -> None:
    doc = ROOT / e.doc
    text = doc.read_text(encoding="utf-8")
    blks = mermaid.blocks(text)
    if block >= len(blks):
        raise SystemExit(f"{e.doc} has {len(blks)} Mermaid blocks; block {block} does not exist")
    svg = e.base.with_suffix(".svg")
    if not svg.exists():
        write(e)
    new = snippet(e, svg.read_text(encoding="utf-8"), blks[block].indent)
    doc.write_text(mermaid.replace_block(text, block, new), encoding="utf-8")
    print(f"{e.doc}: Mermaid block {block} (line {blks[block].start + 1}) -> {e.rel_png()}")


def left(paths: list[str]) -> list[tuple[str, int, int, str]]:
    """(file, block, line, kind) of each Mermaid block in tracked or new Markdown files."""
    if paths:
        files = []
        for p in paths:
            pp = ROOT / p
            files += [str(f.relative_to(ROOT)) for f in (sorted(pp.rglob("*.md")) if pp.is_dir() else [pp])]
    else:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-co", "--exclude-standard", "--", "*.md"],
                             capture_output=True, text=True, check=True).stdout
        files = sorted(set(out.split()))
    found = []
    for f in files:
        p = ROOT / f
        if not p.is_file():
            continue
        for k, b in enumerate(mermaid.blocks(p.read_text(encoding="utf-8", errors="replace"))):
            found.append((f, k, b.start + 1, b.kind))
    return found


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--check":
        argv[0] = "check"
    ap = argparse.ArgumentParser(prog="python -m tools.readme_figures", description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["all", "check", "lint", "draft", "embed", "mermaid", "list"])
    ap.add_argument("paths", nargs="*", help="draft: one Markdown file; embed: one slug; mermaid: files or folders")
    ap.add_argument("--area", action="append")
    ap.add_argument("--slug", action="append")
    ap.add_argument("--block", type=int)
    ap.add_argument("--no-png", action="store_true")
    a = ap.parse_args(argv)

    if a.command == "draft":
        text = (ROOT / a.paths[0]).read_text(encoding="utf-8")
        for k, b in enumerate(mermaid.blocks(text)):
            if a.block is not None and k != a.block:
                continue
            print(f"# --- {a.paths[0]} Mermaid block {k} (line {b.start + 1}): {b.kind}")
            if b.kind in ("flowchart", "graph"):
                print(mermaid.draft(b.text, slug=f"SLUG{k}", doc=a.paths[0]))
            else:
                for src, dst, msg in mermaid.parse_arrows(b.text):
                    print(f"#   {src} -> {dst}: {msg}")
        return 0
    if a.command == "mermaid":
        rows = left(a.paths)
        for f, k, line, kind in rows:
            print(f"{f}:{line}: block {k} {kind}")
        print(f"{len(rows)} Mermaid blocks in {len({r[0] for r in rows})} files", file=sys.stderr)
        return 0

    found = registry.load()
    if a.command == "list":
        for area, e in _select(found, a.area, a.slug):
            print(f"{area:28s} {e.slug:36s} {e.doc}")
        return 0
    if a.command == "embed":
        slug = a.paths[0] if a.paths else (a.slug or [None])[0]
        if slug is None or a.block is None:
            ap.error("embed needs a slug and --block N")
        [(_, e)] = _select(found, None, [slug])
        embed(e, a.block)
        return 0
    selected = _select(found, a.area, a.slug)
    if a.command == "all":
        n = sum(write(e, not a.no_png) for _, e in selected)
        print(f"{len(selected)} figures, {n} written", file=sys.stderr)
        return 0
    if a.command == "lint":
        bad = 0
        for _, e in selected:
            probs = lint.check(render(e.fig, e.loops)) + lint.check_spec(e.fig, e.loops)
            bad += bool(probs)
            for p in probs:
                print(f"{e.slug}: {p}")
        print(f"{len(selected)} figures, {bad} with layout problems", file=sys.stderr)
        return 1 if bad else 0
    probs = [f"load error: {err}" for err in registry.ERRORS] + check(selected)
    for p in probs:
        print(p)
    print(f"{len(selected)} figures checked, {len(probs)} problems", file=sys.stderr)
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
