"""Write and check the book.

  ./book setup                           install the Python environment (once)
  ./book list                            show all chapters
  ./book new perception "Stereo vision"  start a new chapter from the template
  ./book edit perception/09              open a chapter in the browser and change it
  ./book check perception/09             run a chapter and its tests
  ./book kaggle perception/09            write the Kaggle copy of a chapter
  ./book update                          refresh the recall cards, the measured results and the C++ labs
"""
import argparse
import os
import pathlib
import re
import subprocess
import sys

import chapters

BOOK = chapters.BOOK
ROOT = BOOK.parent


def run(*command, **options) -> None:
    """Run a program and stop with its exit status when it fails."""
    result = subprocess.run([str(c) for c in command], **options)
    if result.returncode:
        sys.exit(result.returncode)


def find(name: str) -> chapters.Chapter:
    """The chapter of 'perception/09', 'perception/09_stereo_vision' or a file path."""
    wanted = "/".join(pathlib.PurePath(name).with_suffix("").parts[-2:])
    hits = [c for c in chapters.all_chapters() if f"{c.area}/{c.stem}" == wanted or f"{c.area}/{c.stem[:2]}" == wanted]
    if len(hits) != 1:
        sys.exit(f"No single chapter has the name {name}. See ./book list")
    return hits[0]


def show(args) -> None:
    for area, items in chapters.by_area():
        print(f"\n{area['name']}")
        for c in items:
            print(f"  {c.area}/{c.stem[:2]}  {c.title}")


def new(args) -> None:
    folders = [a["folder"] for a in chapters.content("site")["area"]]
    if args.area not in folders:
        sys.exit(f"Unknown area {args.area}. Use one of: {', '.join(folders)}\n"
                 "For a new area, add an [[area]] block to content/site.toml first.")
    folder = BOOK / args.area
    folder.mkdir(exist_ok=True)
    number = 1 + max((int(f.name[:2]) for f in folder.glob("[0-9][0-9]_*.py")), default=0)
    name = re.sub(r"[^a-z0-9]+", "_", args.title.lower()).strip("_")
    file = folder / f"{number:02d}_{name}.py"
    file.write_text((BOOK / "content" / "chapter_template.py").read_text().replace("CHAPTER TITLE", args.title))
    short = f"{args.area}/{number:02d}"
    print(f"Wrote {file.relative_to(BOOK)}\n\nNext:\n  ./book edit {short}\n  ./book check {short}")


def edit(args) -> None:
    run("marimo", "edit", "--no-sandbox", ROOT / find(args.chapter).path)


def check(args) -> None:
    names = [ROOT / find(c).path for c in args.chapters] or [ROOT / c.path for c in chapters.all_chapters()]
    if args.full:
        run(sys.executable, "check.py", "--drag", *names)
    run("marimo", "check", *names)
    run(sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *names)
    for name in names:
        run(sys.executable, name, stdout=subprocess.DEVNULL)
    print("All good.")


def update(args) -> None:
    run(sys.executable, "recall/build_deck.py")
    run(sys.executable, "evidence/collect.py")
    run(sys.executable, "cpp/build_labs.py")
    print("Done. See the changes with: git diff --stat")


def kaggle(args) -> None:
    c = find(args.chapter)
    stage = ["--public", "--stage", args.stage.resolve()] if args.stage else []
    run(sys.executable, "kaggle/build_kaggle.py", *stage, f"{c.area}/{c.stem}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="./book", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, usage=argparse.SUPPRESS)
    commands = parser.add_subparsers(metavar="")
    def command(name, function):
        p = commands.add_parser(name)
        p.set_defaults(function=function)
        return p
    command("list", show)
    p = command("new", new)
    p.add_argument("area")
    p.add_argument("title")
    command("edit", edit).add_argument("chapter")
    p = command("check", check)
    p.add_argument("chapters", nargs="*")
    p.add_argument("--full", action="store_true", help="also the style rules and the drag test in a browser")
    p = command("kaggle", kaggle)
    p.add_argument("chapter")
    p.add_argument("--stage", type=pathlib.Path, metavar="FOLDER", help="also write a folder for the upload")
    command("update", update)
    args = parser.parse_args()
    if not hasattr(args, "function"):
        return print(__doc__)
    os.chdir(BOOK)
    args.function(args)


if __name__ == "__main__":
    main()
