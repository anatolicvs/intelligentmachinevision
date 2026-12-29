"""Write, check and publish the book.

  ./book setup                           install the Python environment (once)
  ./book list                            show all chapters
  ./book new perception "Stereo vision"  start a new chapter from the template
  ./book edit perception/09              open a chapter in the browser and change it
  ./book check perception/09             run a chapter and its tests
  ./book preview [perception/09 ...]     look at the web site on this computer
  ./book kaggle perception/09            write the Kaggle copy of a chapter
  ./book update                          refresh the recall cards, the measured results and the C++ labs
  ./book versions                        show newer versions and known weaknesses of the pinned programs
  ./book lock                            pin the programs of the chapter pages, the country list and the VPN lists again
  ./book deploy                          test everything and publish the web site
"""
import argparse
import functools
import getpass
import http.server
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import chapters

BOOK = chapters.BOOK
ROOT = BOOK.parent
SITE_ADDRESS = "https://intelligentmachinevision.xyz"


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
    print(f"Wrote {file.relative_to(BOOK)}\n\nNext:\n  ./book edit {short}\n  ./book check {short}\n  ./book preview {short}")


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


def build(out: pathlib.Path, *options) -> list:
    if not (BOOK / "deploy" / "build_site.py").is_file():
        sys.exit("This copy of the book has no web site kit. Use ./book edit to see a chapter.")
    return [sys.executable, BOOK / "deploy" / "build_site.py", "--out", out, "--jobs", min(12, os.cpu_count() or 1), *options]


def newest(files) -> float:
    return max((f.stat().st_mtime for f in files), default=0.0)


def preview(args) -> None:
    """Serve the site. Save a chapter, a text or a style, then reload the page to see the change."""
    out = pathlib.Path(tempfile.mkdtemp(prefix="book_"))
    shown = [find(c) for c in args.chapters]
    names = [f"{c.area}/{c.stem}" for c in shown]
    seen = {}

    def refresh() -> None:
        files = {"chapters": [ROOT / c.path for c in shown],
                 "pages": [f for d in ("content", "deploy/style") for f in (BOOK / d).iterdir()]}
        now = {kind: newest(paths) for kind, paths in files.items()}
        if now != seen:
            seen.update(now)
            subprocess.run([str(c) for c in build(out, "--only", *names)])

    class Pages(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            if self.path.split("?")[0].endswith(("/", ".html")):
                refresh()
            super().do_GET()

        def guess_type(self, path):      # a program of a widget library has the name "+esm", without an ending
            return "text/javascript" if str(path).endswith(("+esm", ".mjs")) else super().guess_type(path)

        def log_message(self, *_):
            pass

    refresh()
    print(f"\nOpen http://localhost:{args.port}  (stop with Ctrl+C)")
    if not names:
        print("Name a chapter to see its page too: ./book preview perception/01")
    try:
        http.server.ThreadingHTTPServer(("127.0.0.1", args.port), functools.partial(Pages, directory=out)).serve_forever()
    except KeyboardInterrupt:
        shutil.rmtree(out)


def update(args) -> None:
    run(sys.executable, "recall/build_deck.py")
    run(sys.executable, "evidence/collect.py")
    run(sys.executable, "cpp/build_labs.py")
    print("Done. See the changes with: git diff --stat")


def versions(args) -> None:
    run(sys.executable, "deploy/versions.py")


def lock(args) -> None:
    run(sys.executable, "deploy/runtime.py", "lock")
    run(sys.executable, "deploy/countries.py", "lock")
    run(sys.executable, "deploy/vpn.py", "lock")
    print("Next: ./book preview to look at a chapter, then commit the lock files in deploy/.")


def kaggle(args) -> None:
    c = find(args.chapter)
    stage = ["--public", "--stage", args.stage.resolve()] if args.stage else []
    run(sys.executable, "kaggle/build_kaggle.py", *stage, f"{c.area}/{c.stem}")


def private_words() -> list[str]:
    """Words of this computer that must not reach the web: the user name, the home folder and the data folder."""
    return [w for w in {getpass.getuser(), str(pathlib.Path.home()), os.environ.get("IMV_DATA", ""), os.uname().nodename} if len(w) > 3]


def deploy(args) -> None:
    kit = BOOK / "deploy"
    if subprocess.run(["git", "status", "--porcelain", "."], capture_output=True, text=True, cwd=BOOK).stdout.strip():
        sys.exit("Commit your changes in interactive_math/ first. The site shows the last commit.")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=BOOK).stdout.strip()
    with tempfile.TemporaryDirectory(prefix="book_") as tmp:
        site = pathlib.Path(tmp) / "site"
        print("1/4 Build all chapters")
        run(*build(site, "--build-sha", commit), stdout=subprocess.DEVNULL)
        print("2/4 Look for private words")
        for word in private_words():
            hits = subprocess.run(["grep", "-rlF", "--exclude=*.gz", word, site], capture_output=True, text=True).stdout.split()
            if hits:
                sys.exit(f"'{word}' is in {len(hits)} pages, for example {hits[0]}")
        print("3/4 Test the pages in a browser (about 5 minutes)")
        run(sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", kit / "tests", env={**os.environ, "IM_SITE": str(site)})
        if args.test:
            return print("All tests pass. Nothing was published.")
        print("4/4 Publish")
        copy = pathlib.Path(tmp) / "source"
        copy.mkdir()
        subprocess.run("git archive HEAD . | tar x -C " + str(copy), shell=True, cwd=BOOK, check=True)
        (copy / "deploy" / "commit").write_text(commit + "\n")      # the page and version.json name the commit
        settings = dict(line.removeprefix("export ").strip().split("=", 1)
                        for line in (kit / "config.env").read_text().splitlines() if line.startswith("export "))
        run("bash", copy / "deploy" / "deploy.sh", env={**os.environ, **settings})
    print(f"Published. Look at {SITE_ADDRESS}")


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
    p = command("preview", preview)
    p.add_argument("chapters", nargs="*")
    p.add_argument("--port", type=int, default=8000)
    p = command("kaggle", kaggle)
    p.add_argument("chapter")
    p.add_argument("--stage", type=pathlib.Path, metavar="FOLDER", help="also write a folder for the upload")
    command("update", update)
    command("versions", versions)
    command("lock", lock)
    command("deploy", deploy).add_argument("--test", action="store_true", help="build and test only")
    args = parser.parse_args()
    if not hasattr(args, "function"):
        return print(__doc__)
    os.chdir(BOOK)
    args.function(args)


if __name__ == "__main__":
    main()
