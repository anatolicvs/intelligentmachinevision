"""Builds the laboratory folder for the public notebooks of reinforcement_learning/.

A public notebook may hold only files of this repository (Apache-2.0). The exercise files, the
environments and the arm model belong to the course repository, and that repository has no license.
Thus a notebook does three steps at run time:

1. It downloads the course repository at one fixed commit (`fetch_course`).
2. It completes three exercise files with the lines of course_fills.json (`apply_fills`).
   Each entry replaces the lines START to END of the course file with our lines.
3. It checks two SHA-256 values for each file: one of the downloaded file, one of the completed file.

The test tests/test_kaggle_notebooks.py proves that each completed file is the same program as the
file of this repository: the two syntax trees are equal. Thus the notebook runs the code that made
the numbers of the repository, and it contains no course file.

Only the standard library. Use in a notebook:

    report = course_fill.build_lab("/tmp/rl_lab", overlay="lesson_src")
    # the laboratory folder is /tmp/rl_lab/reinforcement_learning

Maintenance, when an exercise file of the repository changes (needs the course files):

    python course_fill.py derive COURSE_RL_DIR REPO_RL_DIR      # prints a new course_fills.json
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILLS_FILE = HERE / "course_fills.json"

REPOSITORY = "mees-robot-learning-course/ethz-course-2026"
COMMIT = "2e089e97d84968182c1ffa2e1bc8177530feb6fe"  # 2026-04-12, the newest commit on 2026-12-08
FOLDER = "hw4_reinforcement_learning"
FILLED_FILES = ("exercises/ex2_dqn.py", "exercises/ex3_ppo.py", "exercises/ex4_sac.py")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_fills(path=FILLS_FILE) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def tarball_url(spec: dict) -> str:
    return f"https://codeload.github.com/{spec['repository']}/tar.gz/{spec['commit']}"


def fetch_course(dest, spec: dict | None = None, timeout: float = 180.0) -> Path:
    """Downloads the course repository at the fixed commit. Puts its RL folder at DEST."""
    spec = spec or load_fills()
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "course.tar.gz"
        with urllib.request.urlopen(tarball_url(spec), timeout=timeout) as response, open(archive, "wb") as out:
            shutil.copyfileobj(response, out)
        with tarfile.open(archive) as tar:
            members = []
            for member in tar.getmembers():
                parts = Path(member.name).parts
                inside = len(parts) >= 2 and parts[1] == spec["folder"] and ".." not in parts
                if inside and not member.name.startswith("/") and (member.isfile() or member.isdir()):
                    members.append(member)
            if not members:
                raise RuntimeError(f"the archive has no folder {spec['folder']}")
            top = Path(members[0].name).parts[0]
            try:
                tar.extractall(tmp, members=members, filter="data")
            except TypeError:  # Python older than 3.11.4 has no filter argument
                tar.extractall(tmp, members=members)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(Path(tmp) / top / spec["folder"]), str(dest))
    return dest


def apply_fills(text: str, fills) -> str:
    """Replaces the lines START to END (counted from 1, END included) with the new lines.

    END = START - 1 means: put the new lines before line START and remove nothing.
    """
    lines = text.split("\n")
    for start, end, new in sorted(fills, key=lambda fill: fill[0], reverse=True):
        lines[start - 1:end] = new
    return "\n".join(lines)


def same_program(text_a: str, text_b: str) -> bool:
    """True when the two files have the same syntax tree. Comments and line breaks do not count."""
    return ast.dump(ast.parse(text_a)) == ast.dump(ast.parse(text_b))


def derive_fills(upstream: str, ours: str) -> list:
    """The smallest list of line replacements that makes UPSTREAM the same program as OURS.

    A replacement that only changes the layout of a course line is dropped: the syntax tree
    stays equal without it. Thus the list holds our lines only.
    """
    a, b = upstream.split("\n"), ours.split("\n")
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    hunks = [[i1 + 1, i2, b[j1:j2]] for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag != "equal"]
    if not same_program(apply_fills(upstream, hunks), ours):
        raise ValueError("the line replacements do not give our file")
    kept = list(hunks)
    for hunk in hunks:
        trial = [h for h in kept if h is not hunk]
        try:
            if same_program(apply_fills(upstream, trial), ours):
                kept = trial
        except SyntaxError:
            pass
    for hunk in kept:  # a comment line of the course file is no line of ours: leave it out when the program stays equal
        code_only = [line for line in hunk[2] if line.strip() and not line.strip().startswith("#")]
        trial = [[h[0], h[1], code_only] if h is hunk else h for h in kept]
        try:
            if same_program(apply_fills(upstream, trial), ours):
                hunk[2] = code_only
        except SyntaxError:
            pass
    return kept


def derive_spec(course_dir, repo_dir) -> dict:
    """The content of course_fills.json from the course files and the files of this repository."""
    files = {}
    for name in FILLED_FILES:
        upstream = (Path(course_dir) / name).read_bytes().decode("utf-8")
        ours = (Path(repo_dir) / name).read_bytes().decode("utf-8")
        fills = derive_fills(upstream, ours)
        files[name] = {
            "upstream_sha256": sha256_text(upstream),
            "filled_sha256": sha256_text(apply_fills(upstream, fills)),
            "fills": fills,
        }
    return {"repository": REPOSITORY, "commit": COMMIT, "folder": FOLDER, "files": files}


def fill_file(path: Path, entry: dict) -> dict:
    """Completes one course file in place. Stops when one of the two hashes is wrong."""
    text = path.read_bytes().decode("utf-8")
    if sha256_text(text) != entry["upstream_sha256"]:
        raise RuntimeError(f"{path.name}: the course file is not the file of the fixed commit")
    filled = apply_fills(text, entry["fills"])
    if sha256_text(filled) != entry["filled_sha256"]:
        raise RuntimeError(f"{path.name}: the completed file has a wrong hash")
    ast.parse(filled)
    path.write_bytes(filled.encode("utf-8"))
    return {"file": path.name, "course_lines": text.count("\n") + 1,
            "replacements": len(entry["fills"]), "our_lines": sum(len(new) for _, _, new in entry["fills"])}


def build_lab(lab_root, overlay=None, course=None, spec: dict | None = None,
              skip=("reinforcement_learning/kaggle/",)) -> list:
    """Course folder + completed exercises + our files. Returns one report row for each completed file.

    lab_root gets the layout of the repository: lab_root/reinforcement_learning is the laboratory folder.
    overlay  folder with our files in the layout of the repository. They are copied over lab_root.
    course   a local copy of the course RL folder. Default: download the fixed commit.
    skip     path prefixes of OVERLAY that stay out of lab_root.
    """
    spec = spec or load_fills()
    lab = Path(lab_root) / "reinforcement_learning"
    if course is None:
        fetch_course(lab, spec)
    else:
        if lab.exists():
            shutil.rmtree(lab)
        shutil.copytree(course, lab)
    report = [fill_file(lab / name, entry) for name, entry in spec["files"].items()]
    if overlay is not None:
        overlay = Path(overlay)
        for source in sorted(overlay.rglob("*")):
            relative = source.relative_to(overlay)
            if source.is_file() and not relative.as_posix().startswith(tuple(skip)):
                target = Path(lab_root) / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
    return report


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 3 and argv[0] == "derive":
        print(json.dumps(derive_spec(argv[1], argv[2]), indent=1))
        return 0
    if len(argv) >= 2 and argv[0] == "build":
        for row in build_lab(argv[1], overlay=argv[2] if len(argv) > 2 else None):
            print(row)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
