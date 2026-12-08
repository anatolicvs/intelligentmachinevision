"""Progress and audit tool of the course part physical_ai/ (ours). Standard library only.

Commands (from the repository root; check.py runs in the pixi environment pora):
  pixi run --frozen -e pora python physical_ai/check.py status                   # open functions of each exercise.py
  pixi run --frozen -e pora python physical_ai/check.py run [--lesson NN]        # test your exercise.py files
  pixi run --frozen -e pora python physical_ai/check.py run --solution --strict  # our solutions, every resource
  pixi run --frozen -e pora python physical_ai/check.py run --solution --gpu     # only the gpu tests
  pixi run --frozen -e pora python physical_ai/check.py show NN [function]       # print our solution
  pixi run --frozen -e pora python physical_ai/check.py figures [--lesson NN]    # run.py: figures, results.json
  pixi run --frozen -e pora python physical_ai/check.py cite [--lesson NN]       # refs.toml against the private copy
  pixi run --frozen -e pora python physical_ai/check.py copycheck [--lesson NN]  # no copied NVIDIA text or code
  pixi run --frozen -e pora python physical_ai/check.py audit [--lesson NN]      # results.json, keys, links
  pixi run --frozen -e pora python physical_ai/check.py fetch [--lesson NN]      # downloads into $IMV_DATA
  pixi run --frozen -e pora python physical_ai/check.py env                      # versions in each environment

`run` starts the tests of each lesson in the environment of its lesson.toml (pixi run --frozen -e ENV), with
PYTHONNOUSERSITE=1 and, without --gpu, CUDA_VISIBLE_DEVICES="" (CPU code never picks a GPU by accident).

Status of one lesson:
  OPEN   one or more tests stop at NotImplementedError
  FAIL   no test is open, and one or more tests fail, or a task uses a forbidden name ([forbid] of lesson.toml)
  DONE   all tests pass
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
import tomllib
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO))
from physical_ai import course  # noqa: E402

KNOWN_KEYS = {"id", "title", "env", "tier", "markers", "budget_tests_s", "extra", "forbid"}
META_LABELS = re.compile(r"plain words|in one sentence|plain language|in plain english", re.IGNORECASE)


# ----------------------------------------------------------------------------------------------- helpers


def selected(only: str | None) -> list[pathlib.Path]:
    found = course.lessons(only)
    if only is not None and not found:
        sys.exit(f"no lesson folder for number {only}")
    return found


def python_cmd(env: str) -> list[str] | None:
    """The interpreter of a lesson environment. A pixi environment that is not installed yet gets installed."""
    return course.interpreter(env, install=True)


def open_functions(path: pathlib.Path) -> list[str]:
    """Names of the functions of a file whose body raises NotImplementedError."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Raise) and sub.exc is not None:
                    exc = sub.exc.func if isinstance(sub.exc, ast.Call) else sub.exc
                    if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
                        names.append(node.name)
                        break
    return names


def top_functions(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and not n.name.startswith("_")}


def test_groups(lesson: pathlib.Path, meta: dict) -> list[tuple[str, list[pathlib.Path]]]:
    """(environment, test files): the main environment first, then each [[extra]] block."""
    extra = [(x["env"], [lesson / t for t in x.get("tests", [])]) for x in meta.get("extra", [])]
    taken = {p.resolve() for _, files in extra for p in files}
    main = sorted(p for p in (lesson / "tests").glob("test_*.py") if p.resolve() not in taken)
    return [(meta["env"], main)] + extra


def parse_junit(xml: pathlib.Path, counts: dict) -> None:
    for case in ET.parse(xml).getroot().iter("testcase"):
        failure = case.find("failure") if case.find("failure") is not None else case.find("error")
        skipped = case.find("skipped")
        if failure is not None:
            counts["failed"] += 1
            counts["failures"].append(f"{case.get('classname')}::{case.get('name')}: "
                                      f"{(failure.get('message') or '')[:300]}")
        elif skipped is not None:
            key = "open" if (skipped.get("message") or "").startswith("OPEN") else "skipped"
            counts[key] += 1
        else:
            counts["passed"] += 1


def run_lesson(lesson: pathlib.Path, target: str, args) -> dict:
    """Run the tests of one lesson against one target. Count passed, failed, open, skipped and forbidden."""
    meta = course.lesson_meta(lesson)
    counts = {"passed": 0, "failed": 0, "open": 0, "skipped": 0, "forbidden": 0, "seconds": 0.0,
              "env": meta["env"], "budget_s": meta["budget_tests_s"], "failures": [], "errors": []}
    marks = ["gpu" if args.gpu else "not gpu"] + (["not slow"] if args.quick else [])
    env_vars = {"PAI_TARGET": target, "PAI_STRICT": "1" if args.strict else "0"}
    start = time.time()
    for env, files in test_groups(lesson, meta):
        if not files:
            continue
        cmd = python_cmd(env)
        if cmd is None:
            counts["failed"] += 1
            counts["errors"].append(f"environment {env!r} is not available")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            xml = pathlib.Path(tmp) / "report.xml"
            full = cmd + ["-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml}",
                          "-m", " and ".join(marks)] + (["-k", args.k] if args.k else []) + [str(f) for f in files]
            proc = subprocess.run(full, cwd=REPO, env=course.child_env(args.gpu, **env_vars),
                                  capture_output=True, text=True)
            if proc.returncode == 5:                 # pytest: no test selected (for example --gpu, no gpu test)
                continue
            if not xml.is_file():
                counts["failed"] += 1
                counts["errors"].append(f"{env}: exit {proc.returncode}\n{course.tail(proc.stdout)}\n"
                                        f"{course.tail(proc.stderr)}")
                continue
            parse_junit(xml, counts)
    counts["seconds"] = round(time.time() - start, 1)
    file = lesson / f"{target}.py"
    for function, names in meta.get("forbid", {}).items():
        try:
            hits = course.forbidden_uses(file, function, list(names))
        except KeyError as exc:
            hits = [str(exc)]
        counts["forbidden"] += len(hits)
        counts["errors"] += [f"forbidden in {file.name}: {h}" for h in hits]
    return counts


def status_of(c: dict) -> str:
    if c["open"]:
        return "OPEN"
    if c["failed"] or c["forbidden"]:
        return "FAIL"
    return "DONE"


def write_status(rows: list[tuple[str, dict]], target: str) -> pathlib.Path:
    out = ROOT / ("STATUS.md" if target == "exercise" else "STATUS_solution.md")
    lines = [f"# Status of the lessons ({target})", "",
             "`check.py run` writes this file. Status: OPEN, FAIL or DONE (see `check.py`).", "",
             "| Lesson | Environment | Status | Passed | Failed | Open | Skipped | Seconds |",
             "|---|---|---|---|---|---|---|---|"]
    for name, c in rows:
        lines.append(f"| `{name}` | `{c['env']}` | {status_of(c)} | {c['passed']} | {c['failed'] + c['forbidden']} "
                     f"| {c['open']} | {c['skipped']} | {c['seconds']} |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def png_size(path: pathlib.Path) -> str:
    head = path.read_bytes()[:32]
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return f"{int.from_bytes(head[16:20], 'big')} x {int.from_bytes(head[20:24], 'big')}"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return f"{int.from_bytes(head[6:8], 'little')} x {int.from_bytes(head[8:10], 'little')}"
    return ""


def readme_keys(text: str) -> list[str]:
    """The results.json keys that a README names: "key `a.b`", "keys `a`, `b` and `c`"."""
    keys = []
    for m in re.finditer(r"\bkeys?\s+((?:`[^`]+`(?:\s*,\s*|\s+and\s+|\s+or\s+)?)+)", text):
        keys += re.findall(r"`([^`]+)`", m.group(1))
    return keys


def strip_code(text: str) -> str:
    """The text of a markdown file without fenced blocks (code, math, mermaid)."""
    return re.sub(r"^(```|~~~).*?^\1\s*$", "", text, flags=re.S | re.M)


# ----------------------------------------------------------------------------------------------- commands


def cmd_status(args) -> int:
    print("| Lesson | Environment | Open functions in exercise.py |")
    print("|---|---|---|")
    for lesson in selected(args.lesson):
        names = open_functions(lesson / "exercise.py")
        env = course.lesson_meta(lesson)["env"]
        print(f"| `{lesson.name}` | `{env}` | {len(names)}: {', '.join(names) if names else '-'} |")
    return 0


def cmd_run(args) -> int:
    target = "solution" if args.solution else "exercise"
    rows = []
    for lesson in selected(args.lesson):
        c = run_lesson(lesson, target, args)
        rows.append((lesson.name, c))
        budget = "  over budget" if c["seconds"] > c["budget_s"] and not args.gpu else ""
        print(f"{lesson.name:28} {c['env']:8} {status_of(c):5} passed {c['passed']:3}  "
              f"failed {c['failed'] + c['forbidden']:3}  open {c['open']:3}  skipped {c['skipped']:3}  "
              f"{c['seconds']:7.1f} s{budget}")
        for line in c["failures"][:20] + c["errors"]:
            print("    " + line.replace("\n", "\n    "))
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(dict(rows), indent=1) + "\n", encoding="utf-8")
    if args.lesson is None and not args.gpu and not args.quick and not args.k:
        print(f"wrote {write_status(rows, target).relative_to(REPO)}")
    bad = any(c["failed"] or c["forbidden"] or (target == "solution" and c["open"]) for _, c in rows)
    return 1 if bad else 0


def cmd_show(args) -> int:
    if args.number is None:
        sys.exit("show needs a lesson number")
    lesson = selected(args.number)[0]
    if args.function is None:
        print((lesson / "solution.py").read_text(encoding="utf-8"))
        return 0
    module = course.load(lesson, "solution")
    if not hasattr(module, args.function):
        sys.exit(f"{lesson.name}/solution.py has no function {args.function!r}")
    print(inspect.getsource(getattr(module, args.function)))
    return 0


def cmd_figures(args) -> int:
    target = "solution" if args.target is None else args.target
    bad = 0
    for lesson in selected(args.lesson):
        run = lesson / "run.py"
        if not run.is_file():
            print(f"{lesson.name:28} no run.py")
            continue
        has_gpu = re.search(r"gpu\s*=\s*True|\"--gpu\"", run.read_text(encoding="utf-8")) is not None
        if args.gpu and not has_gpu:
            print(f"{lesson.name:28} run.py has no --gpu part")
            continue
        meta = course.lesson_meta(lesson)
        cmd = python_cmd(meta["env"])
        if cmd is None:
            print(f"{lesson.name:28} environment {meta['env']!r} is not available")
            bad += 1
            continue
        full = cmd + [str(run), "--target", target] + (["--quick"] if args.quick else []) + \
            (["--gpu"] if args.gpu else [])
        start = time.time()
        proc = subprocess.run(full, cwd=REPO, env=course.child_env(args.gpu, PAI_TARGET=target),
                              capture_output=True, text=True)
        seconds = time.time() - start
        out = course.figures_dir(lesson, quick=args.quick, target=target)
        results = out / ("results_gpu.json" if args.gpu else "results.json")
        problems = []
        if proc.returncode != 0:
            problems.append(f"run.py exit {proc.returncode}\n{course.tail(proc.stdout)}\n{course.tail(proc.stderr)}")
        if not results.is_file():
            problems.append(f"no {results.relative_to(REPO)}")
        else:
            data = json.loads(results.read_text(encoding="utf-8"))
            for key in ("meta", "sources"):
                if key not in data:
                    problems.append(f"{results.name} has no {key!r}")
            if data.get("meta", {}).get("lesson") != lesson.name:
                problems.append(f"{results.name}: meta.lesson is not {lesson.name!r}")
        print(f"{lesson.name:28} {'OK' if not problems else 'FAIL':4} run.py {seconds:7.1f} s, "
              f"folder {out.relative_to(REPO)}")
        for f in sorted(out.iterdir()):
            if f.is_file() and f.stat().st_mtime >= start - 1:
                print(f"    {f.name:44} {f.stat().st_size:9d} bytes  {png_size(f)}")
        for p in problems:
            print("    " + p.replace("\n", "\n    "))
        bad += bool(problems)
    return 1 if bad else 0


def normalized(text: str) -> str:
    text = text.replace("\\", "").replace("**", "").replace("`", "").replace(" ", " ")
    return " ".join(text.split()).casefold()


def cmd_cite(args) -> int:
    if not course.have_private():
        print(f"SKIP: no private copy at {course.MIRROR.relative_to(REPO)}")
        return 1 if args.strict else 0
    bad = 0
    for lesson in selected(args.lesson):
        readme = (lesson / "README.md").read_text(encoding="utf-8") if (lesson / "README.md").is_file() else ""
        entries = course.refs(lesson)
        if not entries:
            print(f"{lesson.name:28} no refs.toml entries")
        for ref in entries:
            folder, page = course.path_folder(ref.get("path", "")), ref.get("page", "")
            label = f"{folder}/{page}"
            problems = []
            try:
                entry = course.page_entry(folder, page)
            except (KeyError, OSError) as exc:
                print(f"{lesson.name:28} FAIL {label}: {exc}")
                bad += 1
                continue
            md = course.page_path(folder, page)
            text = md.read_text(encoding="utf-8") if md.is_file() else ""
            if not text:
                problems.append(f"no markdown copy {md.relative_to(REPO)}")
            body = normalized(text)
            section = ref.get("section")
            if section:
                heads = [normalized(line.lstrip("#").strip().rstrip("#¶").strip())
                         for line in text.splitlines() if line.startswith("#")]
                if normalized(section) not in heads:
                    problems.append(f"no heading {section!r}")
            for fact in ref.get("facts", []):
                if normalized(str(fact)) not in body:
                    problems.append(f"fact {fact!r} not on the page")
                if len(str(fact).split()) > MAX_FACT_WORDS:
                    problems.append(f"fact {fact!r} has more than {MAX_FACT_WORDS} words: a fact is short")
            if ref.get("url") and ref["url"] != entry["url"]:
                problems.append(f"url {ref['url']} differs from the manifest {entry['url']}")
            if entry["url"] not in readme:
                problems.append(f"README.md does not give the public URL {entry['url']}")
            if course.PUBLIC_BASE + folder + "/latest/" + page + ".html" != entry["url"]:
                problems.append("the URL pattern of course.page_url() does not give the manifest URL")
            facts = len(ref.get("facts", []))
            print(f"{lesson.name:28} {'OK' if not problems else 'FAIL':4} {label} "
                  f"({ref.get('used_in', '')}; section {section!r}; {facts} facts)")
            for p in problems:
                print("    " + p)
            bad += bool(problems)
    return 1 if bad else 0


WORD = re.compile(r"[a-z0-9]+")
URL = re.compile(r"https?://[^\s)>\]\"'`]+")


def words_of(text: str) -> list[str]:
    """Lowercase words of a text, without URLs: a lesson cites the public URL of a page, and a citation is no copy."""
    return WORD.findall(URL.sub(" ", text).casefold())


def private_index(words: int, chars: int) -> tuple[dict[int, str], dict[str, str]]:
    """Hashes of every run of `words` words, and every code line of `chars` or more characters, of the copy."""
    shingles: dict[int, str] = {}
    lines: dict[str, str] = {}
    for manifest in sorted(course.MIRROR.glob("*/manifest.json")):
        folder = manifest.parent.name
        for entry in json.loads(manifest.read_text(encoding="utf-8")).get("pages", []):
            label = f"{folder}/{entry['docname']}"
            for key in ("md", "src"):
                rel = entry.get(key)
                if not rel:
                    continue
                f = course.MIRROR.parent / rel
                if not f.is_file():
                    continue
                text = f.read_text(encoding="utf-8", errors="replace")
                toks = words_of(text)
                for i in range(len(toks) - words + 1):
                    shingles.setdefault(hash(" ".join(toks[i:i + words])), label)
                fence = False
                for line in text.splitlines():
                    if line.lstrip().startswith(("```", "~~~")):
                        fence = not fence
                        continue
                    s = " ".join(line.split())
                    if fence and len(s) >= chars:
                        lines.setdefault(s, label)
    return shingles, lines


MAX_FACT_WORDS = 8


def copy_findings(path: pathlib.Path, shingles: dict[int, str], lines: dict[str, str], words: int,
                  chars: int) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.name == "refs.toml":
        # The facts are short quotes on purpose (cite allows MAX_FACT_WORDS words each). Next to each other,
        # several facts of one list can form a long run, so the copy check leaves the facts lines out.
        text = re.sub(r"^facts\s*=.*$", "", text, flags=re.M)
    toks = words_of(text)
    hits = [i for i in range(len(toks) - words + 1) if hash(" ".join(toks[i:i + words])) in shingles]
    findings, start = [], None
    for k, i in enumerate(hits):
        if start is None:
            start = i
        if k + 1 == len(hits) or hits[k + 1] != i + 1:
            n = i - start + words
            page = shingles[hash(" ".join(toks[start:start + words]))]
            findings.append(f"{n} shared words with {page}: \"{' '.join(toks[start:start + min(n, 16)])} ...\"")
            start = None
    for line in text.splitlines():
        s = " ".join(line.split())
        if len(s) >= chars and s in lines:
            findings.append(f"code line equals a line of {lines[s]}: {s[:80]}")
    return findings


def cmd_copycheck(args) -> int:
    if not course.have_private():
        print(f"SKIP: no private copy at {course.MIRROR.relative_to(REPO)}")
        return 1 if args.strict else 0
    files: list[pathlib.Path] = [pathlib.Path(p).resolve() for p in args.paths]
    if not files:
        for lesson in selected(args.lesson):
            files += sorted(p for p in lesson.rglob("*") if p.suffix in (".md", ".py", ".toml")
                            and "figures" not in p.parts and "__pycache__" not in p.parts)
    shingles, lines = private_index(args.words, args.chars)
    total = 0
    for f in files:
        found = copy_findings(f, shingles, lines, args.words, args.chars)
        total += len(found)
        if found or args.verbose:
            print(f"{f.relative_to(REPO) if f.is_relative_to(REPO) else f}: {len(found)} findings")
        for line in found:
            print("    " + line)
    print(f"copycheck: {len(files)} files, {total} findings (runs of {args.words} words, code lines of "
          f"{args.chars} characters; {len(shingles)} word runs and {len(lines)} code lines in the private copy)")
    return 1 if total else 0


def known_envs() -> set[str]:
    data = tomllib.loads((REPO / "pixi.toml").read_text(encoding="utf-8"))
    return set(data.get("environments", {})) | {"default", "current"}


def cmd_audit(args) -> int:
    bad = 0
    curriculum = REPO / "interactive_math" / "curriculum.json"
    status = {}
    if curriculum.is_file():
        status = {n["path"]: n.get("status") for n in json.loads(curriculum.read_text())["notebooks"]}
    logs = [REPO / "logs"] + ([pathlib.Path(os.environ["IMV_LOGS"])] if os.environ.get("IMV_LOGS") else [])
    for lesson in selected(args.lesson):
        errors, warnings = [], []
        meta = course.lesson_meta(lesson)
        unknown = set(tomllib.loads((lesson / "lesson.toml").read_text()) if (lesson / "lesson.toml").is_file()
                      else {}) - KNOWN_KEYS
        if not (lesson / "lesson.toml").is_file():
            errors.append("no lesson.toml")
        if unknown:
            errors.append(f"lesson.toml: unknown keys {sorted(unknown)}")
        if meta["id"] != lesson.name:
            errors.append(f"lesson.toml: id {meta['id']!r} is not the folder name")
        for env in [meta["env"]] + [x.get("env", "") for x in meta["extra"]]:
            if not (env in known_envs() or env.startswith(("venv:", "pixi:")) or env in course.ORACLES):
                errors.append(f"lesson.toml: unknown environment {env!r}")
        if set(meta["markers"]) - set(course.MARKERS):
            errors.append(f"lesson.toml: unknown markers {sorted(set(meta['markers']) - set(course.MARKERS))}")
        for x in meta["extra"]:
            for t in x.get("tests", []):
                if not (lesson / t).is_file():
                    errors.append(f"lesson.toml: extra test file {t} is missing")
        ex, sol = lesson / "exercise.py", lesson / "solution.py"
        if ex.is_file() and sol.is_file():
            if top_functions(ex) != top_functions(sol):
                errors.append(f"exercise.py and solution.py differ in functions: "
                              f"{sorted(top_functions(ex) ^ top_functions(sol))}")
            if not open_functions(ex):
                warnings.append("exercise.py has no open function")
            if open_functions(sol):
                errors.append(f"solution.py raises NotImplementedError in {open_functions(sol)}")
            for function in meta["forbid"]:
                if function not in top_functions(sol):
                    errors.append(f"lesson.toml [forbid]: solution.py has no function {function!r}")
        else:
            errors.append("exercise.py or solution.py is missing")
        results = {}
        for name in ("results.json", "results_gpu.json"):
            f = lesson / "figures" / name
            if not f.is_file():
                if name == "results.json":
                    errors.append("no figures/results.json (run check.py figures)")
                continue
            data = json.loads(f.read_text(encoding="utf-8"))
            results[name] = data
            m = data.get("meta", {})
            for key in ("lesson", "target", "date", "versions", "device"):
                if key not in m:
                    errors.append(f"{name}: meta has no {key!r}")
            if m.get("lesson") != lesson.name or m.get("target") != "solution":
                errors.append(f"{name}: meta.lesson must be {lesson.name!r} and meta.target 'solution'")
            if m.get("quick"):
                errors.append(f"{name} comes from a --quick run")
            if not isinstance(data.get("sources"), dict) or not data["sources"]:
                errors.append(f"{name}: no sources")
            for key in data.get("sources", {}):
                try:
                    course.lookup(data, key)
                except KeyError:
                    errors.append(f"{name}: source key {key!r} does not exist")
        readme_path = lesson / "README.md"
        readme = readme_path.read_text(encoding="utf-8") if readme_path.is_file() else ""
        if not readme:
            errors.append("no README.md")
        for key in readme_keys(strip_code(readme)):
            if not any(_has_key(d, key) for d in results.values()):
                errors.append(f"README names key {key!r}, which no results file has")
        for m in re.finditer(r"\]\(([^)\s]+)\)", readme):
            link = m.group(1).split("#")[0]
            if not link or re.match(r"[a-z]+:", link):
                continue
            target = (lesson / link).resolve()
            if not target.exists():
                errors.append(f"README link {link} does not exist")
                continue
            rel = target.relative_to(REPO.resolve()).as_posix() if target.is_relative_to(REPO.resolve()) else ""
            if rel.startswith("interactive_math/") and rel.endswith(".py") and status.get(rel) != "done":
                errors.append(f"README links the notebook {rel}, whose status is {status.get(rel)!r}, not 'done'")
        for m in META_LABELS.finditer(readme):
            errors.append(f"README uses the meta label {m.group(0)!r}")
        for job in sorted(set(re.findall(r"\b[Jj]obs?\s+(\d{7,9})\b", readme))):
            if not any(list(d.glob(f"*_{job}.out")) for d in logs if d.is_dir()):
                warnings.append(f"no Slurm log *_{job}.out in logs/ or $IMV_LOGS")
        print(f"{lesson.name:28} {'OK' if not errors else 'FAIL':4} {len(errors)} errors, {len(warnings)} warnings")
        for e in errors:
            print("    error: " + e)
        for w in warnings:
            print("    warning: " + w)
        bad += bool(errors)
    return 1 if bad else 0


def _has_key(data: dict, key: str) -> bool:
    try:
        course.lookup(data, key)
        return True
    except KeyError:
        return False


def cmd_fetch(args) -> int:
    bad = 0
    for lesson in selected(args.lesson):
        fetch = lesson / "fetch.py"
        if not fetch.is_file():
            continue
        print(f"{lesson.name}: fetch.py into {course.data_dir(lesson)}")
        proc = subprocess.run([sys.executable, str(fetch)], cwd=REPO, env=course.child_env())
        bad += proc.returncode != 0
    return 1 if bad else 0


PROBE = r"""
import importlib.metadata as md, json, os, platform, site, sys
dists = %r
out = {"python": platform.python_version(), "nousersite": os.environ.get("PYTHONNOUSERSITE"),
       "user_site": site.ENABLE_USER_SITE, "versions": {}}
for d in dists:
    try:
        out["versions"][d] = md.version(d)
    except md.PackageNotFoundError:
        out["versions"][d] = None
print(json.dumps(out))
"""
PROBE_DISTS = ["numpy", "pytest", "warp-lang", "newton", "mujoco", "usd-core", "torch", "pyarrow", "scikit-image"]


def cmd_env(args) -> int:
    envs = args.envs.split(",") if args.envs else sorted({course.lesson_meta(p)["env"] for p in course.lessons()} |
                                                          {x["env"] for p in course.lessons()
                                                           for x in course.lesson_meta(p)["extra"]})
    print("| Environment | Installed | Python | User site | " + " | ".join(PROBE_DISTS) + " |")
    print("|---|---|---|---|" + "---|" * len(PROBE_DISTS))
    bad = 0
    for env in envs:
        if course.interpreter(env) is None:
            print(f"| `{env}` | no | | | " + " | " * len(PROBE_DISTS))
            bad += 1
            continue
        try:
            r = course.run_json(env, PROBE % PROBE_DISTS, timeout=600)
        except (RuntimeError, ValueError) as exc:
            print(f"| `{env}` | error: {str(exc).splitlines()[0]} |")
            bad += 1
            continue
        cells = [r["versions"][d] or "-" for d in PROBE_DISTS]
        print(f"| `{env}` | yes | {r['python']} | {'on' if r['user_site'] else 'off'} | " + " | ".join(cells) + " |")
    devices = course.cuda_devices()
    print(f"CUDA devices: {[(d['name'], '%d.%d' % d['cc']) for d in devices] or 'none (or hidden)'}")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("status", help="open functions of each exercise.py")
    p.add_argument("--lesson")
    p = sub.add_parser("run", help="run the tests of each lesson")
    p.add_argument("--lesson")
    p.add_argument("--solution", action="store_true", help="test solution.py instead of exercise.py")
    p.add_argument("--strict", action="store_true", help="PAI_STRICT=1: a missing resource fails")
    p.add_argument("--gpu", action="store_true", help="only the tests marked gpu, with the GPU visible")
    p.add_argument("--quick", action="store_true", help="leave out the tests marked slow")
    p.add_argument("-k", help="pytest -k expression")
    p.add_argument("--json", help="also write the counts to this JSON file")
    p = sub.add_parser("show", help="print our solution of a lesson or of one function")
    p.add_argument("number", nargs="?")
    p.add_argument("function", nargs="?")
    p = sub.add_parser("figures", help="run run.py of each lesson and list its outputs")
    p.add_argument("--lesson")
    p.add_argument("--target", choices=course.TARGETS)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--gpu", action="store_true")
    p = sub.add_parser("cite", help="check refs.toml against the private copy")
    p.add_argument("--lesson")
    p.add_argument("--strict", action="store_true", help="fail without the private copy")
    p = sub.add_parser("copycheck", help="find text or code lines shared with the private copy")
    p.add_argument("--lesson")
    p.add_argument("--words", type=int, default=12, help="length of a shared word run (default 12)")
    p.add_argument("--chars", type=int, default=50, help="minimum length of an equal code line (default 50)")
    p.add_argument("--strict", action="store_true", help="fail without the private copy")
    p.add_argument("--verbose", action="store_true", help="also list files without findings")
    p.add_argument("paths", nargs="*", help="files to check instead of the lesson files")
    p = sub.add_parser("audit", help="check results.json, README keys, links and lesson.toml")
    p.add_argument("--lesson")
    p = sub.add_parser("fetch", help="run fetch.py of each lesson (downloads into $IMV_DATA)")
    p.add_argument("--lesson")
    p = sub.add_parser("env", help="versions in each lesson environment")
    p.add_argument("--envs", help="comma-separated environments (default: those of the lessons)")
    args = parser.parse_args(argv)
    commands = {"status": cmd_status, "run": cmd_run, "show": cmd_show, "figures": cmd_figures, "cite": cmd_cite,
                "copycheck": cmd_copycheck, "audit": cmd_audit, "fetch": cmd_fetch, "env": cmd_env}
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
