#!/usr/bin/env python3
"""Check the repository for internal strings, and build its public copy.

Internal tool: the public copy leaves this file, its configuration and its tests out.
It needs Python 3.11 or newer (tomllib), for example the pixi environment "pora":

    pixi run --frozen -e pora python tools/public_export.py check [PATH ...] [--summary]
    pixi run --frozen -e pora python tools/public_export.py fix-data PATH ... [--dry-run]
    pixi run --frozen -e pora python tools/public_export.py pseudonym HOST ...
    pixi run --frozen -e pora python tools/public_export.py export --out DIR [--ref REF | --worktree] [--dry-run]

check      Lists each line of a publishable file that matches a leak pattern. Exit status 1 when it finds one.
fix-data   Rewrites internal paths and host names in data files (JSON, JSONL, CSV, TSV) and keeps JSON valid.
pseudonym  Prints the stable pseudonym (node-xxxx) that fix-data gives a host name.
export     Builds or updates the public copy in DIR. It leaves out the excluded files, turns Markdown links to them
           into plain text, writes the public NOTICE, registers the submodules, and refuses to write when the
           leak check fails. DIR gets its own git repository without history. The tool never commits or pushes.

Configuration: tools/public_export.toml (exclusions, generic patterns, NOTICE rules). The internal patterns, the
data rewrites and the pseudonym salt come from a private file outside git: $IMV_PUBLIC_PRIVATE, default
~/.config/imv/public_private.toml.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import hmac
import json
import os
import pathlib
import posixpath
import re
import shutil
import subprocess
import sys
import textwrap
import tomllib
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = ROOT / "tools" / "public_export.toml"
PRIVATE = pathlib.Path(os.environ.get("IMV_PUBLIC_PRIVATE", "~/.config/imv/public_private.toml")).expanduser()
MANIFEST = "public_export.json"  # lives in DIR/.git/, never in the tree
NOTICE_ITEMS_HEAD = "The Apache License does NOT cover"
NOTICE_ADAPTED_HEAD = "Work adapted from"
NOTICE_COURSE_HEAD = "Course base files (item 1):"
PUBLIC_SUBMODULE_URL = re.compile(r"^https://(github\.com|gitlab\.com|huggingface\.co)/")


# ----------------------------------------------------------------------------------------------- rules


def glob_regex(pattern: str) -> re.Pattern:
    """A glob on posix paths: ** spans folders, * and ? stay inside one folder."""
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def course_list(notice_text: str) -> list[str]:
    """The course base files listed at the end of NOTICE (one path for each line, indented by two spaces)."""
    lines = notice_text.splitlines()
    if NOTICE_COURSE_HEAD not in lines:
        return []
    start = lines.index(NOTICE_COURSE_HEAD) + 1
    return [line.strip() for line in lines[start:] if line.startswith("  ") and line.strip()]


@dataclasses.dataclass
class Rules:
    exclude: list[tuple[str, re.Pattern]] = dataclasses.field(default_factory=list)
    include: list[re.Pattern] = dataclasses.field(default_factory=list)
    course: frozenset[str] = frozenset()
    patterns: list[re.Pattern] = dataclasses.field(default_factory=list)
    allow: list[tuple[re.Pattern, re.Pattern]] = dataclasses.field(default_factory=list)
    host_re: re.Pattern | None = None
    host_salt: bytes = b""
    data_replace: list[tuple[str, str]] = dataclasses.field(default_factory=list)
    data_globs: list[re.Pattern] = dataclasses.field(default_factory=list)
    max_bytes: int = 50 * 2**20
    notice_keep: tuple[int, ...] = ()
    notice_replace: dict[int, str] = dataclasses.field(default_factory=dict)
    has_private: bool = False

    def excluded(self, path: str) -> str | None:
        """The reason why the public copy leaves `path` out, or None when it keeps it."""
        if path in self.course:
            return "course base file (NOTICE item 1)"
        if any(rx.match(path) for rx in self.include):
            return None
        for raw, rx in self.exclude:
            if rx.match(path):
                return raw
        return None

    def allowed(self, path: str, line: str) -> bool:
        return any(prx.match(path) and lrx.search(line) for prx, lrx in self.allow)


def load_rules(config: pathlib.Path = CONFIG, private: pathlib.Path | None = PRIVATE,
               notice: pathlib.Path | None = None, require_private: bool = True) -> Rules:
    cfg = tomllib.loads(config.read_text(encoding="utf-8"))
    exp, chk, nt = cfg.get("export", {}), cfg.get("check", {}), cfg.get("notice", {})
    rules = Rules(
        exclude=[(g, glob_regex(g)) for g in exp.get("exclude", [])],
        include=[glob_regex(g) for g in exp.get("include", [])],
        patterns=[re.compile(p) for p in chk.get("patterns", [])],
        allow=[(glob_regex(a["path"]), re.compile(a["match"])) for a in chk.get("allow", [])],
        data_globs=[glob_regex(g) for g in exp.get("data_globs", ["**/*.json", "**/*.jsonl", "**/*.csv", "**/*.tsv"])],
        max_bytes=int(float(exp.get("max_file_mb", 50)) * 2**20),
        notice_keep=tuple(int(n) for n in nt.get("keep_items", [])),
        notice_replace={int(k): v for k, v in nt.get("replace", {}).items()},
    )
    notice = notice if notice is not None else config.parents[1] / "NOTICE"
    if exp.get("course_base_from_notice") and notice.is_file():
        rules.course = frozenset(course_list(notice.read_text(encoding="utf-8")))
    if private is not None and private.is_file():
        priv = tomllib.loads(private.read_text(encoding="utf-8"))
        rules.patterns += [re.compile(p) for p in priv.get("patterns", [])]
        if priv.get("host_regex"):
            rules.host_re = re.compile(priv["host_regex"])
        rules.host_salt = str(priv.get("host_salt", "")).encode()
        rules.data_replace = [(r["old"], r["new"]) for r in priv.get("data_replace", [])]
        rules.has_private = True
    elif require_private:
        raise SystemExit(f"[public_export] private rules not found: {private}. Set IMV_PUBLIC_PRIVATE, or pass "
                         "--no-private to run with the generic patterns only (weak check).")
    return rules


# ----------------------------------------------------------------------------------------------- sources


@dataclasses.dataclass(frozen=True)
class Item:
    path: str
    mode: str  # 100644, 100755, 120000 (link) or 160000 (submodule)
    sha: str = ""


def git(args: list[str], cwd: pathlib.Path, data: bytes | None = None) -> bytes:
    run = subprocess.run(["git", *args], cwd=cwd, input=data, capture_output=True)
    if run.returncode:
        raise SystemExit(f"[public_export] git {' '.join(args[:3])} failed in {cwd}: {run.stderr.decode().strip()}")
    return run.stdout


def list_ref(ref: str, root: pathlib.Path = ROOT) -> list[Item]:
    items = []
    for rec in git(["ls-tree", "-r", "-z", "--full-tree", ref], root).split(b"\0"):
        if not rec:
            continue
        meta, path = rec.split(b"\t", 1)
        mode, kind, sha = meta.decode().split()
        if kind in ("blob", "commit"):
            items.append(Item(path.decode(), mode, sha))
    return items


def list_worktree(root: pathlib.Path = ROOT) -> list[Item]:
    """Tracked and new (not ignored) files of the working tree, plus the submodules of the index."""
    links: dict[str, str] = {}
    modes: dict[str, str] = {}
    for rec in git(["ls-files", "-z", "-s"], root).split(b"\0"):
        if not rec:
            continue
        meta, path = rec.split(b"\t", 1)
        mode, sha, _stage = meta.decode().split()
        if mode == "160000":
            links[path.decode()] = sha
        else:
            modes[path.decode()] = mode
    items = [Item(p, "160000", s) for p, s in sorted(links.items())]
    for rec in git(["ls-files", "-z", "-co", "--exclude-standard"], root).split(b"\0"):
        path = rec.decode()
        if not path or path.endswith("/") or path in links:
            continue
        full = root / path
        if full.is_symlink():
            items.append(Item(path, "120000"))
        elif full.is_file():
            mode = modes.get(path) or ("100755" if os.access(full, os.X_OK) else "100644")
            items.append(Item(path, mode))
    return items


class Reader:
    """Reads file contents from a git revision (one cat-file process) or from the working tree."""

    def __init__(self, root: pathlib.Path, use_git: bool):
        self.root = root
        self.proc = subprocess.Popen(["git", "cat-file", "--batch"], cwd=root, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE) if use_git else None

    def read(self, item: Item) -> bytes:
        if self.proc is None:
            full = self.root / item.path
            return os.readlink(full).encode() if item.mode == "120000" else full.read_bytes()
        self.proc.stdin.write(item.sha.encode() + b"\n")
        self.proc.stdin.flush()
        header = self.proc.stdout.readline().split()
        if len(header) != 3:
            raise SystemExit(f"[public_export] cannot read {item.path} ({item.sha})")
        data = self.proc.stdout.read(int(header[2]))
        self.proc.stdout.read(1)
        return data

    def close(self) -> None:
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()


# ----------------------------------------------------------------------------------------------- checks


@dataclasses.dataclass
class Finding:
    path: str
    line: int
    pattern: str
    text: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: [{self.pattern}] {self.text}"


def is_text(data: bytes) -> bool:
    return b"\0" not in data[:8192]


def scan(path: str, data: bytes, rules: Rules) -> list[Finding]:
    text = data.decode("utf-8", "replace") if is_text(data) else data.decode("latin-1")
    found = []
    for number, line in enumerate(text.splitlines(), 1):
        for rx in rules.patterns:
            if rx.search(line) and not rules.allowed(path, line):
                found.append(Finding(path, number, rx.pattern, line.strip()[:160]))
    return found


def pseudonym(host: str, salt: bytes) -> str:
    """A stable name for an internal host. The salt is private, so the public cannot map it back."""
    short = host.lower().split(".")[0]
    return "node-" + hmac.new(salt, short.encode(), hashlib.sha256).hexdigest()[:4]


def rewrite_text(text: str, rules: Rules) -> tuple[str, int]:
    count = 0
    for old, new in rules.data_replace:
        count += text.count(old)
        text = text.replace(old, new)
    if rules.host_re is not None:
        text, n = rules.host_re.subn(lambda m: pseudonym(m.group(0), rules.host_salt), text)
        count += n
    return text, count


def _map_strings(obj, fn):
    if isinstance(obj, str):
        return fn(obj)
    if isinstance(obj, list):
        return [_map_strings(v, fn) for v in obj]
    if isinstance(obj, dict):
        return {fn(k): _map_strings(v, fn) for k, v in obj.items()}
    return obj


def fix_data_text(path: str, text: str, rules: Rules) -> tuple[str, int]:
    """Rewrite one data file. For JSON and JSONL, prove that only string values (and keys) changed."""
    new, count = rewrite_text(text, rules)
    if not count:
        return text, 0

    def fn(s: str) -> str:
        return rewrite_text(s, rules)[0]

    if path.endswith(".json"):
        if json.loads(new) != _map_strings(json.loads(text), fn):
            raise ValueError(f"{path}: the rewrite changed more than strings")
    elif path.endswith(".jsonl"):
        for a, b in zip(text.splitlines(), new.splitlines(), strict=True):
            if a.strip() and json.loads(b) != _map_strings(json.loads(a), fn):
                raise ValueError(f"{path}: the rewrite changed more than strings")
    return new, count


# ----------------------------------------------------------------------------------------------- markdown


LINK = re.compile(r"(!?)\[((?:[^\[\]]|\[[^\]]*\])*)\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
IMG_TAG = re.compile(r"<img\b[^>]*?\bsrc=\"([^\"]+)\"[^>]*>", re.IGNORECASE)
SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*:", re.IGNORECASE)


def resolve(md_path: str, target: str) -> str | None:
    """The repository path a relative link points to, or None for web links, anchors and paths outside."""
    if SCHEME.match(target) or target.startswith(("#", "//")):
        return None
    clean = urllib.parse.unquote(target.split("#", 1)[0].split("?", 1)[0])
    if not clean:
        return None
    base = "" if clean.startswith("/") else posixpath.dirname(md_path)
    path = posixpath.normpath(posixpath.join(base, clean.lstrip("/")))
    if path == ".." or path.startswith("../"):
        return None
    return "" if path == "." else path


def unlink(md_path: str, text: str, public) -> tuple[str, int]:
    """Turn links to files that the public copy leaves out into plain text; drop such images."""
    count = 0
    fenced = False
    out = []

    def link(m: re.Match) -> str:
        nonlocal count
        bang, label, target = m.groups()
        path = resolve(md_path, target)
        if path is None or public(path):
            return m.group(0)
        count += 1
        return f"*{label}*" if bang else label

    def img(m: re.Match) -> str:
        nonlocal count
        path = resolve(md_path, m.group(1))
        if path is None or public(path):
            return m.group(0)
        count += 1
        return ""

    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            fenced = not fenced
            out.append(line)
            continue
        if fenced:
            out.append(line)
            continue
        out.append(IMG_TAG.sub(img, LINK.sub(link, line)))
    return "".join(out), count


# ----------------------------------------------------------------------------------------------- notice, submodules


def public_notice(text: str, keep: tuple[int, ...], replace: dict[int, str]) -> str:
    """NOTICE for the public copy: the header, the kept items (renumbered) and the adapted-work block."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(NOTICE_ITEMS_HEAD))
    items: dict[int, list[str]] = {}
    order: list[int] = []
    current = None
    i = start + 1
    while i < len(lines) and not lines[i].startswith(NOTICE_ADAPTED_HEAD):
        m = re.match(r"^(\d+)\. (.*)", lines[i])
        if m:
            current = int(m.group(1))
            items[current] = [m.group(2).strip()]
            order.append(current)
        elif current is not None and lines[i].startswith("   ") and lines[i].strip():
            items[current].append(lines[i].strip())
        i += 1
    adapted = []
    while i < len(lines) and lines[i].strip() != NOTICE_COURSE_HEAD:
        adapted.append(lines[i])
        i += 1
    out = lines[:start] + [lines[start], ""]
    for number, old in enumerate((n for n in order if n in keep), 1):
        body = replace.get(old) or " ".join(items[old])
        out += textwrap.wrap(f"{number}. {body}", width=110, subsequent_indent="   ", break_on_hyphens=False)
    while adapted and not adapted[-1].strip():
        adapted.pop()
    return "\n".join(out + [""] + adapted) + "\n"


def filter_gitmodules(text: str, keep: set[str]) -> str:
    """Keep the [submodule] sections of the exported submodules; use https URLs."""
    out = []
    for section in re.split(r"(?m)^(?=\[submodule )", text):
        m = re.search(r"(?m)^\s*path\s*=\s*(.+?)\s*$", section)
        if not section.strip() or m is None or m.group(1) not in keep:
            continue
        section = re.sub(r"(?m)^(\s*url\s*=\s*)git@github\.com:", r"\1https://github.com/", section)
        out.append(section if section.endswith("\n") else section + "\n")
    return "".join(out)


def submodule_urls(text: str) -> dict[str, str]:
    urls = {}
    for section in re.split(r"(?m)^(?=\[submodule )", text):
        path = re.search(r"(?m)^\s*path\s*=\s*(.+?)\s*$", section)
        url = re.search(r"(?m)^\s*url\s*=\s*(.+?)\s*$", section)
        if path and url:
            urls[path.group(1)] = url.group(1)
    return urls


# ----------------------------------------------------------------------------------------------- export


@dataclasses.dataclass
class Build:
    files: dict[str, tuple[str, bytes]]
    links: dict[str, str]
    excluded: dict[str, str]
    findings: list[Finding]
    errors: list[str]
    unlinked: int


def build(items: list[Item], reader: Reader, rules: Rules) -> Build:
    kept = [it for it in items if rules.excluded(it.path) is None]
    excluded = {it.path: rules.excluded(it.path) for it in items if rules.excluded(it.path) is not None}
    links = {it.path: it.sha for it in kept if it.mode == "160000"}
    paths = {it.path for it in kept if it.mode != "160000"}
    dirs = {posixpath.dirname(p) for p in paths}
    for d in list(dirs):
        while d:
            d = posixpath.dirname(d)
            dirs.add(d)

    def public(path: str) -> bool:
        return (path in paths or path in dirs or path in links
                or any(path.startswith(link + "/") for link in links))

    files, findings, errors, unlinked = {}, [], [], 0
    for it in kept:
        if it.mode == "160000":
            continue
        data = reader.read(it)
        if it.path == "NOTICE":
            data = public_notice(data.decode("utf-8"), rules.notice_keep, rules.notice_replace).encode()
        elif it.path == ".gitmodules":
            data = filter_gitmodules(data.decode("utf-8"), set(links)).encode()
            for sub, url in submodule_urls(data.decode()).items():
                if not PUBLIC_SUBMODULE_URL.match(url):
                    errors.append(f".gitmodules: submodule {sub} has a URL that is not public https: {url}")
        elif it.path.endswith((".md", ".markdown")) and is_text(data):
            text, n = unlink(it.path, data.decode("utf-8"), public)
            data, unlinked = text.encode("utf-8"), unlinked + n
        if len(data) > rules.max_bytes:
            errors.append(f"{it.path}: {len(data) / 2**20:.1f} MB, over the {rules.max_bytes / 2**20:.0f} MB limit")
        findings += scan(it.path, data, rules)
        files[it.path] = (it.mode, data)
    missing = set(links) - set(submodule_urls(files.get(".gitmodules", ("", b""))[1].decode()))
    errors += [f"{p}: submodule without a .gitmodules entry" for p in sorted(missing)]
    return Build(files, links, excluded, findings, errors, unlinked)


def _prune_empty_dirs(path: pathlib.Path, stop: pathlib.Path) -> None:
    path = path.parent
    while path != stop and path.is_dir() and not any(path.iterdir()):
        path.rmdir()
        path = path.parent


def write_out(out: pathlib.Path, result: Build, manifest: dict, root: pathlib.Path = ROOT) -> None:
    out = out.resolve()
    root = root.resolve()
    if out == root or root in out.parents or out in root.parents:
        raise SystemExit(f"[public_export] --out must lie outside the source repository: {out}")
    marker = out / ".git" / MANIFEST
    if out.exists() and any(out.iterdir()) and not marker.is_file():
        raise SystemExit(f"[public_export] {out} is not empty and holds no earlier export ({marker} is missing)")
    out.mkdir(parents=True, exist_ok=True)
    if not (out / ".git").is_dir():
        git(["init", "-q", "-b", "main"], out)

    old: dict[str, str] = {}
    for rec in git(["ls-files", "-z", "-s"], out).split(b"\0"):
        if rec:
            meta, path = rec.split(b"\t", 1)
            old[path.decode()] = meta.decode().split()[0]
    gone = [p for p in old if p not in result.files and p not in result.links]
    if gone:
        git(["rm", "-q", "-r", "--cached", "--ignore-unmatch", "--pathspec-from-file=-", "--pathspec-file-nul"],
            out, "\0".join(gone).encode() + b"\0")
        for p in gone:
            target = out / p
            if old[p] == "160000" or (target.is_dir() and not target.is_symlink()):
                shutil.rmtree(target, ignore_errors=True)
            elif target.exists() or target.is_symlink():
                target.unlink()
            _prune_empty_dirs(target, out)

    for p, (mode, data) in result.files.items():
        target = out / p
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() or (target.exists() and target.is_dir()):
            shutil.rmtree(target) if target.is_dir() and not target.is_symlink() else target.unlink()
        if mode == "120000":
            os.symlink(data.decode(), target)
        else:
            target.write_bytes(data)
            os.chmod(target, 0o755 if mode == "100755" else 0o644)
    if result.files:
        git(["add", "-f", "--pathspec-from-file=-", "--pathspec-file-nul"], out,
            "\0".join(result.files).encode() + b"\0")
    for p, sha in result.links.items():
        (out / p).mkdir(parents=True, exist_ok=True)
        git(["update-index", "--add", "--cacheinfo", f"160000,{sha},{p}"], out)
    marker.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")


def export(out: pathlib.Path, rules: Rules, root: pathlib.Path = ROOT, ref: str | None = None,
           dry_run: bool = False, report: pathlib.Path | None = None) -> int:
    items = list_worktree(root) if ref is None else list_ref(ref, root)
    reader = Reader(root, use_git=ref is not None)
    try:
        result = build(items, reader, rules)
    finally:
        reader.close()
    commit = git(["rev-parse", ref or "HEAD"], root).decode().strip() if (root / ".git").exists() else ""
    summary = {
        "source_ref": ref or "worktree", "source_commit": commit,
        "time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "files": len(result.files), "submodules": len(result.links), "excluded": len(result.excluded),
        "unlinked_markdown_links": result.unlinked, "findings": len(result.findings), "errors": len(result.errors),
        "private_rules": rules.has_private,
    }
    if report is not None:
        report.write_text(json.dumps({**summary, "excluded_files": result.excluded,
                                      "findings_list": [str(f) for f in result.findings],
                                      "errors_list": result.errors}, indent=1) + "\n", encoding="utf-8")
    for f in result.findings:
        print(f)
    for e in result.errors:
        print("ERROR", e)
    print(json.dumps(summary))
    if result.findings or result.errors:
        print("[public_export] nothing written: fix the findings and errors above first.", file=sys.stderr)
        return 2
    if not rules.has_private:
        print("[public_export] nothing written: the private rules are missing, so the leak check is weak.",
              file=sys.stderr)
        return 2
    if dry_run:
        return 0
    write_out(out, result, summary, root)
    print(f"[public_export] wrote {out}. Next: git -C {out} status; review; then commit and push yourself.")
    return 0


# ----------------------------------------------------------------------------------------------- commands


def select(items: list[Item], paths: list[str], root: pathlib.Path) -> list[Item]:
    if not paths:
        return items
    wanted = []
    base = root.resolve()
    for raw in paths:
        p = pathlib.Path(raw)
        full = p if p.is_absolute() else pathlib.Path.cwd() / p
        try:
            rel = full.resolve().relative_to(base).as_posix()
        except ValueError:
            rel = p.as_posix()  # a path relative to the repository root, given from elsewhere
        wanted.append("" if rel == "." else rel.rstrip("/"))
    return [it for it in items if any(w == "" or it.path == w or it.path.startswith(w + "/") for w in wanted)]


def cmd_check(args, rules: Rules, root: pathlib.Path = ROOT) -> int:
    items = [it for it in select(list_worktree(root), args.paths, root) if it.mode != "160000"]
    reader = Reader(root, use_git=False)
    findings = []
    for it in items:
        if not args.all_files and rules.excluded(it.path):
            continue
        data = reader.read(it)
        if it.path == "NOTICE":
            data = public_notice(data.decode(), rules.notice_keep, rules.notice_replace).encode()
        findings += scan(it.path, data, rules)
    if args.summary:
        per_file: dict[str, int] = {}
        for f in findings:
            per_file[f.path] = per_file.get(f.path, 0) + 1
        for path, n in sorted(per_file.items(), key=lambda kv: -kv[1]):
            print(f"{n:5d}  {path}")
    else:
        for f in findings:
            print(f)
    print(f"[public_export] {len(findings)} findings in {len({f.path for f in findings})} files "
          f"({len(items)} files checked, private rules: {'yes' if rules.has_private else 'NO'})", file=sys.stderr)
    return 1 if findings else 0


def cmd_fix_data(args, rules: Rules, root: pathlib.Path = ROOT) -> int:
    if not rules.has_private:
        raise SystemExit("[public_export] fix-data needs the private rules file")
    items = [it for it in select(list_worktree(root), args.paths, root)
             if it.mode in ("100644", "100755") and any(rx.match(it.path) for rx in rules.data_globs)]
    total = 0
    for it in items:
        full = root / it.path
        text = full.read_text(encoding="utf-8")
        new, n = fix_data_text(it.path, text, rules)
        if n:
            total += n
            print(f"{n:6d}  {it.path}")
            if not args.dry_run:
                full.write_text(new, encoding="utf-8")
    print(f"[public_export] {total} rewrites in data files{' (dry run)' if args.dry_run else ''}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-private", action="store_true", help="run without the private rules (weak check)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="list internal strings in publishable files")
    c.add_argument("paths", nargs="*")
    c.add_argument("--summary", action="store_true", help="one line for each file with its number of findings")
    c.add_argument("--all-files", action="store_true", help="also check the files that the export leaves out")
    f = sub.add_parser("fix-data", help="rewrite internal paths and host names in data files")
    f.add_argument("paths", nargs="+")
    f.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("pseudonym", help="print the pseudonym of host names")
    p.add_argument("hosts", nargs="+")
    e = sub.add_parser("export", help="build or update the public copy")
    e.add_argument("--out", required=True, type=pathlib.Path)
    src = e.add_mutually_exclusive_group()
    src.add_argument("--ref", default=None, help="git revision to export (default HEAD)")
    src.add_argument("--worktree", action="store_true", help="export the working tree, with changes not committed")
    e.add_argument("--dry-run", action="store_true")
    e.add_argument("--report", type=pathlib.Path, help="write a JSON report here")
    args = ap.parse_args(argv)
    rules = load_rules(private=None if args.no_private else PRIVATE, require_private=not args.no_private)
    if args.cmd == "check":
        return cmd_check(args, rules)
    if args.cmd == "fix-data":
        return cmd_fix_data(args, rules)
    if args.cmd == "pseudonym":
        for host in args.hosts:
            print(f"{host} {pseudonym(host, rules.host_salt)}")
        return 0
    return export(args.out, rules, ref=None if args.worktree else (args.ref or "HEAD"),
                  dry_run=args.dry_run, report=args.report)


if __name__ == "__main__":
    sys.exit(main())
