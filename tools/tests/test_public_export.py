"""Tests of tools/public_export.py with throwaway git repositories and fake internal names (ours)."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import public_export as pe  # noqa: E402

NOTICE = """demo
Copyright 2026 Someone

Licensed under the Apache License, Version 2.0.

The Apache License does NOT cover the third-party material below. That material keeps its own terms.

1. Course base files. The files listed at the end of this file come from
   a course without a license.
2. The git submodules under ext/: each keeps its own license.
3. secret/: private notes.

Work adapted from Apache-2.0 projects (their notices apply to the adapted parts):
- docs/: adapted from example (Apache-2.0).

Course base files (item 1):
  course/base.py
  course/README.md
"""


def make_rules(**overrides) -> pe.Rules:
    rules = pe.Rules(
        exclude=[(g, pe.glob_regex(g)) for g in ["secret/**", "**/*.pdf"]],
        include=[pe.glob_regex("secret/public/**")],
        course=frozenset({"course/base.py", "course/README.md"}),
        patterns=[re.compile(p) for p in [r"corpuser", r"/srv/internal", r"\bgpu-[a-z]\d+\b"]],
        host_re=re.compile(r"\bgpu-[a-z]\d+(?:\.corp\.example)?"),
        host_salt=b"salt-1",
        data_replace=[("/srv/internal/data", "$IMV_DATA"), ("/home/corpuser", "~")],
        data_globs=[pe.glob_regex("**/*.json"), pe.glob_regex("**/*.jsonl")],
        notice_keep=(2,),
        has_private=True,
    )
    for key, value in overrides.items():
        setattr(rules, key, value)
    return rules


def sh(args: list[str], cwd: pathlib.Path) -> str:
    return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True).stdout


def make_repo(tmp_path: pathlib.Path) -> pathlib.Path:
    src = tmp_path / "src"
    src.mkdir()
    sh(["git", "init", "-q", "-b", "main"], src)
    sh(["git", "config", "user.email", "test@example.org"], src)
    sh(["git", "config", "user.name", "Test"], src)
    files = {
        "README.md": "[doc](docs/a.md) and [hidden](secret/x.md).\n![fig](secret/f.png)\n"
                     "```bash\ncat secret/x.md  # [in fence](secret/x.md)\n```\n[web](https://example.org/secret/x.md)\n",
        "docs/a.md": "Doc A. [kept](../secret/public/ok.md) [course](../course/base.py)\n",
        "secret/x.md": "corpuser was here\n",
        "secret/public/ok.md": "public note\n",
        "course/base.py": "print('corpuser')\n",
        "course/README.md": "course readme\n",
        "paper.pdf": "%PDF-1.4 /srv/internal\n",
        "NOTICE": NOTICE,
        ".gitmodules": '[submodule "ext/lib"]\n\tpath = ext/lib\n\turl = git@github.com:org/lib.git\n'
                       '[submodule "secret/sub"]\n\tpath = secret/sub\n\turl = https://github.com/org/sub.git\n',
        "data/results.json": json.dumps({"host": "node-x", "path": "$IMV_DATA/run"}) + "\n",
    }
    for name, text in files.items():
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        (src / name).write_text(text)
    (src / "run.sh").write_text("#!/bin/sh\necho ok\n")
    (src / "run.sh").chmod(0o755)
    sh(["git", "add", "-A"], src)
    sh(["git", "update-index", "--add", "--cacheinfo", "160000," + "a" * 40 + ",ext/lib"], src)
    sh(["git", "update-index", "--add", "--cacheinfo", "160000," + "b" * 40 + ",secret/sub"], src)
    sh(["git", "commit", "-q", "-m", "init"], src)
    return src


# ----------------------------------------------------------------------------------------------- unit tests


def test_glob_regex_spans_folders_only_with_double_star():
    assert pe.glob_regex("sim/**").match("sim/a/b.md")
    assert not pe.glob_regex("sim/**").match("simx/a.md")
    assert pe.glob_regex("**/*.pdf").match("a.pdf") and pe.glob_regex("**/*.pdf").match("x/y/a.pdf")
    assert not pe.glob_regex("docs/*.md").match("docs/sub/a.md")
    assert pe.glob_regex("tools/public_export.py").match("tools/public_export.py")
    assert not pe.glob_regex("tools/public_export.py").match("tools/public_export.pyc")


def test_course_list_reads_the_indented_paths_after_the_heading():
    assert pe.course_list(NOTICE) == ["course/base.py", "course/README.md"]
    assert pe.course_list("no list here\n") == []


def test_excluded_reports_reasons_and_include_wins():
    rules = make_rules()
    assert rules.excluded("secret/x.md") == "secret/**"
    assert rules.excluded("secret/public/ok.md") is None
    assert rules.excluded("course/base.py").startswith("course base file")
    assert rules.excluded("x/y/paper.pdf") == "**/*.pdf"
    assert rules.excluded("docs/a.md") is None


def test_scan_finds_lines_and_respects_the_allow_list():
    rules = make_rules(allow=[(pe.glob_regex("docs/*.md"), re.compile(r"allowed corpuser"))])
    hits = pe.scan("docs/a.md", b"ok\nan allowed corpuser\nbad corpuser\n", rules)
    assert [(h.line, h.pattern) for h in hits] == [(3, "corpuser")]
    assert pe.scan("img.png", b"\x89PNG\0\0/srv/internal\0", rules)[0].pattern == "/srv/internal"


def test_pseudonym_is_stable_salted_and_ignores_the_domain():
    a = pe.pseudonym("gpu-a1.corp.example", b"s1")
    assert a == pe.pseudonym("gpu-a1", b"s1") == pe.pseudonym("GPU-A1", b"s1")
    assert a != pe.pseudonym("gpu-a1", b"s2")
    assert a != pe.pseudonym("gpu-a2", b"s1")
    assert re.fullmatch(r"node-[0-9a-f]{4}", a)


def test_fix_data_rewrites_strings_and_keeps_json_valid():
    rules = make_rules()
    text = json.dumps({"/srv/internal/data/k": ["/srv/internal/data/x", 3, {"host": "gpu-b7.corp.example"}],
                       "home": "/home/corpuser/logs", "n": 1.5})
    new, n = pe.fix_data_text("r.json", text, rules)
    data = json.loads(new)
    assert n == 4
    assert data == {"$IMV_DATA/k": ["$IMV_DATA/x", 3, {"host": pe.pseudonym("gpu-b7", b"salt-1")}],
                    "home": "~/logs", "n": 1.5}
    assert pe.fix_data_text("r.json", '{"a": 1}', rules) == ('{"a": 1}', 0)


def test_fix_data_checks_each_jsonl_line():
    rules = make_rules()
    text = '{"h": "gpu-c3.corp.example"}\n\n{"p": "/srv/internal/data/y"}\n'
    new, n = pe.fix_data_text("e.jsonl", text, rules)
    assert n == 2 and "gpu-c3" not in new and "/srv/internal" not in new
    assert [json.loads(line) for line in new.splitlines() if line] == [
        {"h": pe.pseudonym("gpu-c3", b"salt-1")}, {"p": "$IMV_DATA/y"}]


def test_unlink_handles_links_images_fences_and_web_links():
    public = {"docs/a.md", "docs", ""}.__contains__
    text = ("See [a](docs/a.md), [x](secret/x.md#part) and ![f](secret/f.png).\n"
            "<img src=\"secret/f.png\" width=\"20\"> <img src=\"docs/a.md\">\n"
            "```\n[x](secret/x.md)\n```\n[w](https://example.org/secret) [anchor](#top) [up](../../outside.md)\n")
    new, n = pe.unlink("README.md", text, public)
    assert n == 3
    assert "See [a](docs/a.md), x and *f*." in new
    assert '<img src="docs/a.md">' in new and 'src="secret/f.png"' not in new
    assert "```\n[x](secret/x.md)\n```" in new
    assert "[w](https://example.org/secret)" in new and "[anchor](#top)" in new and "[up](../../outside.md)" in new


def test_resolve_relative_and_root_links():
    assert pe.resolve("docs/a.md", "../README.md") == "README.md"
    assert pe.resolve("docs/a.md", "/tools/x.py") == "tools/x.py"
    assert pe.resolve("docs/a.md", "img%20one.png") == "docs/img one.png"
    assert pe.resolve("docs/a.md", "mailto:x@example.org") is None


def test_public_notice_keeps_the_chosen_items_and_drops_the_course_list():
    out = pe.public_notice(NOTICE, (2,), {})
    assert "1. The git submodules under ext/: each keeps its own license." in out
    assert "secret/" not in out and "course/base.py" not in out and "Course base files" not in out
    assert "Work adapted from Apache-2.0 projects" in out and out.startswith("demo\nCopyright 2026 Someone")
    replaced = pe.public_notice(NOTICE, (2, 3), {3: "Private notes are not part of this copy."})
    assert "2. Private notes are not part of this copy." in replaced


def test_filter_gitmodules_keeps_exported_submodules_with_https_urls():
    text = ('[submodule "ext/lib"]\n\tpath = ext/lib\n\turl = git@github.com:org/lib.git\n'
            '[submodule "secret/sub"]\n\tpath = secret/sub\n\turl = https://github.com/org/sub.git\n')
    out = pe.filter_gitmodules(text, {"ext/lib"})
    assert "secret/sub" not in out and "url = https://github.com/org/lib.git" in out


# ----------------------------------------------------------------------------------------------- end to end


@pytest.mark.parametrize("ref", [None, "HEAD"])
def test_export_writes_a_clean_repository(tmp_path, ref):
    src = make_repo(tmp_path)
    out = tmp_path / "public"
    assert pe.export(out, make_rules(), root=src, ref=ref) == 0
    staged = sh(["git", "ls-files", "-s"], out)
    paths = {line.split("\t")[1] for line in staged.splitlines()}
    assert paths == {"README.md", "docs/a.md", "secret/public/ok.md", "NOTICE", ".gitmodules",
                     "data/results.json", "run.sh", "ext/lib"}
    assert "160000 " + "a" * 40 in staged and "100755" in [s.split()[0] for s in staged.splitlines()
                                                          if s.endswith("run.sh")]
    readme = (out / "README.md").read_text()
    assert "[doc](docs/a.md) and hidden." in readme and "*fig*" in readme
    assert "[in fence](secret/x.md)" in readme
    assert "course" == (out / "docs/a.md").read_text().split("[kept](../secret/public/ok.md) ")[1].strip()
    assert "url = https://github.com/org/lib.git" in (out / ".gitmodules").read_text()
    assert "secret/sub" not in (out / ".gitmodules").read_text()
    assert "course/base.py" not in (out / "NOTICE").read_text()
    manifest = json.loads((out / ".git" / pe.MANIFEST).read_text())
    assert manifest["files"] == 7 and manifest["submodules"] == 1 and manifest["findings"] == 0
    # The tool never commits: the new repository has no HEAD yet.
    assert subprocess.run(["git", "rev-parse", "HEAD"], cwd=out, capture_output=True).returncode != 0


def test_export_refuses_to_write_when_a_public_file_leaks(tmp_path, capsys):
    src = make_repo(tmp_path)
    (src / "docs" / "b.md").write_text("logs in /srv/internal/data\n")
    out = tmp_path / "public"
    assert pe.export(out, make_rules(), root=src, ref=None) == 2
    assert not out.exists()
    assert "docs/b.md:1: [/srv/internal]" in capsys.readouterr().out


def test_export_refuses_without_private_rules(tmp_path):
    src = make_repo(tmp_path)
    assert pe.export(tmp_path / "public", make_rules(has_private=False), root=src, ref=None) == 2


def test_export_sync_removes_files_that_left_the_source(tmp_path):
    src = make_repo(tmp_path)
    out = tmp_path / "public"
    assert pe.export(out, make_rules(), root=src, ref=None) == 0
    sh(["git", "rm", "-q", "docs/a.md"], src)
    (src / "README.md").write_text("only readme\n")
    assert pe.export(out, make_rules(), root=src, ref=None) == 0
    paths = set(sh(["git", "ls-files"], out).split())
    assert "docs/a.md" not in paths and not (out / "docs").exists()
    assert (out / "README.md").read_text() == "only readme\n"


def test_export_refuses_unsafe_output_folders(tmp_path):
    src = make_repo(tmp_path)
    with pytest.raises(SystemExit, match="outside the source"):
        pe.export(src / "inner", make_rules(), root=src, ref=None)
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "file.txt").write_text("x")
    with pytest.raises(SystemExit, match="not empty"):
        pe.export(busy, make_rules(), root=src, ref=None)


def test_check_command_reports_findings_in_publishable_files_only(tmp_path):
    src = make_repo(tmp_path)
    args = argparse.Namespace(paths=[], summary=False, all_files=False)
    assert pe.cmd_check(args, make_rules(), root=src) == 0
    (src / "docs" / "c.md").write_text("host gpu-z9 here\n")
    assert pe.cmd_check(args, make_rules(), root=src) == 1
    args_all = argparse.Namespace(paths=["docs"], summary=True, all_files=False)
    assert pe.cmd_check(args_all, make_rules(), root=src) == 1


def test_real_config_parses_and_keeps_the_tool_out_of_the_public_copy():
    rules = pe.load_rules(private=None, require_private=False)
    for path in ("tools/public_export.py", "tools/public_export.toml", "tools/tests/test_public_export.py",
                 "sim/x.md", "research/a.pdf", "wiki/index.md", "CLAUDE.md", "pora_solutions/ch01/a.ipynb"):
        assert rules.excluded(path), path
    for path in ("README.md", "pora_solutions/_notes/a.md", "tools/env.sh", "mobile_robotics/README.md"):
        assert rules.excluded(path) is None, path
    assert len(rules.course) == 152
