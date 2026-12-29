"""Tests of the frame of physical_ai/ (ours): course.py, conftest.py and check.py.

A fake course in a temporary folder holds copies of the frame files, two fake lessons and, for some tests, a fake
private copy, a data file and an extra interpreter. check.py runs there in a child process with this interpreter
(lesson environment "current"). The unit tests at the end call course.py directly.
Run: pixi run --frozen -e pora python -m pytest -q physical_ai/tests
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import textwrap
import zlib

import pytest

from physical_ai import course

FRAME = ("__init__.py", "course.py", "conftest.py", "check.py")
URL = "https://docs.nvidia.com/learning/physical-ai/fakepath/latest/intro/page.html"
PAGE = """\
# A fake page

## Tested Versions

The fake course used Widget **4.2.x** with these twelve words that a lesson must never copy word for word.

```bash
python -m widget.examples run_the_long_example --flag value --other-flag
```
"""

SOLUTION = """
def add(a, b):
    return a + b


def mul(a, b):
    return a * b
"""
EXERCISE = """
def add(a, b):
    raise NotImplementedError("Ex 1: add")


def mul(a, b):
    return a * b
"""
BROKEN = """
import math


def add(a, b):
    return math.fsum([a, b]) + 1


def mul(a, b):
    return a * b
"""
TESTS = """
import numpy as np
import pytest

from physical_ai import course


def test_add(mod):
    assert mod.add(2, 3) == 5


def test_mul(mod):
    assert mod.mul(2, 3) == 6


@pytest.mark.private
def test_private():
    assert course.have_private()


@pytest.mark.data("lesson98/table.csv")
def test_data():
    assert (course.data_root() / "lesson98" / "table.csv").is_file()


@pytest.mark.oracle("fake")
def test_oracle():
    assert course.interpreter("fake") is not None


@pytest.mark.gpu
def test_gpu():
    assert course.have_gpu()


@pytest.mark.slow
def test_slow():
    pass


def test_rng_is_seeded(rng):
    expected = np.random.default_rng(course.seed("test_rng_is_seeded")).integers(1 << 30, size=3)
    assert list(rng.integers(1 << 30, size=3)) == list(expected)
"""
README = f"""\
# Lesson 98: a fake lesson

Source: [the page]({URL}), section "Tested Versions". The test reads key `a.b` of results.json.
"""


def make_course(root: pathlib.Path) -> pathlib.Path:
    """The fake repository: frame copies, lesson98_fake (good) and lesson97_broken (wrong, uses a forbidden name)."""
    pa = root / "physical_ai"
    pa.mkdir(parents=True)
    for name in FRAME:
        shutil.copy(course.ROOT / name, pa / name)
    (root / "pixi.toml").write_text('[environments]\npora = { features = ["pora"] }\n')
    for lesson, solution, extra in (("lesson98_fake", SOLUTION, ""),
                                    ("lesson97_broken", BROKEN, '[forbid]\nadd = ["math"]\n')):
        d = pa / lesson
        (d / "tests").mkdir(parents=True)
        (d / "solution.py").write_text(solution)
        (d / "exercise.py").write_text(EXERCISE)
        (d / "README.md").write_text(README)
        (d / "lesson.toml").write_text(f'id = "{lesson}"\nenv = "current"\nmarkers = ["private", "data", "oracle",'
                                       f' "gpu", "slow"]\nbudget_tests_s = 60\n{extra}')
        (d / "refs.toml").write_text(f'[[ref]]\npath = "fakepath"\npage = "intro/page"\nsection = "Tested Versions"'
                                     f'\nfacts = ["4.2.x"]\nused_in = "Ex 1"\nurl = "{URL}"\n')
        (d / "tests" / f"test_{lesson[:8]}.py").write_text(TESTS)
    return root


def add_mirror(root: pathlib.Path) -> None:
    site = root / "sources" / "physical_ai" / "fakepath"
    (site / "md" / "intro").mkdir(parents=True)
    (site / "md" / "intro" / "page.md").write_text(PAGE)
    (site / "manifest.json").write_text(json.dumps({"site": "physical_ai/fakepath", "pages": [
        {"docname": "intro/page", "url": URL, "md": "physical_ai/fakepath/md/intro/page.md"}]}))


def check(root: pathlib.Path, *args: str, env: dict | None = None) -> tuple[int, str, dict]:
    """Run the fake check.py. Returns (exit status, output, counts of `run --json`)."""
    out = root / "counts.json"
    if out.exists():
        out.unlink()
    extra = ["--json", str(out)] if args and args[0] == "run" else []
    full_env = dict(os.environ, CUDA_VISIBLE_DEVICES="", IMV_DATA=str(root / "data"), IMV_SOURCES=str(root / "sources"),
                    PAI_STRICT="0",
                    PYTHONDONTWRITEBYTECODE="1")
    full_env.pop("PAI_ORACLE_FAKE", None)
    full_env.update(env or {})
    proc = subprocess.run([sys.executable, str(root / "physical_ai" / "check.py"), *args, *extra],
                          cwd=root, env=full_env, capture_output=True, text=True, timeout=600)
    counts = json.loads(out.read_text()) if out.exists() else {}
    return proc.returncode, proc.stdout + proc.stderr, counts


def resources(root: pathlib.Path) -> dict:
    """Give the fake lessons every resource: private copy, data file and the extra interpreter."""
    add_mirror(root)
    data = root / "data" / "physical_ai" / "lesson98"
    data.mkdir(parents=True, exist_ok=True)
    (data / "table.csv").write_text("a,b\n1,2\n")
    return {"PAI_ORACLE_FAKE": sys.executable}


@pytest.fixture(scope="module")
def fake(tmp_path_factory) -> pathlib.Path:
    return make_course(tmp_path_factory.mktemp("fake_repo"))


# ----------------------------------------------------------------------------------------------- status rule


def test_scaffold_is_open_with_zero_failed(fake):
    code, out, c = check(fake, "run")
    good, broken = c["lesson98_fake"], c["lesson97_broken"]
    assert (good["open"], good["failed"], good["forbidden"]) == (1, 0, 0), out
    assert good["passed"] == 3 and good["skipped"] == 3                 # mul, slow, rng; private, data, oracle
    assert broken["open"] == 1 and broken["forbidden"] == 0             # exercise.py uses no forbidden name
    assert "OPEN" in out and code == 0
    assert (fake / "physical_ai" / "STATUS.md").is_file()               # a run of all lessons writes STATUS.md


def test_solution_done_and_a_wrong_solution_fails(fake):
    code, out, c = check(fake, "run", "--solution")
    assert c["lesson98_fake"]["passed"] == 4 and c["lesson98_fake"]["failed"] == 0, out
    assert "lesson98_fake" in out and "DONE" in out
    broken = c["lesson97_broken"]
    assert broken["failed"] == 1 and broken["forbidden"] == 1, out    # wrong add; add uses math
    assert "FAIL" in out and "forbidden in solution.py" in out
    assert code == 1


def test_each_marker_skips_without_its_resource(fake):
    code, out, c = check(fake, "run", "--solution", "--lesson", "98", "-k", "private or data or oracle")
    assert c["lesson98_fake"]["skipped"] == 3 and c["lesson98_fake"]["failed"] == 0, out
    assert code == 0


def test_strict_mode_fails_each_missing_resource(fake):
    code, out, c = check(fake, "run", "--solution", "--strict", "--lesson", "98")
    assert c["lesson98_fake"]["failed"] == 3 and c["lesson98_fake"]["skipped"] == 0, out
    assert "STRICT: missing" in out and code == 1


def test_strict_mode_with_every_resource_is_done(tmp_path):
    root = make_course(tmp_path / "repo")
    env = resources(root)
    code, out, c = check(root, "run", "--solution", "--strict", "--lesson", "98", env=env)
    assert c["lesson98_fake"] == {**c["lesson98_fake"], "passed": 7, "failed": 0, "open": 0, "skipped": 0}, out
    assert code == 0
    code, out, c = check(root, "run", "--solution", "--strict", "--quick", "--lesson", "98", env=env)
    assert c["lesson98_fake"]["passed"] == 6, out                       # --quick leaves out the slow test


def test_gpu_tests_run_only_with_gpu_and_fail_in_strict_mode_without_a_device(fake):
    code, out, c = check(fake, "run", "--solution", "--gpu", "--lesson", "98")
    assert (c["lesson98_fake"]["passed"], c["lesson98_fake"]["skipped"]) == (0, 1), out
    code, out, c = check(fake, "run", "--solution", "--gpu", "--strict", "--lesson", "98")
    assert c["lesson98_fake"]["failed"] == 1 and "compute capability" in out, out


def test_strict_mode_turns_a_plain_skip_into_a_failure(tmp_path):
    root = make_course(tmp_path / "repo")
    test = root / "physical_ai" / "lesson98_fake" / "tests" / "test_lesson98.py"
    test.write_text(TESTS + "\n\ndef test_skips():\n    pytest.skip('no reason')\n")
    _, out, c = check(root, "run", "--solution", "--lesson", "98", "-k", "skips")
    assert c["lesson98_fake"]["skipped"] == 1, out
    _, out, c = check(root, "run", "--solution", "--strict", "--lesson", "98", "-k", "skips")
    assert c["lesson98_fake"]["failed"] == 1 and "STRICT" in out, out


def test_status_lists_the_open_functions(fake):
    code, out, _ = check(fake, "status")
    assert "| `lesson98_fake` | `current` | 1: add |" in out and code == 0


# ----------------------------------------------------------------------------------------------- cite, copycheck, audit


def test_cite_checks_page_section_facts_and_url(tmp_path):
    root = make_course(tmp_path / "repo")
    code, out, _ = check(root, "cite", "--lesson", "98")
    assert code == 0 and "SKIP" in out                                   # no private copy: skip
    assert check(root, "cite", "--strict", "--lesson", "98")[0] == 1
    add_mirror(root)
    code, out, _ = check(root, "cite", "--lesson", "98")
    assert code == 0 and "OK" in out, out
    refs = root / "physical_ai" / "lesson98_fake" / "refs.toml"
    refs.write_text(refs.read_text().replace('"4.2.x"', '"4.3.x"').replace("Tested Versions", "Other"))
    code, out, _ = check(root, "cite", "--lesson", "98")
    assert code == 1 and "fact '4.3.x' not on the page" in out and "no heading 'Other'" in out


def test_copycheck_finds_a_copied_sentence_and_a_copied_code_line(tmp_path):
    root = make_course(tmp_path / "repo")
    add_mirror(root)
    code, out, _ = check(root, "copycheck", "--lesson", "98")
    assert code == 0 and "0 findings" in out, out
    readme = root / "physical_ai" / "lesson98_fake" / "README.md"
    readme.write_text(README + "\nThe fake course used Widget 4.2.x with these twelve words that a lesson must"
                               " never copy.\n\n    python -m widget.examples run_the_long_example --flag value"
                               " --other-flag\n")
    code, out, _ = check(root, "copycheck", "--lesson", "98")
    assert code == 1 and "shared words with fakepath/intro/page" in out and "code line equals" in out, out
    code, out, _ = check(root, "copycheck", "--words", "30", "--chars", "200", "--lesson", "98")
    assert code == 0, out                                                # longer thresholds: no finding


def test_audit_checks_results_keys_links_and_labels(tmp_path):
    root = make_course(tmp_path / "repo")
    lesson = root / "physical_ai" / "lesson98_fake"
    code, out, _ = check(root, "audit", "--lesson", "98")
    assert code == 1 and "no figures/results.json" in out
    (lesson / "figures").mkdir()
    meta = {"lesson": "lesson98_fake", "target": "solution", "date": "2026-11-30", "versions": {}, "device": "cpu"}
    (lesson / "figures" / "results.json").write_text(json.dumps({"meta": meta, "sources": {"a.b": "closed form"},
                                                                 "a": {"b": 1.5}}))
    code, out, _ = check(root, "audit", "--lesson", "98")
    assert code == 0, out
    (lesson / "README.md").write_text(README + "\nPlain words: key `a.c`. See [missing](missing.md).\n")
    code, out, _ = check(root, "audit", "--lesson", "98")
    assert code == 1 and "'a.c'" in out and "missing.md" in out and "meta label" in out, out


# ----------------------------------------------------------------------------------------------- course.py


def test_lesson_lookup_and_loader():
    assert course.lesson_number("lesson05_urdf_to_usd") == 5 and course.lesson_number("07") == 7
    d = course.lesson_dir("00")
    assert d.name == "lesson00_setup" and course.lesson_dir(d / "tests" / "test_lesson00.py") == d
    sol, ex = course.load("00", "solution"), course.load(d, "exercise")
    assert sol.__name__ == "physical_ai.lesson00_setup.solution" and ex is not sol
    assert sys.modules[sol.__name__] is sol and course.sibling(d, "helpers") is sol.helpers
    with pytest.raises(ValueError):
        course.target_name("answer")
    meta = course.lesson_meta("00")
    assert meta["env"] == "pora" and meta["id"] == "lesson00_setup" and isinstance(meta["budget_tests_s"], int)


def test_write_results_rewrites_paths_and_refuses_private_ones(tmp_path, monkeypatch):
    root = make_course(tmp_path / "repo")
    lesson = root / "physical_ai" / "lesson98_fake"
    monkeypatch.setenv("IMV_DATA", str(tmp_path / "data"))
    data_file = str(tmp_path / "data" / "physical_ai" / "lesson98" / "x.csv")
    inside = str(course.ROOT / "lesson00_setup" / "README.md")
    out = course.write_results(lesson, {"r": {"data": data_file, "code": inside, "speed": "9.81 m/s^2"}},
                               {"r.data": "a test"}, versions={"numpy": "2"})
    data = json.loads(out.read_text())
    assert out == lesson / "figures" / "results.json"
    assert data["r"] == {"data": "$IMV_DATA/physical_ai/lesson98/x.csv",
                         "code": "physical_ai/lesson00_setup/README.md", "speed": "9.81 m/s^2"}
    assert data["meta"]["lesson"] == "lesson98_fake" and data["meta"]["target"] == "solution"
    assert data["sources"] == {"r.data": "a test"}
    assert course.write_results(lesson, {"x": 1}, {}, quick=True).parent.name == "quick"
    assert course.write_results(lesson, {"x": 1}, {}, gpu=True).name == "results_gpu.json"
    with pytest.raises(KeyError):
        course.write_results(lesson, {"r": 1}, {"r.missing": "nowhere"})
    with pytest.raises(ValueError):
        course.write_results(lesson, {"p": "/etc/passwd"}, {})
    with pytest.raises(ValueError):
        course.write_results(lesson, {"host": f"ran on {course.socket.gethostname()}"}, {})
    with pytest.raises(ValueError):
        course.write_results(lesson, {"meta": {}}, {})


def test_scrub_keeps_the_word_root_when_the_account_is_root(monkeypatch):
    """A container runs as the account root. The word "root" in a result names no person."""
    monkeypatch.setattr(course.getpass, "getuser", lambda: "root")
    course._private_names.cache_clear()
    try:
        assert "root" not in course._private_names()
        assert course.scrub("the root link of the URDF") == "the root link of the URDF"
    finally:
        course._private_names.cache_clear()


def test_scrub_refuses_the_name_of_a_personal_account(monkeypatch):
    monkeypatch.setattr(course.getpass, "getuser", lambda: "alice.example")
    course._private_names.cache_clear()
    try:
        with pytest.raises(ValueError):
            course.scrub("written by alice.example")
    finally:
        course._private_names.cache_clear()


def test_lookup_walks_dicts_and_lists():
    r = {"a": {"b": [10, {"c": 3}]}}
    assert course.lookup(r, "a.b.1.c") == 3 and course.lookup(r, "a.b.0") == 10
    with pytest.raises(KeyError):
        course.lookup(r, "a.x")


def test_forbidden_uses_finds_direct_aliased_and_indirect_uses(tmp_path):
    f = tmp_path / "m.py"
    f.write_text(textwrap.dedent("""
        import json
        from packaging.utils import parse_wheel_filename as pwf
        import packaging.tags

        def clean(x):
            return json.dumps(x)

        def direct(x):
            return packaging.tags.sys_tags()

        def aliased(x):
            return pwf(x)

        def _helper(x):
            import packaging.version as V
            return V.Version(x)

        def indirect(x):
            return _helper(x)

        def by_name(x):
            return __import__("importlib").import_module("packaging.tags")
    """))
    assert course.forbidden_uses(f, "clean", ["packaging"]) == []
    for name in ("direct", "aliased", "indirect", "by_name"):
        assert course.forbidden_uses(f, name, ["packaging"]), name
    assert course.forbidden_uses(f, "direct", ["packaging.utils"]) == []
    with pytest.raises(KeyError):
        course.forbidden_uses(f, "absent", ["packaging"])


def test_devices_from_nvidia_smi_and_the_hidden_gpu(monkeypatch):
    text = "0, NVIDIA A100-SXM4-80GB, 8.0\n1, Tesla V100-PCIE-32GB, 7.0\nNo devices were found\n"
    devices = course.parse_smi(text)
    assert [d["cc"] for d in devices] == [(8, 0), (7, 0)]
    monkeypatch.setattr(course, "cuda_devices", lambda: devices[1:])
    assert not course.have_gpu() and course.have_gpu((7, 0))
    monkeypatch.undo()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert course.cuda_devices() == []


def test_interpreters(monkeypatch):
    assert course.interpreter("current") == [sys.executable]
    assert course.interpreter("venv:no/such/venv") is None
    assert course.interpreter("no-such-pixi-environment") is None
    monkeypatch.setenv("PAI_ORACLE_FAKE", sys.executable)
    assert course.interpreter("fake") == [sys.executable]
    assert course.run_json("current", "import json; print(json.dumps({'ok': 1}))") == {"ok": 1}
    env = course.child_env(unset=("PYTHONNOUSERSITE",))
    assert "PYTHONNOUSERSITE" not in env and env["CUDA_VISIBLE_DEVICES"] == ""
    assert course.child_env(gpu=True).get("CUDA_VISIBLE_DEVICES") == os.environ.get("CUDA_VISIBLE_DEVICES")


def test_page_url_pattern_and_private_copy(monkeypatch, tmp_path):
    assert course.path_folder("NEW") == "getting-started-with-newton"
    page = ("getting-started-with-newton", "getting-started/setup")
    expected = "https://docs.nvidia.com/learning/physical-ai/getting-started-with-newton/latest/getting-started/setup.html"
    if course.have_private():
        assert course.page_url(*page) == course.page_entry(*page)["url"] == expected
        assert course.page_path(*page).is_file()
    monkeypatch.setattr(course, "MIRROR", tmp_path / "none")
    assert not course.have_private() and course.page_url(*page) == expected


def test_seed_is_a_stable_crc32():
    assert course.seed("test_x") == zlib.crc32(b"test_x") and course.seed("a") != course.seed("b")


def test_common_plots_write_a_png_and_a_gif(tmp_path):
    import numpy as np
    from PIL import Image

    from physical_ai.common import plots
    fig, ax = plots.figure()
    ax.plot([0, 1], [0, 1], color=plots.COLORS["state"])
    png = plots.save(fig, tmp_path / "a.png")
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    fig, ax = plots.figure(2.0, 1.5)
    first = plots.frame_of(fig)
    assert first.dtype == np.uint8 and first.shape[2] == 3
    frames = [first] + [np.full_like(first, 40 * k) for k in range(1, 4)] + [np.zeros(first.shape)]
    with Image.open(plots.gif(frames, tmp_path / "a.gif", fps=10)) as im:
        assert im.n_frames == 5 and im.info["duration"] == 100
    with pytest.raises(ValueError):
        plots.gif([], tmp_path / "none.gif")


def test_data_folder_follows_imv_data(monkeypatch, tmp_path):
    monkeypatch.setenv("IMV_DATA", str(tmp_path))
    assert course.data_dir(13) == tmp_path / "physical_ai" / "lesson13"
    assert course.data_dir("lesson04_drop_test") == tmp_path / "physical_ai" / "lesson04"
