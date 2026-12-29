"""Tests of integrations/cosmos3/glibc_audit.py (ours). CPU only, no cosmos-framework necessary.

Run from the repository root:
    python3 -m pytest -q -p no:cacheprovider integrations/cosmos3/tests/test_glibc_audit.py
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import glibc_audit as ga  # noqa: E402
from elf_builder import build_elf  # noqa: E402


def write_system(directory: Path, **libraries: bytes) -> ga.SystemLibraries:
    """Write fake system libraries into a directory and return the lookup object."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in libraries.items():
        (directory / name).write_bytes(data)
    return ga.SystemLibraries([directory])


@pytest.fixture
def node_234(tmp_path: Path) -> ga.SystemLibraries:
    """A RHEL 9 node like ours: glibc 2.34 with a few GLIBC_2.35 symbols, libstdc++ up to GLIBCXX_3.4.29."""
    return write_system(
        tmp_path / "lib64",
        **{
            "libc.so.6": build_elf(
                defined=["GLIBC_2.2.5", "GLIBC_2.17", "GLIBC_2.34", "GLIBC_2.35"],
                defined_symbols=[("memcpy", "GLIBC_2.17"), ("pthread_create", "GLIBC_2.2.5"),
                                 ("pthread_create", "GLIBC_2.34"), ("__memcmpeq", "GLIBC_2.35")],
            ),
            "libpthread.so.0": build_elf(defined=["GLIBC_2.2.5"]),
            "libm.so.6": build_elf(defined=["GLIBC_2.2.5", "GLIBC_2.29"], defined_symbols=[("exp", "GLIBC_2.29")]),
            "libstdc++.so.6": build_elf(defined=["GLIBCXX_3.4", "GLIBCXX_3.4.29", "CXXABI_1.3.13"]),
            "libcudnn_graph.so.9": build_elf(defined=["libcudnn_graph.so.9"], defined_symbols=[("old", "libcudnn_graph.so.9")]),
        },
    )


def test_version_key_sorts_numbers_not_text():
    assert ga.version_key("2.34") > ga.version_key("2.9")
    assert ga.highest(["GLIBC_2.9", "GLIBC_2.34", "GLIBC_2.4"]) == {"GLIBC": "2.34"}


def test_split_version_and_families():
    assert ga.split_version("GLIBCXX_3.4.29") == ("GLIBCXX", (3, 4, 29))
    assert ga.split_version("libcudnn_graph.so.9") is None
    assert ga.highest(["GLIBC_2.17", "GLIBCXX_3.4.30", "CXXABI_1.3.9", "OPENSSL_3.0.0"]) == {
        "GLIBC": "2.17", "GLIBCXX": "3.4.30", "CXXABI": "1.3.9"}


def test_read_elf_returns_needed_defined_and_symbols():
    data = build_elf(
        needed={"libc.so.6": ["GLIBC_2.17", "GLIBC_2.38"], "libm.so.6": ["GLIBC_2.29"]},
        undefined=[("memcpy", "GLIBC_2.17", "libc.so.6", False), ("fmod", "GLIBC_2.38", "libc.so.6", True)],
        defined=["MYLIB_1.0"],
        defined_symbols=[("my_function", "MYLIB_1.0")],
    )
    info = ga.read_elf(data)
    assert info.needed == {"libc.so.6": ["GLIBC_2.17", "GLIBC_2.38"], "libm.so.6": ["GLIBC_2.29"]}
    assert info.defined == ["MYLIB_1.0"]
    assert ("memcpy", "GLIBC_2.17", "libc.so.6", False) in info.undefined_symbols
    assert ("fmod", "GLIBC_2.38", "libc.so.6", True) in info.undefined_symbols
    assert info.defined_symbols == {("my_function", "MYLIB_1.0")}


def test_a_file_that_is_no_elf_gives_nothing(tmp_path: Path):
    assert ga.read_elf(b"not an ELF file") == ga.ElfInfo()
    assert ga.read_elf(build_elf()[:40]) == ga.ElfInfo()        # a cut header
    text = tmp_path / "data.so"
    text.write_text("plain text with the suffix .so")
    assert ga.read_elf_file(text) is None


def test_missing_version_is_found(node_234):
    """The case of the docs: a wheel that needs a glibc newer than the node."""
    info = ga.read_elf(build_elf(needed={"libc.so.6": ["GLIBC_2.17", "GLIBC_2.38"]},
                                 undefined=[("memcpy", "GLIBC_2.17", "libc.so.6", False)]))
    result = ga.check_file(info, node_234)
    assert result["needs"] == {"GLIBC": "2.38"}
    assert result["missing_versions"] == ["GLIBC_2.38 (libc.so.6)"]
    assert result["missing_symbols"] == []


def test_version_exists_but_symbol_is_missing(node_234):
    """RHEL 9: GLIBC_2.35 exists with a few symbols only. The symbol decides."""
    present = ga.read_elf(build_elf(needed={"libc.so.6": ["GLIBC_2.35"]}, undefined=[("__memcmpeq", "GLIBC_2.35", "libc.so.6", False)]))
    absent = ga.read_elf(build_elf(needed={"libc.so.6": ["GLIBC_2.35"]}, undefined=[("fmaximum", "GLIBC_2.35", "libc.so.6", False)]))
    assert ga.check_file(present, node_234)["missing_symbols"] == []
    assert ga.check_file(present, node_234)["missing_versions"] == []
    assert ga.check_file(absent, node_234)["missing_symbols"] == ["fmaximum@GLIBC_2.35 (libc.so.6)"]


def test_symbol_that_moved_into_libc_is_not_a_finding(node_234):
    """Regression: old wheels name libpthread.so.0 for pthread_create. glibc 2.34 has it in libc.so.6."""
    info = ga.read_elf(build_elf(needed={"libpthread.so.0": ["GLIBC_2.2.5"]},
                                 undefined=[("pthread_create", "GLIBC_2.2.5", "libpthread.so.0", False)]))
    result = ga.check_file(info, node_234)
    assert result["missing_versions"] == [] and result["missing_symbols"] == []


def test_weak_symbol_and_weak_version_are_optional(node_234):
    weak_symbol = ga.read_elf(build_elf(needed={"libc.so.6": ["GLIBC_2.35"]}, undefined=[("fmaximum", "GLIBC_2.35", "libc.so.6", True)]))
    weak_version = ga.read_elf(build_elf(needed={"libc.so.6": ["GLIBC_2.38"]}, weak_versions={("libc.so.6", "GLIBC_2.38")}))
    assert ga.check_file(weak_symbol, node_234)["missing_symbols"] == []
    assert ga.check_file(weak_version, node_234)["missing_versions"] == []


def test_versions_of_wheel_libraries_do_not_count(node_234):
    """Regression: libcudnn_cnn.so.9 needs symbols of libcudnn_graph.so.9. The node has another cuDNN in /lib64."""
    info = ga.read_elf(build_elf(needed={"libcudnn_graph.so.9": ["libcudnn_graph.so.9"]},
                                 undefined=[("new_symbol", "libcudnn_graph.so.9", "libcudnn_graph.so.9", False)]))
    result = ga.check_file(info, node_234)
    assert result["missing_versions"] == [] and result["missing_symbols"] == []


def test_library_that_the_node_does_not_have_is_skipped(node_234):
    info = ga.read_elf(build_elf(needed={"libcudart.so.13": ["libcudart.so.13"], "libother.so.1": ["GLIBC_9.9"]}))
    result = ga.check_file(info, node_234)
    assert result["missing_versions"] == []


def test_cxx_library_version(node_234):
    info = ga.read_elf(build_elf(needed={"libstdc++.so.6": ["GLIBCXX_3.4.29", "GLIBCXX_3.4.30", "CXXABI_1.3.13"]}))
    result = ga.check_file(info, node_234)
    assert result["missing_versions"] == ["GLIBCXX_3.4.30 (libstdc++.so.6)"]
    assert result["needs"] == {"GLIBCXX": "3.4.30", "CXXABI": "1.3.13"}


def make_site(tmp_path: Path) -> Path:
    """A fake site-packages directory with two wheels: one loads on the node, one does not."""
    site = tmp_path / "site-packages"
    for name, needs in (("goodpkg", ["GLIBC_2.17"]), ("newpkg", ["GLIBC_2.17", "GLIBC_2.38"])):
        (site / name).mkdir(parents=True)
        (site / name / "_core.cpython-313-x86_64-linux-gnu.so").write_bytes(build_elf(needed={"libc.so.6": needs}))
        (site / name / "__init__.py").write_text("")
        info = site / f"{name}-1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
        (info / "RECORD").write_text(f"{name}/_core.cpython-313-x86_64-linux-gnu.so,,\n{name}/__init__.py,,\n")
    (site / "stray.so").write_bytes(build_elf(needed={"libc.so.6": ["GLIBC_2.17"]}))
    (site / "notes.so.txt").write_text("no ELF")
    return site


def test_audit_names_the_wheel_of_each_file(tmp_path: Path, node_234):
    rows = ga.audit(make_site(tmp_path), node_234)
    by_file = {row["file"]: row for row in rows}
    assert len(rows) == 3                                   # the text file is no ELF file
    assert by_file["goodpkg/_core.cpython-313-x86_64-linux-gnu.so"]["wheel"] == "goodpkg 1.0"
    assert by_file["newpkg/_core.cpython-313-x86_64-linux-gnu.so"]["missing_versions"] == ["GLIBC_2.38 (libc.so.6)"]
    assert by_file["stray.so"]["wheel"] == "(no RECORD entry)"
    wheels = ga.summarize(rows)
    assert wheels["newpkg 1.0"]["needs"] == {"GLIBC": "2.38"}
    assert [item["file"] for item in wheels["newpkg 1.0"]["blocked_files"]] == ["newpkg/_core.cpython-313-x86_64-linux-gnu.so"]
    assert wheels["goodpkg 1.0"]["blocked_files"] == []


def test_site_packages_finds_the_directory_of_an_environment(tmp_path: Path):
    inner = tmp_path / "venv" / "lib" / "python3.13" / "site-packages"
    inner.mkdir(parents=True)
    assert ga.site_packages(tmp_path / "venv") == [inner]
    assert ga.site_packages(inner) == [inner]


def test_main_writes_json_and_returns_1_for_a_blocked_wheel(tmp_path: Path, node_234, capsys):
    site = make_site(tmp_path)
    out = tmp_path / "audit.json"
    code = ga.main(["--site", str(site), "--system-lib-dir", str(tmp_path / "lib64"), "--json", str(out)])
    assert code == 1
    result = json.loads(out.read_text())
    assert result["blocked"] == ["newpkg 1.0"]
    assert result["system"]["GLIBC"] == "2.35" and result["system"]["GLIBCXX"] == "3.4.29"
    assert "BLOCKED newpkg 1.0: 1 of 1 files" in capsys.readouterr().out


def test_main_returns_0_when_every_wheel_loads(tmp_path: Path, node_234):
    site = tmp_path / "site-packages"
    site.mkdir()
    (site / "fine.so").write_bytes(build_elf(needed={"libc.so.6": ["GLIBC_2.34"]}))
    assert ga.main(["--site", str(site), "--system-lib-dir", str(tmp_path / "lib64")]) == 0


@pytest.mark.skipif(platform.system() != "Linux" or platform.machine() != "x86_64", reason="reads the real libc of an x86-64 Linux node")
def test_real_node_python_loads_on_its_own_system():
    """The Python that runs this test loads here, so the audit must find nothing for it."""
    system = ga.SystemLibraries()
    libc = system.get("libc.so.6")
    if libc is None:
        pytest.skip("no libc.so.6 in the standard directories")
    assert "GLIBC" in system.limits()
    assert ("memcpy", "GLIBC_2.14") in libc.defined_symbols
    info = ga.read_elf_file(Path(sys.executable).resolve())
    if info is not None and info.needed:
        result = ga.check_file(info, system)
        assert result["missing_versions"] == [] and result["missing_symbols"] == []
