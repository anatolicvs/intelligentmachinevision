"""Tests of lesson 00 (ours). They run against solution.py, or against exercise.py with PAI_TARGET=exercise.

Oracles: pixi.lock (read a second time with PyYAML), the package `packaging` (the tag rules of pip), pip itself,
Newton's own example check (test_final of basic_pendulum) and the GPU targets of the installed torch build.
"""

import os
import pathlib
import platform
import re
import subprocess
import sys

import pytest

from physical_ai import course

helpers = course.sibling(__file__, "helpers")
ENVS = list(helpers.LESSON_ENVS)


# ---------------------------------------------------------------- oracles
def yaml_lock_versions(env: str, platform_prefix: str = "linux-64") -> dict[str, str]:
    """pixi.lock read by PyYAML: name -> version of one environment (the second reader of the lock)."""
    import yaml
    data = yaml.load((course.REPO / "pixi.lock").read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    meta = {}
    for p in data["packages"]:
        if "conda" in p:
            stem = re.sub(r"\.(conda|tar\.bz2)$", "", p["conda"].rsplit("/", 1)[-1])
            name, version, _ = stem.rsplit("-", 2)
            meta[p["conda"]] = (name, version)
        else:
            meta[p["pypi"]] = (str(p["name"]), str(p["version"]))
    plats = data["environments"][env]["packages"]
    key = next(k for k in plats if k.startswith(platform_prefix))
    return dict(meta[e.get("conda") or e.get("pypi")] for e in plats[key])


def oracle_verdict(wheel: str, host: set) -> tuple[bool, list[str]]:
    """packaging: installable, and the blocking parts found by substitution of one part at a time."""
    from packaging.tags import Tag
    from packaging.utils import parse_wheel_filename
    wtags = parse_wheel_filename(wheel)[3]
    if wtags & host:
        return True, []
    platforms = {t.platform for t in host}
    pairs = {(t.interpreter, t.abi) for t in host}
    out = []
    if not any(Tag(t.interpreter, t.abi, p) in host for t in wtags for p in platforms):
        out.append("python")
    if not any(Tag(i, a, t.platform) in host for t in wtags for i, a in pairs):
        out.append("platform")
    return False, out


def synthetic_host(py: tuple[int, int], glibc_minor: int, arch: str = "x86_64") -> set:
    """The tags of a CPython `py` on a Linux host with glibc 2.`glibc_minor`, built by packaging."""
    from packaging import tags
    legacy = {17: "manylinux2014", 12: "manylinux2010", 5: "manylinux1"}
    plats = []
    for minor in range(glibc_minor, 4, -1):
        plats.append(f"manylinux_2_{minor}_{arch}")
        if minor in legacy:
            plats.append(f"{legacy[minor]}_{arch}")
    plats.append(f"linux_{arch}")
    interp = f"cp{py[0]}{py[1]}"
    return set(tags.cpython_tags(py, abis=[interp], platforms=plats)) | set(tags.compatible_tags(py, interp, plats))


def host_set() -> set:
    from packaging import tags
    return set(tags.sys_tags())


# ---------------------------------------------------------------- Ex 1: the record of an environment
def test_ex1_probe_reports_this_interpreter(mod):
    record = mod.probe(["pytest", "no-such-distribution-pai"])
    assert record["python"] == platform.python_version()
    assert pathlib.Path(record["prefix"]) == pathlib.Path(sys.prefix).resolve()
    assert record["packages"]["no-such-distribution-pai"] == {"version": None, "file": None, "inside": None}
    pytest_info = record["packages"]["pytest"]
    assert pytest_info["version"] == pytest.__version__            # the module that runs this test
    assert pathlib.Path(pytest_info["file"]).resolve() == pathlib.Path(pytest.__file__).resolve()
    assert pytest_info["inside"] is pathlib.Path(pytest.__file__).resolve().is_relative_to(sys.prefix)


def test_ex1_drift_rules(mod):
    record = {"packages": {
        "numpy": {"version": "2.4.6", "file": "/env/numpy/__init__.py", "inside": True},      # equal: no drift
        "pytest": {"version": "9.0.2", "file": "/home/u/.local/pytest/__init__.py", "inside": False},
        "torch": {"version": "2.14.0", "file": "/env/torch/__init__.py", "inside": True},     # other version
        "newton": {"version": None, "file": None, "inside": None},                            # missing, locked
        "pyarrow": {"version": None, "file": None, "inside": None},                           # missing, not locked
        "mujoco": {"version": "4.0.1", "file": "/env/mujoco/__init__.py", "inside": True},    # not locked
        "rclpy": {"version": "7.1.12", "file": "/env/rclpy/__init__.py", "inside": True},     # lock name differs
    }}
    locked = {"numpy": "2.4.6", "pytest": "9.0.2", "torch": "2.15.0", "newton": "1.8.0", "ros2-rclpy": "7.1.12"}
    assert mod.drift(record, locked) == ["mujoco", "newton", "pytest", "torch"]


def test_ex1_a_user_site_package_shadows_the_locked_one(mod, tmp_path):
    """A fake pytest 0.0.1 in a user site folder wins over the locked pytest, unless PYTHONNOUSERSITE=1."""
    helpers.fake_user_site(tmp_path)
    locked = helpers.lock_versions("pora")
    shadowed = helpers.probe_with_user_site(tmp_path, nousersite=False)
    assert shadowed["user_site"] is True
    assert shadowed["packages"]["pytest"]["version"] == "0.0.1"
    assert shadowed["packages"]["pytest"]["inside"] is False
    assert "pytest" in mod.drift(shadowed, locked)
    clean = helpers.probe_with_user_site(tmp_path, nousersite=True)
    assert clean["user_site"] is False
    assert clean["packages"]["pytest"]["version"] == locked["pytest"]
    assert mod.drift(clean, locked) == []


@pytest.mark.parametrize("env", ENVS)
def test_ex1_every_lesson_environment_matches_the_lock(mod, env):
    """The facts test of this lesson: each environment imports what pixi.lock pins, and ignores the user site."""
    if course.interpreter("pixi:" + env) is None:
        pytest.skip(f"missing interpreter pixi:{env}")
    record = helpers.report(env)
    locked = yaml_lock_versions(env)
    assert record["python"] == locked["python"]
    assert record["user_site"] is False and record["nousersite"] == "1"    # set by pixi.toml, not by the test
    assert mod.drift(record, locked) == []


def test_helper_lock_reader_equals_pyyaml():
    for env in ENVS + ["default", "gpusim", "media"]:
        assert helpers.lock_versions(env) == yaml_lock_versions(env), env


# ---------------------------------------------------------------- Ex 2: the record of a run
def test_ex2_command_is_headless_test_mode_and_pinned(mod):
    argv = mod.check_command("basic_pendulum", "cpu")
    assert argv[:3] == ["-m", "newton.examples", "basic_pendulum"]
    assert argv[argv.index("--viewer") + 1] == "null"
    assert argv[argv.index("--device") + 1] == "cpu"
    assert "--test" in argv and "--num-frames" not in argv
    assert mod.check_command("basic_pendulum", "cuda:0")[argv.index("--device") + 1] == "cuda:0"


KNOWN_LOG = """\
Warp 1.19.0 initialized:
   CUDA Toolkit 12.9, Driver 13.2
   Devices:
     "cpu"      : "x86_64"
     "cuda:0"   : "Some GPU" (80 GiB, sm_80, mempool enabled)
   Kernel cache:
     /tmp/kernel_cache
Module alpha 1a2b3c4 load on device 'cuda:0' took 1500.25 ms  (compiled)
Module beta 5d6e7f8 load on device 'cuda:0' took 2.50 ms  (cached)
Module gamma_kernel_0a1b2c3d 9a8b7c6 load on device 'cuda:0' took 700.00 ms  (compiled)
"""


def test_ex2_read_run_counts_a_known_log(mod):
    assert mod.read_run(KNOWN_LOG) == {"warp": "1.19.0", "devices": ["cpu", "cuda:0"], "modules": 3, "compiled": 2,
                                       "cached": 1, "compile_ms": 2200.25, "load_device": "cuda:0"}
    mixed = KNOWN_LOG + "Module delta 0000000 load on device 'cpu' took 1.00 ms  (cached)\n"
    assert mod.read_run(mixed)["load_device"] == "mixed"
    empty = mod.read_run("no Warp output")
    assert empty == {"warp": None, "devices": [], "modules": 0, "compiled": 0, "cached": 0, "compile_ms": 0,
                     "load_device": None}


@pytest.mark.oracle("pixi:newton")
def test_ex2_newton_check_passes_on_the_pinned_cpu(mod):
    """Newton's own check (test_final of the example) is the oracle; exit status 0 means it holds."""
    run = helpers.newton_run(mod.check_command(helpers.EXAMPLE, "cpu"))
    record = mod.read_run(run["log"])
    assert run["exit"] == 0, course.tail(run["log"])
    assert record["load_device"] == "cpu" and "cpu" in record["devices"]
    assert record["modules"] > 0 and record["compiled"] + record["cached"] == record["modules"]
    assert record["warp"] == helpers.lock_versions("newton")["warp-lang"].split("+")[0]


@pytest.mark.oracle("pixi:newton")
def test_ex2_only_test_mode_runs_the_check(mod):
    """The source pitfall of Ex 2: exit 0 without --test says that the example ran, not that its check holds.

    The check of basic_pendulum holds for its default frame count. After 60 frames a link is outside the area
    that the check allows: test mode exits 1, and the same run without test mode exits 0.
    """
    argv = mod.check_command(helpers.EXAMPLE, "cpu") + ["--num-frames", "60"]
    with_check = helpers.newton_run(argv)
    without_check = helpers.newton_run([a for a in argv if a != "--test"])
    assert with_check["exit"] == 1 and "pendulum links in correct area" in with_check["log"]
    assert without_check["exit"] == 0


@pytest.mark.slow
@pytest.mark.oracle("pixi:newton")
def test_ex2_a_cold_cache_compiles_every_module(mod):
    cold, warm = helpers.cold_and_warm(mod.check_command(helpers.EXAMPLE, "cpu"))
    a, b = mod.read_run(cold["log"]), mod.read_run(warm["log"])
    assert cold["exit"] == 0 and warm["exit"] == 0
    assert a["modules"] == b["modules"] > 0
    assert a["compiled"] == a["modules"]          # an empty cache must compile every module
    assert b["compiled"] == 0                     # the second run finds each module in the cache
    assert warm["seconds"] < cold["seconds"]


@pytest.mark.gpu
@pytest.mark.oracle("pixi:newton")
def test_ex2_newton_check_on_a_gpu_and_the_cpu_pin(mod):
    gpu = helpers.newton_run(mod.check_command(helpers.EXAMPLE, "cuda:0"), gpu=True)
    record = mod.read_run(gpu["log"])
    assert gpu["exit"] == 0, course.tail(gpu["log"])
    assert record["load_device"] == "cuda:0"
    pinned = mod.read_run(helpers.newton_run(mod.check_command(helpers.EXAMPLE, "cpu"), gpu=True)["log"])
    assert "cuda:0" in pinned["devices"] and pinned["load_device"] == "cpu"     # a GPU is there, the pin wins


# ---------------------------------------------------------------- Ex 3: which wheels this host accepts
def test_ex3_the_named_wheels_on_python_3_11_with_glibc_2_34(mod):
    """The host of the cluster nodes, built by packaging: the facts hold on any machine."""
    host = synthetic_host((3, 11), 34)
    supported = sorted(str(t) for t in host)
    expected = {"isaacsim 5.1": ["platform"], "isaacsim 4.5": ["python"], "open3d 0.20": ["platform"],
                "open3d 0.19": []}
    for name, wheel in helpers.WHEELS.items():
        assert mod.installable(wheel, supported) is (expected[name] == []), name
        assert mod.blocking_parts(wheel, supported) == expected[name], name
        assert (mod.installable(wheel, supported), mod.blocking_parts(wheel, supported)) == \
            oracle_verdict(wheel, host), name
    newer = sorted(str(t) for t in synthetic_host((3, 11), 35))           # glibc 2.35, as in a container
    assert mod.installable(helpers.WHEELS["isaacsim 5.1"], newer)
    older_python = sorted(str(t) for t in synthetic_host((3, 10), 34))
    assert mod.installable(helpers.WHEELS["isaacsim 4.5"], older_python)


def test_ex3_agrees_with_packaging_on_every_wheel_of_the_lock(mod):
    host = host_set()
    supported = helpers.host_tags()
    wheels = helpers.lock_wheels() + list(helpers.WHEELS.values())
    assert len(wheels) > 300
    for wheel in wheels:
        assert (mod.installable(wheel, supported), mod.blocking_parts(wheel, supported)) == \
            oracle_verdict(wheel, host), wheel


def test_ex3_agrees_with_packaging_on_a_grid(mod):
    host = host_set()
    supported = helpers.host_tags()
    pythons = ["cp310", "cp311", "cp312", "py3", "py311", "py2.py3", "cp39.cp310.cp311"]
    abis = ["none", "abi3", "cp311", "cp310"]
    plats = ["any", "linux_x86_64", "manylinux_2_17_x86_64", "manylinux2014_x86_64", "manylinux_2_34_x86_64",
             "manylinux_2_35_x86_64", "manylinux_2_28_aarch64", "win_amd64", "macosx_11_0_arm64",
             "manylinux_2_17_x86_64.manylinux_2_39_x86_64"]
    for py in pythons:
        for abi in abis:
            for plat in plats:
                wheel = f"demo-1.0-{py}-{abi}-{plat}.whl"
                assert (mod.installable(wheel, supported), mod.blocking_parts(wheel, supported)) == \
                    oracle_verdict(wheel, host), wheel


def test_helper_parse_wheel_equals_packaging():
    from packaging.utils import canonicalize_name, parse_wheel_filename
    from packaging.version import Version
    for wheel in helpers.lock_wheels() + list(helpers.WHEELS.values()):
        name, version, build, tags = helpers.parse_wheel(wheel)
        o_name, o_version, o_build, o_tags = parse_wheel_filename(wheel)
        assert canonicalize_name(name) == o_name and Version(version) == o_version, wheel
        assert tags == {str(t) for t in o_tags}, wheel
        assert (build == "") == (o_build == ()), wheel


def test_helper_platform_ceiling_is_the_glibc_version():
    ceiling = max(int(m.group(1)) for t in helpers.host_tags() for m in [re.search(r"manylinux_2_(\d+)_", t)] if m)
    assert (2, ceiling) == helpers.glibc()


def test_helper_tag_count_closed_form():
    """CPython 3.m on glibc 2.g, x86_64: (2m + 3) python and ABI pairs times g platforms, plus m + 3 "any" tags.

    Platforms: manylinux_2_5 to manylinux_2_g (g - 4), 3 old aliases (manylinux1, 2010, 2014) and linux_x86_64.
    Pairs: cp3m with cp3m, abi3 and none (3); abi3 of cp32 to cp3(m-1) (m - 2); py3m, py3 and py30 to py3(m-1) (m + 2).
    """
    if platform.python_implementation() != "CPython" or platform.machine() != "x86_64" or helpers.glibc()[1] < 17:
        pytest.skip("the closed form covers CPython on glibc 2.17 or newer, x86_64")
    m, g = sys.version_info.minor, helpers.glibc()[1]
    supported = helpers.host_tags()
    assert len({t.rsplit("-", 1)[1] for t in supported} - {"any"}) == g
    assert len(supported) == (2 * m + 3) * g + m + 3


def test_helper_pip_and_packaging_give_the_same_tag_set():
    """pip installs by the same tag set. Same set, other order: compare sets, not lists."""
    proc = subprocess.run([sys.executable, "-m", "pip", "debug", "--verbose"], capture_output=True, text=True,
                          env=course.child_env())
    if proc.returncode != 0:
        pytest.skip("no pip in this environment")
    count = int(re.search(r"Compatible tags: (\d+)", proc.stdout).group(1))
    pip_tags = re.findall(r"^\s+(\S+-\S+-\S+)\s*$", proc.stdout.split("Compatible tags:")[1], re.M)
    assert len(pip_tags) == count
    assert set(pip_tags) == set(helpers.host_tags())


# ---------------------------------------------------------------- the GPU rule (helper)
def test_helper_gpu_rule_matches_the_torch_build():
    build = helpers.torch_build()
    arch = build["arch"]
    for cc in [(7, 0), (7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)]:
        covered = any(a == f"sm_{cc[0]}{m}" for m in range(cc[1] + 1) for a in arch)
        assert helpers.gpu_ok(cc, arch) is covered, (cc, arch)
    assert helpers.gpu_ok((8, 6), ["compute_80"]) and not helpers.gpu_ok((7, 5), ["compute_80"])
    assert helpers.gpu_ok((9, 0), ["sm_90a"]) and not helpers.gpu_ok((10, 0), ["sm_90a"])
    if build["cuda"] and int(build["cuda"].split(".")[0]) >= 13:
        assert not helpers.gpu_ok((7, 0), arch)        # a CUDA 13 build carries no code for compute capability 7.0


@pytest.mark.gpu(min_cc=(3, 0))
def test_helper_gpu_rule_predicts_a_real_kernel_launch():
    import torch
    assert torch.cuda.is_available()              # true on any visible GPU, also on one that the build cannot use
    cc = torch.cuda.get_device_capability(0)
    predicted = helpers.gpu_ok(cc, torch.cuda.get_arch_list())
    try:
        launched = float((torch.ones(4, device="cuda:0") + 1).sum().item()) == 8.0
    except Exception:  # noqa: BLE001 - "no kernel image is available" on a GPU that the build does not cover
        launched = False
    assert predicted is launched, (cc, torch.cuda.get_arch_list())


def test_no_test_picks_a_gpu_by_itself():
    """check.py hides the GPU in CPU runs. A test that needs one says so with the marker gpu."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        assert course.cuda_devices() == [] and not course.have_gpu((0, 0))
    else:
        pytest.skip("this run does not hide the GPU (not started by check.py run)")
