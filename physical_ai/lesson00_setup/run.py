"""Lesson 00: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root):
  pixi run --frozen -e pora python physical_ai/lesson00_setup/run.py                     # our solution
  pixi run --frozen -e pora python physical_ai/lesson00_setup/run.py --target exercise   # your exercise.py
  pixi run --frozen -e pora python physical_ai/lesson00_setup/run.py --quick             # no cold-cache run
  pixi run --frozen -e pora python physical_ai/lesson00_setup/run.py --gpu               # the GPU part

Parts:
  1. Ex 1: the record of each lesson environment against pixi.lock (nested pixi run); a fake user site folder
     with and without PYTHONNOUSERSITE.
  2. Ex 2: Newton's own check of basic_pendulum on the pinned CPU device, with a cold and a warm kernel cache.
  3. Ex 3: the verdict of four wheels on this host; the tag set of this interpreter; pip against packaging.
  4. The GPU rule: which compute capabilities the torch build of pora covers.
  --gpu: the Newton check on cuda:0 (cold and warm cache), the CPU pin with a visible GPU, and the GPU rule
         against a real kernel launch. Output: figures/results_gpu.json.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from physical_ai import course  # noqa: E402

CC_TABLE = [(7, 0), (7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)]


def record_part(m, h, target: str) -> dict:
    rows = {}
    for env in h.LESSON_ENVS:
        if course.interpreter("pixi:" + env) is None:
            continue
        r = h.report(env, target)
        rows[env] = {"python": r["python"], "user_site": r["user_site"], "nousersite": r["nousersite"],
                     "versions": {d: v["version"] for d, v in r["packages"].items()},
                     "drift": m.drift(r, h.lock_versions(env))}
    return rows


def user_site_part(m, h, target: str) -> dict:
    out = {}
    locked = h.lock_versions("pora")
    with tempfile.TemporaryDirectory() as tmp:
        h.fake_user_site(pathlib.Path(tmp))
        for name, flag in (("without_variable", False), ("with_variable", True)):
            r = h.probe_with_user_site(pathlib.Path(tmp), nousersite=flag, target=target)
            p = r["packages"]["pytest"]
            out[name] = {"user_site": r["user_site"], "pytest_version": p["version"], "inside": p["inside"],
                         "drift": m.drift(r, locked)}
    out["locked_pytest"] = locked["pytest"]
    return out


def run_record(m, run: dict) -> dict:
    rec = m.read_run(run["log"])
    return {"exit": run["exit"], "seconds": run["seconds"], **rec}


def newton_part(m, h, quick: bool, device: str, gpu: bool) -> dict:
    argv = m.check_command(h.EXAMPLE, device)
    if quick:
        warm = h.newton_run(argv, gpu=gpu)
        return {"example": h.EXAMPLE, "device": device, "argv": argv, "warm": run_record(m, warm)}
    cold, warm = h.cold_and_warm(argv, gpu=gpu)
    return {"example": h.EXAMPLE, "device": device, "argv": argv, "cold": run_record(m, cold),
            "warm": run_record(m, warm)}


def wheels_part(m, h) -> dict:
    supported = h.host_tags()
    glibc = h.glibc()
    manylinux = [t for t in supported if "manylinux_2_" in t]
    verdicts = {}
    for name, wheel in h.WHEELS.items():
        _, _, _, tags = h.parse_wheel(wheel)
        py, abi, plat = sorted(tags)[0].split("-")
        verdicts[name] = {"file": wheel, "python": f"{py}-{abi}", "platform": plat,
                          "installable": m.installable(wheel, supported),
                          "blocking": m.blocking_parts(wheel, supported)}
    lock = h.lock_wheels()
    pip = subprocess.run([sys.executable, "-m", "pip", "debug", "--verbose"], capture_output=True, text=True,
                         env=course.child_env())
    pip_tags = re.findall(r"^\s+(\S+-\S+-\S+)\s*$", pip.stdout.split("Compatible tags:")[-1], re.M)
    highest = max(manylinux, key=lambda t: int(re.search(r"manylinux_2_(\d+)_", t).group(1)))
    return {"host": {"python": sys.version.split()[0], "glibc": "%d.%d" % glibc, "tags": len(supported),
                     "best": supported[0], "highest_manylinux": highest.split("-")[2],
                     "pip_tags": len(pip_tags), "pip_same_set": set(pip_tags) == set(supported)},
            "verdicts": verdicts,
            "lock_wheels": {"count": len(lock), "installable_here": sum(m.installable(w, supported) for w in lock)}}


def gpu_rule_part(h) -> dict:
    build = h.torch_build()
    return {**build, "verdicts": {"%d.%d" % cc: h.gpu_ok(cc, build["arch"]) for cc in CC_TABLE}}


def gpu_launch_part(h) -> dict:
    import torch
    out = []
    for i in range(torch.cuda.device_count()):
        cc = torch.cuda.get_device_capability(i)
        try:
            launched = float((torch.ones(4, device=f"cuda:{i}") + 1).sum().item()) == 8.0
            error = None
        except Exception as exc:  # noqa: BLE001
            launched, error = False, str(exc).splitlines()[0][:120]
        out.append({"name": torch.cuda.get_device_name(i), "cc": "%d.%d" % cc,
                    "predicted": h.gpu_ok(cc, torch.cuda.get_arch_list()), "launched": launched, "error": error})
    return {"torch": torch.__version__, "devices": out}


def main() -> None:
    args = course.run_parser(__doc__, gpu=True).parse_args()
    target = course.target_name(args.target)
    m = course.load(HERE, target)
    h = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE, quick=args.quick, target=target)

    if args.gpu:
        devices = course.cuda_devices()
        results = {"devices": [{"name": d["name"], "cc": "%d.%d" % d["cc"]} for d in devices],
                   "newton_check": newton_part(m, h, args.quick, "cuda:0", gpu=True),
                   "cpu_pin_with_gpu": run_record(m, h.newton_run(m.check_command(h.EXAMPLE, "cpu"), gpu=True)),
                   "gpu_rule_launch": gpu_launch_part(h)}
        sources = {"newton_check": "Newton's own check (test_final) of basic_pendulum on cuda:0; fresh "
                                   "WARP_CACHE_PATH for the cold run; test test_ex2_newton_check_on_a_gpu_and_the_cpu_pin",
                   "cpu_pin_with_gpu": "the same check with --device cpu while the GPU is visible",
                   "gpu_rule_launch": "helpers.gpu_ok against a real torch kernel launch; "
                                      "test test_helper_gpu_rule_predicts_a_real_kernel_launch"}
        path = course.write_results(HERE, results, sources, target=target, quick=args.quick, gpu=True,
                                    device="cuda:0", versions={"torch": results["gpu_rule_launch"]["torch"]})
        print(f"wrote {path.relative_to(course.REPO)}")
        for d in results["gpu_rule_launch"]["devices"]:
            print(f"  {d['name']} cc {d['cc']}: rule {d['predicted']}, launch {d['launched']}")
        nc = results["newton_check"]
        for k in ("cold", "warm"):
            if k in nc:
                print(f"  Newton check on cuda:0, {k}: exit {nc[k]['exit']}, {nc[k]['seconds']} s, "
                      f"{nc[k]['compiled']} of {nc[k]['modules']} modules compiled")
        return

    record = record_part(m, h, target)
    user_site = user_site_part(m, h, target)
    newton = newton_part(m, h, args.quick, "cpu", gpu=True)
    wheels = wheels_part(m, h)
    gpu_rule = gpu_rule_part(h)
    results = {"record": record, "user_site": user_site, "newton_check": newton, "wheels": wheels,
               "gpu_rule": gpu_rule}
    sources = {
        "record": "helpers.report(env): probe() in each lesson environment through a nested pixi run; drift() "
                  "against helpers.lock_versions(env); test test_ex1_every_lesson_environment_matches_the_lock",
        "user_site": "helpers.fake_user_site: a fake pytest 0.0.1; test "
                     "test_ex1_a_user_site_package_shadows_the_locked_one",
        "newton_check": "Newton's own check (test_final) of basic_pendulum with --device cpu; the cold run uses an "
                        "empty WARP_CACHE_PATH; tests test_ex2_newton_check_passes_on_the_pinned_cpu and "
                        "test_ex2_a_cold_cache_compiles_every_module",
        "wheels.verdicts": "installable() and blocking_parts() on helpers.host_tags(); tests "
                           "test_ex3_the_named_wheels_on_python_3_11_with_glibc_2_34 and "
                           "test_ex3_agrees_with_packaging_on_every_wheel_of_the_lock",
        "wheels.host": "packaging.tags.sys_tags() and pip debug --verbose in pora; tests "
                       "test_helper_platform_ceiling_is_the_glibc_version and "
                       "test_helper_pip_and_packaging_give_the_same_tag_set",
        "wheels.lock_wheels": "every wheel file name of pixi.lock (helpers.lock_wheels)",
        "gpu_rule": "helpers.gpu_ok on torch.cuda.get_arch_list() of pora; test "
                    "test_helper_gpu_rule_matches_the_torch_build",
    }
    pora = record.get("pora", {}).get("versions", {})
    newton_env = record.get("newton", {}).get("versions", {})
    versions = {"torch": pora.get("torch"), "pytest": pora.get("pytest"), "newton": newton_env.get("newton"),
                "warp-lang": newton_env.get("warp-lang"), "usd-core": newton_env.get("usd-core"),
                "mujoco (newton)": newton_env.get("mujoco"), "mujoco (pora)": pora.get("mujoco")}
    path = course.write_results(HERE, results, sources, target=target, quick=args.quick, device="cpu",
                                versions=versions)

    h.plot_record(record, out / "lesson00_record.png")
    runs = {f"{k} cache": newton[k] for k in ("cold", "warm") if k in newton}
    h.plot_runs(runs, out / "lesson00_newton_check.png")
    h.plot_wheels(wheels["verdicts"], wheels["host"], out / "lesson00_wheels.png")

    print(f"wrote {path.relative_to(course.REPO)} and 3 figures in {out.relative_to(course.REPO)}/")
    for env, r in record.items():
        print(f"  {env:7} Python {r['python']}, user site {'on' if r['user_site'] else 'off'}, drift {r['drift']}")
    print(f"  fake user site: without the variable pytest {user_site['without_variable']['pytest_version']}, "
          f"with it pytest {user_site['with_variable']['pytest_version']}")
    for k in ("cold", "warm"):
        if k in newton:
            r = newton[k]
            print(f"  Newton check, {k} cache: exit {r['exit']}, {r['seconds']} s, {r['compiled']} of "
                  f"{r['modules']} modules compiled ({r['compile_ms'] / 1000:.1f} s)")
    for name, v in wheels["verdicts"].items():
        print(f"  {name:13} installable {v['installable']!s:5} blocking {v['blocking']}")
    print(f"  host: {wheels['host']}")
    print(f"  GPU rule ({gpu_rule['torch']}, CUDA {gpu_rule['cuda']}): {gpu_rule['verdicts']}")


if __name__ == "__main__":
    main()
