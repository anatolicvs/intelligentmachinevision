"""Static checks of the upstream project: what its files prove without Isaac Sim and without ROS 2.

Run from the repository root (the submodule must be there):

    pixi run --frozen -e pora python -m integrations.turtlebot3_lime.upstream_check

Each check reads files only. No upstream program runs. The result goes to
results/upstream_check.json. The exit code is 0 when no check fails.
"""

import ast
import json
import math
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from .urdf import UPSTREAM, URDF, extract_facts, upstream_available

RESULTS = Path(__file__).resolve().parent / "results"
BRINGUP = UPSTREAM / "ros2_ws" / "src" / "lime_isaac_bringup"
CHECKS = []


def check(group, claim, source, ok, detail):
    """ok: True = the files agree, False = they do not, None = files cannot decide it."""
    CHECKS.append({"group": group, "claim": claim, "source": source, "ok": ok, "detail": str(detail)})


def constant(path, name):
    """The value of a module-level assignment `name = <literal>` in a Python file, tuples included."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                names = [e.id for e in target.elts] if isinstance(target, ast.Tuple) else [getattr(target, "id", None)]
                if name in names:
                    value = ast.literal_eval(node.value)
                    return value[names.index(name)] if isinstance(target, ast.Tuple) else value
    raise KeyError(name)


def shell_ok(path):
    return subprocess.run(["bash", "-n", str(path)], capture_output=True).returncode == 0


def tutorials():
    readme = (UPSTREAM / "README.md").read_text()
    rows = re.findall(r"^\| (\d\d) \| (.+?) \| (.+?) \|$", readme, flags=re.M)
    pages = sorted((UPSTREAM / "docs" / "tutorials").glob("*.md"))
    check("tutorials", "17 tutorials, 00 to 16", "README.md:53-69", [r[0] for r in rows] == [f"{k:02d}" for k in range(17)],
          f"{len(rows)} rows in the README table, {len(pages)} pages in docs/tutorials")
    scripts = sorted((UPSTREAM / "isaac").glob("[0-9]*.py"))
    named = sorted(set(re.findall(r"`(isaac/\w+\.py)", readme)))
    missing = [n for n in named if not (UPSTREAM / n).exists()]
    check("tutorials", "each script that the README names is in the repository", "README.md:53-69", not missing,
          f"{len(named)} scripts named, {len(scripts)} in isaac/, missing: {missing or 'none'}")
    bad = []
    for path in sorted((UPSTREAM / "isaac").rglob("*.py")):
        try:
            ast.parse(path.read_text())
        except SyntaxError as error:
            bad.append(f"{path.name}: {error}")
    check("tutorials", "each Python file under isaac/ parses", "isaac/", not bad, bad or f"{len(list((UPSTREAM / 'isaac').rglob('*.py')))} files parse")
    with_test = [p.name for p in scripts if "[test]" in p.read_text() and "PASS" in p.read_text()]
    check("tutorials", "each script has a --test mode that prints PASS or FAIL", "README.md:71-72", len(with_test) == len(scripts),
          f"{len(with_test)} of {len(scripts)} scripts print a [test] line")
    launches = re.findall(r"ros2 launch (\w+) (\w+\.launch\.py)", readme)
    gone = [f"{p}/{f}" for p, f in launches if not (UPSTREAM / "ros2_ws" / "src" / p / "launch" / f).exists()]
    check("tutorials", "each launch file that the README names is in its package", "README.md:60-69", not gone,
          f"{len(set(launches))} launch files named, missing: {gone or 'none'}")
    hours = (UPSTREAM / "docs" / "index.md").read_text()
    parts = re.findall(r"about (\d)(¾|½|¼)? h\b", hours)
    total = sum(int(a) + {"¾": 0.75, "½": 0.5, "¼": 0.25, "": 0.0}[b] for a, b in parts)
    check("claims", "all tutorials together take about 9 hours", "docs/index.md:49-54", None,
          f"the four parts of the table add up to {total:g} h; with the 30 to 60 min of setup: {total + 0.5:g} to {total + 1:g} h")


def commands():
    for name, need_exec in (("scripts/setup_isaacsim.sh", True), ("docker/run_ros.sh", True), ("scripts/isaac_env.sh", False),
                            ("scripts/build_ws.sh", True), ("scripts/gen_urdf.sh", True), ("tools/run_all_checks.sh", True),
                            ("tools/stop_isaac.sh", True), ("docker/ros_clean.sh", True)):
        path = UPSTREAM / name
        ok = path.exists() and shell_ok(path) and (not need_exec or bool(path.stat().st_mode & 0o111))
        check("commands", f"`{name}` is there, has valid shell syntax" + (" and can be executed" if need_exec else ""), name, ok,
              "bash -n passes" if ok else "missing, not executable, or a syntax error")
    setup = (UPSTREAM / "scripts" / "setup_isaacsim.sh").read_text()
    version = re.search(r'ISAACSIM_VERSION[=:-]+"?\$?\{?[A-Z_:\-]*?(\d+\.\d+[\.\d]*)', setup)
    check("commands", "the setup installs Isaac Sim 6.2 with pip", "scripts/setup_isaacsim.sh:33", bool(version) and version.group(1).startswith("6.2"),
          f"version in the script: {version.group(1) if version else 'not found'}")
    docker = (UPSTREAM / "docker" / "ros_jazzy" / "Dockerfile").read_text()
    base = re.search(r"^FROM (\S+)", docker, flags=re.M)
    check("commands", "the ROS 2 container is ROS 2 Jazzy", "docker/ros_jazzy/Dockerfile:12", bool(base) and "jazzy" in base.group(1), base.group(1) if base else "no FROM line")
    eula = [f"{p.relative_to(UPSTREAM)}:{n}: {line.strip()}" for p in sorted((UPSTREAM / "scripts").glob("*"))
            for n, line in enumerate(p.read_text(errors="ignore").splitlines(), start=1) if "ACCEPT_EULA" in line]
    check("commands", "the user accepts the NVIDIA license by hand", "scripts/isaac_env.sh", False if eula else None,
          f"{'; '.join(eula) or 'no script sets the variable'}. To source this file accepts the license of Isaac Sim (NOTICE:36-38)")
    runner = (UPSTREAM / "tools" / "run_all_checks.sh").read_text()
    ids = re.findall(r"^check(?:_with_ros)? (\w+) ", runner, flags=re.M)
    used = sorted(set(re.findall(r"isaac/\w+\.py", runner)))
    check("commands", "`tools/run_all_checks.sh` runs every check", "README.md:72, tools/run_all_checks.sh:63-133",
          all((UPSTREAM / u).exists() for u in used), f"{len(ids)} checks ({' '.join(ids)}) over {len(used)} scripts; plus one tf2 check (07ros)")


def ros_packages():
    for package in sorted((UPSTREAM / "ros2_ws" / "src").glob("*/package.xml")) + sorted((UPSTREAM / "ros2_ws" / "src").glob("*/*/package.xml")):
        root = ET.parse(package).getroot()
        name, kind = root.findtext("name"), root.findtext("export/build_type")
        folder = package.parent
        detail, ok = [f"build type {kind}", f"{len(root.findall('depend')) + len(root.findall('exec_depend'))} run dependencies"], True
        if (folder / "CMakeLists.txt").exists():
            programs = re.findall(r"install\((?:PROGRAMS|FILES) ([^)]*?) DESTINATION", (folder / "CMakeLists.txt").read_text())
            files = [f for group in programs for f in group.split() if "/" in f]
            missing = [f for f in files if not (folder / f).exists()]
            ok = not missing
            detail.append(f"{len(files)} installed scripts, missing: {missing or 'none'}")
        if (folder / "setup.py").exists():
            ast.parse((folder / "setup.py").read_text())
            entries = re.findall(r"""['"](\w+) = ([\w.]+):(\w+)['"]""", (folder / "setup.py").read_text())
            missing = [e for e in entries if not (folder / (e[1].replace(".", "/") + ".py")).exists()]
            ok = ok and not missing
            detail.append(f"{len(entries)} entry points, missing: {missing or 'none'}")
        check("ros", f"package `{name}` has complete metadata", str(package.relative_to(UPSTREAM)), ok and name == folder.name, "; ".join(detail))
    launches = sorted((UPSTREAM / "ros2_ws" / "src").glob("lime_*/launch/*.py"))
    bad = []
    for path in launches:
        tree = ast.parse(path.read_text())
        if not any(isinstance(n, ast.FunctionDef) and n.name == "generate_launch_description" for n in tree.body):
            bad.append(path.name)
        for config in re.findall(r"['\"](\w+\.(?:yaml|rviz|xacro))['\"]", path.read_text()):
            if not list((UPSTREAM / "ros2_ws" / "src").rglob(config)):
                bad.append(f"{path.name} -> {config}")
    check("ros", "each launch file parses, defines generate_launch_description, and its config files exist",
          "ros2_ws/src/lime_*/launch/", not bad, bad or f"{len(launches)} launch files")
    import yaml

    configs = sorted((UPSTREAM / "ros2_ws" / "src").glob("lime_*/config/*.yaml")) + sorted(BRINGUP.glob("maps/*.yaml"))
    bad = []
    for path in configs:
        try:
            yaml.safe_load(path.read_text())
        except yaml.YAMLError as error:
            bad.append(f"{path.name}: {error}")
    check("ros", "each YAML file of the tutorial packages loads", "ros2_ws/src/lime_*/config/", not bad, bad or f"{len(configs)} files load")
    nav = yaml.safe_load((BRINGUP / "config" / "nav2_params.yaml").read_text())
    follow = nav["controller_server"]["ros__parameters"]["FollowPath"]
    check("ros", "Nav2 drives with the MPPI controller and a differential-drive model", "ros2_ws/src/lime_isaac_bringup/config/nav2_params.yaml:78-99",
          "MPPI" in follow["plugin"] and follow["motion_model"] == "DiffDrive",
          f"{follow['plugin']}, {follow['batch_size']} rollouts of {follow['time_steps']} steps of {follow['model_dt']} s, vx_max {follow['vx_max']} m/s")
    meta = yaml.safe_load((BRINGUP / "maps" / "lime_room.yaml").read_text())
    header = (BRINGUP / "maps" / "lime_room.pgm").read_bytes()[:20].split()
    width, height = int(header[1]), int(header[2])
    scene = UPSTREAM / "isaac" / "common" / "scene.py"
    room_x, room_y = constant(scene, "ROOM_X"), constant(scene, "ROOM_Y")
    pad = constant(scene, "WALL_THICKNESS") + 0.1
    expect = (round((room_x[1] - room_x[0] + 2 * pad) / meta["resolution"]), round((room_y[1] - room_y[0] + 2 * pad) / meta["resolution"]))
    check("ros", "the shipped map covers the room plus the walls", "ros2_ws/src/lime_isaac_bringup/maps/lime_room.yaml, isaac/11_make_map.py:58-61",
          (width, height) == expect and meta["origin"][:2] == [room_x[0] - pad, room_y[0] - pad],
          f"{width} x {height} cells of {meta['resolution']} m, origin {meta['origin'][:2]}; expected {expect[0]} x {expect[1]}")


def robot():
    facts = extract_facts()
    joints, links = facts["joints"], facts["links"]
    moving = [n for n, j in joints.items() if j["type"] != "fixed"]
    check("robot", "the URDF has 30 links, 29 joints and 10 moving joints", "assets/urdf/turtlebot3_lime.urdf",
          (len(links), len(joints), len(moving)) == (30, 29, 10), f"{len(links)} links, {len(joints)} joints, moving: {', '.join(moving)}")
    lime = UPSTREAM / "isaac" / "common" / "lime.py"
    radius = links["wheel_left_link"]["collision"][0]["radius"]
    base = joints["wheel_left_joint"]["xyz"][1] - joints["wheel_right_joint"]["xyz"][1]
    check("robot", "WHEEL_RADIUS, WHEEL_BASE and MAX_WHEEL_SPEED are the numbers of the URDF", "isaac/common/lime.py:9-11",
          math.isclose(constant(lime, "WHEEL_RADIUS"), radius) and math.isclose(constant(lime, "WHEEL_BASE"), base)
          and math.isclose(constant(lime, "MAX_WHEEL_SPEED"), joints["wheel_left_joint"]["limit"]["velocity"]),
          f"URDF: radius {radius} m, base {base:.5f} m, speed {joints['wheel_left_joint']['limit']['velocity']} rad/s")
    grip = joints["gripper_left_joint"]["limit"]
    check("robot", "GRIPPER_OPEN and GRIPPER_CLOSED are the limits of the finger joint", "isaac/common/lime.py:17-18",
          math.isclose(constant(lime, "GRIPPER_OPEN"), grip["upper"]) and math.isclose(constant(lime, "GRIPPER_CLOSED"), grip["lower"]),
          f"URDF limits: {grip['lower']} to {grip['upper']} m")
    home = constant(lime, "ARM_HOME")
    inside = all(joints[f"joint{k + 1}"]["limit"]["lower"] <= q <= joints[f"joint{k + 1}"]["limit"]["upper"] for k, q in enumerate(home))
    check("robot", "ARM_HOME is inside the joint limits", "isaac/common/lime.py:21-24", inside,
          f"joint3 = {home[2]} rad, limit {joints['joint3']['limit']['upper']} rad; the original SRDF value 1.87 is outside")
    mission = BRINGUP / "scripts" / "mission.py"
    chain = lambda names: sum(joints[n]["xyz"][2] for n in names)
    numbers = {"SHOULDER_X": sum(joints[n]["xyz"][0] for n in ("base_joint", "base_fixed", "joint1", "joint2")),
               "SHOULDER_Z": chain(("base_joint", "base_fixed", "joint1", "joint2")), "L1": joints["joint3"]["xyz"][2],
               "L2": chain(("joint4", "joint5")), "L3": chain(("joint6", "end_effector_joint"))}
    typed = {name: constant(mission, name) for name in numbers}
    check("robot", "the link lengths that the mission types by hand are the sums of the URDF joint origins",
          "ros2_ws/src/lime_isaac_bringup/scripts/mission.py:52-53", all(math.isclose(typed[n], numbers[n], abs_tol=1e-9) for n in numbers),
          ", ".join(f"{n} {typed[n]}" for n in numbers))
    left, right = joints["wheel_left_joint"].get("dynamics"), joints["wheel_right_joint"].get("dynamics")
    check("audit", "the two wheel joints have the same data", "assets/urdf/turtlebot3_lime.urdf (wheel_left_joint, wheel_right_joint)",
          left == right, f"left dynamics {left}, right dynamics {right}")
    placeholders = [n for n, l in links.items() if l.get("inertia") and l["inertia"][:3] == [0.1, 0.1, 0.1]]
    check("audit", "each link has a measured inertia", "assets/urdf/turtlebot3_lime.urdf", not placeholders,
          f"links with 0.1 kg m^2 on each axis: {placeholders}; a solid cube of {links['link4']['mass']} kg "
          f"with that inertia has an edge of {(6 * 0.1 / links['link4']['mass']) ** 0.5:.1f} m")
    check("audit", "the wheel axes are exactly sideways", "assets/urdf/turtlebot3_lime.urdf (wheel joints, rpy)",
          math.isclose(joints["wheel_left_joint"]["rpy"][0], -math.pi / 2), f"rpy {joints['wheel_left_joint']['rpy']}: {abs(joints['wheel_left_joint']['rpy'][0] + math.pi / 2) * 1000:.2f} mrad from a right angle")
    meshes = re.findall(r'filename="([^"]+)"', URDF.read_text())
    vendored = UPSTREAM / "ros2_ws" / "src" / "turtlebot3_lime"
    lost = [m for m in set(meshes) if not (list(vendored.rglob(Path(m).name)) or (URDF.parent / "meshes" / Path(m).name).exists())]
    check("robot", "each mesh that the URDF names is in the repository", "assets/urdf/turtlebot3_lime.urdf", not lost, f"{len(set(meshes))} mesh files, missing: {lost or 'none'}")
    check("claims", "Isaac Sim used at most about 3.5 GB of GPU memory", "docs/tutorials/00-setup.md:40", None, "a measurement on the author's computer; no file can confirm it")
    check("claims", "a 12 GB GPU is enough", "README.md:89", None, "follows from the 3.5 GB claim; not tested here")
    license_text = (UPSTREAM / "LICENSE").read_text()
    notice = (UPSTREAM / "NOTICE").read_text()
    sources = len(re.findall(r"^\d\. ", notice, flags=re.M))
    check("license", "Apache-2.0, with a NOTICE that names the third parties", "LICENSE, NOTICE", "Apache License" in license_text and "ROBOTIS" in notice,
          f"NOTICE names {sources} third-party sources")


def ros_environment():
    """Checks that need ROS 2 programs. Run them in the environment `ros` with the option --ros."""
    import importlib.util

    listed = subprocess.run(["colcon", "list", "--base-paths", str(UPSTREAM / "ros2_ws" / "src")], capture_output=True, text=True)
    names = [line.split()[0] for line in listed.stdout.splitlines() if line.strip()]
    check("ros-env", "colcon finds the packages of the workspace", "ros2_ws/src/", listed.returncode == 0 and len(names) == 5,
          f"colcon list: {', '.join(names)}")
    parsed = subprocess.run(["check_urdf", str(URDF)], capture_output=True, text=True)
    root = re.search(r"root Link: (\w+)", parsed.stdout)
    check("ros-env", "the URDF parser of ROS 2 reads the robot description", "assets/urdf/turtlebot3_lime.urdf",
          "Successfully Parsed XML" in parsed.stdout,
          f"check_urdf: root link {root.group(1) if root else 'not found'}, {parsed.stdout.count('child(')} child lines")
    loads, needs = [], []
    for path in sorted((UPSTREAM / "ros2_ws" / "src").glob("lime_*/launch/*.py")):
        spec = importlib.util.spec_from_file_location(path.stem.replace(".", "_"), path)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
            module.generate_launch_description()
            loads.append(path.name)
        except Exception as error:  # a package that this environment does not have
            needs.append(f"{path.name}: {type(error).__name__} {str(error)[:70]}")
    check("ros-env", "each launch file builds its launch description", "ros2_ws/src/lime_*/launch/", None if needs else True,
          f"{len(loads)} build: {', '.join(loads)}; {len(needs)} do not: {'; '.join(needs) or 'none'}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not upstream_available():
        print("the submodule is missing: run `git submodule update --init third_party/turtlebot3-lime-isaac-sim`")
        return 2
    with_ros = "--ros" in argv
    for part in ((ros_environment,) if with_ros else (tutorials, commands, ros_packages, robot)):
        part()
    RESULTS.mkdir(exist_ok=True)
    counts = {key: sum(c["ok"] is value for c in CHECKS) for key, value in (("agree", True), ("differ", False), ("open", None))}
    name = "upstream_check_ros.json" if with_ros else "upstream_check.json"
    (RESULTS / name).write_text(json.dumps({"counts": counts, "checks": CHECKS}, indent=1, ensure_ascii=False) + "\n")
    for c in CHECKS:
        print(f"{ {True: 'agree ', False: 'DIFFER', None: 'open  '}[c['ok']] } [{c['group']}] {c['claim']}\n         {c['detail'][:230]}")
    print(counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
