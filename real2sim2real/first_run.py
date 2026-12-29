"""The first run: 24 pictures of a table become a physics scene, and a robot picks up the tea tin in it.

    ./real2sim2real/start                                  # installs everything, then runs this file
    python -m real2sim2real.first_run --out my_first_run    # the same run in an environment that you have already

It needs no GPU and no account. The pictures show a drawn table (fixtures/first_run_pictures.py), so the true size of
everything is known and the result can be checked. The last lines compare your numbers with the expected ones.
The outlines of the objects come with the pictures. For your own photos, two networks find them (openarm/run.py).

The folder --out then holds:
  result.png     the pictures, the rebuilt scene and the pick, on one page
  pick.gif       the pick as a film
  numbers.json   your numbers next to the expected ones
  log.txt        messages of the graphics driver
  scene/         one folder for each stage
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
PICTURES = HERE / "fixtures" / "first_run_pictures.zip"
ROBOT = HERE.parent / "third_party" / "openarm_mujoco"
EPISODES = 10

# plugin, its parameters, what it does
STAGES = (
    ("capture.bundle", {"path": str(PICTURES)}, "read 24 pictures of a table, with depth"),
    ("poses.arkit", {}, "read where the camera stood"),
    ("metric.gravity_floor", {}, "find the floor, the table and the metre"),
    ("segment.truth", {}, "take the outline of each object"),
    ("assets.hull", {}, "turn the outlines into solid shapes"),
    ("physics.table", {}, "give each shape a mass and a friction"),
    ("curate.geometric", {}, "decide what may move and what to pick"),
    ("export.mujoco_urdf", {}, "write the scene and let it rest for 5 s"),
    # A coarse map of the reach: every 10 cm, where the plugin takes 5 cm. The pick does not read it.
    ("robot.openarm", {"reach_step_m": 0.1}, "place the robot at the table"),
    ("demos.openarm_pick", {"n_episodes": EPISODES}, f"pick up the tea tin {EPISODES} times"),
)

DRAW_TEST = """
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=".1"/></worldbody></mujoco>')
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
with mujoco.Renderer(m, 32, 32) as r:
    r.update_scene(d); r.render()
"""


class Stop(Exception):
    """A problem that the reader can solve. main() prints the text without a traceback."""


def can_draw() -> bool:
    """Can MuJoCo draw without a screen here? A new process tries it, because a failed try cannot be repeated."""
    env = {**os.environ, "MUJOCO_GL": "egl"}
    return subprocess.run([sys.executable, "-c", DRAW_TEST], env=env, capture_output=True).returncode == 0


def check_machine() -> None:
    if not (ROBOT / "v2").is_dir():
        raise Stop("The robot model is missing. Fetch it (20 MB) in the folder of the repository:\n"
                   "  git submodule update --init --depth 1 third_party/openarm_mujoco")
    if not can_draw():
        raise Stop("MuJoCo cannot draw here, because the system has no EGL library. A graphics card is not needed.\n"
                   "  Ubuntu, Debian:  sudo apt install libegl1 libgl1-mesa-dri\n"
                   "  Fedora, RHEL:    sudo dnf install mesa-libEGL mesa-dri-drivers")


@contextlib.contextmanager
def driver_messages_to(log: Path):
    """Graphics drivers write notes straight to the terminal. They go to a file here; errors of Python stay visible."""
    sys.stderr.flush()
    terminal = os.dup(2)
    with open(log, "ab") as f:
        os.dup2(f.fileno(), 2)
    try:
        yield
    finally:
        sys.stderr.flush()
        os.dup2(terminal, 2)
        os.close(terminal)


def film(robot_dir: Path) -> tuple[list, list]:
    """One pick at the scanned place. Returns five pictures (phase, image) and the frames of the film."""
    import mujoco

    from .core import audit
    from .plugins.robot_openarm import run_episode

    states: list = []

    class Filmed(audit.GuardedSim):
        """The guarded simulator. It also notes the pose of all joints 12 times per second."""

        def step(self, ctrl):
            super().step(ctrl)
            if self.d.time * 12 >= len(states):
                states.append(self.d.qpos.copy())

    phases: list = []
    with mock.patch.object(audit, "GuardedSim", Filmed):
        run_episode(robot_dir, seed=0, snapshots=phases, camera="target")

    task = json.loads((robot_dir / "task.json").read_text())
    m = mujoco.MjModel.from_xml_path(str(robot_dir / task["scene_xml"]))
    d = mujoco.MjData(m)
    d.qpos[:] = states[0]
    mujoco.mj_forward(m, d)
    view = mujoco.MjvCamera()
    view.lookat[:] = d.body(task["target"]).xpos + [0, 0, 0.12]
    view.distance, view.elevation = 1.5, -18.0
    view.azimuth = float(task["pedestal"]["yaw"]) * 57.29578 + (125.0 if task["arm"] == "left" else -125.0)
    frames = []
    with mujoco.Renderer(m, 360, 480) as r:
        for q in states:
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=view)
            frames.append(r.render().copy())
    return phases, frames


def page(scene: Path, robot_dir: Path, phases: list, out: Path) -> None:
    """All pictures on one page: three of the pictures, the rebuilt scene with the robot, the five phases."""
    from PIL import Image, ImageDraw, ImageFont
    shots = sorted((scene / "capture" / "images").glob("Image_*"))
    top = [Image.open(shots[i]) for i in (0, len(shots) // 3, 2 * len(shots) // 3)]
    rebuilt = Image.open(robot_dir / "views" / "exterior.png")
    rows = (
        (f"1. Three of the {len(shots)} pictures. On the right: the scene rebuilt from them, with the robot.", [*top, rebuilt]),
        ("2. The pick. Only friction can hold the thing.", [Image.fromarray(p) for _, p in phases]),
    )
    width, gap, bar = 1600, 8, 44
    font = ImageFont.load_default(24)
    strips = []
    for text, pictures in rows:
        # one height for the row, so that all pictures together fill the width
        height = int((width - gap * (len(pictures) - 1)) / sum(p.width / p.height for p in pictures))
        strip = Image.new("RGB", (width, height + bar), "white")
        ImageDraw.Draw(strip).text((4, 8), text, fill=(27, 27, 27), font=font)
        x = 0
        for p in pictures:
            w = int(p.width / p.height * height)
            strip.paste(p.convert("RGB").resize((w, height)), (x, bar))
            x += w + gap
        strips.append(strip)
    sheet = Image.new("RGB", (width, sum(s.height + gap for s in strips)), "white")
    y = 0
    for s in strips:
        sheet.paste(s, (0, y))
        y += s.height + gap
    sheet.save(out)


def compare(results: dict, tries: list[dict]) -> list[dict]:
    """Your numbers next to the expected ones. The true table is 0.740 m high (fixtures/tabletop.py)."""
    height = results["metric.gravity_floor"]["support_heights_m"][0]
    moved = results["export.mujoco_urdf"]["max_shift_m"] * 1000
    lifts = [r["lift_m"] * 100 for r in tries if r["success"]]
    picks, lift = len(lifts), sum(lifts) / max(len(lifts), 1)
    return [
        {"what": "height of the table", "yours": f"{height:.3f} m", "expected": "0.739 m", "ok": abs(height - 0.739) < 0.001},
        {"what": "objects move while they rest", "yours": f"{moved:.3f} mm", "expected": "0.006 mm", "ok": moved < 0.02},
        {"what": "tin picked up", "yours": f"{picks} of {EPISODES}", "expected": f"8 of {EPISODES}", "ok": picks == 8},
        {"what": "tin lifted by", "yours": f"{lift:.1f} cm", "expected": "8.6 cm", "ok": abs(lift - 8.6) < 0.1},
    ]


def run(out: Path) -> bool:
    import mujoco
    from PIL import Image

    from .core import dispatch
    from .core.bundle import SceneBundle

    mujoco.set_mju_user_warning(lambda text: None)      # a note about an empty name prefix, harmless here
    scene = out / "scene"
    if scene.exists():
        shutil.rmtree(scene)            # a scene that this program wrote: each run starts from nothing
    bundle = SceneBundle(scene).create(meta={"source": "first_run.py"})
    with zipfile.ZipFile(PICTURES) as z:
        z.extractall(scene, [n for n in z.namelist() if n.startswith("truth/")])
    results, start = {}, time.time()
    for i, (plugin, params, text) in enumerate(STAGES, 1):
        print(f"  {i:2d}/{len(STAGES)}  {text:<44}", end="", flush=True)
        t = time.time()
        results[plugin] = dispatch.run(bundle, plugin, params)
        print(f"{time.time() - t:5.0f} s", flush=True)
    robot_dir = bundle.stage_dir("robot")
    phases, frames = film(robot_dir)
    page(scene, robot_dir, phases, out / "result.png")
    pictures = [Image.fromarray(f) for f in frames]
    pictures[0].save(out / "pick.gif", save_all=True, append_images=pictures[1:], duration=1000 // 12, loop=0)

    tries = json.loads((bundle.stage_dir("demos") / "demo_stats.json").read_text())["rows"]
    rows = compare(results, tries)
    good = all(r["ok"] for r in rows)
    print(f"\n  {'':32}{'yours':<14}expected")
    for r in rows:
        print(f"  {r['what']:<32}{r['yours']:<14}{r['expected']:<14}{'ok' if r['ok'] else 'DIFFERENT'}")
    if far := sum(r["failure_mode"] == "unreachable" for r in tries):
        print(f"\n  Each try after the first moves the tin by up to 3 cm. In {far} of {EPISODES} places the program found\n"
              "  no arm pose that reaches the tin, so the robot did not start.")
    (out / "numbers.json").write_text(json.dumps(
        {"good": good, "seconds": round(time.time() - start), "numbers": rows, "stages": results}, indent=1) + "\n")
    print(f"\n  See it:  {out / 'result.png'}\n           {out / 'pick.gif'}")
    return good


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="24 pictures of a table become a physics scene, and a robot picks in it.")
    ap.add_argument("--out", type=Path, default=HERE / "my_first_run", help="result folder (default: %(default)s)")
    out = ap.parse_args(argv).out.resolve()
    os.environ["MUJOCO_GL"] = "egl"
    sys.stdout.reconfigure(line_buffering=True)     # a log file then shows the lines in their true order
    try:
        check_machine()
        out.mkdir(parents=True, exist_ok=True)
        with driver_messages_to(out / "log.txt"):
            good = run(out)
    except Stop as problem:
        print(f"\n{problem}\nThen start again.", file=sys.stderr)
        return 2
    if not good:
        print("\n  A number differs from the expected one. Please open an issue with the file numbers.json.", file=sys.stderr)
        return 1
    print("\n  Everything works.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
