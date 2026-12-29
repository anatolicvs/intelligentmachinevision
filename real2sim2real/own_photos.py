"""Your own photos or video become a physics scene, and a robot picks one thing up in it.

    ./start photos my_photos "wooden table" "red mug" "green box"
    ./start photos my_table.mp4 "wooden table" "red mug"

The first words name the table, the next ones the thing that the robot takes. More things may follow.
It needs an NVIDIA GPU. The stages are those of openarm/run.py; this file chooses the settings and shows the result.

The result folder (my_photos_result, next to your photos) holds result.png, pick.gif, summary.json and scene/.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

from .core import dispatch
from .core.bundle import SceneBundle
from .first_run import Stop, check_machine, driver_messages_to, film, page
from .openarm.run import FEW_PHOTOS, NOT_SELECTED, chain

PHOTO_TYPES = (".jpg", ".jpeg", ".png")
TURNED = 0x0112           # EXIF tag: how the phone was held
SURE = 0.7                # poses.vggt looks twice. Below this share of equal answers, its camera path may be a guess.
ENOUGH = 0.9              # Below this share of placed frames, the user gets a warning.
EPISODES = 10

# What each stage does, and what helps when it fails.
STAGES = {
    "capture.images": ("read the pictures", "Can you open all of them?"),
    "poses": ("find where the camera stood", "Take 17 photos or more, all around the table, each one a small step further."),
    "metric.mono_depth": ("find the metre, the floor and the table",
                          "Show the floor in some photos, or measure the table and add: --no-floor --table-height 0.75"),
    "recon.gsplat": ("learn how the room looks from any side", "Is another program using the memory of the GPU? Look at nvidia-smi."),
    "recon.splat_depth": ("measure the distances in each picture", "Is another program using the memory of the GPU? Look at nvidia-smi."),
    "segment.florence_sam2": ("find the things that you named", 'Use a colour and a simple noun, for example "red mug".'),
    "assets.hull_visible": ("turn the outlines into solid shapes", "Every thing must be visible from several sides."),
    "physics.table": ("give each shape a mass and a friction", ""),
    "curate.geometric": ("decide what may move and what to pick", "The first thing that you name must stand on the table."),
    "export.mujoco_urdf": ("write the scene and let it rest for 5 s", "Leave more room between the things."),
    "robot.openarm": ("place the robot at the table, map its reach", ""),
    "demos.openarm_pick": (f"pick up the first thing {EPISODES} times", ""),
}


def check_input(source: Path) -> str:
    """Can the stages read this input? Returns the plugin that looks for the camera places first."""
    if source.is_file():
        return "poses.colmap"
    if not source.is_dir():
        raise Stop(f"There is no folder or video {source}")
    from PIL import Image
    photos = photos_in(source)
    if len(photos) < 5:
        text = f"{source} holds {len(photos)} photos (JPG or PNG). Take at least 9, better 17, from all sides of the table."
        if any(p.suffix.lower() in (".heic", ".heif") for p in source.iterdir()):
            text += ("\nThe HEIC files of an iPhone must become JPG files first. For new photos, choose on the phone:\n"
                     "  Settings > Camera > Formats > Most Compatible")
        raise Stop(text)
    sizes = {}
    for p in photos:
        with Image.open(p) as im:
            size = im.size[::-1] if im.getexif().get(TURNED, 1) >= 5 else im.size
            sizes.setdefault(size, []).append(p.name)
    if len(sizes) > 1:
        size, names = min(sizes.items(), key=lambda s: len(s[1]))
        raise Stop(f"All photos need one size. {names[0]} is {size[0]} x {size[1]}. Do not turn the phone between photos.")
    # Few photos: a network (VGGT) looks first. On the real counter of results/photos_to_pick.json it placed every photo, COLMAP did not.
    return "poses.vggt" if len(photos) <= FEW_PHOTOS else "poses.colmap"


def photos_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in PHOTO_TYPES)


def upright(source: Path, copies: Path) -> Path:
    """Phones store a photo as the sensor sees it, with a note how to turn it. The stages do not read that note.
    Returns the folder with upright photos: the source itself, or `copies` when at least one photo has such a note."""
    from PIL import Image, ImageOps
    if source.is_file():
        return source
    photos = photos_in(source)
    notes = []
    for p in photos:
        with Image.open(p) as im:
            notes.append(im.getexif().get(TURNED, 1))
    if all(n == 1 for n in notes):
        return source
    shutil.rmtree(copies, ignore_errors=True)
    copies.mkdir(parents=True)
    for i, p in enumerate(photos):          # the number keeps 1.jpg and 1.png apart, and the order
        with Image.open(p) as im:
            ImageOps.exif_transpose(im).convert("RGB").save(copies / f"{i:04d}_{p.stem}.jpg", quality=95)
    return copies


def find_cameras(bundle: SceneBundle, first: str, run=dispatch.run) -> dict:
    """The camera places. When poses.vggt is not sure of its path, COLMAP tries too. It wins if it places every photo."""
    if first != "poses.vggt":
        found = run(bundle, first, {})
        return {"plugin": first, "sure": found["registered"] >= ENOUGH * found["frames"], **found}
    try:
        network = run(bundle, first, {})
    except RuntimeError:          # its two looks differ too much, so it wrote no path
        network = None
    if network and network["agreement"] is not None and network["agreement"] >= SURE:
        return {"plugin": first, "sure": True, **network}
    try:
        corners = run(bundle, "poses.colmap", {}, select=False)
    except RuntimeError:
        corners = None
    if corners and corners["registered"] == corners["frames"]:
        bundle.select("poses", "poses.colmap")
        return {"plugin": "poses.colmap", "sure": True, **corners}
    if network is None:
        raise RuntimeError("neither poses.vggt nor poses.colmap found a camera path")
    return {"plugin": first, "sure": False, **network}


def build(source: Path, table: str, things: list[str], out: Path, first: str, table_height: float, floor: bool) -> dict:
    """Run all stages and print one line for each. Returns their results."""
    bundle = SceneBundle(out / "scene")
    if not bundle.manifest_path.exists():
        bundle.create(meta={"source": source.name})
    steps = chain(source, [table, *things], things[0], 150, 7000, EPISODES, table_height, floor, first)
    results = {}
    for i, (plugin, params) in enumerate(steps, 1):
        text, advice = STAGES["poses" if plugin == first else plugin]
        print(f"  {i:2d}/{len(steps)}  {text:<44}", end="", flush=True)
        t = time.time()
        try:
            if plugin == first:
                results["poses"] = find_cameras(bundle, first)
            else:
                results[plugin] = dispatch.run(bundle, plugin, params, select=plugin not in NOT_SELECTED)
        except Exception as e:
            print("failed")
            raise Stop(f"This stage did not work: {text}.\n{advice + chr(10) if advice else ''}Its message: {str(e)[-400:]}") from e
        print(f"{time.time() - t:5.0f} s", flush=True)
    return results


def summary(thing: str, results: dict, bodies: list[dict], rows: list[dict]) -> list[str]:
    """The result in plain sentences, with every reason to doubt it."""
    lines = [f"The robot picked up the {thing} {sum(r['success'] for r in rows)} of {len(rows)} times."]
    far = sum(r["failure_mode"] == "unreachable" for r in rows)
    if far == len(rows):
        lines.append("It stands too far from the robot. Name another thing first, or move it nearer to an edge of the table.")
    elif far:
        lines += [f"Each try after the first moves it by a few centimetres. In {far} of {len(rows)} places no arm pose reaches it,",
                  "so the robot did not start."]
    loose = [b["body"].replace("_", " ") for b in bodies if not b["stable"]]
    if loose:
        lines += [f"Be careful: the scene does not stand still. These things moved by themselves: {', '.join(loose)}.",
                  "Their shapes are wrong, so the picks say little about your real table. Take more photos, from more sides."]
    if not results["poses"]["sure"]:
        lines += ["Be careful: the program is not sure where the camera stood. Compare the scene in result.png with your table.",
                  "More photos with small steps between them help."]
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="folder with photos, or a video")
    ap.add_argument("table", help='the table in two words, for example "wooden table"')
    ap.add_argument("things", nargs="+", help='the thing to pick, then other things, for example "red mug" "green box"')
    ap.add_argument("--no-floor", action="store_true", help="no photo shows the floor; give --table-height too")
    ap.add_argument("--table-height", type=float, default=0.75, help="in metres, only with --no-floor (default: %(default)s)")
    ap.add_argument("--which-cameras", action="store_true", help=argparse.SUPPRESS)     # start asks before it installs
    a = ap.parse_args(argv)
    os.environ["MUJOCO_GL"] = "egl"
    sys.stdout.reconfigure(line_buffering=True)
    source = a.source.resolve()
    out = source.parent / f"{source.stem}_result"
    try:
        first = check_input(source)
        if a.which_cameras:
            print(first)
            return 0
        check_machine()
        out.mkdir(exist_ok=True)
        with driver_messages_to(out / "log.txt"):
            results = build(upright(source, out / "photos"), a.table, a.things, out, first, a.table_height, not a.no_floor)
            robot_dir = SceneBundle(out / "scene").stage_dir("robot")
            phases, frames = film(robot_dir)
            page(out / "scene", robot_dir, phases, out / "result.png")
    except Stop as problem:
        print(f"\n{problem}\nThen start again.", file=sys.stderr)
        return 2
    from PIL import Image
    pictures = [Image.fromarray(f) for f in frames]
    pictures[0].save(out / "pick.gif", save_all=True, append_images=pictures[1:], duration=1000 // 12, loop=0)
    scene = SceneBundle(out / "scene")
    bodies = json.loads((scene.stage_dir("export") / "sim_report.json").read_text())["bodies"]
    rows = json.loads((scene.stage_dir("demos") / "demo_stats.json").read_text())["rows"]
    (out / "summary.json").write_text(json.dumps(results, indent=1, default=str) + "\n")
    print()
    for line in summary(a.things[0], results, bodies, rows):
        print(f"  {line}")
    print(f"  See it:  {out / 'result.png'}\n           {out / 'pick.gif'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
