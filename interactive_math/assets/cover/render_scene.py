"""Render the picture on the book cover: the grasp of the README picture in warm evening light (ours).

    BLENDER_PY interactive_math/assets/cover/render_scene.py OUT.png [--width 2020 --height 1290 --samples 400]

The arm, the apple and their poses come from logs/hero/so100_apple_scene.npz (tools/hero_arm_apple.py simulates the
pick). This script changes the room, the lights and the camera only. BLENDER_PY: see slurms/hero_image.sh.
"""
import argparse
import pathlib
import sys

import bpy
from mathutils import Vector

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
import hero_render_blender as hero  # noqa: E402


def spot(name, location, target, power, color, angle, size, blend=0.6):
    light = bpy.data.lights.new(name, "SPOT")
    light.energy, light.color, light.spot_size, light.spot_blend, light.shadow_soft_size = power, color, angle, blend, size
    obj = bpy.data.objects.new(name, light)
    obj.location = location
    obj.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(obj)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--width", type=int, default=2020)
    ap.add_argument("--height", type=int, default=1290)
    ap.add_argument("--samples", type=int, default=400)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--camera", type=float, nargs=3, default=[-0.86, -0.64, 0.21])
    ap.add_argument("--look-at", type=float, nargs=3, default=[0.03, -0.2, 0.108])
    ap.add_argument("--lens", type=float, default=60.0)
    ap.add_argument("--fstop", type=float, default=7.0)
    ap.add_argument("--exposure", type=float, default=0.0)
    args = ap.parse_args()
    args.out = args.out.resolve()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    apple = hero.build_scene(REPO / "logs" / "hero" / "so100_apple_scene.npz", -1)
    floor = hero.plain("floor", (0.40, 0.23, 0.17), 0.55)
    wall = hero.plain("night", (0.22, 0.13, 0.30), 0.95)
    for obj in list(bpy.data.objects):
        if obj.name.startswith("wall"):
            obj.data.materials[0] = wall
        elif obj.name == "desk":
            obj.data.materials[0] = floor
        elif obj.name == "mat":
            bpy.data.objects.remove(obj)
    hero.setup_camera_and_light(apple, args)
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj)
    spot("lamp", (-0.6, -0.62, 0.95), (0.06, -0.2, 0.06), 100.0, (1.0, 0.78, 0.5), 0.62, 0.05, 1.0)
    spot("glow", (0.75, 0.1, 0.12), (1.72, 0.55, 0.32), 105.0, (0.62, 0.36, 1.0), 2.4, 0.3, 1.0)
    lights = [hero.add_area_light("rim", (0.8, 0.35, 0.7), apple, (0.5, 0.5), 55.0, (0.55, 0.6, 1.0)),
              hero.add_area_light("fill", (-1.1, -1.2, 0.35), apple, (0.9, 0.9), 3.0, (0.7, 0.7, 1.0))]
    for obj in lights:
        obj.visible_glossy = False     # no mirror image of a lamp on the table
    bpy.context.scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.2, 0.25, 0.5, 1.0)
    bpy.context.scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.05
    hero.setup_render(args)
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
