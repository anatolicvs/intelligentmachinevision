#!/usr/bin/env python3
"""Stage 2 of the README image: a path-traced picture of the end state of the pick simulation.

Input: logs/hero/so100_apple_scene.npz from stage 1 (tools/hero_arm_apple.py). It holds one mesh for each part
of the arm and the pose of each part in each simulation frame. This script draws ONE frame (default: the last).
It changes no pose: what you see is where the physics simulation put the parts.

Renderer: Blender Cycles as a Python module (`bpy` 5.0.1, GPL). It needs no display and no GPU.
Environment (outside the repository): $IMV_DATA/blender/venv (the default of IMV_DATA is ~/imv_data).
Run on Slurm: `tools/submit.sh slurms/hero_image.sh`. Run by hand (about 2 minutes on 16 CPU cores):
  "${IMV_DATA:-$HOME/imv_data}"/blender/venv/bin/python tools/hero_render_blender.py

Colors: the printed parts get the yellow of the URDF in the Rerun example `animated_urdf`
(`so100.urdf`, material "3d_printed", rgba 1.0 0.82 0.12). The servos get its dark gray (material "sts3215").
The apple, the wood block, the desk, the wall and the lights are ours. They are procedural: no image file is in use.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

REPO = Path(__file__).resolve().parents[1]
PRINTED_SRGB = (1.0, 0.82, 0.12)  # so100.urdf, material "3d_printed"
SERVO_SRGB = (0.1, 0.1, 0.1)  # so100.urdf, material "sts3215"


def srgb_to_linear(c):
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


# --- node helpers ---------------------------------------------------------------------------------------------


def new_material(name: str):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes["Principled BSDF"]
    return mat, nodes, links, bsdf


def set_input(node, name: str, value) -> None:
    """Set a node input if this Blender version has it (names changed between versions)."""
    if name in node.inputs:
        node.inputs[name].default_value = value


def object_coords(nodes, links, scale=(1.0, 1.0, 1.0)):
    coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = scale
    links.new(coord.outputs["Object"], mapping.inputs["Vector"])
    return mapping.outputs["Vector"]


def noise(nodes, links, vector, scale, detail=4.0, roughness=0.5):
    node = nodes.new("ShaderNodeTexNoise")
    node.inputs["Scale"].default_value = scale
    node.inputs["Detail"].default_value = detail
    node.inputs["Roughness"].default_value = roughness
    links.new(vector, node.inputs["Vector"])
    return node.outputs["Fac"]


def ramp(nodes, links, fac, stops):
    """A color ramp. `stops` is a list of (position, linear rgb or gray value)."""
    node = nodes.new("ShaderNodeValToRGB")
    elements = node.color_ramp.elements
    while len(elements) < len(stops):
        elements.new(0.5)
    for element, (pos, color) in zip(elements, stops):
        element.position = pos
        element.color = (*color, 1.0) if isinstance(color, tuple) else (color, color, color, 1.0)
    links.new(fac, node.inputs["Fac"])
    return node.outputs["Color"]


def mix(nodes, links, fac, a, b):
    node = nodes.new("ShaderNodeMix")
    node.data_type = "RGBA"
    for socket, value in ((node.inputs[0], fac), (node.inputs[6], a), (node.inputs[7], b)):
        if isinstance(value, (int, float)):
            socket.default_value = value
        elif isinstance(value, tuple):
            socket.default_value = (*value, 1.0)
        else:
            links.new(value, socket)
    return node.outputs[2]


def bump(nodes, links, height, strength, distance, bsdf):
    node = nodes.new("ShaderNodeBump")
    node.inputs["Strength"].default_value = strength
    node.inputs["Distance"].default_value = distance
    links.new(height, node.inputs["Height"])
    links.new(node.outputs["Normal"], bsdf.inputs["Normal"])


# --- materials ------------------------------------------------------------------------------------------------


def printed_plastic():
    """Yellow PLA from a filament printer: a satin surface with fine irregular texture."""
    mat, nodes, links, bsdf = new_material("printed")
    # The URDF value is a display color. As a surface color under light we use 85 % of it: no clipping to white.
    bsdf.inputs["Base Color"].default_value = (*srgb_to_linear(tuple(0.85 * c for c in PRINTED_SRGB)), 1.0)
    vec = object_coords(nodes, links)
    fine = noise(nodes, links, vec, 900.0, detail=2.0)
    links.new(ramp(nodes, links, fine, [(0.0, 0.36), (1.0, 0.50)]), bsdf.inputs["Roughness"])
    set_input(bsdf, "Subsurface Weight", 0.02)
    set_input(bsdf, "Subsurface Radius", (0.002, 0.0015, 0.0005))
    set_input(bsdf, "Subsurface Scale", 1.0)
    bump(nodes, links, fine, 0.25, 0.00004, bsdf)
    return mat


def servo_plastic():
    mat, nodes, links, bsdf = new_material("servo")
    bsdf.inputs["Base Color"].default_value = (*srgb_to_linear((0.045, 0.045, 0.05)), 1.0)
    bsdf.inputs["Roughness"].default_value = 0.32
    return mat


def apple_skin(radius: float):
    """Red apple skin: a yellow-green ground color near the stem and in one patch, red streaks, pale dots, wax gloss."""
    mat, nodes, links, bsdf = new_material("apple")
    vec = object_coords(nodes, links)
    red, dark = srgb_to_linear((0.66, 0.05, 0.06)), srgb_to_linear((0.40, 0.02, 0.04))
    ground = srgb_to_linear((0.80, 0.68, 0.22))

    # Streaks from stem to base: noise that is long in z (the stem axis).
    streak = noise(nodes, links, object_coords(nodes, links, (1.0, 1.0, 0.06)), 190.0, detail=3.0)
    skin = mix(nodes, links, ramp(nodes, links, streak, [(0.35, 0.0), (0.75, 1.0)]), red, dark)

    # Ground color: where a large soft noise is high, and near the stem (high z).
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(vec, sep.inputs["Vector"])
    height = nodes.new("ShaderNodeMapRange")
    height.inputs["From Min"].default_value = 0.62 * radius
    height.inputs["From Max"].default_value = 1.0 * radius
    links.new(sep.outputs["Z"], height.inputs["Value"])
    patch = ramp(nodes, links, noise(nodes, links, vec, 14.0, detail=3.0), [(0.58, 0.0), (0.86, 0.7)])
    add = nodes.new("ShaderNodeMath")
    add.operation = "MAXIMUM"
    links.new(height.outputs["Result"], add.inputs[0])
    links.new(patch, add.inputs[1])
    broken = nodes.new("ShaderNodeMath")  # break the edge of the ground color with the streaks
    broken.operation = "MULTIPLY"
    links.new(add.outputs["Value"], broken.inputs[0])
    links.new(ramp(nodes, links, streak, [(0.30, 0.15), (0.75, 1.0)]), broken.inputs[1])
    skin = mix(nodes, links, broken.outputs["Value"], skin, ground)

    # Lenticels: small pale dots.
    voronoi = nodes.new("ShaderNodeTexVoronoi")
    voronoi.inputs["Scale"].default_value = 520.0
    links.new(vec, voronoi.inputs["Vector"])
    dots = ramp(nodes, links, voronoi.outputs["Distance"], [(0.0, 0.55), (0.11, 0.0)])
    skin = mix(nodes, links, dots, skin, srgb_to_linear((0.86, 0.72, 0.45)))

    links.new(skin, bsdf.inputs["Base Color"])
    links.new(ramp(nodes, links, noise(nodes, links, vec, 60.0), [(0.0, 0.28), (1.0, 0.42)]), bsdf.inputs["Roughness"])
    set_input(bsdf, "Subsurface Weight", 0.05)
    set_input(bsdf, "Subsurface Radius", (0.006, 0.003, 0.0015))
    set_input(bsdf, "Subsurface Scale", 1.0)
    set_input(bsdf, "Coat Weight", 0.2)
    set_input(bsdf, "Coat Roughness", 0.22)
    bump(nodes, links, noise(nodes, links, vec, 240.0, detail=2.0), 0.08, 0.00015, bsdf)
    return mat


def wood(name: str, light, dark, ring_scale: float):
    """Wood: rings bent by noise. `light` and `dark` are sRGB colors."""
    mat, nodes, links, bsdf = new_material(name)
    vec = object_coords(nodes, links, (1.0, 1.0, 0.12))
    wave = nodes.new("ShaderNodeTexWave")
    wave.wave_type = "RINGS"
    wave.inputs["Scale"].default_value = ring_scale
    wave.inputs["Distortion"].default_value = 6.0
    wave.inputs["Detail"].default_value = 3.0
    wave.inputs["Detail Scale"].default_value = 1.5
    links.new(vec, wave.inputs["Vector"])
    fibers = noise(nodes, links, object_coords(nodes, links, (1.0, 1.0, 0.02)), 700.0, detail=2.0)
    color = mix(nodes, links, wave.outputs["Fac"], srgb_to_linear(light), srgb_to_linear(dark))
    color = mix(nodes, links, ramp(nodes, links, fibers, [(0.3, 0.0), (0.8, 0.22)]), color, srgb_to_linear(dark))
    links.new(color, bsdf.inputs["Base Color"])
    links.new(ramp(nodes, links, fibers, [(0.0, 0.42), (1.0, 0.6)]), bsdf.inputs["Roughness"])
    bump(nodes, links, fibers, 0.2, 0.0001, bsdf)
    return mat


def desk():
    """A matte light-gray desk top with a faint texture."""
    mat, nodes, links, bsdf = new_material("desk")
    vec = object_coords(nodes, links)
    speckle = noise(nodes, links, vec, 420.0, detail=3.0)
    cloud = noise(nodes, links, vec, 6.0, detail=3.0)
    base = mix(nodes, links, cloud, srgb_to_linear((0.80, 0.80, 0.78)), srgb_to_linear((0.86, 0.86, 0.85)))
    links.new(base, bsdf.inputs["Base Color"])
    links.new(ramp(nodes, links, speckle, [(0.0, 0.38), (1.0, 0.55)]), bsdf.inputs["Roughness"])
    bump(nodes, links, speckle, 0.12, 0.00006, bsdf)
    return mat


def desk_mat():
    """A dark work mat under the arm, like a cutting mat: matte, with a fine grain."""
    mat, nodes, links, bsdf = new_material("mat")
    vec = object_coords(nodes, links)
    grain = noise(nodes, links, vec, 1400.0, detail=2.0)
    links.new(mix(nodes, links, grain, srgb_to_linear((0.17, 0.19, 0.20)), srgb_to_linear((0.21, 0.23, 0.24))),
              bsdf.inputs["Base Color"])
    links.new(ramp(nodes, links, grain, [(0.0, 0.55), (1.0, 0.72)]), bsdf.inputs["Roughness"])
    bump(nodes, links, grain, 0.15, 0.00005, bsdf)
    return mat


def plain(name: str, srgb, roughness: float):
    mat, _, _, bsdf = new_material(name)
    bsdf.inputs["Base Color"].default_value = (*srgb_to_linear(srgb), 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


# --- geometry -------------------------------------------------------------------------------------------------


def add_mesh(name: str, verts, faces, material, world: Matrix, smooth_angle_deg: float = 35.0):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
    if smooth_angle_deg < 180.0 and hasattr(mesh, "set_sharp_from_angle"):
        mesh.set_sharp_from_angle(angle=math.radians(smooth_angle_deg))  # keep the hard edges of machine parts
    obj = bpy.data.objects.new(name, mesh)
    obj.matrix_world = world
    obj.data.materials.append(material)
    bpy.context.collection.objects.link(obj)
    return obj


def pose_matrix(row) -> Matrix:
    """One pose row of the scene file: position (3) and rotation matrix (9, row-major)."""
    rot = np.asarray(row[3:12], dtype=float).reshape(3, 3)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rot, row[:3]
    return Matrix(m.tolist())


def add_box(name: str, size, pos, material, bevel: float = 0.0):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=pos)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(scale=True)
    if bevel > 0.0:
        mod = obj.modifiers.new("bevel", "BEVEL")
        mod.width, mod.segments = bevel, 3
    obj.data.materials.append(material)
    return obj


def add_stem(apple_obj, base_z: float, length: float):
    """A short bent stem in the dimple of the apple. It follows the apple: it is a child of the apple object."""
    curve = bpy.data.curves.new("stem", "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth, curve.bevel_resolution = 0.0011, 4
    spline = curve.splines.new("BEZIER")
    spline.bezier_points.add(2)
    points = [(0.0, 0.0, base_z - 0.001), (0.0012, 0.0004, base_z + 0.55 * length), (0.0045, 0.001, base_z + length)]
    for bp, co, radius in zip(spline.bezier_points, points, (1.0, 0.8, 1.25)):
        bp.co, bp.radius = co, radius
        bp.handle_left_type = bp.handle_right_type = "AUTO"
    curve.use_fill_caps = True
    obj = bpy.data.objects.new("stem", curve)
    obj.parent = apple_obj
    obj.data.materials.append(plain("stem", (0.23, 0.15, 0.08), 0.8))
    bpy.context.collection.objects.link(obj)
    return obj


def add_area_light(name: str, location, target, size, power: float, color=(1.0, 1.0, 1.0)):
    light = bpy.data.lights.new(name, "AREA")
    light.shape, light.size, light.size_y = "RECTANGLE", size[0], size[1]
    light.energy, light.color = power, color
    obj = bpy.data.objects.new(name, light)
    obj.location = location
    obj.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(obj)
    return obj


# --- scene ----------------------------------------------------------------------------------------------------


def build_scene(scene_file: Path, frame: int):
    data = np.load(scene_file, allow_pickle=False)
    names, materials, poses = data["names"], data["materials"], data["frames"][frame]
    mats = {"printed": printed_plastic(), "servo": servo_plastic(),
            "apple": apple_skin(float(data["apple_top"]) / 0.9)}
    apple_center = None
    for k, (name, material) in enumerate(zip(names, materials)):
        is_apple = material == "apple"
        obj = add_mesh(f"{k:02d}_{name}", data[f"v{k}"], data[f"f{k}"], mats[str(material)], pose_matrix(poses[k]),
                       smooth_angle_deg=180.0 if is_apple else 35.0)
        if is_apple:
            apple_center = Vector(poses[k][:3].tolist())
            add_stem(obj, float(data["apple_stem_base"]), 0.016)
            sub = obj.modifiers.new("subdivision", "SUBSURF")
            sub.levels = sub.render_levels = 1

    block_size, block_pos = data["block_size"].tolist(), data["block_pos"].tolist()
    add_box("block", block_size, block_pos, wood("block_wood", (0.74, 0.58, 0.39), (0.62, 0.45, 0.27), 38.0), bevel=0.002)
    add_box("desk", (3.5, 3.5, 0.04), (0.0, 0.0, -0.021), desk())
    add_box("mat", (1.3, 1.3, 0.003), (0.0, -0.15, 0.0005), desk_mat(), bevel=0.001)
    wall = plain("wall", (0.80, 0.81, 0.82), 0.9)
    add_box("wall_back", (5.0, 0.05, 2.5), (0.0, 1.75, 1.2), wall)
    add_box("wall_side", (0.05, 5.0, 2.5), (1.75, 0.0, 1.2), wall)
    add_box("wall_side_2", (0.05, 5.0, 2.5), (-1.75, 0.0, 1.2), wall)
    return apple_center


def setup_camera_and_light(apple_center: Vector, args) -> None:
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new("camera")
    cam_data.lens, cam_data.sensor_width = args.lens, 36.0
    cam_data.dof.use_dof, cam_data.dof.aperture_fstop = True, args.fstop
    cam = bpy.data.objects.new("camera", cam_data)
    target = Vector(args.look_at)
    cam.location = Vector(args.camera)
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam_data.dof.focus_distance = (apple_center - cam.location).length
    bpy.context.collection.objects.link(cam)
    scene.camera = cam

    # A big soft window light from the left of the camera, a weak warm fill from the right, a rim light from behind.
    add_area_light("window", (-1.1, -1.1, 1.3), apple_center, (1.3, 1.0), 105.0, (1.0, 0.98, 0.95))
    add_area_light("fill", (0.9, -1.2, 0.6), apple_center, (1.0, 1.0), 10.0, (1.0, 0.93, 0.85))
    add_area_light("rim", (1.0, 0.3, 1.1), apple_center, (0.6, 0.6), 30.0, (0.92, 0.96, 1.0))
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (0.75, 0.82, 0.95, 1.0)
    background.inputs["Strength"].default_value = 0.15
    scene.world = world


def setup_render(args) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.render.resolution_x, scene.render.resolution_y = args.width, args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.color_mode = "RGB"
    if args.out.suffix.lower() in (".jpg", ".jpeg"):
        scene.render.image_settings.file_format = "JPEG"
        scene.render.image_settings.quality = 92
    else:
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.compression = 60
    if args.threads > 0:
        scene.render.threads_mode, scene.render.threads = "FIXED", args.threads
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Punchy"
    except TypeError:
        pass  # an older Blender: keep its default view transform
    scene.view_settings.exposure = args.exposure
    scene.render.filepath = str(args.out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scene", type=Path, default=REPO / "logs" / "hero" / "so100_apple_scene.npz")
    ap.add_argument("--out", type=Path, default=REPO / "assets" / "readme" / "so100_apple.jpg",
                    help="picture file: .jpg (quality 92) or .png")
    ap.add_argument("--frame", type=int, default=-1, help="simulation frame to draw; -1 is the last one")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=900)
    ap.add_argument("--samples", type=int, default=384)
    ap.add_argument("--threads", type=int, default=0, help="0: all cores")
    ap.add_argument("--camera", type=float, nargs=3, default=[-0.37, -1.12, 0.37], help="camera position [m]")
    ap.add_argument("--look-at", type=float, nargs=3, default=[0.05, -0.27, 0.105])
    ap.add_argument("--lens", type=float, default=58.0, help="focal length [mm], full-frame sensor")
    ap.add_argument("--fstop", type=float, default=18.0)
    ap.add_argument("--exposure", type=float, default=0.0)
    args = ap.parse_args()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    apple_center = build_scene(args.scene, args.frame)
    setup_camera_and_light(apple_center, args)
    setup_render(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.render.render(write_still=True)
    print(f"[hero] wrote {args.out} ({args.width} x {args.height}, {args.samples} samples, frame {args.frame})")


if __name__ == "__main__":
    main()
