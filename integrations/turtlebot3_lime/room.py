"""The room of the upstream tutorials, as MuJoCo elements and as an occupancy map.

The sizes and positions come from upstream `isaac/common/scene.py` (lines 20 to 54): a floor of
6 m by 5 m, four walls, three box obstacles and four objects on the floor. Upstream loads
scanned objects from an NVIDIA server. The lesson uses simple shapes with the upstream positions
and masses: a banana of three capsules, a hollow bowl of 16 wall boxes, and two cylinders.
"""

import math
from pathlib import Path

import numpy as np

from .model import WORLD_BITS
from .urdf import UPSTREAM

ROOM_X, ROOM_Y = (-2.0, 4.0), (-2.5, 2.5)  # scene.py:20-21
WALL_HEIGHT, WALL_THICKNESS = 0.6, 0.1  # scene.py:22-23
OBSTACLES = (("Pillar", 2.0, -1.2, 0.4, 0.4, 0.6), ("Crate", 2.6, 1.3, 0.7, 0.4, 0.4),
             ("Divider", 1.2, 1.9, 0.1, 1.2, 0.6))  # scene.py:26-30: name, center x, y, size x, y, z
# scene.py:36-41: x, y, yaw in degrees; scene.py:153-157: mass in kg
MUG = dict(x=0.70, y=0.18, half_height=0.041, radius=0.042, mass=0.118)
BANANA = dict(x=0.80, y=-0.12, yaw=20.0, radius=0.018, length=0.19, mass=0.066)
BOWL = dict(x=1.00, y=0.40, radius=0.12, height=0.084)  # 1.5 times the scanned bowl, scene.py:203
BOTTLE = dict(x=0.95, y=-0.38, half_height=0.096, radius=0.04, mass=0.603)
CONE = dict(x=1.2, y=-0.3, radius=0.11, height=0.46, mass=1.0)  # scene.py:43-45; radius at the lidar height
MORE_BANANAS = ((2.70, -1.70, -60.0), (1.60, 2.05, 10.0))  # scene.py:48-51
TIDY_MOVES = {"mug": (-1.2, -1.4), "bottle": (3.4, 0.9)}  # scene.py:54
MAP_RESOLUTION, MAP_ORIGIN, MAP_SHAPE = 0.05, (-2.2, -2.7), (108, 128)  # maps/lime_room.yaml, lime_room.pgm
MAP_BAND = (0.01, 0.50)  # m above the floor, 11_make_map.py:35
UPSTREAM_MAP = UPSTREAM / "ros2_ws" / "src" / "lime_isaac_bringup" / "maps" / "lime_room.pgm"


def boxes():
    """The walls and obstacles as (name, center x, y, size x, y, z). Same rule as scene.py:75-82."""
    (x0, x1), (y0, y1), t, h = ROOM_X, ROOM_Y, WALL_THICKNESS, WALL_HEIGHT
    walls = [("Wall_North", (x0 + x1) / 2, y1 + t / 2, x1 - x0 + 2 * t, t, h),
             ("Wall_South", (x0 + x1) / 2, y0 - t / 2, x1 - x0 + 2 * t, t, h),
             ("Wall_East", x1 + t / 2, (y0 + y1) / 2, t, y1 - y0, h),
             ("Wall_West", x0 - t / 2, (y0 + y1) / 2, t, y1 - y0, h)]
    return walls + list(OBSTACLES)


def _quat(yaw_deg):
    half = math.radians(yaw_deg) / 2.0
    return f"{math.cos(half):.9g} 0 0 {math.sin(half):.9g}"


def banana_xml(name, x, y, yaw_deg):
    """A banana of three capsules on a flat arc, 0.19 m long. It moves freely."""
    r, half = BANANA["radius"], BANANA["length"] / 2.0 - BANANA["radius"]
    points = [(-half, 0.012), (-half / 3.0, -0.004), (half / 3.0, -0.004), (half, 0.012)]
    grip = 'friction="1 0.02 0.0001" condim="4" solref="0.004 1" solimp="0.95 0.99 0.001"'
    parts = "".join(
        f'<geom name="{name}_{k}" type="capsule" size="{r}" fromto="{a[0]:.5f} {a[1]:.5f} 0 {b[0]:.5f} {b[1]:.5f} 0" '
        f'mass="{BANANA["mass"] / 3.0:.6f}" rgba="0.95 0.82 0.15 1" contype="{WORLD_BITS[0]}" '
        f'conaffinity="{WORLD_BITS[1]}" {grip}/>'
        for k, (a, b) in enumerate(zip(points[:-1], points[1:])))
    return (f'<body name="{name}" pos="{x} {y} {r + 0.002}" quat="{_quat(yaw_deg)}">'
            f'<freejoint name="{name}"/>{parts}</body>')


def bowl_xml(name="bowl", x=BOWL["x"], y=BOWL["y"], sides=16):
    """A hollow bowl that does not move: a floor disc and a ring of thin boxes."""
    radius, height, wall = BOWL["radius"], BOWL["height"], 0.004
    bits = f'contype="{WORLD_BITS[0]}" conaffinity="{WORLD_BITS[1]}" rgba="0.75 0.15 0.15 1"'
    parts = [f'<geom name="{name}_floor" type="cylinder" size="{radius} 0.002" pos="0 0 0.002" {bits}/>']
    width = radius * math.tan(math.pi / sides) + wall
    for k in range(sides):
        a = 2.0 * math.pi * k / sides
        parts.append(f'<geom name="{name}_wall{k}" type="box" size="{wall} {width:.5f} {height / 2}" '
                     f'pos="{radius * math.cos(a):.5f} {radius * math.sin(a):.5f} {height / 2}" '
                     f'quat="{math.cos(a / 2):.9g} 0 0 {math.sin(a / 2):.9g}" {bits}/>')
    return f'<body name="{name}" pos="{x} {y} 0">{"".join(parts)}</body>'


def cylinder_xml(name, spec, color, xy=None):
    """A cylinder that stands on the floor and moves freely (mug, bottle, cone)."""
    x, y = xy if xy is not None else (spec["x"], spec["y"])
    half = spec.get("half_height", spec.get("height", 0.0) / 2.0)
    return (f'<body name="{name}" pos="{x} {y} {half + 0.002}"><freejoint name="{name}"/>'
            f'<geom name="{name}" type="cylinder" size="{spec["radius"]} {half}" mass="{spec["mass"]}" '
            f'rgba="{color}" contype="{WORLD_BITS[0]}" conaffinity="{WORLD_BITS[1]}"/></body>')


def world_xml(objects=True, cone=False, tidy=False):
    """The room as elements of the MuJoCo worldbody.

    objects  the mug, the banana, the bowl and the bottle of tutorials 08 to 13
    cone     the traffic cone of tutorial 11: an obstacle that is not in the map
    tidy     the setup of tutorial 16: mug and bottle moved away, two more bananas
    """
    bits = f'contype="{WORLD_BITS[0]}" conaffinity="{WORLD_BITS[1]}"'
    lines = []
    for name, cx, cy, sx, sy, sz in boxes():
        color = "0.85 0.85 0.82 1" if name.startswith("Wall") else "0.95 0.55 0.15 1"
        lines.append(f'<geom name="{name}" type="box" size="{sx / 2} {sy / 2} {sz / 2}" pos="{cx} {cy} {sz / 2}" '
                     f'rgba="{color}" {bits}/>')
    if objects:
        lines.append(cylinder_xml("mug", MUG, "0.85 0.2 0.2 1", TIDY_MOVES["mug"] if tidy else None))
        lines.append(cylinder_xml("bottle", BOTTLE, "0.9 0.75 0.1 1", TIDY_MOVES["bottle"] if tidy else None))
        lines.append(bowl_xml())
        lines.append(banana_xml("banana", BANANA["x"], BANANA["y"], BANANA["yaw"]))
        if tidy:
            for k, (x, y, yaw) in enumerate(MORE_BANANAS, start=2):
                lines.append(banana_xml(f"banana{k}", x, y, yaw))
    if cone:
        lines.append(cylinder_xml("cone", CONE, "0.95 0.4 0.1 1"))
    return "\n".join("    " + line for line in lines)


def occupancy(resolution=MAP_RESOLUTION, origin=MAP_ORIGIN, shape=MAP_SHAPE, band=MAP_BAND, extra=()):
    """The map of what stays put: True where a wall or an obstacle touches the cell. Row 0 is the lowest y.

    A cell is occupied when a box overlaps it and the box reaches into the height band.
    `extra` adds circles (x, y, radius), for example known things on the floor.
    """
    rows, cols = shape
    x_lo = origin[0] + resolution * np.arange(cols)
    y_lo = origin[1] + resolution * np.arange(rows)
    grid = np.zeros(shape, dtype=bool)
    eps = 1e-9
    for _name, cx, cy, sx, sy, sz in boxes():
        if sz <= band[0] or 0.0 >= band[1]:
            continue
        in_x = (x_lo + resolution > cx - sx / 2 + eps) & (x_lo < cx + sx / 2 - eps)
        in_y = (y_lo + resolution > cy - sy / 2 + eps) & (y_lo < cy + sy / 2 - eps)
        grid |= np.outer(in_y, in_x)
    if extra:
        xc, yc = np.meshgrid(x_lo + resolution / 2, y_lo + resolution / 2)
        for x, y, radius in extra:
            grid |= np.hypot(xc - x, yc - y) <= radius
    return grid


def read_pgm(path=UPSTREAM_MAP):
    """A binary PGM map as (occupied, free). Row 0 is the lowest y, as in `occupancy`."""
    data = Path(path).read_bytes()
    fields, pos = [], 0
    while len(fields) < 4:  # magic, width, height, maximum
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        token = data[pos:end]
        pos = end + 1
        if token.startswith(b"#"):
            pos = data.index(b"\n", pos) + 1
        elif token:
            fields.append(token)
    assert fields[0] == b"P5", fields
    width, height = int(fields[1]), int(fields[2])
    pixels = np.frombuffer(data, dtype=np.uint8, count=width * height, offset=pos).reshape(height, width)
    pixels = np.flipud(pixels)  # PGM rows go from the top down
    return pixels < 50, pixels > 250


def cell_of(x, y, resolution=MAP_RESOLUTION, origin=MAP_ORIGIN):
    """(row, column) of the map cell that holds the world point (x, y)."""
    return int(math.floor((y - origin[1]) / resolution)), int(math.floor((x - origin[0]) / resolution))


def center_of(row, col, resolution=MAP_RESOLUTION, origin=MAP_ORIGIN):
    return origin[0] + (col + 0.5) * resolution, origin[1] + (row + 0.5) * resolution
