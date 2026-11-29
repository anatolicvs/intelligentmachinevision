"""The MuJoCo scene of the lesson and the ray casting of the spinning LiDAR.

The scene is one floor of a building: an outer wall, an island in the middle, a corridor around
the island (the loop), six partition walls with door openings (the rooms), pillars, furniture and
ceiling beams. All geoms are static. The numbers are ours.

`mujoco` is imported inside the functions: `scene_primitives()` and `scene_xml()` are pure.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from . import rig

CEILING = 3.2      # m, height of the room
WALL = 0.2         # m, wall thickness
OUTER_X, OUTER_Y = 16.0, 10.0     # half sizes of the building (inner faces)
ISLAND_X, ISLAND_Y = 9.0, 3.0     # half sizes of the island
DOOR_TOP = 2.3     # m, a door opening has a wall above this height


@dataclasses.dataclass(frozen=True)
class Primitive:
    name: str
    kind: str                 # "box" or "cylinder"
    pos: tuple                # center, m
    size: tuple               # box: half sizes (x, y, z). cylinder: (radius, half height)
    yaw: float = 0.0          # rad, MuJoCo euler angle about z
    tilt: float = 0.0         # rad, MuJoCo euler angle about y


def _wall_x(name, x0, x1, y, z0=0.0, z1=CEILING):
    """A wall along x, centered on the line y."""
    return Primitive(name, "box", ((x0 + x1) / 2, y, (z0 + z1) / 2), ((x1 - x0) / 2, WALL / 2, (z1 - z0) / 2))


def _wall_y(name, x, y0, y1, z0=0.0, z1=CEILING):
    """A wall along y, centered on the line x."""
    return Primitive(name, "box", (x, (y0 + y1) / 2, (z0 + z1) / 2), (WALL / 2, (y1 - y0) / 2, (z1 - z0) / 2))


def scene_primitives() -> list:
    """All geoms except the floor plane."""
    p = []
    ox, oy, ix, iy = OUTER_X, OUTER_Y, ISLAND_X, ISLAND_Y
    # Outer walls (inner faces at +-OUTER) and the ceiling slab.
    p += [
        _wall_x("outer_north", -ox - WALL, ox + WALL, oy + WALL / 2),
        _wall_x("outer_south", -ox - WALL, ox + WALL, -oy - WALL / 2),
        _wall_y("outer_east", ox + WALL / 2, -oy, oy),
        _wall_y("outer_west", -ox - WALL / 2, -oy, oy),
        Primitive("ceiling", "box", (0.0, 0.0, CEILING + 0.1), (ox + WALL, oy + WALL, 0.1)),
        Primitive("island", "box", (0.0, 0.0, CEILING / 2), (ix, iy, CEILING / 2)),
    ]
    # Partition walls across the corridor. Each has one door opening with a wall above it.
    # (name, axis, position on the corridor, door from, door to)
    north = [("part_n1", -4.0, 4.6, 8.2), ("part_n2", 5.0, 4.6, 8.2)]
    south = [("part_s1", -6.0, -8.2, -4.6), ("part_s2", 3.0, -8.2, -4.6)]
    for name, x, d0, d1 in north:
        p += [_wall_y(name + "_a", x, iy, d0), _wall_y(name + "_b", x, d1, oy), _wall_y(name + "_top", x, d0, d1, DOOR_TOP)]
    for name, x, d0, d1 in south:
        p += [_wall_y(name + "_a", x, -oy, d0), _wall_y(name + "_b", x, d1, -iy), _wall_y(name + "_top", x, d0, d1, DOOR_TOP)]
    p += [
        _wall_x("part_e_a", ix, 10.3, 0.8), _wall_x("part_e_b", 14.3, ox, 0.8), _wall_x("part_e_top", 10.3, 14.3, 0.8, DOOR_TOP),
        _wall_x("part_w_a", -ox, -14.3, -1.2), _wall_x("part_w_b", -10.3, -ix, -1.2), _wall_x("part_w_top", -14.3, -10.3, -1.2, DOOR_TOP),
    ]
    # Pillars from the floor to the ceiling.
    pillars = [(14.6, -6.0), (14.6, 4.0), (-14.6, 2.5), (-14.4, -7.5), (2.0, 8.8), (-8.0, 8.6),
               (7.0, -8.7), (-1.5, -8.9), (0.0, 4.2), (-3.0, -4.3), (6.5, 4.0), (-12.0, 8.9)]
    for i, (x, y) in enumerate(pillars):
        p.append(Primitive(f"pillar_{i}", "cylinder", (x, y, CEILING / 2), (0.3, CEILING / 2)))
    # Furniture: boxes of several heights, some turned about z, two tilted (ramps).
    furniture = [
        ("cabinet_e", (15.4, -2.0), (0.5, 1.2, 1.0), 0.0, 0.0),
        ("cabinet_w", (-15.3, 6.0), (0.6, 0.8, 0.6), 0.0, 0.0),
        ("desk_n", (10.0, 9.3), (1.5, 0.5, 0.45), 0.0, 0.0),
        ("desk_s", (-11.0, -9.2), (1.0, 0.6, 0.9), 0.0, 0.0),
        ("shelf_island_s", (4.0, -3.7), (1.2, 0.6, 0.5), 0.0, 0.0),
        ("shelf_island_n", (-5.5, 3.6), (0.8, 0.5, 0.7), 0.0, 0.0),
        ("crate_ne", (14.0, 8.4), (0.7, 0.7, 0.6), math.radians(30.0), 0.0),
        ("crate_sw", (-13.8, -8.2), (0.8, 0.5, 0.8), math.radians(-20.0), 0.0),
        ("crate_se", (13.6, -8.6), (0.6, 0.9, 0.4), math.radians(55.0), 0.0),
        ("crate_nw", (-14.2, 8.5), (0.9, 0.6, 1.1), math.radians(15.0), 0.0),
        ("ramp_n", (-1.0, 9.0), (1.4, 0.7, 0.05), math.radians(10.0), math.radians(-18.0)),
        ("ramp_s", (10.5, -9.0), (1.2, 0.6, 0.05), math.radians(-35.0), math.radians(20.0)),
        ("locker_e", (9.5, -1.8), (0.4, 0.9, 1.2), 0.0, 0.0),
        ("locker_w", (-9.6, 1.6), (0.5, 0.7, 0.9), 0.0, 0.0),
    ]
    for name, (x, y), size, yaw, tilt in furniture:
        z = size[2] if tilt == 0.0 else 0.6
        p.append(Primitive(name, "box", (x, y, z), size, yaw, tilt))
    # Beams below the ceiling, across the corridor.
    beams = [("beam_n", (0.5, 6.5), (0.15, 3.5, 0.15)), ("beam_s", (-2.0, -6.5), (0.15, 3.5, 0.15)),
             ("beam_e", (12.5, -4.5), (3.5, 0.15, 0.15)), ("beam_w", (-12.5, 5.0), (3.5, 0.15, 0.15))]
    for name, (x, y), size in beams:
        p.append(Primitive(name, "box", (x, y, CEILING - size[2]), size))
    return p


def scene_xml() -> str:
    """MJCF text of the scene: one floor plane and the primitives, all static."""
    rows = ['<geom name="floor" type="plane" pos="0 0 0" size="30 20 0.1"/>']
    for prim in scene_primitives():
        pos = " ".join(f"{v:.6g}" for v in prim.pos)
        size = " ".join(f"{v:.6g}" for v in prim.size)
        euler = f' euler="0 {prim.tilt:.6g} {prim.yaw:.6g}"' if (prim.yaw or prim.tilt) else ""
        rows.append(f'<geom name="{prim.name}" type="{prim.kind}" pos="{pos}" size="{size}"{euler}/>')
    body = "\n    ".join(rows)
    return (
        '<mujoco model="plain_slam_floor">\n'
        '  <compiler angle="radian" eulerseq="xyz"/>\n'
        "  <worldbody>\n    " + body + "\n  </worldbody>\n</mujoco>\n"
    )


def load_scene():
    """Returns (model, data) with the geom positions computed."""
    import mujoco

    model = mujoco.MjModel.from_xml_string(scene_xml())
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def cast_rays(model, data, origin, directions, cutoff: float):
    """Distances along world rays from one origin (mj_multiRay). Returns (dist, cos_incidence, geom id).

    dist is -1 where the ray hits no geom. cos_incidence is |normal . direction|.
    `cutoff` lets MuJoCo skip geoms that are farther away. It is no range limit: a long wall that
    starts inside the cutoff can return a larger distance. `rig.points_from_ranges` applies the range limit.
    """
    import mujoco

    directions = np.ascontiguousarray(directions, dtype=np.float64).reshape(-1, 3)
    n = directions.shape[0]
    geomid = np.zeros(n, dtype=np.int32)
    dist = np.zeros(n, dtype=np.float64)
    normal = np.zeros(3 * n, dtype=np.float64)
    mujoco.mj_multiRay(model, data, np.asarray(origin, dtype=np.float64), directions.reshape(-1), None, 1, -1,
                       geomid, dist, normal, n, float(cutoff))
    cos_inc = np.abs(np.einsum("ij,ij->i", normal.reshape(n, 3), directions))
    return dist, np.where(dist >= 0.0, cos_inc, 0.0), geomid


def cast_scans(path: rig.PathConfig, lidar: rig.LidarConfig, starts, model=None, data=None):
    """True ranges of the scans that start at `starts`. Each column has its own sensor pose.

    Returns (ranges, cos_incidence), each float32 with shape (scans, columns, rings); range -1 = no return.
    """
    if model is None:
        model, data = load_scene()
    starts = np.atleast_1d(np.asarray(starts, dtype=np.float64))
    times = rig.column_times(lidar, starts)                         # (scans, columns)
    origins, rots = rig.lidar_poses(path, lidar, times)             # (scans, columns, 3), (..., 3, 3)
    dirs_l = rig.column_directions(lidar)                           # (columns, rings, 3)
    ranges = np.empty((len(starts), lidar.columns, lidar.rings), dtype=np.float32)
    cosines = np.empty_like(ranges)
    for s in range(len(starts)):
        dirs_w = np.einsum("cij,crj->cri", rots[s], dirs_l)         # (columns, rings, 3)
        for c in range(lidar.columns):
            dist, cos_inc, _ = cast_rays(model, data, origins[s, c], dirs_w[c], lidar.max_range * 1.05)
            ranges[s, c] = dist
            cosines[s, c] = cos_inc
    return ranges, cosines


def _cast_chunk(args):
    path, lidar, starts = args
    return cast_scans(path, lidar, starts)


def cast_scans_parallel(path: rig.PathConfig, lidar: rig.LidarConfig, starts, workers: int = 1):
    """`cast_scans` in `workers` processes. The result does not depend on the number of workers."""
    starts = np.asarray(starts, dtype=np.float64)
    if workers <= 1 or len(starts) < 2 * workers:
        return cast_scans(path, lidar, starts)
    import multiprocessing as mp

    chunks = np.array_split(starts, min(len(starts), workers * 4))
    with mp.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_cast_chunk, [(path, lidar, c) for c in chunks])
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
