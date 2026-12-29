#!/usr/bin/env python3
"""From four measurements to a MuJoCo scene: a floor, a fixed table and one tin that can move (ours).

A room scan gives numbers: where the table is, how large it is, how high it is. `scene_xml` turns them into MJCF.
Run it from the repository root (CPU only, about one second):

    pixi run --frozen -e gpusim python fundamentals/mujoco_basics/measured_scene.py
"""

from __future__ import annotations

import mujoco
import numpy as np

TIN_RADIUS, TIN_HALF_HEIGHT, TIN_MASS = 0.033, 0.05, 0.35  # metres, metres, kilograms
SLAB = 0.02  # half of the table top's thickness, metres


def scene_xml(center, half, table_z: float, tin_xy, *, gap: float = 0.0, free: bool = True, condim: int = 4) -> str:
    """MJCF text. center, half: middle and half size of the table (x, y). table_z: height of its upper face.

    gap lifts the tin above the table (negative: it starts inside). free=False leaves the free joint out.
    """
    joint = "<freejoint/>" if free else ""
    return f"""<mujoco model="measured">
  <worldbody>
    <light pos="{center[0]} {center[1]} 2.6" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="8 8 .1"/>
    <body name="table" pos="{center[0]} {center[1]} {table_z - SLAB}">
      <geom name="table_top" type="box" size="{half[0]} {half[1]} {SLAB}"/>
    </body>
    <body name="red_tin" pos="{tin_xy[0]} {tin_xy[1]} {table_z + TIN_HALF_HEIGHT + gap}">
      {joint}
      <geom name="red_tin" type="cylinder" size="{TIN_RADIUS} {TIN_HALF_HEIGHT}" mass="{TIN_MASS}"
            friction="1 .005 .0001" condim="{condim}" rgba=".8 .1 .1 1"/>
    </body>
  </worldbody>
</mujoco>"""


def leave_alone(xml: str, seconds: float = 2.0) -> dict:
    """Run the scene with nobody in it. Heights in millimetres, relative to a tin that stands on the table."""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    tin = m.body("red_tin").id
    rest = d.body("table").xpos[2] + SLAB + TIN_HALF_HEIGHT
    start, top = d.xpos[tin].copy(), d.xpos[tin][2]
    while d.time < seconds:
        mujoco.mj_step(m, d)
        top = max(top, d.xpos[tin][2])
    force, push = np.zeros(6), 0.0
    for i in range(d.ncon):
        mujoco.mj_contactForce(m, d, i, force)
        push += force[0]
    return {"moved_mm": 1000 * float(np.linalg.norm(d.xpos[tin] - start)), "highest_mm": 1000 * float(top - rest),
            "end_mm": 1000 * float(d.xpos[tin][2] - rest), "table_pushes_N": push,
            "weight_N": float(m.body_mass[tin] * -m.opt.gravity[2]), "degrees_of_freedom": m.nv}


CASES = {"on the table": {}, "2 cm above it": {"gap": 0.02}, "5 mm inside it": {"gap": -0.005},
         "2 cm above it, no free joint": {"gap": 0.02, "free": False}}

if __name__ == "__main__":
    print(f"{'the tin starts':30s} {'highest':>9s} {'at the end':>11s} {'table pushes':>13s} {'nv':>3s}")
    for name, change in CASES.items():
        r = leave_alone(scene_xml((0, 0), (0.4, 0.7), 0.75, (0, 0.4), **change))
        print(f"{name:30s} {r['highest_mm']:6.2f} mm {r['end_mm']:8.3f} mm {r['table_pushes_N']:11.2f} N {r['degrees_of_freedom']:3d}")
