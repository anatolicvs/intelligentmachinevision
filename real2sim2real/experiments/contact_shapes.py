"""Contact shapes: the convex contact meshes of a scene file against the simplest shapes that fit, in physics steps per second.

    python -m real2sim2real.experiments.contact_shapes simplify ROBOT_DIR OUT_DIR [PART ...]   # a copy with simpler contacts
    python -m real2sim2real.experiments.contact_shapes speed OUT.json NAME=ROBOT_DIR ...       # one GPU

`simplify` replaces every convex contact mesh by the box, cylinder or capsule with the largest overlap. With PART
names, the meshes whose name holds one of them stay as they are, and all other meshes lose their contact. It changes only
the tags of contact meshes and stops when a mass or an inertia changes. `speed` measures the physics steps per second of one
GPU over all worlds, for a growing number of worlds, and writes OUT.json. tutorial_results.py puts these files into
results/contact_shapes.json. The idea to train on simple contact shapes and to test on the detailed ones comes from an
article of Applied Intuition (third_party/REFERENCES.md); the code is our own.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

def inside(kind: str, size, p: np.ndarray) -> np.ndarray:
    """Which points p, in the frame of the shape, lie inside it. Sizes as in MuJoCo: half lengths, or radius and half length."""
    if kind == "box":
        return (np.abs(p) <= size).all(-1)
    r = np.hypot(p[..., 0], p[..., 1])
    if kind == "cylinder":
        return (r <= size[0]) & (np.abs(p[..., 2]) <= size[1])
    return np.hypot(r, np.maximum(np.abs(p[..., 2]) - size[1], 0)) <= size[0]


def volume(kind: str, size) -> float:
    if kind == "box":
        return float(8 * np.prod(size))
    round_ends = 4 / 3 * np.pi * size[0] ** 3 if kind == "capsule" else 0
    return float(2 * np.pi * size[0] ** 2 * size[1] + round_ends)


def fit(vertices: np.ndarray) -> dict:
    """The simple shape with the largest overlap (intersection over union) with the hull of the vertices.

    It tries 3 long axes and 60 turns around each."""
    from scipy.spatial import ConvexHull, Delaunay
    rng, best = np.random.default_rng(0), None
    for axes in (np.eye(3), np.eye(3)[[1, 2, 0]], np.eye(3)[[2, 0, 1]]):
        w = vertices @ axes.T
        hull, lo, hi = ConvexHull(w), w.min(0), w.max(0)
        p = rng.uniform(lo, hi, (4000, 3))
        real = Delaunay(w[hull.vertices]).find_simplex(p) >= 0
        for angle in np.radians(np.arange(0, 180, 3)):
            c, s = np.cos(angle), np.sin(angle)
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            q = w @ R
            half, middle = np.ptp(q, 0) / 2, (q.min(0) + q.max(0)) / 2
            tries = [("box", half, np.eye(3))]
            if angle == 0:                                                               # a cylinder with the same footprint area
                tries.append(("cylinder", np.array([np.sqrt(ConvexHull(w[:, :2]).volume / np.pi), half[2]]), np.eye(3)))
            r = min(half[1], half[2])
            if half[0] > r:                                                              # a capsule along the x axis of the box
                tries.append(("capsule", np.array([r, half[0] - r]), np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0.0]])))
            for kind, size, lay in tries:
                turn, centre = R @ lay, R @ middle
                both = (inside(kind, size, (p - centre) @ turn) & real).mean() * np.prod(hi - lo)
                overlap = both / (hull.volume + volume(kind, size) - both)
                if best is None or overlap > best["overlap"]:
                    best = {"kind": kind, "size": size, "pos": axes.T @ centre, "turn": axes.T @ turn, "overlap": float(overlap)}
    return best


def simplify(robot_dir: Path, out: Path, parts: tuple[str, ...] = ()) -> list[dict]:
    import mujoco
    xml = json.loads((robot_dir / "task.json").read_text())["scene_xml"]
    if out.exists():
        raise SystemExit(f"{out} exists")
    shutil.copytree(robot_dir, out)
    file = out / xml
    m, text, report = mujoco.MjModel.from_xml_path(str(robot_dir / xml)), file.read_text(), []
    numbers = lambda x: " ".join(f"{i:.6g}" for i in x)
    for g in range(m.ngeom):
        name = m.geom(g).name
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        if not name:
            raise SystemExit("a contact mesh without a name")
        tag = re.search(rf'<geom [^>]*name="{re.escape(name)}"[^>]*>', text).group(0)
        if parts and not any(x in name for x in parts):
            text = text.replace(tag, re.sub(r'\s(contype|conaffinity)="[^"]*"', "", tag).replace("<geom", '<geom contype="0" conaffinity="0"', 1))
            report.append({"part": name, "becomes": "no contact"})
            continue
        if parts:
            report.append({"part": name, "becomes": "as before"})
            continue
        k, R, q = m.geom_dataid[g], np.zeros(9), np.zeros(4)
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        s = fit(v @ R.reshape(3, 3).T + m.geom_pos[g])                                   # in the frame of the body
        mujoco.mju_mat2Quat(q, s["turn"].ravel())
        clean = re.sub(r'\s(type|mesh|pos|quat|size|axisangle|euler)="[^"]*"', "", tag)
        text = text.replace(tag, clean.replace("<geom", f'<geom type="{s["kind"]}" size="{numbers(s["size"])}" pos="{numbers(s["pos"])}" quat="{numbers(q)}"', 1))
        report.append({"part": name, "corners": int(len(v)), "becomes": s["kind"], "overlap": round(s["overlap"], 3)})
    file.write_text(text)
    a = mujoco.MjModel.from_xml_path(str(file))
    if not np.allclose(a.body_mass, m.body_mass) or not np.allclose(a.body_inertia, m.body_inertia):
        raise SystemExit("the masses changed")
    (out / "simplified.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def one_speed(robot_dir: Path, worlds: int, seconds: float = 4.0) -> dict:
    """World steps per second with random actions, and the memory in use on this GPU."""
    import torch
    import warp as wp

    from ..rl import lift_env as L
    env = L.LiftEnv(robot_dir, worlds)
    env.reset()
    act = lambda: 0.5 * torch.randn((worlds, *env.single_action_space.shape), device=env.device)
    for _ in range(20):
        env.step(act())
    wp.synchronize_device("cuda:0")
    t, n = time.time(), 0
    while time.time() - t < seconds:
        env.step(act())
        n += 1
        if n % 4 == 0:
            wp.synchronize_device("cuda:0")
    wp.synchronize_device("cuda:0")
    rate = n * L.SUBSTEPS * worlds / (time.time() - t)
    free, total = torch.cuda.mem_get_info()
    return {"worlds": worlds, "world_steps_per_second": round(rate), "gigabytes": round((total - free) / 1e9, 2), "gpu": torch.cuda.get_device_name(0)}


def speed(out: Path, scenes: dict[str, Path], sizes=(256, 2048, 8192, 16384, 32768, 65536)) -> None:
    """Every measurement runs in its own process, so memory of an earlier one cannot count twice. Three repeats, middle one kept."""
    rows = []
    for name, folder in scenes.items():
        for n in sizes:
            runs = []
            for _ in range(3):
                p = subprocess.run([sys.executable, "-W", "ignore", "-m", __spec__.name, "one", str(folder), str(n)], capture_output=True, text=True)
                line = next((x for x in p.stdout.splitlines() if x.startswith("{")), None)
                if line is None:
                    break
                runs.append(json.loads(line))
            full = not runs and ("out of memory" in (p.stderr + p.stdout).lower() or "failed to allocate" in (p.stderr + p.stdout).lower())
            if runs:
                runs.sort(key=lambda r: r["world_steps_per_second"])
                rows.append({"shapes": name, **runs[len(runs) // 2], "slowest": runs[0]["world_steps_per_second"], "fastest": runs[-1]["world_steps_per_second"]})
            else:
                rows.append({"shapes": name, "worlds": n, "failed": "out of memory" if full else p.stderr[-400:]})
            print(rows[-1], flush=True)
            out.write_text(json.dumps({"rows": rows}, indent=1) + "\n")
            if not runs:
                break


if __name__ == "__main__":
    what, rest = sys.argv[1], sys.argv[2:]
    if what == "simplify":
        for r in simplify(Path(rest[0]), Path(rest[1]), tuple(rest[2:])):
            print(r)
    elif what == "one":
        print(json.dumps(one_speed(Path(rest[0]), int(rest[1]))))
    else:
        speed(Path(rest[0]), {k: Path(v) for k, v in (x.split("=", 1) for x in rest[1:])})
