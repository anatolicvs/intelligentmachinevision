"""Turn a recorded SO-101 episode (.npz of rollout.py) into a Rerun recording (.rrd) with a layout (ours): stage 2.

Runs in the pinned Rerun environment (rerun-sdk 0.37.1, see pins.txt), so the files open in the web viewer
https://app.rerun.io/version/0.37.1/ and in https://rerun.io/viewer/version/0.37.1.

  RRPY=$IMV_DATA/rerun_web/venv/bin/python
  $RRPY -m integrations.rerun_web.write_rrd EPISODE.npz [EPISODE.npz ...] --out DIR

What goes into the file (entity paths):
  /world/robot/<body>, /world/cube/cube   Transform3D of each body for each state (exact MuJoCo poses)
  /world/.../<geom>                        Mesh3D of each visual geom (static), in its body frame
  /world/goals/<goal>                      the two named goals and the success radius (static)
  /world/cameras/<camera>                  camera pose, Pinhole and JPEG image for each state
  /plots/...                               joint positions, actions, cube distance to each goal
  /episode                                 Markdown card: policy, instruction, outcome
"""

from __future__ import annotations

import argparse
import io
import json
import math
import pathlib
import sys
import time

import numpy as np

APP_ID = "imv_so101_episodes"     # one application id: every episode opens with the same layout
TIMELINE = "sim_time"             # duration timeline: state k at k * control_dt seconds
STEP = "step"                     # sequence timeline: state k at k
JOINT_COLORS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75)]
GOAL_COLORS = {True: (40, 200, 80), False: (235, 120, 30)}    # commanded goal (green), other goal (orange)
GOAL_DIST_COLORS = {"left": (31, 119, 180), "right": (214, 39, 40)}


# ---------------------------------------------------------------------------------------------------
# Pure geometry helpers (tests/test_write_rrd.py)

def wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    """MuJoCo stores quaternions as (w, x, y, z). Rerun takes (x, y, z, w)."""
    q = np.asarray(q)
    return np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1)


def vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals of a triangle mesh (counter-clockwise faces point outward)."""
    v = verts.astype(np.float64)
    face_n = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    n = np.zeros_like(v)
    for i in range(3):
        np.add.at(n, faces[:, i], face_n)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return (n / np.where(length > 0, length, 1.0)).astype(np.float32)


def box_mesh(half: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A box with half sizes `half` as 24 vertices (4 for each side) and 12 triangles, with flat normals."""
    verts, faces, normals = [], [], []
    for axis in range(3):
        for sign in (1.0, -1.0):
            n = np.zeros(3)
            n[axis] = sign
            u, w = [a for a in range(3) if a != axis]
            corners = []
            for cu, cw in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3)
                p[axis], p[u], p[w] = sign * half[axis], cu * half[u], cw * half[w]
                corners.append(p)
            base = len(verts)
            verts += corners
            normals += [n] * 4
            tri = [(0, 1, 2), (0, 2, 3)]
            # Keep the faces counter-clockwise when seen from outside.
            if np.dot(np.cross(corners[1] - corners[0], corners[2] - corners[0]), n) < 0:
                tri = [(0, 2, 1), (0, 3, 2)]
            faces += [(base + a, base + b, base + c) for a, b, c in tri]
    return np.array(verts, np.float32), np.array(faces, np.int32), np.array(normals, np.float32)


def cylinder_mesh(radius: float, half_height: float, segments: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A closed cylinder along z (the MuJoCo cylinder: size = radius, half height)."""
    a = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    ring = np.stack([radius * np.cos(a), radius * np.sin(a)], axis=1)
    verts, normals, faces = [], [], []
    # Side: two rings with outward normals.
    for z in (-half_height, half_height):
        verts += [(x, y, z) for x, y in ring]
        normals += [(math.cos(t), math.sin(t), 0.0) for t in a]
    for i in range(segments):
        j = (i + 1) % segments
        faces += [(i, j, segments + j), (i, segments + j, segments + i)]
    # Caps: a centre vertex and a ring with the cap normal.
    for z, nz in ((half_height, 1.0), (-half_height, -1.0)):
        c = len(verts)
        verts.append((0.0, 0.0, z))
        normals.append((0.0, 0.0, nz))
        verts += [(x, y, z) for x, y in ring]
        normals += [(0.0, 0.0, nz)] * segments
        for i in range(segments):
            j = (i + 1) % segments
            faces.append((c, c + 1 + i, c + 1 + j) if nz > 0 else (c, c + 1 + j, c + 1 + i))
    return np.array(verts, np.float32), np.array(faces, np.int32), np.array(normals, np.float32)


def simplify(verts: np.ndarray, faces: np.ndarray, reduction: float) -> tuple[np.ndarray, np.ndarray]:
    """Quadric decimation (fast-simplification, MIT): drop the fraction `reduction` of the triangles."""
    if reduction <= 0.0:
        return verts, faces
    import fast_simplification
    v, f = fast_simplification.simplify(verts.astype(np.float32), faces.astype(np.int32), target_reduction=reduction)
    return v.astype(np.float32), f.astype(np.int32)


def focal_length(fovy_deg: float, height: int) -> float:
    """Focal length in pixels of a MuJoCo camera: fovy is the full vertical field of view."""
    return 0.5 * height / math.tan(math.radians(fovy_deg) / 2.0)


def body_path(body: str) -> str:
    """MuJoCo body name -> entity path: "robot/base" -> "world/robot/base", "cube/cube" -> "world/cube/cube"."""
    return "world/" + body


def jpeg(image: np.ndarray, quality: int) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def episode_card(meta: dict) -> str:
    """The Markdown card of the episode view."""
    o = meta["outcome"]
    goal = o["goal"]
    verdict = "success" if o["success"] else ("wrong side" if o["nearest"] != goal else "missed the goal")
    text = meta.get("instruction") or f"(the expert sees the goal position: {goal})"
    lines = [
        f"# SO-101 pick cube: {meta['policy_label']}",
        "",
        f"**Instruction:** {text}",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Policy | `{meta['policy']}` (`{meta['checkpoint']}`) |",
        f"| Commanded goal | {goal} at {list(meta['goals'][goal])} m |",
        f"| Seed | {o['seed']} |",
        f"| Result | **{verdict}** |",
        f"| Cube at the last step | {o['cube']} m |",
        f"| Distance to the left goal | {o['dist']['left']:.3f} m |",
        f"| Distance to the right goal | {o['dist']['right']:.3f} m |",
        f"| Success radius | {meta['success_radius']} m |",
        f"| Steps | {o['steps']} at {meta['control_dt']} s |",
        "",
        "Green sphere: the commanded goal. Orange sphere: the other goal. The cameras do not see the goals.",
        "Simulation: MuJoCo Playground task SO101PickCube in CPU MuJoCo. Robot model: MuJoCo Menagerie",
        "robotstudio_so101 (Apache-2.0). Code: integrations/rerun_web/ of intelligentmachinevision.",
    ]
    return "\n".join(lines)


def blueprint(cameras: list[str]):
    """The layout: 3D scene and episode card on the left; cameras and plots on the right; the episode plays."""
    import rerun.blueprint as rrb
    cams = [rrb.Spatial2DView(origin=f"/world/cameras/{c}", name=f"{c.replace('_', ' ')} camera") for c in cameras]
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial3DView(
                    name="SO-101 in MuJoCo", origin="/world",
                    eye_controls=rrb.EyeControls3D(position=[0.60, -0.50, 0.38], look_target=[0.17, 0.0, 0.08],
                                                   eye_up=[0.0, 0.0, 1.0]),
                ),
                rrb.Tabs(rrb.TextDocumentView(origin="/episode", name="Episode"),
                         rrb.TextLogView(origin="/events", name="Outcome")),
                row_shares=[3, 1],
            ),
            rrb.Vertical(
                rrb.Horizontal(*cams),
                rrb.TimeSeriesView(origin="/plots/distance", name="Cube to goal (m)"),
                rrb.TimeSeriesView(origin="/plots/joints", name="Joint positions (rad)"),
                rrb.TimeSeriesView(origin="/plots/actions", name="Policy actions (raw output)"),
                row_shares=[2, 1, 1, 1],
            ),
            column_shares=[3, 2],
        ),
        rrb.TimePanel(state="collapsed", timeline=TIMELINE, play_state="playing", loop_mode="all"),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
    )


# ---------------------------------------------------------------------------------------------------
# Writing

def load(path: pathlib.Path) -> tuple[dict, dict[str, np.ndarray]]:
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    return meta, {k: z[k] for k in z.files if k != "meta"}


def write(npz: pathlib.Path, rrd: pathlib.Path, jpeg_quality: int = 80, reduction: float = 0.8) -> dict:
    import rerun as rr

    meta, a = load(npz)
    geo, o = meta["geometry"], meta["outcome"]
    n_states = len(a["body_pos"])
    dt = float(meta["control_dt"])
    states = np.arange(n_states)
    times = [rr.TimeColumn(STEP, sequence=states), rr.TimeColumn(TIMELINE, duration=states * dt)]
    act_times = [rr.TimeColumn(STEP, sequence=states[:-1]), rr.TimeColumn(TIMELINE, duration=states[:-1] * dt)]
    cameras = [c["name"] for c in geo["cameras"]]

    rec = rr.RecordingStream(APP_ID, recording_id=npz.stem)
    rrd.parent.mkdir(parents=True, exist_ok=True)
    rec.save(rrd, default_blueprint=blueprint(cameras))
    rec.send_recording_name(npz.stem)
    rec.send_property("episode", rr.AnyValues(
        policy=meta["policy"], goal=o["goal"], seed=int(o["seed"]), success=bool(o["success"]),
        nearest=o["nearest"], instruction=meta.get("instruction") or ""))

    # Static scene: axes, floor, goals, the episode card.
    rec.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rec.log("world/floor", rr.Boxes3D(centers=[[0.15, 0.0, -0.002]], half_sizes=[[0.35, 0.3, 0.002]],
                                      colors=[(70, 70, 75)], fill_mode="solid"), static=True)
    for goal, pos in meta["goals"].items():
        on = goal == o["goal"]
        label = f"{goal} goal" + (" (commanded)" if on else "")
        rec.log(f"world/goals/{goal}", rr.Ellipsoids3D(centers=[pos], radii=[meta["success_radius"]],
                                                        colors=[GOAL_COLORS[on]], fill_mode="majorwireframe",
                                                        labels=[label], show_labels=True), static=True)
    rec.log("episode", rr.TextDocument(episode_card(meta), media_type=rr.MediaType.MARKDOWN), static=True)

    # Bodies: one Transform3D for each state, from MjData.xpos and MjData.xquat.
    for i, body in enumerate(geo["bodies"]):
        rec.send_columns(body_path(body), indexes=times,
                         columns=rr.Transform3D.columns(translation=a["body_pos"][:, i],
                                                        quaternion=wxyz_to_xyzw(a["body_quat_wxyz"][:, i])))
    # Geoms: static mesh in the body frame (geom_pos, geom_quat of the compiled model).
    n_tri, meshes = 0, {}
    for g in geo["geoms"]:
        path = f"{body_path(g['body'])}/{g['name'].split('/')[-1]}"
        rec.log(path, rr.Transform3D(translation=g["pos"], quaternion=wxyz_to_xyzw(np.array(g["quat_wxyz"]))),
                static=True)
        if g["kind"] == "mesh":
            if g["mesh"] not in meshes:                  # one decimation for each mesh, also if geoms share it
                v, f = simplify(a[f"mesh_vert_{g['index']}"], a[f"mesh_face_{g['index']}"], reduction)
                meshes[g["mesh"]] = (v, f, vertex_normals(v, f))
            v, f, normals = meshes[g["mesh"]]
        elif g["kind"] == "box":
            v, f, normals = box_mesh(np.array(g["size"]))
        elif g["kind"] == "cylinder":
            v, f, normals = cylinder_mesh(g["size"][0], g["size"][1])
        else:
            continue
        n_tri += len(f)
        rgba = (np.array(g["rgba"]) * 255).round().astype(np.uint8)
        rec.log(path, rr.Mesh3D(vertex_positions=v, triangle_indices=f, vertex_normals=normals,
                                albedo_factor=rgba), static=True)

    # Cube path so far (every second state), for a trace of where the cube went.
    cube = a["cube"]
    for k in range(0, n_states, 2):
        rec.set_time(STEP, sequence=int(k))
        rec.set_time(TIMELINE, duration=float(k * dt))
        rec.log("world/cube_path", rr.LineStrips3D([cube[:k + 1]], radii=[0.0015], colors=[(40, 200, 80)]))

    # Cameras: pose for each state, pinhole (static), JPEG image for each state.
    image_bytes = 0
    for c, cam in enumerate(geo["cameras"]):
        name, size = cam["name"], int(meta["image_size"])
        path = f"world/cameras/{name}"
        rec.log(path, rr.Pinhole(focal_length=focal_length(cam["fovy_deg"], size), width=size, height=size,
                                 camera_xyz=rr.ViewCoordinates.RUB, image_plane_distance=0.05), static=True)
        rec.send_columns(path, indexes=times,
                         columns=rr.Transform3D.columns(translation=a["cam_pos"][:, c],
                                                        mat3x3=a["cam_mat"][:, c].reshape(-1, 9)))
        blobs = [jpeg(img, jpeg_quality) for img in a[f"image_{name}"]]
        image_bytes += sum(len(b) for b in blobs)
        rec.send_columns(path, indexes=times,
                         columns=rr.EncodedImage.columns(blob=blobs, media_type=["image/jpeg"] * len(blobs)))

    # Plots.
    for j, joint in enumerate(meta["joint_names"]):
        style = rr.SeriesLines(names=[joint], colors=[JOINT_COLORS[j % 6]])
        rec.log(f"plots/joints/{joint}", style, static=True)
        rec.log(f"plots/actions/{joint}", style, static=True)
        rec.send_columns(f"plots/joints/{joint}", indexes=times,
                         columns=rr.Scalars.columns(scalars=a["qpos"][:, j].astype(np.float64)))
        rec.send_columns(f"plots/actions/{joint}", indexes=act_times,
                         columns=rr.Scalars.columns(scalars=a["actions"][:, j].astype(np.float64)))
    for goal, pos in meta["goals"].items():
        d = np.linalg.norm(cube - np.asarray(pos)[None], axis=1)
        rec.log(f"plots/distance/{goal}", rr.SeriesLines(names=[f"to {goal} goal"], colors=[GOAL_DIST_COLORS[goal]]),
                static=True)
        rec.send_columns(f"plots/distance/{goal}", indexes=times, columns=rr.Scalars.columns(scalars=d))
    rec.log("plots/distance/success_radius", rr.SeriesLines(names=["success radius"], colors=[(120, 120, 120)]),
            static=True)
    rec.send_columns("plots/distance/success_radius", indexes=times,
                     columns=rr.Scalars.columns(scalars=np.full(n_states, meta["success_radius"])))

    # Outcome as an event at the last state.
    rec.set_time(STEP, sequence=int(n_states - 1))
    rec.set_time(TIMELINE, duration=float((n_states - 1) * dt))
    verdict = "SUCCESS" if o["success"] else "FAILURE"
    rec.log("events", rr.TextLog(f"{verdict}: cube {o['dist'][o['goal']]:.3f} m from the {o['goal']} goal; "
                                 f"nearest goal: {o['nearest']}", level="INFO" if o["success"] else "WARN"))
    rec.flush()
    rec.disconnect()
    return {"rrd": rrd.name, "bytes": rrd.stat().st_size, "states": n_states, "triangles": n_tri,
            "jpeg_bytes": image_bytes, "policy": meta["policy"], "policy_label": meta["policy_label"],
            "goal": o["goal"], "seed": o["seed"], "success": o["success"], "nearest": o["nearest"],
            "dist_to_goal": o["dist"][o["goal"]], "instruction": meta.get("instruction"), "reduction": reduction,
            "instruction_set": meta.get("instruction_set")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("episodes", nargs="+", type=pathlib.Path, help="episode .npz files of rollout.py")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--jpeg-quality", type=int, default=80)
    parser.add_argument("--reduction", type=float, default=0.8, help="fraction of mesh triangles to drop (0: keep all)")
    args = parser.parse_args()
    import rerun as rr
    rows = []
    for npz in args.episodes:
        t = time.time()
        row = write(npz, args.out / f"{npz.stem}.rrd", args.jpeg_quality, args.reduction)
        row["write_seconds"] = round(time.time() - t, 2)
        rows.append(row)
        print(f"[write_rrd] {row['rrd']}: {row['bytes'] / 1e6:.2f} MB, {row['states']} states, "
              f"{row['triangles']} triangles, success {row['success']}, {row['write_seconds']} s", flush=True)
    manifest = args.out / "episodes.json"
    old = json.loads(manifest.read_text())["episodes"] if manifest.is_file() else []
    keep = {r["rrd"]: r for r in old}
    keep.update({r["rrd"]: r for r in rows})
    manifest.write_text(json.dumps({"rerun_sdk": rr.__version__, "episodes": sorted(keep.values(),
                                    key=lambda r: r["rrd"])}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
