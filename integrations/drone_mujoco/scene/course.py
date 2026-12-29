"""The gate course of the drone lesson: the Skydio X2 of MuJoCo Menagerie, three gates and two cameras.

Public API (other lessons import it; only add to it, never break it):

    build_course(track="fixed", rotated=False, seed=None) -> mujoco.MjModel
    GATE_SPEC       dict with the gate and track numbers
    FRONT_CAMERA    "front": a forward camera on the X2 body, fovy 90 degrees
    CHASE_CAMERA    "chase": a camera behind the drone that follows its centre of mass

Facts and sources (Menagerie commit 526cc49, file third_party/mujoco_menagerie/skydio_x2/x2.xml):

* The X2 nose points along body -x. The visual mesh carries quat="0 0 1 1" (x2.xml:37). A render from
  the -x side shows the lens face of the gimbal; a render from +x shows the battery and the two
  antennas (rear). The Menagerie "track" camera (x2.xml:35) sits at x=-1 and looks toward +x, so it
  looks at the nose. The upstream course of AutonomousDroneMujoco (commit 8b1e8eb) also flies along -x:
  its yaw target is atan2(dy, dx) + 180 degrees (drone_control.py:163) and its front camera looks
  along -x (its x2.xml:38). The mesh nose (vertices with |y| < 0.04 m) ends at x = -0.155 m.
* Four motors thrust1..4, ctrlrange 0 to 13 N (x2.xml:9, 55-58), timestep 0.01 s (x2.xml:4),
  total mass 1.325 kg, so the hover thrust is 3.2496 N for each rotor (x2.xml:68).
* The gate geometry and the fixed track come from AutonomousDroneMujoco scene.xml:23-42 and
  drone_control.py:19-50 (read only; this file holds no upstream code). Gates are mocap bodies here,
  so an environment can move them for each episode without a new model (set_gate_layout).

Frames used in this lesson: world W (z up), MuJoCo body B of the X2 (nose = -x_B), and the flight
frame F = forward-left-up (x_F = nose). R_BF is a rotation of 180 degrees about z: x_F = -x_B, y_F = -y_B.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import mujoco
import numpy as np

FRONT_CAMERA = "front"
CHASE_CAMERA = "chase"
GATE_NAMES = ("red_gate", "green_gate", "blue_gate")
GATE_RGBA = {
    "red_gate": (1.0, 0.0, 0.0, 1.0),
    "green_gate": (0.0, 1.0, 0.0, 1.0),
    "blue_gate": (0.0, 0.0, 1.0, 1.0),
}

# Body frame of the X2: the nose (gimbal camera) points along -x of the MuJoCo body.
X2_NOSE_AXIS_BODY = np.array([-1.0, 0.0, 0.0])
# Rotation from the flight frame F (forward-left-up) to the MuJoCo body frame B: 180 degrees about z.
R_BODY_FROM_FLIGHT = np.diag([-1.0, -1.0, 1.0])

GATE_SPEC: dict = {
    # Frame geometry (box half sizes in m), AutonomousDroneMujoco scene.xml:23-28.
    "post_y": 0.6,  # posts at y = +-0.6 in the gate frame
    "bar_z": 0.65,  # bars at z = +-0.65 in the gate frame
    "half_thickness": 0.05,  # box half size across the frame
    "post_half_height": 0.6,
    "bar_half_width": 0.65,
    # Free opening: 2 * (0.6 - 0.05) = 1.1 m wide (gate y), 2 * (0.65 - 0.05) = 1.2 m high.
    "opening_width": 1.1,
    "opening_height": 1.2,
    "depth": 0.1,  # 2 * half_thickness along the gate normal
    # Fixed track (drone_control.py:23-46): gate centre in the world, yaw used only when rotated.
    "fixed_track": {
        "red_gate": {"pos": (-2.0, 0.0, 1.0), "yaw_deg": -15.0},
        "green_gate": {"pos": (-4.0, -0.6, 1.3), "yaw_deg": -30.0},
        "blue_gate": {"pos": (-6.0, 0.6, 0.7), "yaw_deg": 45.0},
    },
    # Random track (drone_control.py:21-46): x fixed, y and z uniform, yaw uniform when rotated.
    "gate_x": (-2.0, -4.0, -6.0),
    "random_y": (-0.6, 0.6),
    "random_z": (0.7, 1.3),
    "random_yaw_deg": (-45.0, 45.0),
    # Start and finish (drone_control.py:61-66, 115-116).
    "start_pos": (0.0, 0.0, 1.0),
    "finish_pos": (-8.0, 0.0, 1.0),
    "finish_radius": 0.2,  # drone_control.py:134
    # Vehicle facts (Menagerie x2.xml).
    "ctrl_range": (0.0, 13.0),
    "timestep": 0.01,
    "n_rotors": 4,
}

# Front camera: just ahead of the gimbal face (mesh nose at x = -0.155 m), looking along body -x.
# Camera axes in the body frame: x_cam = +y_B (image right), y_cam = +z_B (image up), view = -z_cam = -x_B.
FRONT_CAMERA_POS = (-0.165, 0.0, 0.06)
FRONT_CAMERA_XYAXES = (0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
FRONT_CAMERA_FOVY = 90.0
# Chase camera: 1.2 m behind the drone (+x side), 0.45 m above, looking along world -x and slightly down.
CHASE_CAMERA_POS = (1.2, 0.0, 0.45)
CHASE_CAMERA_XYAXES = (0.0, 1.0, 0.0, -0.3, 0.0, 1.0)


def menagerie_dir() -> Path:
    """Folder of the Menagerie X2 model. Override with the variable IMV_MENAGERIE (the Menagerie root)."""
    root = os.environ.get("IMV_MENAGERIE")
    if root:
        return Path(root) / "skydio_x2"
    return (
        Path(__file__).resolve().parents[3]
        / "third_party"
        / "mujoco_menagerie"
        / "skydio_x2"
    )


def xyaxes_to_quat(xyaxes) -> np.ndarray:
    """Quaternion (w, x, y, z) of a frame given by its x and y axes, as MJCF xyaxes does."""
    x = np.asarray(xyaxes[:3], dtype=float)
    y = np.asarray(xyaxes[3:], dtype=float)
    x = x / np.linalg.norm(x)
    y = y - x * float(x @ y)
    y = y / np.linalg.norm(y)
    z = np.cross(x, y)
    mat = np.stack([x, y, z], axis=1)  # columns = frame axes in the parent frame
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat.reshape(-1))
    return quat


def yaw_quat(yaw_deg: float) -> np.ndarray:
    half = math.radians(yaw_deg) / 2.0
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)])


def gate_layout(
    track: str = "fixed", rotated: bool = False, seed: int | None = None
) -> list[dict]:
    """Gate centres and yaws of one track, in course order. Same rules as the upstream course."""
    if track not in ("fixed", "random"):
        raise ValueError(f"track must be 'fixed' or 'random', not {track!r}")
    rng = np.random.default_rng(seed)
    layout = []
    for i, name in enumerate(GATE_NAMES):
        if track == "fixed":
            pos = tuple(float(v) for v in GATE_SPEC["fixed_track"][name]["pos"])
            yaw = float(GATE_SPEC["fixed_track"][name]["yaw_deg"]) if rotated else 0.0
        else:
            y = float(rng.uniform(*GATE_SPEC["random_y"]))
            z = float(rng.uniform(*GATE_SPEC["random_z"]))
            yaw = float(rng.uniform(*GATE_SPEC["random_yaw_deg"])) if rotated else 0.0
            pos = (float(GATE_SPEC["gate_x"][i]), y, z)
        layout.append({"name": name, "pos": pos, "yaw_deg": yaw})
    return layout


def _find_body(spec, name: str):
    finder = (
        getattr(spec, "body", None) or spec.find_body
    )  # MjSpec.body since 3.3; find_body before
    return finder(name)


def _add_gate(spec, gate: dict) -> None:
    g = GATE_SPEC
    body = spec.worldbody.add_body()
    body.name = gate["name"]
    body.mocap = True
    body.pos = list(gate["pos"])
    body.quat = list(yaw_quat(gate["yaw_deg"]))
    t = g["half_thickness"]
    parts = {
        "post_left": ((0.0, g["post_y"], 0.0), (t, t, g["post_half_height"])),
        "post_right": ((0.0, -g["post_y"], 0.0), (t, t, g["post_half_height"])),
        "bar_top": ((0.0, 0.0, g["bar_z"]), (t, g["bar_half_width"], t)),
        "bar_bottom": ((0.0, 0.0, -g["bar_z"]), (t, g["bar_half_width"], t)),
    }
    for part, (pos, size) in parts.items():
        geom = body.add_geom()
        geom.name = f"{gate['name']}_{part}"
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.pos = list(pos)
        geom.size = list(size)
        geom.rgba = list(GATE_RGBA[gate["name"]])
    site = body.add_site()
    site.name = f"{gate['name']}_center"
    site.size = [0.02, 0.02, 0.02]


def _add_camera(body, name, pos, xyaxes, fovy=None, mode=None):
    cam = body.add_camera()
    cam.name = name
    cam.pos = list(pos)
    cam.quat = list(xyaxes_to_quat(xyaxes))
    if fovy is not None:
        cam.fovy = fovy
    if mode is not None:
        cam.mode = mode
    return cam


def build_course_spec(
    track: str = "fixed",
    rotated: bool = False,
    seed: int | None = None,
    *,
    layout: list[dict] | None = None,
    timestep: float | None = None,
):
    """The course as an MjSpec (before compile). Same arguments as build_course."""
    scene = menagerie_dir() / "scene.xml"
    if not scene.is_file():
        raise FileNotFoundError(
            f"Menagerie X2 scene not found: {scene} (set IMV_MENAGERIE to the Menagerie root)"
        )
    spec = mujoco.MjSpec.from_file(str(scene))
    spec.modelname = "x2_gate_course"
    if timestep is not None:
        spec.option.timestep = float(timestep)
    x2 = _find_body(spec, "x2")
    x2.pos = list(GATE_SPEC["start_pos"])
    _add_camera(
        x2, FRONT_CAMERA, FRONT_CAMERA_POS, FRONT_CAMERA_XYAXES, fovy=FRONT_CAMERA_FOVY
    )
    _add_camera(
        x2,
        CHASE_CAMERA,
        CHASE_CAMERA_POS,
        CHASE_CAMERA_XYAXES,
        fovy=60.0,
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM,
    )
    for gate in layout if layout is not None else gate_layout(track, rotated, seed):
        _add_gate(spec, gate)
    finish = spec.worldbody.add_site()
    finish.name = "finish"
    finish.pos = list(GATE_SPEC["finish_pos"])
    finish.size = [GATE_SPEC["finish_radius"]] * 3
    return spec


def build_course(
    track: str = "fixed",
    rotated: bool = False,
    seed: int | None = None,
    *,
    layout: list[dict] | None = None,
    timestep: float | None = None,
) -> mujoco.MjModel:
    """Compile the course: Menagerie X2 at the start pose, three gates, cameras "front" and "chase".

    track: "fixed" (the upstream track) or "random" (y, z uniform; yaw uniform when rotated).
    rotated: give the gates their yaw. seed: random generator seed for the random track.
    layout: explicit gates (a list as gate_layout returns); it overrides track, rotated and seed.
    timestep: physics step in s (default: the Menagerie 0.01 s).
    """
    return build_course_spec(
        track, rotated, seed, layout=layout, timestep=timestep
    ).compile()


def gate_ids(model: mujoco.MjModel) -> dict:
    """Body id, mocap id and geom ids of each gate."""
    out = {}
    for name in GATE_NAMES:
        bid = model.body(name).id
        geoms = [i for i in range(model.ngeom) if model.geom_bodyid[i] == bid]
        out[name] = {"body": bid, "mocap": int(model.body_mocapid[bid]), "geoms": geoms}
    return out


def set_gate_layout(
    model: mujoco.MjModel, data: mujoco.MjData, layout: list[dict]
) -> None:
    """Move the gates of one MjData to a new layout (no recompile). Call mj_forward after it."""
    ids = gate_ids(model)
    for gate in layout:
        mid = ids[gate["name"]]["mocap"]
        data.mocap_pos[mid] = gate["pos"]
        data.mocap_quat[mid] = yaw_quat(gate["yaw_deg"])


def gate_poses(
    model: mujoco.MjModel, data: mujoco.MjData | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Gate centres (n, 3) and gate rotation matrices (n, 3, 3), from data if given, else from the model."""
    ids = gate_ids(model)
    pos, mats = [], []
    for name in GATE_NAMES:
        if data is not None:
            mid = ids[name]["mocap"]
            p, q = np.array(data.mocap_pos[mid]), np.array(data.mocap_quat[mid])
        else:
            bid = ids[name]["body"]
            p, q = np.array(model.body_pos[bid]), np.array(model.body_quat[bid])
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, q)
        pos.append(p)
        mats.append(mat.reshape(3, 3))
    return np.array(pos), np.array(mats)


def x2_collision_geoms(model: mujoco.MjModel) -> list[int]:
    """Geom ids of the X2 that can collide (contype or conaffinity not zero)."""
    bid = model.body("x2").id
    return [
        i
        for i in range(model.ngeom)
        if model.geom_bodyid[i] == bid
        and (model.geom_contype[i] or model.geom_conaffinity[i])
    ]


def obstacle_geoms(model: mujoco.MjModel) -> list[int]:
    """Geom ids of the floor and of all gate frames."""
    ids = [model.geom("floor").id]
    for v in gate_ids(model).values():
        ids += v["geoms"]
    return ids


def gate_opening_corners(
    model: mujoco.MjModel, data: mujoco.MjData | None = None
) -> np.ndarray:
    """World coordinates (n_gates, 4, 3) of the four inner corners of each gate opening."""
    half_w = GATE_SPEC["opening_width"] / 2.0
    half_h = GATE_SPEC["opening_height"] / 2.0
    local = np.array(
        [
            [0.0, half_w, half_h],
            [0.0, -half_w, half_h],
            [0.0, -half_w, -half_h],
            [0.0, half_w, -half_h],
        ]
    )
    pos, mats = gate_poses(model, data)
    return np.einsum("gij,cj->gci", mats, local) + pos[:, None, :]


def project_points(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera: str,
    points: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pinhole projection of world points into a MuJoCo camera image (row 0 at the top).

    MuJoCo cameras look along -z of the camera frame, with +y up and +x right. The focal length in
    pixels is f = (height / 2) / tan(fovy / 2) (square pixels). Returns pixel (u, v) and the depth
    along the view axis; a depth <= 0 means the point is behind the camera. Call mj_forward first.
    """
    cam = model.camera(camera)
    pos = data.cam_xpos[cam.id]
    mat = data.cam_xmat[cam.id].reshape(3, 3)  # columns: camera axes in the world
    p_cam = (np.asarray(points, dtype=float) - pos) @ mat
    depth = -p_cam[..., 2]
    f = (height / 2.0) / math.tan(math.radians(float(model.cam_fovy[cam.id])) / 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = width / 2.0 + f * p_cam[..., 0] / depth
        v = height / 2.0 - f * p_cam[..., 1] / depth
    return np.stack([u, v], axis=-1), depth
