"""Stage 0: make the demonstration. A scripted "human" hand picks the box up, carries it and puts it down.

Run from the repository root (the renderer needs EGL):

    MUJOCO_GL=egl pixi run --frozen -e pai python -m integrations.video_to_data.demo

It writes two files to data/:

    demo_video.npz   what a camera saw: color images, depth images, the camera matrix K and the camera pose
    demo_truth.npz   what the simulator knows: the true path of each keypoint, of the box, and each contact

The later stages read only demo_video.npz. They use demo_truth.npz to measure their errors. A real video has
no such file: that is why the lesson uses a synthetic one.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import scene

DATA = Path(__file__).resolve().parent / "data"
CONTROL_DT = 0.05  # 20 Hz, the trajectory rate of upstream (CHORD report, appendix F)
SUBSTEPS = 25  # 25 x 2 ms
VIDEO_EVERY = 2  # the camera runs at 10 Hz
DURATION = 5.6
SQUEEZE = 0.006  # the fingers aim 6 mm into the box: that makes the grip force
CONTACT_Q = scene.HAND_OPEN - scene.BOX_HALF[1] - scene.TIP_RADIUS  # finger joint value at first touch
APPROACH, LIFT, CARRY = 0.08, 0.10, 0.15
DEPTH_UNIT = 0.0005  # stored depth: 0.5 mm steps (16-bit PNG files of depth cameras work the same way)
FINGERS = ("thumb", "index", "middle")
KEYPOINTS = scene.HAND_MARKERS + scene.BOX_MARKERS


def smooth(u):
    """Smooth step from 0 to 1 with zero speed at both ends."""
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def hand_targets(t: float) -> np.ndarray:
    """Targets of the six position actuators at time t: palm x, y, z and the three fingers.

    The hand comes down, closes, lifts the box, carries it, puts it down, opens and goes up.
    """
    grip = CONTACT_Q + SQUEEZE
    close = smooth((t - 0.7) / 0.4) - smooth((t - 4.5) / 0.3)
    z = (APPROACH * (1.0 - smooth(t / 0.6)) + LIFT * (smooth((t - 1.3) / 1.0) - smooth((t - 3.5) / 0.8))
         + APPROACH * smooth((t - 4.9) / 0.6))
    y = CARRY * smooth((t - 2.2) / 1.2)
    return np.array([0.0, y, z, grip * close, grip * close, grip * close])


def box_contacts(model, data, hand_geoms: dict[int, int], box_geom: int, box_pos, box_rot, per_link: int = 1):
    """Contacts between the hand and the box, in the frame of the box.

    hand_geoms maps a geom id to the index of its link. Each link has `per_link` slots.
    Returns (points, normals, forces) with links x per_link rows. A row of zeros means: no contact in that slot.
    The normal points into the box. That is the convention of upstream (contact_utils.py:11-85).
    """
    import mujoco

    links = len(set(hand_geoms.values()))
    points, normals, forces = np.zeros((links * per_link, 3)), np.zeros((links * per_link, 3)), np.zeros(links * per_link)
    wrench = np.zeros(6)
    used = np.zeros(links, dtype=int)
    for i in range(data.ncon):
        con = data.contact[i]
        if box_geom not in (con.geom1, con.geom2):
            continue
        other = con.geom2 if con.geom1 == box_geom else con.geom1
        if other not in hand_geoms:
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        link = hand_geoms[other]
        if wrench[0] < 1e-4 or used[link] >= per_link:
            continue
        slot = link * per_link + used[link]
        used[link] += 1
        normal = con.frame[:3] if con.geom2 == box_geom else -con.frame[:3]  # frame[:3] points from geom1 to geom2
        points[slot] = box_rot.T @ (con.pos - box_pos)
        normals[slot] = box_rot.T @ normal
        forces[slot] = wrench[0]
    return points, normals, forces


def run_demo(render: bool = True) -> tuple[dict, dict | None]:
    """Simulate the demonstration. Returns (truth, video). video is None when render is False."""
    import mujoco

    model, data = scene.load(scene.demonstrator_xml())
    name2id = lambda kind, name: mujoco.mj_name2id(model, kind, name)  # noqa: E731
    box_body = name2id(mujoco.mjtObj.mjOBJ_BODY, "box")
    box_geom = name2id(mujoco.mjtObj.mjOBJ_GEOM, "box")
    tip_geoms = {name2id(mujoco.mjtObj.mjOBJ_GEOM, f"{f}_tip"): i for i, f in enumerate(FINGERS)}
    kp_sites = [name2id(mujoco.mjtObj.mjOBJ_SITE, f"kp_{k}") for k in KEYPOINTS]
    tip_sites = [name2id(mujoco.mjtObj.mjOBJ_SITE, f"tip_{f}") for f in FINGERS]
    model.actuator_gainprm[3, 0], model.actuator_biasprm[3, 1] = 1000.0, -1000.0  # the thumb works against two fingers
    data.qpos[model.jnt_qposadr[name2id(mujoco.mjtObj.mjOBJ_JOINT, "hz")]] = APPROACH  # the hand starts above the box
    data.ctrl[:] = hand_targets(0.0)
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, scene.IMAGE_HEIGHT, scene.IMAGE_WIDTH) if render else None
    steps = int(round(DURATION / CONTROL_DT))
    truth = {k: [] for k in ("t", "box_pos", "box_quat", "keypoints", "tips", "hand_q", "hand_target",
                             "contact_pos_o", "contact_normal_o", "contact_force")}
    rgb, depth, frame_index = [], [], []
    for k in range(steps + 1):
        t = k * CONTROL_DT
        if k > 0:
            data.ctrl[:] = hand_targets(t)
            for _ in range(SUBSTEPS):
                mujoco.mj_step(model, data)
        box_pos = data.xpos[box_body].copy()
        box_rot = data.xmat[box_body].reshape(3, 3).copy()
        points, normals, forces = box_contacts(model, data, tip_geoms, box_geom, box_pos, box_rot)
        for key, value in (
            ("t", t), ("box_pos", box_pos), ("box_quat", data.xquat[box_body].copy()),
            ("keypoints", data.site_xpos[kp_sites].copy()), ("tips", data.site_xpos[tip_sites].copy()),
            ("hand_q", data.qpos[7:13].copy()), ("hand_target", hand_targets(t)),
            ("contact_pos_o", points), ("contact_normal_o", normals), ("contact_force", forces),
        ):
            truth[key].append(value)
        if render and k % VIDEO_EVERY == 0:
            renderer.update_scene(data, camera="cam")
            renderer.disable_depth_rendering()
            rgb.append(renderer.render().copy())
            renderer.enable_depth_rendering()
            depth.append(renderer.render().copy())
            frame_index.append(k)
    truth = {k: np.array(v) for k, v in truth.items()}
    truth["keypoint_names"] = np.array(KEYPOINTS)
    truth["control_dt"] = np.array(CONTROL_DT)
    video = None
    if render:
        cam_pos, cam_rot = scene.camera_pose(model, data)
        video = {
            "rgb": np.array(rgb, dtype=np.uint8),
            "depth": np.round(np.array(depth) / DEPTH_UNIT).clip(0, 65535).astype(np.uint16),
            "depth_unit": np.array(DEPTH_UNIT),
            "frame_index": np.array(frame_index),
            "fps": np.array(1.0 / (CONTROL_DT * VIDEO_EVERY)),
            "K": scene.camera_intrinsics(),
            "cam_pos": cam_pos,
            "cam_rot": cam_rot,
        }
        renderer.close()
    return truth, video


def load_video(path: Path | None = None) -> dict:
    """Read demo_video.npz. Depth comes back in meters."""
    with np.load(path or DATA / "demo_video.npz") as f:
        video = {k: f[k] for k in f.files}
    video["depth"] = video["depth"].astype(np.float64) * float(video["depth_unit"])
    return video


def load_truth(path: Path | None = None) -> dict:
    with np.load(path or DATA / "demo_truth.npz") as f:
        return {k: f[k] for k in f.files}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DATA)
    args = parser.parse_args(argv)
    truth, video = run_demo(render=True)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "demo_truth.npz", **truth)
    np.savez_compressed(args.out / "demo_video.npz", **video)
    lift = truth["box_pos"][:, 2].max() - truth["box_pos"][0, 2]
    print(f"control steps: {len(truth['t'])}   video frames: {len(video['rgb'])} at {float(video['fps']):.0f} Hz")
    print(f"box: lifted {lift * 100:.1f} cm, carried {(truth['box_pos'][-1, 1] - truth['box_pos'][0, 1]) * 100:.1f} cm")
    print(f"frames with a contact: {int((truth['contact_force'].max(axis=1) > 0).sum())} of {len(truth['t'])}")
    for name in ("demo_truth.npz", "demo_video.npz"):
        print(f"saved {args.out / name} ({(args.out / name).stat().st_size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
