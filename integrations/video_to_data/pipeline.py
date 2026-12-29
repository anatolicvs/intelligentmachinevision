"""The whole chain in one function: video in, robot commands out. Each stage is one call of its module."""

from __future__ import annotations

import numpy as np

from . import demo, reconstruct, retarget, scene, segment, wrench

CONTACT_MARGIN = 0.003  # a fingertip counts as touching when its surface is nearer than 3 mm to the box
SMOOTH_WINDOW = 5  # video frames
WRIST_MARKER_TO_PALM = np.array([-(0.0304 + 0.0004), 0.0, 0.0])


def run(video: dict | None = None, depth_sigma: float = 0.002, seed: int = 0, smooth: bool = True,
        directions: np.ndarray | None = None) -> dict:
    """Run the stages 1 to 4 on a video. Returns the reference that the physics stage needs, and the pieces."""
    video = video or demo.load_video()
    directions = wrench.sample_directions() if directions is None else directions

    # Stage 2: pixels to 3D.
    recon = reconstruct.fill_hidden(reconstruct.reconstruct(video, depth_sigma, seed))
    tips = reconstruct.fingertips(recon)
    wrist = recon["keypoints"][:, recon["names"].index("wrist")] + WRIST_MARKER_TO_PALM
    box_pos, box_rot = recon["box_pos"], recon["box_rot"]
    if smooth:
        tips, wrist = reconstruct.smooth_tracks(tips, SMOOTH_WINDOW), reconstruct.smooth_tracks(wrist, SMOOTH_WINDOW)
        box_pos = reconstruct.smooth_tracks(box_pos, SMOOTH_WINDOW)
        box_rot = reconstruct.smooth_rotations(box_rot, SMOOTH_WINDOW)

    # From the rate of the camera to the rate of the robot commands.
    video_times = video["frame_index"] * demo.CONTROL_DT
    times = np.arange(int(video["frame_index"][-1]) + 1) * demo.CONTROL_DT
    tips, wrist = retarget.resample(tips, video_times, times), retarget.resample(wrist, video_times, times)
    box_pos = retarget.resample(box_pos, video_times, times)
    box_rot = reconstruct.resample_rotations(box_rot, video_times, times)

    # Stage 1: where does the hand work on the box? Stage 4: what do the contacts of the human do?
    tips_in_box = np.einsum("tji,tkj->tki", box_rot, tips - box_pos[:, None])
    gap = segment.tip_distances(tips_in_box, scene.BOX_HALF) - scene.TIP_RADIUS
    rate = 1.0 / demo.CONTROL_DT
    near = segment.detect_contact(gap, segment.THRESHOLD)
    clip_mask = segment.fill_gaps(near, int(round(segment.GAP_FRAMES / 30.0 * rate)))
    clips = segment.clips(clip_mask, int(round(segment.MIN_FRAMES / 30.0 * rate)))
    points, normals = segment.reference_contacts(tips_in_box, scene.BOX_HALF, scene.TIP_RADIUS + CONTACT_MARGIN)
    prints = np.stack([wrench.support(directions, points[t], normals[t], scene.BOX_RADIUS) for t in range(len(times))])

    # Stage 3: human hand to robot gripper.
    retargeted = retarget.retarget(tips, wrist)
    return {
        "times": times, "recon": recon, "tips": tips, "wrist": wrist, "box_pos": box_pos, "box_rot": box_rot,
        "tips_in_box": tips_in_box, "gap": gap, "near": near, "clip_mask": clip_mask, "clips": clips,
        "contact_points": points, "contact_normals": normals, "prints": prints, "directions": directions,
        "demo_contact": prints.max(axis=1) > wrench.ACTIVE, "retarget": retargeted, "q_ref": retargeted["q"],
    }
