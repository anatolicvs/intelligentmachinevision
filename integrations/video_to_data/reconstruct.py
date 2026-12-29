"""Stage 2: from pixels to 3D. Each frame gives the position of each keypoint and the pose of the box.

Upstream uses one neural network for each job (CHORD report, appendix C): MoGe for depth, Grounding DINO and
SAM2 for the object mask, SAM3D for the object mesh, FoundationPose for the object pose, a hand tracker for
the hand. Here each job has a small stand-in with the same input and output:

    find a keypoint in the image     color test             (upstream: detector, segmenter, hand tracker)
    depth of a pixel                 the depth image        (upstream: MoGe; here the simulator, plus noise)
    pixel + depth -> 3D point        backproject            (the same pinhole model as upstream)
    3D points -> pose of the object  kabsch                 (upstream: FoundationPose)
    size of a mesh without scale     kabsch(with_scale)     (upstream: run_estimate_scale of v2d_foundation_pose)
"""

from __future__ import annotations

import numpy as np

from . import scene
from .geometry import kabsch

MIN_PIXELS = 6  # a marker with fewer pixels counts as hidden
COLOR_TOLERANCE = 90.0  # largest distance in RGB space, 0 to 255 scale


def marker_pixels(rgb: np.ndarray, color) -> np.ndarray:
    """Boolean image: True where the pixel has the color of the marker."""
    target = 255.0 * np.asarray(color, dtype=float)
    return np.linalg.norm(rgb.astype(float) - target, axis=-1) < COLOR_TOLERANCE


def detect_marker(rgb: np.ndarray, depth: np.ndarray, color):
    """Center of one marker: (u, v, depth). u goes right, v goes down, in pixels. None if the marker is hidden."""
    rows, cols = np.nonzero(marker_pixels(rgb, color))
    if len(rows) < MIN_PIXELS:
        return None
    # The center of pixel (row, col) is at (col + 0.5, row + 0.5).
    return float(cols.mean() + 0.5), float(rows.mean() + 0.5), float(np.median(depth[rows, cols]))


def backproject(u, v, depth, k) -> np.ndarray:
    """The 3D point of a pixel in the camera frame (x right, y down, z forward). depth is z, not the ray length."""
    return np.array([(u - k[0, 2]) * depth / k[0, 0], (v - k[1, 2]) * depth / k[1, 1], depth])


def project(point_cam, k) -> np.ndarray:
    """The pixel (u, v) of a 3D point in the camera frame."""
    return np.array([k[0, 0] * point_cam[0] / point_cam[2] + k[0, 2], k[1, 1] * point_cam[1] / point_cam[2] + k[1, 2]])


def noisy_depth(depth: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    """Add Gaussian noise to a depth video. A depth network is never exact; the simulator is."""
    if sigma <= 0.0:
        return depth
    return depth + np.random.default_rng(seed).normal(0.0, sigma, depth.shape)


def reconstruct(video: dict, depth_sigma: float = 0.002, seed: int = 0, names=None) -> dict:
    """Run stage 2 on a video. Returns keypoints (F, N, 3) in the world, the box pose and what was visible."""
    names = list(names or scene.HAND_MARKERS + scene.BOX_MARKERS)
    depth = noisy_depth(video["depth"], depth_sigma, seed)
    frames = len(video["rgb"])
    keypoints = np.full((frames, len(names), 3), np.nan)
    pixels = np.full((frames, len(names), 2), np.nan)
    for f in range(frames):
        for i, name in enumerate(names):
            found = detect_marker(video["rgb"][f], depth[f], scene.MARKER_COLORS[name])
            if found is not None:
                pixels[f, i] = found[:2]
                keypoints[f, i] = video["cam_pos"] + video["cam_rot"] @ backproject(*found, video["K"])
    box_index = [names.index(n) for n in scene.BOX_MARKERS]
    local = np.array([scene.BOX_MARKER_LOCAL[n] + [0.0008, 0.0, 0.0] for n in scene.BOX_MARKERS])
    box_pos, box_rot = np.full((frames, 3), np.nan), np.full((frames, 3, 3), np.nan)
    for f in range(frames):
        seen = keypoints[f, box_index]
        if np.all(np.isfinite(seen)):
            box_rot[f], box_pos[f] = kabsch(local, seen)
    return {"names": names, "keypoints": keypoints, "pixels": pixels, "box_pos": box_pos, "box_rot": box_rot,
            "visible": np.isfinite(keypoints[..., 0])}


# The hand model: where a hidden fingertip is, given one that the camera sees. Upstream gets this from MANO, a
# statistical model of the human hand: the tracker fits the model to the pixels, so it also gives the hidden joints.
HAND_MODEL = {"middle": ("index", np.array([scene.FINGER_X["middle"] - scene.FINGER_X["index"], 0.0, 0.0]))}
# A marker sits on the front of its fingertip. The center of the fingertip is this far behind it.
MARKER_TO_TIP = np.array([-(scene.TIP_RADIUS + 0.0008), 0.0, 0.0])


def fill_hidden(result: dict) -> dict:
    """Give each hidden keypoint of the hand a position from the hand model. Returns a new result.

    The offsets hold for a hand that does not turn, as in this demonstration.
    """
    names, keypoints = result["names"], result["keypoints"].copy()
    filled = np.zeros(keypoints.shape[:2], dtype=bool)
    for name, (anchor, offset) in HAND_MODEL.items():
        i, j = names.index(name), names.index(anchor)
        hidden = ~np.isfinite(keypoints[:, i, 0]) & np.isfinite(keypoints[:, j, 0])
        keypoints[hidden, i] = keypoints[hidden, j] + offset
        filled[hidden, i] = True
    return {**result, "keypoints": keypoints, "filled": filled}


def fingertips(result: dict, fingers=("thumb", "index", "middle")) -> np.ndarray:
    """Centers of the fingertips, (F, 3 fingers, 3), from the marker positions."""
    index = [result["names"].index(f) for f in fingers]
    return result["keypoints"][:, index] + MARKER_TO_TIP


def smooth_tracks(values: np.ndarray, window: int = 5) -> np.ndarray:
    """Moving average over time (axis 0) with a centered window. The ends use a shorter window.

    Upstream refines all tracks together with a Gaussian-splat fit and smoothness penalties (appendix C).
    A moving average is the smallest tool with the same aim: remove noise that changes from frame to frame.
    """
    values = np.asarray(values, dtype=float)
    out = np.empty_like(values)
    half = window // 2
    for t in range(len(values)):
        out[t] = np.nanmean(values[max(0, t - half): t + half + 1], axis=0)
    return out


def smooth_rotations(rotations: np.ndarray, window: int = 5) -> np.ndarray:
    """Moving average of rotation matrices: average the matrices, then project back onto a rotation (SVD)."""
    mean = smooth_tracks(rotations, window)
    out = np.empty_like(mean)
    for t, m in enumerate(mean):
        u, _, vt = np.linalg.svd(m)
        out[t] = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    return out


def metric_scale(shape_points, measured_points) -> float:
    """The factor that gives a shape without scale its true size. Both arguments: the same points, (N, 3)."""
    return kabsch(shape_points, measured_points, with_scale=True)[2]


def align_along_ray(points_cam, pixels_depth) -> tuple[np.ndarray, float]:
    """Move a rigid set of points along its viewing ray until its depth agrees with the depth image.

    A hand tracker with one camera knows the shape of the hand well and its distance badly. Upstream shifts the
    hand along the ray until its rendered depth matches MoGe (appendix C, "Hand"). points_cam: (N, 3) guesses in
    the camera frame. pixels_depth: (N,) depth that the image shows at those points. Returns the moved points
    and the shift in meters.
    """
    points_cam = np.asarray(points_cam, dtype=float)
    ray = points_cam.mean(axis=0)
    ray = ray / np.linalg.norm(ray)
    shift = float(np.median(np.asarray(pixels_depth) - points_cam[:, 2]) / ray[2])
    return points_cam + shift * ray, shift


def resample_rotations(rotations: np.ndarray, times: np.ndarray, new_times: np.ndarray) -> np.ndarray:
    """Rotation matrices at new times: interpolate the matrices, then project each back onto a rotation."""
    flat = rotations.reshape(len(rotations), 9)
    mixed = np.stack([np.interp(new_times, times, flat[:, i]) for i in range(9)], axis=1).reshape(-1, 3, 3)
    out = np.empty_like(mixed)
    for t, m in enumerate(mixed):
        u, _, vt = np.linalg.svd(m)
        out[t] = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    return out
