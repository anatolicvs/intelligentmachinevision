"""What OpenReal2Sim does with the motion in a video, as small NumPy functions.

Ideas: PointsCoder/OpenReal2Sim (MIT, commit d96616c). The code is our own. Each function names the upstream file.
Poses are 4 x 4 matrices. A "relative trajectory" D[t] moves a world point of frame 0 to its place in frame t.
"""
from __future__ import annotations

import numpy as np

from ..core.geometry import rotation_angle_deg


# -- camera of the mesh generator against our camera (scenario_construction.py:178-283) ------------
def layout_scale(depth_ours: float, depth_theirs: float, focal_ours: float, focal_theirs: float) -> float:
    """Size factor for a mesh whose generator assumed another depth and another focal length."""
    return (depth_ours / depth_theirs) * (focal_theirs / focal_ours)


def place_from_layout(V_theirs: np.ndarray, K_theirs: np.ndarray, K_ours: np.ndarray, depth_factor: float) -> np.ndarray:
    """Vertices in our camera: same pixel for the centre, our depth, the size that fills the same mask."""
    c = V_theirs.mean(axis=0)
    pixel = K_theirs @ (c / c[2])
    target = depth_factor * c[2] * np.linalg.solve(K_ours, pixel)
    s = layout_scale(depth_factor, 1.0, K_ours[0, 0], K_theirs[0, 0])
    return target + s * (V_theirs - c)


# -- three trajectories from one video (scenario_fdpose_optimization.py) ---------------------------
def masked_centre(depth: np.ndarray, mask: np.ndarray, K: np.ndarray) -> np.ndarray | None:
    """Mean 3D point of the masked depth pixels, camera frame. None when no pixel is valid."""
    v, u = np.nonzero(mask & (depth > 0))
    if len(u) == 0:
        return None
    z = depth[v, u]
    return np.array([np.mean((u - K[0, 2]) / K[0, 0] * z), np.mean((v - K[1, 2]) / K[1, 1] * z), z.mean()])


def fill_gaps(seq: list) -> np.ndarray:
    """Replace None by the last valid value, then the leading ones by the first valid value."""
    out, last = list(seq), None
    for order in (range(len(out)), reversed(range(len(out)))):
        last = None
        for i in order:
            last = out[i] if out[i] is not None else last
            out[i] = last
    if last is None:
        raise ValueError("no valid value in the sequence")
    return np.stack(out)


def simple_trajectory(centres: np.ndarray) -> np.ndarray:
    """Translation only, from the world centres of mask and depth."""
    D = np.repeat(np.eye(4)[None], len(centres), 0)
    D[:, :3, 3] = centres - centres[0]
    return D


def hybrid_trajectory(tracked: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Rotation from the pose tracker, translation from mask and depth: the centre p0 lands on centre t."""
    D = tracked.copy()
    D[:, :3, 3] = centres - np.einsum("nij,j->ni", tracked[:, :3, :3], centres[0])
    D[0] = np.eye(4)
    return D


def compensate_camera(D: np.ndarray, T_world_from_cam0: np.ndarray, cam_to_ref: np.ndarray) -> np.ndarray:
    """Remove the motion of the camera from trajectories that were computed as if it stood still.

    cam_to_ref: camera poses (n, 4, 4) in the frame of the video tool (demo_motion_process.py:14-17).
    """
    W = T_world_from_cam0
    step = np.linalg.inv(cam_to_ref[0]) @ cam_to_ref
    return W @ step @ np.linalg.inv(W) @ D


def choose_trajectory(total_turn_rad: float, others_turn_rad: float, others_shift_m: float) -> str:
    """Trust the tracker only as far as the objects that nobody touched stand still in its output.

    The rule of demo_motion_process.py:218-233 with the total turn in radians (see README section 6).
    """
    if total_turn_rad > np.pi or others_turn_rad > np.radians(20):
        return "simple"
    return "hybrid" if others_shift_m > 0.05 else "tracked"


def keyframes(D: np.ndarray, shift_m: float = 0.03, turn_deg: float = 20.0) -> list[int]:
    """Frames that differ from the last kept frame by a shift or a turn. First and last frame stay."""
    keep = [0]
    for i in range(1, len(D) - 1):
        a = D[keep[-1]]
        if np.linalg.norm(D[i][:3, 3] - a[:3, 3]) >= shift_m or \
                rotation_angle_deg(D[i][:3, :3] @ a[:3, :3].T) >= turn_deg:
            keep.append(i)
    return keep + [len(D) - 1] if len(D) > 1 else keep


# -- where the hand touched (grasp_point_extraction.py) --------------------------------------------
def contact_pixel(tips: np.ndarray, mask: np.ndarray, erode: int = 5) -> np.ndarray | None:
    """Mean of the fingertips inside the rendered object mask, else the nearest pixel well inside the mask."""
    from scipy import ndimage
    h, w = mask.shape
    q = np.round(tips).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    inside = [t for t, p, k in zip(tips, q, ok) if k and mask[p[1], p[0]]]
    if inside:
        return np.mean(inside, axis=0)
    core = ndimage.binary_erosion(mask, np.ones((erode, erode)))
    ys, xs = np.nonzero(core if core.any() else mask)
    if len(xs) == 0:
        return None
    k = np.argmin(np.hypot(xs - tips[:, 0].mean(), ys - tips[:, 1].mean()))
    return np.array([xs[k], ys[k]], float)


# -- from the motion of the object to the motion of the hand (sim_heuristic_manip.py:181-240) ------
def hand_goals(object_goals: np.ndarray, T_object: np.ndarray, T_hand: np.ndarray) -> np.ndarray:
    """Hand poses that carry the object along its goals while the grasp stays rigid."""
    return object_goals @ (np.linalg.inv(T_object) @ T_hand)


def retarget(D: np.ndarray, start: np.ndarray, end: np.ndarray, x0: np.ndarray) -> np.ndarray:
    """A new start and a new end for a demonstrated path of the point x0; the shape between them stays.

    start and end are world motions of the first and the last pose. The correction moves from one to the other
    with the share of the path length, so no axis is divided by its own displacement (README section 6).
    """
    from scipy.spatial.transform import Rotation, Slerp
    P = D @ np.r_[x0, 1.0]
    P = P[:, :3]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = s / s[-1] if s[-1] > 0 else np.linspace(0, 1, len(D))
    a = (start @ np.r_[P[0], 1.0])[:3] - P[0]
    b = (end @ np.r_[P[-1], 1.0])[:3] - P[-1]
    Q = P + (1 - s)[:, None] * a + s[:, None] * b
    R = Slerp([0, 1], Rotation.from_matrix([start[:3, :3], end[:3, :3]]))(s).as_matrix() @ D[:, :3, :3]
    out = np.repeat(np.eye(4)[None], len(D), 0)
    out[:, :3, :3] = R
    out[:, :3, 3] = Q - np.einsum("nij,j->ni", R, x0)
    return out


def lift_check(hand0, hand1, obj0, obj1, lift_m: float = 0.12, xy_tol: float = 0.02,
               turn_tol_deg: float = 10.0) -> dict:
    """Did the object go up with the hand? Four tests on poses before and after the lift.

    After sim_heuristic_manip.py:399-450; here "up" has a sign, and one angle replaces roll, pitch and yaw.
    """
    dh, do = hand1[:3, 3] - hand0[:3, 3], obj1[:3, 3] - obj0[:3, 3]
    tests = {"rose": bool(min(dh[2], do[2]) >= 0.3 * lift_m), "together": bool(abs(dh[2] - do[2]) <= 0.06),
             "no_slip": bool(np.linalg.norm(dh[:2] - do[:2]) <= xy_tol),
             "no_turn": bool(rotation_angle_deg(obj1[:3, :3] @ obj0[:3, :3].T) <= turn_tol_deg)}
    return {**tests, "ok": all(tests.values())}


# -- where the robot stands (simulation/mujoco/utils/robot_placement.py) ---------------------------
def base_ring(obj: np.ndarray, cam: np.ndarray, radii=(0.3, 0.65), n_r: int = 10, n_a: int = 36,
              min_view_deg: float = 45.0, half_width: float = 0.08) -> np.ndarray:
    """Base positions (xy) around the object, on the camera side but out of its view of the object.

    A base stays when the angle camera-object-base lies between min_view_deg and 90 degrees, and when the line
    from the camera to the object passes the base at more than half_width (seen from above).
    """
    r, a = np.meshgrid(np.linspace(*radii, n_r), np.linspace(0, 2 * np.pi, n_a, endpoint=False), indexing="ij")
    B = obj[:2] + np.stack([r * np.cos(a), r * np.sin(a)], -1).reshape(-1, 2)
    c, b = cam[:2] - obj[:2], B - obj[:2]
    angle = np.degrees(np.arccos(np.clip(b @ c / (np.linalg.norm(b, axis=1) * np.linalg.norm(c)), -1, 1)))
    t = np.clip(b @ c / (c @ c), 0, 1)
    off = np.linalg.norm(b - t[:, None] * c, axis=1)
    return B[(angle >= min_view_deg) & (angle <= 90.0) & (off > half_width)]


# -- simulated robot on the real photo (sim_base.py:1522-1526) -------------------------------------
def compose(photo: np.ndarray, render: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Foreground pixels from the simulator, all other pixels from the photo of the empty scene."""
    return np.where(mask[..., None], render, photo)
