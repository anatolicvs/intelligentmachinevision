"""Check the NumPy code of this lesson against the released code of video_to_data (FlashCHORD).

This file needs the upstream environment (Warp, pyarrow) and the submodule third_party/video_to_data. Run it
with the Python of that environment, from the repository root:

    PYTHONPATH=third_party/video_to_data/robotic_grounding/flash_chord/src:. \
        $PY -m integrations.video_to_data.upstream_oracle --device cpu

It does two things with the tissue-box sequence that upstream ships:

1. Upstream computes the fingerprint of the human contacts in each frame (compute_reference_supports, a Warp
   kernel). wrench.support of this lesson computes the same numbers with NumPy. The script reports the largest
   difference.
2. Upstream computes four reward terms from two fingerprints (Warp kernels in objectives/contact.py). The lesson
   has the same four terms in wrench.py. The script compares them on pairs of frames of the sequence.

It writes results/upstream_oracle.json. The file holds counts and differences, no upstream data.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from . import wrench
from .geometry import quat_to_mat

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SUBMODULE = REPO / "third_party" / "video_to_data"
SEQUENCE = (SUBMODULE / "robotic_grounding/source/robotic_grounding/robotic_grounding/assets/human_motion_data"
            / "ego_recon/processed/sequence_id=tissue_box_simple/robot_name=sharpa_wave")


def lesson_supports(reference, directions, mu: float, edges: int) -> np.ndarray:
    """The fingerprints of all frames and both hands with the NumPy code of the lesson. Shape (T, H, 1, K)."""
    pos = np.asarray(reference.object_body_pos_w(), dtype=float)[:, 0]
    quat = np.asarray(reference.object_body_quat_w(), dtype=float)[:, 0]  # (w, x, y, z)
    radius = float(np.asarray(reference.object_mesh_radius())[0])
    out = np.zeros((len(pos), len(reference.sides), 1, len(directions)))
    for h, side in enumerate(reference.sides):
        points_w = np.asarray(reference.contact_pos_w(side), dtype=float)
        normals_w = np.asarray(reference.contact_normal_w(side), dtype=float)
        on_body = np.asarray(reference.contact_part_ids(side)) == 1
        for t in range(len(pos)):
            rot = quat_to_mat(quat[t])
            points = (points_w[t] - pos[t]) @ rot
            normals = (normals_w[t] @ rot) * on_body[t][:, None]
            out[t, h, 0] = wrench.support(directions, points, normals, radius, mu, edges)
    return out


def upstream_terms(demo: np.ndarray, robot: np.ndarray, device: str) -> dict[str, np.ndarray]:
    """The four reward terms of upstream for W pairs of fingerprints. demo, robot: (W, K). One hand, one object."""
    import warp as wp

    from flash_chord.objectives import contact as up

    worlds, count = demo.shape
    with wp.ScopedDevice(device):
        cmd = wp.array(demo.reshape(-1).astype(np.float32), dtype=wp.float32)
        cur = wp.array(robot.reshape(-1).astype(np.float32), dtype=wp.float32)
        out = {}
        for name, kernel, extra in (
            ("cws", up.contact_wrench_support_objective, [wrench.TOLERANCE, wrench.VARIANCE]),
            ("missed", up.missed_contact_penalty, []),
            ("unintended", up.unintended_contact_penalty, []),
            ("force_closure", up.force_closure_objective, [0.01]),
        ):
            result = wp.zeros(worlds, dtype=wp.float32)
            wp.launch(kernel, dim=worlds, inputs=[cmd, cur, 1, 1, count, *extra], outputs=[result])
            out[name] = result.numpy().astype(float)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu", help="Warp device: cpu or cuda:0")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "upstream_oracle.json")
    args = parser.parse_args(argv)

    import warp as wp

    wp.config.log_level = wp.LOG_WARNING if hasattr(wp, "LOG_WARNING") else 0
    from flash_chord.data.mano_sharpa import load_mano_sharpa
    from flash_chord.objectives.wrench import compute_reference_supports

    reference = load_mano_sharpa(str(SEQUENCE))
    mu, edges, count = wrench.FRICTION, wrench.NUM_EDGES, wrench.NUM_DIRECTIONS
    upstream = compute_reference_supports(reference, num_basis=count, num_edges=edges, mu=mu, device=args.device)
    lesson = lesson_supports(reference, wrench.sample_directions(count, 1.0, 0), mu, edges)
    difference = np.abs(upstream - lesson)
    frames, hands = upstream.shape[:2]
    active_up, active_ls = upstream.max(axis=-1) > wrench.ACTIVE, lesson.max(axis=-1) > wrench.ACTIVE

    # Pairs of fingerprints: each frame of one hand against the frame 5, 20 and 60 steps later, and against the
    # other hand. That gives equal pairs, near pairs, far pairs and pairs with a contact on one side only.
    demo, robot = [], []
    for h in range(hands):
        for shift in (0, 5, 20, 60):
            demo.append(upstream[: frames - shift, h, 0])
            robot.append(upstream[shift:, h, 0])
        demo.append(upstream[:, h, 0])
        robot.append(upstream[:, 1 - h, 0] if hands > 1 else upstream[::-1, h, 0])
    demo, robot = np.concatenate(demo), np.concatenate(robot)
    theirs = upstream_terms(demo, robot, args.device)
    ours = {
        "cws": np.array([wrench.cws_reward(d, r) for d, r in zip(demo, robot)]),
        "missed": np.array([wrench.missed_contact(d, r) for d, r in zip(demo, robot)]),
        "unintended": np.array([wrench.unintended_contact(d, r) for d, r in zip(demo, robot)]),
        "force_closure": np.array([wrench.force_closure(d, r) for d, r in zip(demo, robot)]),
    }
    commit = subprocess.run(["git", "-C", str(SUBMODULE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    result = {
        "upstream_commit": commit,
        "sequence": "ego_recon/processed/sequence_id=tissue_box_simple/robot_name=sharpa_wave",
        "device": args.device,
        "warp": wp.__version__,
        "numpy": np.__version__,
        "frames": int(frames),
        "hands": list(reference.sides),
        "contact_slots_per_hand": int(np.asarray(reference.contact_pos_w(reference.sides[0])).shape[1]),
        "object_radius_m": float(np.asarray(reference.object_mesh_radius())[0]),
        "directions": count,
        "cone_edges": edges,
        "friction": mu,
        "fingerprint": {
            "values_compared": int(upstream.size),
            "max_abs_difference": float(difference.max()),
            "mean_abs_difference": float(difference.mean()),
            "upstream_max": float(upstream.max()),
            "frames_with_contact_upstream": [int(active_up[:, h, 0].sum()) for h in range(hands)],
            "frames_with_contact_lesson": [int(active_ls[:, h, 0].sum()) for h in range(hands)],
            "active_flags_equal": bool(np.array_equal(active_up, active_ls)),
        },
        "reward_terms": {
            name: {
                "pairs": int(len(demo)),
                "max_abs_difference": float(np.abs(theirs[name] - ours[name]).max()),
                "upstream_min": float(theirs[name].min()),
                "upstream_max": float(theirs[name].max()),
                "upstream_mean": float(theirs[name].mean()),
            }
            for name in ours
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
