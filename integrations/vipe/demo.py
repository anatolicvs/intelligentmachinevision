"""Short tour of the lesson on one CPU core.

    PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m integrations.vipe.demo

1. A synthetic video of 8 keyframes, a focal length guess 20 % too long.
2. The small ViPE-like bundle adjustment finds the focal length, the poses and the metric scale.
3. A box that moves with the camera bends the result; a mask repairs it.
4. A hand track becomes a 3D path in the frame of the first camera.
"""

from __future__ import annotations

import numpy as np

from integrations.vipe import ba, lift, metrics
from integrations.vipe import scene as sc


def report(tag: str, s: sc.Scene, out: ba.RunResult) -> None:
    e = metrics.pose_errors(out.state.R, out.state.t, s.R, s.t)
    print(f"{tag:<28} focal {out.state.f:7.2f} px (true {s.cfg.focal:.0f}), "
          f"ATE {100 * e['ate_m']:6.2f} cm, rotation error {e['rot_err_deg_mean']:5.2f} deg, scale {e['scale_to_truth']:.3f}")


def main() -> int:
    s = sc.make_scene(sc.Config())
    print(f"scene: {s.cfg.frames} keyframes, {len(s.uv)} grid pixels each, {len(s.edges)} edges")
    print(f"first focal guess: {1.2 * s.cfg.focal:.0f} px\n")
    report("ViPE-like run", s, ba.run(s, focal_init=1.2 * s.cfg.focal))
    report("no depth prior", s, ba.run(s, focal_init=1.2 * s.cfg.focal, use_prior=False))

    moving = sc.make_scene(sc.Config(object_fraction=0.3))
    print(f"\nbox that moves with the camera: {100 * moving.dynamic.mean():.0f} % of all pixels")
    report("moving box, no mask", moving, ba.run(moving, focal_init=1.2 * moving.cfg.focal))
    report("moving box, mask", moving, ba.run(moving, focal_init=1.2 * moving.cfg.focal, mask_dynamic=True))

    out = ba.run(s, focal_init=1.2 * s.cfg.focal)
    R_t, t_t = metrics.relative_to_first(s.R, s.t)
    hand = lift.hand_path(s.cfg.frames)
    uv, z = lift.observe(hand, R_t, t_t, s.cfg.focal, s.cx, s.cy)
    world = lift.lift_world(uv, z, out.state.R, out.state.t, out.state.f, s.cx, s.cy)
    cam = lift.lift_camera(uv, z, out.state.f, s.cx, s.cy)
    print(f"\nhand path, mean error: world frame {100 * np.linalg.norm(world - hand, axis=1).mean():.1f} cm, "
          f"camera frame {100 * np.linalg.norm(cam - hand, axis=1).mean():.1f} cm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
