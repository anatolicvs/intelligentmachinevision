"""Video of one gate-course flight: front camera (left) and chase camera (right), side by side.

The default scenario is a crosswind test: the fixed rotated track, nominal dynamics, a mean wind of 3 m/s
along +y (from the right of the course), Dryden turbulence with W20 = 15 kt (MIL-F-8785C "light"), and the
sensor noise of the randomised condition. Use --random-seed S for a track and condition drawn like in
training stage B instead.

    MUJOCO_GL=egl python -m integrations.drone_mujoco.rl.video --policy pid --out pid_crosswind.mp4
    MUJOCO_GL=egl python -m integrations.drone_mujoco.rl.video --policy RUN/final.pt --out b.mp4
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np


def crosswind_condition(env, wind=(0.0, 3.0, 0.0), w20_knots: float = 15.0) -> dict:
    from integrations.drone_mujoco.rl import physics as P

    cond = env.sample_condition(np.random.default_rng(0))  # nominal values; the eval config draws no ranges here
    cond.update(mass_scale=1.0, inertia_scale=[1.0] * 3, thrust_scale=[1.0] * 4, motor_tau=env.cfg.nominal_motor_tau,
                drag=[env.cfg.nominal_drag, env.cfg.nominal_drag, 0.0], latency_s=0.0, mean_wind=list(wind),
                w20=w20_knots * P.KNOT)
    return cond


def record(
    policy: str,
    out: str,
    random_seed: int | None = None,
    size=(360, 480),
    fps: int = 25,
    seed: int = 7,
    wind_ms: float = 3.0,
    w20_knots: float = 15.0,
) -> dict:
    import imageio.v2 as imageio
    import mujoco

    from integrations.drone_mujoco.rl.evaluate import make_policy
    from integrations.drone_mujoco.rl.x2_gate_env import BatchX2GateEnv, eval_config
    from integrations.drone_mujoco.scene import course as C

    env = BatchX2GateEnv(1, eval_config("randomized"), seed=seed, auto_reset=False)
    if random_seed is None:
        layout, cond = C.gate_layout("fixed", True), crosswind_condition(env, (0.0, wind_ms, 0.0), w20_knots)
        calm = wind_ms == 0 and w20_knots == 0
        scenario = "fixed_track_calm" if calm else f"fixed_track_crosswind_{wind_ms:g}ms_w20_{w20_knots:g}kt"
    else:
        layout = C.gate_layout("random", True, random_seed)
        cond, scenario = env.sample_condition(np.random.default_rng(random_seed)), f"random_seed_{random_seed}"
    env.force_next(0, layout=layout, condition=cond)
    obs = env.reset(seed=seed)
    act, reset = make_policy(policy, 1)
    reset()
    h, w = size
    ren = mujoco.Renderer(env.models[0], h, w)
    every = max(1, round(env.cfg.policy_hz / fps))

    def frame():
        views = []
        for cam in (C.FRONT_CAMERA, C.CHASE_CAMERA):
            ren.update_scene(env.datas[0], camera=cam)
            views.append(ren.render().copy())
        return np.concatenate(views, axis=1)

    frames, t, info = [frame()], 0, None
    while True:
        obs, _, term, trunc, info = env.step(act(obs))
        t += 1
        if t % every == 0:
            frames.append(frame())
        if term[0] or trunc[0]:
            break
    frames.append(frame())
    frames += [frames[-1]] * fps  # hold the last frame for 1 s
    ren.close()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    imageio.mimwrite(out, frames, fps=fps, codec="libx264", quality=7, macro_block_size=8)
    result = {
        "policy": f"{os.path.basename(os.path.dirname(policy))}/{os.path.basename(policy)}" if os.sep in policy else policy,
        "scenario": scenario,
        "success": bool(info["success"][0]),
        "gates": int(info["gates"][0]),
        "crash": str(info["crash_kind"][0]),
        "time_s": float(info["time_s"][0]),
        "mean_wind_ms": [float(v) for v in cond["mean_wind"]],
        "w20_ms": float(cond["w20"]),
        "frames": len(frames),
        "fps": fps,
    }
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(result, f, indent=1)
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="pid, a checkpoint (.pt) or an export (.onnx, .safetensors)")
    ap.add_argument("--out", required=True, help="mp4 file; a .json with the outcome goes next to it")
    ap.add_argument("--random-seed", type=int, default=None)
    ap.add_argument("--wind-ms", type=float, default=3.0, help="mean crosswind along +y (fixed track only)")
    ap.add_argument("--w20-knots", type=float, default=15.0, help="Dryden turbulence intensity W20 (fixed track only)")
    args = ap.parse_args(argv)
    print(json.dumps(record(args.policy, args.out, args.random_seed, wind_ms=args.wind_ms, w20_knots=args.w20_knots)))


if __name__ == "__main__":
    main()
