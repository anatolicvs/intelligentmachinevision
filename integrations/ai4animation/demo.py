"""One command for the main result: the same generated motion as animation and on a robot.

    pixi run --frozen -e pora python -m integrations.ai4animation.demo            # numbers and figures/demo.gif
    pixi run --frozen -e pora python -m integrations.ai4animation.demo --no-gif   # numbers only

Steps: train the codebook matching generator on the scripted trot clips (about 1 minute), let it run on its own output for
6 s, then show the result three times: as animation playback, on the simulated Go1, and on a Go1 with weak motors.
The animation needs a GPU-free renderer: MUJOCO_GL=egl (default here) or MUJOCO_GL=osmesa.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

from . import experiments, gaits, generator, robot, track  # noqa: E402

SPEED = 0.5  # m/s, the command
SECONDS = 6.0
WEAK = 0.25  # share of the torque limit that the motors of the third panel keep


def playback_qpos(q, command, fps=gaits.FPS):
    """The animation: the trunk moves with the commanded velocity and the joints follow the reference. No physics."""
    feet = robot.feet_in_trunk(q)
    qpos = np.zeros((len(q), 19))
    qpos[:, 0] = np.cumsum(command[:, 0]) / fps
    qpos[:, 2] = -feet[..., 2].min(-1) + robot.FOOT_RADIUS
    qpos[:, 3] = 1.0
    qpos[:, 7:] = q
    return qpos


def render(model, panels, path, fps=gaits.FPS, every=4, size=(300, 220)):
    """Writes one GIF with one panel for each (label, qpos sequence), side by side."""
    import mujoco
    from PIL import Image, ImageDraw

    renderer = mujoco.Renderer(model, height=size[1], width=size[0])
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 1.5, 90.0, -12.0
    qadr = [model.joint(name).qposadr[0] for name in robot.JOINTS]
    frames = []
    for k in range(0, min(len(q) for _, q in panels), every):
        row = []
        for label, qpos in panels:
            data.qpos[:7] = qpos[k, :7]
            data.qpos[qadr] = qpos[k, 7:]
            mujoco.mj_forward(model, data)
            camera.lookat[:] = (qpos[k, 0], qpos[k, 1], 0.2)
            renderer.update_scene(data, camera)
            image = Image.fromarray(renderer.render())
            ImageDraw.Draw(image).text((6, 4), f"{label}\nx = {qpos[k, 0]:.2f} m, t = {k / fps:.1f} s", fill=(255, 255, 255))
            row.append(image)
        wide = Image.new("RGB", (size[0] * len(row), size[1]))
        for i, image in enumerate(row):
            wide.paste(image, (size[0] * i, 0))
        frames.append(wide.quantize(colors=64, method=Image.Quantize.MEDIANCUT))
    renderer.close()
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 * every / fps), loop=0, optimize=True)
    return len(frames)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not robot.available():
        print("The robot model is missing. Run: git submodule update --init third_party/mujoco_menagerie")
        return 1
    model = robot.load_model()
    print("[demo] training the codebook matching generator ...", flush=True)
    net, loss, seconds = experiments.trained("codebook")
    print(f"[demo] trained in {seconds:.0f} s: reconstruction {loss['reconstruction']:.4f}, matching {loss['matching']:.4f}")
    command = experiments.command_track(SECONDS, SPEED, wait=0.5)
    q = generator.rollout(net, command, k=8, seed=0).q
    print(f"[demo] generated {SECONDS:.0f} s of motion: {experiments.describe(q[60:])}")
    panels = [("animation: no physics", playback_qpos(q, command))]
    asked = float(command[:, 0].sum() / gaits.FPS)
    print(f"[demo] {'world':28s} {'distance':>9s} {'of the plan':>12s} {'foot slide':>11s} {'fell':>6s}")
    print(f"[demo] {'animation playback':28s} {asked:8.2f} m {'100 %':>12s} {'--':>11s} {'no':>6s}")
    for label, change in (("robot: MuJoCo, PD tracking", {}), (f"robot: {100 * WEAK:.0f} % of the torque", {"torque_scale": WEAK})):
        log = track.track(q, gaits.FPS, model=model, **change)
        m = track.metrics(log, (SPEED, 0.0, 0.0))
        qpos = np.concatenate([log.extra["qpos"][:, :7], log.q], axis=1)  # trunk pose, then the joints in our order
        qpos[:, :2] -= qpos[0, :2]
        panels.append((label, qpos))
        print(f"[demo] {label:28s} {m['forward_m']:8.2f} m {100 * m['forward_m'] / asked:10.0f} % "
              f"{m['foot_skate_mps']:7.2f} m/s {'yes' if m['fell'] else 'no':>6s}")
    if "--no-gif" not in args:
        path = experiments.FIGURES / "demo.gif"
        count = render(model, panels, path)
        print(f"[demo] wrote {path.relative_to(robot.REPO)}: {count} frames, {path.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
