"""Friction of a scanned object from its motion: gradients of NablaEngine against a search with MuJoCo (ours, Apache-2.0).

physics.table reads the friction of an object from its label. A short push measures it. Here MuJoCo plays the real
world: the scanned object slides over the scanned table with a hidden friction, and a camera sees its position (1 mm of
noise) and its turn angle (0.5 degrees of noise). Unknown are the friction and the start velocity (two directions and
the turn rate). The push must be fast enough: after a slide of 2 cm a low friction with a low speed fits as well.

  gradient       Adam on the four unknowns, all trials at once on the GPU, the gradient through the whole slide.
                 With `samples` above 1 the gradient is the mean over copies with slightly different unknowns
  least_squares  Gauss-Newton steps with central differences, one MuJoCo rollout for each guess, all cores
A scanned hull stands on a few corners. A small change flips the corners that touch, so the error over the friction is
a wide valley with a rough floor. A difference over a wide step, or a mean over copies, sees the valley and not the jags.

NablaEngine gives a gradient for the friction only with the pyramidal friction cone. The scenes of the testbed use the
elliptic cone. So there are two worlds: one with the cone of the engine, and one with the cone of the scene. The second
shows the error that comes from the cone. The least-squares fit always uses the cone of its world.

    python -m real2sim2real.benchmarks.nabla.calibrate --xml SCENE.xml --body NAME --out FILE
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import scenes as S
from .engines import cores

NOISE = np.array([0.001, 0.001, np.radians(0.5)])  # m, m, rad
STEPS = 20                                         # control steps of 20 ms
MU_RANGE, MU_GUESS, SPEED = (0.15, 0.8), 0.4, (0.8, 1.5)
WIDTH = np.array([0.03, 0.03, 0.03, 0.15])         # log friction, m/s, m/s, rad/s: width of the differences and of the copies
STEP_SIZES, SAMPLES = (0.03, 0.001), (1, 32)


def object_pairs(m, body: str) -> list[int]:
    b = m.body(body).id
    return [p for p in range(m.npair) if b in (m.geom_bodyid[m.pair_geom1[p]], m.geom_bodyid[m.pair_geom2[p]])]


def slide(m, d, adr: int, dof: int, pairs: list[int], mu: float, v0: np.ndarray, start: np.ndarray, sub: int) -> np.ndarray:
    """Position and turn angle (STEPS, 3) of the object in MuJoCo after a push with the velocity v0 = (vx, vy, turn rate)."""
    import mujoco
    m.pair_friction[pairs, :2] = mu
    mujoco.mj_resetData(m, d)
    d.qpos[:] = start
    d.qvel[[dof, dof + 1, dof + 5]] = v0
    out = np.empty((STEPS, 3))
    for k in range(STEPS):
        mujoco.mj_step(m, d, sub)
        out[k] = *d.qpos[adr:adr + 2], 2 * np.arctan2(d.qpos[adr + 6], d.qpos[adr + 3])
    return out


def summary(mu: np.ndarray, truth: np.ndarray) -> dict:
    e = np.abs(mu / truth - 1)
    return {"median_rel_error": float(np.median(e)), "p90_rel_error": float(np.quantile(e, 0.9)), "max_rel_error": float(e.max())}


def main() -> None:
    import torch
    from nablaengine import engines, torch_ffi
    from nablaengine.params import PhysicsParams
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", type=Path, required=True)
    ap.add_argument("--body", required=True)
    ap.add_argument("--trials", type=int, default=64)
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    m = S.convert(a.xml, cone="pyramidal")["model"]
    pairs = object_pairs(m, a.body)
    m.pair_friction[pairs, :2] = MU_GUESS  # the build reads the model once; each world then gets its own friction
    engines.prefer_forest(m)
    fields = PhysicsParams(("foot_solref",))  # the friction gets a gradient only in a build with a physics parameter
    t0 = time.time()
    info = torch_ffi.init(model=m, foot_pairs=pairs, max_contacts=32, params=fields)
    res = {"scene": str(a.xml).split("scenes/")[-1].split("/")[0], "body": a.body, "trials": a.trials, "unknowns": 4, "noise": NOISE.tolist(),
           "speed_m_s": SPEED, "slide_s": STEPS * S.CONTROL_DT, "mu_range": MU_RANGE, "gpu": torch.cuda.get_device_name(), "cores": cores(),
           "build_s": time.time() - t0, "worlds": {}}
    own = fields.pack(m.nv, **{k: np.tile(v, (a.trials, 1)) for k, v in fields.defaults(m, pairs, None).items()})
    com = np.zeros((a.trials, info["com_words"]), np.float32)
    com[:, -own.shape[1]:] = own
    for world, cone in (("cone_of_the_engine", "pyramidal"), ("cone_of_the_scene", "source")):
        res["worlds"][world] = one_world(m, S.convert(a.xml, cone=cone)["model"], a.body, pairs, com, a.trials, a.iterations)
    res["diagnostics"] = {k: int(v) for k, v in torch_ffi.read_diagnostics().items() if int(v)}
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def one_world(engine_model, m, body: str, pairs: list[int], com: np.ndarray, n: int, iterations: int) -> dict:
    """Play n pushes in MuJoCo with the model m, then find the friction of each push in both ways."""
    import copy

    import mujoco
    import torch
    from nablaengine import torch_ffi
    from scipy.optimize import least_squares
    sub = int(round(S.CONTROL_DT / m.opt.timestep))
    joint = m.body(body).jntadr[0]
    adr, dof = int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint])
    d = mujoco.MjData(m)
    mujoco.mj_step(m, d, 1000)  # let the object settle first
    start = d.qpos.copy()
    rng = np.random.default_rng(0)
    truth_mu = rng.uniform(*MU_RANGE, n)
    angle = rng.uniform(0, 2 * np.pi, n)
    speed = rng.uniform(*SPEED, n)
    truth_v = np.stack([speed * np.cos(angle), speed * np.sin(angle), rng.uniform(-2, 2, n)], 1)
    clean = np.stack([slide(m, d, adr, dof, pairs, mu, v, start, sub) for mu, v in zip(truth_mu, truth_v)])
    seen = clean + rng.normal(size=clean.shape) * NOISE
    first_v = (seen[:, 1] - seen[:, 0]) / S.CONTROL_DT  # the first guess of the velocity: two pictures
    guess = np.column_stack([np.full(n, MU_GUESS), first_v])

    # Least squares with MuJoCo: every trial has its own model, because the friction is a field of the model.
    x0 = np.column_stack([np.log(guess[:, 0]), guess[:, 1:]])

    def fit(i, size):
        mi, calls = copy.deepcopy(m), [0]
        di, scale = mujoco.MjData(mi), WIDTH * size / WIDTH[0]

        def residual(u):
            calls[0] += 1
            x = u * scale
            return ((slide(mi, di, adr, dof, pairs, float(np.exp(x[0])), x[1:], start, sub) - seen[i]) / NOISE).ravel()

        def jacobian(u):
            return np.stack([(residual(u + e) - residual(u - e)) / 2 for e in np.eye(4)], 1)
        r = least_squares(residual, x0[i] / scale, jac=jacobian, x_scale="jac", max_nfev=60)
        return float(np.exp(r.x[0] * scale[0])), calls[0]

    fits = {}
    for size in STEP_SIZES:
        t0 = time.time()
        with ThreadPoolExecutor(min(cores(), n)) as pool:
            found = list(pool.map(lambda i: fit(i, size), range(n)))
        fits[f"step_{size}"] = {**summary(np.array([f[0] for f in found]), truth_mu), "seconds": time.time() - t0,
                                "rollouts_per_trial": float(np.mean([f[1] for f in found]))}

    # Gradient through the slide.
    dev = torch.device("cuda")
    t = lambda x: torch.as_tensor(np.ascontiguousarray(x, np.float32), device=dev)
    place = torch.zeros((3, m.nv), device=dev)
    place[[0, 1, 2], [dof, dof + 1, dof + 5]] = 1.0

    def rollout(x):
        """Positions and angles for the unknowns x (B, 4): log friction and start velocity."""
        k = len(x)
        q, v, w, out = t(np.tile(start, (k, 1))), x[:, 1:] @ place, torch.zeros((k, m.nv), device=dev), []
        ctrl, more = torch.zeros((k, m.nu), device=dev), t(np.tile(com[:1], (k, 1)))
        for _ in range(STEPS):
            q, v, w = torch_ffi.step(q, v, w.detach(), ctrl, x[:, 0].exp(), more, iterations=int(engine_model.opt.iterations), substeps=sub, clamp_kv=1, normal=0)
            out.append(torch.cat([q[:, adr:adr + 2], 2 * torch.atan2(q[:, adr + 6:adr + 7], q[:, adr + 3:adr + 4])], 1))
        return torch.stack(out, 1)

    with torch.no_grad():
        same = rollout(t(np.column_stack([np.log(truth_mu), truth_v]))).cpu().numpy()
    target, noise, width = t(seen), t(NOISE), t(WIDTH)
    chi2 = lambda x, seen_by: (((rollout(x) - seen_by) / noise) ** 2).mean((1, 2))
    gradients = {}
    for samples in SAMPLES:
        torch.manual_seed(0)
        u = (t(x0) / width).requires_grad_()  # in units of the width, so one learning rate fits all four
        opt = torch.optim.Adam([u], lr=1.0)
        plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iterations, eta_min=0.02)
        history, t0 = [], time.time()
        for _ in range(iterations):
            opt.zero_grad()
            copies = u.repeat_interleave(samples, 0)
            if samples > 1:
                copies = copies + torch.randn_like(copies)
            g = torch.autograd.grad(chi2(copies * width, target.repeat_interleave(samples, 0)).sum(), copies)[0]
            g = g / g.norm(dim=1, keepdim=True).clamp(min=1e-9)  # one copy at a contact switch must not rule the mean
            u.grad = g.reshape(n, samples, 4).mean(1)
            opt.step(), plan.step()
            history.append(np.abs(torch.exp(u[:, 0] * width[0]).detach().cpu().numpy() / truth_mu - 1))
        gradients[f"samples_{samples}"] = {**summary(np.exp(u[:, 0].detach().cpu().numpy() * WIDTH[0]), truth_mu), "seconds": time.time() - t0,
                                           "iterations": iterations, "median_rel_error_by_iteration": [float(np.median(h)) for h in history[::10]]}
    return {"engines_agree_m": {"median": float(np.median(np.abs(same - clean)[..., :2].max((1, 2)))), "max": float(np.abs(same - clean)[..., :2].max())},
            "default_guess": summary(guess[:, 0], truth_mu), "least_squares": fits, "gradient": gradients}


if __name__ == "__main__":
    main()
