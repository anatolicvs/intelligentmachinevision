"""One engine on one scene (ours, Apache-2.0). Each call of run.py starts this file in a fresh process.

    python -m real2sim2real.benchmarks.nabla.engines ENGINE --scene NAME --xml FILE --worlds 1 64 ... --out FILE

ENGINE  mujoco       MuJoCo C, float64, mujoco.rollout on all cores of the process
        mujoco_warp  MuJoCo Warp, float32, one CUDA graph for the control step
        nabla        NablaEngine through PyTorch: the step, the step with its gradient, and the errors of both
The reference of all errors is MuJoCo C with a solver that runs to the solution. Two controls belong to the errors. "float32_input_error" is MuJoCo C against itself after the inputs were rounded to
float32: no float32 engine can be expected to do better. The gradient error is also given for the states where the step
itself agrees with the reference: after a different contact the engine rightly returns the gradient of a different step.
Timing: warm-up, then `ROUNDS` rounds of repeated control steps from the same states; the median round counts.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from . import scenes as S

ROUNDS, ROUND_SECONDS = 5, 0.6
VEL_FLOOR = 0.05  # m/s and rad/s: slower states count as this fast in the relative error
SAME_STEP = 1e-3  # below this relative error the engine and the reference took the same step


def timed(call, sync) -> float:
    """Median seconds of one call. Each round repeats the call for about ROUND_SECONDS and waits once at its end."""
    call(), sync()
    t0 = time.perf_counter()
    call(), sync()
    n = max(1, int(ROUND_SECONDS / max(time.perf_counter() - t0, 1e-6)))
    rounds = []
    for _ in range(ROUNDS + 1):
        t0 = time.perf_counter()
        for _ in range(n):
            call()
        sync()
        rounds.append((time.perf_counter() - t0) / n)
    return float(np.median(rounds[1:]))  # the first round is a warm-up


def rel_error(x: np.ndarray, ref: np.ndarray, floor: float) -> np.ndarray:
    """Error of each row as a share of its reference. The floor keeps a row that is almost zero from ruling the result."""
    return np.linalg.norm(x - ref, axis=1) / np.maximum(np.linalg.norm(ref, axis=1), floor)


def quantiles(e: np.ndarray) -> dict:
    return {"median": float(np.median(e)), "p90": float(np.quantile(e, 0.9)), "max": float(np.max(e)), "n": int(len(e))}


def cores() -> int:
    return len(os.sched_getaffinity(0))


def tile(x: np.ndarray, n: int) -> np.ndarray:
    return np.resize(x, (n, x.shape[1])) if x.shape[1] else np.zeros((n, 0))


def mujoco_c(m, s: S.States, worlds: list[int], sub: int) -> dict:
    import mujoco
    from mujoco import rollout
    out = {"cores": cores(), "forward_s": {}}
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    d = mujoco.MjData(m)
    state = np.zeros((len(s.qpos), mujoco.mj_stateSize(m, spec)))
    for i in range(len(state)):
        d.qpos[:], d.qvel[:] = s.qpos[i], s.qvel[i]
        mujoco.mj_getState(m, d, state[i], spec)
    datas = [mujoco.MjData(m) for _ in range(cores())]
    with rollout.Rollout(nthread=cores()) as r:
        for n in worlds:
            x0, u = tile(state, n), np.repeat(tile(s.ctrl, n)[:, None], sub, 1)
            out["forward_s"][n] = timed(lambda: r.rollout(m, datas, x0, u if m.nu else None, nstep=sub), lambda: None)
    near = S.States(*(a.astype(np.float32).astype(np.float64) for a in (s.qpos, s.qvel, s.ctrl)))
    best = S.converged(m)
    ref = S.reference_step(best, s, sub, threads=cores())[1]
    out["qvel_error"] = quantiles(rel_error(S.reference_step(m, s, sub, threads=cores())[1], ref, VEL_FLOOR))
    out["float32_input_error"] = quantiles(rel_error(S.reference_step(best, near, sub, threads=cores())[1], ref, VEL_FLOOR))
    return out


def mujoco_warp(m, s: S.States, worlds: list[int], sub: int, cap: tuple[int, int]) -> dict:
    import mujoco_warp as mjw
    import warp as wp
    wp.init()
    out = {"device": wp.get_device("cuda:0").name, "forward_s": {}, "capacity_per_world": list(cap)}
    wm = mjw.put_model(m)
    ref = None
    for n in worlds:
        d = mjw.make_data(m, nworld=n, naconmax=cap[0] * n, njmax=cap[1])
        q, v, u, z = (wp.array(tile(x, n).astype(np.float32), dtype=wp.float32) for x in (s.qpos, s.qvel, s.ctrl, np.zeros_like(s.qvel)))

        def control_step():
            wp.copy(d.qpos, q), wp.copy(d.qvel, v), wp.copy(d.qacc_warmstart, z)
            if m.nu:
                wp.copy(d.ctrl, u)
            for _ in range(sub):
                mjw.step(wm, d)

        control_step()
        with wp.ScopedCapture() as capture:
            control_step()
        out["forward_s"][n] = timed(lambda: wp.capture_launch(capture.graph), wp.synchronize)
        if ref is None and n >= len(s.qpos):
            ref = S.reference_step(S.converged(m), s, sub, threads=cores())
            out["qvel_error"] = quantiles(rel_error(d.qvel.numpy()[:len(s.qpos)], ref[1], VEL_FLOOR))
    return out


def nabla(m, s: S.States, worlds: list[int], sub: int, cap: tuple[int, int], grad_states: int = 128) -> dict:
    import torch
    from nablaengine import engines, torch_ffi
    engines.prefer_forest(m)  # a scene with one free object is no humanoid: no torso offset
    t0 = time.time()
    info = torch_ffi.init(model=m, foot_pairs=[0], max_contacts=min(255, cap[0]))
    out = {"device": torch.cuda.get_device_name(), "build_s": time.time() - t0, "forward_s": {}, "forward_backward_s": {},
           "capacity_per_world": [int(info["maxcon"]), int(info["nefc"])], "tape_kb_per_world": torch_ffi.tape_bytes(1024, sub) / 1024 / 1e3}
    if not worlds:
        return out  # only the build, which nvcc keeps in DK_CACHE_DIR
    dev, it = torch.device("cuda"), int(m.opt.iterations)
    t = lambda x: torch.as_tensor(np.ascontiguousarray(x, np.float32), device=dev)
    com_words = int(info.get("com_words", 3))

    def inputs(n):
        return (t(tile(s.qpos, n)), t(tile(s.qvel, n)), torch.zeros((n, m.nv), device=dev), t(tile(s.ctrl, n)),
                torch.full((n,), float(m.pair_friction[0, 0]), device=dev), torch.zeros((n, com_words), device=dev))

    step = lambda x: torch_ffi.step(*x, iterations=it, substeps=sub, clamp_kv=1, normal=0)
    for n in worlds:
        x = inputs(n)
        out["forward_s"][n] = timed(lambda: step(x), torch.cuda.synchronize)
        x[1].requires_grad_()
        out["forward_backward_s"][n] = timed(lambda: torch.autograd.grad(step(x)[1].sum(), x[1]), torch.cuda.synchronize)
    x = inputs(len(s.qpos))
    best = S.converged(m)
    ref = S.reference_step(best, s, sub, threads=cores())
    after = step(x)[1].cpu().numpy()
    out["qvel_error"] = quantiles(rel_error(after, ref[1], VEL_FLOOR))
    # The gradient of w . qvel' for one random w in each state, against central differences of float64 MuJoCo.
    k = min(grad_states, len(s.qpos))
    w = np.random.default_rng(1).normal(size=(k, m.nv))
    x = [a[:k].clone() for a in x]
    x[1].requires_grad_()
    g = torch.autograd.grad((step(x)[1] * t(w)).sum(), x[1])[0].cpu().numpy()
    few = S.States(*(np.repeat(a[:k], 2 * m.nv, 0) for a in (s.qpos, s.qvel, s.ctrl)))
    shift = np.tile(np.concatenate([np.eye(m.nv), -np.eye(m.nv)]), (k, 1))

    t0, eps = time.time(), 1e-6
    v1 = S.reference_step(best, few, sub, qvel=few.qvel + eps * shift, threads=cores())[1].reshape(k, 2, m.nv, m.nv)
    fd = np.einsum("kij,kj->ki", (v1[:, 0] - v1[:, 1]) / (2 * eps), w)
    out["finite_difference_s_per_state"] = (time.time() - t0) / k
    same_step = rel_error(after, ref[1], VEL_FLOOR)[:k] < SAME_STEP
    error = rel_error(g, fd, 0.1)
    out["qvel_gradient_error"] = quantiles(error)
    out["qvel_gradient_error_same_step"] = quantiles(error[same_step]) if same_step.any() else None
    out["diagnostics"] = {a: int(b) for a, b in torch_ffi.read_diagnostics().items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", choices=["mujoco", "mujoco_warp", "nabla"])
    ap.add_argument("--scene", required=True)
    ap.add_argument("--xml", type=Path, required=True)
    ap.add_argument("--worlds", type=int, nargs="*", default=[1, 64, 1024, 4096], help="none: only build (nabla)")
    ap.add_argument("--states", type=int, default=1024)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    m = S.convert(a.xml)["model"]
    sub = int(round(S.CONTROL_DT / m.opt.timestep))
    s = S.start_states(m, a.states)
    ncon, nefc = S.reference_step(m, s, sub, threads=cores())[2]
    cap = (int(1.5 * ncon) + 8, int(1.5 * nefc) + 32)
    common = {"scene": a.scene, "engine": a.engine, "nv": int(m.nv), "nu": int(m.nu), "contact_pairs": int(m.npair), "timestep": float(m.opt.timestep),
              "substeps": sub, "solver_iterations": int(m.opt.iterations), "states": len(s.qpos), "most_contacts": ncon, "most_rows": nefc}
    r = mujoco_c(m, s, a.worlds, sub) if a.engine == "mujoco" else {"mujoco_warp": mujoco_warp, "nabla": nabla}[a.engine](m, s, a.worlds, sub, cap)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({**common, **r}, indent=1) + "\n")
    print(json.dumps({**common, **r}))


if __name__ == "__main__":
    main()
