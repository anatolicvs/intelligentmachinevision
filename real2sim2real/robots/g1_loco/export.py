"""Brax PPO parameters to ONNX, with two checks.

1. ONNX against JAX: the deterministic Brax policy (tanh of the mean) and the ONNX graph on the same
   observations; the largest absolute difference goes to policy_meta.json.
2. Observation layout: the training task (MJX, noise off) and the CPU player (player.py) compute the
   observation from the same physics state. The samples go to obs_crosscheck.npz, so the tests can
   repeat the check without JAX.

The graph: obs -> (obs - mean) / std -> [Dense, swish] x 3 -> Dense (mean half) -> tanh.
It uses only Sub, Div, MatMul, Add, Sigmoid, Mul and Tanh (opset 17), so any ONNX runtime runs it.

  python -m real2sim2real.robots.g1_loco.export --run-dir RUN [--params RUN/params/params_X.pkl]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import onnx
from brax.io import model as brax_model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from onnx import TensorProto, helper, numpy_helper

from . import env as E
from . import layout as L

OBS_NAME, ACT_NAME = "obs", "continuous_actions"


def _policy_layers(policy_params) -> list[tuple[np.ndarray, np.ndarray]]:
    p = policy_params["params"]
    names = sorted(p.keys(), key=lambda k: int(k.split("_")[-1]))
    return [(np.asarray(p[n]["kernel"], np.float32), np.asarray(p[n]["bias"], np.float32)) for n in names]


def to_onnx(params, path: Path, action_size: int = len(L.POLICY_JOINTS)) -> None:
    norm = params[0]
    mean = np.asarray(norm.mean["state"], np.float32)
    std = np.asarray(norm.std["state"], np.float32)
    layers = _policy_layers(params[1])
    inits = [numpy_helper.from_array(mean, "obs_mean"), numpy_helper.from_array(std, "obs_std")]
    nodes = [helper.make_node("Sub", [OBS_NAME, "obs_mean"], ["x_c"]),
             helper.make_node("Div", ["x_c", "obs_std"], ["x0"])]
    x = "x0"
    for i, (w, b) in enumerate(layers):
        last = i == len(layers) - 1
        if last:  # the tanh-normal head: first half = mean of the Gaussian before tanh
            w, b = w[:, :action_size], b[:action_size]
        inits += [numpy_helper.from_array(w, f"w{i}"), numpy_helper.from_array(b, f"b{i}")]
        nodes += [helper.make_node("MatMul", [x, f"w{i}"], [f"m{i}"]),
                  helper.make_node("Add", [f"m{i}", f"b{i}"], [f"z{i}"])]
        if last:
            nodes.append(helper.make_node("Tanh", [f"z{i}"], [ACT_NAME]))
        else:
            nodes += [helper.make_node("Sigmoid", [f"z{i}"], [f"s{i}"]),
                      helper.make_node("Mul", [f"z{i}", f"s{i}"], [f"h{i}"])]
            x = f"h{i}"
    graph = helper.make_graph(
        nodes, "g1_loco_policy",
        [helper.make_tensor_value_info(OBS_NAME, TensorProto.FLOAT, ["batch", L.OBS_SIZE])],
        [helper.make_tensor_value_info(ACT_NAME, TensorProto.FLOAT, ["batch", action_size])], inits)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="real2sim2real.g1_loco")
    m.ir_version = 9
    onnx.checker.check_model(m)
    onnx.save(m, str(path))


def jax_policy(run: Path, params):
    cfg = json.loads((run / "config.json").read_text())
    net = cfg["ppo"]["network_factory"]
    nets = ppo_networks.make_ppo_networks(
        {"state": (L.OBS_SIZE,), "privileged_state": (int(np.asarray(params[0].mean["privileged_state"]).size),)},
        len(L.POLICY_JOINTS), preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=tuple(net["policy_hidden_layer_sizes"]),
        value_hidden_layer_sizes=tuple(net["value_hidden_layer_sizes"]),
        policy_obs_key=net["policy_obs_key"], value_obs_key=net["value_obs_key"])
    return jax.jit(ppo_networks.make_inference_fn(nets)(params, deterministic=True))


def check_onnx(run: Path, params, onnx_path: Path, n: int = 512, seed: int = 0) -> float:
    """Largest |JAX - ONNX| action. The JAX side runs with full float32 matmuls: the GPU default (TF32)
    alone gives differences near 1e-3 on an H200, which would hide an export error."""
    import onnxruntime as ort
    rng = np.random.default_rng(seed)
    mean = np.asarray(params[0].mean["state"])
    std = np.asarray(params[0].std["state"])
    obs = (mean + std * rng.standard_normal((n, mean.size)) * 1.5).astype(np.float32)
    priv = np.zeros((n, int(np.asarray(params[0].mean["privileged_state"]).size)), np.float32)
    with jax.default_matmul_precision("highest"):
        pol = jax_policy(run, params)
        a_jax, _ = pol({"state": jp.asarray(obs), "privileged_state": jp.asarray(priv)}, jax.random.PRNGKey(0))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    a_onnx = sess.run([ACT_NAME], {OBS_NAME: obs})[0]
    return float(np.max(np.abs(np.asarray(a_jax) - a_onnx)))


def obs_crosscheck(out: Path, n_steps: int = 30, seed: int = 0) -> float:
    """Training observation (MJX, no noise) against the player observation on the same physics state."""
    from . import player as P
    env = E.G1LocoEnv(E.default_config(), {"impl": "jax", "noise_config.level": 0.0})
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    st = reset(jax.random.PRNGKey(seed))
    rng = np.random.default_rng(seed)
    rec = {k: [] for k in ("qpos", "qvel", "sensordata", "site_xmat", "command", "phase", "last_action", "obs")}
    for t in range(n_steps):
        if t > 0:
            st = step(st, jp.asarray(rng.uniform(-0.3, 0.3, env.action_size), jp.float32))
        rec["qpos"].append(np.asarray(st.data.qpos))
        rec["qvel"].append(np.asarray(st.data.qvel))
        rec["sensordata"].append(np.asarray(st.data.sensordata))
        rec["site_xmat"].append(np.asarray(st.data.site_xmat).reshape(-1, 9))
        rec["command"].append(np.asarray(st.info["command"]))
        rec["phase"].append(np.asarray(st.info["phase"]))
        rec["last_action"].append(np.asarray(st.info["last_act"]))
        rec["obs"].append(np.asarray(st.obs["state"]))
    arrs = {k: np.stack(v) for k, v in rec.items()}
    np.savez(out, **arrs)
    return P.crosscheck_from_npz(out)


def export_run(run: Path, params_file: Path | None = None) -> dict:
    run = Path(run)
    params_file = Path(params_file or run / "params.pkl")
    params = brax_model.load_params(str(params_file))
    onnx_path = run / "policy.onnx"
    to_onnx(params, onnx_path)
    diff = check_onnx(run, params, onnx_path)
    xdiff = obs_crosscheck(run / "obs_crosscheck.npz")
    import mujoco
    meta = {
        "onnx": onnx_path.name, "params": params_file.name, "input": OBS_NAME, "output": ACT_NAME,
        "obs_fields": [list(f) for f in L.OBS_FIELDS], "obs_size": L.OBS_SIZE,
        "policy_joints": list(L.POLICY_JOINTS), "arm_joints": list(L.ARM_JOINTS), "hand_joints": list(L.HAND_JOINTS),
        "default_pose": L.DEFAULT_POSE, "action_scale": L.ACTION_SCALE, "ctrl_dt": L.CTRL_DT, "sim_dt": L.SIM_DT,
        "gait_freq_train": list(L.GAIT_FREQ_RANGE), "gait_freq_player": L.PLAYER_GAIT_FREQ, "stand_eps": L.STAND_EPS,
        "cmd_low": L.CMD_LOW.tolist(), "cmd_high": L.CMD_HIGH.tolist(),
        "check_onnx_vs_jax_max_abs": diff, "check_obs_layout_max_abs": xdiff,
        "versions": {"jax": jax.__version__, "mujoco": mujoco.__version__, "onnx": onnx.__version__,
                     "python": platform.python_version()},
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    (run / "policy_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[export] {onnx_path} onnx-vs-jax {diff:.2e} obs-layout {xdiff:.2e}", flush=True)
    if diff > 1e-4 or xdiff > 1e-3:
        raise RuntimeError(f"export check failed: onnx {diff}, layout {xdiff}")
    return meta


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--params", default=None)
    a = ap.parse_args(argv)
    export_run(Path(a.run_dir), a.params and Path(a.params))


if __name__ == "__main__":
    main()
