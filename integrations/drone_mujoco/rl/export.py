"""Export a PPO checkpoint of the gate course for deployment, with a parity check.

Files in OUT:
  model.safetensors  actor weights (actor.{0,2,4}.{weight,bias}), obs_mean, obs_var, log_std (float32)
  config.json        network, observation layout, action meaning, loop rates, normalisation, training record
  policy.onnx        opset 17, dynamic batch: obs (B, 46) float32 -> action (B, 4) float32
  policy_b1.onnx     the same graph with the batch fixed to 1 (for runtimes that need static shapes)
  io_spec.json       input and output names, shapes, dtypes and the normalisation of both ONNX files
  parity.json        max abs difference of the actions: PyTorch checkpoint vs onnxruntime vs NumPy

Both ONNX graphs contain the observation normalisation clip((obs - mean) / sqrt(var + 1e-8), -10, 10)
and the final clip to [-1, 1], so a caller sends the raw observation of x2_gate_env.

    python -m integrations.drone_mujoco.rl.export --ckpt RUN/final.pt --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np

OPSET = 17
EPS = 1e-8
OBS_LAYOUT = [
    ("position_w", 0, 3, "m, world frame (z up)"),
    ("velocity_f", 3, 6, "m/s, flight frame F (x forward = nose, y left, z up)"),
    ("rotation_wf", 6, 15, "R_WF row-major: columns are the F axes in world coordinates"),
    ("body_rates_f", 15, 18, "rad/s, gyro in F"),
    ("next_gate_corners_f", 18, 30, "m, 4 inner corners of the next gate minus the drone position, in F"),
    ("gate_after_next_corners_f", 30, 42, "m, the same for the gate after the next (the finish after gate 3)"),
    ("last_action", 42, 46, "the previous action"),
]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class NumpyPolicy:
    """Deterministic policy from model.safetensors with NumPy only (no PyTorch, no onnxruntime)."""

    def __init__(self, path: str):
        from safetensors.numpy import load_file

        t = load_file(path)
        self.layers = [(t[f"actor.{i}.weight"].astype(np.float64), t[f"actor.{i}.bias"].astype(np.float64)) for i in (0, 2, 4)]
        self.mean = t["obs_mean"].astype(np.float64)
        self.inv_std = 1.0 / np.sqrt(t["obs_var"].astype(np.float64) + EPS)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.clip((np.atleast_2d(obs) - self.mean) * self.inv_std, -10.0, 10.0)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if i < 2:
                x = np.where(x > 0, x, 0.2 * x)  # LeakyReLU(0.2)
        return np.clip(x, -1.0, 1.0)


class OnnxPolicy:
    """Deterministic policy from policy.onnx with onnxruntime (CPU)."""

    def __init__(self, path: str):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.fixed = self.sess.get_inputs()[0].shape[0] == 1

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(obs).astype(np.float32)
        if self.fixed:
            return np.concatenate([self.sess.run(None, {"obs": x[i : i + 1]})[0] for i in range(len(x))])
        return self.sess.run(None, {"obs": x})[0]


def _deploy_module(ck: dict):
    import torch

    from integrations.drone_mujoco.rl.ppo import build_actor_critic
    from integrations.drone_mujoco.rl.x2_gate_env import ACT_DIM, OBS_DIM

    net = build_actor_critic(OBS_DIM, ACT_DIM, 0.0)
    net.load_state_dict(ck["model"])
    mean = torch.tensor(ck["norm"]["mean"], dtype=torch.float32)
    inv_std = torch.tensor(1.0 / np.sqrt(np.asarray(ck["norm"]["var"]) + EPS), dtype=torch.float32)

    class Deploy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = net.actor
            self.register_buffer("mean", mean)
            self.register_buffer("inv_std", inv_std)

        def forward(self, obs):
            x = torch.clamp((obs - self.mean) * self.inv_std, -10.0, 10.0)
            return torch.clamp(self.actor(x), -1.0, 1.0)

    return Deploy().eval(), net


def _export_onnx(module, path: str, dynamic: bool) -> None:
    import warnings

    import torch

    warnings.filterwarnings("ignore", message=".*legacy TorchScript-based ONNX export")  # the legacy exporter on purpose

    x = torch.zeros(1, module.mean.shape[0])
    kw = {"dynamic_axes": {"obs": {0: "batch"}, "action": {0: "batch"}}} if dynamic else {}
    torch.onnx.export(module, (x,), path, opset_version=OPSET, input_names=["obs"], output_names=["action"], dynamo=False, **kw)


def parity_observations(n: int = 2048, seed: int = 0) -> np.ndarray:
    """Observations from PID flights in the randomised condition (realistic values), plus 10 % Gaussian outliers."""
    from integrations.drone_mujoco.rl.pid_baseline import CascadePID
    from integrations.drone_mujoco.rl.x2_gate_env import BatchX2GateEnv, stage_config

    env = BatchX2GateEnv(16, stage_config("randomized"), seed=seed)
    pid = CascadePID(16)
    obs = env.reset(seed=seed)
    out = []
    while sum(len(o) for o in out) < int(0.9 * n):
        out.append(obs.copy())
        obs, _, term, trunc, _ = env.step(pid.act(obs))
        for i in np.flatnonzero(term | trunc):
            pid.reset(np.array([i]))
    real = np.concatenate(out)[: int(0.9 * n)]
    rng = np.random.default_rng(seed)
    wild = real[rng.integers(0, len(real), n - len(real))] + 3.0 * rng.standard_normal((n - len(real), real.shape[1]))
    return np.concatenate([real, wild]).astype(np.float32)


def export(ckpt_path: str, out: str, n_parity: int = 2048) -> dict:
    import torch
    from safetensors.numpy import save_file

    from integrations.drone_mujoco.rl.ppo import load_policy
    from integrations.drone_mujoco.rl.x2_gate_env import (
        ACT_DIM,
        C_MAX_G,
        OBS_DIM,
        OMEGA_MAX,
    )

    os.makedirs(out, exist_ok=True)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    module, net = _deploy_module(ck)
    tensors = {k: v.detach().numpy().astype(np.float32) for k, v in net.state_dict().items() if k.startswith("actor.")}
    tensors["log_std"] = net.log_std.detach().numpy().astype(np.float32)
    tensors["obs_mean"] = np.asarray(ck["norm"]["mean"], dtype=np.float32)
    tensors["obs_var"] = np.asarray(ck["norm"]["var"], dtype=np.float32)
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "x2-gate-ppo/1"})
    _export_onnx(module, os.path.join(out, "policy.onnx"), dynamic=True)
    _export_onnx(module, os.path.join(out, "policy_b1.onnx"), dynamic=False)
    env = ck.get("env", {})
    config = {
        "format": "x2-gate-ppo/1",
        "task": "Skydio X2 (MuJoCo Menagerie) flies three gates and a finish plane; x2_gate_env of integrations/drone_mujoco/rl",
        "network": {"type": "mlp", "hidden": [128, 128], "activation": "leaky_relu", "negative_slope": 0.2,
                    "output": "mean of the Gaussian policy, clipped to [-1, 1]", "obs_dim": OBS_DIM, "act_dim": ACT_DIM},
        "observation": {"layout": [{"name": n, "start": a, "stop": b, "meaning": m} for n, a, b, m in OBS_LAYOUT],
                        "normalization": "clip((obs - obs_mean) / sqrt(obs_var + 1e-8), -10, 10); obs_mean, obs_var in model.safetensors"},
        "action": {"meaning": "collective thrust and body rates (CTBR) in the flight frame F",
                   "collective": f"c = clip(g (1 + 2 a0), 0, {C_MAX_G} g), mass-normalised (m/s^2), g = 9.81",
                   "body_rates": f"omega_des = a[1:4] * {OMEGA_MAX.tolist()} rad/s (roll, pitch, yaw in F)",
                   "inner_loop": "our rate controller (P on J omega plus gyroscopic term) and the X2 mixer at 250 Hz"},
        "rates_hz": {"physics": 1.0 / env.get("dt_physics", 0.002), "rate_loop": env.get("rate_hz", 250.0),
                     "policy": env.get("policy_hz", 50.0)},
        "training": {"steps": int(ck.get("steps", 0)),
                     "stage": "randomized" if env.get("randomize_dynamics") else "nominal",
                     "init_from": os.path.basename(ck["init_from"]) if ck.get("init_from") else None,
                     "init_steps": int(ck.get("init_steps", 0)), "env": env, "ppo": ck.get("ppo", {})},
        "source_checkpoint_sha256": _sha256(ckpt_path),
    }
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    io = {}
    for name, batch in (("policy.onnx", "batch"), ("policy_b1.onnx", 1)):
        io[name] = {"opset": OPSET, "inputs": [{"name": "obs", "shape": [batch, OBS_DIM], "dtype": "float32"}],
                    "outputs": [{"name": "action", "shape": [batch, ACT_DIM], "dtype": "float32"}],
                    "normalization": "inside the graph (raw x2_gate_env observation in)", "sha256": _sha256(os.path.join(out, name))}
    io["observation_layout"] = config["observation"]["layout"]
    io["action"] = config["action"]
    with open(os.path.join(out, "io_spec.json"), "w") as f:
        json.dump(io, f, indent=1)
    # parity
    obs = parity_observations(n_parity)
    ref, _ = load_policy(ckpt_path)
    a_ref = ref(obs.astype(np.float64))
    with torch.no_grad():
        a_mod = module(torch.as_tensor(obs)).numpy()
    diffs = {
        "torch_deploy_module": float(np.abs(a_mod - a_ref).max()),
        "onnx_dynamic": float(np.abs(OnnxPolicy(os.path.join(out, "policy.onnx"))(obs) - a_ref).max()),
        "onnx_batch1": float(np.abs(OnnxPolicy(os.path.join(out, "policy_b1.onnx"))(obs[:256]) - a_ref[:256]).max()),
        "numpy_safetensors": float(np.abs(NumpyPolicy(os.path.join(out, "model.safetensors"))(obs) - a_ref).max()),
    }
    parity = {"reference": "integrations.drone_mujoco.rl.ppo.load_policy (PyTorch, float64 normalisation)",
              "observations": f"{len(obs)} (90 % PID flights in the randomised condition, 10 % with N(0, 3^2) added); batch-1 ONNX on the first 256",
              "max_abs_diff": diffs, "tolerance": 1e-4, "pass": all(v < 1e-4 for v in diffs.values())}
    with open(os.path.join(out, "parity.json"), "w") as f:
        json.dump(parity, f, indent=1)
    return parity


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    p = export(args.ckpt, args.out)
    print(json.dumps(p, indent=1))
    if not p["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
