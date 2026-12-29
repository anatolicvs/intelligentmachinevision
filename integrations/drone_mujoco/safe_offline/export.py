"""ONNX export of the trained networks (opset 17): one file with batch 1, one with a dynamic batch.

Each graph takes the RAW observation of x2_gate_env (46 floats); the observation normalization is
inside the graph, and the JSON file next to it lists its mean and std as well. Files per model:

    epiflow: policy (obs, eta -> action), safety_value V_s (obs -> v_s), epigraph_value V_hat (obs, z -> v)
    bc:      policy (obs, eta -> action), the 10 Euler steps of the flow unrolled
    iql:     policy (obs -> action)

Deterministic use: eta = 0 (the held-out protocol of integrations/drone_mujoco/rl/evaluate.py).
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
from torch import nn

from reinforcement_learning.epiflow.epiflow import euler_sample

OPSET = 17


class _Norm(nn.Module):
    def __init__(self, mean, std, on: bool):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32).clone())
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).clone())
        self.on = on

    def forward(self, x):
        return (x - self.mean) / self.std if self.on else x


class EpiFlowPolicy(nn.Module):
    def __init__(self, agent):
        super().__init__()
        self.norm = _Norm(agent.obs_mean, agent.obs_std, agent.cfg.normalize_obs)
        self.actor = agent.actor

    def forward(self, obs, eta):
        return self.actor(self.norm(obs), eta).clamp(-1.0, 1.0)


class EpiFlowSafety(nn.Module):
    def __init__(self, agent):
        super().__init__()
        self.norm = _Norm(agent.obs_mean, agent.obs_std, agent.cfg.normalize_obs)
        self.v_s = agent.v_s

    def forward(self, obs):
        return self.v_s(self.norm(obs)).unsqueeze(-1)


class EpiFlowEpigraph(nn.Module):
    def __init__(self, agent):
        super().__init__()
        self.norm = _Norm(agent.obs_mean, agent.obs_std, agent.cfg.normalize_obs)
        self.v_hat = agent.v_hat
        mid, half = 0.5 * (agent.z_max + agent.z_min), 0.5 * (agent.z_max - agent.z_min)
        self.mid, self.half = float(mid), float(half)

    def forward(self, obs, z):
        return self.v_hat(self.norm(obs), (z - self.mid) / self.half).unsqueeze(-1)


class BCPolicy(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.norm = model.norm
        self.teacher = model.teacher
        self.steps = model.cfg.flow_steps

    def forward(self, obs, eta):
        return euler_sample(self.teacher, self.norm(obs), eta, self.steps).clamp(-1.0, 1.0)


class IQLPolicy(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.norm, self.pi = model.norm, model.pi

    def forward(self, obs):
        return torch.tanh(self.pi(self.norm(obs)))


def graphs(method: str, model) -> dict:
    """name -> (module, input names, input dims, output names)."""
    if method == "epiflow":
        return {
            "policy": (EpiFlowPolicy(model), ["obs", "eta"], [model.obs_dim, model.act_dim], ["action"]),
            "safety_value": (EpiFlowSafety(model), ["obs"], [model.obs_dim], ["v_s"]),
            "epigraph_value": (EpiFlowEpigraph(model), ["obs", "z"], [model.obs_dim, 1], ["v_hat"]),
        }
    if method == "bc":
        return {"policy": (BCPolicy(model), ["obs", "eta"], [model.obs_dim, model.act_dim], ["action"])}
    if method == "iql":
        return {"policy": (IQLPolicy(model), ["obs"], [model.obs_dim], ["action"])}
    raise ValueError(method)


def export_all(method: str, model, out_dir: str, extra_meta: dict | None = None) -> dict:
    """Write NAME_b1.onnx, NAME_dyn.onnx and NAME.json for each graph; check onnxruntime parity."""
    import onnxruntime as ort

    os.makedirs(out_dir, exist_ok=True)
    model = model.to("cpu").eval()
    report = {}
    rng = np.random.default_rng(0)
    for name, (mod, in_names, in_dims, out_names) in graphs(method, model).items():
        mod.eval()
        ex1 = tuple(torch.zeros(1, d) for d in in_dims)
        files = {}
        for tag, dyn in (("b1", None), ("dyn", True)):
            fn = os.path.join(out_dir, f"{name}_{tag}.onnx")
            axes = {n: {0: "batch"} for n in in_names + out_names} if dyn else None
            torch.onnx.export(mod, ex1, fn, opset_version=OPSET, input_names=in_names, output_names=out_names,
                              dynamic_axes=axes, dynamo=False)
            files[tag] = os.path.basename(fn)
        # parity: torch against onnxruntime on 64 random inputs (dynamic file) and 1 input (b1 file)
        xs = [rng.normal(size=(64, d)).astype(np.float32) for d in in_dims]
        with torch.no_grad():
            ref = mod(*[torch.as_tensor(x) for x in xs]).numpy()
        sess = ort.InferenceSession(os.path.join(out_dir, files["dyn"]), providers=["CPUExecutionProvider"])
        got = sess.run(None, dict(zip(in_names, xs)))[0]
        sess1 = ort.InferenceSession(os.path.join(out_dir, files["b1"]), providers=["CPUExecutionProvider"])
        got1 = sess1.run(None, dict(zip(in_names, [x[:1] for x in xs])))[0]
        meta = {
            "graph": name,
            "method": method,
            "opset": OPSET,
            "files": files,
            "inputs": [{"name": n, "shape": ["batch", d], "dtype": "float32"} for n, d in zip(in_names, in_dims)],
            "outputs": [{"name": n, "shape": ["batch", int(ref.shape[1])], "dtype": "float32"} for n in out_names],
            "batch_1_file_shape": "every batch dimension fixed to 1",
            "normalization": {
                "inside_graph": bool(getattr(model.cfg, "normalize_obs", False)),
                "obs_mean": [float(v) for v in getattr(model, "obs_mean", getattr(model.norm, "mean", None))],
                "obs_std": [float(v) for v in getattr(model, "obs_std", getattr(model.norm, "std", None))],
                "formula": "obs_n = (obs - obs_mean) / obs_std",
            },
            "parity_max_abs_diff": {"dyn_batch64": float(np.abs(ref - got).max()),
                                    "b1": float(np.abs(ref[:1] - got1).max())},
        }
        if "eta" in in_names:
            meta["eta"] = "standard normal noise of the flow policy; use zeros for the deterministic action"
        if name == "policy":
            meta["action"] = ("4 floats in [-1, 1]: a0 collective thrust command, a1..a3 body-rate commands "
                              "(x2_gate_env.py: omega = a[1:4] * OMEGA_MAX)")
        if name == "epigraph_value":
            meta["z_range"] = [model.z_min, model.z_max]
        meta.update(extra_meta or {})
        with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
            json.dump(meta, f, indent=1)
        report[name] = meta["parity_max_abs_diff"]
    return report
