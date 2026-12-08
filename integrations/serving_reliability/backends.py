"""Model backends for the server. Each backend loads one model and answers batches.

Interface (duck typed):
  load()            reads the weights; can take minutes for a large model
  warmup()          runs the model once, so the first client request is not slow
  decode(body)      request body (bytes) -> one model input; raises ValueError for a bad body
  infer(items)      list of model inputs -> list of answers (bytes), same order
  info()            dict for the /info endpoint

Backends:
  numpy   the SO-101 vision actor in NumPy (policy_net.py). No PyTorch. CPU.
  torch   the same actor as a torch module, on "cpu" or "cuda".
  openpi  an openpi policy (for example pi05_libero) in the openpi environment. One request for each call.
"""

import io
import time

import numpy as np

from . import policy_net


class NumpyPolicyBackend:
    name = "numpy"
    content = "float32[801] -> float32[6]"

    def __init__(self, weights=None, seed=0, load_delay_s=0.0, **_):
        self.weights_path, self.seed, self.load_delay_s = weights, seed, load_delay_s
        self.weights = None

    def load(self):
        if self.load_delay_s > 0:  # stands for a model that loads slowly; used by tests
            time.sleep(self.load_delay_s)
        self.weights = (policy_net.load_weights(self.weights_path) if self.weights_path
                        else policy_net.random_weights(self.seed))

    def warmup(self):
        self.infer([np.zeros(policy_net.OBS_DIM, dtype=np.float32)])

    def decode(self, body):
        if len(body) != policy_net.OBS_DIM * 4:
            raise ValueError(f"body must hold {policy_net.OBS_DIM} float32 values")
        return np.frombuffer(body, dtype="<f4")

    def infer(self, items):
        actions = policy_net.forward(self.weights, np.stack(items))
        return [row.tobytes() for row in actions]

    def info(self):
        return {"backend": self.name, "model": "SO101PickCubeVision actor", "device": "cpu",
                "parameters": policy_net.parameter_count(self.weights) if self.weights else None,
                "content": self.content, "weights": "file" if self.weights_path else f"random seed {self.seed}"}


def build_torch_actor(weights):
    """The actor of policy_net.py as a torch module with the given weights."""
    import torch
    from torch import nn

    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            layers, channels, size = [], policy_net.IMAGE_SHAPE[0], policy_net.IMAGE_SHAPE[1]
            for out, k, s in policy_net.CONVS:
                pad = policy_net.conv_padding(size, k, s)
                layers += [nn.Conv2d(channels, out, k, stride=s, padding=pad), nn.ELU()]
                size, channels = (size + 2 * pad - k) // s + 1, out
            self.cnn = nn.Sequential(*layers, nn.Flatten())
            layers, width = [], policy_net.STATE_DIM + channels * size * size
            for out in policy_net.HIDDEN:
                layers += [nn.Linear(width, out), nn.ELU()]
                width = out
            self.mlp = nn.Sequential(*layers, nn.Linear(width, policy_net.ACTION_DIM))
            self.register_buffer("mean", torch.zeros(policy_net.STATE_DIM))
            self.register_buffer("std", torch.ones(policy_net.STATE_DIM))

        def forward(self, obs):
            state = (obs[:, :policy_net.STATE_DIM] - self.mean) / (self.std + policy_net.NORM_EPS)
            image = obs[:, policy_net.STATE_DIM:].reshape(-1, *policy_net.IMAGE_SHAPE)
            return self.mlp(torch.cat((state, self.cnn(image)), dim=1))

    actor = Actor()
    with torch.no_grad():
        actor.mean.copy_(torch.from_numpy(weights["norm_mean"]))
        actor.std.copy_(torch.from_numpy(weights["norm_std"]))
        convs = [m for m in actor.cnn if isinstance(m, nn.Conv2d)]
        linears = [m for m in actor.mlp if isinstance(m, nn.Linear)]
        for i, m in enumerate(convs):
            m.weight.copy_(torch.from_numpy(weights[f"conv{i}_w"]))
            m.bias.copy_(torch.from_numpy(weights[f"conv{i}_b"]))
        for i, m in enumerate(linears):
            m.weight.copy_(torch.from_numpy(weights[f"fc{i}_w"]))
            m.bias.copy_(torch.from_numpy(weights[f"fc{i}_b"]))
    return actor.eval()


class TorchPolicyBackend(NumpyPolicyBackend):
    name = "torch"

    def __init__(self, weights=None, seed=0, device="cpu", threads=0, max_batch=64, **_):
        super().__init__(weights=weights, seed=seed)
        self.device_name, self.threads, self.max_batch = device, threads, max_batch
        self.actor = self.torch = self.device = None

    def load(self):
        import torch

        super().load()
        if self.threads > 0:
            torch.set_num_threads(self.threads)
        self.torch, self.device = torch, torch.device(self.device_name)
        self.actor = build_torch_actor(self.weights).to(self.device)

    def warmup(self):
        zero = np.zeros(policy_net.OBS_DIM, dtype=np.float32)
        size = 1
        while size <= max(self.max_batch, 1):  # each batch size once: cuDNN picks its algorithm on first use
            self.infer([zero] * size)
            size *= 2
        self.infer([zero] * self.max_batch)

    def infer(self, items):
        torch = self.torch
        with torch.inference_mode():
            batch = torch.from_numpy(np.stack(items)).to(self.device)
            actions = self.actor(batch).cpu().numpy()
        return [row.tobytes() for row in actions]

    def info(self):
        out = super().info()
        out["device"] = self.device_name
        if self.torch is not None and self.device.type == "cuda":
            out["gpu"] = self.torch.cuda.get_device_name(0)
        return out


OPENPI_KEYS = {"image": "observation/image", "wrist_image": "observation/wrist_image", "state": "observation/state"}


def encode_openpi_observation(image, wrist_image, state, prompt):
    """Client side: one LIBERO observation as the bytes of an uncompressed .npz file."""
    buffer = io.BytesIO()
    np.savez(buffer, image=image, wrist_image=wrist_image, state=state, prompt=np.array(prompt))
    return buffer.getvalue()


class OpenpiBackend:
    """An openpi policy. Makes the calls of openpi scripts/serve_policy.py (create_trained_policy, infer)."""

    name = "openpi"
    content = "npz(image uint8[224,224,3], wrist_image uint8[224,224,3], state float32[8], prompt) -> float32[H,7]"

    def __init__(self, config="pi05_libero", checkpoint=None, **_):
        self.config, self.checkpoint = config, checkpoint
        self.policy, self.shape = None, None

    def load(self):
        from openpi.policies import policy_config
        from openpi.training import config as openpi_config

        self.policy = policy_config.create_trained_policy(openpi_config.get_config(self.config), self.checkpoint)

    def example(self):
        rng = np.random.default_rng(0)
        return {"observation/image": rng.integers(0, 255, (224, 224, 3), dtype=np.uint8),
                "observation/wrist_image": rng.integers(0, 255, (224, 224, 3), dtype=np.uint8),
                "observation/state": rng.normal(size=8).astype(np.float32),
                "prompt": "put the bowl on the plate"}

    def warmup(self):
        for _ in range(2):  # the first call compiles the model
            self.infer([self.example()])

    def decode(self, body):
        try:
            with np.load(io.BytesIO(body), allow_pickle=False) as data:
                obs = {key: data[name] for name, key in OPENPI_KEYS.items()}
                obs["prompt"] = str(data["prompt"])
        except Exception as error:
            raise ValueError(f"bad observation: {error}") from error
        return obs

    def infer(self, items):
        answers = []
        for obs in items:
            actions = np.asarray(self.policy.infer(obs)["actions"], dtype=np.float32)
            self.shape = actions.shape
            answers.append(actions.tobytes())
        return answers

    def info(self):
        return {"backend": self.name, "model": self.config, "device": "cuda", "content": self.content,
                "action_shape": list(self.shape) if self.shape else None}


BACKENDS = {"numpy": NumpyPolicyBackend, "torch": TorchPolicyBackend, "openpi": OpenpiBackend}


def make_backend(name, **options):
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name}; choose from {sorted(BACKENDS)}")
    return BACKENDS[name](**options)
