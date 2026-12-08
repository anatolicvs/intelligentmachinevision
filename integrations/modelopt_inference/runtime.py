"""One entry point to load a saved policy and run it: `load(path)` and `policy.predict(obs)`.

    from integrations.modelopt_inference import runtime
    policy = runtime.load("artifacts/rp1_flat/policy_int8.onnx", device="cuda")
    action = policy.predict(obs)        # obs (D,) -> action (A,), or (B, D) -> (B, A)

`load` reads the kind of the file from its content:

  *.onnx            ONNX Runtime (device "cpu" or "cuda")
  *.engine          TensorRT engine made by `build_engine` (GPU only)
  ModelOpt save     the file of `mto.save`: ModelOpt state and weights (needs nvidia-modelopt)
  rsl_rl checkpoint the training checkpoint: the baseline in full precision

Each `predict` call takes a NumPy array on the host and returns one. So the time of a
call is the time that a control loop sees, with the copies to and from the GPU.

Command line, from the repository root:
    python -m integrations.modelopt_inference.runtime ARTIFACT [--model NAME] [--device cuda] [--obs FILE.npz]
"""

import argparse
import json
import pathlib
import time

import numpy as np

MANIFEST = "manifest.json"


class Policy:
    """Base class: one loaded policy."""

    kind = "policy"

    def __init__(self, obs_dim, action_dim, device):
        self.obs_dim, self.action_dim, self.device = obs_dim, action_dim, device

    def _batch(self, obs):
        obs = np.ascontiguousarray(obs, dtype=np.float32)
        single = obs.ndim == 1
        obs = obs[None] if single else obs
        if obs.ndim != 2 or obs.shape[1] != self.obs_dim:
            raise ValueError(f"expected an observation of size {self.obs_dim}, got the shape {obs.shape}")
        return obs, single

    def predict(self, obs):
        """obs (D,) or (B, D) float32 -> action (A,) or (B, A) float32."""
        obs, single = self._batch(obs)
        action = self._run(obs)
        return action[0] if single else action

    def _run(self, obs):
        raise NotImplementedError

    def close(self):
        pass


class TorchPolicy(Policy):
    """A PyTorch module: the baseline, or a model that ModelOpt restored (simulated quantization)."""

    kind = "torch"

    def __init__(self, model, device="cpu"):
        import torch

        self._torch = torch
        self.model = model.to(device).eval()
        super().__init__(model.obs_dim, model.action_dim, device)

    def _run(self, obs):
        torch = self._torch
        with torch.inference_mode():
            return self.model(torch.from_numpy(obs).to(self.device)).float().cpu().numpy()


class OnnxPolicy(Policy):
    """An ONNX file in ONNX Runtime. The session must run on the device that the caller asked for."""

    kind = "onnxruntime"

    def __init__(self, path, device="cpu", threads=1):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3
        if device == "cpu":
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            providers = ["CPUExecutionProvider"]
        elif device == "cuda":
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()  # the CUDA libraries of the Python environment
            providers = ["CUDAExecutionProvider"]
        else:
            raise ValueError(f"unknown device: {device}")
        self.session = ort.InferenceSession(str(path), options, providers=providers)
        if self.session.get_providers()[0] != providers[0]:
            raise RuntimeError(f"ONNX Runtime did not start {providers[0]}: it gives {self.session.get_providers()}")
        node_in, node_out = self.session.get_inputs()[0], self.session.get_outputs()[0]
        self._in, self._out = node_in.name, node_out.name
        super().__init__(int(node_in.shape[-1]), int(node_out.shape[-1]), device)

    def _run(self, obs):
        return self.session.run([self._out], {self._in: obs})[0]


def build_engine(onnx_path, engine_path, max_batch=1024):
    """Builds a TensorRT engine from an ONNX file and writes it. Returns a report (a dict).

    The network is strongly typed: each layer keeps the data type that the ONNX graph
    gives it. So a graph with QuantizeLinear and DequantizeLinear nodes gives INT8
    layers, and TensorRT reads the scales from these nodes (explicit quantization).
    Checked with TensorRT 11.5, which has no FP16 or INT8 builder flag.
    """
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT cannot read {onnx_path}: {errors}")
    config = builder.create_builder_config()
    tensor = network.get_input(0)
    width = tuple(tensor.shape)[1:]
    profile = builder.create_optimization_profile()
    profile.set_shape(tensor.name, (1, *width), (1, *width), (max_batch, *width))
    config.add_optimization_profile(profile)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    start = time.perf_counter()
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError(f"TensorRT did not build an engine from {onnx_path}")
    seconds = time.perf_counter() - start
    pathlib.Path(engine_path).write_bytes(bytes(blob))
    report = {"tensorrt": trt.__version__, "bytes": pathlib.Path(engine_path).stat().st_size,
              "build_seconds": round(seconds, 2), "max_batch": max_batch}
    try:  # the layer list is extra information; the engine file is the product
        engine = trt.Runtime(logger).deserialize_cuda_engine(bytes(blob))
        text = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
        layers = json.loads(text).get("Layers", [])
        report["layers"] = len(layers)
        report["layers_with_int8"] = sum(1 for layer in layers if "int8" in json.dumps(layer).lower())
        report["layer_names"] = [layer.get("Name", "") if isinstance(layer, dict) else str(layer) for layer in layers][:24]
    except Exception as error:
        report["inspector_error"] = f"{type(error).__name__}: {error}"
    return report


class TensorRtPolicy(Policy):
    """A TensorRT engine. PyTorch holds the input and output memory on the GPU."""

    kind = "tensorrt"

    def __init__(self, path):
        import tensorrt as trt
        import torch

        self._torch = torch
        self._logger = trt.Logger(trt.Logger.ERROR)
        self.engine = trt.Runtime(self._logger).deserialize_cuda_engine(pathlib.Path(path).read_bytes())
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self._in = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self._out = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        super().__init__(int(self.engine.get_tensor_shape(self._in)[-1]),
                         int(self.engine.get_tensor_shape(self._out)[-1]), "cuda")
        self._buffers = {}

    def _run(self, obs):
        torch = self._torch
        x = torch.from_numpy(obs).cuda()
        batch = x.shape[0]
        if batch not in self._buffers:
            self._buffers = {batch: torch.empty((batch, self.action_dim), dtype=torch.float32, device="cuda")}
        out = self._buffers[batch]
        self.context.set_input_shape(self._in, tuple(x.shape))
        self.context.set_tensor_address(self._in, x.data_ptr())
        self.context.set_tensor_address(self._out, out.data_ptr())
        stream = torch.cuda.current_stream()
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT did not run the engine")
        stream.synchronize()
        return out.cpu().numpy()


def _spec(path, model):
    from . import policies

    if model is None:
        manifest = pathlib.Path(path).parent / MANIFEST
        if manifest.exists():
            model = json.loads(manifest.read_text()).get("model")
    if model not in policies.SPECS:
        raise ValueError(f"give the model name with model=... or a {MANIFEST} beside the file; known: {sorted(policies.SPECS)}")
    return policies.SPECS[model]


def load(path, model=None, device="cpu"):
    """Loads one saved policy. See the module text for the kinds of file.

    model   name of the policy in `policies.SPECS`. Only PyTorch files need it: ModelOpt
            restores into the original architecture, so the loader must build that first.
    device  "cpu" or "cuda"
    """
    path = pathlib.Path(path)
    if path.suffix == ".onnx":
        return OnnxPolicy(path, device)
    if path.suffix == ".engine":
        return TensorRtPolicy(path)
    import torch

    from . import optimize, policies

    content = torch.load(path, map_location="cpu", weights_only=False)
    spec = _spec(path, model)
    if isinstance(content, dict) and {"modelopt_state", "model_state_dict"} <= set(content):
        return TorchPolicy(optimize.restore_full(spec.build(), path), device)
    if isinstance(content, dict) and "actor_state_dict" in content:
        return TorchPolicy(policies.load_baseline(spec, path), device)
    raise ValueError(f"{path}: not a ModelOpt save and not a training checkpoint")


def load_split(state_path, weights_path, model, device="cpu"):
    """Loads a policy that was saved as two files: the ModelOpt state and the weights."""
    from . import optimize, policies

    return TorchPolicy(optimize.restore_split(policies.SPECS[model].build(), state_path, weights_path), device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("artifact", type=pathlib.Path)
    parser.add_argument("--model", default=None, help="policy name; only PyTorch files need it")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--obs", type=pathlib.Path, default=None,
                        help=".npy with observations, or .npz with the key heldout_obs; default: one zero observation")
    parser.add_argument("--rows", type=int, default=4, help="number of observations to run")
    args = parser.parse_args(argv)

    policy = load(args.artifact, args.model, args.device)
    if args.obs is None:
        obs = np.zeros((1, policy.obs_dim), dtype=np.float32)
    else:
        data = np.load(args.obs)
        obs = (data["heldout_obs"] if hasattr(data, "files") else data)[: args.rows]
    policy.predict(obs)  # the first call builds the session
    start = time.perf_counter()
    actions = policy.predict(obs)
    elapsed = time.perf_counter() - start
    print(json.dumps({"artifact": args.artifact.name, "runtime": policy.kind, "device": policy.device,
                      "obs_dim": policy.obs_dim, "action_dim": policy.action_dim, "rows": int(len(obs)),
                      "milliseconds": round(elapsed * 1e3, 4),
                      "actions": np.round(actions.astype(np.float64), 5).tolist()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
