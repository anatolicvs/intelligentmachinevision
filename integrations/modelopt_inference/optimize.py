"""Optimize, save, restore and export a policy with NVIDIA Model Optimizer (ModelOpt).

Each function is one step of the guide "Saving & Restoring"
(https://nvidia.github.io/Model-Optimizer/guides/2_save_load.html). Checked with
nvidia-modelopt 0.48.0. ModelOpt is imported inside the functions, so the rest of
the package works without it.

    model = quantize(model, calib_obs)            # the ModelOpt change
    save_full(model, "policy.modelopt.pth")       # state and weights in one file
    model = restore_full(fresh_model, "policy.modelopt.pth")

    save_split(model, "modelopt_state.pth", "weights.pth")   # two files
    model = restore_split(fresh_model, "modelopt_state.pth", "weights.pth")
"""

import copy
import pathlib

import torch

# Recipe name -> how to change the base config. "int8" is the config that deploys as INT8.
RECIPES = {
    "int8": "INT8 weights for each output channel, INT8 inputs for each layer, max calibration",
    "int8_fp_first_input": "as int8, but the first layer reads its input in full precision",
    "int8_weights_only": "INT8 weights, inputs in full precision",
}


def recipe_config(recipe, model=None):
    """The ModelOpt quantization config of one recipe. A new dict for each call."""
    import modelopt.torch.quantization as mtq

    if recipe not in RECIPES:
        raise ValueError(f"unknown recipe: {recipe}")
    config = copy.deepcopy(mtq.INT8_DEFAULT_CFG)
    if recipe == "int8_fp_first_input":
        first = first_quantized_layer(model)
        config["quant_cfg"].append({"quantizer_name": f"*{first}.input_quantizer", "enable": False})
    elif recipe == "int8_weights_only":
        config["quant_cfg"].append({"quantizer_name": "*input_quantizer", "enable": False})
    return config


def first_quantized_layer(model):
    """Name of the first Linear or Conv2d layer.

    The order is the order in which the model registers its layers. For the two actors
    of `policies.py` this is the order of the forward pass.
    """
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
            return name
    raise ValueError("the model has no layer to quantize")


def forward_loop(calib_obs, batch=512):
    """The calibration loop of the guide: it sends real observations through the model."""
    calib_obs = torch.as_tensor(calib_obs, dtype=torch.float32)

    def loop(model):
        device = next(model.parameters()).device
        with torch.no_grad():
            for start in range(0, len(calib_obs), batch):
                model(calib_obs[start : start + batch].to(device))

    return loop


def quantize(model, calib_obs, recipe="int8"):
    """Post-training quantization. Returns the same model object with quantizer modules inside.

    ModelOpt simulates the low precision in PyTorch ("fake quantization"). The weights
    stay float32. The speed comes later, from the exported model in a deployment runtime.
    """
    import modelopt.torch.quantization as mtq

    return mtq.quantize(model, recipe_config(recipe, model), forward_loop(calib_obs)).eval()


def quantizer_count(model):
    """Number of quantizers that are active."""
    from modelopt.torch.quantization.nn import TensorQuantizer

    return sum(1 for m in model.modules() if isinstance(m, TensorQuantizer) and m.is_enabled)


def save_full(model, path):
    """ModelOpt state and weights in one file (keys `modelopt_state` and `model_state_dict`)."""
    import modelopt.torch.opt as mto

    mto.save(model, str(path))


def restore_full(fresh_model, path):
    """Rebuilds the optimized model from a file of `save_full`. `fresh_model` is the original architecture."""
    import modelopt.torch.opt as mto

    return mto.restore(fresh_model, str(path)).eval()


def save_split(model, state_path, weights_path):
    """The ModelOpt state in one file and the weights in a second file, saved with plain torch.save."""
    import modelopt.torch.opt as mto

    torch.save(mto.modelopt_state(model), str(state_path))
    torch.save(model.state_dict(), str(weights_path))


def restore_split(fresh_model, state_path, weights_path):
    """First the architecture from the ModelOpt state, then the weights. This order is necessary.

    The state adds the quantizer modules. Only then does the model have a place for
    the quantizer scales (`..._quantizer._amax`) that the weight file holds.
    """
    import modelopt.torch.opt as mto

    model = mto.restore_from_modelopt_state(fresh_model, modelopt_state_path=str(state_path))
    model.load_state_dict(torch.load(str(weights_path), map_location="cpu", weights_only=True), strict=True)
    return model.eval()


def export_onnx(model, sample_obs, path, int8_weights=False):
    """Writes one ONNX file with a free batch size. Returns the path.

    The export goes through the ModelOpt helper `get_onnx_bytes_and_metadata`. For each
    active quantizer the file gets a QuantizeLinear and a DequantizeLinear node (Q/DQ).
    int8_weights=True keeps the weights as INT8 numbers with only a DequantizeLinear node.
    Then the file is about four times smaller, and the numbers are the same.

    The helper uses the TorchScript exporter here (`dynamo_export=False`). With PyTorch 2.15
    and ModelOpt 0.48.0 the Dynamo exporter stops at a data-dependent branch in the quantizer.
    """
    import shutil
    import tempfile

    from modelopt.torch._deploy.utils import OnnxBytes, get_onnx_bytes_and_metadata

    path = pathlib.Path(path)
    sample = torch.as_tensor(sample_obs, dtype=torch.float32)[:1].to(next(model.parameters()).device)
    data, _ = get_onnx_bytes_and_metadata(
        model, (sample,), model_name=path.stem, dynamic_axes={"obs": {0: "batch"}, "out": {0: "batch"}},
        dynamo_export=False, dq_only=int8_weights)
    with tempfile.TemporaryDirectory() as tmp:  # write_to_disk deletes its target directory first
        target = pathlib.Path(tmp) / "onnx"
        OnnxBytes.from_bytes(data).write_to_disk(str(target))
        files = sorted(target.iterdir())
        if len(files) != 1:
            raise RuntimeError(f"expected one ONNX file, got {[f.name for f in files]}")
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(files[0]), str(path))
    return path


def onnx_summary(path):
    """Node counts and tensor types of an ONNX file."""
    import collections

    import onnx

    graph = onnx.load(str(path)).graph
    return {"nodes": dict(sorted(collections.Counter(n.op_type for n in graph.node).items())),
            "initializer_types": dict(sorted(collections.Counter(
                onnx.TensorProto.DataType.Name(i.data_type) for i in graph.initializer).items()))}
