# SPDX-License-Identifier: Apache-2.0
"""Two faster forms of the denoising network: 16-bit numbers in PyTorch, and a TensorRT engine.

An engine fits one GPU type and one TensorRT version, so the file name holds the GPU.
"""
import copy
import pathlib

import torch

INPUTS = ("x", "timestep", "global_cond")
MAX_BATCH = 64


class ToHalf(torch.nn.Module):
    def forward(self, x):
        return x.half()


class HalfPrecision(torch.nn.Module):
    """The network computes with 16 bits; its inputs and its output keep 32 bits. The sine and cosine of the time step
    also keep 32 bits."""
    def __init__(self, unet: torch.nn.Module):
        super().__init__()
        self.unet = copy.deepcopy(unet).half()
        self.unet.diffusion_step_encoder = torch.nn.Sequential(self.unet.diffusion_step_encoder.float(), ToHalf())

    def forward(self, x, timestep, global_cond):
        return self.unet(x.half(), timestep, global_cond.half()).float()


def export(unet: torch.nn.Module, condition: int, file: pathlib.Path) -> None:
    """Write the network as an ONNX file with a free batch size."""
    n = 2
    example = (torch.randn(n, 16, 2).cuda(), torch.zeros(n).cuda(), torch.randn(n, condition).cuda())
    batch = torch.export.Dim("batch", min=1, max=MAX_BATCH)
    torch.onnx.export(HalfPrecision(unet).eval(), example, str(file), dynamo=True, input_names=list(INPUTS), output_names=["out"],
                      dynamic_shapes=({0: batch}, {0: batch}, {0: batch}), external_data=False, verbose=False)


def build(onnx: pathlib.Path, file: pathlib.Path, condition: int) -> None:
    import tensorrt as trt
    log = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(log)
    network = builder.create_network(int(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)))
    parser = trt.OnnxParser(network, log)
    if not parser.parse_from_file(str(onnx)):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)][:3])
    config, profile = builder.create_builder_config(), builder.create_optimization_profile()
    for name, shape in zip(INPUTS, ((16, 2), (), (condition,))):
        profile.set_shape(name, (1, *shape), (16, *shape), (MAX_BATCH, *shape))
    config.add_optimization_profile(profile)
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError(f"TensorRT built no engine from {onnx}")
    file.write_bytes(bytes(blob))


class Engine(torch.nn.Module):
    """Takes the place of the PyTorch network inside the policy."""
    def __init__(self, file: pathlib.Path):
        super().__init__()
        import tensorrt as trt
        self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(file.read_bytes())
        self.context = self.engine.create_execution_context()

    def forward(self, x: torch.Tensor, timestep: torch.Tensor, global_cond: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        given = [x.contiguous(), timestep.float().contiguous(), global_cond.contiguous()]
        for name, tensor in zip(INPUTS, given):
            self.context.set_input_shape(name, tuple(tensor.shape))
            self.context.set_tensor_address(name, tensor.data_ptr())
        self.context.set_tensor_address("out", out.data_ptr())
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT did not run the network")
        self.given = given                      # the GPU still reads them after this function returns
        return out


def engine(unet: torch.nn.Module, folder: str) -> Engine:
    """The engine for this GPU. The first call for a GPU type builds it in about a minute and keeps it beside the model."""
    file = pathlib.Path(folder) / f"unet-{torch.cuda.get_device_name().replace(' ', '-')}.engine"
    if not file.exists():
        condition = unet.down_modules[0][0].cond_encoder[1].in_features - unet.config.diffusion_step_embed_dim
        onnx, part = file.with_suffix(".onnx"), file.with_suffix(".part")
        export(unet, condition, onnx)
        build(onnx, part, condition)
        onnx.unlink()
        part.rename(file)
    return Engine(file)
