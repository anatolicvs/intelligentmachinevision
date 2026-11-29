"""Check the cosmos-framework environment on one GPU node (ours).

Plain words: an installed package is no proof. A wheel can install and then fail when Python loads
it, or when the GPU runs its first kernel. This tool does the checks of
``third_party/cosmos-framework/docs/setup.md:271-305`` and adds the compiled attention packages.

    python integrations/cosmos3/env_check.py --video SAMPLE.mp4 --json OUT.json

| Check | What it proves |
|---|---|
| ``gpu`` | torch starts CUDA and runs one operation on the GPU (setup.md:281-284) |
| ``imports`` | each compiled wheel loads on this node (glibc, CUDA libraries) |
| ``backends`` | the attention backends that the framework selects for this GPU |
| ``attention`` | one attention call on the GPU gives the result of the PyTorch reference |
| ``video`` | torchcodec decodes one frame with the FFmpeg libraries (setup.md:295-305) |
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
import time
from pathlib import Path

COMPILED_MODULES = ("torch", "torchvision", "cv2", "flash_attn", "flash_attn_3_nv", "natten", "transformer_engine",
                    "torchao", "triton", "av", "mujoco", "lerobot", "openpi_client")


def try_import(name: str) -> dict:
    """Import one module. Return its version, or the first line of the error."""
    start = time.perf_counter()
    try:
        module = importlib.import_module(name)
    except Exception as error:  # an ImportError, or an OSError of the dynamic loader
        return {"module": name, "ok": False, "error": f"{type(error).__name__}: {str(error).splitlines()[0][:300]}"}
    return {"module": name, "ok": True, "version": str(getattr(module, "__version__", "")), "seconds": round(time.perf_counter() - start, 2)}


def gpu_check() -> dict:
    """The GPU part of docs/setup.md: start CUDA, run one operation, wait for it."""
    import torch

    result = {"torch": torch.__version__, "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    if not result["cuda_available"]:
        return result
    torch.cuda.init()
    value = torch.ones(1, device="cuda").add_(1)
    torch.cuda.synchronize()
    major, minor = torch.cuda.get_device_capability()
    result.update(
        gpu=torch.cuda.get_device_name(), compute_capability=major * 10 + minor, gpu_count=torch.cuda.device_count(),
        memory_gb=round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), one_plus_one=float(value.item()),
    )
    return result


def backend_check() -> dict:
    """Ask the framework which attention backends it uses for this GPU."""
    from cosmos_framework.model.attention.backends import get_backend_list
    from cosmos_framework.model.attention.utils import get_arch_tag

    arch = get_arch_tag()
    return {"arch_tag": arch, "backends": get_backend_list(arch)}


def attention_check() -> dict:
    """Run the attention front end of the framework on the GPU and compare it with PyTorch."""
    import torch
    import torch.nn.functional as F

    from cosmos_framework.model.attention.frontend import attention

    torch.manual_seed(0)
    query, key, value = (torch.randn(2, 64, 8, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3))  # [B,S,H,D]
    start = time.perf_counter()
    output = attention(query, key, value)
    torch.cuda.synchronize()
    reference = F.scaled_dot_product_attention(query.transpose(1, 2).float(), key.transpose(1, 2).float(), value.transpose(1, 2).float())
    difference = (output.float() - reference.transpose(1, 2)).abs().max().item()
    return {"shape": list(output.shape), "max_abs_difference_to_pytorch": round(difference, 5), "seconds": round(time.perf_counter() - start, 2)}


def video_check(path: Path) -> dict:
    """Decode the first frame of a video with torchcodec, loaded the way the framework loads it."""
    from cosmos_framework.utils.generator.torchcodec_dependencies import load_torchcodec

    codec = load_torchcodec()
    decoder = codec.decoders.VideoDecoder(str(path), device="cpu")
    frame = decoder[0]
    return {"torchcodec": codec.__version__, "frames": len(decoder), "first_frame_shape": list(frame.shape)}


def run_step(name: str, function, *args) -> dict:
    """Run one check and catch its error, so that the next checks still run."""
    try:
        return {"check": name, "ok": True, **function(*args)}
    except Exception as error:
        return {"check": name, "ok": False, "error": f"{type(error).__name__}: {str(error).splitlines()[0][:300]}"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--video", type=Path, default=None, help="a video file for the torchcodec check")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    report = {"host": platform.node(), "python": platform.python_version(), "glibc": platform.libc_ver()[1]}
    report["imports"] = [try_import(name) for name in COMPILED_MODULES]
    steps = [run_step("gpu", gpu_check), run_step("backends", backend_check), run_step("attention", attention_check)]
    if args.video is not None:
        steps.append(run_step("video", video_check, args.video))
    report["checks"] = steps

    for row in report["imports"]:
        print(f"[env_check] import {row['module']:20s} {'ok  ' + row.get('version', '') if row['ok'] else 'FAILED ' + row['error']}")
    for row in steps:
        detail = {key: value for key, value in row.items() if key not in ("check", "ok")}
        print(f"[env_check] {row['check']:10s} {'ok' if row['ok'] else 'FAILED'} {detail}")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    failed = [row for row in report["imports"] + steps if not row["ok"]]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
