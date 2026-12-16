"""Load the AnyFlow 2.0 4-step Wan2.1 student and the Wan2.1 teacher, and time each stage of one generation.

The student follows `inference_wan_t2v` of third_party/AnyFlow/AnyFlow2.0/demo.py (lines 105-121):
the AnyFlow 2.0 transformer class, 128 horizon bases with shift 10, the LoRA (rank 256, alpha 256, modules attn1,
attn2, ffn, proj_out), the flow-map scheduler (shift 10, final_step_size_scale 0.3), 4 steps, guidance 1.0.
One difference: `merge_lora=True` merges the LoRA into the base weights after loading, as the H3 Space does
(Space app.py, `load_merged_transformer`). Then the student and the teacher run the same layer shapes.
The teacher is the diffusers `WanPipeline` of the same base model with its default call arguments
(50 steps, guidance 5.0). Both share the text encoder, the tokenizer and the VAE.
"""

from __future__ import annotations

import hashlib
import inspect
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ANYFLOW_SRC = Path(os.environ.get("ANYFLOW_SRC", REPO / "third_party" / "AnyFlow" / "AnyFlow2.0"))
if str(ANYFLOW_SRC) not in sys.path:
    sys.path.insert(0, str(ANYFLOW_SRC))

from timing import StageTimer  # noqa: E402

# demo.py, inference_wan_t2v
STUDENT_DEFAULTS = dict(height=480, width=832, num_frames=81, num_inference_steps=4, guidance_scale=1.0)
FPS = 16
LORA_RELPATH = "Wan2.1-T2V-14B/AnyFlow2-Wan2.1-T2V-14B-4step.pt"
LORA_TARGETS = ["attn1", "attn2", "ffn", "proj_out"]
PROMPT_FILE = ANYFLOW_SRC / "assets" / "validation" / "wan" / "eval_caption_t2v.json"


def teacher_defaults() -> dict:
    """The default call arguments of diffusers.WanPipeline (read from the installed version, not typed here)."""
    from diffusers import WanPipeline

    params = inspect.signature(WanPipeline.__call__).parameters
    keys = ("height", "width", "num_frames", "num_inference_steps", "guidance_scale")
    return {k: params[k].default for k in keys}


def load_student(model_dir: Path, lora_path: Path, device: str = "cuda", merge_lora: bool = True):
    from peft import LoraConfig, get_peft_model

    from anyflow.models import set_model_attention_backend
    from anyflow.models.transformer_wan_anyflow2_model import WanAnyFlow2Transformer3DModel
    from anyflow.pipelines.pipeline_wan_anyflow2 import WanAnyFlow2Pipeline
    from anyflow.schedulers.scheduling_flowmap_euler_discrete import FlowMapDiscreteScheduler
    from anyflow.utils.lora_util import filter_learnable_module

    transformer = WanAnyFlow2Transformer3DModel.from_pretrained(model_dir, subfolder="transformer", torch_dtype=torch.bfloat16)
    transformer.setup_continuous_basis_model(num_horizon_basis=128, shift=10.0)
    set_model_attention_backend(transformer, "native")
    transformer = get_peft_model(
        transformer,
        LoraConfig(r=256, lora_alpha=256, target_modules=filter_learnable_module(transformer, LORA_TARGETS), lora_dropout=0.0, bias="none"),
        adapter_name="real",
        autocast_adapter_dtype=False,
    )
    state = torch.load(lora_path, map_location="cpu", weights_only=True, mmap=True)["ema"]
    missing, unexpected = transformer.load_state_dict(state, strict=False)
    if unexpected or any("lora_" in key for key in missing):
        raise ValueError(f"LoRA weights do not match the transformer: missing={missing}, unexpected={unexpected}")
    del state
    if merge_lora:
        transformer = transformer.merge_and_unload()
    transformer = transformer.requires_grad_(False).eval()
    pipe = WanAnyFlow2Pipeline.from_pretrained(
        model_dir,
        transformer=transformer,
        scheduler=FlowMapDiscreteScheduler(shift=10.0, final_step_size_scale=0.3, shift_terminal=None),
        torch_dtype=torch.bfloat16,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_teacher(model_dir: Path, student, device: str = "cuda"):
    """WanPipeline with the base transformer; text encoder, tokenizer and VAE are the objects of the student."""
    from diffusers import WanPipeline, WanTransformer3DModel

    transformer = WanTransformer3DModel.from_pretrained(model_dir, subfolder="transformer", torch_dtype=torch.bfloat16)
    transformer.set_attention_backend("native")
    transformer = transformer.requires_grad_(False).eval()
    pipe = WanPipeline.from_pretrained(
        model_dir,
        transformer=transformer,
        text_encoder=student.text_encoder,
        tokenizer=student.tokenizer,
        vae=student.vae,
        torch_dtype=torch.bfloat16,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


@contextmanager
def instrument(pipe, timer: StageTimer):
    """Time text encoding, each transformer call (one NFE), VAE decoding and post-processing of `pipe`."""
    original_encode = pipe.encode_prompt
    original_decode = pipe.vae.decode
    original_post = pipe.video_processor.postprocess_video
    starts: list[float] = []

    def encode_prompt(*args, **kwargs):
        with timer.stage("text_encoding"):
            return original_encode(*args, **kwargs)

    def decode(*args, **kwargs):
        with timer.stage("vae_decode"):
            return original_decode(*args, **kwargs)

    def postprocess(*args, **kwargs):
        with timer.stage("postprocess"):
            return original_post(*args, **kwargs)

    def pre_hook(_module, _inputs):
        timer.sync()
        starts.append(_clock())

    def post_hook(_module, _inputs, _output):
        timer.sync()
        timer.add("sampling_step", _clock() - starts.pop(), timer.count("sampling_step"))

    pipe.encode_prompt = encode_prompt
    pipe.vae.decode = decode
    pipe.video_processor.postprocess_video = postprocess
    handles = [pipe.transformer.register_forward_pre_hook(pre_hook), pipe.transformer.register_forward_hook(post_hook)]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
        del pipe.encode_prompt
        del pipe.vae.decode
        del pipe.video_processor.postprocess_video


def _clock() -> float:
    import time

    return time.perf_counter()


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def generate(pipe, prompt: str, seed: int, timer: StageTimer, **call_kwargs) -> np.ndarray:
    """One video as float frames (T, H, W, 3) in [0, 1]. The noise comes from a CPU generator, as in demo.py."""
    return generate_batch(pipe, [prompt], [seed], timer, **call_kwargs)[0]


def generate_batch(pipe, prompts: list[str], seeds: list[int], timer: StageTimer, **call_kwargs) -> list[np.ndarray]:
    """Several videos in one pipeline call. Each video has its own CPU generator, so its noise equals a batch-1 run."""
    if len(prompts) != len(seeds) or not prompts:
        raise ValueError("prompts and seeds must have the same, nonzero length")
    generators = [torch.Generator("cpu").manual_seed(seed) for seed in seeds]
    with instrument(pipe, timer):
        frames = pipe(prompt=list(prompts), generator=generators, **call_kwargs).frames
    return [np.asarray(f) for f in frames]


def frames_sha256(frames: np.ndarray) -> str:
    """Hash of the 8-bit frames: equal hashes mean equal videos before the MP4 encoder."""
    return hashlib.sha256(np.ascontiguousarray((np.clip(frames, 0, 1) * 255).round().astype(np.uint8)).tobytes()).hexdigest()


def write_video(frames: np.ndarray, path: Path, timer: StageTimer, fps: int = FPS) -> None:
    from anyflow.utils.vis_util import encode_video

    with timer.stage("video_write"):
        encode_video(frames, fps=fps, output_path=str(path))
    Path(f"{path}.lock").unlink(missing_ok=True)  # encode_video leaves its file lock behind


def memory_snapshot() -> dict:
    """GPU memory of this process in MiB: now and the peak since the last reset."""
    mib = 1024 * 1024
    return {
        "allocated_mib": torch.cuda.memory_allocated() / mib,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / mib,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / mib,
        "device_total_mib": torch.cuda.get_device_properties(0).total_memory / mib,
    }


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()
