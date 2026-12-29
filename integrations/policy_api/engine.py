# SPDX-License-Identifier: Apache-2.0
"""vLLM helpers shared by labeling, evaluation and serving: prompt, request, sampling, engine settings.

One function builds the prompt text from the chat template of the model's processor, so the offline engine
(labeling, evaluation) and the served engine (serve.py) send the same tokens for the same clip.
"""

from __future__ import annotations

import functools
import io
import os
import pathlib

from integrations.policy_api import pins, schema

MAX_TOKENS = 192          # a compact answer has about 70 to 100 tokens (Qwen writes one token per digit)


def cap_gpu_memory() -> None:
    """$POLICY_API_MEM_FRACTION caps the PyTorch memory of this process on its GPU (a run inside another job)."""
    frac = os.environ.get("POLICY_API_MEM_FRACTION")
    if frac:
        import torch

        torch.cuda.set_per_process_memory_fraction(float(frac))


def model_path(key: str) -> pathlib.Path:
    """$POLICY_API_TEACHER_DIR (or _STUDENT_, _FLORENCE_) names a copy on a node-local disk; default MODEL_DIR/key."""
    return pathlib.Path(os.environ.get(f"POLICY_API_{key.upper()}_DIR") or pins.MODEL_DIR / key)


@functools.lru_cache(maxsize=4)
def processor(model_dir: str):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(model_dir)


@functools.lru_cache(maxsize=16)
def chat_prompt(proc, machine: str, n_images: int = 2) -> str:
    """The chat prompt with image placeholders. enable_thinking=False turns off the thinking block of
    Qwen3.5; the Qwen3-VL template has no such switch and ignores the argument."""
    return proc.apply_chat_template(schema.messages(machine, n_images), tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)


def prompt_text(model_dir: str, machine: str, n_images: int = 2) -> str:
    return chat_prompt(processor(str(model_dir)), machine, n_images)


def load_image(data: bytes | str | pathlib.Path, size: tuple[int, int] | None):
    from PIL import Image

    im = Image.open(io.BytesIO(data) if isinstance(data, bytes) else data).convert("RGB")
    if size is not None and im.size != tuple(size):
        im = im.resize(size, Image.BILINEAR)
    return im


def request(model_dir: str, machine: str, images: list) -> dict:
    """One vLLM prompt: the text and the PIL images of one clip (older frame first)."""
    return {"prompt": prompt_text(model_dir, machine, len(images)), "multi_modal_data": {"image": images}}


def sampling(machine: str, max_tokens: int = MAX_TOKENS):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    return SamplingParams(temperature=0.0, max_tokens=max_tokens,
                          structured_outputs=StructuredOutputsParams(json=schema.json_schema(machine),
                                                                     disable_any_whitespace=True))


def structured_outputs_config():
    """Compact JSON without whitespace. vLLM 0.35 reads disable_any_whitespace from the engine settings, not from
    the request; the setting needs the xgrammar or guidance backend."""
    from vllm.config import StructuredOutputsConfig

    return StructuredOutputsConfig(backend="xgrammar", disable_any_whitespace=True)


def engine_kwargs(key: str, *, tensor_parallel: int = 1, gpu_memory_utilization: float = 0.95,
                  max_num_seqs: int = 256, max_num_batched_tokens: int = 16384, lora_rank: int = 0,
                  prefix_caching: bool = False) -> dict:
    """Engine settings. Each engine takes 95 % of its GPUs' memory; the rest of it becomes KV cache, so many
    clips run in one batch. Prefix and multimodal caching are off: every frame of a camera is new, and a
    replayed video must not get cache hits that a real camera would not get."""
    kw = dict(model=str(model_path(key)), tensor_parallel_size=tensor_parallel,
              gpu_memory_utilization=gpu_memory_utilization, max_model_len=4096, max_num_seqs=max_num_seqs,
              max_num_batched_tokens=max_num_batched_tokens,
              limit_mm_per_prompt={"image": 2, "video": 0}, enable_prefix_caching=prefix_caching,
              mm_processor_cache_gb=0, seed=pins.SEED, structured_outputs_config=structured_outputs_config())
    if lora_rank:
        kw.update(enable_lora=True, max_lora_rank=lora_rank, max_loras=1)
    if key == "teacher":
        kw.update(max_model_len=8192)
    return kw
