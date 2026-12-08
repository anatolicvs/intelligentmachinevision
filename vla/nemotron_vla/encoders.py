"""Frozen encoders of Nemotron-VLA, loaded offline from the pinned files (ours).

RADIO v2.5-B gives one summary vector for each image. Nemotron Nano 9B v2 gives one vector for each instruction:
the mean of the last hidden states over the tokens, as upstream models.py (extract_nemotron_embedding) does.

Two differences from upstream models.py, both on purpose:
- Upstream calls `radio_model.input_conditioner` and then `radio_model(x)`. The RADIO forward applies the same
  conditioner again (RADIO commit 4ffaf15, radio/radio_model.py:196), so upstream normalizes twice. We pass
  images in [0, 1] once, as the RADIO docstring (radio/radio_model.py:185) asks.
- Upstream loads Nemotron in float16 with remote code. We load the native transformers class in bfloat16, the
  dtype of the checkpoint (config.json), without remote code.
"""

from __future__ import annotations

import gc

import numpy as np
import torch

from . import fetch, pins

IMAGE_SIZE = 224


def deterministic(seed: int, strict: bool = True) -> None:
    """Seeds and switches that make one GPU repeat its numbers: no TF32, deterministic kernels.

    strict=False only warns on a kernel without a deterministic version (the Mamba layers of Nemotron).
    The pipeline then checks repeatability by comparing hashes of two runs.
    """
    import os
    import random

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=not strict)


def load_radio(device: str = "cuda"):
    """RADIO v2.5-B from the pinned code folder and weight file. Returns (model, summary dimension)."""
    model = torch.hub.load(str(fetch.radio_code_dir()), "radio_model", source="local",
                           version=str(fetch.radio_weights_path()), progress=False, skip_validation=True)
    model = model.to(device=device).float().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        summary, _ = model(torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device))
    return model, int(summary.shape[-1])


def to_unit_tensor(images: np.ndarray) -> torch.Tensor:
    """uint8 images (N, H, W, 3) -> float tensor (N, 3, 224, 224) in [0, 1].

    Resize the short side to 224 (bicubic) and crop the centre, as upstream (models.py, extract_radio_features).
    """
    import torchvision.transforms.v2.functional as F

    x = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2)          # uint8 (N, 3, H, W)
    x = F.resize(x, IMAGE_SIZE, interpolation=F.InterpolationMode.BICUBIC, antialias=True)
    x = F.center_crop(x, [IMAGE_SIZE, IMAGE_SIZE])
    return x.float() / 255.0


def prepare_image(image: np.ndarray) -> np.ndarray:
    """One uint8 frame (H, W, 3) -> uint8 (224, 224, 3): the resize and crop of to_unit_tensor, then rounding.

    Collection stores frames after this step, and evaluation applies the same step to each new frame, so
    training and evaluation see the same pixels.
    """
    x = to_unit_tensor(image[None])[0]
    return (x * 255.0).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()


@torch.no_grad()
def radio_features(model, images: np.ndarray, device: str = "cuda", batch: int = 64) -> np.ndarray:
    """Summary vectors (N, D) float32 for uint8 images (N, H, W, 3)."""
    out = []
    for start in range(0, len(images), batch):
        x = to_unit_tensor(images[start:start + batch]).to(device)
        summary, _ = model(x)
        out.append(summary.float().cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, 0), np.float32)


def load_nemotron(device: str = "cuda"):
    """Nemotron Nano 9B v2 (native transformers class, bfloat16) from the pinned local folder."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    folder = str(fetch.nemotron_dir())
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16, local_files_only=True,
                                                 trust_remote_code=False)
    model = model.to(device).eval()
    return model, tokenizer


@torch.no_grad()
def nemotron_embedding(model, tokenizer, text: str) -> np.ndarray:
    """Mean of the last hidden states over the tokens of `text` (upstream models.py, extract_nemotron_embedding)."""
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    enc = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    device = next(model.parameters()).device
    ids = enc["input_ids"].to(device)
    mask = enc.get("attention_mask")
    mask = mask.to(device) if mask is not None else torch.ones_like(ids)
    hidden = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[-1]
    m = mask.unsqueeze(-1).to(hidden.dtype)
    emb = (hidden * m).sum(dim=1) / m.sum(dim=1)
    return emb.squeeze(0).float().cpu().numpy()


def unload(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def instruction_embeddings(texts: list[str], device: str = "cuda") -> dict[str, np.ndarray]:
    """One Nemotron vector for each distinct text. Loads the 9B model once and frees it afterwards."""
    model, tokenizer = load_nemotron(device)
    try:
        return {t: nemotron_embedding(model, tokenizer, t) for t in dict.fromkeys(texts)}
    finally:
        unload(model)


__all__ = ["deterministic", "load_radio", "radio_features", "to_unit_tensor", "prepare_image",
           "instruction_embeddings", "pins"]
