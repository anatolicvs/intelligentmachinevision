"""One interface over the two loaders of FLUX 3 Action: LeRobot 0.7 (`lerobot.policies.flux3`) and flux-action.

    policy = load("root")                       # LeRobot, BF16 root package
    policy = load("fp8r")                       # flux-action, FP8r package (LeRobot cannot read it)
    policy = load("root", loader="native")      # flux-action, same weights: a cross-check of the two loaders
    policy = load_adapter(".../pretrained_model")  # a LeRobot LoRA checkpoint of the lesson loop
    actions = policy.predict(obs)               # (32, 8) float32: 7 joint targets (rad), gripper closed fraction
    actions = policy.predict_batch([obs] * 16)  # (16, 32, 8): one DiT call per sampler step for all 16

An observation is ``{"images": {camera_key: uint8 (360, 640, 3)}, "state": (8,), "task": str}``. Images become
float32 in [0, 1] on the CPU before the move to the GPU (flux-action docs/setup.md: GPU normalization can give
different BF16 VAE inputs). Both loaders read the VAE and the text encoder from the local base copy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from vla.flux3_action import pins

NATIVE_KEYS = {pins.CAMERA_KEYS[0]: "images.wrist", pins.CAMERA_KEYS[1]: "images.left",
               pins.CAMERA_KEYS[2]: "images.right"}


def chw01(image: np.ndarray) -> torch.Tensor:
    """uint8 (H, W, 3) -> float32 (3, H, W) in [0, 1], on the CPU."""
    arr = np.ascontiguousarray(image)
    if not arr.flags.writeable:
        arr = arr.copy()
    return torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)


def encoder_paths() -> tuple[str, str]:
    vae, text = pins.BASE_DIR / "video_vae.safetensors", pins.BASE_DIR / "text_encoder"
    if not vae.exists() or not text.exists():
        raise FileNotFoundError(f"base encoders missing under {pins.BASE_DIR}: run vla.flux3_action.fetch")
    return str(vae), str(text)


@dataclass
class Policy:
    name: str
    loader: str
    model: Any
    pre: Any = None
    post: Any = None
    device: str = "cuda"
    info: dict = field(default_factory=dict)

    @property
    def config(self):
        return _flux3(self.model).config

    def set_sampler(self, steps: int | None = None, guidance: float | None = None,
                    guidance_action: float | None = None, seed: int | None = None) -> None:
        cfg = self.config
        if steps is not None:
            cfg.num_inference_steps = int(steps)
        if guidance is not None:
            cfg.guidance_scale = float(guidance)
        if guidance_action is not None:
            cfg.guidance_scale_action = float(guidance_action)
        if seed is not None:
            cfg.inference_seed = int(seed)

    def sampler(self) -> dict:
        cfg = self.config
        return {"steps": cfg.num_inference_steps, "guidance": cfg.guidance_scale,
                "guidance_action": cfg.guidance_scale_action, "shift": cfg.sampler_shift,
                "seed": cfg.inference_seed}

    @torch.no_grad()
    def predict(self, obs: dict) -> np.ndarray:
        if self.loader == "native":
            # flux-action serves in inference mode (inference/offline.py); the compiled DiT needs it
            with torch.inference_mode():
                batch = {NATIVE_KEYS[k]: chw01(v)[None].to(self.device) for k, v in obs["images"].items()}
                batch["state"] = torch.as_tensor(obs["state"], dtype=torch.float32)[None].to(self.device)
                batch["task"] = [obs["task"]]
                out = self.model.predict_action_chunk(batch)
        else:
            batch = {k: chw01(v) for k, v in obs["images"].items()}
            batch["observation.state"] = torch.as_tensor(obs["state"], dtype=torch.float32)
            batch["task"] = obs["task"]
            batch = self.pre(batch)
            out = self.post(self.model.predict_action_chunk(batch))
        return out[0].float().cpu().numpy()

    @torch.no_grad()
    def predict_batch(self, observations: list[dict]) -> np.ndarray:
        """(B, 32, 8). The LeRobot path samples the whole batch in one pass (see `chunk_batch`)."""
        if self.loader == "native" or len(observations) == 1:
            return np.stack([self.predict(o) for o in observations])
        keys = observations[0]["images"]
        batch = {k: torch.stack([chw01(o["images"][k]) for o in observations]) for k in keys}
        batch["observation.state"] = torch.as_tensor(np.stack([o["state"] for o in observations]),
                                                     dtype=torch.float32)
        batch["task"] = [o["task"] for o in observations]
        out = self.post(chunk_batch(self.model, self.pre(batch)))
        return out.float().cpu().numpy()

    def reset(self) -> None:
        if hasattr(self.model, "reset"):
            self.model.reset()


def _flux3(model):
    """The Flux3Policy inside a PEFT wrapper (LoRA layers sit in its modules)."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


@torch.no_grad()
def chunk_batch(model, batch: dict) -> torch.Tensor:
    """`Flux3Policy.predict_action_chunk` (`modeling_flux3.py:597-646`) with one sampler pass for the batch.

    LeRobot 0.7 loops over the batch and samples each window alone. Here the VAE still encodes each canvas alone
    (as upstream), but the DiT sees all windows in one call per step.
    """
    from lerobot.policies.flux3.f3 import packing

    m = _flux3(model)
    m.eval()
    cfg = m.config
    if cfg.conditioning != "frame":
        raise ValueError("chunk_batch supports frame-conditioned packages only")
    cams = m._cameras(batch)[:, :, :1]
    states, past = m._conditioning_inputs(batch)
    captions = m._captions(batch, states.shape[0])
    conds = []
    for i in range(len(captions)):
        canvas = packing.materialize_video(cams[i], None, states.device, layout=cfg.camera_layout,
                                           canvas_hw=cfg.canvas_hw)
        cond = m.packer.pack_video(cfg, m.frozen.video_vae, canvas[None], targets=False)
        cond.update(m.packer.pack_actions(cfg, states[i:i + 1], past[i:i + 1] if past is not None else None,
                                          targets=False))
        conds.append(cond)
    return m._flip(sample_batch(m, conds, captions)).float()


@torch.no_grad()
def sample_batch(m, conds: list[dict], captions: list[str]) -> torch.Tensor:
    """`Flux3Policy._sample` (`modeling_flux3.py:514-595`) for B windows at once -> (B, chunk, action_dim).

    Every window starts from the same noise, the noise of one `_sample` call with seed `inference_seed`, so a
    window gets the chunk that the one-window call gives (up to BF16 rounding of the larger matrix products).
    The text context has a fixed length (`text_fixed_length`), so windows with different captions share a pass.
    """
    from lerobot.policies.flux3.f3 import VEC_DIM, batched_prc_audio, batched_prc_vid, packing, sampling
    from lerobot.policies.flux3.f3.positional import times_to_ids

    cfg, mdt = m.config, m.dtype_
    ak, ck = f"x_{m.modality}", f"x_{m.modality}_cond"
    b = len(conds)
    device = conds[0]["x_video_cond"].device
    rng = torch.Generator().manual_seed(cfg.inference_seed)
    n_pred = m.packer.predicted_latent_frames(cfg)
    video_noise = torch.randn(1, packing.LATENT_CHANNELS, n_pred, *cfg.latent_hw, generator=rng)
    action_noise = torch.randn(1, cfg.action_dim, cfg.chunk_size, generator=rng)
    x_video, x_video_ids = batched_prc_vid(video_noise.expand(b, *video_noise.shape[1:]).contiguous(),
                                           m.packer.predicted_video_times(cfg, b))
    x_action, x_action_ids = batched_prc_audio(action_noise.expand(b, -1, -1).contiguous(),
                                               times_to_ids(m.packer.action_times(cfg, b)))

    def cat(key: str) -> torch.Tensor:
        return torch.cat([c[key] for c in conds]).to(device)

    flow = {"x_video": x_video.to(device), ak: x_action.to(device)}
    fixed = {
        "x_video_ids": x_video_ids.to(device), f"{ak}_ids": x_action_ids.to(device),
        "x_video_cond": cat("x_video_cond").to(mdt), "x_video_cond_ids": cat("x_video_cond_ids"),
        "x_video_cond_timesteps": torch.zeros(b, conds[0]["x_video_cond"].shape[1], device=device),
        ck: cat(ck).to(mdt), f"{ck}_ids": cat(f"{ck}_ids"),
        f"{ck}_timesteps": torch.zeros(b, conds[0][ck].shape[1], device=device),
        "vector": torch.zeros(b, VEC_DIM, device=device, dtype=mdt),
    }
    guidance = {"x_video": cfg.guidance_scale,
                ak: cfg.guidance_scale if cfg.guidance_scale_action is None else cfg.guidance_scale_action}
    ctx_c = tuple(torch.cat(parts) for parts in zip(*(m._context(c, device) for c in captions)))
    ctx_uc = None
    if any(g != 1.0 for g in guidance.values()):
        ctx, ids = m._context("", device)
        ctx_uc = (ctx.expand(b, -1, -1), ids.expand(b, *ids.shape[1:]))
    dit = m._inference_dit()

    def predict(samples: dict, t) -> dict:
        t = float(t) / 1000.0 if isinstance(t, torch.Tensor) and not t.is_floating_point() else float(t)
        timesteps = {"x_video_timesteps": torch.full((b, samples["x_video"].shape[1]), t, device=device),
                     f"{ak}_timesteps": torch.full((b, cfg.chunk_size), t, device=device)}
        model_in = {k: v.to(mdt) for k, v in samples.items()}
        if ctx_uc is None:
            ctx, ctx_ids = ctx_c
            pred = dit(**model_in, **fixed, **timesteps, ctx=ctx, ctx_ids=ctx_ids,
                       timesteps_ctx=torch.zeros(ctx.shape[:2], device=device))
            pred = {k: pred[k] for k in model_in}
        else:
            pred = sampling.cfg_two_pass(dit, model_in, fixed, timesteps, ctx_uc, ctx_c, guidance)
        return {k: v.float() for k, v in pred.items()}

    if cfg.sampler == "cosmos_unipc":
        out = sampling.cosmos_unipc_order2(flow, predict, n_steps=cfg.num_inference_steps, shift=cfg.sampler_shift)
    else:
        out = sampling.euler(flow, predict, n_steps=cfg.num_inference_steps, alpha=cfg.sampler_shift)
    return out[ak].float() / cfg.action_scale


def _lerobot_config(path: str, device: str):
    from lerobot.configs.policies import PreTrainedConfig

    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.video_vae_id, cfg.text_encoder_id = encoder_paths()
    cfg.device = device
    return cfg


def load(variant: str = "root", *, loader: str | None = None, device: str = "cuda",
         offload_text_encoder: bool = False, compile_dit: bool = False) -> Policy:
    """A released package of the DROID repository (local copy at pins.HUB_DIR).

    compile_dit (flux-action loader only): compile the DiT and the VAE encoder, as the flux-action server does.
    The first calls then compile; time a call only after the warm-up.
    """
    spec = pins.VARIANTS[variant]
    loader = loader or spec["loader"]
    package = pins.HUB_DIR / spec["subfolder"]
    if loader == "native":
        # The serving path of flux-action/inference/offline.py: restore on the CPU, then prepare on the GPU.
        from flux_action.inference.precision import prepare_for_serving
        from flux_action.models.text_encoder import load_text_encoder
        from flux_action.models.video_vae import load_video_vae
        from flux_action.policy import FluxActionPolicy

        vae_path, text_path = encoder_paths()
        model = FluxActionPolicy.from_pretrained(
            str(pins.HUB_DIR), subfolder=spec["subfolder"] or None, device="cpu",
            video_vae=load_video_vae(vae_path), text_encoder=load_text_encoder(text_path))
        info = prepare_for_serving(model, device=device, compile_dit=compile_dit,
                                   offload_text_encoder=offload_text_encoder)
        return Policy(variant, "native", model, device=device, info=info)
    if offload_text_encoder or compile_dit:
        raise ValueError("text encoder offload and compile_dit are flux-action options; use loader='native'")
    if spec["precision"] != "bf16":
        raise ValueError(f"{variant}: LeRobot 0.7 reads BF16 packages only; use loader='native'")
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.flux3 import Flux3Policy

    cfg = _lerobot_config(str(package), device)
    model = Flux3Policy.from_pretrained(str(package), config=cfg)
    pre, post = make_pre_post_processors(model.config, pretrained_path=str(package),
                                         preprocessor_overrides={"device_processor": {"device": device}})
    return Policy(variant, "lerobot", model, pre, post, device=device)


def load_adapter(checkpoint: str, *, device: str = "cuda") -> Policy:
    """A LeRobot PEFT checkpoint (``.../pretrained_model``) on the base package at pins.HUB_DIR.

    The steps of LeRobot's make_policy for an adapter, with the base read from pins.HUB_DIR instead of the
    path stored at training time (a training job may read the base from a copy in node memory).
    """
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.flux3 import Flux3Policy
    from peft import PeftModel

    cfg = _lerobot_config(checkpoint, device)
    base = Flux3Policy.from_pretrained(str(pins.HUB_DIR), config=cfg)
    model = PeftModel.from_pretrained(base, checkpoint, is_trainable=False).to(device).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=checkpoint,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    return Policy(f"adapter:{checkpoint}", "lerobot", model, pre, post, device=device)
