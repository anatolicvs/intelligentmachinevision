"""A SageVLA-A2 checkpoint as a closed-loop policy for the SO-101 scene (ours).

Runs in the lesson environment ($SVLA/venv). It follows the inference path of upstream
deploy/infer_sagevla_a2.py (lines 757 to 878 at the pinned commit), written again for one simulated arm:

  1. image and state -> resize to the long side, image keys of the schema, state normalization, pad to 32, reorder
  2. processor.build_inference: history clip of the side camera, instruction, current views, language request
  3. model.sample_actions: one VLM prefix stage, then 10 Euler steps of the action expert -> a 50-step chunk
  4. inverse reorder, unnormalize, delta -> absolute target on the arm joints, target -> raw action of the task

Differences to the upstream deploy script, on purpose:
  - The policy stores the side image of step t at index t before the step. Upstream stores the newest camera
    image right after it publishes the command; in a simulator that is already the image of step t + 1.
    Training samples frame t - k * stride for the target frame t, as here.
  - No rate limiter and no CUDA graphs: the simulator waits for the policy, and the comparison is about the
    model, not about the control loop of a real arm.
  - The noise of each chunk comes from a generator seeded by the episode seed, so an episode repeats.
"""

from __future__ import annotations

import pathlib
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from . import convert, pins

GENERATE = {"none": (), "text": ("Memory", "Scene", "Subtask")}


def use_fp16_autocast() -> None:
    """Make upstream inference autocast to float16 instead of bfloat16 (for GPUs without bf16 tensor cores).

    Upstream `_inference_autocast` (modeling_sagevla_a2.py:213-217) always autocasts CUDA inference to bf16.
    sample_actions looks the function up in its module at call time, so replacing the module attribute is
    enough; the upstream file stays unchanged.
    """
    import contextlib

    from lerobot.policies.sagevla_a2 import modeling_sagevla_a2 as m

    def fp16_autocast(module):
        if next(module.parameters()).device.type != "cuda":
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", dtype=torch.float16)

    m._inference_autocast = fp16_autocast


@dataclass
class Timing:
    chunks: int = 0
    seconds: float = 0.0
    per_chunk: list = field(default_factory=list)


class SageVLAPolicy:
    """reset(instruction, seed), then act(images, obs) -> raw action (6,) of the SO-101 task for each step."""

    def __init__(self, checkpoint: str | pathlib.Path, device: str = "cuda", reasoning: str = "none",
                 execute_steps: int = pins.EXECUTE_STEPS, dtype: str = "bfloat16", attn: str = "sdpa",
                 stats_path: str | pathlib.Path | None = None):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.dataset_schemas import get_schema
        from lerobot.datasets.utils import load_json
        from lerobot.policies.sagevla_a2 import SageVLAA2Policy
        from lerobot.policies.sagevla_a2.configuration_sagevla_a2 import make_processor_transform
        from lerobot.transforms.core import (
            NormalizeTransformFn,
            RemapImageKeyTransformFn,
            ReorderStateActionTransform,
            ResizeImagesToLongSideFn,
            UnNormalizeTransformFn,
            compose,
        )
        from lerobot.utils.constants import ACTION, OBS_STATE

        self.checkpoint = pathlib.Path(checkpoint)
        self.device = torch.device(device)
        self.dtype = getattr(torch, dtype)
        if self.dtype == torch.float16:
            use_fp16_autocast()
        config = PreTrainedConfig.from_pretrained(self.checkpoint)
        config.device, config.dtype, config.attn_implementation = None, dtype, attn
        config.inference_order, config.future_first_probability = "action_first", 0.0
        t = time.time()
        self.policy = SageVLAA2Policy.from_pretrained(self.checkpoint, config=config).to(self.device).eval()
        self.load_seconds = time.time() - t
        self.model, self.config = self.policy.model, config
        self.schema = get_schema(pins.ROBOT_TYPE)
        # A fine-tuned checkpoint stores the statistics of each robot type; the base checkpoint has no SO-101
        # entry, so it takes the statistics file of our data set (stats_path, keyed by feature).
        raw = load_json(stats_path) if stats_path else load_json(self.checkpoint / "stats.json")[pins.ROBOT_TYPE]
        stat = {k: np.asarray(raw[OBS_STATE][k], np.float32) for k in ("mean", "std")}
        astat = {k: np.asarray(raw[ACTION][k], np.float32) for k in ("mean", "std")}
        resize = ResizeImagesToLongSideFn(long_side=config.image_resize_long_side, mapping=self.schema.image_mapping)
        self._clip_side = config.context_resize_long_side or config.image_resize_long_side
        self._resize_mode = resize.mode
        self._inputs = compose([resize, RemapImageKeyTransformFn(mapping=self.schema.image_mapping),
                                NormalizeTransformFn(selected_keys=[OBS_STATE], mode="mean_std",
                                                     norm_stats={OBS_STATE: stat})])
        self._reorder = ReorderStateActionTransform(state_reorder=self.schema.state_reorder)
        self._unnormalize = UnNormalizeTransformFn(selected_keys=[ACTION], mode="mean_std", norm_stats={ACTION: astat})
        self.processor = make_processor_transform(config)
        self.processor.action_mode = self.schema.action_mode
        self.arm = self.schema.action_mask.numpy()          # True: delta on this joint (the 5 arm joints)
        self.action_dim = len(self.arm)
        self.reasoning = reasoning
        self.execute_steps = execute_steps
        self.timing = Timing()
        self.texts: list[dict] = []
        self.reset("", 0)

    # ---- history clip of the side camera ----------------------------------------------------------------
    def _clip_frame(self, image_hwc: np.ndarray) -> torch.Tensor:
        from lerobot.transforms.utils import resize_to_long_side

        chw = torch.as_tensor(np.ascontiguousarray(image_hwc)).permute(2, 0, 1).float() / 255.0
        return (resize_to_long_side(chw, self._clip_side, self._resize_mode) * 255.0).round().clamp(0, 255).to(torch.uint8)

    def _slots(self, t: int) -> list:
        from lerobot.policies.sagevla_a2.context_sampling_sagevla_a2 import hist_slot_indices
        from lerobot.policies.sagevla_a2.tokenization_sagevla_a2 import ContextSlot

        idx = hist_slot_indices(t, 0, count=self.config.context_slot_count, stride=self.config.context_slot_stride,
                                pin_first_frame=self.config.pin_first_frame)
        return [ContextSlot(image=self._frames[i].float() / 255.0, frame_index=i) for i in idx]

    # ---- episode interface -------------------------------------------------------------------------------
    def reset(self, instruction: str, seed: int) -> None:
        self.instruction = instruction
        self._frames: list[torch.Tensor] = []
        self._queue: list[np.ndarray] = []
        self._gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.texts = []

    def predict_chunk(self, images: dict[str, np.ndarray], obs: np.ndarray, t: int) -> np.ndarray:
        """Absolute joint targets (50, 6), relative to the hover pose, for the step t of the episode."""
        from lerobot.utils.constants import ACTION, OBS_STATE

        state = np.asarray(obs[:6], np.float32)
        sample = {f"observation.images.{c}": torch.as_tensor(np.ascontiguousarray(images[c])).permute(2, 0, 1).float()
                  / 255.0 for c in pins.CAMERAS}
        sample.update({OBS_STATE: torch.as_tensor(state), "task": self.instruction})
        sample = self._inputs(sample)
        sample[OBS_STATE] = F.pad(sample[OBS_STATE], (0, self.config.max_state_dim - sample[OBS_STATE].shape[-1]))
        sample = self._reorder(sample)
        model_input = self.processor.build_inference(sample, history=self._slots(t), inference_order="action_first",
                                                     generate=GENERATE[self.reasoning])
        batch = {}
        for key, value in model_input.items():
            tensor = torch.as_tensor(value).unsqueeze(0).to(self.device)
            batch[key] = tensor.to(self.dtype) if tensor.is_floating_point() else tensor
        noise = torch.randn((1, self.config.chunk_size, self.config.max_action_dim), generator=self._gen,
                            device=self.device, dtype=torch.float32)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        actions, language = self.model.sample_actions(batch, noise=noise, return_subtask_ids=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        seconds = time.perf_counter() - start
        self.timing.chunks += 1
        self.timing.seconds += seconds
        self.timing.per_chunk.append(seconds)
        if language is not None:
            self.texts.append({"t": t, "text": self.model.decode_subtasks(language)[0]})
        chunk = actions[0].float().cpu()
        restored = chunk.new_zeros((chunk.shape[0], self.action_dim))
        for s0, s1, d0, d1 in self.schema.action_reorder:
            restored[:, s0:s1] = chunk[:, d0:d1]
        target = self._unnormalize({ACTION: restored})[ACTION].numpy()
        target[:, self.arm] += state[self.arm]
        return target.astype(np.float32)

    def act(self, images: dict[str, np.ndarray], obs: np.ndarray) -> np.ndarray:
        t = len(self._frames)
        self._frames.append(self._clip_frame(images[next(iter(pins.CAMERAS))]))
        if not self._queue:
            self._queue = list(self.predict_chunk(images, obs, t)[: self.execute_steps])
        return convert.action_to_env(self._queue.pop(0))

    def info(self) -> dict:
        return {"policy": "sagevla_a2", "checkpoint": str(self.checkpoint), "reasoning": self.reasoning,
                "execute_steps": self.execute_steps, "chunk": self.config.chunk_size,
                "dtype": str(self.dtype).replace("torch.", ""), "attn": self.config.attn_implementation,
                "device": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "cpu",
                "load_seconds": round(self.load_seconds, 1)}
