"""pi0.5 LoRA controllers for the testbed robots, as openpi configs that live outside the openpi tree.

Runs in the openpi environment ($IMV_DATA/openpi/venv). Upstream openpi has LoRA configs for pi0 and
pi0-FAST only (third_party/openpi/src/openpi/training/config.py, "pi0_libero_low_mem_finetune").
These configs apply the same recipe to pi0.5: Gemma 2B with LoRA, the 300M action expert with LoRA,
the freeze filter of the model config, no EMA. The base weights are pi05_base.

Inputs per step: one exterior camera (base_0_rgb), one wrist camera (left_wrist_0_rgb), the robot
state and the language instruction. Actions: absolute targets of the robot actuators. The first
`delta_dims` dimensions (base pose and arm joints) are learned as changes from the current state;
the gripper stays absolute (the LIBERO rule of openpi). G1: `delta_mask`, only the arms as changes.

    python -m real2sim2real.policy.openpi_r2s stats --config pi05_r2s_tidybot_lora
    python -m real2sim2real.policy.openpi_r2s train --config pi05_r2s_tidybot_lora --exp-name s0 --seed 0
    python -m real2sim2real.policy.openpi_r2s serve --config pi05_r2s_tidybot_lora --checkpoint DIR --port 8000
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import os
import pathlib
import sys

import numpy as np
from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import optimizer as _optimizer
from openpi.training import weight_loaders

OPENPI_ROOT = pathlib.Path(os.environ.get("OPENPI_ROOT", pathlib.Path(os.environ.get("IMV_DATA", "~/imv_data")) / "openpi")).expanduser()


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))
    return image


@dataclasses.dataclass(frozen=True)
class R2SInputs(_transforms.DataTransformFn):
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        base = _parse_image(data["observation/image"])
        wrist = _parse_image(data["observation/wrist_image"])
        pad_mask = np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_
        inputs = {
            "state": np.asarray(data["observation/state"], np.float32),
            "image": {"base_0_rgb": base, "left_wrist_0_rgb": wrist, "right_wrist_0_rgb": np.zeros_like(base)},
            "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": pad_mask},
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], np.float32)
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class R2SOutputs(_transforms.DataTransformFn):
    action_dim: int

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, : self.action_dim])}


@dataclasses.dataclass(frozen=True)
class R2SDataConfig(_config.DataConfigFactory):
    action_dim: int = 11
    delta_dims: int = 10
    # Optional run lengths for openpi make_bool_mask: positive = learned as a change, negative = absolute.
    # Overrides delta_dims. Example G1: (-3, 14, -14) = command absolute, arms as changes, fingers absolute.
    delta_mask: tuple[int, ...] = ()

    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        repack = _transforms.Group(inputs=[_transforms.RepackTransform({
            "observation/image": "image", "observation/wrist_image": "wrist_image",
            "observation/state": "state", "actions": "actions", "prompt": "prompt"})])
        data_t = _transforms.Group(inputs=[R2SInputs(model_config.model_type)], outputs=[R2SOutputs(self.action_dim)])
        if self.delta_mask or self.delta_dims:
            runs = self.delta_mask or (self.delta_dims, -(self.action_dim - self.delta_dims))
            mask = _transforms.make_bool_mask(*runs)
            assert len(mask) == self.action_dim, (runs, self.action_dim)
            data_t = data_t.push(inputs=[_transforms.DeltaActions(mask)], outputs=[_transforms.AbsoluteActions(mask)])
        return dataclasses.replace(self.create_base_config(assets_dirs, model_config), repack_transforms=repack,
                                   data_transforms=data_t, model_transforms=_config.ModelTransformFactory()(model_config))


def lora_config(name: str, repo_id: str, action_dim: int, delta_dims: int, steps: int = 20_000, batch: int = 32,
                action_horizon: int = 10, peak_lr: float = 5e-5, delta_mask: tuple[int, ...] = ()) -> _config.TrainConfig:
    model = pi0_config.Pi0Config(pi05=True, action_horizon=action_horizon, paligemma_variant="gemma_2b_lora",
                                 action_expert_variant="gemma_300m_lora")
    return _config.TrainConfig(
        name=name, model=model,
        data=R2SDataConfig(repo_id=repo_id, base_config=_config.DataConfig(prompt_from_task=True),
                           action_dim=action_dim, delta_dims=delta_dims, delta_mask=delta_mask),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(OPENPI_ROOT / "checkpoints" / "pi05_base" / "params")),
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=min(1000, steps // 10), peak_lr=peak_lr,
                                                   decay_steps=steps, decay_lr=peak_lr / 10),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        num_train_steps=steps, batch_size=batch,
        freeze_filter=model.get_freeze_filter(), ema_decay=None,
        assets_base_dir=str(OPENPI_ROOT / "r2s" / "assets"), checkpoint_base_dir=str(OPENPI_ROOT / "r2s" / "checkpoints"),
    )


# TidyBot: state and actions = base x, y, heading (3) + Kinova joints (7) + gripper (1).
# The dataset id can be set per run (real2sim2real/slurms/r2s_pi05.sh exports REPO_ID); the default is the main dataset.
CONFIGS = [
    lora_config("pi05_r2s_tidybot_lora", os.environ.get("R2S_REPO_ID", os.environ.get("REPO_ID", "r2s/tidybot_tabletop")),
                action_dim=11, delta_dims=10),
    # G1 with hands: walking command vx, vy, yaw rate (3), right and left arm (14), right and left hand (14).
    lora_config("pi05_r2s_g1_lora", os.environ.get("R2S_REPO_ID", os.environ.get("REPO_ID", "r2s/g1_tabletop")),
                action_dim=31, delta_dims=0, delta_mask=(-3, 14, -14)),
]


def register() -> None:
    for c in CONFIGS:
        _config._CONFIGS_DICT[c.name] = c


def _upstream(script: str):
    """Import an openpi script by module name, so that worker processes can unpickle its classes."""
    scripts = str(OPENPI_ROOT / "repo" / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    return importlib.import_module(script)


def _tensorboard(train_module, a) -> None:
    """Send the scalars that openpi logs to wandb into TensorBoard: $TENSORBOARD_ROOT/real2sim2real/<run>."""
    from tensorboardX import SummaryWriter
    root = pathlib.Path(os.environ.get("TENSORBOARD_ROOT", OPENPI_ROOT / "r2s" / "tensorboard"))
    job = os.environ.get("SLURM_JOB_ID", "local")
    writer = SummaryWriter(str(root / "real2sim2real" / f"{a.config}_{a.exp_name}_{job}"))
    hparams = {"config": a.config, "seed": a.seed, "steps": a.steps or 0, "batch": a.batch or 0}
    writer.add_text("hparams", str(hparams), 0)

    def log(data: dict, step: int | None = None, **_):
        for k, v in data.items():
            if isinstance(v, (int, float, np.floating, np.integer)) or (hasattr(v, "shape") and np.ndim(v) == 0):
                writer.add_scalar(f"train/{k}", float(v), step)
        writer.flush()

    # wandb.init (also in disabled mode) binds wandb.log to its run, so patch after openpi's init_wandb.
    init = train_module.init_wandb

    def init_then_patch(*args, **kwargs):
        init(*args, **kwargs)
        train_module.wandb.log = log

    train_module.init_wandb = init_then_patch


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["stats", "train", "serve"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--exp-name", default="run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--loader-workers", type=int, help="processes that read pictures (openpi default: 2); the order of the data stays the same")
    ap.add_argument("--checkpoint")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--resume", action="store_true", help="continue from the last finished checkpoint of --exp-name")
    a = ap.parse_args(argv)
    register()
    cfg = _config.get_config(a.config)
    if a.command == "stats":
        _upstream("compute_norm_stats").main(a.config)
    elif a.command == "train":
        # overwrite wipes the run folder; resume continues from its last finished step (openpi TrainConfig).
        changes = {"exp_name": a.exp_name, "seed": a.seed, "overwrite": not a.resume, "resume": a.resume,
                   "wandb_enabled": False}
        if a.steps:
            changes["num_train_steps"] = a.steps
        if a.batch:
            changes["batch_size"] = a.batch
        if a.loader_workers:
            changes["num_workers"] = a.loader_workers
        train = _upstream("train")
        _tensorboard(train, a)
        train.main(dataclasses.replace(cfg, **changes))
    else:
        from openpi.policies import policy_config
        from openpi.serving import websocket_policy_server
        from real2sim2real.tools import weights
        policy = policy_config.create_trained_policy(cfg, weights.find(a.checkpoint))
        websocket_policy_server.WebsocketPolicyServer(policy=policy, host="0.0.0.0", port=a.port,
                                                      metadata=policy.metadata).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
