"""Shared code for the exploy export of a trained mjlab policy (ours).

It builds the mjlab environment, loads the trained actor and registers the exploy components.
The order of the calls follows the exploy example
``third_party/exploy/examples/exporter_scripts/mjlab/export_mjlab.py:97-144``.
The example exports an untrained actor (``export_mjlab.py:110-124`` has no ``runner.load``).
This module adds the checkpoint load and a check that the weights are the trained weights.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
from dataclasses import asdict, dataclass

import numpy as np
import torch

DEFAULT_TASK = "Mjlab-Velocity-Flat-Digit-V3"
DEFAULT_CHECKPOINT = (
    pathlib.Path.home()
    / "mjlab_runs/logs/rsl_rl/digit_velocity_flat/2026-11-13_01-04-20/model_11999.pt"
)
DEFAULT_OUT = (
    pathlib.Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser() / "exploy/exports/digit_v3_flat"
)
ONNX_NAME = "digit_v3_flat_policy.onnx"
POLICY_OBS_GROUP = "actor"


@dataclass
class PolicyBundle:
    """The environment and the trained actor."""

    task: str
    checkpoint: pathlib.Path
    device: str
    env: object  # mjlab ManagerBasedRlEnv (unwrapped)
    vec_env: object  # mjlab RslRlVecEnvWrapper
    runner: object  # rsl_rl OnPolicyRunner subclass
    weight_check: dict


def sha256_of(path: str | pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def compare_actor_with_checkpoint(actor: torch.nn.Module, checkpoint: str | pathlib.Path) -> dict:
    """Compare each actor tensor with the tensor in the checkpoint file.

    The result proves that the exported actor holds the trained weights.
    ``differs_from_init`` is filled by ``build_policy_bundle``.
    """
    # The checkpoint is a local file from our own training job (slurms/mjlab_rl.sh).
    # mjlab loads it the same way: third_party/mjlab-agility/src/mjlab/rl/runner.py:87.
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    saved = loaded["actor_state_dict"]
    current = actor.state_dict()
    missing = sorted(set(saved) - set(current))
    extra = sorted(set(current) - set(saved))
    max_abs_diff = 0.0
    for name in saved:
        if name in current:
            diff = (current[name].detach().cpu().double() - saved[name].double()).abs().max()
            max_abs_diff = max(max_abs_diff, float(diff))
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_of(checkpoint),
        "checkpoint_iteration": int(loaded.get("iter", -1)),
        "tensors_compared": len(saved) - len(missing),
        "tensors_missing_in_actor": missing,
        "tensors_extra_in_actor": extra,
        "max_abs_diff_actor_vs_checkpoint": max_abs_diff,
    }


def build_policy_bundle(
    task: str = DEFAULT_TASK,
    checkpoint: str | pathlib.Path = DEFAULT_CHECKPOINT,
    device: str = "cpu",
    num_envs: int = 1,
    seed: int = 0,
) -> PolicyBundle:
    """Create the play environment and load the trained actor from ``checkpoint``."""
    import mjlab.tasks  # noqa: F401  (fills the task registry)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from rsl_rl.runners import OnPolicyRunner

    checkpoint = pathlib.Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

    # Same steps as export_mjlab.py:98-102. play=True switches the observation noise off.
    env_cfg = load_env_cfg(task, play=True)
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = seed
    env_cfg.events.pop("encoder_bias", None)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
    env.reset()

    agent_cfg = load_rl_cfg(task)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(task) or OnPolicyRunner
    runner = runner_cls(vec_env, asdict(agent_cfg), log_dir=None, device=device)

    # Our addition: load the trained weights. mjlab's play script does the same
    # (third_party/mjlab-agility/src/mjlab/scripts/play.py:190-195).
    init_state = {k: v.detach().clone() for k, v in runner.alg.actor.state_dict().items()}
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
    runner.alg.eval_mode()

    weight_check = compare_actor_with_checkpoint(runner.alg.actor, checkpoint)
    trained_state = runner.alg.actor.state_dict()
    # Network weights only (keys "mlp.*"); the normalizer sample count is reported apart.
    weight_check["max_abs_diff_mlp_trained_vs_fresh_init"] = max(
        float((trained_state[k].double() - init_state[k].double()).abs().max())
        for k in init_state
        if k.startswith("mlp.")
    )
    if "obs_normalizer.count" in trained_state:
        weight_check["obs_normalizer_count"] = int(trained_state["obs_normalizer.count"])
    if weight_check["tensors_missing_in_actor"] or weight_check["tensors_extra_in_actor"]:
        raise RuntimeError(f"actor and checkpoint have different tensors: {weight_check}")
    if weight_check["max_abs_diff_actor_vs_checkpoint"] != 0.0:
        raise RuntimeError(f"actor weights differ from the checkpoint: {weight_check}")
    if weight_check["max_abs_diff_mlp_trained_vs_fresh_init"] == 0.0:
        raise RuntimeError("the loaded actor equals the fresh actor: the load had no effect")

    return PolicyBundle(
        task=task,
        checkpoint=checkpoint,
        device=device,
        env=env,
        vec_env=vec_env,
        runner=runner,
        weight_check=weight_check,
    )


def add_builtin_imu_inputs(sensors: dict, context_manager) -> list[str]:
    """Register the IMU velocity sensors as exploy inputs. Return the input names.

    This is the logic of ``add_imu_inputs`` in the exploy example (``export_mjlab.py:31-58``).
    The example is a script, not a package module, thus the logic is repeated here.
    mjlab gives no sensor type for a ``BuiltinSensor``; the name of the sensor tells the type.
    """
    from exploy.exporter.core.components import Input
    from mjlab.sensor.builtin_sensor import BuiltinSensor

    names: list[str] = []
    for sensor_name, sensor in sensors.items():
        lowered = sensor_name.lower()
        if type(sensor) is not BuiltinSensor or "imu" not in lowered:
            continue
        if "ang_vel" in lowered:
            quantity = "ang_vel_b_rt_w_in_b"
        elif "lin_vel" in lowered:
            quantity = "lin_vel_b_rt_w_in_b"
        else:
            continue
        imu_name = re.sub(r"[^a-zA-Z0-9_]", "_", lowered)
        input_name = f"sensor.imu.{imu_name}.{quantity}"
        context_manager.add_component(
            Input(name=input_name, get_from_env_cb=lambda s=sensor: s.data)
        )
        names.append(input_name)
    return names


def make_exportable(bundle: PolicyBundle):
    """Wrap the environment and the trained actor for exploy. Return ``(exportable_env, actor)``.

    Same calls as ``export_mjlab.py:116-144``.
    """
    from exploy.exporter.frameworks.mjlab import inputs, memory, outputs
    from exploy.exporter.frameworks.mjlab.actor import make_exportable_actor
    from exploy.exporter.frameworks.mjlab.env import MjlabExportableEnvironment
    from rsl_rl.algorithms.ppo import PPO

    env = bundle.env
    exportable_env = MjlabExportableEnvironment(env, policy_obs_group_name=POLICY_OBS_GROUP)

    alg = bundle.runner.alg
    if not isinstance(alg, PPO):
        raise TypeError(f"expected PPO, got {type(alg).__name__}")
    actor = make_exportable_actor(exportable_env, alg.actor, device=bundle.device)

    entities = env.scene.entities
    context_manager = exportable_env.context_manager()
    inputs.add_commands(env.command_manager, context_manager)
    inputs.add_base_com_vel(entities, context_manager)
    inputs.add_body_pos_and_quat(entities, context_manager)
    inputs.add_body_vel(entities, context_manager)
    inputs.add_joint_pos_and_vel(entities, context_manager)
    inputs.add_sensor_inputs(env.scene.sensors, context_manager)
    add_builtin_imu_inputs(env.scene.sensors, context_manager)
    memory.add_memory(env, context_manager)
    outputs.add_outputs(env.action_manager, context_manager)
    return exportable_env, actor


def read_env_values(context_manager, names: list[str]) -> dict[str, np.ndarray]:
    """Read the live environment value of each named exploy input or output as numpy.

    Call this after ``exportable_env.cleanup()``: the callbacks then read the simulator data.
    """
    values: dict[str, np.ndarray] = {}
    for name in names:
        component = context_manager.get_component_by_name(name)
        if component is None:
            raise KeyError(f"no exploy component with the name {name}")
        tensor = component.get_from_env_cb()
        values[name] = tensor.detach().cpu().numpy().copy()
    return values


def policy_observation(obs) -> torch.Tensor:
    """Return the actor observation tensor from an mjlab observation dict or TensorDict."""
    return obs[POLICY_OBS_GROUP]
