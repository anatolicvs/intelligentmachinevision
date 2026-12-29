"""Algorithm configurations of the RLlib lesson (ours), on the new API stack of Ray 2.61.0.

`build_config(algo, env, ...)` returns an AlgorithmConfig for PPO, APPO or SAC. The recipes start from the upstream
examples at tag ray-2.61.0 (file names in RECIPE_SOURCES) and change what the README names.

`VTraceProbeAPPOLearner` is the APPO learner of RLlib plus diagnostics: the V-trace importance weights (clip
fractions of rho and c) and the policy lag of each sample (learner version minus behavior version). It does not
change the loss.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# The scaling knobs of RLlib (AlgorithmConfig.env_runners and .learners).
SCALE_DEFAULTS = {"num_env_runners": 8, "num_envs_per_env_runner": 1, "num_learners": 1, "num_gpus_per_learner": 0.0,
                  "num_cpus_per_learner": 1, "num_aggregator_actors_per_learner": 0}

RECIPE_SOURCES = {
    "PPO": "python/ray/rllib/examples/algorithms/ppo/benchmark_ppo_mujoco.py",
    "APPO": "python/ray/rllib/examples/algorithms/appo/pendulum_appo.py; appo.py:91-100 (IMPACT values for continuous actions)",
    "SAC": "python/ray/rllib/examples/algorithms/sac/halfcheetah_sac.py",
}

# V-trace diagnostic keys that the probe learner logs for each module.
PROBE_KEYS = ("vtrace_rho_mean", "vtrace_rho_max", "vtrace_rho_clip_frac", "vtrace_c_clip_frac",
              "vtrace_pg_rho_clip_frac", "policy_lag_mean", "policy_lag_p50", "policy_lag_p95", "policy_lag_max")


def vtrace_probe_stats(log_rho: np.ndarray, clip_rho: float, clip_pg_rho: float, lag: np.ndarray | None) -> dict:
    """Diagnostics of one batch. `log_rho`: log pi_target - log mu for each valid step. c-bar is 1.0 in RLlib.

    rho_clip_frac counts steps with rho > rho-bar (Eq. 1 of arXiv 1802.01561 clips them); c_clip_frac counts rho > 1
    (vtrace_torch_v2.py:139 clips c at 1.0); pg_rho_clip_frac counts rho > the policy-gradient threshold.
    """
    rho = np.exp(np.asarray(log_rho, dtype=np.float64))
    out = {"vtrace_rho_mean": float(rho.mean()), "vtrace_rho_max": float(rho.max()),
           "vtrace_rho_clip_frac": float((rho > clip_rho).mean()), "vtrace_c_clip_frac": float((rho > 1.0).mean()),
           "vtrace_pg_rho_clip_frac": float((rho > clip_pg_rho).mean())}
    if lag is not None and len(lag):
        lag = np.asarray(lag, dtype=np.float64)
        out.update(policy_lag_mean=float(lag.mean()), policy_lag_p50=float(np.percentile(lag, 50)),
                   policy_lag_p95=float(np.percentile(lag, 95)), policy_lag_max=float(lag.max()))
    return out


def _probe_learner_class():
    """Imported lazily: importing ray.rllib takes seconds, and the tests of the pure functions do not need it."""
    from .probe_learner import VTraceProbeAPPOLearner
    return VTraceProbeAPPOLearner


def mean_std_filter_connector(env=None, spaces=None, device=None):
    """The running observation normalization of RLlib (MeanStdFilter), as a connector factory."""
    from ray.rllib.connectors.env_to_module import MeanStdFilter
    return MeanStdFilter()


def build_config(algo: str, env: str, *, seed: int = 0, env_config: dict | None = None, scale: dict | None = None,
                 recipe: str = "mujoco", probe: bool = True, overrides: dict | None = None):
    """Returns an AlgorithmConfig. `recipe` is "mujoco" (gymnasium tasks) or "so101" (the SO-101 word-goal task)."""
    from ray.rllib.algorithms.appo import APPOConfig
    from ray.rllib.algorithms.ppo import PPOConfig
    from ray.rllib.algorithms.sac import SACConfig
    from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig

    s = dict(SCALE_DEFAULTS, **(scale or {}))
    algo = algo.upper()
    cfg: Any = {"PPO": PPOConfig, "APPO": APPOConfig, "SAC": SACConfig}[algo]()
    cfg = cfg.environment(env, env_config=env_config or {}).debugging(seed=seed)
    cfg = cfg.env_runners(num_env_runners=s["num_env_runners"], num_envs_per_env_runner=s["num_envs_per_env_runner"],
                          num_cpus_per_env_runner=1)
    cfg = cfg.learners(num_learners=s["num_learners"], num_gpus_per_learner=s["num_gpus_per_learner"],
                       num_cpus_per_learner=s["num_cpus_per_learner"])
    cfg = cfg.reporting(metrics_num_episodes_for_smoothing=20, min_time_s_per_iteration=5)
    so101 = recipe == "so101"
    if so101:
        # As the rsl_rl expert (env_rl_config.py:107-115 of MuJoCo Playground 997cf26): ELU, 512-256-128, separate
        # actor and critic, observation normalization. Actions are raw joint offsets (not normalized), clipped.
        model = DefaultModelConfig(fcnet_hiddens=[512, 256, 128], fcnet_activation="elu", vf_share_layers=False)
        cfg = cfg.environment(normalize_actions=False, clip_actions=True)
        cfg = cfg.env_runners(env_to_module_connector=mean_std_filter_connector, rollout_fragment_length=50)

    if algo == "PPO":
        if so101:
            cfg = cfg.training(lr=3e-4, gamma=0.99, lambda_=0.95, clip_param=0.2, entropy_coeff=0.005,
                               vf_loss_coeff=1.0, num_epochs=8, train_batch_size_per_learner=32768,
                               minibatch_size=8192, grad_clip=1.0, use_kl_loss=False)
        else:
            # benchmark_ppo_mujoco.py:98-111 (lambda 0.95, lr 3e-4, 15 epochs, minibatch 4096), batch 16384.
            model = DefaultModelConfig(fcnet_hiddens=[64, 64], fcnet_activation="tanh", vf_share_layers=False)
            cfg = cfg.env_runners(env_to_module_connector=mean_std_filter_connector, rollout_fragment_length="auto")
            cfg = cfg.training(lr=3e-4, gamma=0.99, lambda_=0.95, clip_param=0.2, num_epochs=15,
                               train_batch_size_per_learner=16384, minibatch_size=4096, vf_loss_coeff=0.5,
                               entropy_coeff=0.0, grad_clip=0.5)
        cfg = cfg.rl_module(model_config=model)
    elif algo == "APPO":
        if not so101:
            model = DefaultModelConfig(fcnet_hiddens=[64, 64], fcnet_activation="tanh", vf_share_layers=False)
            cfg = cfg.env_runners(env_to_module_connector=mean_std_filter_connector, rollout_fragment_length=64)
        # From pendulum_appo.py:27-40 (KL loss with an adaptive coefficient), with a small circular buffer and a
        # target update after each pass over it. RLlib 2.61 updates the target network after
        # target_network_update_freq * circular_buffer_num_batches * circular_buffer_iterations_per_batch *
        # train_batch_size_per_learner trained steps (appo_learner.py:106-113). With the IMPACT values of the
        # example (16 batches, 10 passes, freq 2) that is 2 * 16 * batch sampled steps; the clipped ratio to the
        # target policy then holds the policy in place, and APPO did not learn InvertedPendulum-v5 in 96k steps
        # (README section 13). 4 batches, 2 passes, freq 1: 4 * batch sampled steps between target updates.
        cfg = cfg.training(lr=3e-4, gamma=0.99, clip_param=0.2, entropy_coeff=0.0 if not so101 else 0.005,
                           vf_loss_coeff=0.5, train_batch_size_per_learner=1024 if not so101 else 8192,
                           circular_buffer_num_batches=4, circular_buffer_iterations_per_batch=2,
                           target_network_update_freq=1, use_kl_loss=True, kl_coeff=1.0, kl_target=0.01,
                           grad_clip=40.0 if not so101 else 1.0)
        if probe:
            cfg = cfg.learners(learner_class=_probe_learner_class())
        cfg = cfg.rl_module(model_config=model)
    elif algo == "SAC":
        if so101:
            raise ValueError("the SO-101 recipe exists for PPO and APPO only")
        # halfcheetah_sac.py:19-59, with HalfCheetah-v5 instead of v4.
        n = max(1, s["num_learners"])
        cfg = cfg.training(initial_alpha=1.001, actor_lr=2e-4 * n ** 0.5, critic_lr=8e-4 * n ** 0.5,
                           alpha_lr=9e-4 * n ** 0.5, lr=None, target_entropy="auto", n_step=(1, 5), tau=0.005,
                           train_batch_size_per_learner=256, target_network_update_freq=1,
                           replay_buffer_config={"type": "PrioritizedEpisodeReplayBuffer", "capacity": 100000,
                                                 "alpha": 0.6, "beta": 0.4},
                           num_steps_sampled_before_learning_starts=10000)
        cfg = cfg.rl_module(model_config=DefaultModelConfig(
            fcnet_hiddens=[256, 256], fcnet_activation="relu", head_fcnet_hiddens=[],
            head_fcnet_activation=None, head_fcnet_kernel_initializer="orthogonal_",
            head_fcnet_kernel_initializer_kwargs={"gain": 0.01}))
        cfg = cfg.reporting(min_sample_timesteps_per_iteration=1000)
    else:
        raise ValueError(f"unknown algorithm {algo}")
    if overrides:
        cfg = cfg.update_from_dict(overrides)
    return cfg
