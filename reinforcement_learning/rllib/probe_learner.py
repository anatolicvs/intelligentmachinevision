"""The APPO learner of RLlib with V-trace and policy-lag diagnostics (ours). The loss is unchanged.

A module of its own, so that the class pickles by reference into checkpoints and into remote learner actors.
"""

from __future__ import annotations

import torch
from ray.rllib.algorithms.appo.torch.appo_torch_learner import APPOTorchLearner
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis import TARGET_NETWORK_ACTION_DIST_INPUTS
from ray.rllib.utils.metrics import WEIGHTS_SEQ_NO

from .algos import vtrace_probe_stats


class VTraceProbeAPPOLearner(APPOTorchLearner):
    """APPOTorchLearner plus the keys of algos.PROBE_KEYS in the learner results of each module."""

    def compute_loss_for_module(self, *, module_id, config, batch, fwd_out):
        loss = super().compute_loss_for_module(module_id=module_id, config=config, batch=batch, fwd_out=fwd_out)
        with torch.no_grad():
            module = self.module[module_id].unwrapped()
            dist_cls = module.get_train_action_dist_cls()
            # The same rho as the upstream loss: the target network is the V-trace target policy
            # (appo_torch_learner.py:83-90 and 155-164 at ray-2.61.0).
            old = dist_cls.from_logits(module.forward_target(batch)[TARGET_NETWORK_ACTION_DIST_INPUTS])
            log_rho = old.logp(batch[Columns.ACTIONS]) - batch[Columns.ACTION_LOGP]
            mask = batch[Columns.LOSS_MASK].bool()
            lag = None
            if WEIGHTS_SEQ_NO in batch:
                # Learner version minus behavior version, in gradient updates (torch_learner.py:662-679).
                lag = (self._weights_seq_no - batch[WEIGHTS_SEQ_NO])[mask].float().cpu().numpy()
            stats = vtrace_probe_stats(log_rho[mask].float().cpu().numpy(), config.vtrace_clip_rho_threshold,
                                       config.vtrace_clip_pg_rho_threshold, lag)
        self.metrics.log_dict(stats, key=module_id, window=1)
        return loss
