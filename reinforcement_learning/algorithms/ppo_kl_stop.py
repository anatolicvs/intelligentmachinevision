"""PPO with KL early stopping: a worked example of "develop a new algorithm" in this laboratory.

Observation that started it (experiments/README.md, section 13; third_party/_digests/ppo.md): with clip 0.3 the
course PPO collapses on the SO-100 task. Its rule `adjust_learning_rate` (exercises/ex3_ppo.py:142) cuts the Adam
step after each minibatch whose KL is above 2 x target_kl. With clip 0.3 the step sits at its floor 1e-5 in 67 %
of the iterations.

Idea. Keep the learning rate fixed. Limit the policy change of one rollout in another way: stop the minibatch
updates of this rollout as soon as the approximate KL to the old policy exceeds 1.5 x target_kl.
This is the rule of Stable-Baselines3 (stable_baselines3/ppo/ppo.py:263-268, `target_kl`).

Hypothesis. KL early stopping removes the collapse at clip 0.3 and costs nothing at clip 0.2.
Test: `python -m experiments.run ppo --agent ppo ppo_kl_stop --clip_ratio 0.2 0.3 --seed 0 10 20 --backend slurm`.

Only `update` differs from the course agent. Losses, networks, GAE and gradient clipping are inherited.
"""

from __future__ import annotations

from itertools import chain

import torch
from torch import nn

from exercises.ex3_ppo import PPOAgent, PPOUpdateStats

KL_STOP_FACTOR = 1.5  # stable_baselines3/ppo/ppo.py:267


class PPOKLStopAgent(PPOAgent):
    """PPOAgent with a fixed learning rate and SB3-style KL early stopping."""

    def update(self, rollout_batch) -> PPOUpdateStats:
        sums = {"kl": 0.0, "surrogate": 0.0, "value": 0.0, "entropy": 0.0}
        self.num_minibatch_updates = 0  # of this rollout; a test and the logger read it
        self.stopped_early = False

        for mini_batch in self.mini_batch_generator(rollout_batch):
            self.actor.update_distribution(mini_batch.obs)
            logp = self.actor.get_actions_log_prob(mini_batch.act)
            value = self.critic(mini_batch.obs)
            entropy = self.actor.entropy

            # Approximate KL(old || new) from samples: mean((r - 1) - log r), ppo.py:263-264 of SB3.
            with torch.no_grad():
                log_ratio = logp - mini_batch.logp
                approx_kl = torch.mean((torch.exp(log_ratio) - 1.0) - log_ratio).item()
            if approx_kl > KL_STOP_FACTOR * self.target_kl:
                self.stopped_early = True
                break  # no more updates on this rollout: the policy moved far enough

            surrogate_loss = self.compute_surrogate_loss(logp, mini_batch.logp, mini_batch.adv)
            value_loss = self.compute_value_loss(value, mini_batch.val, mini_batch.ret)
            entropy_loss = self.compute_entropy_loss(entropy)
            loss = surrogate_loss + value_loss + entropy_loss

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(chain(self.actor.parameters(), self.critic.parameters()), self.max_grad_norm)
            self.optimizer.step()

            sums["kl"] += approx_kl
            sums["surrogate"] += surrogate_loss.item()
            sums["value"] += value_loss.item()
            sums["entropy"] += entropy.mean().item()
            self.num_minibatch_updates += 1

        n = max(self.num_minibatch_updates, 1)
        return PPOUpdateStats(mean_kl=sums["kl"] / n, mean_surrogate_loss=sums["surrogate"] / n,
                              mean_value_loss=sums["value"] / n, mean_entropy=sums["entropy"] / n)
