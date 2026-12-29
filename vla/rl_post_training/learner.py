"""The learner (ours): decoupled PPO-clip on the denoising chains, with truncated importance weights.

Runs in the policy environment on one GPU. It needs no RADIO: the trajectories hold the RADIO features.
Trainable: every weight of the upstream NemotronVLA head (projections, state encoder, fusion, diffusion head),
3.37 M numbers. Frozen: RADIO (not loaded here) and the stored Nemotron text vectors (a buffer, not a parameter).

One update (algorithms.py has the loss):
  1. log pi_prox of every transition with the weights at the start of the update (version v);
  2. importance weight w = min(pi_prox / mu, rho_bar); mu = the behavior log-probability stored by the actor;
  3. `epochs` passes over the batch in `minibatches` parts; Adam; gradient-norm clip;
     stop early when the mean approximate KL of a pass exceeds target_kl;
  4. version v + 1.
Staleness of a sample = v - (version of the weights that sampled it).
"""

from __future__ import annotations

import time

import numpy as np
import torch

from vla.nemotron_vla import encoders, hub, pins as nv_pins, upstream

from . import algorithms
from .chain import ChainPolicy, weights_digest


class Learner:
    def __init__(self, checkpoint, cfg: dict, sigma_min: float, seed: int, device: str = "cuda"):
        encoders.deterministic(seed)
        self.device = device
        self.cfg = dict(cfg)
        self.seed = int(seed)
        self.base_checkpoint = str(checkpoint)
        self.policy = ChainPolicy.load(checkpoint, sigma_min, device)
        self.params = [p for p in self.policy.model.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(self.params, lr=self.cfg["lr"])
        T = self.policy.T
        self.clip = torch.tensor(algorithms.clip_schedule(T, cfg["clip"], cfg["clip_base"], cfg["clip_rate"]),
                                 dtype=torch.float32, device=device)
        self.version = 0

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.params))

    def weights(self) -> tuple[int, dict]:
        return self.version, {k: v.detach().cpu().clone() for k, v in self.policy.model.state_dict().items()}

    def digest(self) -> str:
        return weights_digest(self.policy.model.state_dict())

    def _tensors(self, episodes: list[dict], adv: np.ndarray) -> dict:
        cat = {k: np.concatenate([e[k] for e in episodes]) for k in ("features", "state", "chain", "logp",
                                                                       "version", "text_idx")}
        steps = np.array([len(e["logp"]) for e in episodes])
        a = np.repeat(np.asarray(adv, np.float32), steps)
        d = self.device
        return {"vis": torch.from_numpy(cat["features"]).to(d), "state": torch.from_numpy(cat["state"]).to(d),
                "chain": torch.from_numpy(cat["chain"]).to(d), "logp_mu": torch.from_numpy(cat["logp"]).to(d),
                "text": torch.from_numpy(cat["text_idx"]).to(d), "adv": torch.from_numpy(a).to(d),
                "version": cat["version"]}

    @torch.no_grad()
    def _logp_all(self, b: dict, chunk: int = 8192) -> torch.Tensor:
        out = []
        for s in range(0, len(b["adv"]), chunk):
            sl = slice(s, s + chunk)
            out.append(self.policy.logp(b["vis"][sl], b["text"][sl], b["state"][sl], b["chain"][sl]))
        return torch.cat(out)

    def update(self, episodes: list[dict], adv) -> dict:
        """episodes: arrays of finished episodes (env_worker.finish); adv: one advantage for each episode."""
        t0 = time.time()
        cfg = self.cfg
        b = self._tensors(episodes, adv)
        n = len(b["adv"])
        staleness = self.version - b["version"]
        logp_prox = self._logp_all(b)
        behavior_gap = (logp_prox - b["logp_mu"])[torch.from_numpy(staleness == 0).to(self.device)]
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + self.version)
        mb = max(1, n // cfg["minibatches"])
        hist = {"loss": [], "approx_kl": [], "clip_frac": [], "is_weight_mean": [], "is_truncated_frac": [],
                "grad_norm": []}
        epochs_run = 0
        for epoch in range(cfg["epochs"]):
            order = torch.randperm(n, generator=g).to(self.device)
            kls = []
            for s in range(0, n - mb + 1, mb):
                idx = order[s:s + mb]
                logp_new = self.policy.logp(b["vis"][idx], b["text"][idx], b["state"][idx], b["chain"][idx])
                loss, st = algorithms.ppo_loss(logp_new, logp_prox[idx], b["logp_mu"][idx], b["adv"][idx],
                                               self.clip, cfg["is_clip"])
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(self.params, max_norm=cfg["grad_clip"])
                self.opt.step()
                hist["loss"].append(float(loss.detach()))
                hist["grad_norm"].append(float(gn))
                for k in ("approx_kl", "clip_frac", "is_weight_mean", "is_truncated_frac"):
                    hist[k].append(st[k])
                kls.append(st["approx_kl"])
            epochs_run += 1
            if cfg.get("target_kl") and float(np.mean(kls)) > cfg["target_kl"]:
                break
        self.version += 1
        values, counts = np.unique(staleness, return_counts=True)
        return {"version": self.version, "samples": int(n), "episodes": len(episodes), "epochs": epochs_run,
                "seconds": round(time.time() - t0, 3),
                "staleness": {int(v): int(c) for v, c in zip(values, counts)},
                "behavior_logp_gap_abs_max": float(behavior_gap.abs().max()) if behavior_gap.numel() else None,
                **{k: float(np.mean(v)) for k, v in hist.items()},
                "approx_kl_last": hist["approx_kl"][-1], "weights_digest": self.digest()}

    def update_from(self, adv: list, *episodes: dict) -> dict:
        """Ray entry point: the episode arrays come as top-level arguments, so Ray fetches them for us."""
        return self.update(list(episodes), np.asarray(adv, np.float32))

    # ---- checkpoints ------------------------------------------------------------------------------------
    def state(self) -> dict:
        return {"version": self.version, "model": self.policy.model.state_dict(), "opt": self.opt.state_dict()}

    def load_state(self, st: dict) -> int:
        self.policy.model.load_state_dict(st["model"])
        self.opt.load_state_dict(st["opt"])
        self.version = int(st["version"])
        return self.version

    def export(self, path, name: str, meta: dict) -> str:
        """Write a checkpoint in the format of vla/nemotron_vla/train.py, so serve.py and the deploy protocol load it."""
        ck = hub.load(self.base_checkpoint)
        if ck["upstream_models_sha256"] != upstream.models().SOURCE_SHA256 or ck["upstream_commit"] != nv_pins.UPSTREAM_COMMIT:
            raise SystemExit("[learner] base checkpoint and upstream code differ")
        _, sd = self.weights()
        ck.update(name=name, state_dict=sd, weights_digest=weights_digest(sd), rl=dict(meta, version=self.version,
                  base_checkpoint_digest=ck.get("weights_digest")))
        torch.save(ck, path)
        return ck["weights_digest"]
