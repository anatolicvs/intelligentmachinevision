"""The diffusion head of Nemotron-VLA as a stochastic policy with an exact log-probability (ours).

Upstream `DiffusionPolicyHead.sample` (third_party/nemotron-vla, models.py, lines 408 to 435) starts with
x from N(0, I) and makes T = 20 reverse steps. Step k (k = T-1 ... 0) computes

    x0_hat = (x - sqrt(1 - abar_k) * eps(x, k, c)) / sqrt(abar_k)
    x      = sqrt(alpha_k) * x0_hat + sqrt(beta_k) * z        (k > 0)
    x      = x0_hat                                           (k = 0, no noise)

Each step with noise is a Gaussian transition with a known mean and standard deviation. DPPO (Ren et al.
2024, arXiv 2409.00588) uses this: the denoising chain is a sequence of Gaussian actions, so its probability is
the product of the step densities. We follow DPPO in two points:
- the standard deviation of each step has a floor sigma_min (DPPO: min_sampling_denoising_std and
  min_logprob_denoising_std, both 0.1). The floor gives exploration noise where beta_k is small;
- the last step k = 0 also gets noise with standard deviation sigma_min, so the action itself has a density.

The chain of one action is stored as an array (T + 1, A): row 0 is the start noise x_T, row j is the state after
reverse step j (step index k = T - j), row T is the action in normalized units. Row 0 does not depend on the
weights, so the log-probability of a chain is the sum of the T transition densities (rows 1..T).

Everything in this file uses the upstream model unchanged: `_fuse`, `diffusion_head.denoise_net` and the
schedule buffers `betas`, `alphas`, `alpha_bar`.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from vla.nemotron_vla import data, upstream


def step_indices(T: int) -> list[int]:
    """The upstream step index k of each transition j = 1..T: T-1, T-2, ..., 0."""
    return list(range(T - 1, -1, -1))


def step_stds(head, sigma_min: float) -> torch.Tensor:
    """Standard deviation of transition j = 1..T (shape (T,)): max(sqrt(beta_k), sigma_min); sigma_min at k = 0."""
    T = head.cfg.T
    ks = torch.tensor(step_indices(T), device=head.betas.device)
    std = torch.sqrt(head.betas[ks]).clamp(min=sigma_min)
    std[ks == 0] = sigma_min
    return std


def transition_means(head, x_prev: torch.Tensor, ks: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
    """Mean of x_{k} given x_{k+1} = x_prev for step index k (each row its own k). Upstream lines 420 to 433."""
    eps = head.denoise_net(x_prev, ks, cond)
    ab = head.alpha_bar[ks].unsqueeze(-1)
    x0 = (x_prev - torch.sqrt(1.0 - ab) * eps) / torch.sqrt(ab)
    scale = torch.where((ks > 0).unsqueeze(-1), torch.sqrt(head.alphas[ks]).unsqueeze(-1), torch.ones_like(ab))
    return scale * x0


def gaussian_logp(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """log N(x; mean, std^2 I), summed over the last axis. std broadcasts against x."""
    z = (x - mean) / std
    return (-0.5 * z * z - torch.log(std) - 0.5 * math.log(2.0 * math.pi)).sum(-1)


def sample_chain(head, cond: torch.Tensor, noise: torch.Tensor, sigma_min: float):
    """Sample one chain for each row of cond with the given standard normal noise (B, T + 1, A).

    Returns (chain (B, T + 1, A), logp (B, T)). noise[:, 0] is the start x_T, noise[:, j] drives transition j.
    """
    B, T = cond.shape[0], head.cfg.T
    std = step_stds(head, sigma_min)
    x = noise[:, 0]
    rows, logps = [x], []
    for j, k in enumerate(step_indices(T), start=1):
        ks = torch.full((B,), k, device=cond.device, dtype=torch.long)
        mean = transition_means(head, x, ks, cond)
        x = mean + std[j - 1] * noise[:, j]
        rows.append(x)
        logps.append(gaussian_logp(x, mean, std[j - 1]))
    return torch.stack(rows, dim=1), torch.stack(logps, dim=1)


def chain_logp(head, cond: torch.Tensor, chain: torch.Tensor, sigma_min: float) -> torch.Tensor:
    """log-density of each transition of stored chains (B, T + 1, A) under the current weights: (B, T).

    One call of the denoiser on B * T rows, so the learner evaluates a whole batch at once.
    """
    B, T1, A = chain.shape
    T = T1 - 1
    ks = torch.tensor(step_indices(T), device=chain.device).repeat(B)                 # (B * T,)
    x_prev = chain[:, :-1].reshape(B * T, A)
    c = cond.unsqueeze(1).expand(B, T, cond.shape[-1]).reshape(B * T, -1)   # backward: a plain sum
    mean = transition_means(head, x_prev, ks, c).reshape(B, T, A)
    std = step_stds(head, sigma_min).view(1, T, 1)
    return gaussian_logp(chain[:, 1:], mean, std)


class ChainPolicy(torch.nn.Module):
    """The trainable part of a Nemotron-VLA checkpoint (train.py format) with chain sampling and log-probabilities.

    Inputs are frozen features: the RADIO summary of each camera (concatenated), the state columns of the
    checkpoint and the index of the instruction in the checkpoint's text table. The module holds no RADIO.
    It always runs in eval mode: the dropout of the upstream fusion stays off in sampling and in learning, so
    the behavior policy and the learner compute the same function.
    """

    def __init__(self, ckpt: dict, sigma_min: float):
        super().__init__()
        cfg = ckpt["config"]
        m = upstream.models()
        if ckpt["upstream_models_sha256"] != m.SOURCE_SHA256:
            raise SystemExit("[chain] the checkpoint was trained with another upstream models.py")
        self.model = m.NemotronVLA(radio_dim=cfg["radio_dim"], nemotron_dim=cfg["nemotron_dim"],
                                   state_dim=cfg["state_dim"], action_dim=cfg["action_dim"], d_model=cfg["d_model"],
                                   n_heads=cfg["n_heads"], diffusion_T=cfg["diffusion_T"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.sigma_min = float(sigma_min)
        self.cameras = list(ckpt["cameras"])
        self.slices = [tuple(s) for s in ckpt["state_slices"]]
        self.norm = ckpt["norm"]
        self.texts = list(ckpt["texts"])
        self.register_buffer("text_emb", torch.from_numpy(np.asarray(ckpt["text_emb"], np.float32)))
        self.T = int(cfg["diffusion_T"])
        self.action_dim = int(cfg["action_dim"])

    @classmethod
    def load(cls, path, sigma_min: float, device: str = "cpu") -> "ChainPolicy":
        from vla.nemotron_vla import hub
        ck = hub.load(path)                       # a train.py .pt file or a Hub folder (safetensors + config.json)
        return cls(ck, sigma_min).to(device)

    def train(self, mode: bool = True):          # noqa: D401 - eval mode always (see the class text)
        return super().train(False)

    @property
    def head(self):
        return self.model.diffusion_head

    def text_index(self, instruction: str) -> int:
        try:
            return self.texts.index(instruction)
        except ValueError:
            raise KeyError(f"instruction {instruction!r} has no Nemotron vector in the checkpoint") from None

    def state(self, obs: np.ndarray) -> np.ndarray:
        """Full observations (B, 24) -> normalized state columns of the checkpoint (B, S), float32."""
        o = np.asarray(obs, np.float32)
        s = o if not self.slices else np.concatenate([o[:, a:b] for a, b in self.slices], axis=1)
        return data.normalize(s, self.norm["state"])

    def action(self, x0: np.ndarray) -> np.ndarray:
        """Normalized actions (B, A) -> joint targets (B, A)."""
        return data.denormalize(x0, self.norm["action"])

    def cond(self, vis: torch.Tensor, text_idx: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.model._fuse(vis, self.text_emb[text_idx], state)

    @torch.no_grad()
    def sample(self, vis, text_idx, state, noise):
        """(chain (B, T + 1, A), logp (B, T)) for features, text indices, normalized states and noise."""
        return sample_chain(self.head, self.cond(vis, text_idx, state), noise, self.sigma_min)

    def logp(self, vis, text_idx, state, chain) -> torch.Tensor:
        """(B, T) log-densities of stored chains; differentiable."""
        return chain_logp(self.head, self.cond(vis, text_idx, state), chain, self.sigma_min)


def weights_digest(state_dict: dict) -> str:
    import hashlib
    h = hashlib.sha256()
    for k, v in sorted(state_dict.items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
