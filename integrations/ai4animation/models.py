"""Three small networks of the lesson, in PyTorch, written from the equations of the papers.

  Regressor            a plain network trained with the mean squared error: the baseline.
  CodebookMatching     Starke et al., "Categorical Codebook Matching for Embodied Character Controllers",
                       SIGGRAPH 2024, equations 1 to 5.
  PeriodicAutoencoder  Starke, Mason, Komura, "DeepPhase", SIGGRAPH 2022, equations 1 to 8.

The upstream framework (third_party/ai4animationpy) has the license CC BY-NC 4.0. This file holds no line
of it. Where our choice differs from the upstream code, a comment says so.
"""

from __future__ import annotations

import math

import torch
from torch import nn

torch.set_num_threads(2)  # the lesson runs on a shared machine


def mlp(n_in, n_out, hidden=128, layers=2):
    """Fully connected layers with ELU, the activation of both papers."""
    dims = [n_in] + [hidden] * layers
    parts = []
    for a, b in zip(dims[:-1], dims[1:]):
        parts += [nn.Linear(a, b), nn.ELU()]
    return nn.Sequential(*parts, nn.Linear(dims[-1], n_out))


class Scaler(nn.Module):
    """Subtracts the mean and divides by the standard deviation of the training data."""

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def fit(self, data):
        self.mean.copy_(data.mean(0))
        self.std.copy_(data.std(0).clamp_min(1e-3))

    def forward(self, data):
        return (data - self.mean) / self.std

    def inverse(self, data):
        return data * self.std + self.mean


class Regressor(nn.Module):
    """X -> Y with the mean squared error. For two equally likely answers it learns their mean."""

    def __init__(self, x_dim, y_dim, hidden=128):
        super().__init__()
        self.x_scale, self.y_scale = Scaler(x_dim), Scaler(y_dim)
        self.net = mlp(x_dim, y_dim, hidden)

    def fit_scalers(self, x, y):
        self.x_scale.fit(x)
        self.y_scale.fit(y)

    def loss(self, x, y):
        return {"mse": torch.mean((self.net(self.x_scale(x)) - self.y_scale(y)) ** 2)}

    @torch.no_grad()
    def sample(self, x, k=1, generator=None):
        y = self.y_scale.inverse(self.net(self.x_scale(x)))
        return y[:, None, :].expand(-1, k, -1)


def gumbel_codes(logits, generator=None, hard=True, temperature=1.0):
    """One sample of a categorical code for each channel. logits (..., channels, classes).

    Gumbel-softmax: add Gumbel noise, then softmax. hard=True returns one-hot rows and lets the gradient
    pass through the soft values (the straight-through estimator that section 3.3 of the paper names).
    """
    u = torch.rand(logits.shape, generator=generator, device=logits.device).clamp(1e-10, 1.0 - 1e-10)
    soft = torch.softmax((logits - torch.log(-torch.log(u))) / temperature, dim=-1)
    if not hard:
        return soft
    one_hot = torch.zeros_like(soft).scatter_(-1, soft.argmax(-1, keepdim=True), 1.0)
    return (one_hot - soft).detach() + soft


class CodebookMatching(nn.Module):
    """Two encoders that must agree on a categorical code, and one decoder (equation 1 of the paper).

    training:   Y -> Z_y -> Y'   and   X -> Z_x   with   Z_x ~ Z_y
    inference:  X -> Z_x -> Y
    The code has `channels` rows; each row is a probability vector over `classes` entries.
    """

    def __init__(self, x_dim, y_dim, channels=8, classes=8, hidden=128, hard=True):
        super().__init__()
        self.channels, self.classes, self.hard = channels, classes, hard
        self.x_scale, self.y_scale = Scaler(x_dim), Scaler(y_dim)
        self.encoder = mlp(y_dim, channels * classes, hidden)  # Y -> logits of Z_y
        self.estimator = mlp(x_dim, channels * classes, hidden)  # X -> logits of Z_x
        self.decoder = mlp(channels * classes, y_dim, hidden)  # code -> Y

    def fit_scalers(self, x, y):
        self.x_scale.fit(x)
        self.y_scale.fit(y)

    def _rows(self, flat):
        return flat.reshape(flat.shape[:-1] + (self.channels, self.classes))

    def loss(self, x, y, generator=None):
        yn = self.y_scale(y)
        logits_y = self._rows(self.encoder(yn))
        code = gumbel_codes(logits_y, generator, self.hard)
        rebuilt = self.decoder(code.flatten(-2))
        rec = torch.mean((rebuilt - yn) ** 2)  # equation 2
        logits_x = self._rows(self.estimator(self.x_scale(x)))
        match = torch.mean((torch.softmax(logits_x, -1) - torch.softmax(logits_y, -1)) ** 2)  # equation 3
        return {"reconstruction": rec, "matching": match}  # equation 5 is their sum

    @torch.no_grad()
    def probabilities(self, x):
        """The predicted probability of each code entry, shape (B, channels, classes)."""
        return torch.softmax(self._rows(self.estimator(self.x_scale(x))), -1)

    @torch.no_grad()
    def sample(self, x, k=1, generator=None):
        """k candidate outputs for each input: sample k codes from Z_x and decode them. Shape (B, k, y_dim)."""
        logits = self._rows(self.estimator(self.x_scale(x)))[:, None].expand(-1, k, -1, -1)
        code = gumbel_codes(logits, generator, hard=True)
        return self.y_scale.inverse(self.decoder(code.flatten(-2)))

    @torch.no_grad()
    def reconstruct(self, y):
        """Y -> most likely code of Z_y -> Y'. Shows what the code book can hold."""
        logits = self._rows(self.encoder(self.y_scale(y)))
        code = torch.zeros_like(logits).scatter_(-1, logits.argmax(-1, keepdim=True), 1.0)
        return self.y_scale.inverse(self.decoder(code.flatten(-2)))


class PeriodicAutoencoder(nn.Module):
    """An autoencoder whose latent curves must be sinusoids (DeepPhase, section 3.1).

    input   (B, D, N): D curves over a centered window of N samples
    latent  (B, M, N): M curves, each replaced by A sin(2 pi (F t - S)) + B
    A, F and B come from an FFT of the latent curve (equations 2 and 3). S comes from one linear layer
    and atan2 (equation 4). fft_layer=False predicts A and F with linear layers instead; the paper
    reports that this variant gives a noisy phase, and the upstream Python model takes this second way.
    """

    def __init__(self, curves, channels, samples, window, hidden=None, fft_layer=True):
        super().__init__()
        assert samples % 2 == 1, "the window needs a center sample"
        hidden = hidden or curves
        self.channels, self.samples, self.window, self.fft_layer = channels, samples, window, fft_layer
        dt = window / (samples - 1)
        self.register_buffer("times", (torch.arange(samples) - (samples - 1) / 2.0) * dt)
        self.register_buffer("freqs", torch.fft.rfftfreq(samples, dt)[1:])
        pad = (samples - 1) // 2  # our choice: one kernel spans the window; the paper gives no kernel size
        self.encode = nn.Sequential(
            nn.Conv1d(curves, hidden, samples, padding=pad), nn.BatchNorm1d(hidden), nn.Tanh(),
            nn.Conv1d(hidden, channels, samples, padding=pad), nn.BatchNorm1d(channels), nn.Tanh())
        self.shift = nn.ModuleList(nn.Linear(samples, 2) for _ in range(channels))
        self.shift_norm = nn.ModuleList(nn.BatchNorm1d(2) for _ in range(channels))
        self.heads = None if fft_layer else nn.Linear(channels * samples, 2 * channels)
        self.decode = nn.Sequential(
            nn.Conv1d(channels, hidden, samples, padding=pad), nn.BatchNorm1d(hidden), nn.Tanh(),
            nn.Conv1d(hidden, curves, samples, padding=pad))

    def parameters_of(self, x):
        """A, F (Hz), B and S (cycles) of each latent channel, each of shape (B, M)."""
        latent = self.encode(x)
        n = self.samples
        c = torch.fft.rfft(latent, dim=-1)
        power = (2.0 / n) * c[..., 1:].abs() ** 2
        total = power.sum(-1)
        offset = c[..., 0].real / n
        if self.fft_layer:
            amplitude = torch.sqrt((2.0 / n) * total + 1e-12)
            frequency = (power * self.freqs).sum(-1) / (total + 1e-12)
        else:
            raw = self.heads(latent.flatten(1))
            amplitude = torch.nn.functional.softplus(raw[:, : self.channels])
            frequency = torch.nn.functional.softplus(raw[:, self.channels:])
        vectors = [norm(layer(latent[:, i])) for i, (layer, norm) in enumerate(zip(self.shift, self.shift_norm))]
        vectors = torch.stack(vectors, 1)
        shift = torch.atan2(vectors[..., 1], vectors[..., 0]) / (2.0 * math.pi)
        return amplitude, frequency, offset, shift

    def forward(self, x):
        a, f, b, s = self.parameters_of(x)
        angle = 2.0 * math.pi * (f[..., None] * self.times - s[..., None])
        periodic = a[..., None] * torch.sin(angle) + b[..., None]  # equation 5
        return self.decode(periodic), (a, f, b, s)

    def loss(self, x, _y=None):
        return {"mse": torch.mean((self.forward(x)[0] - x) ** 2)}  # equation 7


def fit(model, data, steps, batch=64, lr=1e-3, seed=0, weight_decay=1e-4, log=None):
    """Trains with AdamW and a cosine learning rate, the optimizer family of both papers.

    data is a tuple of tensors with one row for each sample. Returns the loss terms of the last 50 steps.
    """
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    model.train()
    history = []
    n = data[0].shape[0]
    for step in range(steps):
        rows = torch.randint(0, n, (batch,), generator=gen)
        terms = model.loss(*(d[rows] for d in data))
        opt.zero_grad()
        sum(terms.values()).backward()
        opt.step()
        schedule.step()
        history.append({k: float(v) for k, v in terms.items()})
        if log and (step + 1) % log == 0:
            print(f"  step {step + 1}: " + ", ".join(f"{k} {v:.4f}" for k, v in history[-1].items()), flush=True)
    model.eval()
    last = history[-50:]
    return {k: sum(h[k] for h in last) / len(last) for k in last[0]}
