"""The sampler of FLUX 3 Action: shifted grid, Cosmos UniPC order 2 and per-stream guidance.

Independent references: the closed-form shift, the diffusers UniPC scheduler and a Gaussian data
distribution whose flow-matching velocity and ODE solution are known exactly.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

sampling = pytest.importorskip("lerobot.policies.flux3.f3.sampling")


def shifted(sigma, shift=5.0):
    return shift * sigma / (1 + (shift - 1) * sigma)


@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_schedule_is_the_shifted_linear_grid(n):
    sigmas, ticks = sampling.cosmos_unipc_schedule(n, 5.0)
    grid = np.linspace(np.float32(0.999).item(), 0.0, n + 1)[:-1]
    np.testing.assert_allclose(sigmas[:-1].numpy(), shifted(grid), rtol=1e-6)
    assert sigmas[-1].item() == 0.0
    assert ticks.tolist() == [int(s * 1000) for s in shifted(grid)]  # the model sees integer ticks / 1000


def test_released_grids():
    assert sampling.cosmos_unipc_schedule(4, 5.0)[1].tolist() == [999, 937, 833, 624]
    sigma, tick = sampling.cosmos_unipc_schedule(1, 5.0)
    # the single-step variant: timestep 0.999 and the endpoint update from sigma 0.9997998476028442
    assert tick.tolist() == [999]
    assert sigma[0].item() == pytest.approx(0.9997998476028442, abs=1e-9)


def gaussian_velocity(x, sigma, mu, s):
    """E[eps - x0 | x_sigma = x] for x0 ~ N(mu, s^2), eps ~ N(0, 1), x_sigma = sigma eps + (1 - sigma) x0."""
    var = sigma**2 + (1 - sigma) ** 2 * s**2
    r = x - (1 - sigma) * mu
    return sigma / var * r - (mu + (1 - sigma) * s**2 / var * r)


def exact_endpoint(x_start, sigma0, mu, s):
    """The probability-flow ODE keeps the standardized coordinate: x_sigma = (1 - sigma) mu + std_sigma z."""
    std0 = np.sqrt(sigma0**2 + (1 - sigma0) ** 2 * s**2)
    return mu + s * (x_start - (1 - sigma0) * mu) / std0


def run_unipc(x, n, mu, s, shift=5.0):
    calls = []

    def predict(samples, tick):
        calls.append(int(tick))
        sigma = tick.item() / 1000.0  # what the network is told
        return {"a": gaussian_velocity(samples["a"].double(), sigma, mu, s).float()}

    out = sampling.cosmos_unipc_order2({"a": x.clone()}, predict, n_steps=n, shift=shift)["a"]
    return out, calls


def test_unipc_matches_diffusers():
    diffusers = pytest.importorskip("diffusers")
    mu, s = 1.5, 0.3
    x = torch.randn(4096, generator=torch.Generator().manual_seed(0))
    for n in (1, 2, 4, 8, 16):
        ours, calls = run_unipc(x, n, mu, s)
        sched = diffusers.UniPCMultistepScheduler(
            num_train_timesteps=1000, solver_order=2, prediction_type="flow_prediction", use_flow_sigmas=True,
            flow_shift=5.0, predict_x0=True, solver_type="bh2", lower_order_final=True)
        sched.set_timesteps(sigmas=np.linspace(np.float32(0.999).item(), 0.0, n + 1)[:-1])
        y = x.clone()[None]  # diffusers expects a batch dimension
        for tick in sched.timesteps:
            v = gaussian_velocity(y.double(), int(tick) / 1000.0, mu, s).float()
            y = sched.step(v, tick, y).prev_sample
        assert len(calls) == n  # one network evaluation per step: the corrector reuses it
        torch.testing.assert_close(ours, y[0], atol=1e-5, rtol=0)


def test_unipc_converges_to_the_exact_flow_map():
    mu, s = 1.5, 0.3
    x = torch.randn(4096, generator=torch.Generator().manual_seed(1))
    sigma0 = sampling.cosmos_unipc_schedule(1, 5.0)[0][0].item()
    exact = exact_endpoint(x.double().numpy(), sigma0, mu, s)
    errors = []
    for n in (1, 2, 4, 8, 16, 64, 256):
        out, _ = run_unipc(x, n, mu, s)
        errors.append(float(np.abs(out.double().numpy() - exact).mean()))
    assert all(a > b for a, b in zip(errors, errors[1:])), errors
    assert errors[-1] < 0.02 * s, errors
    # At 4 steps the last update goes from sigma 0.62 to 0 and returns the predicted x0, a posterior
    # mean: the samples shrink toward mu (mean error about 0.2 for s = 0.3).
    assert errors[2] > 0.5 * s


def test_guidance_is_per_stream():
    """uc + g (c - uc) per stream: video guidance 4 and action guidance 1 leave the action conditional."""
    def model(*, x_video, x_act, ctx, **_):
        shift = ctx.mean()
        return {"x_video": x_video + shift, "x_act": x_act - shift}

    flow = {"x_video": torch.zeros(2, 3), "x_act": torch.zeros(2, 3)}
    uc = (torch.zeros(1, 4, 2), torch.zeros(1, 4, 4))
    c = (torch.ones(1, 4, 2), torch.zeros(1, 4, 4))
    out = sampling.cfg_two_pass(model, flow, {}, {}, uc, c, {"x_video": 4.0, "x_act": 1.0})
    torch.testing.assert_close(out["x_video"], torch.full((2, 3), 4.0))  # 0 + 4 (1 - 0)
    torch.testing.assert_close(out["x_act"], torch.full((2, 3), -1.0))  # the conditional prediction


def test_network_evaluations_per_chunk():
    """root: 4 steps x 2 passes; gd: guidance 1 runs one pass per step (modeling_flux3 _sample); sd: 1."""
    from vla.flux3_action import pins

    def evals(variant):
        steps = pins.VARIANTS[variant]["steps"]
        two_pass = any(g != 1.0 for g in pins.VARIANTS[variant]["guidance"])
        return steps * (2 if two_pass else 1)

    assert [evals(v) for v in ("root", "gd", "sd")] == [8, 4, 1]
