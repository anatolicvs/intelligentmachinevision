"""The phase of a periodic motion, with the equations of the DeepPhase paper, in NumPy.

Starke, Mason, Komura, "DeepPhase: Periodic Autoencoders for Learning Motion Phase Manifolds",
SIGGRAPH 2022, section 3.1. A window of a curve is described by four numbers: amplitude A, frequency F,
offset B and phase shift S. Equations 2 and 3 take A, F and B from the Fourier transform of the window.
Equation 5 builds the sinusoid back. Equation 8 turns A and S into a point on the phase manifold.

No file of the upstream framework is used here. The upstream model that carries the name
(ai4animation/AI/Models/PeriodicAutoencoder.py) predicts F and A with network heads and has no FFT layer.
"""

from __future__ import annotations

import numpy as np


def window_times(n, dt):
    """The centered time window of the paper (footnote 1): n evenly spaced samples around 0, in seconds."""
    return (np.arange(n) - (n - 1) / 2.0) * dt


def fft_parameters(curves, dt):
    """Amplitude A, frequency F (Hz) and offset B of each curve in a window. Equations 2 and 3.

    curves (..., N) holds N samples, dt seconds apart. Each result has shape (...,).
    p_j = 2/N |c_j|^2;  A = sqrt(2/N sum_j p_j);  F = sum_j f_j p_j / sum_j p_j;  B = c_0 / N,  j = 1..K.
    """
    curves = np.asarray(curves, dtype=float)
    n = curves.shape[-1]
    c = np.fft.rfft(curves, axis=-1)
    freqs = np.fft.rfftfreq(n, dt)
    power = (2.0 / n) * np.abs(c[..., 1:]) ** 2
    total = power.sum(axis=-1)
    amplitude = np.sqrt((2.0 / n) * total)
    frequency = (power * freqs[1:]).sum(axis=-1) / np.maximum(total, 1e-12)
    offset = c[..., 0].real / n
    return amplitude, frequency, offset


def peak_phase(curves, dt):
    """Phase shift S in cycles from the largest Fourier bin, for a curve A sin(2 pi (F t - S)) + B.

    The paper learns S with one linear layer and atan2 (equation 4). For a clean sinusoid the Fourier
    bin gives the same value in closed form. The lesson uses this as a check of the learned phase.
    """
    curves = np.asarray(curves, dtype=float)
    n = curves.shape[-1]
    c = np.fft.rfft(curves, axis=-1)
    k = np.argmax(np.abs(c[..., 1:]), axis=-1) + 1
    peak = np.take_along_axis(c, k[..., None], axis=-1)[..., 0]
    # The window is centered: sample i sits at t_i = (i - (N-1)/2) dt. Move the phase of the bin to t = 0.
    angle = np.angle(peak) + np.pi * k * (n - 1) / n
    # x(t) = a cos(2 pi f t + angle) = a sin(2 pi (f t - S)) with S = -(angle + pi/2) / (2 pi).
    return (-(angle + np.pi / 2.0) / (2.0 * np.pi)) % 1.0


def sinusoid(times, amplitude, frequency, offset, shift):
    """Equation 5: A sin(2 pi (F t - S)) + B. The parameters broadcast against a last axis of times."""
    a, f, b, s = (np.asarray(v, dtype=float)[..., None] for v in (amplitude, frequency, offset, shift))
    return a * np.sin(2.0 * np.pi * (f * np.asarray(times, dtype=float) - s)) + b


def manifold(amplitude, shift):
    """Equation 8: the point (A sin(2 pi S), A cos(2 pi S)) of each channel. Shape (..., M, 2)."""
    amplitude = np.asarray(amplitude, dtype=float)
    angle = 2.0 * np.pi * np.asarray(shift, dtype=float)
    return np.stack([amplitude * np.sin(angle), amplitude * np.cos(angle)], axis=-1)


def advance(point, frequency, dt):
    """Moves a manifold point forward by dt seconds at the given frequency (Hz). First half of equation 9.

    With equation 5 the shift S falls by F dt in each step, so the point turns by -2 pi F dt.
    """
    theta = -2.0 * np.pi * np.asarray(frequency, dtype=float) * dt
    c, s = np.cos(theta), np.sin(theta)
    x, y = point[..., 0], point[..., 1]  # (A sin, A cos)
    return np.stack([x * c + y * s, -x * s + y * c], axis=-1)


def circular_error(a, b):
    """Smallest distance between two phases in cycles, in 0..0.5."""
    d = (np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) % 1.0
    return np.minimum(d, 1.0 - d)
