"""Physics from observed motion: closed-form estimates and the loop "simulate, compare, refine" in the twin.

Paper: Gu et al., "Real2Worlds2Real", arXiv 2611.31098, section "Physical Parameter Inference" and Table 3.
The paper says: the agent sets candidate ranges, resets the scene, applies the parameters, verifies the effective
parameters, records the trajectories and aligns them with the real observation. `twin_fit_*` does these steps.
The upstream code for real video is in `physics/video/` and `physics/process/` of the upstream repository.
This file holds no upstream code.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy import optimize

from integrations.real2worlds2real import worlds
from integrations.real2worlds2real.worlds import G

FRICTION_RANGE = (0.05, 1.5)     # the bounds of `support.static_friction` in the upstream parameter bank
FRICTION_PRIOR = 0.5             # the default of that parameter
MUJOCO_DEFAULT_FRICTION = 1.0    # the sliding friction of a MuJoCo geom when a model sets nothing


# ----------------------------------------------------------------------------------------------- closed forms

def slide_curve(t, speed, decel):
    """Position of a body that starts with `speed` and loses `decel` each second until it stops."""
    tau = np.clip(t, 0.0, max(speed, 0.0) / max(decel, 1e-9))
    return speed * tau - 0.5 * decel * tau**2


def closed_form_slide(t, x):
    """Friction from a slide to rest on a level table: the deceleration is mu * g. The mass cancels."""
    distance = max(float(np.mean(x[-3:]) - x[0]), 1e-3)
    best = None
    for part in (0.3, 0.5, 0.7, 1.0):          # the stop time is the nonlinear unknown: several starts
        stop = part * (t[-1] - t[0])
        fit = optimize.least_squares(lambda p: slide_curve(t - t[0], p[0], p[1]) - (x - x[0]),
                                     [2 * distance / stop, 2 * distance / stop**2])
        if best is None or fit.cost < best.cost:
            best = fit
    speed, decel = best.x
    return {"friction": float(decel / G), "speed": float(speed), "rms": float(np.sqrt(2 * best.cost / len(t)))}


def closed_form_incline(t, x, tilt):
    """Friction from a slide that starts at rest on a tilted table: a = g (sin(tilt) - mu cos(tilt))."""
    tt = t - t[0]
    accel = 2.0 * float(np.sum(tt**2 * (x - x[0])) / np.sum(tt**4))     # least squares of x = a t^2 / 2
    return {"friction": float(np.tan(tilt) - accel / (G * np.cos(tilt))), "acceleration": accel}


def measure_period(t, angle):
    """Period of a swing: fit a decaying cosine. The start value comes from the largest Fourier term."""
    a = angle - angle.mean()
    freqs = np.fft.rfftfreq(len(t), t[1] - t[0])
    start = 2 * np.pi * freqs[1 + int(np.argmax(np.abs(np.fft.rfft(a))[1:]))]
    best = None
    for omega0 in start * np.linspace(0.8, 1.2, 9):

        def residual(p):
            amp, omega, phase, decay, offset = p
            return amp * np.exp(-decay * (t - t[0])) * np.cos(omega * (t - t[0]) + phase) + offset - angle

        fit = optimize.least_squares(residual, [np.ptp(a) / 2, omega0, 0.0, 0.0, angle.mean()])
        if best is None or fit.cost < best.cost:
            best = fit
    return float(2 * np.pi / abs(best.x[1]))


def closed_form_pendulum(t, angle):
    """Length from the period with the point-mass formula T0 = 2 pi sqrt(L / g) (paper, appendix on Table 3)."""
    period = measure_period(t, angle)
    return {"length": float(G * (period / (2 * np.pi)) ** 2), "period": period}


# --------------------------------------------------------------------------------- simulate, compare, refine

@dataclasses.dataclass
class Fit:
    values: dict                 # the best parameters
    loss: float                  # RMS difference of the twin track and the observed track
    history: list                # the best loss after each twin rollout
    evaluations: int             # the number of twin rollouts


def refine(loss, start: dict, ranges: dict, max_rollouts=300) -> Fit:
    """Search the candidate ranges for the parameters with the smallest loss. Each loss call is one twin rollout.

    The search is the Nelder-Mead simplex method: it needs no gradient, so a simulator can be the loss function.
    """
    names = list(start)
    history = []

    def objective(point):
        value = float(loss(dict(zip(names, (float(v) for v in point)))))
        history.append(min(value, history[-1]) if history else value)
        return value

    result = optimize.minimize(objective, [start[k] for k in names], method="Nelder-Mead",
                               bounds=[ranges[k] for k in names],
                               options={"xatol": 1e-4, "fatol": 1e-7, "maxfev": max_rollouts})
    return Fit(dict(zip(names, (float(v) for v in result.x))), float(result.fun), history, len(history))


def _rms(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def set_and_verify_friction(model, friction):
    """Apply a friction value to the twin and read back what the solver uses. A difference is an error."""
    worlds.apply_friction(model, friction)
    used = worlds.effective_friction(model)
    if abs(used - friction) > 1e-9:
        raise RuntimeError(f"The twin uses friction {used}, not the requested {friction}")
    return used


def first_speed(t, x, frames=5):
    """A rough release speed from the first frames. It is the start value of the search, not the result."""
    return float((x[frames] - x[0]) / (t[frames] - t[0]))


def twin_fit_slide(t, x, tilt=0.0, release=True, friction_range=FRICTION_RANGE, speed_range=(0.0, 3.0)):
    """Find the friction (and the release speed) for which the twin repeats the observed slide."""
    model = worlds.slide_model(worlds.SlideSpec(friction=FRICTION_PRIOR, tilt=tilt))
    duration = float(t[-1] - t[0])

    def loss(values):
        set_and_verify_friction(model, values["friction"])
        return _rms(worlds.rollout_slide(model, values.get("speed", 0.0), duration)[1], x - x[0])

    lo, hi = friction_range
    start = {"friction": FRICTION_PRIOR if lo < FRICTION_PRIOR < hi else 0.5 * (lo + hi)}
    ranges = {"friction": friction_range}
    if release:
        start["speed"] = float(np.clip(first_speed(t, x) + 0.2, *speed_range))
        ranges["speed"] = speed_range
    return refine(loss, start, ranges)


def twin_fit_pendulum(t, angle, length_prior, length_range, angle_window=0.05):
    """Find the length and the start angle for which the twin repeats the observed swing."""
    duration = float(t[-1] - t[0])

    def loss(values):
        model = worlds.pendulum_model(worlds.PendulumSpec(length=values["length"]))
        return _rms(worlds.rollout_pendulum(model, values["angle0"], duration)[1], angle)

    angle0 = float(np.mean(angle[:2]))
    return refine(loss, {"length": length_prior, "angle0": angle0},
                  {"length": length_range, "angle0": (angle0 - angle_window, angle0 + angle_window)})


# -------------------------------------------------------------------------------------------------- measures

def relative_error(estimate, truth):
    """Absolute relative error in percent (paper, appendix on Table 3)."""
    return float(100.0 * abs(estimate - truth) / abs(truth))


def friction_bounds(hold_tilt, slide_tilt):
    """A puck that holds at `hold_tilt` and slides at `slide_tilt` gives tan(hold) <= mu < tan(slide)."""
    return float(np.tan(hold_tilt)), float(np.tan(slide_tilt))


def violates_bounds(friction, bounds):
    return not (bounds[0] <= friction < bounds[1])


def predict_stop_distance(friction, speed):
    """The twin runs a new trial: the distance of a slide with a known release speed."""
    return worlds.stop_distance(worlds.slide_model(worlds.SlideSpec(friction=friction)), speed)


def predict_incline_distance(friction, tilt, duration):
    model = worlds.slide_model(worlds.SlideSpec(friction=friction, tilt=tilt))
    return float(worlds.rollout_slide(model, 0.0, duration)[1][-1])


def predict_period(length, angle0, duration=8.0):
    model = worlds.pendulum_model(worlds.PendulumSpec(length=length))
    return measure_period(*worlds.rollout_pendulum(model, angle0, duration))
