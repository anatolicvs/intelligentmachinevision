"""Lab 1: one Warp kernel moves many pendulums at the same time.

Plain words. A kernel is a small function. Warp runs it one time for each index.
On a GPU the runs happen at the same time, in thousands of threads.
MuJoCo Warp and Newton are large collections of such kernels.

The model is the damped pendulum of PoRA chapter 1:

    angular acceleration = -(g / length) * sin(angle) - damping * angular speed

Run (from the repository root):

    pixi run -e gpusim python -m fundamentals.gpu_physics.warp_basics
"""

from __future__ import annotations

import time

import numpy as np
import warp as wp

GRAVITY = wp.constant(9.81)


# --------------------------------------------------------------------------- the same step, two ways


def step_numpy(theta: np.ndarray, omega: np.ndarray, length: np.ndarray, damping: float, dt: float):
    """One semi-implicit Euler step for all pendulums. NumPy computes whole arrays on one CPU core."""
    alpha = -(9.81 / length) * np.sin(theta) - damping * omega
    omega = omega + alpha * dt  # the speed first
    theta = theta + omega * dt  # then the angle, with the new speed
    return theta, omega


@wp.kernel
def step_kernel(
    theta: wp.array(dtype=float),
    omega: wp.array(dtype=float),
    length: wp.array(dtype=float),
    damping: float,
    dt: float,
):
    """The same step for ONE pendulum. Warp calls it for each index `i`."""
    i = wp.tid()  # "thread index": which pendulum am I?
    alpha = -(GRAVITY / length[i]) * wp.sin(theta[i]) - damping * omega[i]
    omega[i] = omega[i] + alpha * dt
    theta[i] = theta[i] + omega[i] * dt


def simulate_numpy(theta0, omega0, length, steps: int, dt: float = 0.01, damping: float = 0.1):
    theta = np.asarray(theta0, dtype=np.float32).copy()
    omega = np.asarray(omega0, dtype=np.float32).copy()
    length = np.asarray(length, dtype=np.float32)
    for _ in range(steps):
        theta, omega = step_numpy(theta, omega, length, np.float32(damping), np.float32(dt))
    return theta, omega


def simulate_warp(theta0, omega0, length, steps: int, dt: float = 0.01, damping: float = 0.1, device: str = "cpu"):
    """Move the arrays to the device, launch the kernel `steps` times, bring the result back."""
    theta = wp.array(np.asarray(theta0, dtype=np.float32), dtype=float, device=device)
    omega = wp.array(np.asarray(omega0, dtype=np.float32), dtype=float, device=device)
    length_wp = wp.array(np.asarray(length, dtype=np.float32), dtype=float, device=device)
    for _ in range(steps):
        wp.launch(step_kernel, dim=theta.shape[0], inputs=[theta, omega, length_wp, damping, dt], device=device)
    return theta.numpy(), omega.numpy()


# --------------------------------------------------------------------------- how fast?


def initial_state(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    theta0 = rng.uniform(-1.0, 1.0, n).astype(np.float32)
    omega0 = np.zeros(n, dtype=np.float32)
    length = rng.uniform(0.5, 1.5, n).astype(np.float32)
    return theta0, omega0, length


def time_backends(n: int, steps: int = 200) -> dict[str, float]:
    """Seconds for `steps` steps of `n` pendulums. The first Warp call compiles; it is not in the time."""
    theta0, omega0, length = initial_state(n)
    out: dict[str, float] = {}
    t0 = time.perf_counter()
    simulate_numpy(theta0, omega0, length, steps)
    out["numpy"] = time.perf_counter() - t0
    devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])
    for device in devices:
        simulate_warp(theta0[:8], omega0[:8], length[:8], 1, device=device)  # compile and load the kernel
        theta = wp.array(theta0, dtype=float, device=device)
        omega = wp.array(omega0, dtype=float, device=device)
        length_wp = wp.array(length, dtype=float, device=device)
        wp.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            wp.launch(step_kernel, dim=n, inputs=[theta, omega, length_wp, 0.1, 0.01], device=device)
        wp.synchronize()  # a GPU launch returns before the work ends: wait, then stop the clock
        out[f"warp {device}"] = time.perf_counter() - t0
    return out


# --------------------------------------------------------------------------- the gradient through the simulation


@wp.kernel
def step_kernel_out(
    theta_in: wp.array(dtype=float),
    omega_in: wp.array(dtype=float),
    length: wp.array(dtype=float),
    damping: float,
    dt: float,
    theta_out: wp.array(dtype=float),
    omega_out: wp.array(dtype=float),
):
    """The same step, but it writes to new arrays. The backward pass needs each old value."""
    i = wp.tid()
    alpha = -(GRAVITY / length[i]) * wp.sin(theta_in[i]) - damping * omega_in[i]
    omega_out[i] = omega_in[i] + alpha * dt
    theta_out[i] = theta_in[i] + omega_out[i] * dt


@wp.kernel
def sum_kernel(x: wp.array(dtype=float), total: wp.array(dtype=float)):
    wp.atomic_add(total, 0, x[wp.tid()])


def final_angle_gradient(omega0: float, length: float, steps: int, dt: float = 0.01, damping: float = 0.0,
                         device: str = "cpu") -> tuple[float, float]:
    """Return (final angle, d final angle / d start speed) of one pendulum that starts at angle 0.

    `wp.Tape` records each kernel launch. `tape.backward` runs the launches in reverse order
    and applies the chain rule. That is a differentiable simulation.
    """
    thetas = [wp.zeros(1, dtype=float, device=device, requires_grad=True) for _ in range(steps + 1)]
    omegas = [wp.zeros(1, dtype=float, device=device, requires_grad=True) for _ in range(steps + 1)]
    omegas[0].assign(np.array([omega0], dtype=np.float32))
    length_wp = wp.array(np.array([length], dtype=np.float32), dtype=float, device=device)
    final = wp.zeros(1, dtype=float, device=device, requires_grad=True)

    tape = wp.Tape()
    with tape:
        for t in range(steps):
            wp.launch(step_kernel_out, dim=1, inputs=[thetas[t], omegas[t], length_wp, damping, dt],
                      outputs=[thetas[t + 1], omegas[t + 1]], device=device)
        wp.launch(sum_kernel, dim=1, inputs=[thetas[steps]], outputs=[final], device=device)
    tape.backward(final)
    return float(final.numpy()[0]), float(omegas[0].grad.numpy()[0])


def small_angle_gradient(length: float, t_end: float) -> float:
    """The textbook answer for a small swing: angle(t) = omega0 / w * sin(w t), w = sqrt(g / length)."""
    w = np.sqrt(9.81 / length)
    return float(np.sin(w * t_end) / w)


# --------------------------------------------------------------------------- run the lab


def main() -> None:
    wp.init()
    print("Devices:", [str(d) for d in wp.get_devices()])

    print("\n1. Same physics: NumPy and the Warp kernel, 5 pendulums, 300 steps")
    theta0, omega0, length = initial_state(5)
    theta_np, _ = simulate_numpy(theta0, omega0, length, 300)
    theta_wp, _ = simulate_warp(theta0, omega0, length, 300, device="cpu")
    print("   numpy:", np.round(theta_np, 5))
    print("   warp :", np.round(theta_wp, 5))
    print("   largest difference:", float(np.abs(theta_np - theta_wp).max()))

    print("\n2. Speed: seconds for 200 steps")
    print(f"   {'pendulums':>10s} " + " ".join(f"{k:>12s}" for k in time_backends(8).keys()))
    for n in (1_000, 100_000, 1_000_000):
        times = time_backends(n)
        print(f"   {n:>10,d} " + " ".join(f"{v:>12.4f}" for v in times.values()))

    print("\n3. Gradient through 50 steps (0.5 s): how much does the final angle change with the start speed?")
    angle, grad = final_angle_gradient(omega0=0.1, length=1.0, steps=50)
    print(f"   final angle {angle:.5f} rad, gradient from the tape {grad:.5f}")
    print(f"   textbook value for a small swing        {small_angle_gradient(1.0, 0.5):.5f}")


if __name__ == "__main__":
    main()
