"""The robot models of PoRA chapter 3, and the tools to simulate and linearize them.

Each model is a function f(x, u) that returns the state derivative dx/dt.

Sources (third_party/_web/pora/closed-loop-control.md):
  double integrator   Example 3.1.1, Algorithm 3.2.1
  inverted pendulum   Example 3.3.1
  cart-pole           Problem 2
  extended unicycle   Example 3.1.2
"""

import numpy as np

# Double integrator: position x1, velocity x2, input = acceleration.  x'' = u
DOUBLE_INTEGRATOR_A = np.array([[0.0, 1.0], [0.0, 0.0]])
DOUBLE_INTEGRATOR_B = np.array([[0.0], [1.0]])


def pendulum(x, u, g=9.81, m=1.0, l=1.0):
    """Inverted pendulum. State [theta, theta_dot]; theta = 0 is upright.

    Equation of Example 3.3.1:  m l^2 theta'' = m g l sin(theta) + u
    """
    theta, theta_dot = x
    return np.array([theta_dot, (g / l) * np.sin(theta) + float(np.ravel(u)[0]) / (m * l**2)])


def cartpole(s, u, mp=2.0, mc=10.0, l=1.0, g=9.81):
    """Cart-pole. State [x, theta, x_dot, theta_dot]; theta = 0 hangs down, theta = pi is upright.

    Equation and parameter values of Problem 2. Input u is the force on the cart.
    """
    _, theta, x_dot, theta_dot = s
    force = float(np.ravel(u)[0])
    sin, cos = np.sin(theta), np.cos(theta)
    h = mc + mp * sin**2
    return np.array([
        x_dot,
        theta_dot,
        (mp * sin * (l * theta_dot**2 + g * cos) + force) / h,
        -((mc + mp) * g * sin + mp * l * theta_dot**2 * sin * cos + force * cos) / (h * l),
    ])


def unicycle(x, u):
    """Dynamically extended unicycle. State [x, y, v, theta]; input [a, omega].

    Example 3.1.2:  x' = v cos(theta),  y' = v sin(theta),  v' = a,  theta' = omega
    """
    _, _, v, theta = x
    a, omega = u
    return np.array([v * np.cos(theta), v * np.sin(theta), a, omega])


def euler_step(f, x, u, dt):
    """One Euler step: x_next = x + dt * f(x, u). Problem 2 uses this as the discrete model."""
    return x + dt * f(x, u)


def rk4_step(f, x, u, dt):
    """One Runge-Kutta step of order 4 with a constant input. More exact than the Euler step."""
    k1 = f(x, u)
    k2 = f(x + 0.5 * dt * k1, u)
    k3 = f(x + 0.5 * dt * k2, u)
    k4 = f(x + dt * k3, u)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate(f, x0, policy, dt, steps, substeps=10):
    """Simulates the continuous system with a sampled controller.

    The controller runs once for each step of length dt and holds its output.
    The physics uses `substeps` Runge-Kutta steps inside one controller step.

    Args:
        policy: function (k, x) -> u, with k the step index.
    Returns:
        xs with shape (steps + 1, n) and us with shape (steps, m).
    """
    xs, us = [np.asarray(x0, dtype=float)], []
    for k in range(steps):
        u = np.atleast_1d(np.asarray(policy(k, xs[-1]), dtype=float))
        x = xs[-1]
        for _ in range(substeps):
            x = rk4_step(f, x, u, dt / substeps)
        xs.append(x)
        us.append(u)
    return np.array(xs), np.array(us)


def linearize(f, x, u, eps=1e-6):
    """Returns A = df/dx and B = df/du at the point (x, u), by central differences.

    Section 3.3.2. The book computes the same Jacobians with `jax.jacobian`
    (Algorithm 3.3.1). The tests compare this function with the Jacobians that
    Problem 2 prints.
    """
    x = np.asarray(x, dtype=float)
    u = np.atleast_1d(np.asarray(u, dtype=float))
    n, m = x.size, u.size
    A, B = np.zeros((n, n)), np.zeros((n, m))
    for i in range(n):
        d = np.zeros(n)
        d[i] = eps
        A[:, i] = (f(x + d, u) - f(x - d, u)) / (2 * eps)
    for i in range(m):
        d = np.zeros(m)
        d[i] = eps
        B[:, i] = (f(x, u + d) - f(x, u - d)) / (2 * eps)
    return A, B
