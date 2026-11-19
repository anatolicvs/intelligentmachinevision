"""PID control. PoRA section 3.1.1.

    u(t) = kp e(t) + ki * integral of e + kd * de/dt,     e(t) = r(t) - y(t)

r is the reference (where you want to be). y is the measurement (where you are).
"""

import numpy as np


class PID:
    """Sampled PID controller for one signal.

    The integral is a running sum of e * dt. The derivative is the difference
    of two samples, divided by dt. The book gives the continuous law only; this
    sampling rule is the simplest one.
    """

    def __init__(self, kp: float, ki: float, kd: float, dt: float):
        self.kp, self.ki, self.kd, self.dt = kp, ki, kd, dt
        self.reset()

    def reset(self) -> None:
        self.integral = 0.0
        self.last_error = None

    def step(self, reference: float, measurement: float) -> float:
        error = reference - measurement
        self.integral += error * self.dt
        derivative = 0.0 if self.last_error is None else (error - self.last_error) / self.dt
        self.last_error = error
        return self.kp * error + self.ki * self.integral + self.kd * derivative


def pd_double_integrator_eigenvalues(kp: float, kd: float) -> np.ndarray:
    """Closed-loop eigenvalues of PD control on the double integrator (Example 3.1.1).

        lambda = -kd/2 +- 1/2 sqrt(kd^2 - 4 kp)

    Both eigenvalues have a negative real part when kp > 0 and kd > 0.
    """
    root = np.sqrt(complex(kd**2 - 4 * kp))
    return np.array([-kd / 2 + root / 2, -kd / 2 - root / 2])
