"""Draws one figure for each algorithm of the lesson into figures/.

Run (from the repository root):
  pixi run -e pora python -m fundamentals.closed_loop.demo
"""

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_discrete_are

from fundamentals.closed_loop import flat_tracking, ilqr, lqr, mpc, so101
from fundamentals.closed_loop import systems as S

OUT = pathlib.Path(__file__).parent / "figures"
UPRIGHT = np.array([0.0, np.pi, 0.0, 0.0])
DT = 0.1


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=110)
    plt.close(fig)
    print("wrote", OUT / name)


def fig_pid():
    """PD gains on the double integrator: small kd oscillates, large kd is slow."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    t = np.arange(0, 10, 0.01)
    for kp, kd, label in [(4, 0.4, "kp=4, kd=0.4: oscillates"), (4, 4, "kp=4, kd=4: fast, no overshoot"), (4, 16, "kp=4, kd=16: slow")]:
        xs, _ = S.simulate(lambda x, u: S.DOUBLE_INTEGRATOR_A @ x + S.DOUBLE_INTEGRATOR_B @ u,
                           [1.0, 0.0], lambda k, x: -kp * x[0] - kd * x[1], 0.01, len(t) - 1, substeps=1)
        ax.plot(t, xs[:, 0], label=label)
    ax.axhline(0, color="gray", lw=0.5)
    ax.set(xlabel="time [s]", ylabel="position error", title="PD control of a double integrator (Example 3.1.1)")
    ax.legend()
    save(fig, "01_pd_gains.png")


def fig_lqr():
    """Cart-pole balance with the Riccati gain, from a tilt of 45 degrees."""
    Ac, Bc = S.linearize(S.cartpole, UPRIGHT, [0.0])
    K, _, _ = lqr.lqr_discrete_infinite(np.eye(4) + DT * Ac, DT * Bc, np.eye(4), np.eye(1))
    xs, us = S.simulate(S.cartpole, [0, 3 * np.pi / 4, 0, 0], lambda k, x: -K @ (x - UPRIGHT), DT, 150)
    t = np.arange(151) * DT
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    axes[0].plot(t, xs[:, 0]); axes[0].set(title="cart position [m]", xlabel="time [s]")
    axes[1].plot(t, xs[:, 1]); axes[1].axhline(np.pi, color="gray", ls=":"); axes[1].set(title="pole angle [rad], dotted = upright", xlabel="time [s]")
    axes[2].step(t[:-1], us[:, 0]); axes[2].set(title="force [N]", xlabel="time [s]")
    fig.suptitle("LQR balances the cart-pole (Problem 2)")
    save(fig, "02_lqr_cartpole.png")


def fig_ilqr():
    """Swing-up: the same plan with and without the feedback term."""
    f = lambda s, u: S.euler_step(S.cartpole, s, u, DT)
    res = ilqr.ilqr(f, np.zeros(4), UPRIGHT, 99, np.diag([10.0, 10.0, 2.0, 2.0]), 1e-2 * np.eye(1), 1e2 * np.eye(4))
    t = np.arange(100) * DT
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    axes[0].plot(res.costs); axes[0].set(yscale="log", xlabel="iLQR iteration", ylabel="cost", title="The cost falls in each iteration")
    axes[1].plot(t, res.x_nominal[:, 1], "k:", label="plan")
    for closed, label in [(False, "open loop: replay the plan"), (True, "closed loop: plan + feedback")]:
        xs, _ = S.simulate(S.cartpole, np.zeros(4), lambda k, x: res.control(k, x, closed), DT, 99)
        axes[1].plot(t, xs[:, 1], label=label)
    axes[1].axhline(np.pi, color="gray", lw=0.5)
    axes[1].set(xlabel="time [s]", ylabel="pole angle [rad]", title="Cart-pole swing-up (Problem 3)")
    axes[1].legend()
    save(fig, "03_ilqr_swingup.png")


def fig_mpc():
    """Predicted plans against the real closed-loop path, for two terminal costs."""
    A, B = np.array([[1.0, 1.0], [0.0, 1.0]]), np.array([[0.0], [1.0]])
    Q, R = np.eye(2), 10.0 * np.eye(1)
    xu, xl, x0 = np.array([1.0, 5.0]), np.array([-6.0, -5.0]), np.array([-5.5, 3.0])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (name, Qf) in zip(axes, [("Qf = Q", Q), ("Qf from the DARE", solve_discrete_are(A, B, Q, R))]):
        r = mpc.run_mpc(x0, A, B, Qf, Q, R, 3, xu, xl, 1.0, np.inf, 20)
        for plan in r["plans"]:
            ax.plot(plan[:, 0], plan[:, 1], color="tab:orange", lw=0.8, alpha=0.7)
        ax.plot(r["x"][:, 0], r["x"][:, 1], "o-", color="tab:blue", ms=3, label="what the system did")
        ax.plot([], [], color="tab:orange", label="what each solve predicted")
        ax.set(xlabel="x1", title=f"{name}: closed-loop cost {r['cost']:.2f}")
        ax.legend()
    axes[0].set_ylabel("x2")
    fig.suptitle("Linear MPC with horizon N = 3 (Problem 4)")
    save(fig, "04_mpc_terminal_cost.png")


def fig_unicycle():
    """Open loop against closed loop with the same noise."""
    cx, cy = flat_tracking.cubic_coefficients((0, 0, 0.5, -np.pi / 2), (5, 5, 0.5, -np.pi / 2), 25.0)
    fig, ax = plt.subplots(figsize=(5, 5))
    ts = np.linspace(0, 25, 200)
    ref = np.array([flat_tracking.reference(cx, cy, t)[:2] for t in ts])
    ax.plot(ref[:, 0], ref[:, 1], "k:", label="reference")
    for closed, label in [(False, "open loop"), (True, "closed loop (PD on flat output)")]:
        rng = np.random.default_rng(0)
        x, dt, path = np.array([0.0, 0.0, 0.5, -np.pi / 2]), 0.05, []
        for k in range(500):
            u = flat_tracking.tracking_control(cx, cy, k * dt, x) if closed else flat_tracking.open_loop_control(cx, cy, k * dt)
            if closed:
                u[1] = np.clip(u[1], -1.0, 1.0)
            noise = np.sqrt(0.2) * rng.standard_normal(2)
            f = lambda s, c: np.array([(s[2] + noise[0]) * np.cos(s[3]), (s[2] + noise[0]) * np.sin(s[3]), c[0], c[1] + noise[1]])
            for _ in range(5):
                x = S.rk4_step(f, x, u, dt / 5)
            path.append(x[:2].copy())
        path = np.array(path)
        ax.plot(path[:, 0], path[:, 1], label=label)
    ax.plot(5, 5, "r*", ms=12, label="goal")
    ax.set(xlabel="x [m]", ylabel="y [m]", title="Unicycle tracking with noise (Problem 5)", aspect="equal")
    ax.legend()
    save(fig, "05_unicycle_tracking.png")


def fig_so101():
    """PD, PID and LQR hold the SO-101 hover pose. A push comes at 2 s."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, payload in zip(axes, (0.0, 0.1)):
        for controller in ("pd", "pid", "lqr"):
            r = so101.run(controller, payload)
            t = np.arange(len(r["errors"])) * so101.CONTROL_DT
            ax.plot(t, np.abs(r["errors"]).max(axis=1), label=f"{controller.upper()}: final {r['final_error']:.4f} rad")
        ax.axvspan(2.0, 2.2, color="gray", alpha=0.3)
        ax.set(xlabel="time [s]", yscale="log", title=f"payload unknown to the controller: {payload} kg")
        ax.legend()
    axes[0].set_ylabel("largest joint error [rad]")
    fig.suptitle("SO-101 model: hold the hover pose with joint torques (gray = push)")
    save(fig, "06_so101_pd_pid_lqr.png")


if __name__ == "__main__":
    for figure in (fig_pid, fig_lqr, fig_ilqr, fig_mpc, fig_unicycle, fig_so101):
        figure()
