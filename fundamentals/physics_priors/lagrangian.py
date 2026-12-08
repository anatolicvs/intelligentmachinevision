"""Example 2: structure by construction, a Lagrangian network for a cart with a pole.

The network does not learn the acceleration. It learns two functions of the pose q:
a mass matrix M(q) that is positive definite by construction, and a potential energy V(q).
The Euler-Lagrange equation turns the two functions into forces. So the model knows how
velocity and force enter, before it sees one sample.

Source of the method: Lutter et al., "Deep Lagrangian Networks", ICLR 2019 (arXiv 1907.04490),
equations 4 to 6. The survey reviews it in Sec. 3.1 (arXiv 2609.22319).
The cart, the numbers and the code are ours. No code of another project is in this file.
"""

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from . import nets

M_CART = 1.0  # kg
M_POLE = 0.3  # kg, a point mass at the end of the pole
LENGTH = 0.5  # m
GRAVITY = 9.81  # m/s^2
TRAIN_BOX = {"x": 1.0, "theta": np.pi, "v": 1.0, "omega": 2.0, "force": 2.0}  # slow motions, small forces
TEST_BOX = {"x": 1.0, "theta": np.pi, "v": 3.0, "omega": 8.0, "force": 10.0}  # fast motions, large forces
NOISE = 0.02  # standard deviation of the noise on each measured acceleration
HIDDEN = (48, 48)
EPS = 1e-3  # smallest eigenvalue of the learned mass matrix


# ----------------------------------------------------------------------------- the real cart with a pole

def mass_matrix(q, xp=np):
    """M(q) of the real system. q = (x, theta); theta = 0 is the pole that hangs down."""
    c = M_POLE * LENGTH * xp.cos(q[1])
    return xp.array([[M_CART + M_POLE, c], [c, M_POLE * LENGTH**2]])


def potential(q, xp=np):
    return -M_POLE * GRAVITY * LENGTH * xp.cos(q[1])


def true_lagrangian(q, qd):
    return 0.5 * qd @ mass_matrix(q, jnp) @ qd - potential(q, jnp)


def energy(q, qd):
    """Kinetic plus potential energy of the real system, in joule. Arrays (n, 2) -> (n,)."""
    q, qd = np.atleast_2d(q), np.atleast_2d(qd)
    kinetic = (0.5 * (M_CART + M_POLE) * qd[:, 0] ** 2 + M_POLE * LENGTH * np.cos(q[:, 1]) * qd[:, 0] * qd[:, 1]
               + 0.5 * M_POLE * LENGTH**2 * qd[:, 1] ** 2)
    return kinetic - M_POLE * GRAVITY * LENGTH * np.cos(q[:, 1])


def closed_form_acceleration(q, qd, force):
    """The textbook solution of the two equations of motion. Arrays (n, 2), (n, 2), (n,) -> (n, 2).

    The test compares it with the automatic Euler-Lagrange code below.
    """
    q, qd, force = np.atleast_2d(q), np.atleast_2d(qd), np.atleast_1d(force)
    s, c = np.sin(q[:, 1]), np.cos(q[:, 1])
    xdd = (force + M_POLE * s * (LENGTH * qd[:, 1] ** 2 + GRAVITY * c)) / (M_CART + M_POLE * s**2)
    return np.column_stack([xdd, -(c * xdd + GRAVITY * s) / LENGTH])


# ----------------------------------------------------------------------------- Euler-Lagrange by automatic derivatives

def lagrange_terms(lagrangian, q, qd):
    """(H, b) with the equation of motion H qdd + b = tau.

    H = d2L/dqd2 is the mass matrix. b = (d2L/dqd dq) qd - dL/dq holds the Coriolis,
    centrifugal and gravity forces.
    """
    hessian = jax.hessian(lagrangian, 1)(q, qd)
    mixed = jax.jacobian(jax.grad(lagrangian, 1), 0)(q, qd)
    return hessian, mixed @ qd - jax.grad(lagrangian, 0)(q, qd)


def inverse_dynamics(lagrangian, q, qd, qdd):
    """The generalized force tau that gives the acceleration qdd."""
    hessian, bias = lagrange_terms(lagrangian, q, qd)
    return hessian @ qdd + bias


def forward_dynamics(lagrangian, q, qd, tau):
    """The acceleration qdd that the force tau gives."""
    hessian, bias = lagrange_terms(lagrangian, q, qd)
    return jnp.linalg.solve(hessian, tau - bias)


# ----------------------------------------------------------------------------- the two learners

def pose_features(q):
    return jnp.stack([q[0] / TRAIN_BOX["x"], q[1] / np.pi])


def lagrangian_init(seed):
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    return {"mass": nets.mlp_init(k1, (2, *HIDDEN, 3), last_scale=0.1),
            "potential": nets.mlp_init(k2, (2, *HIDDEN, 1))}


def learned_mass(params, q):
    """M(q) = L L^T + eps I with a lower triangle L and a positive diagonal. Positive definite for each q."""
    l11, l21, l22 = nets.mlp(params["mass"], pose_features(q))
    lower = jnp.array([[jax.nn.softplus(l11 + 0.5), 0.0], [l21, jax.nn.softplus(l22 + 0.5)]])
    return lower @ lower.T + EPS * jnp.eye(2)


def learned_potential(params, q):
    return nets.mlp(params["potential"], pose_features(q))[0]


def learned_lagrangian(params):
    return lambda q, qd: 0.5 * qd @ learned_mass(params, q) @ qd - learned_potential(params, q)


def learned_energy(params, q, qd):
    """Kinetic plus potential energy that the network assigns to one state (q, qd)."""
    return 0.5 * qd @ learned_mass(params, q) @ qd + learned_potential(params, q)


def lagrangian_errors(params, q, qd, qdd, force):
    """For each sample: (error of the force, error of the acceleration)."""
    tau = jnp.stack([force, jnp.zeros_like(force)], axis=1)
    model = learned_lagrangian(params)

    def one(q_i, qd_i, qdd_i, tau_i):
        hessian, bias = lagrange_terms(model, q_i, qd_i)
        return hessian @ qdd_i + bias - tau_i, jnp.linalg.solve(hessian, tau_i - bias) - qdd_i

    return jax.vmap(one)(q, qd, qdd, tau)


def lagrangian_loss(params, q, qd, qdd, force):
    """Mean squared error of the acceleration (forward dynamics). The default of the lesson."""
    return jnp.mean(jnp.sum(lagrangian_errors(params, q, qd, qdd, force)[1] ** 2, axis=1))


def inverse_loss(params, q, qd, qdd, force):
    """Mean squared error of the force (inverse dynamics), the first loss of the DeLaN paper.

    The pole joint has no motor, so its force is 0 in each sample. Stage 2 of the lesson
    shows what this loss does then.
    """
    return jnp.mean(jnp.sum(lagrangian_errors(params, q, qd, qdd, force)[0] ** 2, axis=1))


BLACK_SCALE = np.array([TRAIN_BOX["x"], np.pi, 3.0, 8.0, 10.0])


def black_box_init(seed):
    return nets.mlp_init(jax.random.PRNGKey(seed), (5, *HIDDEN, 2))


def black_box_predict(params, q, qd, force):
    inputs = jnp.concatenate([q, qd, force[:, None]], axis=1) / BLACK_SCALE
    return 10.0 * nets.mlp(params, inputs)


def black_box_loss(params, q, qd, qdd, force):
    return jnp.mean(jnp.sum((black_box_predict(params, q, qd, force) - qdd) ** 2, axis=1))


# ----------------------------------------------------------------------------- data, training, tests

def sample(rng, n, box):
    q = np.column_stack([rng.uniform(-box["x"], box["x"], n), rng.uniform(-box["theta"], box["theta"], n)])
    qd = np.column_stack([rng.uniform(-box["v"], box["v"], n), rng.uniform(-box["omega"], box["omega"], n)])
    force = rng.uniform(-box["force"], box["force"], n)
    return q, qd, force


def make_data(seed, n, noise=NOISE):
    """n samples (pose, velocity, acceleration, force) from slow motions with small forces."""
    rng = np.random.default_rng(seed)
    q, qd, force = sample(rng, n, TRAIN_BOX)
    return q, qd, closed_form_acceleration(q, qd, force) + noise * rng.standard_normal((n, 2)), force


def test_sets(seed=10_000, n=2000):
    rng = np.random.default_rng(seed)
    out = {}
    for name, box in (("inside", TRAIN_BOX), ("outside", TEST_BOX)):
        q, qd, force = sample(rng, n, box)
        out[name] = (q, qd, force, closed_form_acceleration(q, qd, force))
    return out


LOSSES = {"lagrangian": lagrangian_loss, "lagrangian_inverse": inverse_loss, "black_box": black_box_loss}


@lru_cache(maxsize=None)
def trainer(kind, steps):
    return nets.make_trainer(LOSSES[kind], steps, lr=1e-2)


def train(kind, seed, n=300, steps=4000, noise=NOISE):
    """Trains one learner on n samples. Returns (params, loss of the last step).

    kind: "black_box", "lagrangian", or "lagrangian_inverse" (the same network with the force loss).
    """
    data = [jnp.asarray(a) for a in make_data(seed, n, noise)]
    start = black_box_init(seed) if kind == "black_box" else lagrangian_init(seed)
    params, values = trainer(kind, steps)(start, *data)
    return params, float(values[-1])


@lru_cache(maxsize=None)
def _lagrangian_forward():
    def one(params, q, qd, force):
        return forward_dynamics(learned_lagrangian(params), q, qd, jnp.stack([force, 0.0]))

    return jax.jit(jax.vmap(one, in_axes=(None, 0, 0, 0)))


_black_forward = jax.jit(black_box_predict)


def predictor(kind, params):
    """A NumPy function f(q, qd, force) -> accelerations (n, 2)."""
    fn = _black_forward if kind == "black_box" else _lagrangian_forward()
    return lambda q, qd, force: np.asarray(fn(params, jnp.asarray(np.atleast_2d(q), dtype=float),
                                              jnp.asarray(np.atleast_2d(qd), dtype=float),
                                              jnp.asarray(np.atleast_1d(force), dtype=float)))


def rmse(f, q, qd, force, qdd):
    return float(np.sqrt(np.mean(np.sum((f(q, qd, force) - qdd) ** 2, axis=1))))


def rollout(f, q0, qd0, seconds=10.0, dt=0.01):
    """Runge-Kutta 4 without a motor force. Returns (q, qd) with the shape (steps + 1, 2) each."""
    def rate(state):
        return np.concatenate([state[2:], f(state[None, :2], state[None, 2:], np.zeros(1))[0]])

    states = [np.concatenate([q0, qd0]).astype(float)]
    for _ in range(int(round(seconds / dt))):
        s = states[-1]
        k1 = rate(s)
        k2 = rate(s + 0.5 * dt * k1)
        k3 = rate(s + 0.5 * dt * k2)
        k4 = rate(s + dt * k3)
        states.append(s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4))
    states = np.array(states)
    return states[:, :2], states[:, 2:]


def energy_range(f, q0=(0.0, 2.5), qd0=(0.0, 0.0), seconds=10.0):
    """Largest minus smallest real energy along a free rollout of the model, in joule. The real system gives 0."""
    q, qd = rollout(f, np.array(q0), np.array(qd0), seconds)
    values = energy(q, qd)
    values = values[np.isfinite(values)]
    return float(values.max() - values.min())


def recovered_terms(params, points=181):
    """What the trained Lagrangian network says about the mass matrix and the potential, on a grid of angles.

    Returns a dict of arrays. The potential has a free constant, so both curves start at 0 for theta = 0.
    """
    theta = np.linspace(-np.pi, np.pi, points)
    q = jnp.asarray(np.column_stack([np.zeros(points), theta]))
    mass = np.asarray(jax.vmap(lambda p: learned_mass(params, p))(q))
    pot = np.asarray(jax.vmap(lambda p: learned_potential(params, p))(q))
    true_mass = np.array([mass_matrix(p) for p in np.asarray(q)])
    true_pot = np.array([potential(p) for p in np.asarray(q)])
    middle = points // 2
    return {"theta": theta, "mass": mass, "true_mass": true_mass, "potential": pot - pot[middle],
            "true_potential": true_pot - true_pot[middle],
            "smallest_eigenvalue": float(np.linalg.eigvalsh(mass).min())}


def evaluate(kind, params, sets=None):
    sets = sets or test_sets()
    f = predictor(kind, params)
    out = {"rmse_inside": rmse(f, *sets["inside"]), "rmse_outside": rmse(f, *sets["outside"]),
           "energy_range_j": energy_range(f)}
    if kind != "black_box":
        terms = recovered_terms(params)
        out["mass_rmse"] = float(np.sqrt(np.mean((terms["mass"] - terms["true_mass"]) ** 2)))
        out["potential_rmse_j"] = float(np.sqrt(np.mean((terms["potential"] - terms["true_potential"]) ** 2)))
        out["smallest_eigenvalue"] = terms["smallest_eigenvalue"]
    return out
